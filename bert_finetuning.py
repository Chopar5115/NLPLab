"""
Модуль для Fine-tuning предобученных BERT-моделей для классификации текстов на русском языке.

Поддерживаемые модели:
- RuBERT (DeepPavlov/rubert-base-cased) - рекомендуется для русского языка
- ruRoBERTa (sberbank-ai/ruRoberta-large) - более мощная, но медленнее
- DistilBERT (distilbert-base-multilingual-cased) - быстрая multilingual модель

Особенности:
- Адаптация классификационного слоя поверх последних скрытых состояний
- Настройка гиперпараметров для задачи классификации настроения/тональности
- Адаптация токенизатора под особенности русского языка  
- Квантование моделей для ускорения инференса (INT8)
- Поддержка binary/multiclass/multilabel задач
"""

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Проверка доступности transformers
_TRANSFORMERS_AVAILABLE = False
_QUANTIZATION_AVAILABLE = False

try:
    from transformers import (
        AutoConfig,
        AutoModelForSequenceClassification,
        AutoTokenizer,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
        get_linear_schedule_with_warmup,
    )
    _TRANSFORMERS_AVAILABLE = True
except (ImportError, ValueError) as e:
    warnings.warn(f"Transformers недоступен: {e}")
    AutoConfig = None
    AutoModelForSequenceClassification = None
    AutoTokenizer = None

try:
    import torch.quantization as quantization
    _QUANTIZATION_AVAILABLE = True
except ImportError:
    _QUANTIZATION_AVAILABLE = False


# Словарь доступных моделей с их характеристиками
SUPPORTED_MODELS = {
    "rubert": {
        "name":  "C:/NLP/hf_models/model",
        "description": "RuBERT - BERT предобученный на русском языке (рекомендуется)",
        "max_length": 512,
        "hidden_size": 768,
        "is_russian_native": True,
        "size": "base",
    },
    "ruroberta": {
        "name": "sberbank-ai/ruRoberta-large",
        "description": "ruRoBERTa-large - мощная RoBERTa модель для русского языка",
        "max_length": 512,
        "hidden_size": 1024,
        "is_russian_native": True,
        "size": "large",
    },
    "distilbert": {
        "name": "distilbert-base-multilingual-cased",
        "description": "DistilBERT multilingual - быстрая мультиязычная модель",
        "max_length": 512,
        "hidden_size": 768,
        "is_russian_native": False,
        "size": "base",
    },
}


@dataclass
class BertFinetuneConfig:
    """Конфигурация для fine-tuning BERT моделей"""
    
    # Выбор модели
    model_key: str = "rubert"  # "rubert", "ruroberta", "distilbert"
    
    # Параметры обучения
    epochs: int = 3
    batch_size: int = 16
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    
    # Параметры токенизации
    max_length: int = 256
    padding: str = "max_length"
    truncation: bool = True
    
    # Параметры классификации
    num_labels: int = 2
    task_type: str = "binary"  # "binary", "multiclass", "multilabel"
    threshold: float = 0.5  # для binary/multilabel
    
    # Параметры адаптации классификатора
    classifier_dropout: float = 0.1
    use_mean_pooling: bool = False  # True = mean pooling вместо [CLS]
    freeze_encoder_layers: int = 0  # количество слоёв энкодера для заморозки
    
    # Early stopping
    patience: int = 3
    metric_for_best_model: str = "f1"  # accuracy, f1, precision, recall
    
    # Квантование
    quantize: bool = False
    quantize_mode: str = "dynamic"  # "dynamic" или "static"
    
    # Пути
    output_dir: str = "models"
    run_name: Optional[str] = None
    
    def __post_init__(self):
        if self.model_key not in SUPPORTED_MODELS:
            raise ValueError(
                f"Неподдерживаемая модель: {self.model_key}. "
                f"Доступные: {list(SUPPORTED_MODELS.keys())}"
            )
        
        # Автоматическая настройка метрики под тип задачи
        if self.metric_for_best_model is None:
            if self.task_type == "binary":
                self.metric_for_best_model = "f1"
            elif self.task_type == "multiclass":
                self.metric_for_best_model = "f1_weighted"
            else:
                self.metric_for_best_model = "f1_micro"


class BertTextDataset(Dataset):
    """Dataset для текстовых данных с BERT токенизацией"""
    
    def __init__(
        self,
        texts: List[str],
        labels: Union[List[int], np.ndarray],
        tokenizer,
        max_length: int = 256,
        task_type: str = "binary",
    ):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.task_type = task_type
    
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        # Токенизация с учётом особенностей русского языка
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
            return_attention_mask=True,
            return_token_type_ids=True,
        )
        
        item = {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
        }
        
        # Добавляем token_type_ids только если модель их поддерживает
        if "token_type_ids" in encoding:
            item["token_type_ids"] = encoding["token_type_ids"].flatten()
        
        # Преобразуем метки в зависимости от типа задачи
        if self.task_type == "multilabel":
            item["labels"] = torch.tensor(label, dtype=torch.float32)
        elif self.task_type == "binary":
            item["labels"] = torch.tensor(label, dtype=torch.long)
        else:  # multiclass
            item["labels"] = torch.tensor(label, dtype=torch.long)
        
        return item


class BertClassifierWithPooling(nn.Module):
    """
    BERT с кастомным классификационным слоем.
    
    Поддерживает:
    - [CLS] token pooling (стандартный)
    - Mean pooling по всем токенам
    - Дополнительные слои классификатора
    """
    
    def __init__(
        self,
        base_model,
        num_labels: int,
        classifier_dropout: float = 0.1,
        use_mean_pooling: bool = False,
        hidden_size: int = 768,
        task_type: str = "binary",
    ):
        super().__init__()
        self.base_model = base_model
        self.use_mean_pooling = use_mean_pooling
        self.task_type = task_type
        self.num_labels = num_labels
        
        # Классификационная голова
        self.dropout = nn.Dropout(classifier_dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(classifier_dropout),
            nn.Linear(hidden_size // 2, num_labels),
        )
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ):
        # Получаем выходы базовой модели
        outputs = self.base_model.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        
        if self.use_mean_pooling:
            # Mean pooling с учётом attention mask
            hidden_states = outputs.last_hidden_state
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            sum_hidden = torch.sum(hidden_states * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            pooled_output = sum_hidden / sum_mask
        else:
            # [CLS] token
            pooled_output = outputs.last_hidden_state[:, 0, :]
        
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        loss = None
        if labels is not None:
            if self.task_type == "multilabel":
                loss_fn = nn.BCEWithLogitsLoss()
                loss = loss_fn(logits, labels.float())
            elif self.task_type == "binary" and self.num_labels == 1:
                loss_fn = nn.BCEWithLogitsLoss()
                loss = loss_fn(logits.view(-1), labels.float())
            else:
                loss_fn = nn.CrossEntropyLoss()
                loss = loss_fn(logits.view(-1, self.num_labels), labels.view(-1))
        
        return {"loss": loss, "logits": logits}


class BertFinetuner:
    """
    Класс для fine-tuning BERT моделей на задачу классификации.
    
    Поддерживает:
    - RuBERT, ruRoBERTa, DistilBERT
    - binary/multiclass/multilabel классификацию
    - Кастомные классификационные слои
    - Квантование для ускорения инференса
    - Early stopping
    """
    
    def __init__(self, config: BertFinetuneConfig):
        if not _TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "Transformers недоступен. Установите:\n"
                "pip install transformers torch\n"
                "pip install tf-keras  # если возникают проблемы с Keras"
            )
        
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models_dir = Path(config.output_dir)
        self.models_dir.mkdir(exist_ok=True)
        
        # Информация о модели
        self.model_info = SUPPORTED_MODELS[config.model_key]
        self.model_name = self.model_info["name"]
        
        # Инициализация
        self.tokenizer = None
        self.model = None
        self.label_encoder = None
        
        print(f"[BertFinetuner] Инициализация: {self.model_info['description']}")
        print(f"[BertFinetuner] Устройство: {self.device}")
    
    def _load_tokenizer(self):
        """Загружает токенизатор с адаптацией под русский язык"""
        print(f"[Tokenizer] Загрузка: {self.model_name}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            use_fast=True,
            do_lower_case=False,  # Важно для русского языка (сохраняем регистр)
        )
        
        # Для некоторых моделей нужно установить pad_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        print(f"[Tokenizer] Размер словаря: {len(self.tokenizer)}")
        return self.tokenizer
    
    def _load_model(self, use_custom_classifier: bool = False):
        """
        Загружает модель с классификационным слоем.
        
        Args:
            use_custom_classifier: использовать кастомный классификатор с mean pooling
        """
        print(f"[Model] Загрузка: {self.model_name}")
        
        # Определяем количество выходов
        if self.config.task_type == "binary" and self.config.num_labels == 2:
            # Стандартная бинарная классификация через CrossEntropy
            num_labels = 2
        elif self.config.task_type == "binary":
            num_labels = 1
        else:
            num_labels = self.config.num_labels
        
        # Загружаем конфигурацию модели
        model_config = AutoConfig.from_pretrained(
            self.model_name,
            num_labels=num_labels,
            hidden_dropout_prob=self.config.classifier_dropout,
            attention_probs_dropout_prob=self.config.classifier_dropout,
        )
        
        # Загружаем базовую модель
        base_model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            config=model_config,
        )
        
        if use_custom_classifier:
            # Используем кастомный классификатор с mean pooling
            self.model = BertClassifierWithPooling(
                base_model=base_model,
                num_labels=num_labels,
                classifier_dropout=self.config.classifier_dropout,
                use_mean_pooling=self.config.use_mean_pooling,
                hidden_size=self.model_info["hidden_size"],
                task_type=self.config.task_type,
            )
        else:
            self.model = base_model
        
        # Заморозка слоёв энкодера (если указано)
        if self.config.freeze_encoder_layers > 0:
            self._freeze_encoder_layers()
        
        self.model = self.model.to(self.device)
        
        # Подсчёт параметров
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"[Model] Параметры: {total_params:,} всего, {trainable_params:,} обучаемых")
        
        return self.model
    
    def _freeze_encoder_layers(self):
        """Замораживает указанное количество слоёв энкодера"""
        if hasattr(self.model, "base_model"):
            encoder = self.model.base_model.base_model
        else:
            encoder = self.model.base_model
        
        # Для BERT-подобных моделей
        if hasattr(encoder, "encoder") and hasattr(encoder.encoder, "layer"):
            layers = encoder.encoder.layer
            for i, layer in enumerate(layers):
                if i < self.config.freeze_encoder_layers:
                    for param in layer.parameters():
                        param.requires_grad = False
            print(f"[Model] Заморожено {self.config.freeze_encoder_layers} слоёв энкодера")
    
    def prepare_data(
        self,
        texts: List[str],
        labels: Union[List[int], np.ndarray],
        validation_split: float = 0.2,
    ) -> Tuple[BertTextDataset, BertTextDataset]:
        """
        Подготавливает данные для обучения.
        
        Returns:
            Tuple[train_dataset, val_dataset]
        """
        from sklearn.model_selection import train_test_split
        
        if self.tokenizer is None:
            self._load_tokenizer()
        
        # Разделение на train/val
        if self.config.task_type == "multilabel":
            stratify = None
        else:
            stratify = labels
        
        X_train, X_val, y_train, y_val = train_test_split(
            texts,
            labels,
            test_size=validation_split,
            random_state=42,
            stratify=stratify,
        )
        
        train_dataset = BertTextDataset(
            texts=X_train,
            labels=y_train,
            tokenizer=self.tokenizer,
            max_length=self.config.max_length,
            task_type=self.config.task_type,
        )
        
        val_dataset = BertTextDataset(
            texts=X_val,
            labels=y_val,
            tokenizer=self.tokenizer,
            max_length=self.config.max_length,
            task_type=self.config.task_type,
        )
        
        print(f"[Data] Train: {len(train_dataset)}, Val: {len(val_dataset)}")
        return train_dataset, val_dataset
    
    def _compute_metrics(self, eval_pred) -> Dict[str, float]:
        """Вычисляет метрики для валидации"""
        predictions, labels = eval_pred
        
        if self.config.task_type == "multiclass":
            preds = np.argmax(predictions, axis=1)
            metrics = {
                "accuracy": accuracy_score(labels, preds),
                "f1_weighted": f1_score(labels, preds, average="weighted", zero_division=0),
                "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
                "precision": precision_score(labels, preds, average="weighted", zero_division=0),
                "recall": recall_score(labels, preds, average="weighted", zero_division=0),
            }
        elif self.config.task_type == "multilabel":
            probs = 1 / (1 + np.exp(-predictions))  # sigmoid
            preds = (probs >= self.config.threshold).astype(int)
            metrics = {
                "f1_micro": f1_score(labels, preds, average="micro", zero_division=0),
                "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
                "precision_micro": precision_score(labels, preds, average="micro", zero_division=0),
                "recall_micro": recall_score(labels, preds, average="micro", zero_division=0),
            }
        else:  # binary
            if predictions.shape[-1] == 2:
                preds = np.argmax(predictions, axis=1)
                probs = predictions[:, 1]
            else:
                probs = 1 / (1 + np.exp(-predictions.flatten()))  # sigmoid
                preds = (probs >= self.config.threshold).astype(int)
            
            metrics = {
                "accuracy": accuracy_score(labels, preds),
                "f1": f1_score(labels, preds, average="binary", zero_division=0),
                "precision": precision_score(labels, preds, average="binary", zero_division=0),
                "recall": recall_score(labels, preds, average="binary", zero_division=0),
            }
            try:
                metrics["roc_auc"] = roc_auc_score(labels, probs)
            except Exception:
                metrics["roc_auc"] = 0.0
        
        return metrics
    
    def train(
        self,
        train_dataset: BertTextDataset,
        val_dataset: BertTextDataset,
        use_custom_classifier: bool = False,
    ) -> Dict[str, Any]:
        """
        Обучает модель.
        
        Args:
            train_dataset: датасет для обучения
            val_dataset: датасет для валидации
            use_custom_classifier: использовать кастомный классификатор
        
        Returns:
            Dict с результатами обучения
        """
        if self.model is None:
            self._load_model(use_custom_classifier=use_custom_classifier)
        
        run_name = self.config.run_name or f"{self.config.model_key}_{self.config.task_type}"
        output_dir = self.models_dir / f"{run_name}_checkpoints"
        
        # Настройка параметров обучения
        training_args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=self.config.epochs,
            per_device_train_batch_size=self.config.batch_size,
            per_device_eval_batch_size=self.config.batch_size,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            warmup_ratio=self.config.warmup_ratio,
            max_grad_norm=self.config.max_grad_norm,
            logging_dir=str(self.models_dir / f"{run_name}_logs"),
            logging_steps=50,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model=self.config.metric_for_best_model,
            greater_is_better=True,
            fp16=torch.cuda.is_available(),  # FP16 только на GPU
            dataloader_num_workers=0,  # Windows совместимость
            remove_unused_columns=False,  # Для кастомных моделей
        )
        
        # Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=self._compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=self.config.patience)],
        )
        
        print(f"\n[Training] Начало обучения: {run_name}")
        print(f"[Training] Эпох: {self.config.epochs}, Batch size: {self.config.batch_size}")
        print(f"[Training] Learning rate: {self.config.learning_rate}")
        
        # Обучение
        train_result = trainer.train()
        
        # Оценка на валидации
        eval_result = trainer.evaluate()
        
        # Сохранение модели
        self.save_model(run_name)
        
        results = {
            "run_name": run_name,
            "train_loss": train_result.training_loss,
            "eval_metrics": eval_result,
            "model_path": str(self.models_dir / run_name),
        }
        
        print(f"\n[Training] Завершено!")
        print(f"[Training] Метрики: {eval_result}")
        
        return results
    
    def save_model(self, model_name: str):
        """Сохраняет модель, токенизатор и метаданные"""
        save_path = self.models_dir / model_name
        save_path.mkdir(exist_ok=True)
        
        # Сохраняем модель
        if hasattr(self.model, "save_pretrained"):
            self.model.save_pretrained(str(save_path))
        else:
            torch.save(self.model.state_dict(), save_path / "pytorch_model.bin")
        
        # Сохраняем токенизатор
        self.tokenizer.save_pretrained(str(save_path))
        
        # Сохраняем метаданные
        metadata = {
            "model_key": self.config.model_key,
            "model_name": self.model_name,
            "task_type": self.config.task_type,
            "num_labels": self.config.num_labels,
            "max_length": self.config.max_length,
            "threshold": self.config.threshold,
            "use_mean_pooling": self.config.use_mean_pooling,
            "quantized": False,
        }
        
        with open(save_path / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        
        print(f"[Save] Модель сохранена: {save_path}")
    
    def load_model(self, model_name: str):
        """Загружает сохранённую модель"""
        load_path = self.models_dir / model_name
        
        if not load_path.exists():
            raise FileNotFoundError(f"Модель не найдена: {load_path}")
        
        # Загружаем метаданные
        with open(load_path / "metadata.json", "r", encoding="utf-8") as f:
            metadata = json.load(f)
        
        # Обновляем конфигурацию
        self.config.model_key = metadata["model_key"]
        self.config.task_type = metadata["task_type"]
        self.config.num_labels = metadata["num_labels"]
        self.config.max_length = metadata.get("max_length", 256)
        self.config.threshold = metadata.get("threshold", 0.5)
        
        self.model_info = SUPPORTED_MODELS[self.config.model_key]
        self.model_name = self.model_info["name"]
        
        # Загружаем токенизатор
        self.tokenizer = AutoTokenizer.from_pretrained(str(load_path))
        
        # Загружаем модель
        self.model = AutoModelForSequenceClassification.from_pretrained(str(load_path))
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print(f"[Load] Модель загружена: {load_path}")
        return self.model, self.tokenizer
    
    def quantize_model(self, model_name: Optional[str] = None) -> nn.Module:
        """
        Квантует модель для ускорения инференса.
        
        Поддерживает динамическое INT8 квантование для CPU.
        """
        if not _QUANTIZATION_AVAILABLE:
            raise ImportError("PyTorch quantization недоступен")
        
        if model_name:
            self.load_model(model_name)
        
        if self.model is None:
            raise ValueError("Модель не загружена")
        
        print("[Quantization] Применение динамического INT8 квантования...")
        
        # Перемещаем на CPU для квантования
        self.model = self.model.cpu()
        
        # Динамическое квантование Linear слоёв
        quantized_model = torch.quantization.quantize_dynamic(
            self.model,
            {nn.Linear},  # Квантуем только Linear слои
            dtype=torch.qint8,
        )
        
        # Сравнение размеров
        original_size = sum(p.numel() * p.element_size() for p in self.model.parameters())
        quantized_size = sum(
            p.numel() * (1 if hasattr(p, "qscheme") else p.element_size())
            for p in quantized_model.parameters()
        )
        
        print(f"[Quantization] Размер до: {original_size / 1e6:.2f} MB")
        print(f"[Quantization] Размер после: {quantized_size / 1e6:.2f} MB")
        print(f"[Quantization] Сжатие: {original_size / quantized_size:.2f}x")
        
        self.model = quantized_model
        return quantized_model
    
    def save_quantized_model(self, model_name: str):
        """Сохраняет квантованную модель"""
        save_path = self.models_dir / f"{model_name}_quantized"
        save_path.mkdir(exist_ok=True)
        
        # Сохраняем квантованную модель
        torch.save(self.model.state_dict(), save_path / "pytorch_model_quantized.bin")
        
        # Сохраняем токенизатор
        self.tokenizer.save_pretrained(str(save_path))
        
        # Обновляем метаданные
        metadata = {
            "model_key": self.config.model_key,
            "model_name": self.model_name,
            "task_type": self.config.task_type,
            "num_labels": self.config.num_labels,
            "max_length": self.config.max_length,
            "threshold": self.config.threshold,
            "quantized": True,
            "quantize_mode": self.config.quantize_mode,
        }
        
        with open(save_path / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        
        print(f"[Save] Квантованная модель сохранена: {save_path}")
    
    def predict(
        self,
        texts: List[str],
        batch_size: int = 16,
        return_proba: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Предсказание для текстов.
        
        Args:
            texts: список текстов
            batch_size: размер батча
            return_proba: вернуть также вероятности
        
        Returns:
            predictions или (predictions, probabilities)
        """
        if self.model is None or self.tokenizer is None:
            raise ValueError("Модель не загружена")
        
        self.model.eval()
        all_predictions = []
        all_probabilities = []
        
        dataset = BertTextDataset(
            texts=texts,
            labels=[0] * len(texts),  # dummy labels
            tokenizer=self.tokenizer,
            max_length=self.config.max_length,
            task_type=self.config.task_type,
        )
        
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                
                # token_type_ids может отсутствовать для некоторых моделей
                kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
                if "token_type_ids" in batch:
                    kwargs["token_type_ids"] = batch["token_type_ids"].to(self.device)
                
                outputs = self.model(**kwargs)
                logits = outputs.logits if hasattr(outputs, "logits") else outputs["logits"]
                
                if self.config.task_type == "multiclass":
                    probs = torch.softmax(logits, dim=-1)
                    preds = torch.argmax(probs, dim=-1)
                elif self.config.task_type == "multilabel":
                    probs = torch.sigmoid(logits)
                    preds = (probs >= self.config.threshold).int()
                else:  # binary
                    if logits.shape[-1] == 2:
                        probs = torch.softmax(logits, dim=-1)[:, 1]
                        preds = torch.argmax(logits, dim=-1)
                    else:
                        probs = torch.sigmoid(logits.flatten())
                        preds = (probs >= self.config.threshold).int()
                
                all_predictions.append(preds.cpu().numpy())
                all_probabilities.append(probs.cpu().numpy())
        
        predictions = np.concatenate(all_predictions, axis=0)
        probabilities = np.concatenate(all_probabilities, axis=0)
        
        if return_proba:
            return predictions, probabilities
        return predictions
    
    def evaluate(
        self,
        texts: List[str],
        labels: Union[List[int], np.ndarray],
        batch_size: int = 16,
    ) -> Dict[str, float]:
        """Оценка модели на тестовых данных"""
        predictions, probabilities = self.predict(
            texts, batch_size=batch_size, return_proba=True
        )
        
        # Формируем eval_pred для compute_metrics
        if self.config.task_type == "multiclass":
            # Для multiclass нужна полная матрица вероятностей
            proba_matrix = probabilities if len(probabilities.shape) > 1 else None
            eval_pred = (proba_matrix, np.array(labels))
        else:
            # Для binary/multilabel используем логиты/пробы
            if len(probabilities.shape) == 1:
                proba_matrix = probabilities.reshape(-1, 1)
            else:
                proba_matrix = probabilities
            eval_pred = (proba_matrix, np.array(labels))
        
        metrics = self._compute_metrics(eval_pred)
        return metrics


def get_best_model_for_russian_text() -> str:
    """
    Возвращает ключ лучшей модели для классификации русского текста.
    
    Рекомендация: RuBERT - лучший баланс качества и скорости для русского языка.
    """
    return "rubert"


def compare_models_info():
    """Выводит сравнительную информацию о моделях"""
    print("\n" + "=" * 80)
    print("СРАВНЕНИЕ МОДЕЛЕЙ ДЛЯ КЛАССИФИКАЦИИ РУССКОГО ТЕКСТА")
    print("=" * 80)
    
    for key, info in SUPPORTED_MODELS.items():
        print(f"\n{key.upper()}: {info['name']}")
        print(f"  Описание: {info['description']}")
        print(f"  Размер: {info['size']}")
        print(f"  Hidden size: {info['hidden_size']}")
        print(f"  Max length: {info['max_length']}")
        print(f"  Нативная поддержка русского: {'Да' if info['is_russian_native'] else 'Нет'}")
    
    print("\n" + "-" * 80)
    print("РЕКОМЕНДАЦИЯ:")
    print("Для классификации русскоязычных новостей рекомендуется RuBERT:")
    print("- Специально предобучен на русских текстах")
    print("- Base-размер обеспечивает хороший баланс качества и скорости")
    print("- Отлично справляется с задачами sentiment analysis")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    compare_models_info()



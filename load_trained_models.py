"""
Модуль для загрузки обученных моделей классификации
Поддерживает все 3 типа задач: бинарная, многоклассовая, многометочная
Поддерживает все типы моделей: классические (.joblib), нейронные PyTorch (.pth), BERT (transformers)
"""

import numpy as np

# Исправление для совместимости с NumPy 2.0+
# np.float был удален в NumPy 2.0, но старые модели могут его использовать
# Применяем monkey-patch ДО всех остальных импортов
if not hasattr(np, 'float'):
    np.float = np.float64
if not hasattr(np, 'int'):
    np.int = np.int_
if not hasattr(np, 'complex'):
    np.complex = np.complex128
if not hasattr(np, 'bool'):
    np.bool = np.bool_

import pandas as pd
import json
import joblib
import pickle
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union, Any
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score,
    hamming_loss, jaccard_score, zero_one_loss
)
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from scipy.sparse import issparse
import warnings
warnings.filterwarnings('ignore')

# Импорт для работы с векторизацией
try:
    from classical_vectorizers import ClassicalVectorizers
    VECTORIZERS_AVAILABLE = True
except ImportError:
    VECTORIZERS_AVAILABLE = False
    print("[WARNING] classical_vectorizers не найден")

# Импорт для работы с классификаторами
try:
    from classical_classifiers import ClassicalClassifiers
    CLASSIFIERS_AVAILABLE = True
except ImportError:
    CLASSIFIERS_AVAILABLE = False
    print("[WARNING] classical_classifiers не найден")

# Импорт для работы с BERT моделями
try:
    from bert_finetuning import BertFinetuner, BertFinetuneConfig
    BERT_AVAILABLE = True
except ImportError:
    BERT_AVAILABLE = False
    print("[WARNING] bert_finetuning не найден")

# Импорт для работы с PyTorch моделями
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False
    print("[WARNING] PyTorch не установлен")

# Импорт для работы с нейронными моделями
try:
    from neural_models import (
        TextCNN, BiRNNAttentionClassifier, EmbeddingPoolingMLP,
        NeuralModelTrainer
    )
    NEURAL_MODELS_AVAILABLE = True
except ImportError:
    NEURAL_MODELS_AVAILABLE = False
    print("[WARNING] neural_models не найден")


class TrainedModelLoader:
    """Класс для загрузки и оценки обученных моделей классификации"""
    
    def __init__(self, models_dir: str = "models"):
        """
        Инициализация загрузчика моделей
        
        Args:
            models_dir: Директория с сохраненными моделями
        """
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
        self.loaded_models = {}
        self.model_metadata = {}
    
    def save_model(
        self,
        model: Any,
        model_name: str,
        task_type: str = "binary",
        vectorizer: Optional[Any] = None,
        label_encoder: Optional[Any] = None,
        metadata: Optional[Dict] = None
    ):
        """
        Сохраняет модель и связанные компоненты
        
        Args:
            model: Обученная модель
            model_name: Имя модели
            task_type: Тип задачи ('binary', 'multiclass', 'multilabel')
            vectorizer: Векторизатор (если используется)
            label_encoder: Кодировщик меток (если используется)
            metadata: Дополнительные метаданные
        """
        model_path = self.models_dir / f"{model_name}.joblib"
        metadata_path = self.models_dir / f"{model_name}_metadata.json"
        
        # Сохраняем модель
        joblib.dump(model, model_path)
        
        # Сохраняем векторизатор если есть
        vectorizer_path = None
        if vectorizer is not None:
            vectorizer_path = self.models_dir / f"{model_name}_vectorizer.joblib"
            joblib.dump(vectorizer, vectorizer_path)
        
        # Сохраняем кодировщик меток если есть
        encoder_path = None
        if label_encoder is not None:
            encoder_path = self.models_dir / f"{model_name}_label_encoder.joblib"
            joblib.dump(label_encoder, encoder_path)
        
        # Сохраняем метаданные
        model_metadata = {
            'model_name': model_name,
            'task_type': task_type,
            'model_type': type(model).__name__,
            'vectorizer_path': str(vectorizer_path) if vectorizer_path else None,
            'encoder_path': str(encoder_path) if encoder_path else None,
            **(metadata or {})
        }
        
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(model_metadata, f, ensure_ascii=False, indent=2)
        
        print(f"[SAVED] Модель сохранена: {model_path}")
        return model_path, metadata_path
    
    def _detect_model_type(self, model_name: str) -> str:
        """
        Определяет тип модели по её имени
        
        Returns:
            'classical', 'neural', или 'bert'
        """
        # Проверяем BERT модель (папка с metadata.json)
        bert_path = self.models_dir / model_name
        if bert_path.is_dir():
            metadata_path = bert_path / "metadata.json"
            if metadata_path.exists():
                return 'bert'
        
        # Проверяем нейронную PyTorch модель (.pth)
        neural_path = self.models_dir / f"{model_name}.pth"
        if neural_path.exists():
            metadata_path = self.models_dir / f"{model_name}_metadata.json"
            if metadata_path.exists():
                return 'neural'
        
        # Проверяем классическую модель (.joblib)
        classical_path = self.models_dir / f"{model_name}.joblib"
        if classical_path.exists():
            return 'classical'
        
        raise FileNotFoundError(f"Модель {model_name} не найдена в {self.models_dir}")
    
    def _load_classical_model(self, model_name: str) -> Dict[str, Any]:
        """Загружает классическую модель (.joblib)"""
        model_path = self.models_dir / f"{model_name}.joblib"
        metadata_path = self.models_dir / f"{model_name}_metadata.json"
        
        if not model_path.exists():
            raise FileNotFoundError(f"Модель {model_name} не найдена: {model_path}")
        
        if not metadata_path.exists():
            raise FileNotFoundError(f"Метаданные для {model_name} не найдены: {metadata_path}")
        
        # Загружаем метаданные
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        # Загружаем модель (с обработкой ошибок совместимости NumPy)
        try:
            model = joblib.load(model_path)
        except (AttributeError, TypeError) as e:
            if 'np.float' in str(e) or 'numpy.float' in str(e):
                # Применяем monkey-patch для совместимости
                if not hasattr(np, 'float'):
                    np.float = np.float64
                if not hasattr(np, 'int'):
                    np.int = np.int_
                if not hasattr(np, 'complex'):
                    np.complex = np.complex128
                if not hasattr(np, 'bool'):
                    np.bool = np.bool_
                # Пытаемся загрузить снова
                model = joblib.load(model_path)
            else:
                raise
        
        # Загружаем векторизатор если есть
        vectorizer = None
        if metadata.get('vectorizer_path') and Path(metadata['vectorizer_path']).exists():
            try:
                vectorizer = joblib.load(metadata['vectorizer_path'])
            except (AttributeError, TypeError) as e:
                if 'np.float' in str(e) or 'numpy.float' in str(e):
                    # Применяем monkey-patch для совместимости
                    if not hasattr(np, 'float'):
                        np.float = np.float64
                    if not hasattr(np, 'int'):
                        np.int = np.int_
                    if not hasattr(np, 'complex'):
                        np.complex = np.complex128
                    if not hasattr(np, 'bool'):
                        np.bool = np.bool_
                    vectorizer = joblib.load(metadata['vectorizer_path'])
                else:
                    raise
        
        # Загружаем кодировщик меток если есть
        label_encoder = None
        if metadata.get('encoder_path') and Path(metadata['encoder_path']).exists():
            try:
                label_encoder = joblib.load(metadata['encoder_path'])
            except (AttributeError, TypeError) as e:
                if 'np.float' in str(e) or 'numpy.float' in str(e):
                    # Применяем monkey-patch для совместимости
                    if not hasattr(np, 'float'):
                        np.float = np.float64
                    if not hasattr(np, 'int'):
                        np.int = np.int_
                    if not hasattr(np, 'complex'):
                        np.complex = np.complex128
                    if not hasattr(np, 'bool'):
                        np.bool = np.bool_
                    label_encoder = joblib.load(metadata['encoder_path'])
                else:
                    raise
        
        result = {
            'model': model,
            'vectorizer': vectorizer,
            'label_encoder': label_encoder,
            'metadata': metadata,
            'task_type': metadata.get('task_type', 'binary'),
            'model_type': 'classical'
        }
        
        return result
    
    def _load_neural_model(self, model_name: str) -> Dict[str, Any]:
        """Загружает нейронную PyTorch модель (.pth)"""
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch не установлен. Установите: pip install torch")
        
        model_path = self.models_dir / f"{model_name}.pth"
        metadata_path = self.models_dir / f"{model_name}_metadata.json"
        
        if not model_path.exists():
            raise FileNotFoundError(f"Модель {model_name} не найдена: {model_path}")
        
        if not metadata_path.exists():
            raise FileNotFoundError(f"Метаданные для {model_name} не найдены: {metadata_path}")
        
        # Загружаем метаданные
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        # Загружаем модель (только state_dict, нужно будет создать архитектуру)
        model_state = torch.load(model_path, map_location='cpu')
        
        # Загружаем кодировщик меток если есть
        label_encoder = None
        encoder_path = self.models_dir / f"{model_name}_label_encoder.joblib"
        if encoder_path.exists():
            label_encoder = joblib.load(encoder_path)
        
        result = {
            'model': model_state,  # state_dict, не полная модель
            'model_state_dict': model_state,
            'label_encoder': label_encoder,
            'metadata': metadata,
            'task_type': metadata.get('task_type', 'binary'),
            'model_type': 'neural',
            'model_class': metadata.get('model_type', 'Unknown'),
            'word_to_idx': metadata.get('word_to_idx'),  # Сохраняем word_to_idx для векторизации
            'config': metadata.get('config', {}),  # Сохраняем config для восстановления архитектуры
            'vocab_size': metadata.get('vocab_size'),
            'num_classes': metadata.get('num_classes', 2)
        }
        
        return result
    
    def _restore_neural_model(self, model_data: Dict[str, Any]) -> nn.Module:
        """Восстанавливает архитектуру нейронной модели из метаданных"""
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch не установлен")
        
        # Используем существующую логику из predict_text
        config = model_data.get('config', {})
        word_to_idx = model_data.get('word_to_idx')
        vocab_size = model_data.get('vocab_size')
        num_classes = model_data.get('num_classes', 2)
        model_class_name = model_data.get('model_class', 'Unknown')
        
        if word_to_idx is None:
            raise ValueError("word_to_idx не найден в метаданных модели")
        
        # Импортируем классы моделей
        try:
            from neural_models import (
                EmbeddingPoolingMLP, TextCNN, BiRNNAttentionClassifier,
                LSTMClassifier, GRUClassifier, CNNLSTMClassifier
            )
        except ImportError:
            raise ImportError("Не удалось импортировать классы моделей из neural_models")
        
        # Определяем архитектуру из config или model_class
        arch = config.get('arch', '').lower() if config else ''
        if not arch:
            # Пытаемся определить по имени класса
            if 'MLP' in model_class_name or 'EmbeddingPooling' in model_class_name:
                arch = 'mlp_pool'
            elif 'CNN' in model_class_name and 'LSTM' in model_class_name:
                arch = 'cnn_lstm'
            elif 'CNN' in model_class_name or 'TextCNN' in model_class_name:
                arch = 'kim_cnn'
            elif 'BiRNN' in model_class_name or 'Attention' in model_class_name:
                arch = 'birnn_attention'
            elif 'LSTM' in model_class_name:
                arch = 'lstm'
            elif 'GRU' in model_class_name:
                arch = 'gru'
            else:
                arch = 'birnn_attention'  # По умолчанию
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Создаем модель в зависимости от архитектуры
        if arch == 'mlp_pool':
            embedding_dim = config.get('embedding_dim', 128)
            hidden_dims = config.get('mlp_hidden', [512, 256])
            pooling = config.get('pooling', 'mean')
            dropout = config.get('dropout', 0.3)
            
            model = EmbeddingPoolingMLP(
                vocab_size=vocab_size or len(word_to_idx),
                embedding_dim=embedding_dim,
                hidden_dims=hidden_dims,
                pooling=pooling,
                num_classes=num_classes,
                dropout=dropout
            )
        elif arch == 'kim_cnn':
            embedding_dim = config.get('embedding_dim', 128)
            num_filters = config.get('num_filters', 100)
            filter_sizes = config.get('filter_sizes', [3, 4, 5])
            dropout = config.get('dropout', 0.5)
            
            model = TextCNN(
                vocab_size=vocab_size or len(word_to_idx),
                embedding_dim=embedding_dim,
                num_filters=num_filters,
                filter_sizes=filter_sizes,
                num_classes=num_classes,
                dropout=dropout
            )
        elif arch in ['birnn_attention', 'birnn']:
            embedding_dim = config.get('embedding_dim', 128)
            hidden_dim = config.get('rnn_hidden', 256)
            num_layers = config.get('rnn_layers', 1)
            dropout = config.get('dropout', 0.3)
            rnn_type = config.get('rnn_type', 'lstm')
            
            model = BiRNNAttentionClassifier(
                vocab_size=vocab_size or len(word_to_idx),
                embedding_dim=embedding_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                num_classes=num_classes,
                dropout=dropout,
                rnn_type=rnn_type
            )
        elif arch == 'lstm':
            embedding_dim = config.get('embedding_dim', 128)
            hidden_dim = config.get('rnn_hidden', 256)
            num_layers = config.get('rnn_layers', 2)
            dropout = config.get('dropout', 0.3)
            bidirectional = config.get('bidirectional', False)
            
            model = LSTMClassifier(
                vocab_size=vocab_size or len(word_to_idx),
                embedding_dim=embedding_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                num_classes=num_classes,
                dropout=dropout,
                bidirectional=bidirectional
            )
        elif arch == 'gru':
            embedding_dim = config.get('embedding_dim', 128)
            hidden_dim = config.get('rnn_hidden', 256)
            num_layers = config.get('rnn_layers', 2)
            dropout = config.get('dropout', 0.3)
            bidirectional = config.get('bidirectional', False)
            
            model = GRUClassifier(
                vocab_size=vocab_size or len(word_to_idx),
                embedding_dim=embedding_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                num_classes=num_classes,
                dropout=dropout,
                bidirectional=bidirectional
            )
        elif arch == 'cnn_lstm':
            embedding_dim = config.get('embedding_dim', 128)
            num_filters = config.get('num_filters', 100)
            filter_sizes = config.get('filter_sizes', [3, 4, 5])
            lstm_hidden = config.get('rnn_hidden', 256)
            num_layers = config.get('rnn_layers', 2)
            dropout = config.get('dropout', 0.3)
            
            model = CNNLSTMClassifier(
                vocab_size=vocab_size or len(word_to_idx),
                embedding_dim=embedding_dim,
                num_filters=num_filters,
                filter_sizes=filter_sizes,
                lstm_hidden=lstm_hidden,
                num_layers=num_layers,
                num_classes=num_classes,
                dropout=dropout
            )
        else:
            raise ValueError(f"Неизвестная архитектура: {arch}")
        
        # Загружаем веса
        model.load_state_dict(model_data['model_state_dict'])
        model = model.to(device)
        model.eval()
        
        return model
    
    def _texts_to_sequences(self, texts: List[str], word_to_idx: Dict[str, int], max_length: int = 512) -> np.ndarray:
        """Преобразует тексты в последовательности индексов"""
        sequences = []
        unk_idx = word_to_idx.get('<UNK>', 1)
        pad_idx = word_to_idx.get('<PAD>', 0)
        
        for text in texts:
            words = str(text).lower().split()
            seq = [word_to_idx.get(word, unk_idx) for word in words[:max_length]]
            # Padding
            if len(seq) < max_length:
                seq.extend([pad_idx] * (max_length - len(seq)))
            sequences.append(seq)
        
        return np.array(sequences)
    
    def _load_bert_model(self, model_name: str) -> Dict[str, Any]:
        """Загружает BERT модель (transformers)"""
        if not BERT_AVAILABLE:
            raise ImportError("bert_finetuning не найден")
        
        model_path = self.models_dir / model_name
        metadata_path = model_path / "metadata.json"
        
        if not model_path.exists() or not model_path.is_dir():
            raise FileNotFoundError(f"BERT модель {model_name} не найдена: {model_path}")
        
        if not metadata_path.exists():
            raise FileNotFoundError(f"Метаданные для {model_name} не найдены: {metadata_path}")
        
        # Загружаем метаданные
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        # Загружаем модель через BertFinetuner
        config = BertFinetuneConfig(
            model_key=metadata.get('model_key', 'rubert'),
            task_type=metadata.get('task_type', 'binary'),
            num_labels=metadata.get('num_labels', 2),
            max_length=metadata.get('max_length', 256),
            threshold=metadata.get('threshold', 0.5),
            output_dir=str(self.models_dir)
        )
        
        finetuner = BertFinetuner(config)
        model, tokenizer = finetuner.load_model(model_name)
        
        result = {
            'model': model,
            'tokenizer': tokenizer,
            'finetuner': finetuner,
            'metadata': metadata,
            'task_type': metadata.get('task_type', 'binary'),
            'model_type': 'bert'
        }
        
        return result
    
    def load_model(self, model_name: str) -> Dict[str, Any]:
        """
        Универсальный метод загрузки модели (автоматически определяет тип)
        
        Args:
            model_name: Имя модели (без расширения для classical/neural, имя папки для BERT)
            
        Returns:
            Словарь с моделью и метаданными
        """
        # Определяем тип модели
        model_type = self._detect_model_type(model_name)
        
        # Загружаем в зависимости от типа
        if model_type == 'classical':
            result = self._load_classical_model(model_name)
        elif model_type == 'neural':
            result = self._load_neural_model(model_name)
        elif model_type == 'bert':
            result = self._load_bert_model(model_name)
        else:
            raise ValueError(f"Неизвестный тип модели: {model_type}")
        
        # Сохраняем в кэш
        self.loaded_models[model_name] = result
        self.model_metadata[model_name] = result['metadata']
        
        print(f"[LOADED] Модель загружена: {model_name} (тип: {model_type}, задача: {result['task_type']})")
        return result
    
    def list_available_models(self) -> Dict[str, List[str]]:
        """
        Возвращает список всех доступных моделей по типам
        
        Returns:
            Словарь с ключами: 'classical', 'neural', 'bert'
        """
        models = {
            'classical': [],
            'neural': [],
            'bert': []
        }
        
        # Классические модели (.joblib)
        for file in self.models_dir.glob("*.joblib"):
            if "_vectorizer" not in file.name and "_label_encoder" not in file.name:
                model_name = file.stem
                models['classical'].append(model_name)
        
        # Нейронные PyTorch модели (.pth)
        for file in self.models_dir.glob("*.pth"):
            model_name = file.stem
            # Проверяем наличие метаданных
            metadata_path = self.models_dir / f"{model_name}_metadata.json"
            if metadata_path.exists():
                models['neural'].append(model_name)
        
        # BERT модели (папки с metadata.json)
        for item in self.models_dir.iterdir():
            if item.is_dir() and not item.name.endswith('_checkpoints') and not item.name.endswith('_logs'):
                metadata_path = item / "metadata.json"
                if metadata_path.exists():
                    models['bert'].append(item.name)
        
        return {k: sorted(v) for k, v in models.items()}
    
    def list_all_models(self) -> List[str]:
        """Возвращает список всех доступных моделей (всех типов)"""
        all_models = []
        models_by_type = self.list_available_models()
        for model_type, models in models_by_type.items():
            for model_name in models:
                all_models.append(f"{model_name} ({model_type})")
        return sorted(all_models)
    
    def compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None,
        task_type: str = "binary"
    ) -> Dict[str, float]:
        """
        Вычисляет метрики в зависимости от типа задачи
        
        Args:
            y_true: Истинные метки
            y_pred: Предсказанные метки
            y_pred_proba: Вероятности классов (опционально)
            task_type: Тип задачи ('binary', 'multiclass', 'multilabel')
            
        Returns:
            Словарь с метриками
        """
        metrics = {}
        
        if task_type == "binary":
            # Бинарная классификация
            metrics['accuracy'] = accuracy_score(y_true, y_pred)
            metrics['precision'] = precision_score(y_true, y_pred, average='binary', zero_division=0)
            metrics['recall'] = recall_score(y_true, y_pred, average='binary', zero_division=0)
            metrics['f1'] = f1_score(y_true, y_pred, average='binary', zero_division=0)
            
            if y_pred_proba is not None:
                try:
                    if y_pred_proba.ndim == 1:
                        metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
                    else:
                        metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba[:, 1])
                except:
                    metrics['roc_auc'] = None
        
        elif task_type == "multiclass":
            # Многоклассовая классификация
            metrics['accuracy'] = accuracy_score(y_true, y_pred)
            metrics['precision'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
            metrics['recall'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
            metrics['f1'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
            metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
            metrics['f1_micro'] = f1_score(y_true, y_pred, average='micro', zero_division=0)
            
            if y_pred_proba is not None:
                try:
                    n_classes = len(np.unique(y_true))
                    if n_classes == 2:
                        metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba[:, 1])
                    else:
                        metrics['roc_auc'] = roc_auc_score(
                            y_true, y_pred_proba, multi_class='ovr', average='weighted'
                        )
                except:
                    metrics['roc_auc'] = None
        
        elif task_type == "multilabel":
            # Многометочная классификация
            metrics['accuracy'] = accuracy_score(y_true, y_pred)
            metrics['hamming_loss'] = hamming_loss(y_true, y_pred)
            metrics['jaccard_score'] = jaccard_score(y_true, y_pred, average='weighted', zero_division=0)
            metrics['zero_one_loss'] = zero_one_loss(y_true, y_pred)
            metrics['precision'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
            metrics['recall'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
            metrics['f1'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
            metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
            metrics['f1_micro'] = f1_score(y_true, y_pred, average='micro', zero_division=0)
        
        return metrics
    
    def evaluate_model(
        self,
        model_name: str,
        X_test: Optional[Union[np.ndarray, List[str]]] = None,
        y_test: Optional[np.ndarray] = None,
        texts: Optional[List[str]] = None,
        return_proba: bool = True
    ) -> Dict[str, Any]:
        """
        Оценивает загруженную модель на тестовых данных (поддерживает все типы моделей)
        
        Args:
            model_name: Имя модели
            X_test: Тестовые признаки (для классических моделей)
            y_test: Тестовые метки
            texts: Тексты для тестирования (для BERT моделей)
            return_proba: Возвращать ли вероятности
            
        Returns:
            Словарь с результатами оценки
        """
        if model_name not in self.loaded_models:
            self.load_model(model_name)
        
        model_data = self.loaded_models[model_name]
        model_type = model_data.get('model_type', 'classical')
        task_type = model_data['task_type']
        
        if y_test is None:
            raise ValueError("Необходимо предоставить y_test")
        
        # Предсказания в зависимости от типа модели
        if model_type == 'bert':
            # BERT модель - используем texts
            if texts is None:
                raise ValueError("Для BERT моделей необходимо предоставить texts")
            
            finetuner = model_data['finetuner']
            predictions, probabilities = finetuner.predict(
                texts=texts,
                batch_size=16,
                return_proba=return_proba
            )
            y_pred = predictions
            y_pred_proba = probabilities if return_proba else None
            
        elif model_type == 'neural':
            # Нейронная PyTorch модель - требует X_test
            if X_test is None:
                raise ValueError("Для нейронных моделей необходимо предоставить X_test")
            
            # Для нейронных моделей нужна полная модель, не только state_dict
            # Это требует дополнительной логики создания архитектуры
            raise NotImplementedError(
                "Оценка нейронных PyTorch моделей требует полной модели. "
                "Используйте compare_models с текстами или загрузите модель через neural_models.py"
            )
            
        else:
            # Классическая модель - используем X_test
            if X_test is None:
                raise ValueError("Для классических моделей необходимо предоставить X_test")
            
            model = model_data['model']
            
            # Предсказания
            y_pred = model.predict(X_test)
            
            # Вероятности (если доступны)
            y_pred_proba = None
            if return_proba:
                try:
                    if hasattr(model, 'predict_proba'):
                        y_pred_proba = model.predict_proba(X_test)
                    elif hasattr(model, 'decision_function'):
                        decision_scores = model.decision_function(X_test)
                        if decision_scores.ndim == 1:
                            from scipy.special import expit
                            y_pred_proba = np.column_stack([
                                1 - expit(decision_scores),
                                expit(decision_scores)
                            ])
                except Exception as e:
                    print(f"[WARNING] Не удалось получить вероятности: {e}")
        
        # Вычисление метрик
        metrics = self.compute_metrics(y_test, y_pred, y_pred_proba, task_type)
        
        # Матрица ошибок (не поддерживается для multilabel)
        cm = None
        if task_type != "multilabel":
            try:
                cm = confusion_matrix(y_test, y_pred)
                cm = cm.tolist()
            except:
                cm = None
        else:
            # Для multilabel можно использовать другие метрики
            cm = None
        
        # Отчет о классификации
        try:
            if task_type == "multilabel":
                # Для multilabel используем специальный формат
                report = classification_report(
                    y_test, y_pred, 
                    output_dict=True, 
                    zero_division=0,
                    target_names=[f"Label_{i}" for i in range(y_test.shape[1])] if y_test.ndim > 1 else None
                )
            else:
                report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        except Exception as e:
            print(f"[WARNING] Не удалось создать отчет о классификации: {e}")
            report = None
        
        results = {
            'model_name': model_name,
            'model_type': model_type,
            'task_type': task_type,
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'confusion_matrix': cm,
            'classification_report': report
        }
        
        return results
    
    def predict_text(
        self,
        model_name: str,
        text: str,
        return_proba: bool = True
    ) -> Dict[str, Any]:
        """
        Предсказывает класс для текста (поддерживает все типы моделей)
        
        Args:
            model_name: Имя модели
            text: Текст для классификации
            return_proba: Возвращать ли вероятности
            
        Returns:
            Словарь с предсказанием
        """
        if model_name not in self.loaded_models:
            self.load_model(model_name)
        
        model_data = self.loaded_models[model_name]
        model_type = model_data.get('model_type', 'classical')
        task_type = model_data['task_type']
        
        # Предсказание в зависимости от типа модели
        if model_type == 'bert':
            # BERT модель
            finetuner = model_data['finetuner']
            predictions, probabilities = finetuner.predict(
                texts=[text],
                batch_size=1,
                return_proba=return_proba
            )
            y_pred = predictions[0] if len(predictions) > 0 else predictions
            y_pred_proba = probabilities[0] if return_proba and probabilities is not None else None
            label_encoder = None  # BERT модели обычно не используют label_encoder
            
        elif model_type == 'neural':
            # Нейронная PyTorch модель - требует векторизации
            word_to_idx = model_data.get('word_to_idx')
            config = model_data.get('config', {})
            model_state_dict = model_data['model_state_dict']
            label_encoder = model_data.get('label_encoder')
            
            if word_to_idx is None:
                raise ValueError(
                    f"word_to_idx не найден в метаданных модели {model_name}. "
                    f"Модель должна быть сохранена с word_to_idx."
                )
            
            # Импортируем классы моделей
            try:
                from neural_models import (
                    EmbeddingPoolingMLP, TextCNN, BiRNNAttentionClassifier,
                    LSTMClassifier, GRUClassifier, CNNLSTMClassifier
                )
            except ImportError:
                raise ImportError("Не удалось импортировать классы моделей из neural_models")
            
            # Восстанавливаем модель из state_dict
            model_class_name = model_data.get('model_class', 'Unknown')
            vocab_size = model_data.get('vocab_size')
            num_classes = model_data.get('num_classes', 2)
            
            # Определяем архитектуру из config или model_class
            arch = config.get('arch', '').lower() if config else ''
            if not arch:
                # Пытаемся определить по имени класса
                if 'MLP' in model_class_name or 'EmbeddingPooling' in model_class_name:
                    arch = 'mlp_pool'
                elif 'CNN' in model_class_name and 'LSTM' in model_class_name:
                    arch = 'cnn_lstm'
                elif 'CNN' in model_class_name or 'TextCNN' in model_class_name:
                    arch = 'kim_cnn'
                elif 'BiRNN' in model_class_name or 'Attention' in model_class_name:
                    arch = 'birnn_attention'
                elif 'LSTM' in model_class_name:
                    arch = 'lstm'
                elif 'GRU' in model_class_name:
                    arch = 'gru'
                else:
                    arch = 'birnn_attention'  # По умолчанию
            
            # Создаем модель в зависимости от архитектуры
            if arch == 'mlp_pool':
                embedding_dim = config.get('embedding_dim', 128)
                hidden_dims = config.get('mlp_hidden', [512, 256])
                pooling = config.get('pooling', 'mean')
                dropout = config.get('dropout', 0.3)
                max_length = config.get('max_length', 512)
                
                model = EmbeddingPoolingMLP(
                    vocab_size=vocab_size or len(word_to_idx),
                    embedding_dim=embedding_dim,
                    hidden_dims=hidden_dims,
                    pooling=pooling,
                    num_classes=num_classes,
                    dropout=dropout
                )
            elif arch == 'kim_cnn':
                embedding_dim = config.get('embedding_dim', 128)
                num_filters = config.get('num_filters', 100)
                filter_sizes = config.get('filter_sizes', [3, 4, 5])
                dropout = config.get('dropout', 0.5)
                
                model = TextCNN(
                    vocab_size=vocab_size or len(word_to_idx),
                    embedding_dim=embedding_dim,
                    num_filters=num_filters,
                    filter_sizes=filter_sizes,
                    num_classes=num_classes,
                    dropout=dropout
                )
            elif arch in ['birnn_attention', 'birnn']:
                embedding_dim = config.get('embedding_dim', 128)
                hidden_dim = config.get('rnn_hidden', 256)
                num_layers = config.get('rnn_layers', 1)
                dropout = config.get('dropout', 0.3)
                rnn_type = config.get('rnn_type', 'lstm')
                
                model = BiRNNAttentionClassifier(
                    vocab_size=vocab_size or len(word_to_idx),
                    embedding_dim=embedding_dim,
                    hidden_dim=hidden_dim,
                    num_layers=num_layers,
                    num_classes=num_classes,
                    dropout=dropout,
                    rnn_type=rnn_type
                )
            elif arch == 'lstm':
                embedding_dim = config.get('embedding_dim', 128)
                hidden_dim = config.get('rnn_hidden', 256)
                num_layers = config.get('rnn_layers', 2)
                dropout = config.get('dropout', 0.3)
                bidirectional = config.get('bidirectional', False)
                
                model = LSTMClassifier(
                    vocab_size=vocab_size or len(word_to_idx),
                    embedding_dim=embedding_dim,
                    hidden_dim=hidden_dim,
                    num_layers=num_layers,
                    num_classes=num_classes,
                    dropout=dropout,
                    bidirectional=bidirectional
                )
            elif arch == 'gru':
                embedding_dim = config.get('embedding_dim', 128)
                hidden_dim = config.get('rnn_hidden', 256)
                num_layers = config.get('rnn_layers', 2)
                dropout = config.get('dropout', 0.3)
                bidirectional = config.get('bidirectional', False)
                
                model = GRUClassifier(
                    vocab_size=vocab_size or len(word_to_idx),
                    embedding_dim=embedding_dim,
                    hidden_dim=hidden_dim,
                    num_layers=num_layers,
                    num_classes=num_classes,
                    dropout=dropout,
                    bidirectional=bidirectional
                )
            elif arch == 'cnn_lstm':
                embedding_dim = config.get('embedding_dim', 128)
                num_filters = config.get('num_filters', 100)
                filter_sizes = config.get('filter_sizes', [3, 4, 5])
                lstm_hidden = config.get('rnn_hidden', 256)
                num_layers = config.get('rnn_layers', 2)
                dropout = config.get('dropout', 0.3)
                
                model = CNNLSTMClassifier(
                    vocab_size=vocab_size or len(word_to_idx),
                    embedding_dim=embedding_dim,
                    num_filters=num_filters,
                    filter_sizes=filter_sizes,
                    lstm_hidden=lstm_hidden,
                    num_layers=num_layers,
                    num_classes=num_classes,
                    dropout=dropout
                )
            else:
                raise ValueError(f"Неизвестная архитектура: {arch}")
            
            # Загружаем веса модели
            model.load_state_dict(model_state_dict)
            model.eval()
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = model.to(device)
            
            # Векторизуем текст
            max_length = config.get('max_length', 512)
            
            def texts_to_sequences(texts, word_to_idx, max_length):
                """Преобразует тексты в последовательности индексов"""
                sequences = []
                for text in texts:
                    words = str(text).lower().split()
                    seq = [word_to_idx.get(word, word_to_idx.get('<UNK>', 1)) for word in words[:max_length]]
                    # Padding
                    if len(seq) < max_length:
                        seq.extend([word_to_idx.get('<PAD>', 0)] * (max_length - len(seq)))
                    sequences.append(seq)
                return np.array(sequences)
            
            X_text = texts_to_sequences([text], word_to_idx, max_length)
            X_tensor = torch.from_numpy(X_text).long().to(device)
            
            # Предсказание
            with torch.no_grad():
                output = model(X_tensor)
                
                # Определяем тип задачи
                threshold = config.get('threshold', 0.5)
                
                if task_type == 'multilabel':
                    # Многометочная классификация
                    probs = torch.sigmoid(output).cpu().numpy()[0]
                    y_pred = (probs >= threshold).astype(int)
                    y_pred_proba = probs if return_proba else None
                elif task_type == 'binary':
                    # Бинарная классификация
                    # Проверяем размерность выхода
                    if output.dim() == 2 and output.size(1) == 1:
                        # Один выход - используем sigmoid
                        probs = torch.sigmoid(output).cpu().numpy()[0, 0]
                        y_pred = 1 if probs >= threshold else 0
                        # Для совместимости создаем массив вероятностей для обоих классов
                        y_pred_proba = np.array([1 - probs, probs]) if return_proba else None
                    else:
                        # Два выхода - используем softmax
                        probs = torch.softmax(output, dim=1).cpu().numpy()[0]
                        y_pred = np.argmax(probs)
                        y_pred_proba = probs if return_proba else None
                else:
                    # Многоклассовая классификация
                    probs = torch.softmax(output, dim=1).cpu().numpy()[0]
                    y_pred = np.argmax(probs)
                    y_pred_proba = probs if return_proba else None
            
        else:
            # Классическая модель
            model = model_data['model']
            vectorizer = model_data['vectorizer']
            label_encoder = model_data.get('label_encoder')
            
            if vectorizer is None:
                raise ValueError("Векторизатор не найден. Модель должна быть сохранена с векторизатором.")
            
            # Векторизуем текст
            if hasattr(vectorizer, 'transform'):
                X_text = vectorizer.transform([text])
            elif hasattr(vectorizer, 'tfidf_vectorization'):
                # Используем ClassicalVectorizers
                temp_vec = ClassicalVectorizers(texts=[text])
                X_text, _, _ = temp_vec.tfidf_vectorization()
            else:
                raise ValueError("Не удалось векторизовать текст")
            
            if issparse(X_text):
                X_text = X_text.toarray()
            
            # Предсказание
            y_pred = model.predict(X_text)[0]
            
            # Вероятности
            y_pred_proba = None
            if return_proba:
                try:
                    if hasattr(model, 'predict_proba'):
                        y_pred_proba = model.predict_proba(X_text)[0]
                except:
                    pass
        
        # Декодирование меток если есть кодировщик
        if label_encoder is not None:
            if hasattr(label_encoder, 'inverse_transform'):
                if task_type == "multilabel":
                    # Для многометочной классификации
                    if hasattr(label_encoder, 'classes_'):
                        predicted_labels = [
                            label_encoder.classes_[i] 
                            for i, val in enumerate(y_pred) if val == 1
                        ]
                    else:
                        predicted_labels = y_pred
                else:
                    predicted_labels = label_encoder.inverse_transform([y_pred])[0]
            else:
                predicted_labels = y_pred
        else:
            predicted_labels = y_pred
        
        result = {
            'text': text,
            'prediction': predicted_labels,
            'prediction_raw': y_pred,
            'probabilities': y_pred_proba.tolist() if y_pred_proba is not None else None,
            'task_type': task_type,
            'model_type': model_type
        }
        
        return result
    
    def predict_batch(
        self,
        model_name: str,
        texts: List[str],
        return_proba: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Предсказывает классы для списка текстов (интерактивная функция)
        
        Args:
            model_name: Имя модели
            texts: Список текстов
            return_proba: Возвращать ли вероятности
            
        Returns:
            Список словарей с предсказаниями
        """
        results = []
        for text in texts:
            result = self.predict_text(model_name, text, return_proba)
            results.append(result)
        return results
    
    def interactive_classify(
        self,
        model_name: str,
        text: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Интерактивная функция классификации текста
        
        Args:
            model_name: Имя модели
            text: Текст для классификации (если None, запрашивается у пользователя)
            
        Returns:
            Словарь с результатами классификации
        """
        if text is None:
            text = input("Введите текст для классификации: ")
        
        result = self.predict_text(model_name, text, return_proba=True)
        
        print("\n" + "="*60)
        print("РЕЗУЛЬТАТЫ КЛАССИФИКАЦИИ")
        print("="*60)
        print(f"Текст: {text[:100]}..." if len(text) > 100 else f"Текст: {text}")
        print(f"Тип задачи: {result['task_type']}")
        print(f"Предсказание: {result['prediction']}")
        
        if result['probabilities'] is not None:
            print("\nВероятности:")
            if isinstance(result['probabilities'], list):
                for i, prob in enumerate(result['probabilities']):
                    print(f"  Класс {i}: {prob:.4f}")
            else:
                print(f"  Вероятность: {result['probabilities']:.4f}")
        
        return result
    
    def compare_models(
        self,
        model_names: Optional[List[str]] = None,
        texts: Optional[List[str]] = None,
        labels: Optional[np.ndarray] = None,
        return_dataframe: bool = True
    ) -> Union[pd.DataFrame, Dict[str, Dict[str, float]]]:
        """
        Сравнивает несколько моделей на одном тестовом наборе
        
        Args:
            model_names: Список имен моделей для сравнения (если None, сравнивает все доступные)
            texts: Список текстов для тестирования
            labels: Истинные метки
            return_dataframe: Вернуть результат как DataFrame или словарь
            
        Returns:
            DataFrame или словарь с метриками для каждой модели
        """
        if model_names is None:
            # Загружаем все доступные модели
            all_models = self.list_available_models()
            model_names = []
            for model_type, models in all_models.items():
                model_names.extend(models)
        
        if not model_names:
            raise ValueError("Не найдено моделей для сравнения")
        
        if texts is None or labels is None:
            raise ValueError("Необходимо предоставить texts и labels для сравнения")
        
        comparison_results = {}
        
        print(f"\n[COMPARE] Сравнение {len(model_names)} моделей на {len(texts)} примерах")
        print("=" * 80)
        
        for model_name in model_names:
            try:
                print(f"\n[COMPARE] Оценка модели: {model_name}")
                
                # Загружаем модель если еще не загружена
                if model_name not in self.loaded_models:
                    self.load_model(model_name)
                
                model_data = self.loaded_models[model_name]
                model_type = model_data.get('model_type', 'unknown')
                
                # Получаем предсказания в зависимости от типа модели
                if model_type == 'bert':
                    # BERT модель
                    finetuner = model_data['finetuner']
                    predictions, probabilities = finetuner.predict(
                        texts=texts,
                        batch_size=16,
                        return_proba=True
                    )
                    y_pred = predictions
                    y_pred_proba = probabilities
                    
                elif model_type == 'neural':
                    # Нейронная PyTorch модель - требует векторизации текстов
                    word_to_idx = model_data.get('word_to_idx')
                    if word_to_idx is None:
                        print(f"[WARNING] word_to_idx не найден для модели {model_name}")
                        continue
                    
                    # Восстанавливаем архитектуру модели
                    try:
                        model = self._restore_neural_model(model_data)
                    except Exception as e:
                        print(f"[ERROR] Не удалось восстановить модель {model_name}: {e}")
                        continue
                    
                    # Векторизуем тексты
                    config = model_data.get('config', {})
                    max_length = config.get('max_length', 512)
                    X_text = self._texts_to_sequences(texts, word_to_idx, max_length)
                    
                    # Преобразуем в тензоры
                    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                    is_mlp = model_data.get('model_class', '').lower().startswith('mlp') or 'mlp' in model_data.get('model_class', '').lower()
                    input_dtype = torch.float32 if is_mlp else torch.long
                    X_tensor = torch.from_numpy(X_text).to(input_dtype).to(device)
                    
                    # Делаем предсказания батчами
                    batch_size = 32
                    dataset = TensorDataset(X_tensor)
                    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
                    
                    all_predictions = []
                    all_probabilities = []
                    task_type = model_data.get('task_type', 'binary')
                    threshold = config.get('threshold', 0.5)
                    
                    model.eval()
                    with torch.no_grad():
                        for batch_X, in loader:
                            outputs = model(batch_X)
                            
                            if task_type == 'multilabel':
                                probs = torch.sigmoid(outputs).cpu().numpy()
                                preds = (probs >= threshold).astype(int)
                                all_predictions.append(preds)
                                all_probabilities.append(probs)
                            elif task_type == 'binary':
                                if outputs.dim() == 2 and outputs.size(1) == 1:
                                    probs = torch.sigmoid(outputs).cpu().numpy().flatten()
                                    preds = (probs >= threshold).astype(int)
                                    all_predictions.append(preds)
                                    # Создаем вероятности для обоих классов
                                    probs_2d = np.column_stack([1 - probs, probs])
                                    all_probabilities.append(probs_2d)
                                else:
                                    probs = torch.softmax(outputs, dim=1).cpu().numpy()
                                    preds = np.argmax(probs, axis=1)
                                    all_predictions.append(preds)
                                    all_probabilities.append(probs)
                            else:  # multiclass
                                probs = torch.softmax(outputs, dim=1).cpu().numpy()
                                preds = np.argmax(probs, axis=1)
                                all_predictions.append(preds)
                                all_probabilities.append(probs)
                    
                    y_pred = np.concatenate(all_predictions, axis=0)
                    y_pred_proba = np.concatenate(all_probabilities, axis=0) if all_probabilities else None
                    
                elif model_type == 'classical':
                    # Классическая модель
                    model = model_data['model']
                    vectorizer = model_data['vectorizer']
                    
                    if vectorizer is None:
                        print(f"[WARNING] Векторизатор не найден для модели {model_name}")
                        continue
                    
                    # Векторизуем тексты
                    if hasattr(vectorizer, 'transform'):
                        X_text = vectorizer.transform(texts)
                    else:
                        print(f"[WARNING] Не удалось векторизовать тексты для {model_name}")
                        continue
                    
                    if issparse(X_text):
                        X_text = X_text.toarray()
                    
                    # Предсказания
                    y_pred = model.predict(X_text)
                    
                    # Вероятности
                    y_pred_proba = None
                    if hasattr(model, 'predict_proba'):
                        y_pred_proba = model.predict_proba(X_text)
                
                else:
                    print(f"[WARNING] Неизвестный тип модели: {model_type}")
                    continue
                
                # Вычисляем метрики
                task_type = model_data['task_type']
                metrics = self.compute_metrics(
                    y_true=labels,
                    y_pred=y_pred,
                    y_pred_proba=y_pred_proba,
                    task_type=task_type
                )
                
                comparison_results[model_name] = {
                    'model_type': model_type,
                    'task_type': task_type,
                    **metrics
                }
                
                print(f"[COMPARE] {model_name}: F1={metrics.get('f1', 0):.4f}, Accuracy={metrics.get('accuracy', 0):.4f}")
                
            except Exception as e:
                print(f"[ERROR] Ошибка при оценке модели {model_name}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        print("\n" + "=" * 80)
        print("РЕЗУЛЬТАТЫ СРАВНЕНИЯ")
        print("=" * 80)
        
        if return_dataframe and comparison_results:
            # Создаем DataFrame
            rows = []
            for model_name, results in comparison_results.items():
                row = {'model': model_name, **results}
                rows.append(row)
            
            df = pd.DataFrame(rows)
            
            # Сортируем по F1 score
            if 'f1' in df.columns:
                df = df.sort_values('f1', ascending=False)
            
            print("\n" + df.to_string(index=False))
            return df
        else:
            return comparison_results


def main():
    """Основная функция для демонстрации работы модуля"""
    print("="*80)
    print("МОДУЛЬ ЗАГРУЗКИ ОБУЧЕННЫХ МОДЕЛЕЙ КЛАССИФИКАЦИИ")
    print("Поддержка: классические (.joblib), нейронные (.pth), BERT (transformers)")
    print("="*80)
    
    loader = TrainedModelLoader()
    
    # Список доступных моделей по типам
    models_by_type = loader.list_available_models()
    
    total_models = sum(len(models) for models in models_by_type.values())
    
    if total_models == 0:
        print("\n[INFO] Обученные модели не найдены.")
        print("Для использования модуля:")
        print("1. Обучите модель с помощью ClassicalClassifiers, NeuralClassifiers или BertFinetuner")
        print("2. Сохраните модель (автоматически сохраняется при обучении)")
        print("3. Загрузите модель с помощью TrainedModelLoader.load_model()")
        print("\nПример сохранения классической модели:")
        print("""
        from load_trained_models import TrainedModelLoader
        from classical_classifiers import ClassicalClassifiers
        from classical_vectorizers import ClassicalVectorizers
        
        # Обучение модели
        vectorizer = ClassicalVectorizers(texts=texts)
        X, features, _ = vectorizer.tfidf_vectorization(max_features=1000)
        
        classifier = ClassicalClassifiers(X, y)
        result = classifier.logistic_regression()
        model = result['model']
        
        # Сохранение модели
        loader = TrainedModelLoader()
        loader.save_model(
            model=model,
            model_name='logistic_regression_binary',
            task_type='binary',
            vectorizer=vectorizer
        )
        """)
        print("\nПример загрузки и использования:")
        print("""
        # Загрузка модели (автоматически определяет тип)
        loader = TrainedModelLoader()
        model_data = loader.load_model('logistic_regression_binary')
        
        # Интерактивная классификация
        result = loader.predict_text('logistic_regression_binary', text='Ваш текст')
        
        # Оценка на тестовых данных
        results = loader.evaluate_model('logistic_regression_binary', X_test, y_test)
        print(f"Accuracy: {results['metrics']['accuracy']:.4f}")
        
        # Сравнение нескольких моделей
        comparison = loader.compare_models(
            model_names=['model1', 'model2', 'rubert_binary'],
            texts=test_texts,
            labels=y_test
        )
        """)
    else:
        print(f"\n[INFO] Найдено моделей: {total_models}")
        print("\nПо типам:")
        for model_type, models in models_by_type.items():
            if models:
                print(f"  {model_type.upper()}: {len(models)}")
                for model_name in models[:5]:  # Показываем первые 5
                    print(f"    - {model_name}")
                if len(models) > 5:
                    print(f"    ... и еще {len(models) - 5}")
        
        # Демонстрация загрузки моделей разных типов
        print("\n" + "="*80)
        print("[DEMO] Демонстрация загрузки моделей")
        print("="*80)
        
        for model_type, models in models_by_type.items():
            if models:
                model_name = models[0]
                print(f"\n[DEMO] Загрузка {model_type} модели: {model_name}")
                try:
                    model_data = loader.load_model(model_name)
                    print(f"  ✓ Тип задачи: {model_data['task_type']}")
                    print(f"  ✓ Тип модели: {model_data.get('model_type', 'unknown')}")
                    print(f"  ✓ Модель успешно загружена!")
                except Exception as e:
                    print(f"  ✗ Ошибка загрузки: {e}")
                    import traceback
                    traceback.print_exc()
        
        # Демонстрация сравнения моделей (если есть тексты для тестирования)
        print("\n" + "="*80)
        print("[INFO] Для сравнения моделей используйте:")
        print("="*80)
        print("""
        loader = TrainedModelLoader()
        
        # Загрузите тестовые данные
        texts = [...]  # список текстов
        labels = [...]  # истинные метки
        
        # Сравнение всех моделей одного типа задачи
        comparison = loader.compare_models(
            texts=texts,
            labels=labels
        )
        
        # Или сравнение конкретных моделей
        comparison = loader.compare_models(
            model_names=['rubert_binary', 'ria_binary_birnn_attention'],
            texts=texts,
            labels=labels
        )
        
        print(comparison)  # DataFrame с метриками
        """)


if __name__ == "__main__":
    main()


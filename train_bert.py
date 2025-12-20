"""
CLI-скрипт для fine-tuning BERT моделей на задачу классификации русского текста.

Поддерживаемые модели:
- rubert: DeepPavlov/rubert-base-cased (рекомендуется)
- ruroberta: sberbank-ai/ruRoberta-large
- distilbert: distilbert-base-multilingual-cased

Примеры использования:

# Обучение RuBERT на бинарной классификации настроения
python train_bert.py --corpus ria_ru_corpus_with_mood.jsonl --model rubert --task binary

# Обучение с кастомными параметрами
python train_bert.py --corpus ria_ru_corpus_with_mood.jsonl \\
    --model rubert --task binary \\
    --epochs 5 --batch-size 16 --lr 2e-5 \\
    --max-length 256

# Обучение ruRoBERTa (большая модель, требует больше памяти)
python train_bert.py --corpus ria_ru_corpus_with_mood.jsonl \\
    --model ruroberta --task binary --batch-size 8

# Квантование обученной модели
python train_bert.py --quantize-model rubert_binary
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
import joblib

from bert_finetuning import (
    BertFinetuner,
    BertFinetuneConfig,
    SUPPORTED_MODELS,
    compare_models_info,
    get_best_model_for_russian_text,
)


def load_jsonl(
    path: Path,
    text_field: str = "text",
    max_samples: Optional[int] = None,
    encoding: str = "utf-8",
) -> List[Dict[str, Any]]:
    """Загружает данные из JSONL файла"""
    data: List[Dict[str, Any]] = []
    with path.open("r", encoding=encoding) as f:
        for i, line in enumerate(f):
            if max_samples is not None and i >= max_samples:
                break
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            text = d.get(text_field)
            if isinstance(text, str) and text.strip():
                data.append(d)
    return data


def build_binary_labels(values: List[Any], positive_label: str = "positive") -> np.ndarray:
    """Создаёт бинарные метки (0/1)"""
    if all(isinstance(v, (bool, np.bool_)) for v in values):
        return np.array([1 if v else 0 for v in values], dtype=np.int64)
    if all(isinstance(v, (int, np.integer)) for v in values):
        uniq = sorted(set(int(v) for v in values))
        if uniq == [0, 1]:
            return np.array(values, dtype=np.int64)
    
    return np.array([1 if str(v) == positive_label else 0 for v in values], dtype=np.int64)


def build_multiclass_labels(values: List[Any]) -> tuple:
    """Создаёт метки для многоклассовой классификации"""
    le = LabelEncoder()
    y = le.fit_transform([str(v) if v is not None else "unknown" for v in values])
    return y.astype(np.int64), le


def build_multilabel(
    records: List[Dict[str, Any]],
    fields: List[str],
    prefix: bool = True,
) -> tuple:
    """Создаёт метки для multi-label классификации"""
    multilabels: List[List[str]] = []
    for d in records:
        labels: List[str] = []
        for f in fields:
            v = d.get(f)
            if v is None:
                continue
            if isinstance(v, list):
                for item in v:
                    if item is None:
                        continue
                    lab = f"{f}_{item}" if prefix else str(item)
                    labels.append(lab)
            else:
                lab = f"{f}_{v}" if prefix else str(v)
                labels.append(lab)
        multilabels.append([str(x) for x in labels if str(x).strip()])
    
    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform(multilabels).astype(np.int64)
    return y, mlb, multilabels


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tuning BERT моделей для классификации русского текста",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры:
  python train_bert.py --corpus ria_ru_corpus_with_mood.jsonl --model rubert --task binary
  python train_bert.py --compare-models
  python train_bert.py --quantize-model rubert_binary
        """
    )
    
    # Режимы работы
    parser.add_argument("--compare-models", action="store_true",
                        help="Показать сравнение доступных моделей")
    parser.add_argument("--quantize-model", type=str, default=None,
                        help="Квантовать обученную модель (указать имя)")
    
    # Данные
    parser.add_argument("--corpus", type=str, default="ria_ru_corpus_with_mood.jsonl",
                        help="Путь к JSONL корпусу")
    parser.add_argument("--text-field", type=str, default="text",
                        help="Поле с текстом в JSON")
    parser.add_argument("--encoding", type=str, default="utf-8",
                        help="Кодировка файла")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Максимальное количество примеров")
    parser.add_argument("--test-size", type=float, default=0.2,
                        help="Доля тестовой выборки")
    
    # Модель
    parser.add_argument("--model", type=str, default="rubert",
                        choices=list(SUPPORTED_MODELS.keys()),
                        help="Модель для fine-tuning")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Имя запуска (для сохранения)")
    
    # Задача
    parser.add_argument("--task", type=str, default="binary",
                        choices=["binary", "multiclass", "multilabel"],
                        help="Тип задачи классификации")
    parser.add_argument("--label-field", type=str, default=None,
                        help="Поле с меткой (по умолчанию: mood для binary)")
    parser.add_argument("--positive-label", type=str, default="positive",
                        help="Значение положительного класса для binary")
    parser.add_argument("--multilabel-fields", type=str, nargs="+",
                        default=["mood", "category"],
                        help="Поля для multi-label")
    
    # Параметры обучения
    parser.add_argument("--epochs", type=int, default=3,
                        help="Количество эпох")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Размер батча")
    parser.add_argument("--lr", type=float, default=2e-5,
                        help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.01,
                        help="Weight decay")
    parser.add_argument("--warmup-ratio", type=float, default=0.1,
                        help="Доля шагов для warmup")
    parser.add_argument("--max-length", type=int, default=256,
                        help="Максимальная длина последовательности")
    parser.add_argument("--patience", type=int, default=3,
                        help="Терпение для early stopping")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Порог для binary/multilabel")
    
    # Параметры классификатора
    parser.add_argument("--classifier-dropout", type=float, default=0.1,
                        help="Dropout в классификаторе")
    parser.add_argument("--use-mean-pooling", action="store_true",
                        help="Использовать mean pooling вместо [CLS]")
    parser.add_argument("--freeze-layers", type=int, default=0,
                        help="Количество слоёв энкодера для заморозки")
    
    # Метрика
    parser.add_argument("--metric", type=str, default=None,
                        help="Метрика для early stopping (f1, accuracy, etc.)")
    
    # Квантование
    parser.add_argument("--quantize", action="store_true",
                        help="Квантовать модель после обучения")
    
    args = parser.parse_args()
    
    # Режим сравнения моделей
    if args.compare_models:
        compare_models_info()
        return
    
    # Режим квантования
    if args.quantize_model:
        print(f"\n[Quantization] Квантование модели: {args.quantize_model}")
        config = BertFinetuneConfig(model_key="rubert")  # Будет перезаписан при загрузке
        finetuner = BertFinetuner(config)
        finetuner.load_model(args.quantize_model)
        finetuner.quantize_model()
        finetuner.save_quantized_model(args.quantize_model)
        return
    
    # Загрузка данных
    corpus_path = Path(str(args.corpus).lstrip("@"))
    if not corpus_path.exists():
        raise FileNotFoundError(f"Корпус не найден: {corpus_path}")
    
    print(f"\n[Data] Загрузка корпуса: {corpus_path}")
    records = load_jsonl(
        corpus_path,
        text_field=args.text_field,
        max_samples=args.max_samples,
        encoding=args.encoding,
    )
    
    texts = [str(d.get(args.text_field, "")).strip() for d in records]
    print(f"[Data] Загружено текстов: {len(texts)}")
    
    # Определение поля метки
    label_field = args.label_field
    if label_field is None:
        if args.task == "binary":
            label_field = "mood"
        elif args.task == "multiclass":
            label_field = "category"
        else:
            label_field = "mood"
    
    # Построение меток
    label_encoder = None
    if args.task == "binary":
        raw_labels = [d.get(label_field) for d in records]
        labels = build_binary_labels(raw_labels, positive_label=args.positive_label)
        num_labels = 2  # CrossEntropy с 2 классами
        print(f"[Data] Binary classification: {np.sum(labels == 1)} positive, {np.sum(labels == 0)} negative")
    
    elif args.task == "multiclass":
        raw_labels = [d.get(label_field, "unknown") for d in records]
        labels, le = build_multiclass_labels(raw_labels)
        num_labels = len(le.classes_)
        label_encoder = le
        print(f"[Data] Multiclass classification: {num_labels} classes")
        print(f"[Data] Classes: {list(le.classes_)}")
    
    else:  # multilabel
        labels, mlb, _ = build_multilabel(
            records,
            fields=args.multilabel_fields,
            prefix=True,
        )
        num_labels = labels.shape[1]
        label_encoder = mlb
        print(f"[Data] Multi-label classification: {num_labels} labels")
        print(f"[Data] Labels: {list(mlb.classes_)}")
    
    # Определение метрики
    metric = args.metric
    if metric is None:
        if args.task == "binary":
            metric = "f1"
        elif args.task == "multiclass":
            metric = "f1_weighted"
        else:
            metric = "f1_micro"
    
    # Создание конфигурации
    config = BertFinetuneConfig(
        model_key=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        max_length=args.max_length,
        num_labels=num_labels,
        task_type=args.task,
        threshold=args.threshold,
        classifier_dropout=args.classifier_dropout,
        use_mean_pooling=args.use_mean_pooling,
        freeze_encoder_layers=args.freeze_layers,
        patience=args.patience,
        metric_for_best_model=metric,
        run_name=args.run_name or f"{args.model}_{args.task}",
    )
    
    # Создание и обучение модели
    finetuner = BertFinetuner(config)
    
    # Подготовка данных
    train_dataset, val_dataset = finetuner.prepare_data(
        texts=texts,
        labels=labels,
        validation_split=args.test_size,
    )
    
    # Обучение
    use_custom = args.use_mean_pooling  # Кастомный классификатор если mean pooling
    results = finetuner.train(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        use_custom_classifier=use_custom,
    )
    
    # Сохранение label encoder
    if label_encoder is not None:
        encoder_path = Path("models") / f"{config.run_name}_label_encoder.joblib"
        joblib.dump(label_encoder, encoder_path)
        print(f"[Save] Label encoder: {encoder_path}")
    
    # Квантование (если запрошено)
    if args.quantize:
        print("\n[Quantization] Квантование модели...")
        finetuner.quantize_model()
        finetuner.save_quantized_model(config.run_name)
    
    # Итоговый вывод
    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТЫ ОБУЧЕНИЯ")
    print("=" * 60)
    print(f"Модель: {SUPPORTED_MODELS[args.model]['name']}")
    print(f"Задача: {args.task}")
    print(f"Run name: {results['run_name']}")
    print(f"Train loss: {results['train_loss']:.4f}")
    print(f"Метрики валидации:")
    for k, v in results['eval_metrics'].items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
    print(f"Модель сохранена: {results['model_path']}")
    print("=" * 60)


if __name__ == "__main__":
    main()






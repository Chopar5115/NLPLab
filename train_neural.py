"""
CLI-скрипт обучения простых нейросетевых архитектур на PyTorch:

1) MLP на pooled эмбеддингах (mean/sum pooling по токенам)
2) Kim CNN (TextCNN)
3) BiRNN + Attention

Поддержка задач:
- binary (одна метка 0/1)
- multiclass (однометочная многоклассовая)
- multilabel (multi-hot матрица, например mood+category -> MultiLabelBinarizer)
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
import joblib

from neural_models import (
    NeuralModelTrainer,
    EmbeddingPoolingMLP,
    TextCNN,
    BiRNNAttentionClassifier,
)


def load_jsonl(
    path: Path,
    text_field: str = "text",
    max_samples: Optional[int] = None,
    encoding: str = "utf-8",
) -> List[Dict[str, Any]]:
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


def build_binary_labels(values: List[Any], positive_label: Optional[str]) -> np.ndarray:
    """
    Возвращает y (0/1).
    - если значения уже 0/1 или True/False -> приводим
    - если строки/категории -> LabelEncoder, либо positive_label
    """
    # bool / numeric
    if all(isinstance(v, (bool, np.bool_)) for v in values):
        return np.array([1 if v else 0 for v in values], dtype=np.int64)
    if all(isinstance(v, (int, np.integer)) for v in values):
        uniq = sorted(set(int(v) for v in values))
        if uniq == [0, 1]:
            return np.array(values, dtype=np.int64)

    if positive_label is not None:
        return np.array([1 if str(v) == positive_label else 0 for v in values], dtype=np.int64)

    # fallback: LabelEncoder -> expects exactly 2 classes
    le = LabelEncoder()
    y = le.fit_transform([str(v) for v in values])
    if len(le.classes_) != 2:
        raise ValueError(f"binary task expects 2 classes, got {len(le.classes_)}: {list(le.classes_)}")
    return y.astype(np.int64)


def build_multilabel(
    records: List[Dict[str, Any]],
    fields: List[str],
    prefix: bool = True,
) -> Tuple[np.ndarray, MultiLabelBinarizer, List[List[str]]]:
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
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", type=str, default="ria_ru_corpus_with_mood.jsonl")
    p.add_argument("--text-field", type=str, default="text")
    p.add_argument("--encoding", type=str, default="utf-8", help="Кодировка JSONL (обычно utf-8)")

    p.add_argument("--task", type=str, choices=["binary", "multiclass", "multilabel"], default="binary")
    p.add_argument(
        "--label-field",
        type=str,
        default=None,
        help="Для binary/multiclass: поле с меткой. По умолчанию: binary->mood, multiclass->category",
    )
    p.add_argument("--positive-label", type=str, default="positive", help="Для binary: значение, которое считаем классом 1")
    p.add_argument(
        "--multilabel-fields",
        type=str,
        nargs="+",
        default=["mood", "category"],
        help="Для multilabel: какие поля объединять в набор меток (пример: mood category)",
    )
    p.add_argument("--multilabel-prefix", action="store_true", default=True)

    p.add_argument("--arch", type=str, choices=["mlp_pool", "kim_cnn", "birnn_attention"], default="kim_cnn")
    p.add_argument("--run-name", type=str, default=None)

    p.add_argument("--max-samples", type=int, default=2000)
    p.add_argument("--test-size", type=float, default=0.2)

    p.add_argument("--max-vocab-size", type=int, default=20000)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--embedding-dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.3)

    # MLP pool
    p.add_argument("--pooling", type=str, choices=["mean", "sum"], default="mean")
    p.add_argument("--mlp-hidden", type=int, nargs="+", default=[512, 256])

    # CNN
    p.add_argument("--num-filters", type=int, default=128)
    p.add_argument("--filter-sizes", type=int, nargs="+", default=[3, 4, 5])

    # RNN+Attention
    p.add_argument("--rnn-hidden", type=int, default=256)
    p.add_argument("--rnn-layers", type=int, default=1)
    p.add_argument("--rnn-type", type=str, choices=["lstm", "gru"], default="lstm")

    # training
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--threshold", type=float, default=0.5, help="Порог для binary/multilabel (sigmoid)")
    p.add_argument(
        "--monitor",
        type=str,
        default=None,
        help="Метрика ранней остановки: binary(f1), multiclass(f1_weighted), multilabel(f1_micro). Можно переопределить.",
    )

    args = p.parse_args()

    # Поддержка записи вида "@file.jsonl"
    corpus_path = Path(str(args.corpus).lstrip("@"))
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus not found: {corpus_path}")

    records = load_jsonl(
        corpus_path,
        text_field=args.text_field,
        max_samples=args.max_samples,
        encoding=args.encoding,
    )
    texts = [str(d.get(args.text_field, "")).strip() for d in records]

    label_encoder_path = None
    label_field = args.label_field
    if label_field is None:
        label_field = "mood" if args.task == "binary" else ("category" if args.task == "multiclass" else "mood")

    if args.task == "binary":
        raw = [d.get(label_field) for d in records]
        y = build_binary_labels(raw, positive_label=args.positive_label)
        label_info = {"label_field": label_field, "positive_label": args.positive_label}
        num_outputs = 1
        stratify = y
    elif args.task == "multiclass":
        raw = [d.get(label_field, "unknown") for d in records]
        le = LabelEncoder()
        y = le.fit_transform([str(v) if v is not None else "unknown" for v in raw]).astype(np.int64)
        classes = [str(c) for c in le.classes_]
        label_info = {"label_field": label_field, "classes": classes}
        num_outputs = int(len(classes))
        stratify = y
    else:  # multilabel
        y, mlb, _ = build_multilabel(records, fields=args.multilabel_fields, prefix=args.multilabel_prefix)
        label_info = {"multilabel_fields": args.multilabel_fields, "classes": list(mlb.classes_)}
        num_outputs = int(y.shape[1])
        stratify = None

    # split
    X_train_texts, X_val_texts, y_train, y_val = train_test_split(
        texts,
        y,
        test_size=args.test_size,
        random_state=42,
        stratify=stratify,
    )

    trainer = NeuralModelTrainer()
    word_to_idx = trainer.create_vocab(X_train_texts, max_vocab_size=args.max_vocab_size)
    vocab_size = len(word_to_idx)

    X_train = trainer.texts_to_sequences(X_train_texts, word_to_idx, max_length=args.max_length)
    X_val = trainer.texts_to_sequences(X_val_texts, word_to_idx, max_length=args.max_length)

    # model
    if args.arch == "mlp_pool":
        model = EmbeddingPoolingMLP(
            vocab_size=vocab_size,
            embedding_dim=args.embedding_dim,
            hidden_dims=args.mlp_hidden,
            pooling=args.pooling,
            num_classes=num_outputs,
            dropout=args.dropout,
        )
    elif args.arch == "kim_cnn":
        model = TextCNN(
            vocab_size=vocab_size,
            embedding_dim=args.embedding_dim,
            num_filters=args.num_filters,
            filter_sizes=args.filter_sizes,
            num_classes=num_outputs,
            dropout=max(args.dropout, 0.1),
        )
    else:
        model = BiRNNAttentionClassifier(
            vocab_size=vocab_size,
            embedding_dim=args.embedding_dim,
            hidden_dim=args.rnn_hidden,
            num_layers=args.rnn_layers,
            num_classes=num_outputs,
            dropout=args.dropout,
            rnn_type=args.rnn_type,
        )

    run_name = args.run_name or f"{args.task}_{args.arch}"
    # Сохраняем encoder для восстановления/декодирования предсказаний
    if args.task == "multiclass":
        label_encoder_path = str(Path("models") / f"{run_name}_label_encoder.joblib")
        joblib.dump(le, label_encoder_path)
    elif args.task == "multilabel":
        label_encoder_path = str(Path("models") / f"{run_name}_label_encoder.joblib")
        joblib.dump(mlb, label_encoder_path)

    config = {
        "arch": args.arch,
        "task": args.task,
        "max_vocab_size": args.max_vocab_size,
        "max_length": args.max_length,
        "embedding_dim": args.embedding_dim,
        "dropout": args.dropout,
        "threshold": args.threshold,
        "label_encoder_path": label_encoder_path,
        **label_info,
    }

    # train (внутри сохраняет лучшую модель в models/{run_name}.pth + metadata json)
    model, history = trainer.train_model(
        model,
        X_train,
        y_train,
        X_val,
        y_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        model_name=run_name,
        patience=args.patience,
        task_type=args.task,
        threshold=args.threshold,
        word_to_idx=word_to_idx,
        vocab_size=vocab_size,
        config=config,
        monitor=args.monitor,
    )

    # финальная оценка (на val)
    y_pred_proba = trainer.predict_proba(model, X_val, batch_size=args.batch_size, task_type=args.task)
    if args.task == "binary":
        y_pred = (y_pred_proba >= args.threshold).astype(int)
        metrics = NeuralModelTrainer._compute_metrics(y_val.reshape(-1), y_pred.reshape(-1), y_pred_proba, "binary")
    elif args.task == "multiclass":
        y_pred = np.argmax(y_pred_proba, axis=1)
        metrics = NeuralModelTrainer._compute_metrics(y_val, y_pred, y_pred_proba, "multiclass")
    else:
        y_pred = (y_pred_proba >= args.threshold).astype(int)
        metrics = NeuralModelTrainer._compute_metrics(y_val, y_pred, y_pred_proba, "multilabel")

    print("\n=== DONE ===")
    print(f"run_name: {run_name}")
    print("metrics:", {k: v for k, v in metrics.items() if v is not None})
    print(f"saved: models/{run_name}.pth + models/{run_name}_metadata.json")


if __name__ == "__main__":
    main()



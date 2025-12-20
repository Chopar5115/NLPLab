"""
Пакетное обучение всех 3 PyTorch-архитектур на корпусе ria_ru_corpus_with_mood.jsonl:

- binary: mood (positive vs negative)
- multiclass: category (однометочная)
- multilabel: mood + category

Скрипт запускает `train_neural.py` несколько раз и сохраняет модели в `models/`.
"""

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List


ARCHES = ["mlp_pool", "kim_cnn", "birnn_attention"]
TASKS = ["binary", "multiclass", "multilabel"]


def run(cmd: List[str], dry_run: bool = False):
    print("\n$ " + " ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", type=str, default="ria_ru_corpus_with_mood.jsonl")
    p.add_argument("--encoding", type=str, default="utf-8")
    p.add_argument("--max-samples", type=int, default=2000)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--max-vocab-size", type=int, default=20000)
    p.add_argument("--embedding-dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--threshold", type=float, default=0.5)

    p.add_argument("--arches", nargs="+", default=ARCHES, choices=ARCHES)
    p.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    p.add_argument("--name-prefix", type=str, default="ria")
    p.add_argument("--dry-run", action="store_true")

    args = p.parse_args()

    corpus_path = Path(str(args.corpus).lstrip("@"))
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus not found: {corpus_path}")

    py = sys.executable
    base = [
        py,
        "train_neural.py",
        "--corpus",
        str(corpus_path),
        "--encoding",
        args.encoding,
        "--max-samples",
        str(args.max_samples),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--lr",
        str(args.lr),
        "--patience",
        str(args.patience),
        "--max-length",
        str(args.max_length),
        "--max-vocab-size",
        str(args.max_vocab_size),
        "--embedding-dim",
        str(args.embedding_dim),
        "--dropout",
        str(args.dropout),
        "--threshold",
        str(args.threshold),
    ]

    for task in args.tasks:
        for arch in args.arches:
            run_name = f"{args.name_prefix}_{task}_{arch}"
            cmd = base + ["--task", task, "--arch", arch, "--run-name", run_name]

            # dataset-specific mapping
            if task == "binary":
                cmd += ["--label-field", "mood", "--positive-label", "positive"]
            elif task == "multiclass":
                cmd += ["--label-field", "category"]
            else:
                cmd += ["--multilabel-fields", "mood", "category"]

            run(cmd, dry_run=args.dry_run)

    print("\n=== SUITE DONE ===")
    print("Models saved under:", str(Path("models").resolve()))


if __name__ == "__main__":
    main()



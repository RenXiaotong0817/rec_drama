#!/usr/bin/env python3
"""
模块：基线精排训练
作用：训练多任务 hashed 逻辑回归（click/valid_play/finish/next_ep）。
说明：可复现基线；换自己的数据时改 --data-dir / --warehouse-dir。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.common import (  # noqa: E402
    FEATURE_VERSION,
    LABEL_COLUMNS,
    TASKS,
    as_float,
    hashed_features,
    iter_samples,
    load_split,
    read_json,
    sigmoid,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--warehouse-dir", type=Path, required=True)
    parser.add_argument("--dt", required=True)
    parser.add_argument("--model-out", type=Path)
    parser.add_argument("--model-version")
    parser.add_argument("--feature-dim", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=1e-6)
    parser.add_argument("--max-rows", type=int, default=0, help="0 means all training rows")
    parser.add_argument(
        "--row-stride",
        type=int,
        default=1,
        help="subsample every Nth row (keeps user diversity on user-grouped partitions)",
    )
    args = parser.parse_args()
    if args.feature_dim <= 0:
        parser.error("--feature-dim must be positive")
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if args.l2 < 0:
        parser.error("--l2 cannot be negative")
    if args.max_rows < 0:
        parser.error("--max-rows cannot be negative")
    if args.row_stride <= 0:
        parser.error("--row-stride must be positive")
    return args


def main() -> int:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    warehouse_dir = args.warehouse_dir.resolve()
    split_by_id = load_split(data_dir)
    if not split_by_id:
        print(
            f"split.csv not found in {data_dir}; refusing to train without explicit splits",
            file=sys.stderr,
        )
        return 1

    model_version = args.model_version or f"baseline-{args.dt}"
    model_out = args.model_out or (
        data_dir.parent / "models" / f"{model_version}.json"
    )
    weights: dict[str, dict[int, float]] = {task: {} for task in TASKS}
    label_counts = {task: 0 for task in TASKS}
    rows_seen = 0

    for epoch in range(1, args.epochs + 1):
        epoch_rows = 0
        for row in iter_samples(
            warehouse_dir,
            args.dt,
            split_by_id,
            allowed_splits={"train"},
            max_rows=args.max_rows,
            stride=args.row_stride,
        ):
            features = hashed_features(row, args.feature_dim)
            epoch_rows += 1
            for task in TASKS:
                label = int(as_float(row.get(LABEL_COLUMNS[task])))
                task_weights = weights[task]
                score = sum(task_weights.get(index, 0.0) * value for index, value in features)
                gradient = sigmoid(score) - label
                for index, value in features:
                    current = task_weights.get(index, 0.0)
                    task_weights[index] = current - args.learning_rate * (
                        gradient * value + args.l2 * current
                    )
                label_counts[task] += label
        rows_seen += epoch_rows
        print(
            f"epoch {epoch}/{args.epochs}: rows={epoch_rows} labels={label_counts}",
            file=sys.stderr,
        )

    if rows_seen == 0:
        print("no training rows found", file=sys.stderr)
        return 1

    dataset_manifest = data_dir / "manifest.json"
    dataset_info = read_json(dataset_manifest) if dataset_manifest.is_file() else {}
    model = {
        "model_type": "hashed_multitask_logistic",
        "model_version": model_version,
        "feature_version": FEATURE_VERSION,
        "dimension": args.feature_dim,
        "tasks": list(TASKS),
        "weights": {
            task: {str(index): round(value, 8) for index, value in task_weights.items()}
            for task, task_weights in weights.items()
        },
        "training": {
            "rows": rows_seen,
            "rows_per_epoch": rows_seen // args.epochs,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "l2": args.l2,
            "max_rows": args.max_rows,
            "label_counts": label_counts,
            "dataset": dataset_info.get("dataset", str(data_dir)),
            "adapter_version": dataset_info.get("adapter_version"),
        },
    }
    write_json(model_out, model)
    print(
        json.dumps(
            {
                "model": str(model_out),
                "model_version": model_version,
                "rows": rows_seen,
                "label_counts": label_counts,
                "active_weights": {
                    task: len(task_weights) for task, task_weights in weights.items()
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

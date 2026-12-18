#!/usr/bin/env python3
"""
模块：离线评估
作用：在 valid/test 划分上算 AUC/GAUC 等，输出 metrics JSON。
说明：给 publish_gate 做发版门禁输入。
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
    LABEL_COLUMNS,
    TASKS,
    as_float,
    hashed_features,
    iter_samples,
    load_split,
    metrics_for,
    read_json,
    sigmoid,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--warehouse-dir", type=Path, required=True)
    parser.add_argument("--dt", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--split",
        action="append",
        choices=("train", "valid", "test"),
        help="split to evaluate; repeat for multiple splits (default: valid and test)",
    )
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--row-stride", type=int, default=1)
    args = parser.parse_args()
    if args.max_rows < 0:
        parser.error("--max-rows cannot be negative")
    if args.row_stride <= 0:
        parser.error("--row-stride must be positive")
    return args


def main() -> int:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    warehouse_dir = args.warehouse_dir.resolve()
    model_payload = read_json(args.model.resolve())
    if not isinstance(model_payload, dict):
        print("model file is not a JSON object", file=sys.stderr)
        return 1

    dimension = int(model_payload["dimension"])
    raw_weights = model_payload["weights"]
    weights = {
        task: {int(index): float(value) for index, value in raw_weights.get(task, {}).items()}
        for task in TASKS
    }
    splits = args.split or ["valid", "test"]
    split_by_id = load_split(data_dir)
    if not split_by_id:
        print(f"split.csv not found in {data_dir}", file=sys.stderr)
        return 1

    result: dict[str, object] = {
        "model_version": model_payload.get("model_version"),
        "model_type": model_payload.get("model_type"),
        "feature_version": model_payload.get("feature_version"),
        "dimension": dimension,
        "splits": {},
    }

    for split in splits:
        labels: dict[str, list[int]] = {task: [] for task in TASKS}
        scores: dict[str, list[float]] = {task: [] for task in TASKS}
        user_ids: list[str] = []
        for row in iter_samples(
            warehouse_dir,
            args.dt,
            split_by_id,
            allowed_splits={split},
            max_rows=args.max_rows,
            stride=args.row_stride,
        ):
            features = hashed_features(row, dimension)
            user_ids.append(row["user_id"])
            for task in TASKS:
                task_weights = weights[task]
                score = sum(
                    task_weights.get(index, 0.0) * value for index, value in features
                )
                labels[task].append(int(as_float(row.get(LABEL_COLUMNS[task]))))
                scores[task].append(sigmoid(score))
        result["splits"][split] = {
            "rows": len(user_ids),
            "tasks": {
                task: metrics_for(labels[task], scores[task], user_ids)
                for task in TASKS
            },
        }

    out = args.out or (
        data_dir.parent / "metrics" / f"{model_payload.get('model_version')}-{args.dt}.json"
    )
    write_json(out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"metrics written: {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

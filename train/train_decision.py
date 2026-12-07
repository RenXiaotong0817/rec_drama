#!/usr/bin/env python3
"""
模块：决策融合层训练
作用：在多任务分之上学一层线性融合，得到最终 decision score。
说明：发布后由在线 DecisionFusion 加载；缺失时回退实验权重。
"""
from __future__ import annotations

import argparse
import math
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
    read_json,
    sigmoid,
    utc_now,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/seed"))
    parser.add_argument("--warehouse-dir", type=Path, default=Path("data/warehouse"))
    parser.add_argument("--dt", required=True)
    parser.add_argument("--rank-model", type=Path, required=True, help="Step3/4 model json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-version", default=None)
    parser.add_argument("--label", default="valid_play", choices=list(TASKS))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=1e-4)
    parser.add_argument("--max-rows", type=int, default=0)
    return parser.parse_args()


def score_tasks(row: dict[str, str], model: dict) -> dict[str, float]:
    dimension = int(model["dimension"])
    weights = model["weights"]
    features = hashed_features(row, dimension)
    scores: dict[str, float] = {}
    for task in TASKS:
        task_w = weights.get(task) or {}
        total = 0.0
        for index, value in features:
            # sparse dict keys may be str in json
            w = task_w.get(str(index))
            if w is None:
                w = task_w.get(index)
            if w is not None:
                total += float(w) * value
        scores[task] = sigmoid(total)
    return scores


def softmax(values: list[float]) -> list[float]:
    peak = max(values)
    exps = [math.exp(v - peak) for v in values]
    total = sum(exps) or 1.0
    return [v / total for v in exps]


def main() -> None:
    args = parse_args()
    model = read_json(args.rank_model)
    if not isinstance(model, dict) or int(model.get("dimension", 0)) <= 0:
        raise SystemExit("invalid rank model")

    split_by_id = load_split(args.data_dir)
    weights = {task: 0.25 for task in TASKS}
    bias = 0.0
    lr = args.learning_rate
    label_col = LABEL_COLUMNS[args.label]

    rows_seen = 0
    for epoch in range(args.epochs):
        for row in iter_samples(
            args.warehouse_dir,
            args.dt,
            split_by_id,
            allowed_splits={"train"},
            max_rows=args.max_rows,
        ):
            scores = score_tasks(row, model)
            y = int(as_float(row.get(label_col)))
            logit = bias + sum(weights[task] * scores[task] for task in TASKS)
            pred = sigmoid(logit)
            err = pred - y
            bias -= lr * err
            for task in TASKS:
                grad = err * scores[task] + args.l2 * weights[task]
                weights[task] -= lr * grad
            rows_seen += 1

    # Normalize to positive simplex for interpretability (shift then softmax).
    raw = [weights[task] for task in TASKS]
    normalized = softmax(raw)
    out_weights = {task: round(value, 6) for task, value in zip(TASKS, normalized)}

    version = args.model_version or f"decision-{args.dt}"
    payload = {
        "format": "decision_linear_v1",
        "model_version": version,
        "tasks": list(TASKS),
        "weights": out_weights,
        "bias": round(bias, 6),
        "output": "linear",
        "train_label": args.label,
        "feature_version": "decision-v1",
        "source_rank_model": model.get("model_version"),
        "trained_at": utc_now(),
        "train_rows_approx": rows_seen // max(args.epochs, 1),
    }
    write_json(args.out, payload)
    print(
        __import__("json").dumps(
            {
                "out": str(args.out),
                "model_version": version,
                "weights": out_weights,
                "bias": payload["bias"],
                "train_label": args.label,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        print(f"train_decision failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

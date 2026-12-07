#!/usr/bin/env python3
"""
模块：精排模型导出
作用：把训练好的 hashed 多任务模型导出为在线可加载的 rank_model.json。
说明：在线用线性层 + sigmoid 推理；同时附带剧/用户侧表供特征拼装。

公式：prob_task = sigmoid(sum_bucket weight_task[bucket] * x[bucket])
产物：rank_model.json，由 Java OnlineRankModel 加载（无需 ONNX Runtime）。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.common import read_json, write_json  # noqa: E402

SERVING_FORMAT = "linear_multitask_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="trained model.json from Step 3")
    parser.add_argument("--warehouse-dir", type=Path, required=True)
    parser.add_argument("--dt", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--serving-model-version")
    return parser.parse_args()


def read_partition(warehouse_dir: Path, table: str, dt: str) -> list[dict[str, str]]:
    partition = warehouse_dir / table / f"dt={dt}"
    files = sorted(partition.glob("*.csv"))
    rows: list[dict[str, str]] = []
    for path in files:
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def as_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def as_int(value: object, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def build_drama_stats(warehouse_dir: Path, dt: str) -> dict[str, dict[str, float | int]]:
    stats: dict[str, dict[str, float | int]] = {}
    for row in read_partition(warehouse_dir, "feature/drama", dt):
        drama_id = row.get("drama_id")
        if not drama_id:
            continue
        stats[drama_id] = {
            "online_days": as_int(row.get("online_days")),
            "ctr": as_float(row.get("ctr")),
            "finish_rate": as_float(row.get("finish_rate")),
        }
    return stats


def build_user_stats(warehouse_dir: Path, dt: str) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = {}
    for row in read_partition(warehouse_dir, "feature/user", dt):
        user_id = row.get("user_id")
        if not user_id:
            continue
        stats[user_id] = {"recent_finish_cnt": as_int(row.get("recent_finish_cnt"))}
    return stats


def main() -> int:
    args = parse_args()
    model = read_json(args.model.resolve())
    if not isinstance(model, dict):
        print("model file is not a JSON object", file=sys.stderr)
        return 1
    if model.get("model_type") != "hashed_multitask_logistic":
        print(
            f"unsupported model_type: {model.get('model_type')!r} "
            "(only hashed_multitask_logistic is servable)",
            file=sys.stderr,
        )
        return 1
    dimension = int(model.get("dimension", 0))
    if dimension <= 0:
        print("model dimension must be positive", file=sys.stderr)
        return 1
    tasks = list(model.get("tasks", []))
    if not tasks:
        print("model has no tasks", file=sys.stderr)
        return 1

    warehouse_dir = args.warehouse_dir.resolve()
    drama_stats = build_drama_stats(warehouse_dir, args.dt)
    user_stats = build_user_stats(warehouse_dir, args.dt)

    serving_model_version = args.serving_model_version or model.get("model_version")
    payload = {
        "model_type": model.get("model_type"),
        "format": SERVING_FORMAT,
        "model_version": serving_model_version,
        "source_model_version": model.get("model_version"),
        "feature_version": model.get("feature_version"),
        "dimension": dimension,
        "tasks": tasks,
        "weights": model.get("weights", {}),
        "stats": {
            "drama": drama_stats,
            "user": user_stats,
        },
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_json(args.out.resolve(), payload)
    print(
        json.dumps(
            {
                "rank_model": str(args.out),
                "model_version": serving_model_version,
                "dimension": dimension,
                "tasks": tasks,
                "drama_stats": len(drama_stats),
                "user_stats": len(user_stats),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

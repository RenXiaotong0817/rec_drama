#!/usr/bin/env python3
"""
模块：发布门禁
作用：检查离线 metrics 是否达标；不达标则拒绝切换 artifacts/current。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.common import TASKS, read_json, utc_now, write_json  # noqa: E402


DEFAULT_THRESHOLDS = {
    "click": 0.55,
    "valid_play": 0.55,
    "finish": 0.52,
    "next_ep": 0.50,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--split", default="test", choices=("train", "valid", "test"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--min-auc-click", type=float, default=DEFAULT_THRESHOLDS["click"])
    parser.add_argument(
        "--min-auc-valid-play", type=float, default=DEFAULT_THRESHOLDS["valid_play"]
    )
    parser.add_argument("--min-auc-finish", type=float, default=DEFAULT_THRESHOLDS["finish"])
    parser.add_argument("--min-auc-next-ep", type=float, default=DEFAULT_THRESHOLDS["next_ep"])
    parser.add_argument(
        "--require-next-ep",
        action="store_true",
        help="fail when next_ep has no positive labels in the evaluation split",
    )
    args = parser.parse_args()
    for name, value in (
        ("click", args.min_auc_click),
        ("valid_play", args.min_auc_valid_play),
        ("finish", args.min_auc_finish),
        ("next_ep", args.min_auc_next_ep),
    ):
        if not 0.0 <= value <= 1.0:
            parser.error(f"--min-auc-{name.replace('_', '-')} must be between 0 and 1")
    return args


def main() -> int:
    args = parse_args()
    metrics = read_json(args.metrics.resolve())
    if not isinstance(metrics, dict):
        print("metrics file is not a JSON object", file=sys.stderr)
        return 1
    split_metrics = metrics.get("splits", {}).get(args.split)
    if not isinstance(split_metrics, dict):
        print(f"metrics file has no split '{args.split}'", file=sys.stderr)
        return 1

    thresholds = {
        "click": args.min_auc_click,
        "valid_play": args.min_auc_valid_play,
        "finish": args.min_auc_finish,
        "next_ep": args.min_auc_next_ep,
    }
    checks = []
    failures = []
    for task in TASKS:
        task_metrics = split_metrics.get("tasks", {}).get(task, {})
        positives = int(task_metrics.get("positives") or 0)
        value = task_metrics.get("auc")
        threshold = thresholds[task]

        if positives == 0 and task == "next_ep" and not args.require_next_ep:
            checks.append(
                {
                    "task": task,
                    "status": "skipped",
                    "reason": "no positives in split; use --require-next-ep to enforce",
                }
            )
            continue
        if value is None:
            failures.append(f"{task}: auc is missing")
            checks.append({"task": task, "status": "fail", "reason": "auc missing"})
            continue
        passed = float(value) >= threshold
        checks.append(
            {
                "task": task,
                "status": "pass" if passed else "fail",
                "auc": float(value),
                "threshold": threshold,
                "positives": positives,
            }
        )
        if not passed:
            failures.append(f"{task}: auc {float(value):.4f} < {threshold:.4f}")

    report = {
        "checked_at": utc_now(),
        "model_version": metrics.get("model_version"),
        "feature_version": metrics.get("feature_version"),
        "split": args.split,
        "passed": not failures,
        "checks": checks,
        "failures": failures,
    }
    out = args.out or args.metrics.with_suffix(".gate.json")
    write_json(out, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"gate report written: {out}", file=sys.stderr)

    if failures:
        for failure in failures:
            print(f"gate failed: {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

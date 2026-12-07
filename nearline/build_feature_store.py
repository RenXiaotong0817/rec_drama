#!/usr/bin/env python3
"""
模块：特征仓快照构建
作用：从 warehouse 日特征打出 feature_store.json（按日 PIT 用户/剧特征快照）。
说明：供在线 ArtifactFeatureStore 加载；生产可换成 Redis/特征平台。
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def build(warehouse_dir: Path, dt: str) -> dict:
    user_path = warehouse_dir / "feature" / "user" / f"dt={dt}" / "part-00000.csv"
    drama_path = warehouse_dir / "feature" / "drama" / f"dt={dt}" / "part-00000.csv"
    if not user_path.is_file() or not drama_path.is_file():
        raise SystemExit(f"missing warehouse features for dt={dt}: {user_path} / {drama_path}")

    users: dict[str, dict] = {}
    for row in read_csv(user_path):
        users[row["user_id"]] = {
            "recent_finish_cnt": int(float(row.get("recent_finish_cnt") or 0)),
        }

    dramas: dict[str, dict] = {}
    for row in read_csv(drama_path):
        dramas[row["drama_id"]] = {
            "online_days": int(float(row.get("online_days") or 0)),
            "ctr": round(float(row.get("ctr") or 0.0), 6),
            "finish_rate": round(float(row.get("finish_rate") or 0.0), 6),
        }

    return {
        "format": "feature_store_v1",
        "feature_version": "step5-pit-v1",
        "as_of": dt,
        "source": "warehouse_feature_dt",
        "users": users,
        "dramas": dramas,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warehouse-dir", type=Path, default=Path("data/warehouse"))
    parser.add_argument("--dt", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    payload = build(args.warehouse_dir, args.dt)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "users": len(payload["users"]),
                "dramas": len(payload["dramas"]),
                "feature_version": payload["feature_version"],
                "as_of": payload["as_of"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

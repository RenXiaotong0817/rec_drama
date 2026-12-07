#!/usr/bin/env python3
"""
模块：离线数仓 DAG（本地版）
作用：把 data/seed 转成 data/warehouse 的 DWD/特征/样本表。
说明：生产用 Hive/Spark SQL（见 sql/hive/）；这里用同语义本地实现，方便无集群跑通。
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data" / "seed"
DEFAULT_WAREHOUSE_DIR = ROOT / "data" / "warehouse"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Iterable[dict], header: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    (path.parent / "_SUCCESS").write_text("", encoding="utf-8")


def split(value: str) -> list[str]:
    return [x for x in (value or "").split("|") if x]


def safe_div(a: float, b: float) -> float:
    return round(a / b, 6) if b else 0.0


def run(dt: str, data_dir: Path = DEFAULT_DATA_DIR, warehouse_dir: Path = DEFAULT_WAREHOUSE_DIR) -> dict:
    dramas = {d["drama_id"]: d for d in read_csv(data_dir / "dramas.csv")}
    episodes = {e["episode_id"]: e for e in read_csv(data_dir / "episodes.csv")}
    users = {u["user_id"]: u for u in read_csv(data_dir / "users.csv")}
    history = read_csv(data_dir / "history.csv")
    exposures = read_csv(data_dir / "exposures.csv")
    plays = {p["exp_id"]: p for p in read_csv(data_dir / "plays.csv")}

    progress: dict[tuple[str, str], int] = {}
    for h in history:
        progress[(h["user_id"], h["drama_id"])] = int(h["progress_ep"])

    consume: list[dict] = []
    for e in exposures:
        p = plays.get(e["exp_id"], {})
        user = users.get(e["user_id"], {})
        drama = dramas.get(e["drama_id"], {})
        ep = episodes.get(e["episode_id"], {})
        user_progress = progress.get((e["user_id"], e["drama_id"]), 0)
        same_next = 1 if int(ep.get("ep_no", 0)) == user_progress + 1 else 0
        consume.append(
            {
                "exp_id": e["exp_id"],
                "user_id": e["user_id"],
                "drama_id": e["drama_id"],
                "episode_id": e["episode_id"],
                "channel": e["channel"],
                "pos": e["pos"],
                "ts": e["ts"],
                "play_duration_ms": p.get("play_duration_ms", "0"),
                "label_click": 1 if p else 0,
                "label_valid_play": p.get("is_valid_play", "0"),
                "label_finish": p.get("is_finish", "0"),
                "label_next_ep": p.get("is_next_ep", "0"),
                "is_cold_user": 1 if int(user.get("active_days_30d", 0)) <= 2 else 0,
                "is_new_drama": drama.get("is_new", "0"),
                "same_drama_next": same_next,
                "progress_ep": user_progress,
            }
        )
    write_csv(
        warehouse_dir / "dwd" / "consume" / f"dt={dt}" / "part-00000.csv",
        consume,
        list(consume[0].keys()) if consume else [],
    )

    by_user: dict[str, list[dict]] = defaultdict(list)
    by_drama: dict[str, list[dict]] = defaultdict(list)
    for row in consume:
        by_user[row["user_id"]].append(row)
        by_drama[row["drama_id"]].append(row)

    feat_user: list[dict] = []
    for uid, u in users.items():
        rows = by_user.get(uid, [])
        long_term_genres = sorted(
            {dramas[d]["genre"] for d in split(u["long_term_drama_ids"]) if d in dramas}
        )
        feat_user.append(
            {
                "user_id": uid,
                "active_days_1d": u["active_days_1d"],
                "active_days_7d": u["active_days_7d"],
                "active_days_30d": u["active_days_30d"],
                "follow_rate": u["follow_rate"],
                "declared_genres": u["declared_genres"],
                "news_interest_tags": u["news_interest_tags"],
                "long_term_drama_ids": u["long_term_drama_ids"],
                "long_term_genres": "|".join(long_term_genres),
                "session_drama_ids": u["session_drama_ids"],
                "recent_click_cnt": sum(int(r["label_click"]) for r in rows),
                "recent_valid_play_cnt": sum(int(r["label_valid_play"]) for r in rows),
                "recent_finish_cnt": sum(int(r["label_finish"]) for r in rows),
            }
        )
    write_csv(
        warehouse_dir / "feature" / "user" / f"dt={dt}" / "part-00000.csv",
        feat_user,
        list(feat_user[0].keys()),
    )

    feat_drama: list[dict] = []
    today = datetime.strptime(dt, "%Y%m%d").date()
    for did, d in dramas.items():
        rows = by_drama.get(did, [])
        expose = len(rows)
        click = sum(int(r["label_click"]) for r in rows)
        valid = sum(int(r["label_valid_play"]) for r in rows)
        finish = sum(int(r["label_finish"]) for r in rows)
        next_ep = sum(int(r["label_next_ep"]) for r in rows)
        online = date.fromisoformat(d["online_time"])
        feat_drama.append(
            {
                "drama_id": did,
                "title": d["title"],
                "genre": d["genre"],
                "series_status": d["series_status"],
                "online_time": d["online_time"],
                "online_days": (today - online).days,
                "heat_prior": d["heat_prior"],
                "episode_count": d["episode_count"],
                "is_new": d["is_new"],
                "expose_cnt": expose,
                "click_cnt": click,
                "valid_play_cnt": valid,
                "finish_cnt": finish,
                "next_ep_cnt": next_ep,
                "ctr": safe_div(click, expose),
                "valid_play_rate": safe_div(valid, expose),
                "finish_rate": safe_div(finish, click),
                "next_ep_rate": safe_div(next_ep, finish),
            }
        )
    write_csv(
        warehouse_dir / "feature" / "drama" / f"dt={dt}" / "part-00000.csv",
        feat_drama,
        list(feat_drama[0].keys()),
    )

    feat_seq: list[dict] = []
    for uid, u in users.items():
        session = sorted(
            by_user.get(uid, []), key=lambda r: r["ts"], reverse=True
        )[:20]
        session_dramas = [r["drama_id"] for r in session]
        session_episodes = [r["episode_id"] for r in session]
        pmap = {
            did: str(ep)
            for (h_uid, did), ep in progress.items()
            if h_uid == uid
        }
        feat_seq.append(
            {
                "user_id": uid,
                "session_drama_ids": "|".join(session_dramas),
                "session_episode_ids": "|".join(session_episodes),
                "long_term_drama_ids": u["long_term_drama_ids"],
                "progress_map": json.dumps(pmap, ensure_ascii=False),
                "seq_length": len(session_dramas) + len(split(u["long_term_drama_ids"])),
            }
        )
    write_csv(
        warehouse_dir / "feature" / "user_seq" / f"dt={dt}" / "part-00000.csv",
        feat_seq,
        list(feat_seq[0].keys()),
    )

    user_feat = {r["user_id"]: r for r in feat_user}
    drama_feat = {r["drama_id"]: r for r in feat_drama}
    seq_feat = {r["user_id"]: r for r in feat_seq}
    rank_samples: list[dict] = []
    recall_samples: list[dict] = []
    for row in consume:
        u = user_feat[row["user_id"]]
        d = drama_feat[row["drama_id"]]
        s = seq_feat[row["user_id"]]
        duration = int(episodes[row["episode_id"]]["duration_ms"])
        bucket = 1 if duration < 70_000 else 2 if duration < 110_000 else 3 if duration < 150_000 else 4
        rank_samples.append(
            {
                "sample_id": row["exp_id"],
                "user_id": row["user_id"],
                "drama_id": row["drama_id"],
                "episode_id": row["episode_id"],
                "channel": row["channel"],
                "pos": row["pos"],
                "label_click": row["label_click"],
                "label_valid_play": row["label_valid_play"],
                "label_finish": row["label_finish"],
                "label_next_ep": row["label_next_ep"],
                "duration_bucket": bucket,
                "user_feature_json": json.dumps(
                    {
                        "active_days_7d": u["active_days_7d"],
                        "follow_rate": u["follow_rate"],
                        "declared_genres": split(u["declared_genres"]),
                        "news_interest_tags": split(u["news_interest_tags"]),
                        "recent_finish_cnt": u["recent_finish_cnt"],
                    },
                    ensure_ascii=False,
                ),
                "drama_feature_json": json.dumps(
                    {
                        "genre": d["genre"],
                        "series_status": d["series_status"],
                        "online_days": d["online_days"],
                        "heat_prior": d["heat_prior"],
                        "ctr": d["ctr"],
                        "finish_rate": d["finish_rate"],
                        "is_new": d["is_new"],
                    },
                    ensure_ascii=False,
                ),
                "seq_feature_json": json.dumps(
                    {
                        "session_drama_ids": split(s["session_drama_ids"]),
                        "long_term_drama_ids": split(s["long_term_drama_ids"]),
                        "progress_map": json.loads(s["progress_map"]),
                    },
                    ensure_ascii=False,
                ),
            }
        )
        positive = str(row["label_valid_play"]) == "1"
        negative = int(row["label_click"]) == 0
        if positive or negative:
            recall_samples.append(
                {
                    "sample_id": f"{row['exp_id']}_{'pos' if positive else 'neg'}",
                    "user_id": row["user_id"],
                    "drama_id": row["drama_id"],
                    "episode_id": row["episode_id"],
                    "label": 1 if positive else 0,
                    "negative_type": "none" if positive else "exposure_unclicked",
                    "user_feature_json": json.dumps(
                        {
                            "declared_genres": split(u["declared_genres"]),
                            "news_interest_tags": split(u["news_interest_tags"]),
                            "active_days_30d": u["active_days_30d"],
                            "follow_rate": u["follow_rate"],
                        },
                        ensure_ascii=False,
                    ),
                    "item_feature_json": json.dumps(
                        {
                            "genre": d["genre"],
                            "heat_prior": d["heat_prior"],
                            "online_days": d["online_days"],
                            "is_new": d["is_new"],
                        },
                        ensure_ascii=False,
                    ),
                }
            )

    write_csv(
        warehouse_dir / "sample" / "rank" / f"dt={dt}" / "part-00000.csv",
        rank_samples,
        list(rank_samples[0].keys()),
    )
    write_csv(
        warehouse_dir / "sample" / "recall" / f"dt={dt}" / "part-00000.csv",
        recall_samples,
        list(recall_samples[0].keys()),
    )

    try:
        warehouse_display = str(warehouse_dir.resolve().relative_to(ROOT))
    except ValueError:
        warehouse_display = str(warehouse_dir.resolve())

    summary = {
        "dt": dt,
        "warehouse": warehouse_display,
        "tables": {
            "dwd_consume": len(consume),
            "feat_user": len(feat_user),
            "feat_drama": len(feat_drama),
            "feat_user_seq": len(feat_seq),
            "sample_rank": len(rank_samples),
            "sample_recall": len(recall_samples),
        },
        "label_rates": {
            "click": safe_div(sum(int(r["label_click"]) for r in consume), len(consume)),
            "valid_play": safe_div(sum(int(r["label_valid_play"]) for r in consume), len(consume)),
            "finish": safe_div(sum(int(r["label_finish"]) for r in consume), len(consume)),
        },
    }
    (warehouse_dir / "manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dt", default=datetime.now().strftime("%Y%m%d"))
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="seed-like input directory containing users/dramas/episodes/history/exposures/plays",
    )
    parser.add_argument(
        "--warehouse-dir",
        type=Path,
        default=DEFAULT_WAREHOUSE_DIR,
        help="output directory for warehouse tables",
    )
    args = parser.parse_args()
    run(args.dt, args.data_dir, args.warehouse_dir)


if __name__ == "__main__":
    main()

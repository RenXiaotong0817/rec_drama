#!/usr/bin/env python3
"""
模块：本地 seed 数据生成
作用：生成可复现的用户/剧/集/曝光/播放 CSV，供离线与在线本地模式使用。
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "seed"
RNG = random.Random(20261204)
TODAY = date(2026, 12, 4)

GENRES = ["都市", "古装", "悬疑", "甜宠", "逆袭", "年代", "脑洞", "家庭"]
CHANNELS = ["feed", "search", "push", "topic"]
NEWS_TAGS = ["财经", "体育", "娱乐", "科技", "社会", "汽车"]
AGE_BUCKETS = ["18-24", "25-30", "31-40", "41-50", "50+"]
CITY_LEVELS = ["T1", "T2", "T3", "T4"]

DRAMA_TITLES = [
    "逆风翻盘", "归途有你", "长安旧梦", "暗巷追凶", "心动信号",
    "重生九零", "迷雾档案", "山海奇谈", "家里的光", "破局者",
    "晚风知我意", "锦衣夜行", "无声证词", "甜度超标", "王牌归来",
    "弄堂烟火", "未来来信", "一屋三餐", "步步为营", "总裁请签字",
]


def write_csv(name: str, header: list[str], rows: list[list[object]]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)} rows={len(rows)}")


def exposure_split(exp_id: str) -> str:
    """Deterministic train/valid/test split keyed by exposure id."""
    bucket = int(hashlib.md5(exp_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "valid"
    return "test"


def build_dramas() -> tuple[list[dict], list[dict]]:
    dramas: list[dict] = []
    episodes: list[dict] = []
    for i in range(1, 61):
        drama_id = f"d{i:03d}"
        genre = GENRES[(i - 1) % len(GENRES)]
        days_online = RNG.randint(0, 240)
        online_date = TODAY - timedelta(days=days_online)
        status = "连载" if RNG.random() < 0.35 else "完结"
        ep_count = RNG.randint(6, 12)
        # New dramas intentionally get a wide heat spread so exploration matters.
        heat = round(RNG.uniform(0.10, 0.95), 4)
        if days_online <= 14:
            heat = round(min(0.98, heat + 0.15), 4)
        title = f"{DRAMA_TITLES[(i - 1) % len(DRAMA_TITLES)]}·{i:02d}"
        dramas.append(
            {
                "drama_id": drama_id,
                "title": title,
                "genre": genre,
                "series_status": status,
                "online_time": online_date.isoformat(),
                "heat_prior": heat,
                "episode_count": ep_count,
                "is_new": int(days_online <= 14),
            }
        )
        for ep in range(1, ep_count + 1):
            episodes.append(
                {
                    "episode_id": f"{drama_id}-e{ep:02d}",
                    "drama_id": drama_id,
                    "ep_no": ep,
                    "duration_ms": RNG.randrange(55_000, 185_000, 5_000),
                    "title": f"{title} 第{ep}集",
                }
            )
    return dramas, episodes


def build_users(dramas: list[dict]) -> tuple[list[dict], list[dict]]:
    by_genre: dict[str, list[str]] = {g: [] for g in GENRES}
    for drama in dramas:
        by_genre[drama["genre"]].append(drama["drama_id"])

    users: list[dict] = []
    history: list[dict] = []
    for i in range(1, 301):
        user_id = f"u{i:04d}"
        declared = RNG.sample(GENRES, RNG.randint(1, 3))
        news = RNG.sample(NEWS_TAGS, RNG.randint(1, 3))
        long_term: list[str] = []
        for genre in declared:
            pool = by_genre[genre]
            long_term.extend(RNG.sample(pool, min(len(pool), RNG.randint(1, 3))))
        RNG.shuffle(long_term)
        session = long_term[: RNG.randint(1, min(3, len(long_term)))]
        users.append(
            {
                "user_id": user_id,
                "gender": RNG.choice(["F", "M", "U"]),
                "age_bucket": RNG.choice(AGE_BUCKETS),
                "city_level": RNG.choice(CITY_LEVELS),
                "declared_genres": "|".join(declared),
                "news_interest_tags": "|".join(news),
                "active_days_1d": RNG.randint(0, 1),
                "active_days_7d": RNG.randint(0, 7),
                "active_days_30d": RNG.randint(1, 30),
                "follow_rate": round(RNG.uniform(0.0, 1.0), 4),
                "long_term_drama_ids": "|".join(long_term),
                "session_drama_ids": "|".join(session),
            }
        )

        consumed = RNG.sample([d["drama_id"] for d in dramas], RNG.randint(4, 8))
        for drama_id in consumed:
            drama = next(d for d in dramas if d["drama_id"] == drama_id)
            progress = RNG.randint(1, drama["episode_count"])
            history.append(
                {
                    "user_id": user_id,
                    "drama_id": drama_id,
                    "episode_id": f"{drama_id}-e{progress:02d}",
                    "progress_ep": progress,
                }
            )
    return users, history


def build_traffic(
    users: list[dict], dramas: list[dict], episodes: list[dict]
) -> tuple[list[dict], list[dict]]:
    episodes_by_drama: dict[str, list[dict]] = {}
    for ep in episodes:
        episodes_by_drama.setdefault(ep["drama_id"], []).append(ep)

    exposures: list[dict] = []
    plays: list[dict] = []
    for i in range(1, 6001):
        user = RNG.choice(users)
        drama = RNG.choice(dramas)
        ep = RNG.choice(episodes_by_drama[drama["drama_id"]])
        exp_id = f"x{i:07d}"
        ts = datetime(2026, 12, 3, 0, 0, 0) + timedelta(seconds=RNG.randint(0, 86_399))
        clicked = RNG.random() < 0.32
        exposures.append(
            {
                "exp_id": exp_id,
                "user_id": user["user_id"],
                "drama_id": drama["drama_id"],
                "episode_id": ep["episode_id"],
                "channel": RNG.choice(CHANNELS),
                "pos": RNG.randint(1, 20),
                "ts": ts.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
        if clicked:
            valid = RNG.random() < 0.72
            finish = valid and RNG.random() < 0.46
            next_ep = finish and RNG.random() < 0.55
            play_ms = ep["duration_ms"] if finish else RNG.randint(1_000, ep["duration_ms"])
            plays.append(
                {
                    "exp_id": exp_id,
                    "play_duration_ms": play_ms,
                    "is_valid_play": int(valid),
                    "is_finish": int(finish),
                    "is_next_ep": int(next_ep),
                }
            )
    return exposures, plays


def main() -> None:
    dramas, episodes = build_dramas()
    users, history = build_users(dramas)
    exposures, plays = build_traffic(users, dramas, episodes)

    write_csv(
        "dramas.csv",
        [
            "drama_id",
            "title",
            "genre",
            "series_status",
            "online_time",
            "heat_prior",
            "episode_count",
            "is_new",
        ],
        [[d[k] for k in d] for d in dramas],
    )
    write_csv(
        "episodes.csv",
        ["episode_id", "drama_id", "ep_no", "duration_ms", "title"],
        [[e[k] for k in e] for e in episodes],
    )
    write_csv(
        "users.csv",
        [
            "user_id",
            "gender",
            "age_bucket",
            "city_level",
            "declared_genres",
            "news_interest_tags",
            "active_days_1d",
            "active_days_7d",
            "active_days_30d",
            "follow_rate",
            "long_term_drama_ids",
            "session_drama_ids",
        ],
        [[u[k] for k in u] for u in users],
    )
    write_csv(
        "history.csv",
        ["user_id", "drama_id", "episode_id", "progress_ep"],
        [[h[k] for k in h] for h in history],
    )
    write_csv(
        "exposures.csv",
        ["exp_id", "user_id", "drama_id", "episode_id", "channel", "pos", "ts"],
        [[e[k] for k in e] for e in exposures],
    )
    write_csv(
        "plays.csv",
        ["exp_id", "play_duration_ms", "is_valid_play", "is_finish", "is_next_ep"],
        [[p[k] for k in p] for p in plays],
    )
    write_csv(
        "split.csv",
        ["exp_id", "split"],
        [[e["exp_id"], exposure_split(e["exp_id"])] for e in exposures],
    )

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": 20261204,
        "genres": GENRES,
        "counts": {
            "users": len(users),
            "dramas": len(dramas),
            "episodes": len(episodes),
            "history": len(history),
            "exposures": len(exposures),
            "plays": len(plays),
        },
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {OUT.relative_to(ROOT) / 'manifest.json'}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
模块：召回离线评估
作用：对预计算 item/user 向量算 Recall@K，并可选对比题材 one-hot 基线。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.common import iter_recall_samples, load_split, write_json  # noqa: E402

# 题材空间按数据动态构建（seed 是固定的 8 个，KuaiRec 等公开集是不同的类目名）。
# 上限只用来防脏数据把维度撑爆；正常数据应全部保留，否则大量 item 会落成零向量。
MAX_GENRES = 5000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--warehouse-dir", type=Path, required=True)
    parser.add_argument("--dt", required=True)
    parser.add_argument("--item-vectors", type=Path, required=True)
    parser.add_argument("--user-vectors", type=Path, required=True)
    parser.add_argument("--ks", default="10,50", help="comma-separated K list")
    parser.add_argument("--split", default="test", choices=("valid", "test"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--compare-genre-baseline", action="store_true")
    parser.add_argument(
        "--compare-popularity-baseline",
        action="store_true",
        help="compare against a train-split popularity ranking (strong baseline on weak-profile data)",
    )
    return parser.parse_args()


def l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 0:
        return [0.0] * len(vector)
    return [v / norm for v in vector]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def similarity(query: list[float], item_vector: list[float] | dict[int, float]) -> float:
    if isinstance(item_vector, dict):
        return sum(query[index] * weight for index, weight in item_vector.items())
    return cosine(query, item_vector)


def build_genre_space(data_dir: Path, max_genres: int = MAX_GENRES) -> list[str]:
    counts: dict[str, int] = {}
    with (data_dir / "dramas.csv").open(newline="", encoding="utf-8") as handle:
        for drama in csv.DictReader(handle):
            genre = (drama.get("genre") or "").strip()
            if genre:
                counts[genre] = counts.get(genre, 0) + 1
    # 用户侧题材也要进空间：公开集的 item 类目和用户兴趣标签未必一一对齐。
    with (data_dir / "users.csv").open(newline="", encoding="utf-8") as handle:
        for user in csv.DictReader(handle):
            for genre in (g.strip() for g in (user.get("declared_genres") or "").split("|")):
                if genre and genre not in counts:
                    counts[genre] = 0
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [genre for genre, _ in ordered[:max_genres]]


def genre_item_vectors(data_dir: Path, genres: list[str]) -> dict[str, dict[int, float]]:
    """题材基线：item 只保留题材一维（稀疏），排序交给热度 tiebreak。

    早期版本把 heat_prior 混进余弦里，结果「无热度的同题材剧」永远压过真热门，
    排序退化成按 id 取前 K，基线数字没有意义。
    """
    index = {genre: i for i, genre in enumerate(genres)}
    vectors: dict[str, dict[int, float]] = {}
    with (data_dir / "dramas.csv").open(newline="", encoding="utf-8") as handle:
        for drama in csv.DictReader(handle):
            position = index.get((drama.get("genre") or "").strip())
            if position is None:
                continue
            vectors[drama["drama_id"]] = {position: 1.0}
    return vectors


def genre_user_vector(user_row: dict[str, str], genres: list[str]) -> list[float] | None:
    index = {genre: i for i, genre in enumerate(genres)}
    vector = [0.0] * len(genres)
    raw = user_row.get("declared_genres") or ""
    for genre in (g.strip() for g in raw.split("|")):
        position = index.get(genre)
        if position is not None:
            vector[position] += 1.0
    if not any(vector):
        # 没有题材标签 -> 该用户在这条基线上没有查询向量，跳过比乱排更诚实。
        return None
    return l2_normalize(vector)


def popularity_user_vectors(user_ids: Iterable[str]) -> dict[str, list[float]]:
    return {user_id: [1.0] for user_id in user_ids}


def recall_at_k(
    user_vectors: dict[str, list[float] | None],
    item_vectors: dict[str, list[float] | dict[int, float]],
    positives: dict[str, set[str]],
    ks: list[int],
    tiebreak: dict[str, float] | None = None,
) -> dict[str, float]:
    """Rank by similarity; ties fall back to tiebreak (e.g. popularity) then id.

    One-hot genre baselines produce huge score ties, so without a popularity
    tie-break the ranking degenerates to "first ids in the file", which is not a
    baseline anyone would deploy.
    """
    item_ids = list(item_vectors.keys())
    item_matrix = [item_vectors[i] for i in item_ids]
    tie_scores = [float((tiebreak or {}).get(i, 0.0)) for i in item_ids]
    hits = {k: 0 for k in ks}
    total = 0
    max_k = max(ks)
    for user_id, pos_set in positives.items():
        query = user_vectors.get(user_id)
        if query is None or not pos_set:
            continue
        scored = [
            (similarity(query, vec), tie_scores[i], item_ids[i])
            for i, vec in enumerate(item_matrix)
        ]
        scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
        ranked = [item for _, _, item in scored[:max_k]]
        total += 1
        for k in ks:
            top = set(ranked[:k])
            if top & pos_set:
                hits[k] += 1
    if total == 0:
        return {f"recall@{k}": 0.0 for k in ks} | {"users": 0}
    return {f"recall@{k}": hits[k] / total for k in ks} | {"users": total}


def main() -> int:
    args = parse_args()
    ks = [int(x) for x in args.ks.split(",") if x.strip()]
    item_vectors = {
        str(k): l2_normalize([float(x) for x in v])
        for k, v in json.loads(args.item_vectors.read_text(encoding="utf-8")).items()
    }
    user_vectors = {
        str(k): l2_normalize([float(x) for x in v])
        for k, v in json.loads(args.user_vectors.read_text(encoding="utf-8")).items()
    }
    split_by_id = load_split(args.data_dir.resolve())
    positives: dict[str, set[str]] = defaultdict(set)
    for row in iter_recall_samples(
        args.warehouse_dir.resolve(),
        args.dt,
        split_by_id,
        allowed_splits={args.split},
    ):
        if int(float(row.get("label") or 0)) != 1:
            continue
        positives[row["user_id"]].add(row["drama_id"])

    report = {
        "split": args.split,
        "model": recall_at_k(user_vectors, item_vectors, positives, ks),
    }

    train_counts: dict[str, int] = {}
    if args.compare_genre_baseline or args.compare_popularity_baseline:
        for row in iter_recall_samples(
            args.warehouse_dir.resolve(),
            args.dt,
            split_by_id,
            allowed_splits={"train"},
        ):
            if int(float(row.get("label") or 0)) == 1:
                train_counts[row["drama_id"]] = train_counts.get(row["drama_id"], 0) + 1
    train_popularity = {drama_id: float(count) for drama_id, count in train_counts.items()}

    if args.compare_genre_baseline:
        data_dir = args.data_dir.resolve()
        genres = build_genre_space(data_dir)
        g_items = genre_item_vectors(data_dir, genres)
        users = {}
        with (data_dir / "users.csv").open(newline="", encoding="utf-8") as handle:
            for user in csv.DictReader(handle):
                users[user["user_id"]] = genre_user_vector(user, genres)
        report["genre_baseline"] = recall_at_k(
            users, g_items, positives, ks, tiebreak=train_popularity
        )
        report["genre_space_size"] = len(genres)
        report["genre_baseline_items"] = len(g_items)
        model_recall = report["model"]
        base_recall = report["genre_baseline"]
        report["delta_vs_genre"] = {
            f"recall@{k}": round(
                float(model_recall[f"recall@{k}"]) - float(base_recall[f"recall@{k}"]), 6
            )
            for k in ks
        }

    if args.compare_popularity_baseline:
        pop_items = {drama_id: [score] for drama_id, score in train_popularity.items()}
        pop_users = popularity_user_vectors(positives.keys())
        report["popularity_baseline"] = recall_at_k(pop_users, pop_items, positives, ks)
        report["popularity_baseline_items"] = len(pop_items)
        model_recall = report["model"]
        pop_recall = report["popularity_baseline"]
        report["delta_vs_popularity"] = {
            f"recall@{k}": round(
                float(model_recall[f"recall@{k}"]) - float(pop_recall[f"recall@{k}"]), 6
            )
            for k in ks
        }

    if args.out:
        write_json(args.out, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

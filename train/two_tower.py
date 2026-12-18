#!/usr/bin/env python3
"""
模块：双塔召回训练
作用：在 sample/recall 上训练 user/item 塔，导出 item_vectors / user_vectors 供近线建索引。
说明：依赖 PyTorch；在线用预计算 user 向量或历史均值，不在请求里跑 Python。
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.common import (  # noqa: E402
    as_float,
    as_list,
    fnv1a,
    iter_recall_samples,
    load_split,
    utc_now,
    write_json,
)

DEFAULT_DIM = 32
SIDE_HASH_DIM = 64


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--warehouse-dir", type=Path, required=True)
    parser.add_argument("--dt", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-version", default=None)
    parser.add_argument("--dim", type=int, default=DEFAULT_DIM)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument(
        "--loss",
        default="softmax",
        choices=("softmax", "bpr"),
        help="softmax: in-batch negatives; bpr: pairwise loss against sampled negatives",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def side_hash_indices(features: dict, prefix: str, dim: int = SIDE_HASH_DIM) -> list[int]:
    indices: list[int] = []
    for genre in as_list(features.get("declared_genres"))[:5]:
        indices.append(fnv1a(f"{prefix}|genre|{genre}") % dim)
    genre = str(features.get("genre") or "")
    if genre:
        indices.append(fnv1a(f"{prefix}|genre|{genre}") % dim)
    heat = as_float(features.get("heat_prior"))
    indices.append(fnv1a(f"{prefix}|heat|{int(heat * 10)}") % dim)
    follow = as_float(features.get("follow_rate"))
    indices.append(fnv1a(f"{prefix}|follow|{int(follow * 100)}") % dim)
    is_new = str(features.get("is_new") or "0")
    indices.append(fnv1a(f"{prefix}|new|{is_new}") % dim)
    active = as_float(features.get("active_days_30d"))
    indices.append(fnv1a(f"{prefix}|active|{int(active)}") % dim)
    return sorted(set(indices)) or [0]


class TwoTower(nn.Module):
    def __init__(self, n_users: int, n_items: int, dim: int) -> None:
        super().__init__()
        self.user_id = nn.Embedding(n_users, dim)
        self.item_id = nn.Embedding(n_items, dim)
        self.user_side = nn.Linear(SIDE_HASH_DIM, dim, bias=False)
        self.item_side = nn.Linear(SIDE_HASH_DIM, dim, bias=False)
        self.user_mlp = nn.Sequential(nn.Linear(dim * 2, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.item_mlp = nn.Sequential(nn.Linear(dim * 2, dim), nn.ReLU(), nn.Linear(dim, dim))
        nn.init.normal_(self.user_id.weight, std=0.01)
        nn.init.normal_(self.item_id.weight, std=0.01)

    def encode_user(self, user_idx: torch.Tensor, side: torch.Tensor) -> torch.Tensor:
        emb = torch.cat([self.user_id(user_idx), self.user_side(side)], dim=-1)
        return F.normalize(self.user_mlp(emb), dim=-1)

    def encode_item(self, item_idx: torch.Tensor, side: torch.Tensor) -> torch.Tensor:
        emb = torch.cat([self.item_id(item_idx), self.item_side(side)], dim=-1)
        return F.normalize(self.item_mlp(emb), dim=-1)


def load_rows(
    warehouse_dir: Path,
    dt: str,
    split_by_id: dict[str, str],
    allowed: set[str],
    max_rows: int,
) -> list[dict]:
    rows = []
    for row in iter_recall_samples(
        warehouse_dir, dt, split_by_id, allowed_splits=allowed, max_rows=max_rows
    ):
        rows.append(row)
    return rows


def build_side_bag(indices: list[int], dim: int = SIDE_HASH_DIM) -> torch.Tensor:
    bag = torch.zeros(dim, dtype=torch.float32)
    for idx in indices:
        bag[idx] = 1.0
    return bag


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    data_dir = args.data_dir.resolve()
    warehouse_dir = args.warehouse_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    split_by_id = load_split(data_dir)
    if not split_by_id:
        # Fall back: put everything in train if no split (should be rare).
        print("warning: split.csv missing; treating all recall rows as train", file=sys.stderr)

    train_rows = load_rows(warehouse_dir, args.dt, split_by_id, {"train"}, args.max_rows)
    if not train_rows:
        print("no recall training rows", file=sys.stderr)
        return 1

    users = sorted({row["user_id"] for row in train_rows})
    items = sorted({row["drama_id"] for row in train_rows})
    # Also include all dramas from seed for full catalog export.
    dramas_path = data_dir / "dramas.csv"
    if dramas_path.is_file():
        with dramas_path.open(newline="", encoding="utf-8") as handle:
            for drama in csv.DictReader(handle):
                if drama["drama_id"] not in items:
                    items.append(drama["drama_id"])
        items = sorted(items)
    users_path = data_dir / "users.csv"
    if users_path.is_file():
        with users_path.open(newline="", encoding="utf-8") as handle:
            for user in csv.DictReader(handle):
                if user["user_id"] not in users:
                    users.append(user["user_id"])
        users = sorted(users)

    user2i = {u: i for i, u in enumerate(users)}
    item2i = {d: i for i, d in enumerate(items)}

    # Cache side features from training rows (last write wins).
    user_side: dict[str, list[int]] = {}
    item_side: dict[str, list[int]] = {}
    item_meta: dict[str, dict] = {}
    for row in train_rows:
        ufeat = json.loads(row["user_feature_json"])
        ifeat = json.loads(row["item_feature_json"])
        user_side[row["user_id"]] = side_hash_indices(ufeat, "u")
        item_side[row["drama_id"]] = side_hash_indices(ifeat, "i")
        item_meta[row["drama_id"]] = ifeat

    if dramas_path.is_file():
        with dramas_path.open(newline="", encoding="utf-8") as handle:
            for drama in csv.DictReader(handle):
                did = drama["drama_id"]
                if did not in item_side:
                    meta = {
                        "genre": drama.get("genre", ""),
                        "heat_prior": drama.get("heat_prior", "0"),
                        "is_new": drama.get("is_new", "0"),
                    }
                    item_side[did] = side_hash_indices(meta, "i")
                    item_meta[did] = meta

    if users_path.is_file():
        with users_path.open(newline="", encoding="utf-8") as handle:
            for user in csv.DictReader(handle):
                uid = user["user_id"]
                if uid not in user_side:
                    genres = [g for g in (user.get("declared_genres") or "").split("|") if g]
                    meta = {
                        "declared_genres": genres,
                        "follow_rate": user.get("follow_rate", "0"),
                        "active_days_30d": user.get("active_days_30d", "0"),
                    }
                    user_side[uid] = side_hash_indices(meta, "u")

    positives = [row for row in train_rows if int(float(row.get("label") or 0)) == 1]
    if not positives:
        print("no positive recall labels", file=sys.stderr)
        return 1

    negatives: dict[str, list[str]] = {}
    for row in train_rows:
        if int(float(row.get("label") or 0)) == 0:
            negatives.setdefault(row["user_id"], []).append(row["drama_id"])
    if args.loss == "bpr" and not negatives:
        print("no negative recall rows; falling back to softmax loss", file=sys.stderr)
        args.loss = "softmax"

    model = TwoTower(len(users), len(items), args.dim)
    opt = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    rng = random.Random(args.seed)

    def encoder_inputs(rows: list[dict]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u_idx = torch.tensor([user2i[r["user_id"]] for r in rows], dtype=torch.long)
        u_side = torch.stack([build_side_bag(user_side[r["user_id"]]) for r in rows])
        i_side = torch.stack([build_side_bag(item_side[r["drama_id"]]) for r in rows])
        return u_idx, u_side, i_side

    model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        n_batches = 0
        for start in range(0, len(positives), args.batch_size):
            batch = positives[start : start + args.batch_size]
            if args.loss == "bpr":
                pairs = [
                    (row, rng.choice(negatives[row["user_id"]]))
                    for row in batch
                    if negatives.get(row["user_id"])
                ]
                if not pairs:
                    continue
                pos_rows = [row for row, _ in pairs]
                u_idx, u_side, i_pos_side = encoder_inputs(pos_rows)
                neg_side = torch.stack(
                    [build_side_bag(item_side[neg]) for _, neg in pairs]
                )
                neg_idx = torch.tensor(
                    [item2i[neg] for _, neg in pairs], dtype=torch.long
                )
                u_emb = model.encode_user(u_idx, u_side)
                pos_emb = model.encode_item(
                    torch.tensor([item2i[row["drama_id"]] for row in pos_rows]), i_pos_side
                )
                neg_emb = model.encode_item(neg_idx, neg_side)
                score = (u_emb * pos_emb).sum(-1) - (u_emb * neg_emb).sum(-1)
                loss = -F.logsigmoid(score * 10.0).mean()
            else:
                if len(batch) < 2:
                    continue
                u_idx, u_side, i_side = encoder_inputs(batch)
                i_idx = torch.tensor(
                    [item2i[r["drama_id"]] for r in batch], dtype=torch.long
                )
                u_emb = model.encode_user(u_idx, u_side)
                i_emb = model.encode_item(i_idx, i_side)
                logits = u_emb @ i_emb.t()
                labels = torch.arange(len(batch), dtype=torch.long)
                loss = F.cross_entropy(logits * 10.0, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            n_batches += 1
        avg = total_loss / max(n_batches, 1)
        print(
            f"epoch {epoch}/{args.epochs}: loss={args.loss} positives={len(positives)} avg={avg:.4f}",
            flush=True,
        )

    model.eval()
    with torch.no_grad():
        item_vectors: dict[str, list[float]] = {}
        for did, idx in item2i.items():
            side = build_side_bag(item_side.get(did, [0])).unsqueeze(0)
            emb = model.encode_item(torch.tensor([idx]), side)[0]
            item_vectors[did] = [round(float(x), 8) for x in emb.tolist()]

        user_vectors: dict[str, list[float]] = {}
        for uid, idx in user2i.items():
            side = build_side_bag(user_side.get(uid, [0])).unsqueeze(0)
            emb = model.encode_user(torch.tensor([idx]), side)[0]
            user_vectors[uid] = [round(float(x), 8) for x in emb.tolist()]

    model_version = args.model_version or f"two-tower-{args.dt}"
    manifest = {
        "format": "two_tower_v1",
        "model_version": model_version,
        "embedding_source": "two_tower",
        "dimension": args.dim,
        "user_count": len(user_vectors),
        "item_count": len(item_vectors),
        "epochs": args.epochs,
        "trained_at": utc_now(),
        "metric": "cosine",
    }
    write_json(out_dir / "item_vectors.json", item_vectors)
    write_json(out_dir / "user_vectors.json", user_vectors)
    write_json(out_dir / "two_tower_manifest.json", manifest)
    print(
        json.dumps(
            {
                "out_dir": str(out_dir),
                "model_version": model_version,
                "dimension": args.dim,
                "users": len(user_vectors),
                "items": len(item_vectors),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

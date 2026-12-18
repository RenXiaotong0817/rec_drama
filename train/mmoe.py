#!/usr/bin/env python3
"""
模块：MMoE 多任务精排（离线实验）
作用：在 hashed 稀疏特征上做 MMoE / shared-bottom 多任务训练，输出 AUC/GAUC 与可离线复算的权重 JSON。

与 hashed 线性基线同口径：特征拼装复用 train.common.feature_pairs/hashed_features，
所以能直接比较「加不加多专家 + 非线性」带来的差异。

产物：
  {out_dir}/{model_version}.json          权重（embedding / experts / gates / towers）
  {out_dir}/{model_version}-metrics.json  valid/test 的分任务指标

注意：在线 Java 目前只吃 linear_multitask_v1（`export_rank_model.py`），
本模型的在线推理需要纯 Java 前向（embedding mean-pool + MLP），尚未接入。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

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
    metrics_for,
    utc_now,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--warehouse-dir", type=Path, required=True)
    parser.add_argument("--dt", required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--model-version")
    parser.add_argument("--feature-dim", type=int, default=8192)
    parser.add_argument("--embed-dim", type=int, default=16)
    parser.add_argument("--expert-hidden", type=int, default=32)
    parser.add_argument("--tower-hidden", type=int, default=16)
    parser.add_argument("--experts", type=int, default=4)
    parser.add_argument(
        "--variant",
        default="mmoe",
        choices=("mmoe", "shared_bottom"),
        help="shared_bottom = 单专家（等价 shared MLP + 多任务头）",
    )
    parser.add_argument("--tasks", default="click,valid_play,finish")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--l2", type=float, default=1e-5)
    parser.add_argument("--row-stride", type=int, default=1)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--max-eval-rows", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.feature_dim <= 0 or args.embed_dim <= 0:
        parser.error("--feature-dim / --embed-dim must be positive")
    if args.experts <= 0:
        parser.error("--experts must be positive")
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    if args.row_stride <= 0:
        parser.error("--row-stride must be positive")
    if args.variant == "shared_bottom":
        args.experts = 1
    return args


class RowBag:
    """A batch of hashed feature rows packed for EmbeddingBag(mean)."""

    def __init__(self, indices: torch.Tensor, offsets: torch.Tensor, rows: int):
        self.indices = indices
        self.offsets = offsets
        self.rows = rows


def rows_to_bag(rows: list[list[int]], dimension: int) -> RowBag:
    flat: list[int] = []
    offsets: list[int] = [0]
    for row in rows:
        flat.extend(row)
        offsets.append(len(flat))
    return RowBag(
        indices=torch.tensor(flat, dtype=torch.long),
        offsets=torch.tensor(offsets[:-1], dtype=torch.long),
        rows=len(rows),
    )


class MMoERanker(nn.Module):
    def __init__(
        self,
        dimension: int,
        embed_dim: int,
        experts: int,
        expert_hidden: int,
        tower_hidden: int,
        task_count: int,
    ) -> None:
        super().__init__()
        self.embedding = nn.EmbeddingBag(dimension, embed_dim, mode="mean")
        self.experts = nn.ModuleList(
            nn.Sequential(
                nn.Linear(embed_dim, expert_hidden),
                nn.ReLU(),
                nn.Linear(expert_hidden, expert_hidden),
                nn.ReLU(),
            )
            for _ in range(experts)
        )
        self.gates = nn.ModuleList(nn.Linear(embed_dim, experts) for _ in range(task_count))
        self.towers = nn.ModuleList(
            nn.Sequential(
                nn.Linear(expert_hidden, tower_hidden),
                nn.ReLU(),
                nn.Linear(tower_hidden, 1),
            )
            for _ in range(task_count)
        )
        self.bias = nn.Parameter(torch.zeros(task_count))

    def forward(self, bag: RowBag) -> torch.Tensor:
        logits, _ = self.forward_with_gates(bag)
        return logits

    def forward_with_gates(self, bag: RowBag) -> tuple[torch.Tensor, list[torch.Tensor]]:
        pooled = self.embedding(bag.indices, bag.offsets)
        expert_outputs = torch.stack([expert(pooled) for expert in self.experts], dim=1)
        logits = []
        gates = []
        for index, (gate, tower) in enumerate(zip(self.gates, self.towers)):
            gating = torch.softmax(gate(pooled), dim=-1)
            fused = (expert_outputs * gating.unsqueeze(-1)).sum(dim=1)
            logits.append(tower(fused).squeeze(-1) + self.bias[index])
            gates.append(gating)
        return torch.stack(logits, dim=1), gates


def load_rows(
    warehouse_dir: Path,
    dt: str,
    split_by_id: dict[str, str],
    split: str,
    dimension: int,
    stride: int,
    max_rows: int,
    tasks: list[str],
) -> tuple[list[list[int]], torch.Tensor, list[str]]:
    indices: list[list[int]] = []
    labels: list[list[int]] = []
    users: list[str] = []
    for row in iter_samples(
        warehouse_dir,
        dt,
        split_by_id,
        allowed_splits={split},
        max_rows=max_rows,
        stride=stride,
    ):
        indices.append([index for index, _ in hashed_features(row, dimension)])
        labels.append([int(as_float(row.get(LABEL_COLUMNS[task]))) for task in tasks])
        users.append(row["user_id"])
    return indices, torch.tensor(labels, dtype=torch.float32), users


def to_json_matrix(tensor: torch.Tensor, digits: int = 6) -> list:
    data = tensor.detach().cpu().tolist()
    if data and isinstance(data[0], float):
        return [round(x, digits) for x in data]
    return [[round(x, digits) for x in row] for row in data]


def export_model(model: MMoERanker, args: argparse.Namespace, tasks: list[str]) -> dict:
    return {
        "model_type": "mmoe_multitask",
        "format": "mmoe_dense_v1",
        "variant": args.variant,
        "feature_version": FEATURE_VERSION,
        "dimension": args.feature_dim,
        "embed_dim": args.embed_dim,
        "expert_hidden": args.expert_hidden,
        "tower_hidden": args.tower_hidden,
        "experts": len(model.experts),
        "tasks": tasks,
        "pooling": "mean",
        "embedding": to_json_matrix(model.embedding.weight),
        "expert_weights": [to_json_matrix(expert[0].weight) for expert in model.experts],
        "expert_biases": [to_json_matrix(expert[0].bias) for expert in model.experts],
        "expert_out_weights": [to_json_matrix(expert[2].weight) for expert in model.experts],
        "expert_out_biases": [to_json_matrix(expert[2].bias) for expert in model.experts],
        "gate_weights": [to_json_matrix(gate.weight) for gate in model.gates],
        "gate_biases": [to_json_matrix(gate.bias) for gate in model.gates],
        "tower_weights": [to_json_matrix(tower[0].weight) for tower in model.towers],
        "tower_biases": [to_json_matrix(tower[0].bias) for tower in model.towers],
        "tower_out_weights": [to_json_matrix(tower[2].weight) for tower in model.towers],
        "tower_out_biases": [to_json_matrix(tower[2].bias) for tower in model.towers],
        "task_bias": [round(float(x), 6) for x in model.bias.detach().cpu().tolist()],
    }


def evaluate(
    model: MMoERanker,
    indices: list[list[int]],
    labels: torch.Tensor,
    users: list[str],
    tasks: list[str],
    batch_size: int,
) -> tuple[dict[str, dict], dict[str, list[float]]]:
    model.eval()
    probs = torch.zeros_like(labels)
    gate_sums = {task: torch.zeros(len(model.experts)) for task in tasks}
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch = indices[start : start + batch_size]
            bag = rows_to_bag(batch, model.embedding.num_embeddings)
            logits, gates = model.forward_with_gates(bag)
            probs[start : start + len(batch)] = torch.sigmoid(logits)
            for position, task in enumerate(tasks):
                gate_sums[task] += gates[position].sum(dim=0)
    result: dict[str, dict] = {}
    for position, task in enumerate(tasks):
        task_labels = [int(x) for x in labels[:, position].tolist()]
        task_scores = [float(x) for x in probs[:, position].tolist()]
        result[task] = metrics_for(task_labels, task_scores, users)
    rows = max(len(indices), 1)
    gate_usage = {
        task: [round(float(x) / rows, 4) for x in gate_sums[task].tolist()] for task in tasks
    }
    return result, gate_usage


def main() -> int:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    warehouse_dir = args.warehouse_dir.resolve()
    split_by_id = load_split(data_dir)
    if not split_by_id:
        print(f"split.csv not found in {data_dir}", file=sys.stderr)
        return 1

    tasks = [task for task in args.tasks.split(",") if task]
    unknown = [task for task in tasks if task not in TASKS]
    if unknown:
        print(f"unknown tasks: {unknown}", file=sys.stderr)
        return 1

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model_version = args.model_version or f"mmoe-{args.dt}"
    out_dir = args.out_dir or (data_dir.parent / "models" / model_version)

    print(f"loading train rows (stride={args.row_stride})", file=sys.stderr)
    train_indices, train_labels, _ = load_rows(
        warehouse_dir,
        args.dt,
        split_by_id,
        "train",
        args.feature_dim,
        args.row_stride,
        args.max_rows,
        tasks,
    )
    if not train_indices:
        print("no training rows found", file=sys.stderr)
        return 1
    positive_counts = {
        task: int(train_labels[:, position].sum().item())
        for position, task in enumerate(tasks)
    }
    active = [
        task
        for position, task in enumerate(tasks)
        if positive_counts[task] > 0 and positive_counts[task] < len(train_indices)
    ]
    if not active:
        print(f"no usable task labels (counts={positive_counts})", file=sys.stderr)
        return 1
    if len(active) != len(tasks):
        print(
            f"dropping tasks without both classes: {sorted(set(tasks) - set(active))}",
            file=sys.stderr,
        )
    active_positions = [tasks.index(task) for task in active]
    labels = train_labels[:, active_positions]

    model = MMoERanker(
        dimension=args.feature_dim,
        embed_dim=args.embed_dim,
        experts=args.experts,
        expert_hidden=args.expert_hidden,
        tower_hidden=args.tower_hidden,
        task_count=len(active),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.l2)
    order = torch.randperm(len(train_indices), generator=torch.Generator().manual_seed(args.seed))

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        batches = 0
        for start in range(0, len(order), args.batch_size):
            batch_positions = order[start : start + args.batch_size].tolist()
            bag = rows_to_bag([train_indices[i] for i in batch_positions], args.feature_dim)
            bag.indices = bag.indices.to(device)
            bag.offsets = bag.offsets.to(device)
            target = labels[batch_positions].to(device)
            logits = model(bag)
            loss = F.binary_cross_entropy_with_logits(logits, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item())
            batches += 1
        print(
            f"epoch {epoch}/{args.epochs}: rows={len(train_indices)} batches={batches} "
            f"loss={total / max(batches, 1):.4f}",
            file=sys.stderr,
        )

    metrics = {
        "model_version": model_version,
        "model_type": "mmoe_multitask",
        "variant": args.variant,
        "feature_version": FEATURE_VERSION,
        "dimension": args.feature_dim,
        "tasks": active,
        "training": {
            "rows": len(train_indices),
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "row_stride": args.row_stride,
            "experts": args.experts,
            "embed_dim": args.embed_dim,
            "positive_counts": positive_counts,
        },
        "splits": {},
    }
    for split in ("valid", "test"):
        eval_indices, eval_labels, eval_users = load_rows(
            warehouse_dir,
            args.dt,
            split_by_id,
            split,
            args.feature_dim,
            args.row_stride,
            args.max_eval_rows,
            tasks,
        )
        if not eval_indices:
            continue
        split_metrics, gate_usage = evaluate(
            model,
            eval_indices,
            eval_labels[:, active_positions],
            eval_users,
            active,
            args.batch_size,
        )
        metrics["splits"][split] = {
            "rows": len(eval_indices),
            "tasks": split_metrics,
            "gate_usage": gate_usage,
        }

    payload = export_model(model, args, active)
    payload["model_version"] = model_version
    payload["trained_at"] = utc_now()
    model_path = out_dir / f"{model_version}.json"
    metrics_path = out_dir / f"{model_version}-metrics.json"
    write_json(model_path, payload)
    write_json(metrics_path, metrics)

    summary = {
        "model": str(model_path),
        "metrics": str(metrics_path),
        "model_version": model_version,
        "tasks": active,
        "params": sum(p.numel() for p in model.parameters()),
        "test": {
            task: {
                "auc": metrics["splits"].get("test", {}).get("tasks", {}).get(task, {}).get("auc"),
                "gauc": metrics["splits"].get("test", {}).get("tasks", {}).get(task, {}).get("gauc"),
            }
            for task in active
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
模块：多任务精排变体（离线实验）
作用：在 hashed 稀疏特征上对比 shared-bottom / MMoE / PLE(CGC) / SENet / DIN / 轻量序列 Transformer(HSTU 风格)。

统一口径：与 train/mmoe.py、train_baseline.py（hashed LR）一致——
  train.common.hashed_features + iter_samples(--row-stride) + metrics_for(AUC/GAUC)。
序列特征来自 sample 的 seq_feature_json：session_drama_ids + long_term_drama_ids（截断到 HISTORY_MAX）。

说明（避免夸大）：
  - ple    : 单层 CGC（1 个 shared expert + 每任务 1 个 task expert + 每任务 gate），非完整多层 PLE。
  - senet  : embedding mean-pool 后做 squeeze-excitation 门控，再进 MMoE 专家层。
  - din    : 历史剧 target attention（q=候选剧，k/v=历史剧），无历史权重 embedding、无 bias 修正。
  - hstu   : 轻量 TransformerEncoder（候选 token + 历史 token，1 层 2 头），未实现 relu² 注意力核 / 相对位置偏置。
  - widedeep: 多任务 Wide&Deep——wide=每任务 hashed 稀疏线性（bucket 维表求和），deep=共享 MLP，输出相加。
  - deepfm : 多任务 DeepFM——FM 一阶（每任务稀疏线性）+ 二阶（Σv 平方差）+ 共享 deep MLP。
  - dcn    : 多任务 DCN（原版 cross：x_{l+1}=x0*(w^T x_l)+x_l，2 层）+ deep MLP，拼接后接任务塔；未做 DCN-v2 低秩。
  - combo  : 组合变体 = HSTU 序列向量 → 与 mean-pool 拼接 → DCN 2 层 cross + deep MLP → PLE（1 shared + 1/task gate）多任务头。
  - epnet  : Embedding Personalized Network —— 用 personal prior（user_id/channel/pos/duration + user_feature_json）生成 sigmoid 门，逐维缩放 mean-pool embedding；4 专家 MMoE + 任务塔。
  - ppnet  : Parameter Personalized Network —— 不改 embedding，用 personal prior gate 每个专家 DNN 的每个隐层（hidden ⊙ sigmoid(gate_l(personal))）。
  - pepnet : EPNet + PPNet 同时开（embedding 门控 + 专家隐层门控）。
正交开关：`--se` 在 pooled embedding 上叠 SENet 门（σ(W₂ReLU(W₁x))⊙x），可与任意变体（widedeep/deepfm/dcn/din/hstu/combo 等）组合；`senet` 变体自身已含 SE。
产物：{out_dir}/{model_version}.json（配置+指标）与 {model_version}.pt（state_dict），供后续接入复算。
"""

from __future__ import annotations

import argparse
import json
import math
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
    fnv1a,
    hashed_features,
    iter_samples,
    load_split,
    metrics_for,
    utc_now,
    write_json,
)

VARIANTS = (
    "shared_bottom",
    "mmoe",
    "ple",
    "senet",
    "din",
    "hstu",
    "widedeep",
    "deepfm",
    "dcn",
    "combo",
    "epnet",
    "ppnet",
    "pepnet",
)
ITEM_BUCKETS = 16384
HISTORY_MAX = 16


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--warehouse-dir", type=Path, required=True)
    parser.add_argument("--dt", required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--model-version")
    parser.add_argument("--variant", choices=VARIANTS, default="ple")
    parser.add_argument(
        "--se",
        action="store_true",
        help="正交开关：在 pooled embedding 上叠 SENet 门控（可与 widedeep/deepfm/dcn/din/hstu/combo 等任意变体组合）",
    )
    parser.add_argument("--feature-dim", type=int, default=8192)
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--history-dim", type=int, default=16)
    parser.add_argument("--experts", type=int, default=4)
    parser.add_argument("--expert-hidden", type=int, default=32)
    parser.add_argument("--tower-hidden", type=int, default=16)
    parser.add_argument("--tasks", default="click,valid_play,finish")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--l2", type=float, default=1e-5)
    parser.add_argument("--row-stride", type=int, default=1)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--max-eval-rows", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.feature_dim <= 0 or args.embed_dim <= 0 or args.history_dim <= 0:
        parser.error("--feature-dim / --embed-dim / --history-dim must be positive")
    if args.experts <= 0:
        parser.error("--experts must be positive")
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    if args.row_stride <= 0:
        parser.error("--row-stride must be positive")
    if args.variant == "shared_bottom":
        args.experts = 1
    return args


# ---------------------------------------------------------------- data

def item_bucket(drama_id: str) -> int:
    """0 保留给 padding；其余 1..ITEM_BUCKETS。"""
    return 1 + fnv1a(f"item:{drama_id}") % ITEM_BUCKETS


def personal_features(row: dict[str, str], dimension: int) -> list[int]:
    """Personal prior 特征（EPNet/PPNet 的个性化门控输入）：user_id / channel / pos / duration_bucket + user_feature_json 字段。"""
    parts = [
        f"uid={row.get('user_id', '')}",
        f"channel={row.get('channel', '')}",
        f"pos={row.get('pos', '')}",
        f"dur={row.get('duration_bucket', '')}",
    ]
    try:
        user_feature = json.loads(row.get("user_feature_json") or "{}")
    except (TypeError, ValueError):
        user_feature = {}
    if isinstance(user_feature, dict):
        parts.extend(f"{key}={value}" for key, value in sorted(user_feature.items()))
    return [fnv1a(f"personal:{part}") % dimension for part in parts if part]


def seq_history(row: dict[str, str]) -> list[str]:
    seq = json.loads(row.get("seq_feature_json") or "{}")
    history = list(seq.get("session_drama_ids") or []) + list(seq.get("long_term_drama_ids") or [])
    return [str(item) for item in history if item not in (None, "")][:HISTORY_MAX]


def load_rows(
    warehouse_dir: Path,
    dt: str,
    split_by_id: dict[str, str],
    split: str,
    dimension: int,
    stride: int,
    max_rows: int,
    tasks: list[str],
    with_sequence: bool,
    with_personal: bool = False,
) -> dict[str, object]:
    indices: list[list[int]] = []
    candidates: list[int] = []
    histories: list[list[int]] = []
    lengths: list[int] = []
    labels: list[list[int]] = []
    users: list[str] = []
    personal: list[list[int]] = []
    for row in iter_samples(
        warehouse_dir, dt, split_by_id, allowed_splits={split}, max_rows=max_rows, stride=stride
    ):
        indices.append([index for index, _ in hashed_features(row, dimension)])
        labels.append([int(as_float(row.get(LABEL_COLUMNS[task]))) for task in tasks])
        users.append(row["user_id"])
        if with_sequence:
            candidates.append(item_bucket(row.get("drama_id", "")))
            history = [item_bucket(item) for item in seq_history(row)]
            lengths.append(len(history))
            histories.append(history + [0] * (HISTORY_MAX - len(history)))
        if with_personal:
            personal.append(personal_features(row, dimension))
    return {
        "indices": indices,
        "labels": torch.tensor(labels, dtype=torch.float32),
        "users": users,
        "candidates": torch.tensor(candidates, dtype=torch.long),
        "histories": torch.tensor(histories, dtype=torch.long),
        "lengths": lengths,
        "personal": personal,
    }


def rows_to_bag(rows: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    flat: list[int] = []
    offsets: list[int] = []
    for row in rows:
        offsets.append(len(flat))
        flat.extend(row)
    return torch.tensor(flat, dtype=torch.long), torch.tensor(offsets, dtype=torch.long)


# ---------------------------------------------------------------- models

def expert_mlp(in_dim: int, hidden: int) -> nn.Module:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())


class VariantRanker(nn.Module):
    def __init__(
        self,
        variant: str,
        dimension: int,
        embed_dim: int,
        history_dim: int,
        experts: int,
        expert_hidden: int,
        tower_hidden: int,
        task_count: int,
        use_se: bool = False,
    ) -> None:
        super().__init__()
        self.variant = variant
        self.use_se = use_se
        self.interaction = variant in ("widedeep", "deepfm", "dcn")
        if not self.interaction:
            self.embedding = nn.EmbeddingBag(dimension, embed_dim, mode="mean")
        if use_se:
            self.se_gate = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.ReLU(),
                nn.Linear(embed_dim, embed_dim),
            )
        self.bias = nn.Parameter(torch.zeros(task_count))
        self.task_count = task_count

        seq_variant = variant in ("din", "hstu")
        if self.interaction:
            self.token_embedding = nn.Embedding(dimension, embed_dim)
            self.linear_weights = nn.ModuleList(
                nn.Embedding(dimension, 1) for _ in range(task_count)
            )
            self.deep = expert_mlp(embed_dim, expert_hidden)
            self.experts = nn.ModuleList()
            self.gates = nn.ModuleList()
            if variant == "dcn":
                self.cross = nn.ParameterList(
                    [nn.Parameter(torch.randn(embed_dim) * 0.01) for _ in range(2)]
                )
            if variant == "deepfm":
                self.fm_weight = nn.Parameter(torch.zeros(task_count))
        elif seq_variant:
            self.item_embedding = nn.Embedding(ITEM_BUCKETS + 1, history_dim, padding_idx=0)
            if variant == "hstu":
                self.candidate_token = nn.Parameter(torch.zeros(history_dim))
                self.position_embedding = nn.Embedding(HISTORY_MAX + 1, history_dim)
                layer = nn.TransformerEncoderLayer(
                    d_model=history_dim,
                    nhead=2,
                    dim_feedforward=history_dim * 2,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.encoder = nn.TransformerEncoder(layer, num_layers=1)
            head_in = embed_dim + history_dim
            self.fuse = nn.Linear(head_in, expert_hidden)
            self.experts = nn.ModuleList()
            self.gates = nn.ModuleList()
        elif variant == "combo":
            self.item_embedding = nn.Embedding(ITEM_BUCKETS + 1, history_dim, padding_idx=0)
            self.candidate_token = nn.Parameter(torch.zeros(history_dim))
            self.position_embedding = nn.Embedding(HISTORY_MAX + 1, history_dim)
            layer = nn.TransformerEncoderLayer(
                d_model=history_dim,
                nhead=2,
                dim_feedforward=history_dim * 2,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=1)
            combo_dim = embed_dim + history_dim
            self.cross = nn.ParameterList(
                [nn.Parameter(torch.randn(combo_dim) * 0.01) for _ in range(2)]
            )
            self.deep = expert_mlp(combo_dim, expert_hidden)
            joint_dim = expert_hidden + combo_dim
            self.shared_experts = nn.ModuleList([expert_mlp(joint_dim, expert_hidden)])
            self.task_experts = nn.ModuleList(
                expert_mlp(joint_dim, expert_hidden) for _ in range(task_count)
            )
            self.gates = nn.ModuleList(nn.Linear(joint_dim, 2) for _ in range(task_count))
            self.experts = nn.ModuleList()
        elif variant in ("epnet", "ppnet", "pepnet"):
            self.personal_embedding = nn.EmbeddingBag(dimension, embed_dim, mode="mean")
            if variant in ("epnet", "pepnet"):
                self.ep_gate = nn.Sequential(
                    nn.Linear(embed_dim, embed_dim),
                    nn.ReLU(),
                    nn.Linear(embed_dim, embed_dim),
                )
            self.experts = nn.ModuleList(
                expert_mlp(embed_dim, expert_hidden) for _ in range(experts)
            )
            self.gates = nn.ModuleList(
                nn.Linear(embed_dim, len(self.experts)) for _ in range(task_count)
            )
            if variant in ("ppnet", "pepnet"):
                self.pp_gates = nn.ModuleList(
                    nn.ModuleList(
                        nn.Linear(embed_dim, expert_hidden) for _ in range(2)
                    )
                    for _ in range(experts)
                )
        elif variant in ("ple",):
            n_shared = 1
            self.shared_experts = nn.ModuleList(
                expert_mlp(embed_dim, expert_hidden) for _ in range(n_shared)
            )
            self.task_experts = nn.ModuleList(
                expert_mlp(embed_dim, expert_hidden) for _ in range(task_count)
            )
            self.gates = nn.ModuleList(
                nn.Linear(embed_dim, n_shared + 1) for _ in range(task_count)
            )
            self.experts = nn.ModuleList()
        else:
            self.experts = nn.ModuleList(
                expert_mlp(embed_dim, expert_hidden) for _ in range(experts)
            )
            self.gates = nn.ModuleList(
                nn.Linear(embed_dim, len(self.experts)) for _ in range(task_count)
            )
            if variant == "senet":
                self.se = nn.Sequential(
                    nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, embed_dim)
                )

        tower_in = expert_hidden + (embed_dim if variant == "dcn" else 0)
        self.towers = nn.ModuleList(
            nn.Sequential(nn.Linear(tower_in, tower_hidden), nn.ReLU(), nn.Linear(tower_hidden, 1))
            for _ in range(task_count)
        )

    def _forward_interaction(
        self, flat: torch.Tensor, offsets: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        total = flat.numel()
        rows = offsets.numel()
        ends = torch.cat(
            [offsets[1:], torch.tensor([total], dtype=offsets.dtype, device=offsets.device)]
        )
        counts = ends - offsets
        lengths = counts.clamp(min=1).to(torch.float32)
        row_idx = torch.repeat_interleave(torch.arange(rows, device=flat.device), counts)
        feats = self.token_embedding(flat)  # [nnz, E]
        summed = torch.zeros(
            rows, self.token_embedding.embedding_dim, device=flat.device, dtype=feats.dtype
        ).index_add_(0, row_idx, feats)
        pooled = summed / lengths.unsqueeze(1)
        diagnostics: dict[str, torch.Tensor] = {}
        pooled = self._apply_se(pooled, diagnostics)
        deep = self.deep(pooled)
        if self.variant == "dcn":
            cross = pooled
            for weight in self.cross:
                cross = pooled * (cross @ weight).unsqueeze(1) + cross
            rep = torch.cat([deep, cross], dim=-1)
        else:
            rep = deep
        fm_term: torch.Tensor | None = None
        if self.variant == "deepfm":
            squared = torch.zeros_like(summed).index_add_(0, row_idx, feats * feats)
            fm_term = 0.5 * (summed * summed - squared).sum(dim=1)
            diagnostics["fm_term_std"] = fm_term.std().detach()
        logits: list[torch.Tensor] = []
        for task, tower in enumerate(self.towers):
            logit = tower(rep).squeeze(-1)
            if self.variant in ("widedeep", "deepfm"):
                linear = self.linear_weights[task](flat).view(-1)
                logit = logit + torch.zeros(
                    rows, device=flat.device, dtype=linear.dtype
                ).index_add_(0, row_idx, linear)
            if self.variant == "deepfm" and fm_term is not None:
                logit = logit + self.fm_weight[task] * fm_term
            logits.append(logit)
        return torch.stack(logits, dim=1) + self.bias, diagnostics

    def _apply_se(
        self, pooled: torch.Tensor, diagnostics: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        if not self.use_se:
            return pooled
        gate = torch.sigmoid(self.se_gate(pooled))
        diagnostics["se_gate_mean"] = gate.mean()
        return pooled * gate

    def forward(
        self,
        flat: torch.Tensor,
        offsets: torch.Tensor,
        candidates: torch.Tensor | None,
        histories: torch.Tensor | None,
        personal_flat: torch.Tensor | None = None,
        personal_offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.variant in ("widedeep", "deepfm", "dcn"):
            return self._forward_interaction(flat, offsets)
        diagnostics: dict[str, torch.Tensor] = {}
        pooled = self._apply_se(self.embedding(flat, offsets), diagnostics)
        logits: list[torch.Tensor] = []

        if self.variant in ("epnet", "ppnet", "pepnet"):
            assert personal_flat is not None and personal_offsets is not None
            personal = self.personal_embedding(personal_flat, personal_offsets)
            if self.variant in ("epnet", "pepnet"):
                ep_gate = torch.sigmoid(self.ep_gate(personal))
                pooled = pooled * ep_gate
                diagnostics["ep_gate_mean"] = ep_gate.mean()
            expert_outputs: list[torch.Tensor] = []
            for index, expert in enumerate(self.experts):
                first, second = expert[0], expert[2]
                hidden = torch.relu(first(pooled))
                if self.variant in ("ppnet", "pepnet"):
                    gate1 = torch.sigmoid(self.pp_gates[index][0](personal))
                    hidden = hidden * gate1
                    diagnostics[f"pp_gate_exp{index}"] = gate1.mean()
                hidden = torch.relu(second(hidden))
                if self.variant in ("ppnet", "pepnet"):
                    gate2 = torch.sigmoid(self.pp_gates[index][1](personal))
                    hidden = hidden * gate2
                expert_outputs.append(hidden)
            stacked = torch.stack(expert_outputs, dim=1)
            for task, tower in enumerate(self.towers):
                gating = torch.softmax(self.gates[task](pooled), dim=-1)
                fused = (stacked * gating.unsqueeze(-1)).sum(dim=1)
                logits.append(tower(fused).squeeze(-1))
                diagnostics[f"gate_task{task}"] = gating.mean(dim=0)
            return torch.stack(logits, dim=1) + self.bias, diagnostics

        if self.variant in ("din", "hstu", "combo"):
            assert candidates is not None and histories is not None
            if self.variant == "din":
                query = self.item_embedding(candidates)  # [B, H]
                keys = self.item_embedding(histories)  # [B, L, H]
                scores = (keys * query.unsqueeze(1)).sum(dim=-1) / math.sqrt(keys.size(-1))
                mask = histories == 0
                scores = scores.masked_fill(mask, float("-inf"))
                all_masked = mask.all(dim=1)
                if all_masked.any():
                    scores = scores.masked_fill(all_masked.unsqueeze(1), 0.0)
                attention = torch.softmax(scores, dim=1)
                attention = attention.masked_fill(mask, 0.0)
                sequence_vec = (keys * attention.unsqueeze(-1)).sum(dim=1)
                diagnostics["attention_last_pos"] = attention[:, -1].mean()
                diagnostics["attention_recency_share"] = attention[:, max(0, HISTORY_MAX - 4) :].sum(
                    dim=1
                ).mean()
            else:
                candidate = self.item_embedding(candidates).unsqueeze(1) + self.candidate_token
                history_tokens = self.item_embedding(histories)
                tokens = torch.cat([candidate, history_tokens], dim=1)  # [B, L+1, H]
                positions = torch.arange(tokens.size(1), device=tokens.device).unsqueeze(0)
                tokens = tokens + self.position_embedding(positions)
                pad = torch.cat(
                    [torch.zeros(tokens.size(0), 1, dtype=torch.bool, device=tokens.device), histories == 0],
                    dim=1,
                )
                encoded = self.encoder(tokens, src_key_padding_mask=pad)
                sequence_vec = encoded[:, 0, :]
            if self.variant == "combo":
                x0 = torch.cat([pooled, sequence_vec], dim=-1)
                cross = x0
                for weight in self.cross:
                    cross = x0 * (cross @ weight).unsqueeze(1) + cross
                deep = self.deep(x0)
                joint = torch.cat([deep, cross], dim=-1)
                shared = [expert(joint) for expert in self.shared_experts]
                for task, tower in enumerate(self.towers):
                    stacked = torch.stack(shared + [self.task_experts[task](joint)], dim=1)
                    gating = torch.softmax(self.gates[task](joint), dim=-1)
                    fused = (stacked * gating.unsqueeze(-1)).sum(dim=1)
                    logits.append(tower(fused).squeeze(-1))
                    diagnostics[f"gate_task{task}"] = gating.mean(dim=0)
                return torch.stack(logits, dim=1) + self.bias, diagnostics
            fused_input = torch.cat([pooled, sequence_vec], dim=-1)
            fused = torch.relu(self.fuse(fused_input))
            for tower in self.towers:
                logits.append(tower(fused).squeeze(-1))
            return torch.stack(logits, dim=1) + self.bias, diagnostics

        if self.variant == "senet":
            gate = torch.sigmoid(self.se(pooled))
            pooled = pooled * gate
            diagnostics["se_gate_mean"] = gate.mean()

        task_inputs: list[torch.Tensor] = []
        if self.variant == "ple":
            assert len(self.gates) == self.task_count
            shared = [expert(pooled) for expert in self.shared_experts]
            for task in range(self.task_count):
                expert_outputs = shared + [self.task_experts[task](pooled)]
                stack = torch.stack(expert_outputs, dim=1)
                gating = torch.softmax(self.gates[task](pooled), dim=-1)
                task_inputs.append((stack * gating.unsqueeze(-1)).sum(dim=1))
                diagnostics[f"gate_task{task}"] = gating.mean(dim=0)
        else:
            expert_outputs = [expert(pooled) for expert in self.experts]
            stack = torch.stack(expert_outputs, dim=1)
            for task in range(self.task_count):
                gating = torch.softmax(self.gates[task](pooled), dim=-1)
                task_inputs.append((stack * gating.unsqueeze(-1)).sum(dim=1))
                diagnostics[f"gate_task{task}"] = gating.mean(dim=0)

        for task, tower in enumerate(self.towers):
            logits.append(tower(task_inputs[task]).squeeze(-1))
        return torch.stack(logits, dim=1) + self.bias, diagnostics


# ---------------------------------------------------------------- train / eval

def train(
    model: VariantRanker,
    data: dict[str, object],
    args: argparse.Namespace,
    labels: torch.Tensor,
    device: torch.device,
) -> list[float]:
    order = torch.randperm(len(data["indices"]), generator=torch.Generator().manual_seed(args.seed))
    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.learning_rate, weight_decay=args.l2
    )
    losses: list[float] = []
    seq_variant = args.variant in ("din", "hstu", "combo")
    pep_variant = args.variant in ("epnet", "ppnet", "pepnet")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        batches = 0
        for start in range(0, len(order), args.batch_size):
            batch = order[start : start + args.batch_size].tolist()
            flat, offsets = rows_to_bag([data["indices"][i] for i in batch])
            flat, offsets = flat.to(device), offsets.to(device)
            candidates = data["candidates"][batch].to(device) if seq_variant else None
            histories = data["histories"][batch].to(device) if seq_variant else None
            if pep_variant:
                personal_flat, personal_offsets = rows_to_bag([data["personal"][i] for i in batch])
                personal_flat, personal_offsets = (
                    personal_flat.to(device),
                    personal_offsets.to(device),
                )
            else:
                personal_flat, personal_offsets = None, None
            target = labels[batch].to(device)
            logits, _ = model(flat, offsets, candidates, histories, personal_flat, personal_offsets)
            loss = F.binary_cross_entropy_with_logits(logits, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item())
            batches += 1
        average = total / max(batches, 1)
        losses.append(average)
        print(f"epoch {epoch}/{args.epochs}: loss={average:.4f}", file=sys.stderr)
    return losses


def evaluate(
    model: VariantRanker,
    data: dict[str, object],
    tasks: list[str],
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, dict], dict[str, list[float]]]:
    model.eval()
    seq_variant = model.variant in ("din", "hstu", "combo")
    pep_variant = model.variant in ("epnet", "ppnet", "pepnet")
    probs = torch.zeros_like(data["labels"])
    diag_sums: dict[str, torch.Tensor] = {}
    count = 0
    with torch.no_grad():
        for start in range(0, len(data["indices"]), batch_size):
            end = min(start + batch_size, len(data["indices"]))
            flat, offsets = rows_to_bag(data["indices"][start:end])
            flat, offsets = flat.to(device), offsets.to(device)
            candidates = data["candidates"][start:end].to(device) if seq_variant else None
            histories = data["histories"][start:end].to(device) if seq_variant else None
            if pep_variant:
                personal_flat, personal_offsets = rows_to_bag(data["personal"][start:end])
                personal_flat, personal_offsets = (
                    personal_flat.to(device),
                    personal_offsets.to(device),
                )
            else:
                personal_flat, personal_offsets = None, None
            logits, diagnostics = model(
                flat, offsets, candidates, histories, personal_flat, personal_offsets
            )
            probs[start:end] = torch.sigmoid(logits).cpu()
            for key, value in diagnostics.items():
                diag_sums[key] = diag_sums.get(key, torch.zeros_like(value.cpu())) + value.detach().cpu()
            count += 1
    result: dict[str, dict] = {}
    for position, task in enumerate(tasks):
        task_labels = [int(x) for x in data["labels"][:, position].tolist()]
        task_scores = [float(x) for x in probs[:, position].tolist()]
        metrics = metrics_for(task_labels, task_scores, data["users"])
        result[task] = {
            "auc": metrics["auc"],
            "gauc": metrics["gauc"],
            "logloss": metrics["logloss"],
            "positives": metrics["positives"],
        }
    diagnostics_out = {
        key: [round(float(x), 4) for x in (value / max(count, 1)).tolist()]
        if value.dim() > 0
        else round(float(value) / max(count, 1), 4)
        for key, value in diag_sums.items()
    }
    return result, diagnostics_out


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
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

    seq_variant = args.variant in ("din", "hstu", "combo")
    print(f"loading train rows (variant={args.variant}, stride={args.row_stride})", file=sys.stderr)
    train_data = load_rows(
        warehouse_dir,
        args.dt,
        split_by_id,
        "train",
        args.feature_dim,
        args.row_stride,
        args.max_rows,
        tasks,
        args.variant in ("din", "hstu", "combo"),
        with_personal=args.variant in ("epnet", "ppnet", "pepnet"),
    )
    if not train_data["indices"]:
        print("no training rows found", file=sys.stderr)
        return 1
    labels = train_data["labels"]
    positive_counts = {task: int(labels[:, i].sum().item()) for i, task in enumerate(tasks)}
    active_positions = [
        i for i, task in enumerate(tasks) if 0 < positive_counts[task] < len(train_data["indices"])
    ]
    if not active_positions:
        print(f"no usable task labels (counts={positive_counts})", file=sys.stderr)
        return 1
    active = [tasks[i] for i in active_positions]
    labels = labels[:, active_positions]

    model = VariantRanker(
        variant=args.variant,
        dimension=args.feature_dim,
        embed_dim=args.embed_dim,
        history_dim=args.history_dim,
        experts=args.experts,
        expert_hidden=args.expert_hidden,
        tower_hidden=args.tower_hidden,
        task_count=len(active),
        use_se=args.se,
    ).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"variant={args.variant} params={param_count}", file=sys.stderr)

    losses = train(model, train_data, args, labels, device)

    metrics: dict[str, object] = {
        "model_type": f"ranker_{args.variant}" + ("+se" if args.se else ""),
        "variant": args.variant,
        "se": bool(args.se),
        "feature_version": FEATURE_VERSION,
        "dimension": args.feature_dim,
        "embed_dim": args.embed_dim,
        "history_dim": args.history_dim if seq_variant else None,
        "history_max": HISTORY_MAX if seq_variant else None,
        "item_buckets": ITEM_BUCKETS if seq_variant else None,
        "tasks": active,
        "params": param_count,
        "training": {
            "rows": len(train_data["indices"]),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "l2": args.l2,
            "row_stride": args.row_stride,
            "experts": args.experts,
            "positive_counts": positive_counts,
            "epoch_losses": [round(x, 4) for x in losses],
        },
        "splits": {},
    }
    for split in ("valid", "test"):
        eval_data = load_rows(
            warehouse_dir,
            args.dt,
            split_by_id,
            split,
            args.feature_dim,
            args.row_stride,
            args.max_eval_rows,
            tasks,
            args.variant in ("din", "hstu", "combo"),
            with_personal=args.variant in ("epnet", "ppnet", "pepnet"),
        )
        if not eval_data["indices"]:
            continue
        eval_data["labels"] = eval_data["labels"][:, active_positions]
        split_metrics, diagnostics = evaluate(model, eval_data, active, args.batch_size, device)
        metrics["splits"][split] = {
            "rows": len(eval_data["indices"]),
            "tasks": split_metrics,
            "diagnostics": diagnostics,
        }

    model_version = args.model_version or f"{args.variant}-{args.dt}"
    out_dir = args.out_dir or (data_dir.parent / "models" / model_version)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics["model_version"] = model_version
    metrics["trained_at"] = utc_now()
    metrics_path = out_dir / f"{model_version}-metrics.json"
    write_json(metrics_path, metrics)
    torch.save(model.state_dict(), out_dir / f"{model_version}.pt")

    summary = {
        "model_version": model_version,
        "variant": args.variant,
        "params": param_count,
        "metrics": str(metrics_path),
        "test": {
            task: {
                "auc": metrics["splits"].get("test", {}).get("tasks", {}).get(task, {}).get("auc"),
                "gauc": metrics["splits"].get("test", {}).get("tasks", {}).get(task, {}).get("gauc"),
            }
            for task in active
        },
        "test_diagnostics": metrics["splits"].get("test", {}).get("diagnostics"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
模块：训练公共工具
作用：特征 hashing、样本读取、指标计算、JSON 读写等，供训练/评估/导出复用。
"""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

TASKS = ("click", "valid_play", "finish", "next_ep")
LABEL_COLUMNS = {
    "click": "label_click",
    "valid_play": "label_valid_play",
    "finish": "label_finish",
    "next_ep": "label_next_ep",
}
FEATURE_VERSION = "step3-v1"


def fnv1a(value: str) -> int:
    hashed = 1469598103934665603
    for byte in value.encode("utf-8"):
        hashed ^= byte
        hashed = (hashed * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return hashed


def bucket(value: float) -> str:
    if value <= 0:
        return "0"
    return str(min(10, int(math.log1p(value))))


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def load_split(data_dir: Path) -> dict[str, str]:
    path = data_dir / "split.csv"
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["exp_id"]: row["split"] for row in csv.DictReader(handle)}


def sample_files(warehouse_dir: Path, dt: str) -> list[Path]:
    partition = warehouse_dir / "sample" / "rank" / f"dt={dt}"
    if not partition.is_dir():
        raise FileNotFoundError(f"rank sample partition not found: {partition}")
    files = sorted(partition.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"rank sample partition has no CSV files: {partition}")
    return files


def recall_sample_files(warehouse_dir: Path, dt: str) -> list[Path]:
    partition = warehouse_dir / "sample" / "recall" / f"dt={dt}"
    if not partition.is_dir():
        raise FileNotFoundError(f"recall sample partition not found: {partition}")
    files = sorted(partition.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"recall sample partition has no CSV files: {partition}")
    return files


def iter_samples(
    warehouse_dir: Path,
    dt: str,
    split_by_id: dict[str, str],
    allowed_splits: set[str] | None = None,
    max_rows: int = 0,
    stride: int = 1,
) -> Iterator[dict[str, str]]:
    """Yield rank rows. stride>1 subsamples to keep all users in view when data is
    grouped by user and the partition is too large for pure-Python training."""
    emitted = 0
    seen = 0
    step = max(1, stride)
    for path in sample_files(warehouse_dir, dt):
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                split = split_by_id.get(row["sample_id"], "train")
                if allowed_splits is not None and split not in allowed_splits:
                    continue
                seen += 1
                if (seen - 1) % step:
                    continue
                yield row
                emitted += 1
                if max_rows > 0 and emitted >= max_rows:
                    return


def iter_recall_samples(
    warehouse_dir: Path,
    dt: str,
    split_by_id: dict[str, str],
    allowed_splits: set[str] | None = None,
    max_rows: int = 0,
) -> Iterator[dict[str, str]]:
    """Yield recall rows. Split key prefers sample_id, else user_id|drama_id fallback."""
    emitted = 0
    for path in recall_sample_files(warehouse_dir, dt):
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                sample_id = row.get("sample_id") or f"{row.get('user_id')}_{row.get('drama_id')}"
                # Recall samples often lack rank split ids; map via prefix before _pos/_neg.
                base_id = sample_id
                for suffix in ("_pos", "_neg"):
                    if sample_id.endswith(suffix):
                        base_id = sample_id[: -len(suffix)]
                        break
                split = split_by_id.get(sample_id) or split_by_id.get(base_id) or "train"
                if allowed_splits is not None and split not in allowed_splits:
                    continue
                yield row
                emitted += 1
                if max_rows > 0 and emitted >= max_rows:
                    return

def as_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def as_list(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value if item not in (None, "")]
    return []


def parse_features(row: dict[str, str]) -> tuple[dict, dict, dict]:
    return (
        json.loads(row["user_feature_json"]),
        json.loads(row["drama_feature_json"]),
        json.loads(row["seq_feature_json"]),
    )


def feature_pairs(row: dict[str, str]) -> list[tuple[str, float]]:
    user, drama, seq = parse_features(row)
    pairs: list[tuple[str, float]] = [("bias", 1.0)]
    pairs.append((f"channel={row.get('channel', '')}", 1.0))
    pairs.append((f"pos={bucket(as_float(row.get('pos')))}", 1.0))
    pairs.append((f"duration={row.get('duration_bucket', '0')}", 1.0))
    pairs.append((f"same_next={row.get('same_drama_next', '0')}", 1.0))
    pairs.append((f"cold={row.get('is_cold_user', '0')}", 1.0))
    pairs.append((f"progress={bucket(as_float(row.get('progress_ep')))}", 1.0))

    for genre in as_list(user.get("declared_genres"))[:3]:
        pairs.append((f"u_genre={genre}", 1.0))
    for tag in as_list(user.get("news_interest_tags"))[:2]:
        pairs.append((f"u_tag={tag}", 1.0))
    pairs.append((f"u_active7={bucket(as_float(user.get('active_days_7d')))}", 1.0))
    pairs.append((f"u_follow={bucket(as_float(user.get('follow_rate')) * 100)}", 1.0))
    pairs.append((f"u_recent_finish={bucket(as_float(user.get('recent_finish_cnt')))}", 1.0))

    pairs.append((f"d_genre={drama.get('genre', '')}", 1.0))
    pairs.append((f"d_status={drama.get('series_status', '')}", 1.0))
    pairs.append((f"d_new={drama.get('is_new', '0')}", 1.0))
    pairs.append((f"d_heat={bucket(as_float(drama.get('heat_prior')) * 100)}", 1.0))
    pairs.append((f"d_ctr={bucket(as_float(drama.get('ctr')) * 100)}", 1.0))
    pairs.append((f"d_finish={bucket(as_float(drama.get('finish_rate')) * 100)}", 1.0))
    pairs.append((f"d_online={bucket(as_float(drama.get('online_days')))}", 1.0))

    session = as_list(seq.get("session_drama_ids"))
    long_term = as_list(seq.get("long_term_drama_ids"))
    progress = seq.get("progress_map") or {}
    pairs.append((f"s_session={bucket(len(session))}", 1.0))
    pairs.append((f"s_long={bucket(len(long_term))}", 1.0))
    pairs.append((f"s_progress={bucket(len(progress))}", 1.0))
    if session:
        pairs.append((f"s_last={session[-1]}", 1.0))
    return pairs


def hashed_features(row: dict[str, str], dimension: int) -> list[tuple[int, float]]:
    return [(fnv1a(name) % dimension, value) for name, value in feature_pairs(row)]


def sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def log_loss(labels: list[int], probabilities: list[float]) -> float | None:
    if not labels:
        return None
    total = 0.0
    for label, probability in zip(labels, probabilities):
        clipped = min(1.0 - 1e-9, max(1e-9, probability))
        total -= label * math.log(clipped) + (1 - label) * math.log(1 - clipped)
    return total / len(labels)


def auc(labels: list[int], scores: list[float]) -> float | None:
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    ordered = sorted(zip(scores, labels), key=lambda item: item[0])
    rank_sum = 0.0
    index = 0
    while index < len(ordered):
        end = index
        while end + 1 < len(ordered) and ordered[end + 1][0] == ordered[index][0]:
            end += 1
        average_rank = (index + end) / 2 + 1
        rank_sum += average_rank * sum(label for _, label in ordered[index : end + 1])
        index = end + 1
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def gauc(
    user_ids: list[str],
    labels: list[int],
    scores: list[float],
) -> float | None:
    groups: dict[str, list[tuple[int, float]]] = {}
    for user_id, label, score in zip(user_ids, labels, scores):
        groups.setdefault(user_id, []).append((label, score))
    weighted = 0.0
    weight = 0
    for values in groups.values():
        group_labels = [label for label, _ in values]
        if sum(group_labels) in (0, len(group_labels)):
            continue
        value = auc(group_labels, [score for _, score in values])
        if value is None:
            continue
        weighted += value * len(group_labels)
        weight += len(group_labels)
    return weighted / weight if weight else None


def metrics_for(
    labels: list[int],
    scores: list[float],
    user_ids: list[str],
) -> dict[str, float | int | None]:
    probabilities = [min(1.0 - 1e-9, max(1e-9, score)) for score in scores]
    return {
        "rows": len(labels),
        "positives": sum(labels),
        "auc": auc(labels, scores),
        "gauc": gauc(user_ids, labels, scores),
        "logloss": log_loss(labels, probabilities),
        "mean_prediction": sum(probabilities) / len(probabilities) if probabilities else None,
    }

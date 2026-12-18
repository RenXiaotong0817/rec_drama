#!/usr/bin/env python3
"""
模块：近线发布
作用：生成 artifacts/{version}（manifest/索引/特征等），并原子切换 artifacts/current。
说明：在线服务只认 current 指针；模型升级靠发新版本，不改 Java 业务代码。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data" / "seed"
DEFAULT_ARTIFACTS_DIR = ROOT / "artifacts"
DEFAULT_WAREHOUSE_DIR = ROOT / "data" / "warehouse"
GENRES = ["都市", "古装", "悬疑", "甜宠", "逆袭", "年代", "脑洞", "家庭"]

# Local imports for Step 5 builders (same nearline package directory).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_feature_store import build as build_feature_store  # noqa: E402
from build_generative_index import build as build_generative_index  # noqa: E402
from build_vector_index import build as build_vector_index  # noqa: E402


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def command_output(command: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or completed.stderr.strip() or None


def git_value(*args: str) -> str:
    return command_output(["git", *args]) or "unknown"


def java_version() -> str:
    output = command_output(["java", "-version"])
    return output.splitlines()[0] if output else "unknown"


def gradle_version() -> str:
    wrapper = ROOT / "gradlew"
    command = [str(wrapper)] if wrapper.is_file() else ["gradle"]
    output = command_output([*command, "--version"])
    if not output:
        return "unknown"
    match = re.search(r"^Gradle\s+(.+)$", output, re.MULTILINE)
    return match.group(1).strip() if match else "unknown"


def current_pointer(path: Path) -> str | None:
    if not path.is_file():
        return None
    value = path.read_text(encoding="utf-8").strip()
    return value or None


def build_metadata(version: str, experiment_config: Path, data_dir: Path) -> dict:
    seed_manifest = data_dir / "manifest.json"
    seed_payload = read_json(seed_manifest) if seed_manifest.is_file() else {}
    return {
        "build_id": os.environ.get("BUILD_ID", version),
        "git_sha": git_value("rev-parse", "HEAD"),
        "git_branch": git_value("rev-parse", "--abbrev-ref", "HEAD"),
        "python_version": platform.python_version(),
        "java_version": java_version(),
        "gradle_version": gradle_version(),
        "data_seed": seed_payload.get("seed"),
        "data_manifest_sha256": sha256(seed_manifest) if seed_manifest.is_file() else None,
        "config_path": str(experiment_config),
        "config_sha256": sha256(experiment_config) if experiment_config.is_file() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default=os.environ.get("MODEL_VERSION", "demo-20261204"))
    parser.add_argument(
        "--experiment-config",
        type=Path,
        default=Path(
            os.environ.get(
                "REC_EXPERIMENT_CONFIG",
                ROOT / "conf" / "local" / "exp_layers.yaml",
            )
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="seed-like input directory containing users/dramas/episodes/history/exposures/plays",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="directory for artifact versions and current/previous pointers",
    )
    parser.add_argument(
        "--rank-model",
        type=Path,
        help="optional online rank model json (train/export_rank_model.py output) to publish",
    )
    parser.add_argument(
        "--warehouse-dir",
        type=Path,
        default=DEFAULT_WAREHOUSE_DIR,
        help="warehouse root used to build feature_store.json when --feature-store is omitted",
    )
    parser.add_argument(
        "--dt",
        help="warehouse feature partition date (YYYYMMDD); required to auto-build feature_store",
    )
    parser.add_argument(
        "--feature-store",
        type=Path,
        help="optional prebuilt feature_store.json; otherwise built from warehouse --dt",
    )
    parser.add_argument(
        "--hnsw-index",
        type=Path,
        help="optional prebuilt hnsw_index.json; otherwise built from item vectors",
    )
    parser.add_argument(
        "--item-vectors",
        type=Path,
        help="optional item_vectors.json (e.g. two-tower export); "
        "otherwise genre one-hot vectors from dramas.csv",
    )
    parser.add_argument(
        "--user-vectors",
        type=Path,
        help="optional user_vectors.json (same dim as item vectors) for online vector recall",
    )
    parser.add_argument(
        "--generative-dir",
        type=Path,
        help="optional dir with title_embeddings/semantic_ids/generative_manifest; "
        "otherwise built from dramas.csv (API env optional)",
    )
    parser.add_argument(
        "--decision-model",
        type=Path,
        help="optional decision fusion model json (train/train_decision.py output)",
    )
    args = parser.parse_args()

    version = args.version.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", version):
        raise SystemExit(f"invalid artifact version: {version!r}")

    experiment_config = args.experiment_config.resolve()
    data_dir = args.data_dir.resolve()
    artifacts_dir = args.artifacts_dir.resolve()
    warehouse_dir = args.warehouse_dir.resolve()
    version_dir = artifacts_dir / version
    # A version name fully defines its contents. Clear any prior publish so a
    # re-publish cannot leave stale files (e.g. a rank_model.json from an earlier
    # run that the new manifest no longer declares), keeping publishes idempotent.
    if version_dir.exists():
        shutil.rmtree(version_dir)
    version_dir.mkdir(parents=True, exist_ok=True)

    dramas = read_csv(data_dir / "dramas.csv")
    users = read_csv(data_dir / "users.csv")
    episodes = read_csv(data_dir / "episodes.csv")

    vector_source = "genre_onehot"
    if args.item_vectors is not None:
        item_src = args.item_vectors.resolve()
        if not item_src.is_file():
            raise SystemExit(f"item vectors not found: {item_src}")
        raw_vectors = read_json(item_src)
        if not isinstance(raw_vectors, dict) or not raw_vectors:
            raise SystemExit("item vectors must be a non-empty JSON object id -> vector")
        vectors = {str(k): [float(x) for x in v] for k, v in raw_vectors.items()}
        vector_source = "two_tower"
    else:
        vectors = {}
        for drama in dramas:
            vector = [0.0] * (len(GENRES) + 1)
            if drama["genre"] in GENRES:
                vector[GENRES.index(drama["genre"])] = 1.0
            vector[-1] = 0.4 * float(drama["heat_prior"])
            vectors[drama["drama_id"]] = [round(value, 6) for value in vector]

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    if args.feature_store is not None:
        feature_store_src = args.feature_store.resolve()
        if not feature_store_src.is_file():
            raise SystemExit(f"feature store not found: {feature_store_src}")
        feature_store = read_json(feature_store_src)
    else:
        dt = (args.dt or "").strip()
        if not re.fullmatch(r"\d{8}", dt):
            matched = re.search(r"(\d{8})$", version)
            dt = matched.group(1) if matched else ""
        if not re.fullmatch(r"\d{8}", dt):
            raise SystemExit("--dt YYYYMMDD is required when --feature-store is omitted")
        feature_store = build_feature_store(warehouse_dir, dt)
    if not isinstance(feature_store, dict) or feature_store.get("format") != "feature_store_v1":
        raise SystemExit("feature_store must be format=feature_store_v1")
    write_json(version_dir / "feature_store.json", feature_store)

    if args.hnsw_index is not None:
        hnsw_src = args.hnsw_index.resolve()
        if not hnsw_src.is_file():
            raise SystemExit(f"hnsw index not found: {hnsw_src}")
        hnsw_index = read_json(hnsw_src)
    else:
        hnsw_index = build_vector_index(
            vectors,
            index_version=f"local-hnsw-{version}",
        )
    if not isinstance(hnsw_index, dict) or hnsw_index.get("format") != "hnsw_v1":
        raise SystemExit("hnsw_index must be format=hnsw_v1")
    write_json(version_dir / "hnsw_index.json", hnsw_index)

    index_type = str(hnsw_index.get("index_type") or "hnsw")
    index_manifest = {
        "index_version": hnsw_index.get("index_version", f"local-hnsw-{version}"),
        "index_type": index_type,
        "dimension": int(hnsw_index.get("dimension") or (len(GENRES) + 1)),
        "drama_count": len(dramas),
        "genres": GENRES,
        "vector_source": vector_source,
        "built_at": now,
        "M": hnsw_index.get("M"),
        "ef_search": hnsw_index.get("ef_search"),
        "metric": hnsw_index.get("metric", "cosine"),
    }
    write_json(version_dir / "index_manifest.json", index_manifest)
    write_json(version_dir / "item_vectors.json", vectors)

    user_vectors_info = None
    if args.user_vectors is not None:
        user_src = args.user_vectors.resolve()
        if not user_src.is_file():
            raise SystemExit(f"user vectors not found: {user_src}")
        user_vectors = read_json(user_src)
        if not isinstance(user_vectors, dict) or not user_vectors:
            raise SystemExit("user vectors must be a non-empty JSON object id -> vector")
        first_item_dim = len(next(iter(vectors.values())))
        bad = [
            uid
            for uid, vec in user_vectors.items()
            if not isinstance(vec, list) or len(vec) != first_item_dim
        ]
        if bad:
            raise SystemExit(
                f"user vectors dim mismatch vs item vectors ({first_item_dim}); "
                f"examples: {bad[:3]}"
            )
        write_json(version_dir / "user_vectors.json", user_vectors)
        user_vectors_info = {
            "user_count": len(user_vectors),
            "dimension": first_item_dim,
        }

    feature_schema = {
        "version": "v1",
        "user": [
            "user_id",
            "declared_genres",
            "news_interest_tags",
            "active_days_1d",
            "active_days_7d",
            "active_days_30d",
            "follow_rate",
            "long_term_drama_ids",
            "session_drama_ids",
        ],
        "drama": [
            "drama_id",
            "genre",
            "series_status",
            "online_time",
            "heat_prior",
            "episode_count",
            "is_new",
        ],
        "context": ["channel", "device", "pos", "hour"],
        "sequence": ["session_drama_ids", "long_term_drama_ids", "progress_map"],
    }
    write_json(version_dir / "feature_schema.json", feature_schema)

    warehouse_manifest = ROOT / "data" / "warehouse" / "manifest.json"
    metrics: dict = {
        "model_version": version,
        "status": "demo",
        "note": "Online ranker prefers the published hashed_multitask_logistic model; "
        "P0 deterministic rules remain as fallback.",
    }
    if warehouse_manifest.is_file():
        metrics["offline"] = read_json(warehouse_manifest)
    write_json(version_dir / "metrics.json", metrics)

    rank_model_info = None
    if args.rank_model is not None:
        rank_model_path = args.rank_model.resolve()
        if not rank_model_path.is_file():
            raise SystemExit(f"rank model not found: {rank_model_path}")
        rank_payload = read_json(rank_model_path)
        if not isinstance(rank_payload, dict) or int(rank_payload.get("dimension", 0)) <= 0:
            raise SystemExit("rank model is invalid: missing positive dimension")
        write_json(version_dir / "rank_model.json", rank_payload)
        rank_model_info = {
            "model_version": rank_payload.get("model_version"),
            "source_model_version": rank_payload.get("source_model_version"),
            "feature_version": rank_payload.get("feature_version"),
            "dimension": int(rank_payload["dimension"]),
            "tasks": rank_payload.get("tasks", []),
        }

    if args.generative_dir is not None:
        gen_dir = args.generative_dir.resolve()
        for name in ("title_embeddings.json", "semantic_ids.json", "generative_manifest.json"):
            src = gen_dir / name
            if not src.is_file():
                raise SystemExit(f"generative artifact missing: {src}")
            write_json(version_dir / name, read_json(src))
        generative_manifest = read_json(version_dir / "generative_manifest.json")
    else:
        generative_payload = build_generative_index(data_dir, version)
        write_json(version_dir / "title_embeddings.json", generative_payload["title_embeddings"])
        write_json(version_dir / "semantic_ids.json", generative_payload["semantic_ids"])
        write_json(version_dir / "generative_manifest.json", generative_payload["generative_manifest"])
        generative_manifest = generative_payload["generative_manifest"]

    artifact_names = [
        "manifest.json",
        "index_manifest.json",
        "item_vectors.json",
        "feature_schema.json",
        "metrics.json",
        "feature_store.json",
        "hnsw_index.json",
        "title_embeddings.json",
        "semantic_ids.json",
        "generative_manifest.json",
    ]
    decision_model_info = None
    if args.decision_model is not None:
        decision_path = args.decision_model.resolve()
        if not decision_path.is_file():
            raise SystemExit(f"decision model not found: {decision_path}")
        decision_payload = read_json(decision_path)
        if (
            not isinstance(decision_payload, dict)
            or decision_payload.get("format") != "decision_linear_v1"
        ):
            raise SystemExit("decision model must be format=decision_linear_v1")
        write_json(version_dir / "decision_model.json", decision_payload)
        decision_model_info = {
            "model_version": decision_payload.get("model_version"),
            "train_label": decision_payload.get("train_label"),
            "feature_version": decision_payload.get("feature_version"),
            "tasks": decision_payload.get("tasks", []),
        }

    if rank_model_info is not None:
        artifact_names.append("rank_model.json")
    if decision_model_info is not None:
        artifact_names.append("decision_model.json")
    if user_vectors_info is not None:
        artifact_names.append("user_vectors.json")
    checksums = {
        name: sha256(version_dir / name)
        for name in artifact_names
        if name != "manifest.json"
    }
    manifest = {
        "model_version": version,
        "index_version": index_manifest["index_version"],
        "created_at": now,
        "build": build_metadata(version, experiment_config, data_dir),
        "counts": {
            "users": len(users),
            "dramas": len(dramas),
            "episodes": len(episodes),
        },
        "artifacts": artifact_names,
        "sha256": checksums,
        "feature_store": {
            "feature_version": feature_store.get("feature_version"),
            "as_of": feature_store.get("as_of"),
            "sha256": checksums["feature_store.json"],
        },
        "vector_index": {
            "index_version": index_manifest["index_version"],
            "index_type": index_type,
            "dimension": index_manifest["dimension"],
            "drama_count": index_manifest["drama_count"],
            "vector_source": vector_source,
            "sha256": checksums["hnsw_index.json"],
        },
        "generative": {
            "version": generative_manifest.get("version"),
            "embedding_source": generative_manifest.get("embedding_source"),
            "dimension": generative_manifest.get("dimension"),
            "drama_count": generative_manifest.get("drama_count"),
            "sha256": checksums["generative_manifest.json"],
        },
    }
    if user_vectors_info is not None:
        manifest["user_vectors"] = {
            **user_vectors_info,
            "sha256": checksums["user_vectors.json"],
        }
    if rank_model_info is not None:
        manifest["rank_model"] = {**rank_model_info, "sha256": checksums["rank_model.json"]}
    if decision_model_info is not None:
        manifest["decision_model"] = {
            **decision_model_info,
            "sha256": checksums["decision_model.json"],
        }
    write_json(version_dir / "manifest.json", manifest)

    current_path = artifacts_dir / "current"
    previous_path = artifacts_dir / "previous"
    old_current = current_pointer(current_path)
    if old_current and old_current != version:
        atomic_write_text(previous_path, old_current + "\n")
    atomic_write_text(current_path, version + "\n")

    print(
        json.dumps(
            {
                "published": str(version_dir.relative_to(ROOT) if version_dir.is_relative_to(ROOT) else version_dir),
                "current": version,
                "previous": current_pointer(previous_path),
                "index_version": index_manifest["index_version"],
                "index_type": index_type,
                "feature_store": manifest["feature_store"],
                "vector_index": manifest["vector_index"],
                "generative": manifest["generative"],
                "rank_model": rank_model_info,
                "decision_model": decision_model_info,
                "build": manifest["build"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"publish failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

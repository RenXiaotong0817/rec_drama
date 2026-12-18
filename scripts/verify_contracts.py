#!/usr/bin/env python3
"""
模块：数据契约校验
作用：检查 seed / warehouse / artifacts 的字段、引用完整性和 manifest 一致性。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]

SEED_SCHEMAS = {
    "users.csv": {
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
    },
    "dramas.csv": {
        "drama_id",
        "title",
        "genre",
        "series_status",
        "online_time",
        "heat_prior",
        "episode_count",
        "is_new",
    },
    "episodes.csv": {"episode_id", "drama_id", "ep_no", "duration_ms", "title"},
    "history.csv": {"user_id", "drama_id", "episode_id", "progress_ep"},
    "exposures.csv": {
        "exp_id",
        "user_id",
        "drama_id",
        "episode_id",
        "channel",
        "pos",
        "ts",
    },
    "plays.csv": {
        "exp_id",
        "play_duration_ms",
        "is_valid_play",
        "is_finish",
        "is_next_ep",
    },
}

WAREHOUSE_TABLES = {
    "dwd_consume": (
        "dwd/consume",
        {"exp_id", "user_id", "drama_id", "episode_id", "label_click"},
    ),
    "feat_user": ("feature/user", {"user_id", "recent_click_cnt"}),
    "feat_drama": ("feature/drama", {"drama_id", "ctr", "finish_rate"}),
    "feat_user_seq": ("feature/user_seq", {"user_id", "progress_map"}),
    "sample_rank": (
        "sample/rank",
        {"sample_id", "user_id", "drama_id", "label_click"},
    ),
    "sample_recall": (
        "sample/recall",
        {"sample_id", "user_id", "drama_id", "label"},
    ),
}

ARTIFACT_FILES = {
    "manifest.json",
    "index_manifest.json",
    "item_vectors.json",
    "feature_schema.json",
    "metrics.json",
}


@dataclass
class Reporter:
    checks: int = 0
    failures: int = 0

    def ok(self, message: str) -> None:
        self.checks += 1
        print(f"[OK  ] {message}")

    def fail(self, message: str) -> None:
        self.checks += 1
        self.failures += 1
        print(f"[FAIL] {message}", file=sys.stderr)

    def require(self, condition: bool, message: str) -> bool:
        if condition:
            self.ok(message)
            return True
        self.fail(message)
        return False


def read_json(path: Path, reporter: Reporter) -> object | None:
    if not reporter.require(path.is_file(), f"file exists: {path}"):
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        reporter.fail(f"valid JSON: {path} ({exc})")
        return None
    reporter.ok(f"valid JSON: {path}")
    return value


def read_csv(path: Path, reporter: Reporter) -> tuple[list[str], list[dict[str, str]]]:
    if not reporter.require(path.is_file(), f"file exists: {path}"):
        return [], []
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            header = reader.fieldnames or []
            rows = list(reader)
    except (OSError, csv.Error) as exc:
        reporter.fail(f"readable CSV: {path} ({exc})")
        return [], []
    reporter.ok(f"readable CSV: {path} rows={len(rows)}")
    return header, rows


def require_fields(
    path: Path,
    header: Iterable[str],
    expected: set[str],
    reporter: Reporter,
) -> None:
    missing = expected - set(header)
    reporter.require(not missing, f"schema: {path} missing={sorted(missing)}")


def require_unique(
    name: str,
    rows: list[dict[str, str]],
    key: str,
    reporter: Reporter,
) -> set[str]:
    values = [row.get(key, "") for row in rows]
    nonempty = [value for value in values if value]
    reporter.require(len(nonempty) == len(values), f"{name}.{key} values are non-empty")
    reporter.require(len(set(nonempty)) == len(nonempty), f"{name}.{key} values are unique")
    return set(nonempty)


def verify_seed(seed_dir: Path, reporter: Reporter) -> None:
    print("\n== Seed contracts ==")
    tables: dict[str, list[dict[str, str]]] = {}
    for filename, expected in SEED_SCHEMAS.items():
        path = seed_dir / filename
        header, rows = read_csv(path, reporter)
        require_fields(path, header, expected, reporter)
        reporter.require(bool(rows), f"non-empty table: {path}")
        tables[filename] = rows

    manifest = read_json(seed_dir / "manifest.json", reporter)
    reporter.require(isinstance(manifest, dict), "seed manifest is an object")

    users = require_unique("users", tables["users.csv"], "user_id", reporter)
    dramas = require_unique("dramas", tables["dramas.csv"], "drama_id", reporter)
    episodes = require_unique("episodes", tables["episodes.csv"], "episode_id", reporter)
    exposures = require_unique("exposures", tables["exposures.csv"], "exp_id", reporter)

    episode_drama = {
        row["episode_id"]: row["drama_id"]
        for row in tables["episodes.csv"]
        if row.get("episode_id") and row.get("drama_id")
    }
    reporter.require(
        all(row.get("drama_id") in dramas for row in tables["episodes.csv"]),
        "episodes.drama_id references dramas",
    )
    reporter.require(
        all(
            row.get("user_id") in users
            and row.get("drama_id") in dramas
            and row.get("episode_id") in episodes
            and episode_drama.get(row.get("episode_id")) == row.get("drama_id")
            for row in tables["history.csv"]
        ),
        "history foreign keys are valid",
    )
    reporter.require(
        all(
            row.get("user_id") in users
            and row.get("drama_id") in dramas
            and row.get("episode_id") in episodes
            and episode_drama.get(row.get("episode_id")) == row.get("drama_id")
            for row in tables["exposures.csv"]
        ),
        "exposure foreign keys are valid",
    )
    reporter.require(
        all(row.get("exp_id") in exposures for row in tables["plays.csv"]),
        "plays.exp_id references exposures",
    )
    reporter.require(
        all(
            row.get(field) in {"0", "1"}
            for row in tables["plays.csv"]
            for field in ("is_valid_play", "is_finish", "is_next_ep")
        ),
        "play labels are binary",
    )

    if isinstance(manifest, dict):
        counts = manifest.get("counts", {})
        count_tables = {
            "users": "users.csv",
            "dramas": "dramas.csv",
            "episodes": "episodes.csv",
            "history": "history.csv",
            "exposures": "exposures.csv",
            "plays": "plays.csv",
        }
        for key, filename in count_tables.items():
            if key in counts:
                reporter.require(
                    int(counts[key]) == len(tables[filename]),
                    f"manifest count matches {filename}: {counts[key]}",
                )

        if "dataset" in manifest:
            reporter.require(
                bool(manifest.get("adapter_version")),
                "experiment manifest has adapter_version",
            )
            reporter.require(
                isinstance(manifest.get("label_rules"), dict),
                "experiment manifest has label_rules",
            )
            reporter.require(
                isinstance(manifest.get("split_rules"), dict),
                "experiment manifest has split_rules",
            )

    split_path = seed_dir / "split.csv"
    if split_path.is_file():
        header, split_rows = read_csv(split_path, reporter)
        require_fields(split_path, header, {"exp_id", "split"}, reporter)
        split_by_exp = {row["exp_id"]: row["split"] for row in split_rows}
        reporter.require(
            len(split_by_exp) == len(split_rows),
            "split.exp_id values are unique",
        )
        reporter.require(
            set(split_by_exp) == exposures,
            "split covers every exposure exactly once",
        )
        reporter.require(
            all(
                row["split"] in {"train", "valid", "test"}
                for row in split_rows
            ),
            "split values are train/valid/test",
        )


def warehouse_dt(warehouse_dir: Path, manifest: object, requested_dt: str | None) -> str | None:
    if requested_dt:
        return requested_dt
    if isinstance(manifest, dict) and manifest.get("dt"):
        return str(manifest["dt"])
    candidates = sorted(warehouse_dir.glob("dwd/consume/dt=*"))
    return candidates[-1].name.removeprefix("dt=") if candidates else None


def verify_warehouse(
    warehouse_dir: Path,
    reporter: Reporter,
    requested_dt: str | None,
) -> None:
    print("\n== Warehouse contracts ==")
    manifest = read_json(warehouse_dir / "manifest.json", reporter)
    dt = warehouse_dt(warehouse_dir, manifest, requested_dt)
    if not reporter.require(bool(dt), "warehouse partition date is available"):
        return

    manifest_tables = manifest.get("tables", {}) if isinstance(manifest, dict) else {}
    for table_name, (relative, expected) in WAREHOUSE_TABLES.items():
        partition = warehouse_dir / relative / f"dt={dt}"
        reporter.require(partition.is_dir(), f"partition exists: {partition}")
        reporter.require((partition / "_SUCCESS").is_file(), f"success marker: {partition}")
        csv_files = sorted(partition.glob("*.csv")) if partition.is_dir() else []
        if not reporter.require(bool(csv_files), f"CSV files exist: {partition}"):
            continue
        total_rows = 0
        for path in csv_files:
            header, rows = read_csv(path, reporter)
            require_fields(path, header, expected, reporter)
            total_rows += len(rows)
        reporter.require(total_rows > 0, f"non-empty warehouse table: {table_name}")
        if table_name in manifest_tables:
            reporter.require(
                int(manifest_tables[table_name]) == total_rows,
                f"manifest row count matches {table_name}: {total_rows}",
            )


def verify_artifacts(artifacts_dir: Path, reporter: Reporter) -> None:
    print("\n== Artifact contracts ==")
    current_path = artifacts_dir / "current"
    if not reporter.require(current_path.is_file(), f"file exists: {current_path}"):
        return
    version = current_path.read_text(encoding="utf-8").strip()
    if not reporter.require(bool(version), "artifact current pointer is non-empty"):
        return
    version_dir = artifacts_dir / version
    if not reporter.require(version_dir.is_dir(), f"artifact version exists: {version_dir}"):
        return

    loaded: dict[str, object] = {}
    for filename in sorted(ARTIFACT_FILES):
        loaded[filename] = read_json(version_dir / filename, reporter)

    manifest = loaded.get("manifest.json")
    index_manifest = loaded.get("index_manifest.json")
    vectors = loaded.get("item_vectors.json")
    feature_schema = loaded.get("feature_schema.json")
    metrics = loaded.get("metrics.json")

    if isinstance(manifest, dict):
        reporter.require(manifest.get("model_version") == version, "manifest model_version matches current")
        listed = set(manifest.get("artifacts", []))
        reporter.require(ARTIFACT_FILES <= listed, "manifest lists required artifact files")

    if isinstance(index_manifest, dict) and isinstance(vectors, dict):
        reporter.require(
            int(index_manifest.get("drama_count", -1)) == len(vectors),
            "index drama_count matches item vector count",
        )
        dimension = int(index_manifest.get("dimension", -1))
        reporter.require(
            dimension > 0
            and all(isinstance(value, list) and len(value) == dimension for value in vectors.values()),
            "all item vectors match index dimension",
        )

    if isinstance(feature_schema, dict):
        reporter.require(
            all(key in feature_schema for key in ("user", "drama", "context", "sequence")),
            "feature schema contains required sections",
        )
    reporter.require(isinstance(metrics, dict), "metrics artifact is an object")

    rank_model_path = version_dir / "rank_model.json"
    if rank_model_path.is_file():
        rank_model = read_json(rank_model_path, reporter)
        if isinstance(rank_model, dict):
            reporter.require(
                int(rank_model.get("dimension", 0)) > 0,
                "rank_model dimension is positive",
            )
            rank_tasks = rank_model.get("tasks")
            reporter.require(
                isinstance(rank_tasks, list) and bool(rank_tasks),
                "rank_model tasks is a non-empty list",
            )
            rank_weights = rank_model.get("weights")
            reporter.require(isinstance(rank_weights, dict), "rank_model weights is an object")
            if isinstance(rank_tasks, list) and isinstance(rank_weights, dict):
                reporter.require(
                    all(isinstance(rank_weights.get(task), dict) for task in rank_tasks),
                    "rank_model weights cover every task",
                )
            reporter.require(
                isinstance(rank_model.get("stats"), dict),
                "rank_model stats is an object",
            )
            if isinstance(manifest, dict):
                reporter.require(
                    "rank_model.json" in set(manifest.get("artifacts", [])),
                    "manifest lists rank_model.json",
                )
                declared = manifest.get("rank_model")
                reporter.require(isinstance(declared, dict), "manifest declares rank_model block")
                digest = hashlib.sha256(rank_model_path.read_bytes()).hexdigest()
                if isinstance(declared, dict):
                    reporter.require(
                        declared.get("sha256") == digest,
                        "rank_model sha256 matches manifest",
                    )
    elif isinstance(manifest, dict) and "rank_model.json" in set(manifest.get("artifacts", [])):
        reporter.fail("rank_model.json listed in manifest but missing on disk")

    user_vectors_path = version_dir / "user_vectors.json"
    if user_vectors_path.is_file():
        user_vectors = read_json(user_vectors_path, reporter)
        if isinstance(user_vectors, dict):
            reporter.require(bool(user_vectors), "user_vectors is non-empty")
            declared_vi = manifest.get("vector_index") if isinstance(manifest, dict) else None
            index_dim = int(declared_vi.get("dimension", 0)) if isinstance(declared_vi, dict) else 0
            bad_users = [
                uid
                for uid, vec in user_vectors.items()
                if not isinstance(vec, list) or len(vec) != index_dim
            ]
            reporter.require(
                index_dim > 0 and not bad_users,
                f"user_vectors dims match vector_index dimension ({index_dim})",
            )
            if isinstance(manifest, dict):
                reporter.require(
                    "user_vectors.json" in set(manifest.get("artifacts", [])),
                    "manifest lists user_vectors.json",
                )
                declared = manifest.get("user_vectors")
                reporter.require(
                    isinstance(declared, dict), "manifest declares user_vectors block"
                )
                digest = hashlib.sha256(user_vectors_path.read_bytes()).hexdigest()
                if isinstance(declared, dict):
                    reporter.require(
                        declared.get("sha256") == digest,
                        "user_vectors sha256 matches manifest",
                    )
    elif isinstance(manifest, dict) and "user_vectors.json" in set(manifest.get("artifacts", [])):
        reporter.fail("user_vectors.json listed in manifest but missing on disk")

    feature_store_path = version_dir / "feature_store.json"
    if feature_store_path.is_file():
        feature_store = read_json(feature_store_path, reporter)
        if isinstance(feature_store, dict):
            reporter.require(
                feature_store.get("format") == "feature_store_v1",
                "feature_store format is feature_store_v1",
            )
            reporter.require(
                bool(feature_store.get("feature_version")),
                "feature_store feature_version is non-empty",
            )
            reporter.require(
                isinstance(feature_store.get("users"), dict),
                "feature_store users is an object",
            )
            reporter.require(
                isinstance(feature_store.get("dramas"), dict),
                "feature_store dramas is an object",
            )
            if isinstance(manifest, dict):
                reporter.require(
                    "feature_store.json" in set(manifest.get("artifacts", [])),
                    "manifest lists feature_store.json",
                )
                declared_fs = manifest.get("feature_store")
                reporter.require(isinstance(declared_fs, dict), "manifest declares feature_store block")
                digest = hashlib.sha256(feature_store_path.read_bytes()).hexdigest()
                if isinstance(declared_fs, dict):
                    reporter.require(
                        declared_fs.get("sha256") == digest,
                        "feature_store sha256 matches manifest",
                    )
    elif isinstance(manifest, dict) and "feature_store.json" in set(manifest.get("artifacts", [])):
        reporter.fail("feature_store.json listed in manifest but missing on disk")

    hnsw_path = version_dir / "hnsw_index.json"
    if hnsw_path.is_file():
        hnsw_index = read_json(hnsw_path, reporter)
        if isinstance(hnsw_index, dict):
            reporter.require(
                hnsw_index.get("format") == "hnsw_v1",
                "hnsw_index format is hnsw_v1",
            )
            ids = hnsw_index.get("ids")
            vectors_list = hnsw_index.get("vectors")
            graph = hnsw_index.get("graph")
            reporter.require(
                isinstance(ids, list)
                and isinstance(vectors_list, list)
                and isinstance(graph, list)
                and len(ids) == len(vectors_list) == len(graph),
                "hnsw ids/vectors/graph lengths match",
            )
            if isinstance(index_manifest, dict):
                reporter.require(
                    int(hnsw_index.get("dimension", -1))
                    == int(index_manifest.get("dimension", -2)),
                    "hnsw dimension matches index_manifest",
                )
            if isinstance(manifest, dict):
                reporter.require(
                    "hnsw_index.json" in set(manifest.get("artifacts", [])),
                    "manifest lists hnsw_index.json",
                )
                declared_vi = manifest.get("vector_index")
                reporter.require(isinstance(declared_vi, dict), "manifest declares vector_index block")
                digest = hashlib.sha256(hnsw_path.read_bytes()).hexdigest()
                if isinstance(declared_vi, dict):
                    reporter.require(
                        declared_vi.get("sha256") == digest,
                        "hnsw_index sha256 matches manifest",
                    )
    elif isinstance(manifest, dict) and "hnsw_index.json" in set(manifest.get("artifacts", [])):
        reporter.fail("hnsw_index.json listed in manifest but missing on disk")

    gen_manifest_path = version_dir / "generative_manifest.json"
    title_emb_path = version_dir / "title_embeddings.json"
    semantic_path = version_dir / "semantic_ids.json"
    if gen_manifest_path.is_file():
        gen_manifest = read_json(gen_manifest_path, reporter)
        title_emb = read_json(title_emb_path, reporter) if title_emb_path.is_file() else None
        semantic = read_json(semantic_path, reporter) if semantic_path.is_file() else None
        if isinstance(gen_manifest, dict):
            reporter.require(
                gen_manifest.get("format") == "generative_v1",
                "generative_manifest format is generative_v1",
            )
            reporter.require(
                gen_manifest.get("embedding_source")
                in {
                    "local_hash",
                    "local_char_ngram",
                    "embedding_api",
                    "sentence_transformers",
                },
                "generative embedding_source is a supported encoder",
            )
            reporter.require(
                int(gen_manifest.get("dimension", 0)) > 0,
                "generative dimension is positive",
            )
        if isinstance(title_emb, dict) and isinstance(gen_manifest, dict):
            reporter.require(
                len(title_emb) == int(gen_manifest.get("drama_count", -1)),
                "title_embeddings count matches generative drama_count",
            )
            dim = int(gen_manifest.get("dimension", -1))
            reporter.require(
                dim > 0
                and all(isinstance(v, list) and len(v) == dim for v in title_emb.values()),
                "all title embeddings match generative dimension",
            )
        if isinstance(semantic, dict):
            reporter.require(
                semantic.get("format") == "semantic_ids_v1",
                "semantic_ids format is semantic_ids_v1",
            )
            ids_map = semantic.get("ids")
            reporter.require(isinstance(ids_map, dict), "semantic_ids.ids is an object")
            if isinstance(ids_map, dict) and isinstance(title_emb, dict):
                reporter.require(
                    set(ids_map.keys()) == set(title_emb.keys()),
                    "semantic_ids cover the same dramas as title_embeddings",
                )
        if isinstance(manifest, dict):
            for name in ("title_embeddings.json", "semantic_ids.json", "generative_manifest.json"):
                reporter.require(
                    name in set(manifest.get("artifacts", [])),
                    f"manifest lists {name}",
                )
            declared_gen = manifest.get("generative")
            reporter.require(isinstance(declared_gen, dict), "manifest declares generative block")
            digest = hashlib.sha256(gen_manifest_path.read_bytes()).hexdigest()
            if isinstance(declared_gen, dict):
                reporter.require(
                    declared_gen.get("sha256") == digest,
                    "generative_manifest sha256 matches manifest",
                )
    elif isinstance(manifest, dict) and "generative_manifest.json" in set(
        manifest.get("artifacts", [])
    ):
        reporter.fail("generative_manifest.json listed in manifest but missing on disk")

    decision_path = version_dir / "decision_model.json"
    if decision_path.is_file():
        decision = read_json(decision_path, reporter)
        if isinstance(decision, dict):
            reporter.require(
                decision.get("format") == "decision_linear_v1",
                "decision_model format is decision_linear_v1",
            )
            tasks = decision.get("tasks")
            weights = decision.get("weights")
            reporter.require(
                isinstance(tasks, list) and bool(tasks),
                "decision_model tasks is a non-empty list",
            )
            reporter.require(isinstance(weights, dict), "decision_model weights is an object")
            if isinstance(tasks, list) and isinstance(weights, dict):
                reporter.require(
                    all(task in weights for task in tasks),
                    "decision_model weights cover every task",
                )
            if isinstance(manifest, dict):
                reporter.require(
                    "decision_model.json" in set(manifest.get("artifacts", [])),
                    "manifest lists decision_model.json",
                )
                declared = manifest.get("decision_model")
                reporter.require(isinstance(declared, dict), "manifest declares decision_model block")
                digest = hashlib.sha256(decision_path.read_bytes()).hexdigest()
                if isinstance(declared, dict):
                    reporter.require(
                        declared.get("sha256") == digest,
                        "decision_model sha256 matches manifest",
                    )
    elif isinstance(manifest, dict) and "decision_model.json" in set(
        manifest.get("artifacts", [])
    ):
        reporter.fail("decision_model.json listed in manifest but missing on disk")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "seed")
    parser.add_argument("--warehouse-dir", type=Path, default=ROOT / "data" / "warehouse")
    parser.add_argument("--artifacts-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--dt", help="warehouse partition date, for example 20261203")
    parser.add_argument(
        "--scope",
        choices=("all", "seed", "warehouse", "artifacts"),
        default="all",
    )
    args = parser.parse_args()

    reporter = Reporter()
    if args.scope in {"all", "seed"}:
        verify_seed(args.data_dir.resolve(), reporter)
    if args.scope in {"all", "warehouse"}:
        verify_warehouse(args.warehouse_dir.resolve(), reporter, args.dt)
    if args.scope in {"all", "artifacts"}:
        verify_artifacts(args.artifacts_dir.resolve(), reporter)

    if reporter.failures:
        print(
            f"\nContract verification failed: {reporter.failures}/{reporter.checks} checks failed.",
            file=sys.stderr,
        )
        return 1
    print(f"\nContract verification passed: {reporter.checks} checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

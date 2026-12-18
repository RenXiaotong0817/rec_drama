#!/usr/bin/env python3
"""
模块：生成式召回索引
作用：产出标题 embedding + semantic ID，供 generative 召回通道使用。
说明：默认本地哈希 embedding（无网络）；可选接 OpenAI 兼容 embedding API。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import urllib.error
import urllib.request
from pathlib import Path

HASH_DIM = 64
CHAR_NGRAM_DIM = 64
SEMANTIC_LEVELS = 3
CODEBOOK_SIZE = 64
FNV_OFFSET = 1469598103934665603
FNV_PRIME = 1099511628211
ALLOWED_SOURCES = {
    "local_hash",
    "local_char_ngram",
    "embedding_api",
    "sentence_transformers",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fnv1a(text: str) -> int:
    hash_value = FNV_OFFSET
    for byte in text.encode("utf-8"):
        hash_value ^= byte
        hash_value = (hash_value * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return hash_value


def l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 0.0:
        return [0.0] * len(vector)
    return [v / norm for v in vector]


def hash_embed_text(text: str, dim: int = HASH_DIM) -> list[float]:
    vector = [0.0] * dim
    tokens = [part.strip() for part in text.replace("|", " ").split() if part.strip()]
    if not tokens:
        tokens = [text] if text else ["empty"]
    for token in tokens:
        for salt in range(4):
            bucket = fnv1a(f"{salt}:{token}") % dim
            sign = 1.0 if (fnv1a(f"sign:{salt}:{token}") & 1) == 0 else -1.0
            vector[bucket] += sign
    return l2_normalize(vector)


def char_ngram_embed_text(text: str, dim: int = CHAR_NGRAM_DIM) -> list[float]:
    """Deterministic char 2/3-gram hashing — better for CJK titles than whitespace tokens."""
    vector = [0.0] * dim
    normalized = (text or "").replace("|", " ").strip() or "empty"
    chars = list(normalized)
    grams: list[str] = []
    for n in (2, 3):
        if len(chars) < n:
            continue
        for i in range(len(chars) - n + 1):
            grams.append("".join(chars[i : i + n]))
    if not grams:
        grams = [normalized]
    for gram in grams:
        for salt in range(2):
            bucket = fnv1a(f"ng:{salt}:{gram}") % dim
            sign = 1.0 if (fnv1a(f"ngsign:{salt}:{gram}") & 1) == 0 else -1.0
            vector[bucket] += sign
    return l2_normalize(vector)


def embed_via_sentence_transformers(
    texts: list[str], allow_download: bool = False
) -> list[list[float]] | None:
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
    except ImportError:
        return None
    model_name = (
        os.environ.get("REC_SENTENCE_TRANSFORMER_MODEL")
        or "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    ).strip()
    def _load(offline: bool) -> SentenceTransformer:
        return SentenceTransformer(model_name, local_files_only=offline)

    # 先试本地缓存：默认模式不联网；即使显式允许下载也先复用缓存，
    # 避免「模型已缓存但 huggingface.co 不可达」时每次启动都挂到超时。
    model = None
    try:
        model = _load(True)
    except Exception:
        if allow_download:
            try:
                model = _load(False)
            except Exception:
                model = None
    if model is None:
        return None
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return [l2_normalize([float(x) for x in row]) for row in vectors]


def api_configured() -> tuple[str, str, str] | None:
    base = (os.environ.get("REC_EMBEDDING_API_BASE") or "").strip().rstrip("/")
    key = (os.environ.get("REC_EMBEDDING_API_KEY") or "").strip()
    model = (os.environ.get("REC_EMBEDDING_MODEL") or "").strip()
    if base and key and model:
        return base, key, model
    return None


def embed_via_api(texts: list[str], base: str, key: str, model: str) -> list[list[float]]:
    url = f"{base}/embeddings"
    payload = json.dumps({"model": model, "input": texts}).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        body = json.loads(response.read().decode("utf-8"))
    data = body.get("data")
    if not isinstance(data, list) or len(data) != len(texts):
        raise RuntimeError("embedding API returned unexpected data length")
    ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
    vectors = []
    for item in ordered:
        emb = item.get("embedding")
        if not isinstance(emb, list) or not emb:
            raise RuntimeError("embedding API item missing embedding")
        vectors.append(l2_normalize([float(x) for x in emb]))
    return vectors


def build_codebook(level: int, dim: int, size: int = CODEBOOK_SIZE) -> list[list[float]]:
    codebook: list[list[float]] = []
    for i in range(size):
        raw = []
        for d in range(dim):
            # Deterministic pseudo-random in [-1, 1]
            h = fnv1a(f"cb:{level}:{i}:{d}")
            raw.append(((h % 10_000) / 5_000.0) - 1.0)
        codebook.append(l2_normalize(raw))
    return codebook


def nearest_code(vector: list[float], codebook: list[list[float]]) -> tuple[int, list[float]]:
    best_idx = 0
    best_score = -1e18
    for i, code in enumerate(codebook):
        score = sum(a * b for a, b in zip(vector, code))
        if score > best_score:
            best_score = score
            best_idx = i
    return best_idx, codebook[best_idx]


def semantic_id_for(vector: list[float], codebooks: list[list[list[float]]]) -> list[str]:
    residual = list(vector)
    tokens: list[str] = []
    for level, codebook in enumerate(codebooks):
        idx, code = nearest_code(residual, codebook)
        tokens.append(f"s{idx}")
        residual = [r - c for r, c in zip(residual, code)]
        residual = l2_normalize(residual)
    return tokens


def build(data_dir: Path, version: str) -> dict:
    dramas = read_csv(data_dir / "dramas.csv")
    if not dramas:
        raise SystemExit("no dramas to embed")

    texts = [f"{row.get('title', '')}|{row.get('genre', '')}" for row in dramas]
    ids = [row["drama_id"] for row in dramas]

    # Preference: explicit API env → optional sentence-transformers → local_char_ngram.
    force = (os.environ.get("REC_EMBEDDING_BACKEND") or "").strip().lower()
    source = "local_char_ngram"
    model_name = "local_char_ngram_v1"
    api_error = None
    embeddings: dict[str, list[float]]

    cfg = api_configured()
    used = False
    if force in {"local_hash", "hash"}:
        embeddings = {
            drama_id: [round(v, 8) for v in hash_embed_text(text)]
            for drama_id, text in zip(ids, texts)
        }
        source = "local_hash"
        model_name = "local_hash_v1"
        used = True
    elif force in {"local_char_ngram", "char_ngram", "ngram"}:
        embeddings = {
            drama_id: [round(v, 8) for v in char_ngram_embed_text(text)]
            for drama_id, text in zip(ids, texts)
        }
        used = True
    elif cfg is not None and force in {"", "auto", "api", "embedding_api"}:
        base, key, model = cfg
        try:
            vectors: list[list[float]] = []
            chunk = 32
            for i in range(0, len(texts), chunk):
                vectors.extend(embed_via_api(texts[i : i + chunk], base, key, model))
            embeddings = {
                drama_id: [round(v, 8) for v in vec]
                for drama_id, vec in zip(ids, vectors)
            }
            source = "embedding_api"
            model_name = model
            used = True
        except (urllib.error.URLError, TimeoutError, RuntimeError, json.JSONDecodeError, KeyError) as exc:
            api_error = str(exc)
    if not used and force in {"", "auto", "sentence_transformers", "st"}:
        st_vectors = embed_via_sentence_transformers(
            texts, allow_download=force in {"sentence_transformers", "st"}
        )
        if st_vectors is not None:
            embeddings = {
                drama_id: [round(v, 8) for v in vec]
                for drama_id, vec in zip(ids, st_vectors)
            }
            source = "sentence_transformers"
            model_name = (
                os.environ.get("REC_SENTENCE_TRANSFORMER_MODEL")
                or "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
            )
            used = True
    if not used:
        embeddings = {
            drama_id: [round(v, 8) for v in char_ngram_embed_text(text)]
            for drama_id, text in zip(ids, texts)
        }
        source = "local_char_ngram"
        model_name = "local_char_ngram_v1"

    dim = len(next(iter(embeddings.values())))
    codebooks = [build_codebook(level, dim) for level in range(SEMANTIC_LEVELS)]
    semantic: dict[str, list[str]] = {}
    token_to_dramas: dict[str, list[str]] = {}
    for drama_id, vector in embeddings.items():
        tokens = semantic_id_for(vector, codebooks)
        semantic[drama_id] = tokens
        for token in tokens:
            token_to_dramas.setdefault(token, []).append(drama_id)

    for token in token_to_dramas:
        token_to_dramas[token] = sorted(set(token_to_dramas[token]))

    manifest = {
        "format": "generative_v1",
        "version": f"gen-{version}",
        "embedding_source": source,
        "model": model_name,
        "dimension": dim,
        "drama_count": len(embeddings),
        "semantic_levels": SEMANTIC_LEVELS,
        "codebook_size": CODEBOOK_SIZE,
        "hash_algorithm": "fnv1a_char_ngram_v1"
        if source == "local_char_ngram"
        else "fnv1a_multi_bucket_v1",
    }
    if api_error:
        manifest["api_error"] = api_error

    return {
        "title_embeddings": embeddings,
        "semantic_ids": {
            "format": "semantic_ids_v1",
            "levels": SEMANTIC_LEVELS,
            "codebook_size": CODEBOOK_SIZE,
            "ids": semantic,
            "token_to_dramas": token_to_dramas,
        },
        "generative_manifest": manifest,
    }


def write_outputs(payload: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "title_embeddings.json").write_text(
        json.dumps(payload["title_embeddings"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "semantic_ids.json").write_text(
        json.dumps(payload["semantic_ids"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "generative_manifest.json").write_text(
        json.dumps(payload["generative_manifest"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/seed"))
    parser.add_argument("--version", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    payload = build(args.data_dir, args.version)
    write_outputs(payload, args.out_dir)
    print(
        json.dumps(
            {
                "out_dir": str(args.out_dir),
                **{k: payload["generative_manifest"][k] for k in (
                    "version", "embedding_source", "dimension", "drama_count", "model"
                )},
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

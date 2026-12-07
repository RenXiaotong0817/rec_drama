#!/usr/bin/env python3
"""
模块：向量索引构建
作用：从剧向量生成轻量 HNSW 邻接图（hnsw_index.json），不依赖 Faiss。
说明：给在线 vector 召回用；生产可换成 Faiss/HNSW 服务。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

GENRES = ["都市", "古装", "悬疑", "甜宠", "逆袭", "年代", "脑洞", "家庭"]
BRUTE_THRESHOLD = 8
DEFAULT_M = 8
DEFAULT_EF_CONSTRUCTION = 64
DEFAULT_EF_SEARCH = 32


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def vectors_from_dramas(data_dir: Path) -> dict[str, list[float]]:
    dramas = read_csv(data_dir / "dramas.csv")
    vectors: dict[str, list[float]] = {}
    for drama in dramas:
        vector = [0.0] * (len(GENRES) + 1)
        genre = drama.get("genre", "")
        if genre in GENRES:
            vector[GENRES.index(genre)] = 1.0
        vector[-1] = 0.4 * float(drama.get("heat_prior") or 0.0)
        vectors[drama["drama_id"]] = [round(value, 6) for value in vector]
    return vectors


def l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm <= 0.0:
        return [0.0] * len(vector)
    return [value / norm for value in vector]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def build_graph(normalized: list[list[float]], m: int) -> list[list[int]]:
    n = len(normalized)
    graph: list[list[int]] = [[] for _ in range(n)]
    if n == 0:
        return graph
    for i in range(n):
        scored: list[tuple[float, int]] = []
        for j in range(n):
            if i == j:
                continue
            scored.append((cosine(normalized[i], normalized[j]), j))
        scored.sort(key=lambda item: (-item[0], item[1]))
        graph[i] = [idx for _, idx in scored[:m]]
    return graph


def build(
    vectors: dict[str, list[float]],
    *,
    index_version: str,
    m: int = DEFAULT_M,
    ef_construction: int = DEFAULT_EF_CONSTRUCTION,
    ef_search: int = DEFAULT_EF_SEARCH,
) -> dict:
    ids = sorted(vectors.keys())
    raw = [vectors[item_id] for item_id in ids]
    if not raw:
        raise SystemExit("no item vectors to index")
    dimension = len(raw[0])
    if any(len(vec) != dimension for vec in raw):
        raise SystemExit("item vectors have inconsistent dimensions")

    normalized = [l2_normalize(vec) for vec in raw]
    n = len(ids)
    if n < BRUTE_THRESHOLD:
        index_type = "brute"
        graph = [[] for _ in range(n)]
    else:
        index_type = "hnsw"
        graph = build_graph(normalized, m)

    return {
        "format": "hnsw_v1",
        "index_version": index_version,
        "index_type": index_type,
        "dimension": dimension,
        "M": m,
        "ef_construction": ef_construction,
        "ef_search": ef_search,
        "metric": "cosine",
        "ids": ids,
        "vectors": [[round(v, 8) for v in vec] for vec in normalized],
        "graph": graph,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/seed"))
    parser.add_argument("--vectors", type=Path, default=None, help="Optional item_vectors.json")
    parser.add_argument("--version", required=True, help="Used to form index_version")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--m", type=int, default=DEFAULT_M)
    parser.add_argument("--ef-construction", type=int, default=DEFAULT_EF_CONSTRUCTION)
    parser.add_argument("--ef-search", type=int, default=DEFAULT_EF_SEARCH)
    args = parser.parse_args()

    if args.vectors is not None:
        payload = json.loads(args.vectors.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise SystemExit("vectors file must be a JSON object of id -> vector")
        vectors = {str(k): [float(x) for x in v] for k, v in payload.items()}
    else:
        vectors = vectors_from_dramas(args.data_dir)

    index = build(
        vectors,
        index_version=f"local-hnsw-{args.version}",
        m=args.m,
        ef_construction=args.ef_construction,
        ef_search=args.ef_search,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "index_type": index["index_type"],
                "index_version": index["index_version"],
                "dimension": index["dimension"],
                "drama_count": len(index["ids"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

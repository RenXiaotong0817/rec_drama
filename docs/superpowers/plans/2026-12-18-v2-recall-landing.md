# v2 Recall Landing Implementation Plan

> **For agentic workers:** Implement task-by-task; verify before claiming done.

**Goal:** Land two-tower vector recall + char-ngram/API generative embeddings on the existing Python→artifact→Java path.

**Architecture:** Train towers offline; publish `item_vectors`/`user_vectors`/HNSW; online query via user lookup or history mean-pool. Generative uses stronger local n-gram (or API) with history mean-pool queries.

**Tech Stack:** PyTorch, numpy, existing nearline JSON artifacts, Java rec-server.

## Global Constraints

- Do not change rank model contract in this slice.
- Keep GenreSpace fallback only when index dimension == 9.
- KuaiRec outputs stay under `data/experiments/` (gitignored).
- embedding_source allowed: `local_hash`, `local_char_ngram`, `embedding_api`, `sentence_transformers`.

---

### Task 1: Two-tower trainer + recall eval

**Files:**
- Create: `train/two_tower.py`
- Create: `train/evaluate_recall.py`
- Modify: `train/common.py` (add `recall_sample_files` / `iter_recall_samples` helpers if needed)
- Modify: `Makefile` (targets `two-tower`, `evaluate-recall`)

- [ ] Implement two-tower (PyTorch): user/item ID+side features → emb dim 32; BPR or in-batch softmax on `sample/recall`.
- [ ] Export `item_vectors.json`, `user_vectors.json`, `two_tower_manifest.json`.
- [ ] `evaluate_recall.py`: Recall@10/50 vs genre-hash baseline vectors.
- [ ] Smoke on seed warehouse.

### Task 2: Publish path for trained vectors

**Files:**
- Modify: `nearline/publish_local.py` (`--item-vectors`, `--user-vectors`)
- Modify: `nearline/build_vector_index.py` if needed (already accepts `--vectors`)

- [ ] When `--item-vectors` set, use those for HNSW + `item_vectors.json`.
- [ ] Copy `user_vectors.json` into artifact when provided.
- [ ] Manifest notes `vector_source=two_tower` when applicable.

### Task 3: Online vector query alignment

**Files:**
- Modify: `VectorRecall.java`
- Modify: `VectorIndexHolder.java` (load/expose item vector by id; load user_vectors)

- [ ] Prefer `user_vectors[userId]`.
- [ ] Else mean-pool history drama vectors from index.
- [ ] Else if dim==GenreSpace.DIM use GenreSpace; else return empty.

### Task 4: Generative char-ngram + aligned query

**Files:**
- Modify: `nearline/build_generative_index.py`
- Modify: `LocalGenerativeRecallClient.java`
- Modify: `scripts/verify_contracts.py`

- [ ] Default source preference: try ST if installed → else `local_char_ngram` → hash; API still via env.
- [ ] Online: mean-pool history title embeddings; hash query only for `local_hash` / `local_char_ngram` cold start (same algo in Java for char_ngram).
- [ ] Contracts allow new embedding_source values.

### Task 5: Docs + seed verify

**Files:**
- Modify: `docs/version/v2.md`, `docs/run/run2.md`, `docs/version/version2kr.md`, `Makefile`
- Run: seed train → publish → verify/smoke

- [ ] Document commands and mark Phase B/E partial done.
- [ ] Optional KuaiRec train note in run2kr2.

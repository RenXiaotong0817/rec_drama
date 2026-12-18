# v2 召回落地设计（方案 A）

日期：2026-12-18  
状态：已批准（用户确认按推荐方案执行）  
范围：**双塔召回 + 真/增强文本 embedding（generative）**；精排仍用 hashed LR。  
数据：默认 **seed 做 CI/可发版**；**KuaiRec 做对照指标**（experiments，不进 git）。

## 目标

1. `vector` 路：题材 one-hot → **可训练双塔 item embedding + HNSW**；在线 query 用预计算 `user_vectors`（缺失则对历史剧 embedding 均值池化）。
2. `generative` 路：默认 `local_hash` → **`local_char_ngram`**（中文标题更稳）；可选 API / sentence-transformers。在线 query：**优先用历史剧 title embedding 均值**，与索引同空间。
3. 精排 / 决策 / 重排：本切片不改。
4. 版本叙事：落地后更新 `v2.md` 状态为「部分落地」；**不跳号 v3**。

## 非目标

- MMoE / DIN / ONNX 精排
- 自回归生成式召回（TIGER）
- 把 KuaiRec 大数据集塞进 git

## 架构

```text
sample/recall → train/two_tower.py
                 → item_vectors.json + user_vectors.json + two_tower_manifest.json
                 → nearline/build_vector_index + publish_local
                 → Java VectorRecall（user_vectors 或历史均值）

dramas.title → build_generative_index（char_ngram / API / ST）
             → title_embeddings + generative_manifest.embedding_source
             → Java LocalGenerativeRecallClient（历史均值 query）
```

## 契约

| 产物 | 说明 |
|------|------|
| `item_vectors.json` | id → float[]（L2） |
| `user_vectors.json` | user_id → float[]（与 item 同维） |
| `two_tower_manifest.json` | dim、model_version、embedding_source=`two_tower` |
| `hnsw_index.json` | 由 item_vectors 构建 |
| `generative_manifest.embedding_source` | `local_hash` \| `local_char_ngram` \| `embedding_api` \| `sentence_transformers` |

## 成功标准

- seed：`make pipeline` → train two_tower → publish → `make verify` / smoke；vector 路 debug 非空。
- 离线：`evaluate_recall.py` 输出 Recall@K；双塔 ≥ 题材哈希基线（同协议）。
- KuaiRec：可复跑对照；文档记录数字；不强制进 CI。
- 文档：`v2.md` / `run2.md` / `version2kr.md` 更新「已落地部分」。

## 风险

- 双塔 dim ≠ GenreSpace(9)：在线必须走 user_vectors/历史均值，禁止混用 GenreSpace query。
- generative 若在线仍对非 hash 源做 hash query → 空间错位；本设计用均值池化规避。

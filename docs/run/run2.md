# run2：v2 模型优化怎么跑

对应目标说明：[docs/version/v2.md](../version/v2.md)  
v1 怎么跑闭环：[run1.md](run1.md)  
**KuaiRec 真实公开数据（外链、不进 git）：** [run2kr2.md](run2kr2.md)  
**当前召回/粗排/精排默认是什么：** [../version/v1.md](../version/v1.md) §2.1

**`v2.md` 是目标与边界，不是脚本。** 本文件按 Phase 给出可执行顺序：先固定评估，再一路一路换模型、发 artifact、冒烟对比。基线阶段仍是规则召回 + hashed LR 精排，不是双塔/MMoE。

工作目录：

```bash
cd /Users/rxt/Desktop/work/rec_drama
```

---

## 0. 前置

做什么：确保 v1 闭环仍能跑，再叠模型实验，避免「模型没好、工程也挂了」。

```bash
# 按 run1 最短路径确认服务能起
make demo          # 终端 1
make smoke         # 终端 2
```

依赖与 v1 相同：Java 17、Gradle 8.14+、Python 3.9+。深度模型训练另需本机 PyTorch（按你选的实现安装）。

换自己的数据时：

```bash
# 对齐 data/seed schema 后
python3 offline/local_pipeline.py \
  --dt 20261208 \
  --data-dir /path/to/your_seed \
  --warehouse-dir /path/to/your_warehouse
```

---

## 1. Phase A — 评估底座

做什么：在改模型前，先固定基线指标与门禁，后面每次发布都和这份基线比。

```bash
DT=20261203

make seed
make pipeline DT=$DT

# 现有 hashed 精排基线
make train DT=$DT
make evaluate DT=$DT
make gate DT=$DT

# 记下产物，作为 v1 对照
ls -la data/warehouse/metrics/ || true
ls -la data/seed/models/
```

建议记录（可贴到实验笔记）：

| 项 | 值 |
|----|-----|
| DT | |
| AUC/GAUC（各任务） | |
| gate 是否通过 | |
| artifact version | |

---

## 2. Phase B — 双塔召回（换 vector 路，已落地最小版）

做什么：用可训练双塔产出真实 item/user 向量，重建 HNSW，只替换 vector 召回，其它路先不动。

召回/粗排还能试哪些模型（ItemCF、Swing、序列召回、粗排小 LR 等）见 [v2.md §4](../version/v2.md)。

### 2.1 训练双塔

做什么：学用户塔/剧塔，导出 item embedding 与 user embedding（同维，L2 归一化）。

```bash
make two-tower DT=20261203
# 等价于
python3 train/two_tower.py \
  --data-dir data/seed \
  --warehouse-dir data/warehouse \
  --dt 20261203 \
  --out-dir data/seed/models/two_tower \
  --model-version two-tower-20261203 \
  --dim 32 --epochs 3
```

产物（`data/seed/models/two_tower/`）：

| 文件 | 内容 |
|------|------|
| `item_vectors.json` | drama_id → float[dim] |
| `user_vectors.json` | user_id → float[dim] |
| `two_tower_manifest.json` | dim、model_version、`embedding_source=two_tower` |

依赖 PyTorch；seed 上 3 epoch 秒级完成。同壳可换真实 recall 样本（`sample/recall`）。

### 2.2 离线 Recall@K 对照

做什么：在同一测试集、同一协议下，和「题材过滤+热门排序」「纯热门」两条规则基线比 Recall@10 / Recall@50。

```bash
make evaluate-recall DT=20261203
# 产物：data/warehouse/metrics/two-tower-20261203-20261203-recall.json
```

seed 实测（test，157 个有正样本用户）：

| 方法 | Recall@10 | Recall@50 |
|------|-----------|-----------|
| 双塔（dim=32，3 epoch，lr 1e-3） | 0.178 | 0.873 |
| 题材过滤 + 训练集热门排序 | 0.242 | 0.866 |
| 纯热门（train 正样本频次） | 0.248 | 0.860 |

解读：seed 只有 60 剧 / 300 用户，双塔是**冒烟级**产物，Recall@10 反而低于规则基线；这不能当模型结论，只证明训练→导出→评估链路通。

调参提醒（KuaiRec 实测得出，见 [run2kr2.md §5](run2kr2.md)）：

- 真实样本量（几十万正样本）下 **默认 3 epoch / lr 1e-3 欠拟合**，要 `--epochs 10 --learning-rate 3e-3`；
- `--loss bpr` 用召回样本里的负例做 pairwise，@50 更稳、@10 略低；小数据优先 softmax；
- `--batch-size` 拉大到 1024 会因步数太少掉点（0.103/0.286），保持 256。

### 2.3 生成向量索引 + 发布 v2 artifact

做什么：把双塔向量写进 HNSW + artifact，同时发布标题 embedding（generative 路）。

```bash
make gen-index DT=20261203         # 默认 local_char_ngram；有 API/ST 见 Phase E
make publish-v2 DT=20261203        # 版本 v2-20261203
# 等价于
python3 nearline/publish_local.py \
  --version v2-20261203 --dt 20261203 \
  --rank-model data/seed/models/rank_model.json \
  --item-vectors data/seed/models/two_tower/item_vectors.json \
  --user-vectors data/seed/models/two_tower/user_vectors.json \
  --generative-dir data/seed/models/generative
```

`publish_local.py --item-vectors` 会用给定向量建 `hnsw_index.json`；`--user-vectors` 校验同维后写入 `user_vectors.json`。manifest：

- `vector_index.vector_source = two_tower`（缺省 genre one-hot）
- `user_vectors.{user_count,dimension}`
- `generative.embedding_source = local_char_ngram`（本机自动模式无缓存 ST 模型时）

### 2.4 在线验证

做什么：确认 vector / generative 路有量、整体推荐仍健康。

```bash
make verify
make build
# 服务已起则 reload；否则 make run
curl -X POST http://127.0.0.1:8080/admin/reload \
  -H 'X-Admin-Token: local-admin-token'

make smoke
curl -s http://127.0.0.1:8080/api/v1/recommend \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"u0001","channel":"feed","limit":10,"debug":true}' \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["model_version"], d["debug"]["recall_sizes"])'
```

在线 query 规则（`VectorRecall` / `VectorIndexHolder`）：

1. 优先 `user_vectors.json[user_id]`；
2. 缺失则用历史剧 item 向量均值池化；
3. 都没有且索引维 == 题材空间（9）才回退 `GenreSpace`；双塔维（32）时返回空，不跨空间混算。

注意：双塔是带符号 cos，`HnswIndex`/`BruteForceIndex` 不再丢弃负分；仅 `genre_onehot` 索引仍过滤 ≤0 分，保持 v1 语义。

seed 实测（v2-20261203）：u0001 `vector=32`、`generative=4`；冷启匿名用户 `vector=0`（其它路兜底，`user_profile_miss`）。

回滚：

```bash
make rollback
# 或 bash scripts/rollback.sh --version demo-20261203
```

---

## 3. Phase C — 精排多任务（MMoE / 序列）

做什么：用真实多任务深度模型替换 hashed LR / P0 规则，经 evaluate + gate 后再切 current。

### 3.1 训练

做什么：在 warehouse 样本上训 Shared-Bottom / MMoE（可加 DIN 序列），导出 ONNX 或过渡 JSON。

```bash
python3 train/mmoe.py \
  --data-dir data/seed \
  --warehouse-dir data/warehouse \
  --dt $DT \
  --out data/seed/models/rank_mmoe.onnx
  # 具体参数以脚本 --help 为准
```

过渡期仍可用现有：

```bash
make rank-train DT=$DT
make rank-export DT=$DT
```

### 3.2 评估与门禁

做什么：只允许「不低于基线切片」的模型进入发布候选。

```bash
make evaluate DT=$DT MODEL_OUT=data/seed/models/...
make gate DT=$DT
```

### 3.3 发布与加载

做什么：把精排产物打进 artifact，Java 加载；失败应自动回退，不拖死服务。

```bash
python3 nearline/publish_local.py \
  --version rank-mmoe-$DT \
  --dt $DT \
  --rank-model data/seed/models/rank_model.json
  # ONNX 接线完成后改为对应参数/文件名

curl -X POST http://127.0.0.1:8080/admin/reload \
  -H 'X-Admin-Token: local-admin-token'
make smoke
```

看 `/health` 或 `/api/v1/...` 里 `rank_model_source` / `rank_model_fallback`（字段以实际 Version/Health 为准）。

---

## 4. Phase D — 决策融合升级

做什么：在多任务分之上换更优融合，用实验桶对比固定 `rank_fusion` 权重。

```bash
python3 train/train_decision.py \
  --dt $DT \
  --rank-model data/seed/models/seed-online-$DT.json \
  --out data/seed/models/decision_model.json \
  --model-version decision-$DT

python3 nearline/publish_local.py \
  --version decision-$DT \
  --dt $DT \
  --rank-model data/seed/models/rank_model.json \
  --decision-model data/seed/models/decision_model.json

curl -X POST http://127.0.0.1:8080/admin/reload \
  -H 'X-Admin-Token: local-admin-token'
```

确认 `conf/local/exp_layers.yaml` 中目标桶 `use_decision_model: true`；对照桶保持 false。

---

## 5. Phase E — LLM4Rec 离线增强（generative，默认已换 char-ngram）

做什么：用更强 embedding 编码标题，只增强 generative 召回，不把 LLM 放进同步请求。

说明：这里是 **Embedding 检索**，不是生成式解码出候选。两类原理与模型选型见 [v2.md §5.5](../version/v2.md)。

`build_generative_index.py` 的 `embedding_source` 取值与切换方式：

| 取值 | 触发方式 | 说明 |
|------|----------|------|
| `local_char_ngram` | **默认**（`REC_EMBEDDING_BACKEND` 未设 / `auto` / `char_ngram`） | 中文标题 2/3-gram 哈希，离线可复现 |
| `embedding_api` | 配 `REC_EMBEDDING_API_BASE` / `REC_EMBEDDING_API_KEY` / `REC_EMBEDDING_MODEL`（`auto` 或 `api`） | OpenAI 兼容 `/embeddings`，批处理 |
| `sentence_transformers` | 已装且本机有缓存模型（`auto`）；或 `REC_EMBEDDING_BACKEND=sentence_transformers` 允许联网下载 | 模型用 `REC_SENTENCE_TRANSFORMER_MODEL`，默认多语言 MiniLM |
| `local_hash` | `REC_EMBEDDING_BACKEND=local_hash` | 旧版 token 哈希，仅兜底/对照 |

`auto` 模式下 sentence-transformers 只读本地缓存（`local_files_only`），没缓存就落回 `local_char_ngram`，不会卡在下载。

```bash
# 可选：如需 API
# export REC_EMBEDDING_API_BASE=...
# export REC_EMBEDDING_API_KEY=...
# export REC_EMBEDDING_MODEL=...

make gen-index DT=20261203
# 或
python3 nearline/build_generative_index.py \
  --data-dir data/seed \
  --version gen-20261203 \
  --out-dir data/seed/models/generative

make publish-v2 DT=20261203   # --generative-dir data/seed/models/generative

curl -X POST http://127.0.0.1:8080/admin/reload \
  -H 'X-Admin-Token: local-admin-token'

# debug 里看 generative 路 size > 0
make smoke
```

在线 query（`LocalGenerativeRecallClient`）：优先对用户历史剧的 `title_embeddings` 均值池化；无历史时，`local_hash` / `local_char_ngram` 用同算法重编 query 文本，外部编码器无历史则返回空（避免空间错位）。

验收：`generative_manifest.embedding_source` 已不是 `local_hash`（seed 默认 `local_char_ngram`）；KuaiRec caption 用真句向量（API/ST）做分层对比。

---

## 6. Phase F — 粗排轻量模型（可选）

做什么：召回候选变多、精排耗时吃紧时，用轻量分截断进精排的数量。选型优先「双塔分截断 / 小 LR」，不上大 MMoE；详见 [v2.md §4.0b](../version/v2.md)。

```bash
# 训练/导出粗排分模型后，扩 PrerankService 读取 artifact
# 发布带 prerank 产物的 version，reload 后看 prerank_ms 与进精排条数
make smoke
```

未做本 Phase 前：继续用 v1 规则粗排即可。

---

## 7. 一轮完整实验建议流程

做什么：保证「可复现、可回滚、可归因」——一次只推一个主变量。

```text
1. Phase A 记下基线指标
2. 只做 B 或只做 C（不要同一天又换召回又换精排）
3. publish 独立 version 名（带模型缩写 + DT）
4. reload → smoke → 离线分层报告
5. gate 通过才长期占用 current；否则 rollback
6. 再开下一 Phase
```

版本命名示例：

| 实验 | version 示例 |
|------|----------------|
| 双塔召回 | `recall-tower-20261208` |
| MMoE 精排 | `rank-mmoe-20261208` |
| 决策 | `decision-20261208` |
| generative | `gen-recall-20261208` |

---

## 8. 常用命令速查

做什么：日常发版、回滚、CI、压测入口（细节见 ops.md）。

```bash
make release DT=$DT
make rollback
make ci
make load-test LOAD_REQUESTS=200 LOAD_CONCURRENCY=5
```

---

## 9. 常见问题

做什么：模型实验期最容易踩的坑。

| 现象 | 处理 |
|------|------|
| 指标涨了但线上变差 | 查泄漏、时序切割、是否用了 test 调参 |
| reload 后仍像 P0 | 看 artifact 是否含 `rank_model`；`/health` 是否 fallback |
| vector 路 size=0 | 索引未进 current 或维度/id_map 不一致 |
| generative 仍 local_hash | API 环境变量未生效，或未带 `--generative-dir` 发布 |
| gate 不过强行 publish | 禁止；先修数据/模型，或明确标记「实验-only」version |
| 一次改太多路 | 回退到上一 version，拆成单 Phase 重做 |

---

## 10. 和文档的关系

做什么：分清目标、操作、算法细节。

| 文件 | 用途 |
|------|------|
| [v2.md](../version/v2.md) | **要做成什么** |
| **本文件 run2.md** | **按什么顺序跑命令** |
| [run1.md](run1.md) | v1 工程闭环怎么起服 |
| [train/MODEL.md](../../train/MODEL.md) | 为什么选这些模型 |
| [train/TRAINING.md](../../train/TRAINING.md) | 损失、优化、稳定性 |

脚本尚未落地的步骤（如 `two_tower.py` / `mmoe.py`）：以 `train/` 实际文件为准；补齐实现后只改本文件对应命令，不改 v2 目标分层。

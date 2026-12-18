# run2kr2：KuaiRec 真实公开数据上的模型优化

做什么：用 **KuaiRec**（无空格路径 `KuaiRec2`）当训练数据，走 LR →（后续）双塔 → 多目标 → embedding；**数据集不进 `rec_drama` git**，只外链引用本机 `rec_system/data/public`。

对应：

- 目标：[docs/version/v2.md](../version/v2.md)
- 通用模型实验节奏：[run2.md](run2.md)
- 工程闭环起服：[run1.md](run1.md)
- 当前默认模型明细：[docs/version/v1.md](../version/v1.md) §2.1

### 优化前先认清基线（当前线上默认）

做什么：KuaiRec 实验是相对下面这套「已有能力」做替换，不是从零发明链路。

| 阶段 | 当前默认 |
|------|----------|
| 召回 popular / genre / i2i / exploration | 规则 |
| 召回 vector | 本地向量近邻（**非双塔**） |
| 召回 generative | 标题哈希 embedding 近邻（**非真 LLM**） |
| 粗排 | 规则合并去重/挂集/截断，**无独立模型** |
| 精排 | **hashed 多任务 LR**（有 `rank_model.json`）或 P0 规则四任务打分 |
| 决策融合 | 线性 `decision_model`（可选）或实验 `rank_fusion` 权重 |
| 重排 | 业务规则，**无模型** |

本手册 Phase A 的 LR，就是在 KuaiRec 上把「精排 hashed LR」训实；Phase B+ 再依次换双塔 / 多目标 / embedding。

---

## 0. 路径约定

做什么：固定「读哪、写哪」，避免把公开数据拷进交接仓。

```bash
# 仓库根（本仓，可 git）
export REC_DRAMA=/Users/rxt/Desktop/work/rec_drama
cd "$REC_DRAMA"

# 公开数据只读引用（不进 git）
export PUBLIC_ROOT=/Users/rxt/Desktop/work/rec_system/data/public
# 用无空格目录 KuaiRec2（不要用 KuaiRec 2.0）
export KUAIREC_SRC="$PUBLIC_ROOT/kuairec/KuaiRec2/data"

# 适配产物写在本仓 experiments（gitignore，可删可重建）
export KR_SEED="$REC_DRAMA/data/experiments/kuairec/seed_like"
export KR_WH="$REC_DRAMA/data/experiments/kuairec/warehouse"
export DT=20261208
```

先确认源数据在：

```bash
ls "$KUAIREC_SRC/small_matrix.csv"
ls "$KUAIREC_SRC/big_matrix.csv"
ls "$KUAIREC_SRC/kuairec_caption_category.csv"
ls "$KUAIREC_SRC/user_features.csv"
```

| 路径 | 进 git？ | 作用 |
|------|----------|------|
| `$PUBLIC_ROOT/...` | 否（在 rec_system） | 原始 KuaiRec |
| `$KR_SEED` | 否（experiments） | adapter 后的 seed_like |
| `$KR_WH` | 否 | warehouse |
| `data/seed/` | 是 | 默认合成 demo，**不要用 KuaiRec 覆盖** |

---

## 1. 适配：KuaiRec → seed_like

做什么：把公开交互表转成与本仓一致的 users/dramas/episodes/exposures/plays/split，供 pipeline/train 使用。

adapter 脚本在兄弟仓（不复制数据集，只调用转换逻辑）：

```bash
# 建议先 small + 限用户，跑通再放开
python3 /Users/rxt/Desktop/work/rec_system/scripts/build_public_dataset.py \
  --dataset kuairec \
  --source "$KUAIREC_SRC" \
  --out "$KR_SEED" \
  --matrix small \
  --max-users 800 \
  --negatives 2
```

全量小矩阵（更慢、更大）：

```bash
python3 /Users/rxt/Desktop/work/rec_system/scripts/build_public_dataset.py \
  --dataset kuairec \
  --source "$KUAIREC_SRC" \
  --out "$KR_SEED" \
  --matrix small \
  --max-users 0 \
  --negatives 2
```

上 big 矩阵仅在 small 流程稳定后：

```bash
python3 /Users/rxt/Desktop/work/rec_system/scripts/build_public_dataset.py \
  --dataset kuairec \
  --source "$KUAIREC_SRC" \
  --out "$KR_SEED" \
  --matrix big \
  --max-users 2000 \
  --negatives 2
```

检查：

```bash
ls "$KR_SEED"
python3 - <<PY
import json
from pathlib import Path
m=json.loads(Path("$KR_SEED/manifest.json").read_text())
print(m["dataset"], m["counts"])
print(m["label_rules"])
print(m["notes"])
PY
```

### 标签边界（必读）

| 标签 | KuaiRec 规则（adapter） |
|------|-------------------------|
| click | 正样本=交互视频；负样本=未看视频采样 |
| valid_play | play_duration ≥ 7000ms |
| finish | watch_ratio ≥ 0.95 |
| next_ep | **恒为 0**（无剧集追更，不可硬解释成续播） |

视频映射成「伪剧 + 单集」，只为对齐 schema，不是真短剧。

---

## 2. 离线 DAG

做什么：对 KuaiRec seed_like 出 warehouse 特征/样本。

```bash
python3 offline/local_pipeline.py \
  --dt "$DT" \
  --data-dir "$KR_SEED" \
  --warehouse-dir "$KR_WH"
```

跑完后特征与样本落在：

```text
$KR_WH/feature/user/dt=$DT/
$KR_WH/feature/drama/dt=$DT/
$KR_WH/feature/user_seq/dt=$DT/
$KR_WH/sample/rank/dt=$DT/
$KR_WH/sample/recall/dt=$DT/
```

### 2.1 特征怎么处理（全链路）

做什么：说明从 KuaiRec 原始表 → seed_like → warehouse 特征表 → 训练 hash → 在线加载，每一步特征和标签怎么来。

```text
KuaiRec 原始
  small/big_matrix + caption/category + user_features
        │  adapter（rec_system/scripts/adapters/kuairec.py）
        ▼
seed_like（$KR_SEED）
  users / dramas / episodes / history / exposures / plays / split
        │  offline/local_pipeline.py
        ▼
warehouse 特征表
  feat_user / feat_drama / feat_user_seq
        │  拼进 sample_rank（user/drama/seq JSON）
        ▼
训练（train/common.py）
  feature_pairs → FNV hash → hashed LR / 后续深度模型
        │  export + nearline publish
        ▼
在线
  LocalCsvFeatureStore（seed_like）+ ArtifactFeatureStore（feature_store.json）
```

#### （1）Adapter：原始字段 → seed schema

| KuaiRec 来源 | 落到 seed_like | 处理方式 |
|--------------|----------------|----------|
| `*_matrix.csv` 的 user/video/play/watch_ratio/time | exposures / plays / history | 按用户时间排序；前 70% 作 history，后 30% 作曝光样本 |
| `watch_ratio` / `play_duration` | plays 标签 | valid_play：时长≥7s；finish：ratio≥0.95；next_ep：恒 0 |
| 未交互视频采样 | 负样本曝光 | 每正样本采 `--negatives` 个未见视频，标签全 0 |
| `kuairec_caption_category.csv` | dramas.title / genre | caption→title，一级类目→genre |
| 交互次数 | dramas.heat_prior | 按全局 max 归一化到热度 |
| `video_duration` | episodes.duration_ms | 一视频一伪剧、一集（`episode_count=1`） |
| 用户侧画像 | users.* | 多数未知；`declared_genres` 取历史 top 题材；活跃天数用历史条数截断近似 |

ID 规则：`user_id → kuai_u{id}`，`video_id → kuai_v{id}`，集 ID=`kuai_v{id}-e01`。

#### （2）Warehouse：三类日特征（与 `sql/hive/etl/feature/` 同语义）

本地 `local_pipeline.py` 对齐生产 SQL，产出：

**用户特征 `feature/user`**

| 特征 | 怎么算 |
|------|--------|
| `active_days_*` / `follow_rate` | 来自 seed users（KuaiRec 多为近似值） |
| `declared_genres` / `news_interest_tags` | 用户侧；KuaiRec 新闻标签常为空 |
| `long_term_drama_ids` / `long_term_genres` | 长期剧序列 + 映射题材集合 |
| `session_drama_ids` | 短期剧序列 |
| `recent_click/valid_play/finish_cnt` | 当日 DWD 消费上按用户求和 |

**剧特征 `feature/drama`**

| 特征 | 怎么算 |
|------|--------|
| `genre` / `series_status` / `episode_count` / `is_new` / `heat_prior` | 内容与供给侧元数据 |
| `online_days` | `dt` 与 `online_time` 日期差 |
| `expose/click/valid/finish/next_ep_cnt` | 当日 DWD 按剧聚合 |
| `ctr` / `valid_play_rate` / `finish_rate` / `next_ep_rate` | 计数相除（分母为 0 则 0） |

**序列特征 `feature/user_seq`**

| 特征 | 怎么算 |
|------|--------|
| `session_drama_ids` / `session_episode_ids` | 用户当日曝光按时间倒序取最近 ≤20 |
| `long_term_drama_ids` | 用户长期压缩序列 |
| `progress_map` | 用户–剧进度（KuaiRec 伪单集，多为 1） |
| `seq_length` | session + long_term 长度和 |

字段清单也见 [docs/table_dictionary.md](../table_dictionary.md)「特征」节。

#### （3）样本：特征怎么进训练行

`sample/rank` 每一行是一次曝光级样本，**标签与特征分离**：

- 标签：`label_click` / `label_valid_play` / `label_finish` / `label_next_ep`
- 上下文：`channel` / `pos` / `progress_ep` / `is_cold_user` / `same_drama_next` 等
- 特征包：`user_feature_json` / `drama_feature_json` / `seq_feature_json`（把上面三类特征序列化进行）

`sample/recall` 给双塔用：正负样本 + `user_feature_json` / `item_feature_json`。

#### （4）训练侧：离散化 + Feature Hashing

`train/common.py` 的 `feature_pairs` → `hashed_features`：

1. 从三份 JSON 取出用户/剧/序列字段  
2. 类别特征做成 `name=value`（如 `d_genre=都市`）  
3. 连续特征先 `log1p` 分桶再离散（`bucket()`，上限 10）  
4. 再拼上下文：`channel` / `pos` / `duration` / `cold` / `progress` 等  
5. `FNV-1a(name) % feature_dim` 进 hashed 空间（默认 dim=8192）  
6. 多任务头共享这套特征，分别学 click / valid_play / finish / next_ep

当前 LR 基线**没有**显式交叉特征（Wide&Deep 式）；交叉靠后续 DeepFM/MMoE 等 v2 模型。详见下面（7）。

#### （5）在线侧：训服怎么对齐

| 组件 | 特征从哪来 |
|------|------------|
| `LocalCsvFeatureStore` | 读 `$KR_SEED`（或默认 `data/seed`）拼请求时 FeatureSnapshot |
| `ArtifactFeatureStore` | 读发布进 artifact 的 `feature_store.json`（nearline 从 warehouse 日特征打 PIT 快照） |
| `OnlineRankModel` | 与训练同口径的 hashed 特征 + 侧表（剧 CTR 等） |

原则：**训练用的 feature_version / schema 要和 artifact 一致**；换特征先 bump version，再过 evaluate/gate。

#### （6）KuaiRec 上做特征时的注意点

| 点 | 说明 |
|----|------|
| 防泄漏 | history 用前 70% 交互，曝光样本用后 30%；不要把「当天待预测行为」写进用户历史特征 |
| next_ep 特征/标签 | 标签恒 0，`next_ep_rate` 等无意义，评估别看这个头 |
| 伪剧集 | 无真追更进度；序列更像短视频浏览序列 |
| 画像弱 | gender/age/city 多为 unknown；别指望强人口学特征 |
| 内容 embedding | 标题/类目在 caption 表；LLM4Rec / generative 应用文本 embedding，而不是再 hash 一遍标题充数 |
| 与默认 seed | 不要把 KuaiRec 特征写进 `data/seed/`；只写 `$KR_SEED` / `$KR_WH` |

#### （7）类别划分 / Embedding / 交叉（FAQ）

**特征按什么类别划分？**

工程主划分按**来源对象**（表与 JSON 就是这么拆的）：

| 类别 | 载体 | 典型内容 |
|------|------|----------|
| 用户特征 | `feat_user` / `user_feature_json` | 活跃度、声明题材、近期 click/finish 计数 |
| 剧（物品）特征 | `feat_drama` / `drama_feature_json` | 题材、新旧、热度、CTR/完播率、上线天数 |
| 序列特征 | `feat_user_seq` / `seq_feature_json` | 短/长期剧 ID、进度 map、序列长度 |
| 上下文 | sample 行字段 | `channel`、`pos`、冷启、同剧下一集等 |

按**数据类型**还可理解为：

| 类型 | 例子 | 当前 LR 处理 |
|------|------|----------------|
| 类别 / ID | genre、channel、末位剧 ID | `name=value` 后 hash |
| 数值 | heat、ctr、active_days | `log1p` 分桶后再当类别 |
| 多值 / 序列 | declared_genres、session 列表 | 截断若干值，或只用长度/末位 |

目前**没有**单独的「统计特征 / 交叉特征 / embedding 特征」管道；那是上双塔、DeepFM、MMoE 时再显式管。

**特征需要 embedding 吗？**

看模型，不是所有特征都要：

| 阶段 | 要不要 embedding |
|------|------------------|
| 当前 hashed LR | **不要**。`FNV(特征名) % dim`，无可学习 embedding 表 |
| 双塔召回 | **要**：user/item（及部分 side info）→ embedding |
| DeepFM / DIN / MMoE | **要**：稀疏 ID/类别进 embedding；稠密统计可直接进 MLP 或先分桶 |
| LLM4Rec / generative | **内容侧要**：标题/类目离线文本 embedding；不是把所有 CTR 都塞进 LLM |

经验：高基数 ID（user、item）几乎一定 embed；低基数类别可 hash 或小 embedding；已是稠密统计量（ctr、天数）优先数值/分桶。

**有做交叉特征吗？怎么确定要交叉哪些？**

- **当前 LR：基本没有显式交叉**（`feature_pairs` 只有单特征；hash 碰撞不算有意交叉）。
- 怎么决定：
  1. **业务先验**：用户题材×剧题材、渠道×新剧、冷启×热度、上次题材×候选题材。
  2. **模型自动交叉（推荐演进）**：FM / DeepFM / DCN，少手工枚举。
  3. **手工交叉要克制**：只加「解释得清 + valid 有增益」的少数组合，防爆炸与过拟合。
  4. **KuaiRec**：画像弱、`next_ep` 废 → 少做人口学交叉；优先行为序列×候选、类目匹配，以及双塔/DIN 学到的交互。

想改特征：优先改 `offline/local_pipeline.py`（或生产 `sql/hive/etl/feature/*.sql`）→ 重跑 pipeline → 重训 → 再 publish；在线只换 artifact，不改 Java 里写死权重。

---

## 3. Phase A — LR 多任务基线

做什么：在真实公开交互上跑通现有 hashed 多任务 LR，作为后续双塔/MMoE 的对照。

```bash
make train \
  TRAIN_DATA="$KR_SEED" \
  WAREHOUSE_DIR="$KR_WH" \
  DT="$DT" \
  MODEL_VERSION=kr-lr-"$DT" \
  MODEL_OUT="$KR_SEED/models/kr-lr-$DT.json"

make evaluate \
  TRAIN_DATA="$KR_SEED" \
  WAREHOUSE_DIR="$KR_WH" \
  DT="$DT" \
  MODEL_OUT="$KR_SEED/models/kr-lr-$DT.json" \
  METRICS_OUT="$KR_WH/metrics/kr-lr-$DT.json"

make gate \
  METRICS_OUT="$KR_WH/metrics/kr-lr-$DT.json" \
  GATE_OUT="$KR_WH/metrics/kr-lr-$DT.gate.json"
```

导出可服务精排（可选）：

```bash
python3 train/export_rank_model.py \
  --model "$KR_SEED/models/kr-lr-$DT.json" \
  --warehouse-dir "$KR_WH" \
  --dt "$DT" \
  --out "$KR_SEED/models/rank_model.json" \
  --serving-model-version kr-lr-"$DT"
```

记下 AUC/GAUC，后面每个 Phase 都和这份 **kr-lr** 比。

---

## 4. 接到在线（仍用 KuaiRec 特征，不污染默认 seed）

做什么：发布独立 artifact，用环境变量指向 KuaiRec seed_like 起服务做冒烟。

```bash
python3 nearline/publish_local.py \
  --version kr-lr-"$DT" \
  --dt "$DT" \
  --rank-model "$KR_SEED/models/rank_model.json"

# 需保证 publish 读得到特征侧数据：若脚本默认读 data/seed，
# 先确认 publish_local 是否支持 data-dir；否则用 KuaiRec 的 dramas/users 已写入 seed_like 后，
# 按 nearline/publish_local.py --help 传参。至少保证 artifacts/current=kr-lr-$DT

make build

# 起服时数据目录指到 KuaiRec seed_like
SERVER_PORT=8080 \
REC_DATA_DIR="$KR_SEED" \
REC_ARTIFACTS_DIR="$REC_DRAMA/artifacts" \
REC_EXPERIMENT_CONFIG="$REC_DRAMA/conf/local/exp_layers.yaml" \
"$REC_DRAMA/online/rec-server-java/build/install/rec-server/bin/rec-server" \
  --spring.config.additional-location="$REC_DRAMA/conf/local/"
```

另开终端：

```bash
SERVER_PORT=8080 bash scripts/smoke.sh
# smoke 里写死了 u0001；KuaiRec 用户 id 不同，若失败请改用真实 user_id：
python3 - <<'PY'
import csv
from pathlib import Path
import os
seed=Path(os.environ["KR_SEED"])
with (seed/"users.csv").open(newline="",encoding="utf-8") as f:
    uid=next(csv.DictReader(f))["user_id"]
print(uid)
PY

curl -s http://127.0.0.1:8080/api/v1/recommend \
  -H 'Content-Type: application/json' \
  -d "{\"user_id\":\"$KR_USER\",\"channel\":\"feed\",\"limit\":10,\"debug\":true}" \
  | python3 -m json.tool
```

把上面打印的 `user_id` 赋给 `KR_USER` 再 curl。

---

## 5. Phase B 已落地：KuaiRec 上的双塔召回实测（2026-12-18）

做什么：在真实公开交互上用双塔替换 vector 路，和两条规则基线对照，并发布独立 artifact 验证在线链路可跑。

数据：`small_matrix`，800 用户 / 10,729 伪剧（1 视频=1 剧 1 集），DT=20261208；test 798 用户，人均 92 个正样本。

### 5.1 命令

```bash
export REC_DRAMA=/Users/rxt/Desktop/work/rec_drama
cd "$REC_DRAMA"
export KR_SEED="$REC_DRAMA/data/experiments/kuairec/seed_like"
export KR_WH="$REC_DRAMA/data/experiments/kuairec/warehouse"
DT=20261208

# 0) 适配 + 数仓
python3 /Users/rxt/Desktop/work/rec_system/scripts/build_public_dataset.py \
  --dataset kuairec --source /Users/rxt/Desktop/work/rec_system/data/public/kuairec/KuaiRec2/data \
  --out "$KR_SEED" --matrix small --max-users 800 --negatives 2
python3 offline/local_pipeline.py --dt "$DT" --data-dir "$KR_SEED" --warehouse-dir "$KR_WH"

# 1) 双塔（最佳配置：softmax / 10 epoch / lr 3e-3 / batch 256）
python3 train/two_tower.py --data-dir "$KR_SEED" --warehouse-dir "$KR_WH" --dt "$DT" \
  --out-dir data/experiments/kuairec/two_tower_softmax10 \
  --model-version kr-tower-sm10-$DT --dim 32 --epochs 10 --loss softmax \
  --learning-rate 3e-3 --batch-size 256

# 2) Recall@K 对照（题材过滤+热门排序 与 纯热门 两条基线）
python3 train/evaluate_recall.py --data-dir "$KR_SEED" --warehouse-dir "$KR_WH" --dt "$DT" \
  --item-vectors data/experiments/kuairec/two_tower_softmax10/item_vectors.json \
  --user-vectors data/experiments/kuairec/two_tower_softmax10/user_vectors.json \
  --out data/experiments/kuairec/metrics/two-tower-$DT-recall.json \
  --compare-genre-baseline --compare-popularity-baseline

# 3) 发布到独立 artifacts 目录，不覆盖 seed 的 current（建成后长期留档在这里）
python3 nearline/publish_local.py --version kr-tower-sm10-$DT --dt "$DT" \
  --data-dir "$KR_SEED" --warehouse-dir "$KR_WH" \
  --artifacts-dir data/experiments/kuairec/artifacts \
  --item-vectors data/experiments/kuairec/two_tower_softmax10/item_vectors.json \
  --user-vectors data/experiments/kuairec/two_tower_softmax10/user_vectors.json

# 4) 契约 + 在线
python3 scripts/verify_contracts.py --data-dir "$KR_SEED" --warehouse-dir "$KR_WH" \
  --artifacts-dir data/experiments/kuairec/artifacts --dt "$DT"
SERVER_PORT=8081 REC_DATA_DIR=$PWD/$KR_SEED \
  REC_ARTIFACTS_DIR=$PWD/data/experiments/kuairec/artifacts \
  REC_EXPERIMENT_CONFIG=$PWD/conf/local/exp_layers.yaml \
  online/rec-server-java/build/install/rec-server/bin/rec-server \
  --spring.config.additional-location=$PWD/conf/local/
curl -s localhost:8081/api/v1/recommend -H 'Content-Type: application/json' \
  -d '{"user_id":"kuai_u14","channel":"feed","limit":10,"debug":true}'
```

### 5.2 结果（test，Recall@K）

| 方案 | Recall@10 | Recall@50 | 备注 |
|------|-----------|-----------|------|
| **双塔 softmax / 10ep / lr3e-3 / b256** | **0.231** | **0.624** | 采用 |
| 双塔 softmax / 20ep / lr3e-3 / b256 | 0.238 | 0.604 | 基本饱和，@50 略降 |
| 双塔 softmax / 10ep / lr3e-3 / b1024 | 0.103 | 0.286 | 步数太少，明显掉点 |
| 双塔 BPR / 5ep / lr3e-3 / b256 | 0.129 | 0.516 | pairwise 赢了 @50，@10 略低 |
| 双塔 softmax / 3ep / lr1e-3 / b256（默认冒烟） | 0.135 | 0.431 | **训练不足，别拿它下结论** |
| 题材过滤 + 训练集热门排序 | 0.033 | 0.252 | 规则基线：同题材内按热门排 |
| 纯热门（训练集正样本频次） | 0.041 | 0.209 | 只看热度 |

结论：

- 双塔相对**纯热门** Recall@10 +19pt、@50 +42pt；相对题材基线 +20pt / +37pt——真实数据上方向是对的。
- 默认 `--epochs 3 --learning-rate 1e-3` 在 33 万正样本上**欠拟合**（loss 近乎不动），真实数据要 `--epochs 10 --learning-rate 3e-3`。
- BPR 在 @50 更稳、@10 略低；小数据下 softmax 更均衡，BPR 留作可选项。
- batch 拉大到 1024 反而掉点（步数变 1/4），in-batch negatives 数量不是当前瓶颈。

### 5.3 基线口径（重要，别误读）

- **题材基线**：item 只看题材（一维稀疏），同题材内按**训练集正样本频次**排序；不再把 `heat_prior` 混进余弦。早期版本把热度混进向量，导致「无热度同题材」永远压过真热门、排序退化成按 id 取前 K（基线 0.000），那种数字没有意义。
- **纯热门基线**：只用训练集正样本频次，不区分用户；只覆盖训练里出现过的 item（本数据 2,606 / 10,729）。
- **纯随机**：Recall@10 ≈ 10/10729 ≈ 0.0009，可作下限参照。
- KuaiRec 的 `declared_genres` 只有 3 个类目且**所有用户相同**，所以题材基线本质是「三个类目的热门榜」，无法个性化——这也是它显著低于双塔的原因之一。

### 5.4 在线验证结果

- artifact 长期留档：`data/experiments/kuairec/artifacts/`（`current=kr-tower-sm10-20261208`，gitignore），`/tmp/kr_artifacts` 只是过程目录。
- `/health`：`model_version=kr-tower-sm10-20261208`、`index_type=hnsw`、`rank_model_source=p0_rules`、`feature_store_source=artifact`。
- `kuai_u14` / `kuai_u19`：`recall_sizes={vector=32, generative=4, genre=28, i2i=22, popular=24, exploration=0}`，`degrade=false`。
- 冷启用户（不在 users.csv，例如 `new_user_001`）：`vector=0`，其它路兜底，`degrade_reasons=['user_profile_miss']`。
- 契约校验：`Contract verification passed: 168 checks`（KuaiRec artifact）。

### 5.5 Phase C 实测：MMoE / shared-bottom 精排（离线，未上线）

做什么：在 hashed 稀疏特征上把线性多任务换成分专家融合，看「加非线性 + 多专家」到底有没有收益。

命令（KuaiRec，stride 4 采样，约 42 万训练行 / 9 万测试行）：

```bash
# 线性基线（同口径）
python3 train/train_baseline.py --data-dir "$KR_SEED" --warehouse-dir "$KR_WH" --dt "$DT" \
  --model-out data/experiments/kuairec/models/kr-lr-$DT.json --model-version kr-lr-$DT \
  --feature-dim 8192 --epochs 2 --learning-rate 0.05 --row-stride 4
python3 train/evaluate.py --data-dir "$KR_SEED" --warehouse-dir "$KR_WH" --dt "$DT" \
  --model data/experiments/kuairec/models/kr-lr-$DT.json \
  --out data/experiments/kuairec/metrics/kr-lr-$DT.json --split test --row-stride 4

# MMoE 8 专家 / embed 32 / 6 epoch
python3 train/mmoe.py --data-dir "$KR_SEED" --warehouse-dir "$KR_WH" --dt "$DT" \
  --out-dir data/experiments/kuairec/models --model-version kr-mmoe8-$DT \
  --feature-dim 8192 --embed-dim 32 --experts 8 --variant mmoe \
  --epochs 6 --batch-size 4096 --learning-rate 2e-3 --row-stride 4

# shared-bottom（单专家）对照
python3 train/mmoe.py --data-dir "$KR_SEED" --warehouse-dir "$KR_WH" --dt "$DT" \
  --out-dir data/experiments/kuairec/models --model-version kr-shared-$DT \
  --feature-dim 8192 --embed-dim 32 --variant shared_bottom \
  --epochs 6 --batch-size 4096 --learning-rate 2e-3 --row-stride 4
```

test 结果（AUC / GAUC）：

| 模型 | click | valid_play | finish |
|------|-------|-----------|--------|
| hashed 线性 LR（8192 维，2ep） | 0.99947 / 0.99947 | **0.9411** / 0.9225 | 0.9581 / 0.9557 |
| shared-bottom（embed 32，6ep） | 0.99944 / 0.99943 | 0.9396 / **0.9251** | 0.9599 / **0.9560** |
| MMoE 4 专家（embed 16，3ep） | 0.99934 / 0.99936 | 0.9331 / 0.9250 | 0.9591 / 0.9559 |
| MMoE 8 专家（embed 32，6ep） | 0.99945 / 0.99944 | 0.9405 / 0.9247 | **0.9599** / 0.9555 |

gate 使用率（test 均值，8 专家）：

```text
click       [0.324, 0.011, 0.019, 0.021, 0.584, 0.010, 0.020, 0.011]   # 2 个专家吃掉 91%
valid_play  [0.369, 0.077, 0.059, 0.075, 0.042, 0.035, 0.032, 0.312]   # 分布相对健康
finish      [0.757, 0.019, 0.108, 0.030, 0.026, 0.023, 0.023, 0.014]   # 单专家 76%，near collapse
```

结论：

1. **离线没有足够收益**：click 已饱和（0.999+，负采样太易）；valid_play 全局 AUC 线性最好；深度只在 GAUC +0.002～0.003（个体内排序微改善），finish +0.002 AUC。
2. **MMoE vs shared-bottom 差 <0.001**：42 万行、800 用户这种规模下多专家退化成单专家（gate 塌缩数据如上），不符合上线成本。
3. 因此**不上线**：在线仍是 `linear_multitask_v1`（`export_rank_model.py` → `OnlineRankModel`）。MMoE 权重已导出为 `models/kr-mmoe8-$DT.json`，接纯 Java 前向（embedding mean-pool + MLP + gate）后可比，但那是「结构接入」而非「收益驱动」。
4. 想真正涨分，优先级低于：**换难负例/曝光日志评估协议**、序列特征（DIN/长历史）、以及 caption 真句向量进 generative。

### 5.6 精排变体实测：13 个模型（PLE / SENet / DIN / HSTU / Wide&Deep / DeepFM / DCN / combo / EPNet / PPNet / PEPNet）（2026-12-18，KuaiRec）

同口径（hashed 8192 维，stride 4：≈42 万训练行 / 9 万测试行；深度模型 embed 32、6 epoch、batch 4096、lr 2e-3）：

```bash
KR=data/experiments/kuairec
for v in ple senet din hstu; do
  python3 train/seq_ranker.py --data-dir $KR/seed_like --warehouse-dir $KR/warehouse --dt 20261208 \
    --variant $v --feature-dim 8192 --embed-dim 32 --history-dim 16 --experts 4 \
    --epochs 6 --batch-size 4096 --learning-rate 2e-3 --row-stride 4 \
    --out-dir $KR/models/ranker --model-version kr-$v-20261208
done
```

test AUC / GAUC：

| 模型 | click | valid_play | finish | 诊断 |
|------|-------|-----------|--------|------|
| hashed 线性 LR（8192，2ep） | 0.99947 / 0.99947 | 0.9411 / 0.9225 | 0.9581 / 0.9557 | 基线（在线用） |
| shared-bottom（mmoe.py，1 专家） | 0.99944 / 0.99943 | 0.9396 / 0.9251 | 0.9599 / 0.9560 | — |
| MMoE（mmoe.py，8 专家） | 0.99945 / 0.99944 | 0.9405 / 0.9247 | 0.9599 / 0.9555 | gate 2 专家 91%（click） |
| PLE（CGC 1 层：1 shared + 1/task） | 0.9994 / 0.9994 | 0.9423 / 0.9231 | 0.9600 / 0.9560 | gate：[0.07,0.93] / [0.58,0.42] / [0.92,0.08] |
| SENet（SE gate + 4 专家 MMoE） | 0.9995 / 0.9994 | 0.9413 / 0.9241 | 0.9599 / 0.9559 | `se_gate_mean=0.973`；单专家 83–92% |
| DIN（target attention，无权重 emb） | 0.9994 / 0.9994 | 0.9387 / 0.9253 | 0.9597 / 0.9555 | 末位注意力 0.062 ≈ 均匀 1/16；近 4 位 0.25 ≈ uniform |
| HSTU 风格序列 Transformer（1 层，2 头） | 0.9994 / 0.9994 | 0.9450 / 0.9239 | 0.9600 / 0.9563 | — |
| Wide&Deep | 0.9994 / 0.9994 | 0.9437 / 0.9235 | 0.9574 / 0.9553 | wide=每任务 hashed 线性 |
| DeepFM | 0.9994 / 0.9994 | 0.9424 / 0.9231 | 0.9571 / 0.9549 | `fm_term_std=96`（二阶项量级大） |
| DCN（原版 cross 2 层） | 0.9994 / 0.9994 | 0.9436 / 0.9236 | 0.9599 / 0.9556 | — |
| **combo（HSTU 序列 + DCN cross + PLE）** | **0.9995 / 0.9995** | **0.9460 / 0.9224** | **0.9604 / 0.9566** | gate：[0.30,0.70] / [0.0,1.0] / [1.0,0.0] |
| EPNet（personal 门控 embedding + MMoE4） | 0.9995 / 0.9994 | 0.9405 / 0.9247 | 0.9599 / 0.9555 | `ep_gate_mean=0.967` |
| PPNet（personal 门控专家隐层 + MMoE4） | 0.9994 / 0.9994 | 0.9403 / 0.9249 | 0.9599 / 0.9553 | `pp_gate_exp*=0.60–0.82` |
| PEPNet（EPNet + PPNet） | 0.9994 / 0.9994 | 0.9410 / 0.9241 | 0.9600 / 0.9556 | `ep_gate=0.986`、`pp_gate=0.57–0.76` |

读法（每条都能在 `kr-<variant>-20261208-metrics.json` 的 `splits.test.diagnostics` 复算）：

1. **AUC 仍然几乎没有分层**：click 全饱和（0.999+），其余任务 10 个模型都在 ±0.005 内；相对 LR，valid_play AUC 最高是 **combo 0.9460（+0.0049）**、其次 HSTU 0.9450（+0.0039）；finish 最高 **combo 0.9604（+0.0023）**；但 valid_play 的 **GAUC：combo 0.9224 vs LR 0.9225 持平**（HSTU 0.9239），用户内排序没有增益。
2. **PLE 的共享专家只被 finish 用到**（gate 0.92 shared），click 93% 走 task 专家 → 数据量下「共享」没共享起来；
3. **SENet 门控饱和**（均值 0.973，≈恒等映射），说明 embedding 维度的特征重标定在这批特征上没有可加空间；
4. **DIN 注意力≈均匀**（末位 0.0623 vs 均匀 0.0625；近 4 条 0.25 vs 0.25），且 seq 只有 16 条截断历史、无权重 embedding → AUC 反而略低于 LR；
5. Wide&Deep / DeepFM / DCN 这类特征交互 backbone 与 MMoE/PLE 同一水平（valid_play 0.9424–0.9437），DeepFM 的 FM 二阶项量级失控（`fm_term_std=96`）是已知会出现的现象；
6. **组合变体 combo（HSTU 序列 + DCN cross + PLE 多任务）是唯一在三个任务 AUC 都不低于 LR 的模型**（click 0.9995 并列最高、valid_play 0.9460 最高、finish 0.9604 最高），gate 为 [0.30,0.70] / [0.0,1.0] / [1.0,0.0]（valid_play 全走 task expert、finish 全走 shared）；
7. 结论（更新）：**仍不上线任何深度变体**——增益只有 0.4–0.5pt AUC、无用户内 GAUC 支撑、单 seed、无难负例/曝光协议；**combo 是唯一值得在正式评估协议下复验的结构**；在线保持 hashed LR。
8. **PEPNet 系列（EPNet / PPNet / PEPNet）与 SENet 同命**：EPNet 的 `ep_gate_mean=0.967`（PEPNet 0.986）→ 个人化 embedding 门≈恒等（同 SENet 0.973）；PPNet 的逐层门在 0.57–0.82 不饱和、确实在动，但 AUC 仍与其它深度持平（valid_play 0.9403–0.9410 vs LR 0.9411；finish 0.9599–0.9600 vs 0.9581）、valid_play GAUC +0.0016~+0.0024 和其它深度同幅，MMoE gate 仍单专家主导（expert2 0.46–0.89）→ 不加分、不上线。

### 5.7 后续 Phase（未做）

| Phase | 做什么 | 入口 |
|-------|--------|------|
| C 多目标精排 | ✅ 离线 13 个：shared-bottom / MMoE / PLE / SENet / DIN / HSTU / Wide&Deep / DeepFM / DCN / combo / EPNet / PPNet / PEPNet（§5.5、§5.6、§5.9）；在线接入未做（纯 Java 前向） | `train/mmoe.py`、`train/seq_ranker.py` |
| D 决策融合 | 多任务分融合 | `train/train_decision.py` |
| E embedding / LLM4Rec | ✅ BGE-small-zh 512 维进 generative 路（§5.8） | `nearline/build_generative_index.py` |

### 5.8 Phase E 实测：BGE-small-zh 真句向量进 generative（2026-12-18，KuaiRec）

**数据**：`KuaiRec2/data/kuairec_caption_category.csv` 10,732 行，非空 caption 9,376（87%），均长 39.2 字；空 caption 的 drama 在 `dramas.csv` 里 title 为 `UNKNOWN`（990 条），其文本退化为 `UNKNOWN|<genre>`，语义较弱但非零向量。适配器此前已把 caption 写进 `dramas.csv.title`。

**模型与网络**：`BAAI/bge-small-zh-v1.5`（512 维，~96MB）。`huggingface.co` 直连超时（curl rc=28），`hf-mirror.com` 可达（HTTP 200）；首次下载用：

```bash
HF_ENDPOINT=https://hf-mirror.com python3 -c 'from sentence_transformers import SentenceTransformer as S; S("BAAI/bge-small-zh-v1.5")'
```

**构建索引**（10,729 dramas）：

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
REC_EMBEDDING_BACKEND=sentence_transformers REC_SENTENCE_TRANSFORMER_MODEL=BAAI/bge-small-zh-v1.5 \
python3 nearline/build_generative_index.py \
  --data-dir data/experiments/kuairec/seed_like --version kr-bge-20261208 \
  --out-dir data/experiments/kuairec/generative
# → embedding_source=sentence_transformers, dimension=512, drama_count=10729
```

**代码修复**：`embed_via_sentence_transformers` 改成「**先 local_files_only 缓存、失败才按需下载**」——否则模型已缓存时默认仍会连 `huggingface.co` 查 etag，网络不可达时挂 15 分钟（本次实际踩到）。

**语义质量对照**（80 个随机 query，numpy 全量 top10）：

| 指标 | BGE 512d | local_char_ngram 64d |
|------|---------|----------------------|
| top10 重合度（两套近邻） | 0.11（几乎不是同一批） | — |
| top10 同题材率 | **0.381** | 0.224 |
| 示例 query「今天加了个男孩子，他很有孝心，上来就聊父母…」 | 『父女视频聊天，说不出哪里怪怪的…』/『父亲老年痴呆，只会做这一个动作…』/『好暖！小男孩每次都害羞地说…』 | 『帕米尔高原上的盘龙古道…』/『#张国立 为邓婕放弃原配…』 |

**发布 + 契约 + 在线**：

```bash
python3 nearline/publish_local.py --version kr-gen-bge-20261208 --dt 20261208 \
  --data-dir data/experiments/kuairec/seed_like --warehouse-dir data/experiments/kuairec/warehouse \
  --artifacts-dir data/experiments/kuairec/artifacts \
  --item-vectors data/experiments/kuairec/two_tower_softmax10/item_vectors.json \
  --user-vectors data/experiments/kuairec/two_tower_softmax10/user_vectors.json \
  --generative-dir data/experiments/kuairec/generative
python3 scripts/verify_contracts.py --data-dir data/experiments/kuairec/seed_like \
  --warehouse-dir data/experiments/kuairec/warehouse \
  --artifacts-dir data/experiments/kuairec/artifacts --dt 20261208
# → Contract verification passed: 168 checks.
```

- artifact：`current=kr-gen-bge-20261208`、`previous=kr-tower-sm10-20261208`（seed 的 `artifacts/current` 未动）；manifest `generative={dimension:512, embedding_source:"sentence_transformers", drama_count:10729}`
- `/health`（8081，同 §5.4 启动方式）：`model_version=kr-gen-bge-20261208`、`index_type=hnsw`、`index_fallback=false`
- `/api/v1/recommend`（`kuai_u14`, debug）：`recall_sizes={vector:32, popular:24, i2i:22, genre:28, generative:4, exploration:0}`，`degrade` 无异常

一句话：**BGE 真句向量替换了 char-ngram 占位，generative 路线上在用，离线语义质量可量化（同题材率 +16pt），召回量/降级状态不变**。注意：在线只验证了「跑通 + 结果数量」，没有做基于新 embeddig 的召回质量 A/B（无标注 relevance），honeypot 也要说明。

### 5.9 精排模型分层与组合（哪些是模型、哪些是模块）

之前列的清单其实是**不同层的积木**，不是同一层的模型；单点替换之外，真实工业精排是组合：

| 层 | 端到端 backbone / 模块 | 代表 | 我们测过的 |
|---|---|---|---|
| 特征交互（backbone） | LR、Wide&Deep、FM/DeepFM、DCN/DCN-v2、xDeepFM(CIN)、AutoInt、NFM/AFM、FinalMLP、FiBiNET | 完整排序模型 | LR、Wide&Deep、DeepFM、DCN（§5.6）；MMoE/shared 是下一层 |
| 序列模块 | target attention(DIN)、DIEN、DSIN、BST；HSTU（更偏生成式/序列转导框架） | DIN 可作序列分支嵌入 backbone；HSTU 不是传统精排 | DIN、HSTU（§5.6） |
| 特征门控 | SENet（squeeze-excitation，本身只是 gate 组件，被 FiBiNET 包进去）、FiBiNET、gated embedding | 不能单独当模型 | SENet（§5.6） |
| 多任务层 | Shared-bottom、MMoE、PLE/CGC、ESMM（偏校准/转化） | 接在 backbone 之上 | shared-bottom、MMoE、PLE（§5.5/§5.6） |
| 组合机（工业常见） | e.g. `DCN-v2/DeepFM backbone × DIN/Transformer 序列 × SENet/FiBiNET 门控 × PLE/MMoE 多任务` | combo | **combo = HSTU 序列 + DCN cross + PLE（§5.6）** |

组合结论：combo 是 10 个里唯一三个任务 AUC 都不低于 LR 的（valid_play 0.9460、finish 0.9604 均最高），说明**序列分支 + 特征交互 + 多任务层能叠加出一点点 AUC 增益（+0.2~0.5pt）**；但用户内 GAUC 没跟上（valid_play 0.9224 vs 0.9225），绝对量太小、单 seed、无难负例 → 仍不上线；下一步值得做的是评估协议（难负例/曝光）而不是继续堆结构。

未尝试清单（可选后续）：xDeepFM / AutoInt / FinalMLP / NFM / DCN-v2（低秩 cross）/ FiBiNET / DIEN / BST / ESMM，以及 combo 的变体消融（去掉序列、去掉 cross、去掉 PLE 各降多少）。

#### 5.9.1 两种「交叉」：包含特例 vs 正交组合

- **包含／特例（结构退化）**：A 关掉某模块就变成 B —— 这类"模型"其实是同族；
- **正交可组合**：来自不同层的积木，可自由「A × B」。

包含／特例关系（速查）：

| 关系 | 说明 |
|---|---|
| LR ⊂ Wide&Deep ⊂ DeepFM / DCN | W&D 去掉 deep 即 LR；DeepFM = W&D 的 wide 换成 FM（一阶+二阶）；DCN = W&D 的 wide 换成 cross 层 |
| FM 二阶 vs DCN cross | 都是 2 阶交互：FM 是标量 `(Σᵢvᵢ)·(Σⱼvⱼ)` 的逐维求和（factorized）；cross 是向量逐维 `x₀ ⊙ (wᵀxₗ) + xₗ`（full vector、可叠多层到高阶） |
| NFM / AFM ⊂ FM 家族 | NFM = FM 二阶交互 bi-interaction pool 再 MLP；AFM = FM 二阶交互加 attention 权重；与 DeepFM 只差交互项的池化 |
| xDeepFM(CIN) ⊃ DCN 风格 | CIN 每层做 vector-wise outer product；DCN cross ≈ 受限的 CIN |
| AutoInt = 特征上的 attention | 与 CIN/DCN 同属「显式高阶特征交互」；和 DIN 是同一种注意力机制、不同作用对象（feature field vs 用户历史） |
| **FiBiNET ⊃ SENet ∧ FM** | FiBiNET = SENet 门控 + bilinear interaction（FM 点积交互换成矩阵 W 的一般化）→ SENet 是它的子模块，不是并列模型 |
| **shared-bottom = MMoE(专家=1) = PLE(1 层、只剩 shared)** | shared-bottom 就是 1 个 expert 的 gate（softmax 恒 1） |
| **MMoE 与 PLE 是同族两个点** | MMoE = 所有专家全任务共享 + 每任务 gate；PLE/CGC = gate 把 shared expert 与 task expert 分开；若照搬真实 PLE 再「堆 PROGRESSIVE 层」才是随深度演化。所以 MMoE vs PLE 不是两种范式，是门控划分方式 + 深度不同 |
| ESMM 不是结构 | 它是多任务任务布局 / 损失（CTCVR 全空间 + pCTR×pCVR 校准），可叠在任意 backbone + MMoE/PLE 上 |
| **DIN ⊂ HSTU / Transformer 族** | DIN = target attention（query=候选、k/v=历史、dot-product+softmax）；HSTU 的 self-attention 限制成「候选→历史」单向、单头、去 FFN/位置编码/多层即退化为 DIN。DIEN 在 DIN 加 GRU 时序；BST 在 DIN 加时间/Transformer → DIN ⊂ DIEN/BST ⊂ 序列 Transformer 族 |
| **EPNet / PPNet ⊂ PEPNet 族（personal-prior 门控，快手 2023）** | EPNet 用 personal prior（user_id/channel/pos/duration/user 画像特征）门控 embedding；PPNet 用它门控 DNN 每个隐层；一并开 = PEPNet。属于「门控」模块，与 SENet 同类但条件来自 personal prior 而非自身向量；可叠任意 backbone/序列 |
| LR 等 ⊂ 带 gate 的模型 | 任何 backbone 把 gate 权重固定即可退化 |

一句话：**Wide&Deep / DeepFM / DCN / xDeepFM / AutoInt / NFM / FiBiNET 是一个「特征交互」家族；DIN / DIEN / BST / HSTU 是一个「序列」家族；shared / MMoE / PLE / ESMM 是一个「多任务」家族；SENet 只是门控件。**

#### 5.9.2 正交轴分解（13 个变体其实是 4 条轴的选项）

| 轴 | 选项 |
|---|---|
| 特征交互 backbone | linear · FM · Deep MLP · cross(DCN) · CIN(xDeepFM) · feature-attn(AutoInt) · bilinear(FiBiNET) |
| 序列模块 | 无 · DIN · DIEN/BST（带顺序） · HSTU（Transformer） |
| 门控模块 | 无 · SENet · FiBiNET-SE · gated embedding · EPNet/PPNet（personal prior 条件门控） |
| 多任务层 | 单任务 · shared-bottom · MMoE · PLE · ESMM（校准） |

按轴拆开我们测过的 10 个变体：

| 变体 | backbone | 序列 | 门控 | 多任务 |
|---|---|---|---|---|
| LR（hashed 线性） | linear | - | - | 3 个独立头 |
| shared-bottom | MLP | - | - | shared（1 专家） |
| MMoE / PLE | MLP | - | - | MMoE / PLE |
| SENet | MLP | - | SENet | MMoE |
| Wide&Deep / DeepFM / DCN | W&D / FM / cross | - | - | shared（单层） |
| DIN / HSTU | MLP | DIN / HSTU | - | shared |
| **combo** | **DCN cross** | **HSTU** | - | **PLE** |
| EPNet / PPNet / PEPNet | MLP | - | EP / PP 门控（personal prior） | MMoE |

→ 真实情况是「4 个轴的选项 + 1 个三层组合点」，不是 10 个互相独立模型假设；继续平铺式穷举同族模型，预期收益也仍在 0.5pt 内。

#### 5.9.3 交叉视角对结论的修正（归因）

| 轴 | valid_play AUC 贡献（对照 LR 0.9411） |
|---|---|
| 序列（HSTU 单模块） | +0.0039（0.9450） |
| 特征交互（W&D/DeepFM/DCN 单模块去掉 seq 后的整体） | +0.0013~+0.0026（0.9424~0.9437） |
| 多任务层（PLE/MMoE/shared 之间） | 差异 <0.0002（≈0） |
| 组合（HSTU + DCN cross + PLE） | +0.0049（0.9460）≈ 序列 + cross 的叠加大致可加 |

- 序列轴是主因，特征交互轴次要，多任务轴在这份数据上几乎无效；
- 也解释了「换 backbone 都是 0.942~0.944 一带」：W&D/DeepFM/DCN 共享同一 deep MLP 结构，只在低阶分支形式不同；
- **注意单看差值不能完全归因**：SENet 变体其实同时动了「门控 + MMoE」两轴（相对 LR），PLE 与 MMoE 也不同轴；combo 只能说是三层叠加总效果。部分对比还不是严格的单因子实验。

#### 5.9.4 若要验证交叉，最小方案（不做全组合）

1. **combo 因子消融**：`combo − seq`、`combo − cross`、`combo − PLE` 三组，直接量出每轴贡献，和上表单轴结果交叉验证；
2. **等价性校验**：`FiBiNET`（SE + bilinear）应 ≈ `SENet + FM` 的组合；`DeepFM 把 FM 换 cross` 应 = `DCN`——若不等，说明是优化/实现差别而非模型差别；
3. 若还要加模型：每轴只加一个代表——交互轴 xDeepFM(CIN) 或 AutoInt、序列轴 DIEN/BST、门控轴 FiBiNET、校准轴 ESMM；其余同族换皮不必再测。

### 5.10 精排分层地图、可组合性与工业组合（2026-12-18）

> 完整组合空间枚举（L1–L5 原子、11 种组合算子与合法性约束、全枚举、命名组合速查、测试策略）见独立文档 [model_combinations.md](../model_combinations.md)。

#### 5.10.1 分层地图

```
输入特征 (hashed / field embedding / 序列特征)
        │
┌───────▼─────────── L1 特征处理 / 门控层（可选叠加） ────────┐
│  无 │ SENet(自门控) │ EPNet(personal prior 门控)          │
│  gated embedding │ FiBiNET-SE(field-wise SE) │ 特征 cross  │
└───────┬───────────────────────────────────────────────────┘
        │  pooled 向量 / 序列向量
┌───────▼─────────── L2 特征交互 / 主干 backbone（多选一）────┐
│  LR(=线性) │ FM │ NFM │ AFM │ Wide&Deep │ DeepFM │ DCN/DCN-v2 │
│  xDeepFM(CIN) │ AutoInt │ FinalMLP │ FiBiNET │ 纯 MLP          │
└───────┬───────────────────────────────────────────────────┘
        │  主干表示 h
        ├────────────────────────────┐
┌───────▼──── L3 序列建模（多选一）──┐   │
│ 无 │ DIN │ DIEN │ DSIN │ BST │ HSTU │◄── 输出 seq 向量 concat/门控回主干
└───────┬───────────────────────────┘   │
        │                               │
┌───────▼──── L4 多任务 / 隐层门控层 ───────────────────────────┐
│  隐层门控：PPNet / PEPNet                                     │
│  输出融合：shared-bottom │ MMoE │ PLE(CGC)                     │
└───────┬───────────────────────────────────────────────────────┘
┌───────▼──── L5 任务头 / 校准 ─────────────────────────────────┐
│  每任务 tower + BCE；ESMM 任务布局(pCTR×pCVR 校准)；输出校准    │
└────────────────────────────────────────────────────────────────┘
```

#### 5.10.2 五层清单（模块 vs 完整模型，含测没测过）

**L1 特征处理 / 门控层（模块，不是完整模型）**

| 名称 | 机制 | 测过？ |
|---|---|---|
| SENet | 对 pooled embedding 逐维自门控 `x ⊙ σ(W₂ReLU(W₁x))` | ✅（`senet`，配 MMoE；另加 `--se` 正交开关） |
| EPNet | personal prior（用户/场景特征）条件门控 embedding | ✅（`epnet`） |
| PPNet | personal prior 门控 DNN 每个隐层单元 | ✅（`ppnet`/`pepnet`） |
| PEPNet | EPNet + PPNet 同时开 | ✅（`pepnet`） |
| FiBiNET-SE | field 级 SE（每 field 单独门） | ❌（仅整向量 SE） |
| gated embedding / 特征 cross（手工） | 泛指门控 / 人工交叉 | 部分（SENet/EPNet 即可；手工 cross 未做） |

**L2 特征交互 / 主干（完整排序模型或 backbone）**

| 名称 | 低阶/显式交互 | 深度部分 | 测过？ |
|---|---|---|---|
| LR | 一阶线性 | 无 | ✅ |
| FM | 一阶 + 二阶隐向量点积 | 无 | ❌（作组件背过） |
| NFM / AFM | FM 二阶（bi-interaction pool / attention 加权） | MLP | ❌ |
| Wide&Deep | wide 线性（或人工 cross） | MLP | ✅ |
| DeepFM | FM 一阶+二阶 | MLP | ✅ |
| DCN | cross 2 层 | MLP | ✅ |
| DCN-v2 | 低秩/全秩 cross | MLP | ❌ |
| xDeepFM | CIN（vector-wise outer product） | MLP | ❌ |
| AutoInt | 特征 field 上的 multi-head self-attention | MLP/多任务头 | ❌ |
| FinalMLP | 双流 MLP + bilinear 融合 | 双路 MLP | ❌ |
| FiBiNET | SENet(field SE) + bilinear | MLP | ❌（`deepfm --se` 近似） |
| 纯 MLP | 无 | MLP | ✅（各变体的主干） |

**L3 序列建模（模块，可与 L2 并行叠加）**

| 名称 | 机制 | 测过？ |
|---|---|---|
| 无 | 不用历史序列 | ✅（多数变体） |
| DIN | target attention（候选 query → 历史 key/value，dot-product+softmax） | ✅ |
| DIEN | DIN + GRU 兴趣演化 | ❌ |
| DSIN | 按 session 切分 + 兴趣抽取 | ❌ |
| BST | Transformer（含时间/位置） | ❌ |
| HSTU | 序列 Transformer（生成式/转导；本仓库仅用其编码器） | ✅（轻量简化） |

**L4 多任务融合 / 隐层个性化**

| 名称 | 机制 | 测过？ |
|---|---|---|
| shared-bottom | 全任务共享 MLP 主干 | ✅ |
| MMoE | 多专家 + 每任务 gate 加权 | ✅ |
| PLE / CGC | shared expert 与 task expert 分开 + gate（可多层 progressive） | ✅（单层 CGC） |
| PPNet | 隐层门控（也可挂在任意 backbone 的隐层上） | ✅ |

**L5 输出 / 校准**

| 名称 | 机制 | 测过？ |
|---|---|---|
| 每任务 tower + BCE（sigmoid） | click / valid_play / finish 三任务独立头 | ✅ |
| ESMM | CTCVR 全空间任务布局 + pCTR×pCVR 校准 | ❌ |
| 概率校准（isotonic 等） | 输出校准 | ❌ |

#### 5.10.3 组合矩阵（怎么拼）

**选法 = L1 门控 × L2 主干 × L3 序列 × L4 多任务 × L5 头**，每轴选一个即得整机：

| 组合 | 本仓库对应 | 状态 / valid_play AUC |
|---|---|---|
| 无 × LR | LR | ✅ 0.9411 |
| 无 × 纯MLP × 无 × shared | shared-bottom | ✅ 0.9396 |
| 无 × 纯MLP × 无 × MMoE | `mmoe` | ✅ 0.9405 |
| 无 × 纯MLP × 无 × PLE | `ple` | ✅ 0.9423 |
| **SENet × 纯MLP × 无 × MMoE** | `senet` | ✅ 0.9413 |
| **EPNet × 纯MLP × 无 × MMoE** | `epnet` | ✅ 0.9405 |
| **PPNet × 纯MLP × 无 × MMoE** | `ppnet` | ✅ 0.9403 |
| EPNet+PPNet × 纯MLP × 无 × MMoE | `pepnet` | ✅ 0.9410 |
| 无 × W&D / DeepFM / DCN × 无 × shared | `widedeep` / `deepfm` / `dcn` | ✅ 0.9437 / 0.9424 / 0.9436 |
| 无 × 纯MLP × DIN / HSTU × shared | `din` / `hstu` | ✅ 0.9387 / 0.9450 |
| **无 × DCN × HSTU × PLE** | `combo` | ✅ 0.9460（最高） |
| SENet × DCN × 无 × shared | `dcn --se` | ⏳ 本轮并行脚本 |
| SENet × HSTU × 无 × shared | `hstu --se` | ⏳ 本轮并行脚本 |
| SENet × DeepFM × 无 × shared | `deepfm --se`（≈FiBiNET 简化） | ⏳ 本轮并行脚本 |
| SENet × DCN × HSTU × PLE | `combo --se` | ⏳ 本轮并行脚本 |
| 任意 × 任意 × 任意 + PLE/MMoE/ESMM | 未测组合 | ❌ 未跑 |

未测但可拼：`xDeepFM/AutoInt/FiBiNET × 无 seq × MMoE`、`DCN-v2 × HSTU × PLE`、`DIEN/DSIN × DCN × PLE`、`ESMM` 任务布局叠加任意 backbone、`SENet/EPNet × (任意 L2) × (任意 L3) × (任意 L4)`。

#### 5.10.4 工业界真实组合（公开论文/工程口径，未审计）

| 来源 | 代表模型/论文 | 工业组合（公开口径） | 本仓库 |
|---|---|---|---|
| Google Play | Wide&Deep (2016) | wide 记忆（线性+cross）+ deep MLP，embedding 共享 | `widedeep` ✅ |
| Google | DCN (2017) / DCN-v2 (2020) | cross + deep MLP；DCN-v2 低秩/全秩 cross，作者称已在大规模生产部署 | `dcn` ✅（原版）/ DCN-v2 ❌ |
| Huawei | DeepFM (2017) | FM（一阶+二阶，shared embedding）+ deep MLP | `deepfm` ✅ |
| Alibaba | xDeepFM (2018) | CIN + D-linear / deep（显式高阶） | ❌ |
| Alibaba 淘系 | DIN (2018) / DIEN (2018) / DSIN (2019) | backbone 输出 + 用户行为序列 target attention；DIEN 加 GRU 演化、DSIN 按 session | `din` ✅ / DIEN ❌ / DSIN ❌ |
| Alibaba 电商 | ESMM (2018) | 多任务 CTR/CVR + CTCVR 全空间校准（pCTCVR=pCTR·pCVR） | ❌ |
| YouTube | shared-bottom (2016) → MMoE (2018) | 多任务共享底 → 多专家 gate；序列特征 + 排序 | `shared_bottom` ✅ / `mmoe` ✅ |
| Tencent 广告 | PLE/CGC (2020) | shared/task expert 分开 + gate；可多层 progressive；作者称在腾讯广告上线 | `ple` ✅（单层） |
| Sina Weibo | FiBiNET (2019) | SENet（field-wise SE）+ bilinear 二阶 + DNN | `senet` ✅（SE 简化）/ `deepfm --se` ≈ |
| Kuaishou | PEPNet (2023) | EPNet（personal prior 门控 embedding）+ PPNet（门控隐层）+ DNN + 多任务 | `epnet` / `ppnet` / `pepnet` ✅ |
| Anthropic | HSTU (2024) | 序列 Transformer / 生成式转导主干，大规模推荐线上 | `hstu` ✅（轻量简化） |
| 学术/少见生产证据 | AutoInt、FinalMLP、NFM、AFM、DCN-v2(research) | 特征 self-attention / 双流 MLP / 二阶池化 | ❌ |

**工业常见「全家桶」**：`Wide&Deep/DeepFM backbone × SENet/FiBiNET 门控 × DIN/DIEN 序列 × MMoE/PLE 多任务 × ESMM 校准`。
我们已部分验证其中一部分：`combo = HSTU × DCN × PLE` 0.9460（三者中最高）；本轮用并行脚本补 `SENet 门控 × {DCN, HSTU, DeepFM(≈FiBiNET), combo}`。

#### 5.10.5 并行抠组

`train/seq_ranker.py` 加了正交开关 `--se`（在 pooled embedding 上叠 SENet 门，可与任意变体组合）；`scripts/run_ranker_parallel.sh` 并行起 4 个 job（`dcn --se`、`hstu --se`、`deepfm --se`、`combo --se`），每个 ~1.5 分钟并发，日志在 `models/ranker/logs/`。

#### 5.10.6 「组合爆炸」与「名字 = 组合」（SENet+EPNet 只是其中一对）

- **门控层内部本身可叠**：SENet（自门控）与 EPNet（personal 条件门控）读同一个 pooled 向量、条件不同，可**串联**——SENet→EPNet 即 `--variant epnet --se`（本轮已加进并行脚本 `kr-epnet-se-20261208`）；同理 `ppnet --se`（SENet+PPNet）、`pepnet --se`（SENet+EPNet+PPNet）；field 级 SE + bilinear 就是 FiBiNET。
- **理论台数爆炸**：L1(≥5) × L2(≥12) × L3(≥6) × L4(≥4) × L5(≥2) > 3000 种合法「整机」，多数组没有名字，也不需要逐个测。
- **很多论文名本身就是 2–3 个组件的组合**：

| 名字 | = 组合 |
|---|---|
| Wide&Deep | Wide(线性/人工 cross) + Deep MLP |
| DeepFM | FM(一阶+二阶) + Deep MLP + shared embedding（= W&D 的 wide 换成 FM） |
| DCN | Cross 2 层 + Deep MLP（并行、共享输入） |
| DCN-v2 | 低秩/全秩 Cross + Deep（+ mixture-of-low-rank） |
| xDeepFM | CIN（压缩交互网络 vector-wise）+ D/Deep |
| NFM / AFM | FM 二阶交互 → bi-interaction pooling / attention 加权 → MLP |
| FiBiNET | SENet(field-wise SE) + Bilinear 二阶 + DNN |
| AutoInt | 特征 field 上 multi-head self-attention + residual + FFN |
| FinalMLP | 双流 MLP + bilinear fusion |
| PEPNet | EPNet(embedding 门控) + PPNet(隐层门控) |
| ESMM | 多任务头 + CTCVR 全空间 loss / 校准 |
| DIN | target attention(history) + MLP / tower |
| BST | Transformer(含时间) + MLP |
| DLRM | Embedding + dot-product interaction + MLP（大厂通用 blueprint） |
| HSTU | 序列 Transformer / 生成式转导主干（框架，可接多任务） |

- **名字之间还有包含**：DeepFM ⊃ Wide&Deep（wide→FM）；FiBiNET ⊃ SENet ∧ FM；PEPNet ⊃ EPNet ∧ PPNet；DCN ⊃ W&D（wide→cross）；xDeepFM ⊃ DCN（近似）；DIN ⊂ DIEN/BST/HSTU。所以「别人有 SENet+EPNet」= 我们已有代码的 `epnet --se`，不需要新变体。
- **不枚举的判据**：模块作用在**不同张量/条件**上 → 可叠；**同层互斥** → 换 backbone。1–2 个门 + 1 个 backbone + 1 个序列 + 1 个多任务层已覆盖绝大多数工业配方，继续堆只是同族换皮。

**序列家族（DIN / HSTU 等）同样有它自己的组合谱系**（它们是 L3 的可选项，不是单一终点）：

| 名字 | = 组合 |
|---|---|
| 无序列 | 只用 pooled embedding |
| DIN | target attention（query=候选、k/v=历史、dot-product+softmax）+ MLP/多任务 |
| DIEN | DIN + GRU（按时间演化）+ attention |
| DSIN | session 切分 + session 内 Transformer/注意力 + session 间注意力/RNN + MLP |
| BST | Transformer（含时间/位置编码）+ MLP |
| SIM | 长序列两阶段：先按候选硬检索筛子序列 → 再做 DIN 式注意力（Alibaba） |
| ETA | 端到端长序列目标注意力（simhash 近似检索） |
| HSTU | 转导 Transformer（多层：relu² 注意力核 + 相对位置偏置 + FFN + 点乘门），生成式推荐（Anthropic） |
| 多行为/多序列 DIN | 不同行为类型各一路 DIN/DIEN 再 concat（工业常见，如多行为 DIN） |

序列相关的组合方式（都可与 L1/L2/L4 再乘）：
1. **同轴升级/替换**：DIN → DIEN（+GRU）→ DSIN（session）→ BST（+Transformer/时间）→ HSTU（通用转导 Transformer）；
2. **叠加门控**：`din --se`（SENet+DIN，本轮脚本）、`hstu --se`、`combo --se`（SENet+HSTU+DCN+PLE）；
3. **序列内部嵌套**：DSIN（session 内 + 间）、SIM/ETA（两段式先筛后注意力）——本质是「检索 × attention」；
4. **多序列并行**：多路 DIN/DIEN 后 concat（多行为）；
5. **接口位置**：序列输出与 pooled 拼接 → 主干（DIN/HSTU 现状），或拼进 cross（combo 的 DCN 输入 x0 = [pooled, seq_vec]）。

实测在案：DIN 0.9387（attention 近均匀，低于 LR）、HSTU 0.9450（单轴最高）、combo(HSTU+DCN+PLE) 0.9460；`din --se`/`hstu --se`/`combo --se` 已在本轮并行脚本（7 个 job）。未测序列选项：DIEN/DSIN/BST/SIM/ETA/多序列 DIN，以及 HSTU 多层/多头/relu² 注意力的完整版。




召回还可试 ItemCF/Swing/序列召回，粗排可试双塔分截断或小 LR——见 [v2.md §4](../version/v2.md)。  
LLM4Rec：当前通道是 **Embedding 近邻** 而非生成式解码；两类区别与选型见 [v2.md §5.5](../version/v2.md)。

细节阶段说明仍看 [run2.md](run2.md)；**本文件只强制「数据外链 KuaiRec」**。

---

## 6. MicroLens（可选辅集）

做什么：标题更多时，可做 embedding 对照；**主训练仍建议 KuaiRec**。

```bash
export MICRO_SRC="$PUBLIC_ROOT/microlens"
ls "$MICRO_SRC"
# 暂无现成 adapter 时，不要混进 KR_SEED；另开 data/experiments/microlens/
```

---

## 7. 清理与 git

做什么：保证大文件不进仓库。

```bash
# 已 ignore：data/experiments/ 、data/warehouse/ 、artifacts/*
# 不要执行：cp -R "$PUBLIC_ROOT" "$REC_DRAMA/data/"

git check-ignore -v data/experiments/kuairec/seed_like || true
git status --short | head
```

若 `data/experiments/` 仍被追踪，检查 `.gitignore` 是否含：

```gitignore
data/experiments/
```

---

## 8. 常见问题

做什么：KuaiRec 路径专属排障。

| 现象 | 处理 |
|------|------|
| source directory not found | 确认存在 `$PUBLIC_ROOT/kuairec/KuaiRec2/data`（勿用带空格的 `KuaiRec 2.0`） |
| smoke 用户不存在 | 不要用 `u0001`，从 `$KR_SEED/users.csv` 取 id |
| next_ep 全 0 / AUC 无意义 | 预期行为；评估时以 click/valid_play/finish 为主 |
| 磁盘暴涨 | 用 `--max-users`；experiments 可整目录删了重建 |
| 误提交大数据 | `git rm -r --cached data/experiments` 并确认 ignore |

---

## 9. 和其它 run 文档的关系

| 文件 | 用途 |
|------|------|
| [run1.md](run1.md) | 合成 seed 工程闭环 |
| [run2.md](run2.md) | v2 模型 Phase 通用手册 |
| **本文件 run2kr2.md** | **KuaiRec 外链数据 + LR 起步 + 后续 Phase 路径约定** |

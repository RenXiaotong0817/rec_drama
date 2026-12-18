# version2kr：面试用方法总结（KuaiRec + 全链路）

日期：2026-12-08  
用途：**面试口述稿**——讲清想过哪些方法、现状效果、升级预期、没涨是数据还是模型、还能试什么前沿。  
工程细节：[v1.md](v1.md) · 升级规划：[v2.md](v2.md) · KuaiRec 跑法：[../run/run2kr2.md](../run/run2kr2.md)

> 数字分两类：**实测**（本机跑过）与 **经验区间**（工业常见量级，面试要说「离线预期 / 需 AB 验证」，勿当已上线大盘）。

---

## 0. 30 秒开场

短剧信息流推荐：剧级召回 + 按进度展开下一集；标签 `click / valid_play / finish / next_ep`。  
链路：`召回 → 粗排 → 精排(多任务) → 决策融合 → 重排`。  
**Python 训 → artifact → Java 推**；失败回退规则，请求不挂。

当前算法偏「可训可发可回退」基线，不是 SOTA：召回规则+哈希向量，精排 hashed 多任务 LR；**v2 最小版已落地**：vector 路换成可训双塔、generative 路默认 char-ngram 标题向量（精排/决策未换）。  
用 KuaiRec 公开数据做严肃离线对照；合成 seed 只证明工程闭环。

---

## 1. 想过 / 对比过的方法全景

### 1.1 召回

| 方法 | 原理一句话 | 本项目态度 |
|------|------------|------------|
| 热门 / 题材 / 探索 | 统计与规则保底、冷启、降级 | **已上线**，必须留 |
| 规则 i2i（同题材迁移） | 序列末位剧 → 同题材邻居 | **已上线**；弱于真协同 |
| ItemCF / Swing | 共现相似度「看了又看」 | **可试**；稠密行为有效，冷启弱 |
| MF / BPR / ALS | 隐向量点积召回 | 小对照；工业优先双塔 |
| 题材哈希 + HNSW | 伪向量近邻 | **现状 vector 路**；语义弱 |
| **双塔 / DSSM** | user·item 点积 + ANN | **v2 优先**换 vector |
| 序列召回（SASRec 出候选） | 下一 item 生成式/打分截断 | 可与双塔并存一路 |
| 图召回（PinSage） | 共现/关系图传播 | 工程重，非优先 |
| 内容 embedding 近邻 | 标题/caption → 向量检索 | **generative 路实质**；换真句向量 |
| 生成式召回（TIGER 等） | 自回归生成 semantic ID | **仅离线探索**；勿同步进请求 |

短剧常见组合：`热门 + 题材 + 双塔(ANN) + I2I/Swing + 内容 embedding`。

### 1.2 粗排

| 方法 | 态度 |
|------|------|
| 规则合并去重 + 截断 | **现状**；候选不多时够用 |
| 双塔分再截断 | 召回上千后再上 |
| 浅 LR / 小 MLP / 蒸馏小学生 | 精排稳后再做 |

不上大 MMoE 做粗排（性价比差）。

### 1.3 精排 / 多任务

| 方法 | 原理要点 | 态度 |
|------|----------|------|
| P0 显式规则四任务分 | 可解释兜底 | 模型失败回退 |
| **Hashed 多任务 LR** | FNV hash → 线性头 ×4 | **现状默认** |
| FM / DeepFM / DCN | 二阶或深度交叉 | 表达力第一步升级 |
| DIN / DIEN | target attention 短期兴趣 | 序列强时上 |
| Shared Bottom → **MMoE** → PLE | 多任务共享/门控/渐进分离 | 数据够再上；冲突再 PLE |
| ESMM 级联 | 点→转联合建模 | 有严格漏斗再上 |
| SASRec 头（偏 next_ep） | 因果自注意力 | 真剧集追更时有价值 |

### 1.4 决策 / 重排 / LLM4Rec

| 层 | 想过的方法 | 现状 |
|----|------------|------|
| 决策融合 | 固定 `rank_fusion`；线性 decision；小 MLP；bandit | 线性 decision 可选 |
| 重排 | 题材上限、新剧配额、同剧一条；MMR | **规则为主** |
| LLM4Rec | Embedding 编码器 vs 生成式解码；BGE/E5；RQ-VAE semantic ID；TIGER/P5/OneRec；LLM listwise rerank | **Embedding 近邻插件**（默认 local_hash），非自回归生成 |

原理对照见 [v2.md §5.5](v2.md)。

---

## 2. 当前方法：效果（实测）与问题

### 2.1 线上默认（合成 seed / demo 契约）

| 阶段 | 实现 | 问题 |
|------|------|------|
| 召回 | v1：规则 + 题材哈希向量 + 标题哈希 generative；**v2 最小版**：vector=双塔、generative=char-ngram 标题向量 | v2 仅 seed 冒烟；真句向量/真数据未上 |
| 粗排 | 规则截断 | 无打分模型 |
| 精排 | hashed 多任务 LR（失败→P0 规则） | 无显式交叉、无可学习 embedding、序列只用截断 ID |
| 决策 | 线性融合或实验权重 | 无上下文/slate |
| 重排 | 规则 | 无学习多样性 |

**合成 seed 精排门禁（实测，`baseline-20261203`，test）**

| 任务 | AUC | 门禁 | 结论 |
|------|-----|------|------|
| click | **0.539** | ≥0.55 | **未过** |
| valid_play | 0.555 | ≥0.55 | 擦边过 |
| finish | 0.586 | ≥0.52 | 过 |
| next_ep | 0.630 | ≥0.50 | 过（有正样本） |

解读：**工程能跑，但小合成数据上 click 排序很弱**——样本少、特征可分性差，不是「模型选错成 MMoE 就能立刻救」。

### 2.2 公开数据 MovieLens（实测对照）

| 任务 | AUC | GAUC |
|------|-----|------|
| click | 0.742 | 0.750 |
| valid_play | 0.773 | 0.748 |
| finish | 0.944 | 0.914 |
| next_ep | — | 无正样本，跳过 |

同套 hashed LR，换真实交互后 click 从 ~0.54 拉到 ~0.74 → **主因是数据可学性，不是换深度结构**。

### 2.3 KuaiRec small（实测，本仓实验）

设定：`max-users=500`，`exposures≈1.49M`，`feature_dim=8192`，3 epoch hashed 多任务 LR。  
产物：`data/experiments/kuairec/metrics/kr-lr-20261203.json`（gitignore）。

**test split**

| 任务 | AUC | GAUC | LogLoss | 正样本 |
|------|-----|------|---------|--------|
| click | **0.9995** | 0.9995 | 0.0065 | 74k |
| valid_play | **0.943** | 0.924 | 0.393 | 46k |
| finish | **0.955** | 0.955 | 0.188 | 28k |
| next_ep | — | — | — | **0（标签恒 0）** |

门禁：click/valid_play/finish **passed**；next_ep **skipped**。

#### 关键结论（面试必讲）

1. **Click AUC≈1 不是模型强，是评估太容易**  
   - 负样本=随机未见视频；正样本=真实交互。  
   - 热度、历史、item 统计把「看没看过」几乎线性分开。  
   - 面试话术：*「超高 AUC 先查负采样与泄漏，再谈换模型。」*

2. **valid_play / finish ~0.94–0.95 更有信息量**  
   - 在「已交互/曝光」上区分消费深度，仍偏高，但比 click 可用来做相对对照。

3. **next_ep 在 KuaiRec 上无意义**  
   - 一视频映射一伪剧单集；不能拿来吹追更模型。追更必须业务日志或真剧集数据。

4. **画像弱、伪剧集**  
   - gender/age 多 unknown；序列像短视频浏览，不是追更进度。  
   - 升级 DIN/SASRec 对 next_ep **在此数据上不会 magically 涨**——是**数据问题**。

### 2.4 现状问题归类

| 问题 | 更像数据？模型？工程？ | 说明 |
|------|------------------------|------|
| seed 上 click 不过门禁 | **数据**为主 | 量小、合成可分性差 |
| KuaiRec click AUC≈1 | **评估/负采样（数据协议）** | 随机负例过易；非 SOTA 证据 |
| vector 语义差 | **模型+特征** | 哈希题材 ≠ 双塔/内容向量 |
| generative 冷启弱 | **模型（表示）** | local_hash 无语义；caption 未用真句向量 |
| 无深层交叉/序列 | **模型** | LR 表达力上限 |
| next_ep 公开集废 | **数据** | 标签缺失，换模型无效 |
| 特征日切 PIT ≠ 曝光时刻 | **工程/数据时序** | 泄漏或过旧都会伤线上 |
| 离线涨线上不涨 | 常混合 | 候选分布、位置偏、延迟、校准 |

### 2.5 v2 召回最小版（2026-12-18 实测：seed + KuaiRec）

**(a) seed（60 剧 / 157 用户，冒烟）**

| 项 | 实测 | 解读 |
|----|------|------|
| vector 路 | 双塔 dim=32 / 3 epoch，Recall@10 **0.178**、Recall@50 **0.873** | 对照：题材过滤+热门 0.242 / 0.866；纯热门 0.248 / 0.860 → @10 输、@50 微赢 |
| generative 路 | 默认 `local_char_ngram`，不再 `local_hash` | 仍不是真句向量；API / sentence-transformers 开关已接 |
| 在线 | artifact `v2-20261203`：`vector_source=two_tower`；u0001 `vector=32`、`generative=4` | 用户向量优先 → 历史剧均值 → 仅 dim=9 回退题材空间 |

**(b) KuaiRec small（800 用户 / 10,729 伪剧 / test 798 用户，真实公开交互）**

| 方案 | Recall@10 | Recall@50 |
|------|-----------|-----------|
| **双塔 softmax / 10ep / lr3e-3 / b256** | **0.231** | **0.624** |
| 双塔 softmax / 20ep（饱和） | 0.238 | 0.604 |
| 双塔 BPR / 5ep | 0.129 | 0.516 |
| 双塔 softmax / 3ep / lr1e-3（默认冒烟） | 0.135 | 0.431 |
| 题材过滤 + 训练集热门排序 | 0.033 | 0.252 |
| 纯热门（train 正样本频次） | 0.041 | 0.209 |
| 纯随机下限 | ≈0.001 | ≈0.005 |

关键结论：

1. 真实数据上双塔**明显赢规则基线**：相对纯热门 @10 +19pt、@50 +42pt。
2. 默认 `3 epoch / lr 1e-3` 在 33 万正样本上**欠拟合**；调到 `10 epoch / lr 3e-3` 后 @10 从 0.135 → 0.231。
3. batch 拉大到 1024 反而掉点（0.103/0.286）：步数少 3/4，in-batch 负例数不是瓶颈。
4. BPR（pairwise+采样负例）@50 更稳、@10 略低；小数据下 softmax 更均衡。
5. **基线口径**要写清：KuaiRec 的 `declared_genres` 全部用户只有 3 个类目（且相同），题材基线本质是「三品类热门榜」，无法个性化；早期把 `heat_prior` 混进余弦会让基线退化成「按 id 取前 K」（0.000），已修。

一句话：*「seed 只能证明链路；KuaiRec 上双塔 vs 热门/题材基线 Recall@10 0.231 vs 0.041/0.033，方向成立，但仍是单路离线指标，没做线上 AB。」*

artifact 留档：`data/experiments/kuairec/artifacts/`（`current=kr-tower-sm10-20261208`，168 项契约通过；gitignore，不入库）。

### 2.6 Phase C：MMoE 精排离线实测（2026-12-18，KuaiRec）

同口径（hashed 8192 维特征、stride 4 ≈ 42 万训练行 / 9 万测试行），test AUC / GAUC：

| 模型 | click | valid_play | finish |
|------|-------|-----------|--------|
| hashed 线性 LR（2ep） | 0.99947 / 0.99947 | **0.9411** / 0.9225 | 0.9581 / 0.9557 |
| shared-bottom（embed 32，6ep） | 0.99944 / 0.99943 | 0.9396 / **0.9251** | 0.9599 / **0.9560** |
| MMoE 4 专家（embed 16，3ep） | 0.99934 / 0.99936 | 0.9331 / 0.9250 | 0.9591 / 0.9559 |
| MMoE 8 专家（embed 32，6ep） | 0.99945 / 0.99944 | 0.9405 / 0.9247 | **0.9599** / 0.9555 |

gate 使用率（test 均值，8 专家）：click 两个专家吃掉 91%、finish 单专家 0.76、只有 valid_play 分布健康。

结论（面试可直接用）：

1. **click 饱和**（0.999+，负采样太易）→ 任何深度结构都无空间；换难负例/曝光日志评估比换模型更优先。
2. 深度只在 **GAUC +0.002～0.003**（个体内排序微改善），全局 AUC 线性最好；`finish` +0.002 AUC。
3. **MMoE ≈ shared-bottom（差 <0.001）**：42 万行 / 800 用户规模下 gate 塌缩，多专家退化成单专家——小数据上「更复杂的融合」不是收益来源。
4. 因此**不上线**：在线保持 `linear_multitask_v1`；MMoE 权重已导出（`models/kr-mmoe8-*.json`），接纯 Java 前向是「可观测性/结构实验」，不当作涨分项。

命令与细节见 [run2kr2.md §5.5](../run/run2kr2.md)；入口 `make mmoe`（seed 冒烟）+ `train/mmoe.py`。

### 2.7 Phase C 续表：10 变体含 Wide&Deep / DeepFM / DCN / combo（2026-12-18，KuaiRec）

同口径（hashed 8192，stride 4），test AUC / GAUC：

| 模型 | click | valid_play | finish |
|------|-------|-----------|--------|
| hashed LR | 0.99947 / 0.99947 | 0.9411 / 0.9225 | 0.9581 / 0.9557 |
| shared-bottom | 0.99944 / 0.99943 | 0.9396 / 0.9251 | 0.9599 / 0.9560 |
| MMoE 8 | 0.99945 / 0.99944 | 0.9405 / 0.9247 | 0.9599 / 0.9555 |
| PLE（CGC 1 层） | 0.9994 / 0.9994 | 0.9423 / 0.9231 | 0.9600 / 0.9560 |
| SENet + MMoE4 | 0.9995 / 0.9994 | 0.9413 / 0.9241 | 0.9599 / 0.9559 |
| DIN（无权重 emb） | 0.9994 / 0.9994 | 0.9387 / 0.9253 | 0.9597 / 0.9555 |
| HSTU 风格 seq Transformer | 0.9994 / 0.9994 | 0.9450 / 0.9239 | 0.9600 / 0.9563 |
| Wide&Deep | 0.9994 / 0.9994 | 0.9437 / 0.9235 | 0.9574 / 0.9553 |
| DeepFM | 0.9994 / 0.9994 | 0.9424 / 0.9231 | 0.9571 / 0.9549 |
| DCN（原版 cross 2 层） | 0.9994 / 0.9994 | 0.9436 / 0.9236 | 0.9599 / 0.9556 |
| **combo（HSTU 序列 + DCN cross + PLE）** | **0.9995 / 0.9995** | **0.9460 / 0.9224** | **0.9604 / 0.9566** |
| EPNet（personal 门控 embedding + MMoE4） | 0.9995 / 0.9994 | 0.9405 / 0.9247 | 0.9599 / 0.9555 |
| PPNet（personal 门控隐层 + MMoE4） | 0.9994 / 0.9994 | 0.9403 / 0.9249 | 0.9599 / 0.9553 |
| PEPNet（EPNet + PPNet） | 0.9994 / 0.9994 | 0.9410 / 0.9241 | 0.9600 / 0.9556 |

诊断（比数字更有信息量）：
- PLE gate：click 93% 走 task expert，finish 92% 走 shared → 「共享」没真共享；
- SENet `se_gate_mean=0.973` → 门控饱和≈恒等，特征重标定无空间；MMoE/SENet 单专家仍占 83–92%；
- DIN 注意力末位 0.0623 ≈ 均匀 1/16，近 4 条 0.25 ≈ uniform → 序列注意力没学到东西；
- Wide&Deep / DeepFM / DCN 与 MMoE/PLE 同水平（valid_play 0.9424–0.9437）；DeepFM `fm_term_std=96` 说明 FM 二阶项量级未受控；
- **combo 是唯一三任务 AUC 都不低于 LR 的**（valid_play 0.9460 最高 +0.0049、finish 0.9604 最高 +0.0023、click 0.9995 并列最高），但 valid_play GAUC 0.9224 ≈ LR 0.9225，用户内无增益；gate [0.30,0.70]/[0.0,1.0]/[1.0,0.0]。

结论：**仍不上线任何深度变体**，在线保持 hashed LR；combo 是唯一值得在「难负例/曝光协议」下复验的结构。入口 `train/seq_ranker.py`（`--variant shared_bottom|mmoe|ple|senet|din|hstu|widedeep|deepfm|dcn|combo`）。

**分层视角**（详见 `run2kr2.md §5.9`）：SENet 是门控组件、PLE 是多任务层、DIN/HSTU 是序列模块、Wide&Deep/DeepFM/DCN 是特征交互 backbone——不在同一层；工业精排是「backbone × 序列 × 门控 × 多任务」的组合，combo 即一次三层叠加验证。

**交叉关系（§5.9.1–§5.9.4 速览）**：存在两类交叉——①包含/特例：LR ⊂ W&D ⊂ DeepFM/DCN、NFM/FM/AFM 同族、FiBiNET ⊃ SENet ∧ FM、shared-bottom = MMoE(1 专家) = PLE(1 层只 shared)、DIN ⊂ DIEN/BST ⊂ 序列 Transformer 族、ESMM 是任务布局非结构；②正交轴：特征交互 × 序列 × 门控 × 多任务，我们 10 个变体只是 4 条轴的选项 + 1 个 combo 点。归因：valid_play AUC 上序列（HSTU）+0.0039 是主因、特征交互 +0.001~0.003 次要、多任务层 ≈0；combo 0.9460 ≈ 两者叠加。验证交叉的最小方案：combo 去 seq/cross/PLE 三组消融 + FiBiNET≈SENet+FM、DeepFM 换 cross≈DCN 的等价性校验；新模型每轴只加一个代表（CIN/AutoInt、DIEN/BST、FiBiNET、ESMM）。

**PEPNet 系列（EPNet / PPNet / PEPNet）**：归属「门控」轴（personal prior 条件门控 embedding / 隐层），非新 backbone。KuaiRec 实测（`train/seq_ranker.py --variant epnet|ppnet|pepnet`）三者落回同族：valid_play 0.9403–0.9410（LR 0.9411）、GAUC +0.0016~+0.0024，finish 0.9599–0.9600；EPNet 门饱和（`ep_gate_mean` 0.967/0.986，同 SENet 0.973），PPNet 逐层门 0.57–0.82 不饱和但 AUC 仍无增益 → 不加分、不上线。

**分层地图 / 工业组合 / 组合矩阵**（图 + L1–L5 清单 + 公开工业组合）见 `run2kr2.md §5.10`；本轮并行脚本 `scripts/run_ranker_parallel.sh` 测 `dcn/hstu/deepfm/combo + --se` 四个组合（`--se` 为新的正交开关）。**完整组合空间单独成文**：[docs/model_combinations.md](../model_combinations.md)（L1–L5 原子 + 11 种组合算子 + 全枚举 + 命名组合速查 + 测试策略）。

### 2.8 Phase E：BGE-small-zh 真句向量进 generative（2026-12-18，KuaiRec）

- 数据：KuaiRec caption 10,732 行，非空 9,376（87%），均长 39.2 字；空 caption 990 条 title 退化为 `UNKNOWN|<genre>`（非零向量但语义弱）。
- 模型：`BAAI/bge-small-zh-v1.5` 512 维（huggingface.co 超时，`hf-mirror.com` 可达 → 镜像下载 ~96MB 缓存）。
- 质量对照（80 query × top10）：BGE vs char-ngram 近邻重合度 0.11；同题材率 **0.381 vs 0.224**（+16pt）；query「聊父母/男孩子」→ BGE 返回父女视频聊天/父亲老年痴呆/小男孩害羞说好吃，char-ngram 返回盘龙古道/张国立八卦。
- 工程修复：`embed_via_sentence_transformers` 改为先 `local_files_only` 缓存、失败才下载（否则已缓存仍联网挂 15 分钟）；离线跑加 `HF_HUB_OFFLINE=1`。
- 上线：`kr-gen-bge-20261208`（`current`，seed 未动）；契约 168 项通过；`/health` model_version=kr-gen-bge-20261208 / hnsw；`recall_sizes={vector:32,popular:24,i2i:22,genre:28,generative:4,exploration:0}`，无降级。
- 边界：只验证「接入 + 出量 + 离线近邻更语义」，没有带标注的召回质量 A/B。

细节见 [run2kr2.md §5.6/§5.8](../run/run2kr2.md)。




---

## 3. 升级哪些方法、预期提升多少、不涨因为什么

> **经验区间**指相对「当前同数据、同评估协议」的离线相对变化；线上大盘必须 AB。  
> KuaiRec 上 click 已饱和 → **换 DeepFM/MMoE 看 click AUC 可能几乎不动**，要看 hard negative、GAUC 切片、Recall@K、校准。

### 3.1 优先升级表

| 升级 | 预期收益（经验） | 更可能涨的指标 | 不涨时先怀疑 |
|------|------------------|----------------|--------------|
| **评估协议：难负例 / 曝光日志 AUC / Recall@K** | 指标「下降但可信」；才能看见模型差 | 所有对照 | —（这是前提） |
| **真文本 embedding（BGE/E5）换 generative** | 冷启剧曝光/该路 Recall **+5%～20% 相对**（内容冷启切片） | 冷启、覆盖、新颖 | caption 噪声；query 仍用哈希导致空间不对齐 |
| **双塔替换 vector** | Recall@K **+10%～30% 相对** vs 题材哈希；大盘消费 **+1%～5% 相对**（有保底时） | 召回、长尾 | 负采样太易；item 侧无内容；索引未热更 |
| **ItemCF/Swing 增强 i2i** | 稠密用户上「相关推荐」体感明显；稀疏用户弱 | 该路贡献、同好消费 | 交互太稀；马太加剧需配额 |
| **DeepFM/DCN 替换 hashed LR** | 消费类 AUC **+0.5～2pt**（未饱和时）；seed 类弱数据更明显 | valid_play/finish | KuaiRec click 已饱和；特征仍泄漏 |
| **DIN 短期兴趣** | 会话强时排序 **+0.5～1.5pt AUC** 或 NDCG | 短兴趣、同会话 | 序列短/噪声；无 target item 特征 |
| **MMoE** | 分任务更稳；冲突时比 shared-bottom **少跷跷板**；总体 AUC 未必大涨 | 分任务 AUC、线上多目标 | 小数据过拟合；gate 塌缩 |
| **PLE** | 任务冲突明显时优于 MMoE（finish↑ 且 click 少掉） | 冲突场景 | 数据不够、专家过多 |
| **可学习决策融合** | 主业务指标（完播/有效播）**小幅↑**，点击不塌 | AB 主指标 | 只看离线加权分；无护栏 |
| **粗排双塔截断** | 精排耗时↓；同延迟下质量↑ | P99、进精排候选质量 | 候选本来就少 |
| **生成式 TIGER 类** | 离线新颖性/覆盖可能↑；线上延迟/无效 ID 风险高 | 有效 ID 率、探索 | 词表约束差；成本；**常不涨大盘** |

### 3.2 「没提升」归因口诀（面试高分）

```text
先问：评估协议是否变难？指标是否饱和？
  ├─ click≈1 或门禁乱跳 → 先修数据/负采样/泄漏（数据问题）
  ├─ 标签缺失（next_ep=0）→ 换再深的模型也无效（数据问题）
  ├─ 召回候选几乎不变 → 精排再强也吃不满（漏斗/召回问题）
  ├─ 离线涨、线上平 → 分布偏移、位置偏、延迟、校准（工程+样本）
  └─ 同协议下深度模型仍平 → 特征已线性可分或过拟合（模型/正则/容量）
```

### 3.3 结合本项目的诚实排序

1. **先修评估与 KuaiRec 负采样难度**（否则无法证明任何升级）。  
2. **双塔 + 真 caption embedding**（召回与冷启，性价比最高）。  
3. **DeepFM/DIN → MMoE**（精排表达力；用 valid_play/finish 与切片，不盯饱和 click）。  
4. **决策/粗排**（精排稳后）。  
5. **生成式 LLM4Rec**（最后；故事好讲，线上收益最不确定）。

---

## 4. 当前还能尝试的前沿方向

按「值得讲 / 值得做 / 别吹已上线」分。

| 方向 | 要点 | 建议落地 |
|------|------|----------|
| **检索增强 + 句向量**（BGE/E5/多语言） | LLM 当编码器非生成器 | generative 路离线批推 |
| **Semantic ID + RQ-VAE** | 连续向量→层级 code，接生成或检索 | 离线对照；再谈生成 |
| **TIGER / 生成式检索** | 自回归生成 ID；需约束解码 | 插件 + 无效 ID 率门禁 |
| **HSTU / OneRec 思路** | 大规模生成式推荐架构 | 论文级；本仓先小流量离线 |
| **PLE + 因果/去偏** | 多任务冲突 + 位置/选择偏差 | 有真实曝光日志再上 |
| **ESMM / 全程漏斗建模** | 点→转联合 | 标签级联清晰时 |
| **SIM / 长序列检索** | 超长历史先检索再 attention | 序列很长才有必要 |
| **多模态（封面+标题）** | 冷启内容 | 有封面特征时 |
| **LLM listwise rerank** | 小候选重排 | 严格超时；不进主精排 |
| **偏好对齐（DPO）蒸馏小生成器** | 大模型教小模型 | 想上生成式时的务实路径 |
| **约束优化 / 带约束的学习重排** | 多样性与生态 | 规则重排之上的进阶 |

面试收尾句：

> 前沿我跟生成式和 semantic ID，但上线路径是 **先 embedding 检索与双塔，再多任务序列精排**；生成式只做离线插件。收益用分层指标和 AB 说话，不用论文数字代替线上。

---

## 5. 口述结构（2 分钟版）

1. **业务**：多目标防标题党；剧+集；next_ep=追更。  
2. **现状**：六路召回 + hashed 多任务 LR + 线性决策 + 规则重排；Python→Java artifact。**v2 已落最小版**：vector=双塔、generative=char-ngram 标题向量。  
3. **数据对照**：seed click 弱；MovieLens ~0.74；KuaiRec click≈1 暴露**随机负采样过易**，消费头 ~0.94 可作相对基线；next_ep 公开集不可用。  
4. **问题归因**：能分清数据协议问题 vs 模型容量问题。  
5. **升级**：评估变难 → 双塔 + 真 embedding → DeepFM/DIN/MMoE → 决策；生成式最后。  
6. **边界**：不把 local_hash 说成 BERT，不把 HNSW 说成集群 Faiss，不编造大盘涨幅。

---

## 6. 数字速查（粘贴用）

| 数据 | 模型 | click AUC | valid_play | finish | next_ep | 备注 |
|------|------|-----------|------------|--------|---------|------|
| 合成 seed | hashed LR | 0.539 | 0.555 | 0.586 | 0.630 | click 门禁失败 |
| MovieLens | hashed LR | 0.742 | 0.773 | 0.944 | N/A | 门禁过 |
| KuaiRec-500u | hashed LR | 0.9995 | 0.943 | 0.955 | N/A | click 过易，勿吹 |
| seed 召回对照 | 双塔 vs 题材 one-hot | — | — | — | — | Recall@10 0.178 vs 0.229；Recall@50 0.873 vs 0.841（test，157 用户，冒烟级） |

复现：

```bash
# 指标已写在（本地，不进 git）
# data/experiments/kuairec/metrics/kr-lr-20261203.json
# 手册：docs/run/run2kr2.md
```

---

## 7. 版本记录

| 版本 | 日期 | 摘要 |
|------|------|------|
| version2kr | 2026-12-08 | 面试稿：方法全景、实测效果、升级预期与归因、前沿候选 |
| version2kr | 2026-12-18 | 补 v2 召回最小版实测（双塔/char-ngram/generative，seed 冒烟级） |

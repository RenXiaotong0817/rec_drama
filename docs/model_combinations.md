# 精排模型「组合空间」全集（Combination Space）

> 用途：把之前讨论过的所有精排模型 / 模块 / 组合方式集中在这一份文档里；其他文档（`run/run2kr2.md §5.6/§5.9/§5.10`、`version/version2kr.md §2.7`、`version/v2.md`、`../train/README.md`）引用本文。
> 口径：KuaiRec（stride 4）/ seed，本仓库 `train/seq_ranker.py`（`--variant` + `--se`）。数字见 `run/run2kr2.md §5.6`。

---

## 导读：模型分类讲解 & 为什么能组合（先读这节）

下面这堆名字看起来像 20 多个互相竞争的「模型」，其实大多不是同一层的同类物。把它们摆到同一条流水线上，就明白为什么能组合：

```
原料（embedding/特征） → 预处理/门控 → 主锅(特征交互 backbone) ∥ 副锅(序列) → 合锅 → 分装(多任务) → 装盘(校准)
                                  L1 门控            L2 交互           L3 序列        L4 多任务      L5 输出
```

### ① 先纠正直觉：清单里是「不同岗位」，不是一个赛道

- **特征交互 backbone**（LR/FM/Wide&Deep/DeepFM/DCN/…）：解决「**不同特征怎么组合才有效**」（用户×物品×场景的交叉效应，人工 cross 爆炸）；
- **序列模块**（DIN/DIEN/BST/HSTU/…）：解决「**用户历史这条序列怎么读、按什么聚合**」；
- **门控 / 特征重标定**（SENet/EPNet/PPNet/FiBiNET-SE）：解决「**哪些维度该放大？按谁放大？**」；
- **多任务融合**（shared-bottom/MMoE/PLE）：解决「**多个目标（click/valid_play/finish）怎么共享参数**」；
- **输出 / 校准**（tower+BCE/ESMM/isotonic）：解决「**输出概率怎么对齐真实校准**」。

一个模型 = 在这条线上选零件拼出来的机器；**论文里很多“模型名”就是把 2–3 个零件拼起来再起名**（§6 速查）。

### ② 五类模型逐个讲（为什么存在、各自解决什么）

#### L2 特征交互（backbone）——「特征怎么乘/怎么组」

| 模型 | 动机 & 一句话直觉 |
|---|---|
| 线性 LR / 纯 MLP | 基线：LR 只看单特征的加权和（无交互，抗过拟合但学不到“2 个特征同时出现才有效”）；MLP 能隐式学交互但要靠深网硬拟合、数据少时难训 |
| FM | 用隐向量内积 `⟨vᵢ,vⱼ⟩` 参数化**所有二阶交互**：稀疏场景下也能学（每个特征只需要自己的向量）；= 二阶交叉矩阵的低秩分解 |
| NFM / AFM | 在 FM 二阶交互上再“加工”：NFM 先 bi-interaction pooling 再进 MLP（给二阶交互加非线性）；AFM 给每条交互加 attention 权重（可解释地挑重要交叉） |
| Wide&Deep | 工业界的第一个范式：**Wide（线性/人工 cross，负责记忆）∥ Deep（MLP，负责泛化）** 并行相加 → “见过组合”与“没见过的相似组合”都要 |
| DeepFM | 把 Wide&Deep 的 Wide 部分换成 FM → **一阶 + 二阶显式交互 ∥ Deep**，且共享 embedding、端到端不用人工 cross |
| DCN / DCN-v2 | 用**显式 cross 层**逐维做 `x_{l+1}=x₀⊙(wᵀx_l)+x_l` 建模有界阶数的交互（层数 = 阶数），并行 deep；DCN-v2 用低秩/全秩矩阵让 cross 更强更省 |
| xDeepFM (CIN) | 在 **vector-wise** 级别做外层积（CIN）再压缩：显式学高阶交互，能力覆盖（≈ 一般化）DCN |
| AutoInt | 把每个 field 当 token 做 multi-head self-attention：**特征上的 Transformer**，交互权重可解释 |
| FinalMLP | 最简“两路 MLP + bilinear 融合”：不写显式交互，用双流网络学 |
| FiBiNET | **SENet(field 级 SE) + Bilinear（FM 的矩阵一般化）** + DNN：强调“先重标定特征再交互” |
| DLRM | 大厂通用 blueprint：embedding 表 + 点积交互 + MLP |

→ 同轴互斥：一次只能选一个主锅；不能把 Wide&Deep 和 DeepFM 相加当作“两个模型叠加”（那只是重新定义低阶分支）。

#### L3 序列建模——「用户历史这条序列怎么读」

| 模型 | 动机 & 一句话直觉 |
|---|---|
| 无序列 | 只用 pooled embedding（均值池化历史会抹平“当前对哪个历史最感兴趣”） |
| DIN | 拿**当前候选当 query**、历史行为当 key/value 做 target attention：按候选自适应地加权历史（“看历史里哪些跟这个候选最相关”） |
| DIEN | DIN + GRU：兴趣会随时间**演化**，不只是当前相关 |
| DSIN | 按 session 切分，先 session 内建模兴趣，再建模 session 间兴趣（**嵌套**） |
| BST | Transformer（带时间/位置编码）读行为序列 |
| HSTU | 更通用/更强的转导 Transformer：多层、relu² 注意力核、相对位置偏置、FFN、点乘门；为**生成式推荐/大规模**设计（也可当编码器给序列向量） |
| SIM / ETA | 长序列（成千上万行为）两段式：先按候选**检索**筛出几百条子序列 → 再做 DIN 式 attention |
| 多行为/多序列 DIN | 点击、播放、搜索……各一路 DIN/DIEN 再 concat |

→ 与主锅是**并行的副锅**：序列向量与 pooled 向量 concat 后喂 backbone 或进 cross（combo 就是 seq 进 DCN 的 x0）；不替换主锅。

#### L1 门控 / 特征重标定——「哪些维度、按谁放大」

| 模块 | 动机 & 一句话直觉 |
|---|---|
| SENet (vector) | 给 pooled 向量每维算一个软门 `x⊙σ(W₂ReLU(W₁x))`：网络自己学“哪些 channel 重要”（本质是通道注意力） |
| SENet-field / FiBiNET-SE | 每个 field 单独一个门，更细粒度 |
| EPNet | 门不再只由自身向量决定，而是**用 personal prior（user_id / 人群 / 场景画像）** 产出 → 按“对谁”个性化地缩放 embedding |
| PPNet | 同一思路作用在 DNN 每层的每个隐单元：`h⊙σ(gate(personal))` —— 把**参数**个性化 |
| gated embedding / GLU | `a ⊙ σ(b)` 通用门控 |
| attention 加权（AFM/DIN） | 也是“数据依赖的软加权”，只不过权重来自交互对/历史位置 |

→ 全是“输入 [B,D] → 输出 [B,D] 的逐维乘”，**接口与任何 backbone 的任意向量层兼容**，所以可叠到任意模型上；条件不同的门可以串联（SENet→EPNet→PPNet）。

#### L4 多任务融合——「多个目标怎么共享」

| 模块 | 动机 & 一句话直觉 |
|---|---|
| 单任务塔 | 各任务独立 MLP 头，无共享：数据多时最稳，数据少时过拟合 |
| shared-bottom | 一个底 MLP 全任务共用 → 简单，但任务冲突（跷跷板） |
| MMoE | 多专家 + 每任务一个 softmax gate 加权专家：**软共享、任务自适应**（任务可以偏好不同专家） |
| PLE / CGC | 显式拆成 shared expert 与 task expert，gate 混合：减少冲突，可多层 progressive（越深越专） |
| PPNet | （个人化，不解决任务冲突）见 L1 |

→ 接在 backbone 输出 `[B,H]` 上：先融合多任务专家表示、再各任务塔；与 backbone、序列、门控正交。

#### L5 输出 / 校准（含 ESMM）

- **各任务 tower + BCE/sigmoid**：默认输出方式；
- **ESMM**：不是 backbone 也不是多任务结构，是**任务布局/损失与校准**——同时建模 pCTR、pCVR，用 `pCTCVR=pCTR×pCVR` 在曝光空间训练、借 CTR 数据补稀疏的 CVR（电商转化标准做法）；
- **isotonic/platt 校准**：只改概率刻度不改排序。

### ③ 为什么它们可以组合（三条充分理由）

1. **接口统一**：几乎所有零件吃/产 `[B,D]` 浮点向量（序列是 `[B,L,D]`，最后压成 `[B,D]`），任务塔再出一个标量；换 embedding 表/门/专家/塔不改上下游接口。
2. **作用对象不同（轴正交）**：
   - backbone 改「特征之间怎么乘」；
   - 序列模块改「多出来的时间维怎么读」；
   - 门控改「每维乘什么条件权重」；
   - 多任务改「表示分给几个任务」；
   - 校准改「概率怎么映射」。
   位置不同 → 可以叠；同一位置的不同选项 → 互相替换。
3. **名字本来就是拼出来的**：Wide&Deep = Wide∥Deep；DeepFM = FM∥Deep；DCN = Cross∥Deep；xDeepFM = CIN∥Deep；FiBiNET = SENet+Bilinear+MLP；PEPNet = EPNet+PPNet；ESMM = 多任务+校准；DIEN = DIN+GRU；HSTU 本身是层堆叠。能理解这些名字 → 就能理解“组合”是同一动作的延伸。

### ④ 两个例子：怎么读一台组合机

- `SENet+EPNet` 组合 = `x = pooled` → `x ← x ⊙ σ(MLP_self(x))`（SENet）→ `x ← x ⊙ σ(MLP_personal(personal))`（EPNet）→ 再进任意 backbone。两个门读同一个 `[B,D]`，条件不同，串联即可（我们 `--variant epnet --se`）。
- `combo` = （无 L1）→ 输入 `x₀=[mean-pool(hashed Emb), HSTU(候选+历史序列)]` → DCN cross 2 层 `x_{l+1}=x₀⊙(w_lᵀx_l)+x_l` ∪ deep MLP → 拼接 → PLE（1 shared + 每任务 1 task expert，softmax gate 混合）→ 各任务 tower → BCE → 3 个概率。等价于「序列副锅 + DCN 主锅 + PLE 分装」三层叠加，就是 `run2kr2.md §5.6` 里 0.9460 的那台。

### ⑤ 什么时候“不能/不宜”乱拼（边界）

- **同轴互斥**（Wide&Deep 与 DeepFM 拼只是重定义一个 backbone）；
- **门控饱和即退化**：若 gate ≈ 1（本批 `se_gate_mean≈0.973`），SENet 叠任何模型 ≈ 没加；
- **条件/接口缺失**：DIN 需历史序列、EPNet/PPNet 需 personal prior、HSTU 需足够长序列；数据没有这些字段就拼不上；
- **必须端到端**：组合件共享 embedding、一起训练才有意义，不能“离线拼特征”；
- **成本约束**：叠加让参数 ×3~10、延迟升；本批 combo 参数 546k vs LR 8k，换来的仅是 0.4–0.5pt AUC 且 GAUC 没涨。

### ⑥ 这本 sheet 的用法

1) 先按**要解决的问题**选族（交互 / 序列 / 门控 / 多任务 / 校准）；2) 每族挑一个代表；3) 按 §2 的算子拼起来就是一台整机；4) 查 §4 全枚举、§5 已测映射、§6 命名速查、§8 测试策略，判断“哪些已做、哪些等价于已做、哪些值得跑”。
下文 §0 记号为契约，§1 原子清单、§2 组合算子、§3 合法性/退化、§4 全枚举、§5 CLI 映射、§6 命名速查、§7 工业组合、§8 测试策略、§9 引用。

---

## 0. 记号（notation）

| 记号 | 含义 |
|---|---|
| `A \| B` | 同轴互斥替换（选一个） |
| `A → B` | 跨层串行（A 的输出作为 B 的输入） |
| `A ∥ B` | 并行分支，融合方式另注（concat / add / bilinear / weighted sum） |
| `A ⊙ B` | 条件门控（B 生成权重乘到 A 上） |
| `A[B]` | B 作为 A 的分支 / 输入注入 |
| `⊗` | 逐元素乘；`⊕` 逐元素加；`⟂` concat |

---

## 1. 原子清单（5 层）

### L1 特征处理 / 门控层（模块，不是完整模型）

| 原子 | 作用对象 | 一句话 | 已测? |
|---|---|---|---|
| 无 | — | 不做门控 | ✅ |
| SENet-vec | pooled embedding 整向量 | `x ⊙ σ(W₂ReLU(W₁x))` 自门控 | ✅（`--se` / `senet`） |
| SENet-field | 每个 field 的 embedding | FiBiNET 的 SE，逐 field 门 | ❌ |
| EPNet | pooled embedding（条件=personal prior） | personal prior 条件门控 embedding | ✅（`epnet`） |
| PPNet | DNN 每个隐层单元（条件=personal prior） | 参数个性化隐层门控 | ✅（`ppnet`） |
| gated embedding (GLU) | embedding | `a ⊙ σ(b)` 门控线性单元 | ❌ |
| 手工特征 cross | 输入特征 | 人工交叉列 | ❌（直接用 hashed） |
| SENet-on-seq | 序列向量 | 门控序列分支输出 | ❌（`--se` 目前只作用于 pooled） |

### L2 特征交互 / 主干（完整模型或 backbone）

| 原子 | 低阶/显式交互 | 深度部分 | 已测? |
|---|---|---|---|
| LR | 一阶线性 | 无 | ✅ |
| MLP（纯） | 无 | 2 层 MLP | ✅（各变体主干） |
| FM | 一阶 + 二阶隐向量点积 | 无 | ❌（组件） |
| NFM | FM 二阶 → bi-interaction pool | MLP | ❌ |
| AFM | FM 二阶 + attention 权重 | MLP | ❌ |
| Wide&Deep | wide 线性（或人工 cross） | MLP | ✅ |
| DeepFM | FM 一阶+二阶（共享 embedding） | MLP | ✅ |
| DCN | cross 2 层 | MLP | ✅ |
| DCN-v2 | 低秩/全秩 cross | MLP | ❌ |
| xDeepFM | CIN（vector-wise outer product） | MLP | ❌ |
| AutoInt | 特征 field 上 multi-head self-attention（+residual/FFN） | MLP | ❌ |
| FinalMLP | 无显式交互 | 双流 MLP + bilinear 融合 | ❌ |
| FiBiNET | SENet-field + bilinear 二阶 | MLP | ❌（`deepfm --se` 近似） |
| DLRM | 点积特征交互 | MLP | ❌ |

### L3 序列建模（模块，可与 L2 并行 / 可独立成主干）

| 原子 | 机制 | 已测? |
|---|---|---|
| 无 | 不用序列 | ✅ |
| DIN | target attention（query=候选，k/v=历史，dot-product+softmax） | ✅ |
| DIEN | DIN + GRU 兴趣演化 | ❌ |
| DSIN | session 切分 + session 内注意力 + session 间聚合 | ❌ |
| BST | Transformer（含时间/位置编码） | ❌ |
| HSTU | 转导 Transformer（多层、relu² 核、相对位置偏置、FFN、点乘门），生成式推荐 | ✅（轻量 1 层） |
| SIM | 长序列两段式：硬检索子序列 → DIN 式注意力 | ❌ |
| ETA | 长序列端到端目标注意力（simhash 近似） | ❌ |
| 多行为/多序列 DIN | 多种行为各一路 DIN/DIEN 后 concat | ❌ |

### L4 多任务融合 / 隐层个性化

| 原子 | 机制 | 已测? |
|---|---|---|
| 单任务头（多塔） | 每任务独立塔（= 无共享） | ✅（LR） |
| shared-bottom | 全部任务共享一个 MLP | ✅ |
| MMoE | 多专家 + 每任务 softmax gate | ✅ |
| PLE / CGC | shared expert 与 task expert 分开 + gate（可多层 progressive） | ✅（1 层） |
| PPNet | personal prior 门控专家隐层 | ✅ |

### L5 输出 / 任务布局 / 校准

| 原子 | 机制 | 已测? |
|---|---|---|
| 任务塔 + BCE（sigmoid） | 每任务独立线性头 | ✅ |
| ESMM | CTCVR 任务布局 + `pCTCVR = pCTR × pCVR` 校准 | ❌ |
| 概率校准（isotonic / platt） | 输出后校准 | ❌ |

---

## 2. 组合算子（一共能"组合"的 11 种方式）

1. **同轴互斥（choice `|`）**：L2 13 选 1 backbone、L3 9 选 1 序列、L4 5 选 1 融合、L5 3 选 1 输出。
2. **跨层串行（pipeline `→`）**：`L1 → L2 → L4 → L5`（门控→主干→多任务→任务塔）。
3. **并行分支 + 融合（`∥`）**：`Wide ∥ Deep`（W&D）；`FM ∥ Deep`（DeepFM）；`Cross ∥ Deep`（DCN）；`pooled ∥ seq`（DIN/HSTU/combo）；`多路 seq ∥`。
4. **门控 / 加权融合（`⊙`）**：SE 门、EPNet/PPNet 门、MoE gate、PLE gate、attention 权重（AFM、DIN）、bilinear。
5. **残差 / 短路**：cross 的 `+x_l`；Transformer residual；AutoInt residual。
6. **重复堆叠（stacking）**：cross 层数 2..L；Transformer 层数/头数；PLE progressive 多层；多个门串联；多层 HSTU。
7. **条件注入（side info `[·]`）**：personal prior → EPNet/PPNet 门；时间 → BST；上下文 → 门控/特征。
8. **嵌套（nesting）**：DSIN（session 内编码 → session 间聚合）；SIM/ETA（检索 → attention）；"attention over attention"。
9. **共享 / 参数绑定**：shared embedding（FM/DeepFM/DCN 共用）；shared-bottom；shared expert（PLE）；跨任务共享 user/item embedding。
10. **损失 / 任务布局（L5 层）**：多任务 BCE 加权；ESMM 的 CTCVR/pCTR×pCVR；辅助任务；蒸馏。
11. **融合算子（combine ops）**：concat、add、逐元素乘、bilinear、attention 加权和、softmax gate。

---

## 3. 合法性 / 约束 / 退化

- **同层互斥，跨层自由**：`backbone` 是替换关系；门控、序列、多任务、校准是叠加轴。
- 门控要求输入/条件维度匹配：SE 系列需 pooled 向量；EPNet/PPNet 需 personal prior；跨张量门（如 seq 向量）需 `SENet-on-seq`。
- 参数共享不得跨任务泄漏 label（共享 embedding / shared expert 安全；共享 task tower 不安全）。
- **退化 / 等价关系**：
  - 关掉分支即亚型：DIN 把 attention 去掉 → 无序列；DCN 去掉 cross → MLP。
  - `MMoE(1 专家) ≡ shared-bottom`；`PLE(1 层只留 shared) ≡ shared-bottom`；`LR = Wide&Deep(无 deep)`；`DeepFM = Wide&Deep(wide 换 FM)`。
  - `DIN` ⊂ `DIEN/BST/HSTU`（限制 HSTU 的 self-attention 为 candidate→history、单头、去 FFN/位置即 DIN）。
  - `SE 门 → 恒等（sigmoid 饱和）` 时退化为原 backbone（本仓库 `se_gate_mean≈0.973`）。
  - `xDeepFM(CIN) ⊃ DCN`（CIN 是 general 的 vector-wise 高阶）；`FiBiNET ⊃ SENet-field ∧ FM(bilinear)`；`PEPNet = EPNet ⊙ + PPNet ⊙`。
- 命名组合不必单独测（谓词重复）。

---

## 4. 全枚举（按阶数）

### 4.1 一阶（单块 = 命名模型）
`LR`、`FM`、`NFM`、`AFM`、`Wide&Deep`、`DeepFM`、`DCN`、`DCN-v2`、`xDeepFM`、`AutoInt`、`FinalMLP`、`FiBiNET`、`DLRM`、`DIN`、`DIEN`、`DSIN`、`BST`、`HSTU`、`shared-bottom`、`MMoE`、`PLE`、`ESMM`、`SENet`、`EPNet`、`PPNet`、`PEPNet` 等 —— **它们本身就是某些原子的组合或单原子**。

### 4.2 二阶（两块）——按两个不同轴配对

| 轴对 | 组合方式 | 举例（命名 / 含义） |
|---|---|---|
| L1 × L2 | `gate(L2 主干 embedding)` | SENet+MLP（我们 `senet` 的 SE 部分）、EPNet+MLP、SENet+DCN、EPNet+DeepFM、**FiBiNET = SENet-field + bilinear(FM) + MLP** |
| L1 × L3 | `gate(seq 向量)` / `personal prior → seq` | SENet+DIN（`din --se`）、SENet+HSTU（`hstu --se`）、EPNet+DIN |
| L1 × L4 | `personal prior → 多任务门 / 隐层` | EPNet+MMoE（`epnet`）、PPNet+MMoE（`ppnet`）、SENet+MMoE（`senet`） |
| L1 × L1 | 门叠门（多重 `⊙`，可交换顺序） | SENet→EPNet（`epnet --se`）、SENet→PPNet、EPNet→PPNet、SENet→EPNet→PPNet（`pepnet --se`） |
| L2 × L3 | `concat(pooled, seq)` / seq 进 cross | DCN×HSTU、DIN×DeepFM、BST×DCN、`combo`=DCN×HSTU（+PLE） |
| L2 × L4 | backbone × 多任务层 | shared-bottom、MMoE（专家=MLP）、PLE、AutoInt书目例 |
| L2 × L5 | backbone × 校准/布局 | DeepFM×ESMM、DCN×ESMM、Any×isotonic |
| L3 × L4 | seq × 多任务 | DIN+MMoE、HSTU+PLE、HSTU+shared |
| L3 × L5 | seq × 校准 | HSTU×ESMM、DIN×ESMM |
| L4 × L5 | 多任务 × 布局/校准 | MMoE×ESMM、PLE×ESMM、MMoE×isotonic |
| L2 × L2 | 交互并联（hybrid） | `FM ∥ Cross ∥ Deep`（DCN+DeepFM 混合）、`Wide ∥ FM ∥ Deep`=DeepFM、`CIN ∥ Deep`=xDeepFM |
| L3 × L3 | 多序列 / 嵌套 | 多行为 DIN（DIN∥DIN）、SIM（检索→DIN）、DSIN（session 内→session 间）、DIEN（GRU→DIN attention） |
| L4 × L4 | 多任务层叠加 | ESMM（任务布局）+ PLE/MMoE；`PLE` 本身 = 多层 CGC；MMoE×PPNet 隐层门 |

### 4.3 三阶 ~ 五阶（整机模板）

完整模板：`L1[m] → L2[b] (∥ L3[s]) → L4[m] → L5[l]`

- `combo` = `无 L1 → [DCN backbone ∥ HSTU seq] → PLE → BCE 任务塔`（已测，valid_play 0.9460 最高）；
- `combo --se` = `SENet ⊙(pooled) → [DCN ∥ HSTU] → PLE`（本轮脚本）；
- 工业配方："`SENet/EPNet → DeepFM/DCN backbone ∥ DIN/DIEN 序列 → MMoE/PLE → ESMM`"。

五阶整机示例（可选）：
- `SENet ⊙ EPNet ⊙ (DCN × HSTU) × PLE × ESMM`
- `EPNet ⊙ PPNet ⊙ (xDeepFM × BST) × MMoE × BCE`

### 4.4 组合数估算

| 层 | 代表选项数（见 §1） |
|---|---|
| L1（含门叠） | ≥ 10（3 种门的有序子集：3+6+6=15 种非空串联） |
| L2 | 13 |
| L3 | 9 |
| L4 | 5 |
| L5 | 3 |

- 单「选一」笛卡尔积：`10 × 13 × 9 × 5 × 3 ≈ 17,550`（不含门叠顺序与融合算子）；含多重门顺序、并行融合方式后可达 `10^4~10^5`。
- **绝大多数是退化/同族/无意义**：命名组合（§6）与工业配方（§7）只占极小部分。

---

## 5. 本仓库实现映射（CLI ↔ 组合）

| 组合 | CLI | 状态 / valid_play AUC |
|---|---|---|
| LR | （无变体，基线） | ✅ 0.9411 |
| shared-bottom | `--variant shared_bottom` | ✅ 0.9396 |
| MLP × MMoE | `--variant mmoe` | ✅ 0.9405 |
| MLP × PLE | `--variant ple` | ✅ 0.9423 |
| **SENet × MLP × MMoE** | `--variant senet` | ✅ 0.9413 |
| **EPNet × MLP × MMoE** | `--variant epnet` | ✅ 0.9405 |
| **PPNet × MLP × MMoE** | `--variant ppnet` | ✅ 0.9403 |
| **EPNet+PPNet × MLP × MMoE** | `--variant pepnet` | ✅ 0.9410 |
| Wide&Deep | `--variant widedeep` | ✅ 0.9437 |
| DeepFM | `--variant deepfm` | ✅ 0.9424 |
| DCN | `--variant dcn` | ✅ 0.9436 |
| MLP × DIN | `--variant din` | ✅ 0.9387 |
| MLP × HSTU | `--variant hstu` | ✅ 0.9450 |
| **DCN × HSTU × PLE** | `--variant combo` | ✅ **0.9460** |
| SENet × DCN | `--variant dcn --se` | ⏳ 并行脚本 |
| SENet × HSTU | `--variant hstu --se` | ⏳ 并行脚本 |
| SENet × DeepFM（≈FiBiNET） | `--variant deepfm --se` | ⏳ 并行脚本 |
| SENet × DCN × HSTU × PLE | `--variant combo --se` | ⏳ 并行脚本 |
| SENet × EPNet × MLP × MMoE | `--variant epnet --se` | ⏳ 并行脚本 |
| SENet × EPNet × PPNet × MLP × MMoE | `--variant pepnet --se` | ⏳ 并行脚本 |
| SENet × DIN | `--variant din --se` | ⏳ 并行脚本 |
| 其余所有组合 | 需新代码 / 未跑 | ❌ |

正交开关说明：`--se` 在 pooled embedding 上加 SENet 门（与任意变体相乘）；`senet` 变体自身已含 SE，别重复。

---

## 6. 命名组合速查（"某论文名" = 什么组合）

| 名字 | 组合 | 备注 |
|---|---|---|
| Wide&Deep | Wide(线性/手工 cross) ∥ Deep MLP | wide 记忆 + deep 泛化 |
| DeepFM | FM(一阶+二阶) ∥ Deep MLP + shared embedding | = W&D 的 wide 换 FM |
| DCN | Cross 2 层 ∥ Deep MLP（共享输入） | 原版 cross = `x₀ ⊙ (wᵀxₗ) + xₗ` |
| DCN-v2 | 低秩/全秩 Cross ∥ Deep | 低秩 cross、MoE of low-rank |
| xDeepFM | CIN ∥ Deep | 显式 vector-wise 高阶；CIN ⊃ DCN |
| NFM | FM 二阶 → bi-interaction pool → MLP | 二阶池化后 MLP |
| AFM | FM 二阶 × attention 权重 → pool | FM + attention |
| **FiBiNET** | SENet-field + Bilinear(FM 一般化) + MLP | 门控 + 二阶交互 |
| AutoInt | 特征 field 上 multi-head self-attention（+residual/FFN） | "特征里的 Transformer" |
| FinalMLP | 双流 MLP + bilinear 融合 | 双流门控 |
| **PEPNet** | EPNet + PPNet（+ DNN/MMoE） | EPNet 门 embedding，PPNet 门隐层 |
| ESMM | 多任务头 + CTCVR 全空间 loss/校准 | `pCTCVR = pCTR × pCVR` |
| DIN | target attention + MLP/tower | 序列注意力 (query=候选) |
| DIEN | DIN + GRU + attention | 兴趣演化 |
| DSIN | session 切分 + session 内注意力 + session 间聚合 | 嵌套 |
| BST | Transformer(含时间) + MLP | |
| SIM | 检索（按候选筛子序列）→ DIN 式注意力 | 长序列两段 |
| ETA | simhash 近似检索 → 目标注意力 | 长序列端到端 |
| HSTU | 转导 Transformer（多层/relu² 核/相对位置/FFN/点乘门） | 生成式推荐 |
| DLRM | Embedding + dot-product interaction + MLP | 大厂通用 blueprint |
| MMoE | 多专家 + 每任务 gate | 多任务层 |
| PLE/CGC | shared expert + task expert + gate（可多层） | 多任务层 |
| shared-bottom | 所有任务共享一个 MLP | 多任务层 |
| SENet | `x ⊙ σ(MLP(x))` 自门控 | 模块，不是完整模型 |
| EPNet / PPNet | personal prior 条件门控 embedding / 隐层 | 快手 PEPNet 的两件 |

---

## 7. 工业界组合（公开口径，详见 `run/run2kr2.md §5.10.4`）

| 来源 | 组合 |
|---|---|
| Google Play | Wide&Deep |
| Google | DCN → DCN-v2（低秩 cross，生产部署） |
| Huawei | DeepFM |
| Alibaba | xDeepFM；DIN → DIEN → DSIN（淘系）；ESMM（电商转化） |
| YouTube | shared-bottom → MMoE（多任务） |
| Tencent 广告 | PLE / CGC |
| Sina Weibo | FiBiNET |
| Kuaishou | PEPNet（EPNet + PPNet） |
| Anthropic | HSTU（生成式/转导序列主干） |
| 学术原型 | AutoInt / FinalMLP / NFM / AFM |

工业「全家桶」一般式：`Wide&Deep/DeepFM backbone × SENet/FiBiNET 门控 × DIN/DIEN 序列 × MMoE/PLE 多任务 × ESMM 校准`。

---

## 8. 怎么测（不枚举的收益最大化）

1. **combo 消融（3 个）**：`combo − seq`、`combo − cross`、`combo − PLE` → 量出各轴贡献（顺序轴证据：seq +0.0039、cross +0.002、PLE ≈0）。
2. **本轮并行（7 个，`scripts/run_ranker_parallel.sh`）**：`{dcn, hstu, deepfm, combo, epnet, pepnet, din} + --se`。
3. **每轴只加一个代表**：交互轴 xDeepFM(CIN) 或 AutoInt；序列轴 DIEN/DSIN/BST；门控轴 FiBiNET(field SE)；校准轴 ESMM。
4. **因子设计（如继续）**：5 轴各 2 水平 → `2^5 = 32`（半因子 16）即可估计主效应与一阶交互，远优于 17k 全枚举。
5. **记录规范**：`model_type = ranker_<variant> (+se)`，指标 JSON 留 `splits.test.tasks` + `splits.test.diagnostics`（每诊断可复算）。
6. **判据**：同层换 backbone ≈ 噪声；门控类在本批特征下饱和（0.97+）≈ 恒等；唯一值得复验的是 combo（0.9460，唯一三任务 AUC ≥ LR）。

---

## 9. 引用 / 相关文档

- `run/run2kr2.md §5.6`（13 个变体实测表）、`§5.9`（分层/特例/轴分解）、`§5.10`（分层地图 + 工业组合 + 组合矩阵）
- `version/version2kr.md §2.7`、`version/v2.md`（状态/摘要）
- `../train/README.md`（CLI 与变体清单）
- 实现：`../train/seq_ranker.py`（`--variant` 13 个 + `--se` 正交开关）；脚本：`../scripts/run_ranker_parallel.sh`

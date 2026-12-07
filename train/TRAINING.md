# TRAINING.md

损失函数、优化器、训练稳定性，以及这个项目里最值得优化的地方。

配套阅读：

- [MODEL.md](MODEL.md)：从基础模型到 LLM4Rec
- [HANDOFF.md](../HANDOFF.md)：业务背景、在线链路与发布契约

---

## 1. 先明确训练对象

P0 不训练模型，在线使用显式多任务打分。P1 才开始训练：

| 模块 | 模型 | 主要目标 |
|---|---|---|
| 召回 | Two-Tower / DSSM | 剧级候选召回 |
| 序列 | DIN / DIEN / SASRec | 短期兴趣、next_ep |
| 精排 | DeepFM / DCN / MMoE / PLE | click / valid_play / finish / next_ep |
| 级联 | ESMM + PLE | click → valid_play → finish |
| LLM4Rec | LLM embedding / semantic ID / rerank | 内容理解、冷启、生成式探索 |

当前标签：

```text
click
valid_play
finish
next_ep
```

它们不是完全独立：

```text
曝光 -> click -> valid_play -> finish -> next_ep
```

所以训练时先决定标签口径：

- **曝光级多标签**：4 个 sigmoid，最贴合当前 DWD
- **级联条件概率**：CTR / CVR / CTCVR，用 ESMM 思路

不要在同一份样本里混用两种口径。

---

# 二、损失函数

## 2.1 BCE：多任务主损失

点击、有效播放、完播、续播都是二分类，默认用 `BCEWithLogitsLoss`：

\[
L_{task} = -[y \log \sigma(z) + (1-y)\log(1-\sigma(z))]
\]

多任务：

\[
L = \sum_t \lambda_t L_t
\]

其中：

- `click`：曝光是否点击
- `valid_play`：是否有效播放
- `finish`：是否完播
- `next_ep`：是否续播

优点：

- 稳定、通用
- 输出可解释为概率
- 方便做校准

缺点：

- 类别不平衡时梯度会被多数类主导
- 对难样本没有额外关注
- 多任务权重需要调

适用：

- P1 第一版精排
- MMoE / PLE / DeepFM / DCN

---

## 2.2 Weighted BCE / Label Smoothing

### Weighted BCE

给少数类更高权重：

\[
L = -[\alpha y \log p + (1-\alpha)(1-y)\log(1-p)]
\]

适用：

- `finish` / `next_ep` 正样本少
- 冷启剧曝光少

注意：

- 权重会改变概率校准
- 线上排序用分数，不一定要求严格概率，但做融合时要校准

### Label Smoothing

把 0/1 标签软化成 \(\epsilon\) / \(1-\epsilon\)：

```text
0 -> 0.05
1 -> 0.95
```

优点：

- 抑制过拟合
- 对噪声标签更稳

缺点：

- 会改变概率分布
- 点击率绝对值不再准确

适用：

- 样本少、标签噪声大
- 不建议直接用于需要严格校准的 CTR

---

## 2.3 Focal Loss

\[
L = -\alpha (1-p_t)^\gamma \log p_t
\]

优点：

- 降低易分样本权重
- 关注难样本
- 适合极端不平衡

缺点：

- 超参多
- 容易破坏校准
- 线上融合时分数分布会偏

适用：

- `next_ep` 这种稀疏目标
- 负样本极多的召回/粗排

不建议：

- 所有任务默认都上 Focal
- 需要严格概率输出的场景

---

## 2.4 Pairwise / BPR / Hinge

### BPR

\[
L = -\log \sigma(s(u, i^+) - s(u, i^-))
\]

优点：

- 直接优化正负样本相对顺序
- 适合隐式反馈召回

缺点：

- 负采样敏感
- 只关心相对顺序，不关心绝对概率

适用：

- ItemCF / MF / Two-Tower 召回 baseline
- 剧级 i2i

---

## 2.5 Sampled Softmax / InfoNCE

双塔召回常用：

\[
L = -\log \frac{\exp(s(u, i^+)/\tau)}{\sum_{j \in \mathcal{N}(u)} \exp(s(u, j)/\tau)}
\]

优点：

- 适合大规模候选
- 可以 in-batch negatives
- 训练稳定，工程成熟

缺点：

- 负样本质量决定效果
- 温度 \(\tau\) 需要调
- in-batch 负样本可能有假负例

适用：

- Two-Tower 召回
- 剧向量 / 标题向量召回

优化方向：

- in-batch negatives
- hard negatives
- 去重假负例
- 温度退火

---

## 2.6 Listwise / LambdaLoss

对一组候选做 listwise 排序：

```text
softmax over candidate scores
or
LambdaLoss / approx NDCG
```

优点：

- 更贴近排序目标
- 可以直接优化 NDCG

缺点：

- 实现复杂
- 训练不稳定
- 对候选集构建敏感

适用：

- 重排
- 小候选精排
- LLM rerank 的蒸馏目标

不建议：

- 第一版就用
- 大规模召回

---

## 2.7 ESMM 的损失

ESMM 不是单一 BCE，它通常有两个损失：

```text
CTR = P(click | exposure)
CTCVR = P(conversion | exposure)
CVR = CTCVR / CTR
```

损失：

\[
L = L_{CTR} + L_{CTCVR}
\]

其中：

- `L_CTR` 在全部曝光样本上训练
- `L_CTCVR` 在全部曝光样本上训练
- `CVR` 由 `CTCVR = CTR * CVR` 间接学习

优点：

- 缓解 CVR 样本选择偏差
- 适合 click → valid_play → finish 级联

缺点：

- 条件独立假设不一定成立
- 标签空间和样本空间必须严格定义
- 训练和校准更复杂

适用：

- 有明确级联目标
- 曝光样本充足

不适用：

- 当前只有曝光级四标签、还没定义条件样本空间时

---

## 2.8 多任务损失加权

### 固定权重

\[
L = \lambda_{click}L_{click} + \lambda_{valid}L_{valid} + \lambda_{finish}L_{finish} + \lambda_{next}L_{next}
\]

优点：

- 简单、可控
- 业务可以直接调

缺点：

- 任务冲突时需要手调
- 不同任务梯度尺度不同

### Uncertainty Weighting

给每个任务学习一个不确定性参数：

\[
L = \sum_t \frac{1}{2\sigma_t^2}L_t + \log \sigma_t
\]

优点：

- 自动平衡任务
- 比固定权重更自适应

缺点：

- 训练不稳定
- 需要监控任务权重

### GradNorm / PCGrad

- GradNorm：动态调整任务权重，让梯度范数接近
- PCGrad：冲突梯度做投影，减少负迁移

优点：

- 对任务冲突有效

缺点：

- 实现复杂
- 训练成本高

建议：

- P1 先用固定权重
- 出现明显负迁移再上 uncertainty weighting / PCGrad
- PLE 本身已经缓解一部分冲突

---

## 2.9 序列模型损失

### SASRec / next-item

```text
next item 分类
cross entropy / sampled softmax
```

\[
L = -\log \frac{\exp(s(h_t, i_{t+1}))}{\sum_j \exp(s(h_t, j))}
\]

### DIN / DIEN

通常是 CTR 的 BCE：

\[
L = BCE(\hat{y}, y)
\]

注意：

- `next_ep` 需要严格时间顺序
- 不能把曝光后的行为放进历史
- 同剧多集需要加 `progress_ep`、`ep_no`、`same_drama_next`

---

## 2.10 LLM4Rec 损失

### SFT

自回归交叉熵：

\[
L = -\sum_t \log p_\theta(token_t | token_{<t}, prompt)
\]

适用：

- 标题/简介生成
- semantic ID 生成
- 对话式推荐

### DPO / 偏好优化

\[
L_{DPO} = -\log \sigma(\beta(\log \pi_\theta(y^+|x) - \log \pi_\theta(y^-|x)))
\]

适用：

- 让生成结果更符合业务偏好
- 避免无效推荐

### 蒸馏

用大模型输出分布指导小模型：

\[
L = KL(p_{teacher} || p_{student})
\]

适用：

- 线上延迟敏感
- 把 LLM 能力蒸馏到双塔/小模型

注意：

- LLM4Rec 的线上瓶颈通常是延迟和成本，不是离线 loss
- 生成式召回必须处理无效 ID
- 不要让 LLM 直接生成不可服务物品

---

## 2.11 损失函数与模型配对

| 模型 | 推荐损失 |
|---|---|
| Popularity / ItemCF | 无训练，或 BPR |
| MF / ALS / BPR | BPR / sampled softmax |
| DeepFM / DCN | BCE + class weight |
| Two-Tower | sampled softmax / InfoNCE / BPR |
| DIN / DIEN | BCE（CTR） |
| SASRec | cross entropy / sampled softmax |
| MMoE / PLE | 多任务 BCE + 加权 |
| ESMM | BCE(CTR) + BCE(CTCVR) |
| LLM4Rec | SFT cross entropy / DPO / distillation |

---

# 三、优化器

## 3.1 SGD + Momentum

优点：

- 泛化好
- 稳定
- 对推荐排序模型仍然有效

缺点：

- 收敛慢
- 对稀疏 embedding 不友好
- 需要调 lr/momentum

适用：

- 中小模型
- 需要强泛化的排序 baseline

---

## 3.2 Adam

优点：

- 收敛快
- 对稀疏特征和不同尺度参数友好
- 推荐模型默认选择之一

缺点：

- 可能过拟合
- 自适应学习率会放大噪声
- 权重衰减实现不当时不稳定

适用：

- DeepFM / DCN / DIN / Two-Tower
- 训练初期快速验证

---

## 3.3 AdamW

Adam + 解耦权重衰减。

优点：

- 比 Adam 更适合 Transformer/LLM
- 正则更清晰
- 训练稳定

缺点：

- 仍需调 weight decay
- 小数据容易过拟合

适用：

- SASRec / BERT4Rec
- LLM4Rec
- 序列模型

---

## 3.4 Adagrad

优点：

- 适合稀疏特征
- embedding 更新稳定
- 推荐系统经典优化器

缺点：

- 学习率单调衰减
- 训练后期可能几乎不更新

适用：

- 稀疏 ID embedding
- 大规模类别特征

---

## 3.5 FTRL

Follow-The-Regularized-Leader。

优点：

- 稀疏、在线学习友好
- LR 工业界经典
- 内存效率高

缺点：

- 深度学习支持弱
- 调参复杂

适用：

- LR / FTRL 在线学习 baseline
- 超大规模稀疏特征

---

## 3.6 LAMB

优点：

- 支持超大 batch
- 适合 BERT/LLM 预训练

缺点：

- 推荐模型不一定需要
- 超参复杂

适用：

- LLM4Rec 预训练
- 大 batch 训练

---

## 3.7 稀疏 / 稠密分离优化

推荐系统常见：

```text
embedding 参数 -> Adagrad / SparseAdam
DNN / tower 参数 -> AdamW
```

优点：

- embedding 更新稳定
- DNN 训练更快
- 避免稀疏特征被全局学习率拖累

建议：

- Two-Tower 的 item embedding 用 Adagrad
- 用户塔/剧塔 MLP 用 AdamW
- 小数据下冻结部分 embedding 或降低 embedding lr

---

## 3.8 学习率与训练技巧

推荐默认：

```text
AdamW lr: 1e-4 ~ 3e-3（按模型和数据调）
embedding lr: 更小
warmup: 1% ~ 5% steps
schedule: cosine / linear decay
weight decay: 1e-5 ~ 1e-2
gradient clipping: 1.0 ~ 5.0
```

小数据注意：

- 不要用大 lr
- 不要用超大 batch
- early stopping 看 valid AUC/NDCG
- 先冻结 embedding，再解冻
- 用交叉验证或时间切分

---

## 3.9 优化器与模型配对

| 模型 | 推荐优化器 |
|---|---|
| LR / FTRL | FTRL / Adagrad |
| MF / BPR | Adam / Adagrad |
| DeepFM / DCN | Adam |
| Two-Tower | Adagrad（embedding）+ Adam（tower） |
| DIN / DIEN | Adam |
| SASRec | AdamW |
| MMoE / PLE | AdamW |
| LLM4Rec | AdamW + warmup + cosine |

---

# 四、这个项目最值得优化的地方

按优先级排序。

## P1：先做，收益最大

### 1. 从显式打分升级到可学习多任务

当前 P0 是显式权重融合，优点是可控，缺点是不能学习特征交互。

优化：

- BCE 四任务
- Shared Bottom / MMoE baseline
- 输出 ONNX
- 保留 P0 作为 fallback

预期收益：

- 特征交互能力提升
- 个性化排序能力提升
- 可解释性通过 artifact 和日志保留

---

### 2. 双塔召回替换确定性 vector 召回

当前 `vector` 是确定性向量空间相似度。

优化：

- 用户塔 + 剧塔
- in-batch + hard negatives
- sampled softmax / InfoNCE
- 离线 Faiss/HNSW

预期收益：

- 召回覆盖和相关性提升
- 支持真正的个性化向量召回

注意：

- 剧级召回，在线展开下一集
- 负样本要和曝光分布一致

---

### 3. 序列特征进入排序

优化：

- DIN target attention
- 短期 session + 长期剧级序列
- `progress_ep`、`same_drama_next`、`ep_no`
- next_ep 可借鉴 SASRec

预期收益：

- CTR/完播/续播提升
- 追更场景更准

---

### 4. 多任务权重与任务冲突处理

优化顺序：

1. 固定权重
2. 观察每任务 AUC 和梯度冲突
3. uncertainty weighting
4. PLE / PCGrad

不要：

- 一上来把四个任务权重调得很复杂
- 不看分任务指标就只看总体 AUC

---

### 5. 级联目标：按需上 ESMM

适用：

- click → valid_play → finish 条件关系强
- CVR 样本选择偏差明显

做法：

- CTR 全曝光训练
- CTCVR 全曝光训练
- CVR 由 CTCVR/CTR 得到

注意：

- 当前曝光级四标签口径下，先 MMoE/PLE
- 不要同时混两种标签口径

---

## P2：第二阶段优化

### 6. 负采样和 hard negative

当前公开数据 adapter 需要采样负样本。

优化：

- 曝光未点击负样本
- 同题材 hard negative
- 热门但未点击负样本
- 去重假负例
- 负样本比例写入 manifest

影响：

- 召回和粗排效果
- 排序分数分布

---

### 7. 校准与位置偏差

问题：

- 模型分数不是概率
- 位置偏差导致高估顶部 item
- 多任务融合时尺度不一致

优化：

- 每任务做 Platt/Isotonic 校准
- 位置特征分桶
- IPS / 位置偏差校正
- 线上按分数分位融合

---

### 8. 时间衰减和样本加权

短剧兴趣变化快：

- 近期行为更高权重
- 曝光时间衰减
- 新剧样本权重
- 冷启用户分层权重

---

### 9. 内容特征 / 多模态

公开数据已经具备：

- MicroLens 标题
- KuaiRec caption/category
- MIND 新闻类别

优化：

- 标题 embedding
- 类目 embedding
- 冷启剧内容召回
- 多模态封面特征（后续）

---

### 10. 服务侧优化

- ONNX Runtime
- 模型量化
- 用户 embedding 缓存
- Faiss/HNSW 双缓冲
- 特征预计算
- 超时预算和降级

模型效果不是唯一瓶颈，P99 和稳定性同样重要。

---

# 五、训练稳定性与诊断

## 5.1 必看指标

按任务：

- AUC
- GAUC
- LogLoss
- 校准曲线
- 正样本率
- 预测均值

排序：

- Recall@K
- NDCG@K
- 覆盖率
- 新颖性

多任务：

- 每任务 loss
- 每任务梯度范数
- gate 熵
- expert 利用率
- 任务间相关性

---

## 5.2 常见故障

### loss 不降

- 学习率太大/太小
- 标签泄漏
- 特征未归一化
- embedding 初始化异常
- batch 太小

### 训练集好，验证集差

- 过拟合
- 时间泄漏
- 用户/剧 ID 穿越
- 负样本和线上不一致

### 多任务互相拖累

- 任务冲突
- 权重不合理
- 共享底层容量不足
- 需要 PLE/PCGrad

### 召回效果差

- 负采样太简单
- in-batch 假负例
- 用户塔特征不足
- 剧塔没有内容特征
- 索引未更新

### 线上效果差于离线

- 候选分布不一致
- 位置偏差
- 特征延迟
- 训练/服务特征不一致
- 模型版本或 artifact 指针错误

---

# 六、建议的实验清单

按顺序做，避免一次改太多。

1. **Baseline**：popular vs ItemCF vs MF
2. **Loss ablation**：BCE vs weighted BCE vs Focal
3. **Recall**：确定性 vector vs Two-Tower
4. **Sequence**：无序列 vs DIN vs SASRec
5. **Multi-task**：Shared Bottom vs MMoE vs PLE
6. **Cascade**：曝光级多标签 vs ESMM
7. **Negative sampling**：随机负样本 vs hard negative
8. **Calibration**：原始分数 vs 校准后
9. **Serving**：PyTorch vs ONNX vs 量化
10. **LLM4Rec**：无内容特征 vs LLM embedding vs semantic ID

每次只改一个变量，记录：

- 数据版本
- 特征版本
- 模型版本
- 超参
- 指标
- 延迟

---

# 七、优先级总结

```text
P0 已完成：
  显式多任务 + 全链路

P1 第一优先：
  Two-Tower 召回
  DIN/序列特征
  MMoE 多任务
  BCE + 固定权重
  ONNX + fallback

P1 第二优先：
  PLE
  hard negative
  校准
  ESMM（按需）

P2：
  SIM 长序列
  LLM embedding / semantic ID
  生成式召回插件
  服务侧量化与缓存
```

一句话：

**损失函数先从 BCE 开始，优化器先从 Adam/AdamW 开始，召回用 sampled softmax，序列用 CE/BCE，多任务先固定权重再上 PLE，LLM4Rec 先做离线 embedding 和 semantic ID；真正拉开差距的是标签口径、负采样、序列特征、校准和线上一致性，而不是换一个更复杂的 loss。**

# MODEL.md

从最基础的推荐算法讲到 LLM4Rec，并落到本项目 `train/` 的模型演进路径。

这份文档回答三个问题：

1. 推荐模型是怎么一步步演进的？
2. 每个模型解决什么问题、有什么优劣？
3. 在 UC 短剧信息流这个场景里，应该按什么顺序落地？

> 结论先行：这个项目不应该一上来上 MMoE 或 LLM。  
> 正确路径是 **热门/CF/MF → 双塔召回 → DIN/DIEN/SASRec 序列 → MMoE/PLE/ESMM 多任务 → LLM4Rec 只做离线增强或召回插件**。

---

## 0. 一张演进图

```text
热门 / 规则
  -> UserCF / ItemCF
  -> MF / ALS / BPR
  -> LR / GBDT+LR
  -> Wide&Deep / DeepFM / DCN
  -> YouTubeDNN / DSSM / Two-Tower
  -> GRU4Rec / Caser
  -> DIN / DIEN / BST / SASRec / BERT4Rec / SIM
  -> Shared Bottom / MMoE / PLE / ESMM
  -> TIGER / P5 / HSTU / OneRec / LLM4Rec
```

每一代模型解决的核心问题：

| 阶段 | 解决的核心问题 |
|---|---|
| 热门 / CF | 没有模型时怎么给出推荐 |
| MF | 稀疏共现下的隐向量表达 |
| LR / GBDT+LR | 特征工程 + 点击率预估 |
| Wide&Deep / DeepFM / DCN | 记忆 + 泛化、特征交叉 |
| 双塔 | 大规模候选召回 |
| DIN / DIEN | 用户行为序列建模 |
| SASRec / BERT4Rec | 序列推荐与 next-item |
| SIM | 超长行为序列 |
| MMoE / PLE | 多目标共享与任务冲突 |
| ESMM | 级联目标与样本选择偏差 |
| 生成式 / LLM4Rec | 语义 ID、生成式召回、内容理解 |

---

# 一、基础推荐算法

## 1.1 热门 / 规则推荐

最简单的 baseline：

- 全局热门
- 分题材热门
- 分城市/年龄热门
- 新剧配额
- 人工规则

优点：

- 实现极快
- 冷启动和降级必备
- 可解释

缺点：

- 不个性化
- 容易马太效应
- 无法处理用户兴趣变化

在本项目里：

- `popular` 召回就是热度保底
- 用户画像缺失时仍然返回热门结果
- 面试时不要小看它：没有热门兜底，冷启和降级都会出问题

---

## 1.2 UserCF / ItemCF

### UserCF

找相似用户，把相似用户喜欢的物品推荐给当前用户。

相似度：

```text
sim(u, v) = cos(I_u, I_v)
```

优点：

- 直观
- 适合用户兴趣比较集中的场景

缺点：

- 用户数量大时计算和存储成本高
- 用户兴趣变化快
- 新用户冷启差

### ItemCF

找相似物品，根据用户历史物品推荐相似物品。

相似度：

```text
sim(i, j) = cooccur(i, j) / sqrt(count(i) * count(j))
```

优点：

- 物品相对稳定
- 可解释性强
- 适合 i2i 召回

缺点：

- 依赖共现，稀疏场景效果差
- 热门物品容易主导相似度
- 难以建模用户序列和上下文

在本项目里：

- `i2i` 召路可以先用 ItemCF/同题材迁移作为 baseline
- 剧级 i2i 比集级 i2i 更合理
- 在线按用户进度展开下一集

---

## 1.3 内容推荐

用标题、简介、题材、标签、封面文本等做相似度：

```text
TF-IDF / BM25 / embedding cosine
```

优点：

- 新物品冷启友好
- 可解释
- 适合文本和类目特征

缺点：

- 只能理解内容，不理解真实行为
- 标题党和封面党容易被高估
- 需要好的内容理解模型

在本项目里：

- MicroLens 的标题、KuaiRec 的 caption/category 都可以做内容特征
- P1 可以用标题 embedding 做冷启剧召回
- 不能替代行为序列召回

---

## 1.4 MF / ALS / BPR

### MF

矩阵分解：

```text
r_ui ≈ p_u^T q_i
```

把用户和物品映射到低维隐空间。

优点：

- 比 CF 更能泛化
- 参数少，训练快
- 适合作为推荐 baseline

缺点：

- 只建模 user-item 交互
- 难加 side feature
- 对序列和上下文弱

### ALS

交替最小二乘，适合隐式反馈和大规模矩阵。

优点：

- 可并行
- 工业界成熟

缺点：

- 仍是浅层模型
- 特征扩展弱

### BPR

Bayesian Personalized Ranking，用 pairwise 负样本优化排序。

优点：

- 直接优化排序
- 适合隐式反馈

缺点：

- 负采样敏感
- 不建模特征和序列

在本项目里：

- MF/BPR 可以作为离线召回 baseline
- 但短剧的“剧+集+进度”信息 MF 表达不了
- 不要拿 MF 当最终模型

---

## 1.5 FM / FFM

### FM

二阶特征交叉：

```text
y = w0 + Σ w_i x_i + ΣΣ <v_i, v_j> x_i x_j
```

优点：

- 自动做二阶交叉
- 适合高维稀疏特征
- 比 LR 表达能力强

缺点：

- 只到二阶
- 高阶交叉需要 stacking

### FFM

Field-aware FM，不同 field 使用不同隐向量。

优点：

- 对类别特征更细
- CTR 场景有效

缺点：

- 参数更多
- 训练更慢

在本项目里：

- 可以用 FM/FFM 做排序 baseline
- 但短剧的关键不是单纯特征交叉，而是序列、进度和多任务

---

## 1.6 LR / GBDT+LR

### LR

```text
p = sigmoid(w^T x)
```

优点：

- 简单、稳定、可解释
- 工程成本低
- 适合作为线上 baseline

缺点：

- 依赖人工特征交叉
- 表达能力有限

### GBDT+LR

用 GBDT 做特征转换，LR 做最终分类。

优点：

- 自动做非线性特征组合
- 工业界经典方案

缺点：

- 两阶段训练
- 树模型难端到端
- 对序列不友好

在本项目里：

- P0 的显式多任务打分就是“可解释 baseline”思路
- 先用 LR/GBDT 验证特征，再上深度模型，是合理路径

---

# 二、深度 CTR / 排序模型

## 2.1 Wide & Deep

结构：

```text
Wide 侧：人工交叉特征，负责记忆
Deep 侧：Embedding + MLP，负责泛化
```

优点：

- 记忆 + 泛化
- 工程成熟
- 可解释性比纯 DNN 好

缺点：

- Wide 侧依赖人工特征
- 序列建模弱

适合：

- 排序 baseline
- 特征工程强的场景

---

## 2.2 DeepFM

结构：

```text
FM 侧：二阶特征交叉
Deep 侧：MLP 高阶交叉
共享 Embedding
```

优点：

- 不需要人工 Wide 特征
- 自动二阶交叉
- 表格特征场景强

缺点：

- 高阶交叉有限
- 对长序列弱

在本项目里：

- 适合做精排底座
- 但需要额外接序列和进度特征

---

## 2.3 DCN

Deep & Cross Network，显式做高阶特征交叉。

优点：

- 显式高阶交叉
- 对上下文和类别特征有效
- 工业界常用

缺点：

- 仍然偏特征交叉
- 序列建模弱

---

## 2.4 AutoInt / xDeepFM

- AutoInt：用 attention 做特征交互
- xDeepFM：CIN 显式高阶交叉

优点：

- 特征交互更强

缺点：

- 复杂度和调参成本高
- 收益不一定比 DCN 明显

**在本项目里：DeepFM/DCN 足够做排序底座，优先级低于双塔、序列和多任务。**

---

# 三、召回模型

## 3.1 YouTubeDNN

经典候选生成：

```text
用户历史行为 -> 平均/池化 -> 用户向量
物品向量 -> softmax 候选
```

优点：

- 召回经典方案
- 支持大规模候选
- 工程成熟

缺点：

- 用户历史池化会丢细节
- 依赖采样 softmax
- 双塔交叉能力弱

---

## 3.2 DSSM / Two-Tower

结构：

```text
用户塔：user feature -> user embedding
物品塔：item feature -> item embedding
score = dot(user_emb, item_emb)
```

优点：

- 用户和物品解耦
- 可以离线建索引
- 支持 Faiss/HNSW
- 延迟可控

缺点：

- 交叉特征弱
- 负采样敏感
- 表达能力不如精排

在本项目里：

- 剧塔：题材、热度、剧状态、集数、标题 embedding
- 用户塔：长期题材、短期 session、追更进度
- 输出剧向量，在线按进度展开下一集
- 这是 P1 最优先的召回模型

---

## 3.3 TDM / DR

- TDM：树结构做深度召回
- DR：Deep Retrieval，可学习路径召回

优点：

- 比双塔表达能力强
- 可以建模复杂兴趣

缺点：

- 工程复杂
- 索引维护成本高
- 小团队和本地项目不优先

---

# 四、序列模型

## 4.1 GRU4Rec

用 RNN 对 session 行为序列建模。

优点：

- 早期序列推荐代表
- 能建模顺序

缺点：

- 长依赖弱
- 训练慢
- 现在很少作为主力

---

## 4.2 Caser

用 CNN 捕捉序列局部模式。

优点：

- 局部兴趣建模

缺点：

- 长序列弱
- 工业界使用少

---

## 4.3 DIN

Deep Interest Network：

```text
用户历史行为 embedding
  -> target attention（根据候选物品加权）
  -> 用户兴趣向量
```

优点：

- 候选感知
- 对 CTR 有效
- 比简单 pooling 强很多

缺点：

- 序列长度受限
- attention 有延迟
- 对长期兴趣弱

在本项目里：

- 候选剧作为 target
- 用户历史剧/集作为 behavior
- 加入 `progress_ep`、`same_drama_next` 特征
- 很适合 click/valid_play 任务

---

## 4.4 DIEN

Deep Interest Evolution Network：

```text
行为序列 -> GRU -> attention -> 兴趣演化
```

优点：

- 建模兴趣变化
- 比 DIN 更强

缺点：

- 更复杂
- 线上延迟更高

适合：

- 用户兴趣变化明显的场景
- 数据量足够时再上

---

## 4.5 BST

Behavior Sequence Transformer：

- 用 Transformer 编码用户行为序列
- 加入位置、时间、target 信息

优点：

- 比 RNN 并行性好
- 能建模长依赖

缺点：

- 序列长时成本高
- 需要好的序列特征

---

## 4.6 SASRec

Self-Attentive Sequential Recommendation：

```text
历史 item 序列 -> causal self-attention -> 预测下一个 item
```

优点：

- 序列推荐强 baseline
- 训练并行
- 适合 next-item / next-episode

缺点：

- 单目标
- 需要处理同剧多集和进度
- 不直接解决多任务

在本项目里：

- `next_ep` 任务非常适合 SASRec 思路
- 但输入要加 `drama_id`、`ep_no`、`progress_ep`
- 可以把 SASRec 当序列编码器，再接到多任务塔上

---

## 4.7 BERT4Rec

用双向 Transformer + masked item prediction。

优点：

- 表示能力强
- 适合序列建模

缺点：

- 双向注意力在在线 next-item 场景容易泄漏
- 推理和训练目标要小心

---

## 4.8 SIM

Search-based Interest Model：

```text
长序列 -> GSU 粗筛 -> ESU 精算
```

优点：

- 超长行为序列
- 工业界常用

缺点：

- 工程复杂
- 需要索引
- 小数据没必要

---

# 五、多任务模型

## 5.1 Shared Bottom

结构：

```text
共享底层 MLP -> 每个任务一个 tower
```

优点：

- 简单
- 参数少
- 小数据稳

缺点：

- 任务冲突时负迁移
- 没有动态路由

本项目的 seed 只有 6000 曝光，Shared Bottom 比 MMoE 更稳。

---

## 5.2 MMoE

结构：

```text
多个共享 expert
每个任务一个 gate
gate 对 expert 加权
每个任务一个 tower
```

gate：

```text
g^k(x) = softmax(W_g^k x)
y^k = Σ g_i^k(x) * expert_i(x)
```

优点：

- 多任务共享
- 任务动态选择 expert
- 工业界成熟
- 比 Shared Bottom 更能缓解冲突

缺点：

- expert 仍然全共享
- gate 可能塌缩
- 小数据过拟合
- 可解释性差

在本项目里：

- 数据量足够时，MMoE 是 P1 第一版多任务 baseline
- 必须监控 expert 利用率、gate 熵、各任务 AUC

---

## 5.3 PLE / CGC

结构：

```text
共享 expert + 每个任务专属 expert
每个任务的 gate 从“共享 + 自己的 expert”中选择
```

CGC 是单层 PLE，PLE 可以堆多层。

优点：

- 显式保留任务专属 expert
- 比 MMoE 更抗负迁移
- 对 click / finish / next_ep 差异大的任务更友好

缺点：

- 参数更多
- 训练更复杂
- 延迟和显存更高

在本项目里：

- 如果 MMoE 出现 click 涨、finish/next_ep 掉，优先升级 PLE
- PLE 是比 MMoE 更进一步的工业选择

---

## 5.4 ESMM

结构：

```text
CTR = P(click | exposure)
CVR = P(conversion | click)
CTCVR = P(conversion | exposure) = CTR * CVR
```

优点：

- 解决 CVR 样本选择偏差
- 适合 click → valid_play → finish 级联
- 可以使用全曝光样本

缺点：

- 依赖 `CTCVR = CTR * CVR` 假设
- 样本空间和标签定义容易出错
- 比直接多标签复杂

在本项目里：

- 当前 DWD 是曝光级四标签，直接 MMoE/PLE 更自然
- 如果要做严格级联，再上 ESMM
- ESMM 是多任务结构，也会受任务冲突影响

---

## 5.5 其他

- Cross-stitch：老式软共享
- SNR：子网络路由
- MMoE + task-specific tower：常见工程组合

---

# 六、生成式推荐与 LLM4Rec

LLM4Rec 不是一个模型，而是一族方法。可以按“LLM 在哪一层”分类。

## 6.1 LLM 作为特征编码器

用 LLM 编码标题、简介、评论、用户画像：

```text
title -> LLM embedding -> item feature
```

优点：

- 语义理解强
- 冷启友好
- 多模态扩展方便

缺点：

- 推理成本高
- 需要离线预计算
- embedding 维度大，索引成本高

在本项目里：

- 最适合先做
- 用 MicroLens 标题、KuaiRec caption/category、MIND 新闻类别
- 离线产出 item embedding，再接双塔或向量召回

---

## 6.2 LLM 作为重排器

用 LLM 对少量候选做 listwise rerank：

```text
候选列表 + 用户画像 -> LLM -> 重排
```

优点：

- 能理解复杂语义
- 适合少量候选精排

缺点：

- 延迟高
- 成本高
- 不稳定
- 不适合大规模候选

在本项目里：

- 只能做小候选重排实验
- 不能替换在线精排
- 必须做超时和降级

---

## 6.3 LLM 作为生成式推荐器

代表：

- P5：把推荐转成 text-to-text
- TIGER：semantic ID + 生成式检索
- LC-Rec / LLaRA：LLM 与推荐对齐
- HSTU / OneRec：大规模生成式推荐

核心思想：

```text
物品 -> semantic ID
用户历史 -> token 序列
模型 -> 自回归生成下一个物品 ID
```

优点：

- 端到端生成候选
- 长序列建模强
- 语义 ID 缓解 item 稀疏
- 冷启和探索有潜力

缺点：

- 无效 ID / 不可服务词表
- 延迟高
- 训练和推理复杂
- 可控性差
- 离线指标不等于在线收益

在本项目里：

- 只作为 `GenerativeRecallClient` 插件
- 先离线验证 semantic ID 和候选有效性
- 不宣称替换精排

---

## 6.4 LLM4Rec 的训练方式

常见路线：

1. **预训练 + SFT**：用推荐语料做指令微调
2. **对齐训练**：DPO/偏好优化，让生成更符合业务目标
3. **语义 ID 训练**：RQ-VAE / k-means 量化 item embedding
4. **生成式检索**：beam search 生成候选 ID
5. **蒸馏**：把 LLM 能力蒸馏到小模型，降低线上成本

注意：

- LLM4Rec 的线上瓶颈通常不是效果，而是延迟、成本和稳定性
- 面试时不要只说“用 LLM 生成推荐”，要讲语义 ID、无效 ID、AB 和降级

---

# 七、在本项目里的模型路径

## Stage 0：P0 显式多任务打分（已完成）

```text
click / valid_play / finish / next_ep
  -> 显式权重融合
```

作用：

- 打通数据、样本、artifact、在线服务和降级
- 作为所有模型的 fallback
- 面试时强调“可解释基线”，不是最终模型

---

## Stage 1：基础 baseline

建议在 `train/` 下补：

```text
train/baselines/popularity.py
train/baselines/itemcf.py
train/baselines/mf.py
```

评估：

- Recall@K
- NDCG@K
- 覆盖率

作用：

- 证明深度模型有增益
- 防止“复杂模型不如热门”的尴尬

---

## Stage 2：双塔召回

```text
train/two_tower.py
```

输入：

- 用户塔：长期题材、短期 session、追更进度
- 剧塔：题材、热度、状态、集数、标题 embedding

训练：

- in-batch negatives
- hard negatives
- 剧级召回，在线展开下一集

产出：

- `user_tower.pt`
- `item_emb.npy`
- `id_map.json`
- Faiss/HNSW 索引（P2）

---

## Stage 3：序列模型

```text
train/sequence.py 或 train/din.py
```

建议：

- click/valid_play：DIN 风格 target attention
- next_ep：SASRec 风格 causal self-attention
- 长序列：SIM 思路
- 显式加入 `progress_ep`、`same_drama_next`

---

## Stage 4：多任务精排

```text
train/mmoe.py
train/ple.py
```

顺序：

1. Shared Bottom / MMoE baseline
2. 观察任务冲突
3. 升级 PLE
4. 如果做级联，再接 ESMM 思路

产出：

- `rank_mmoe.onnx` 或 `rank_ple.onnx`
- `feature_schema.json`
- `metrics.json`

在线：

- `RankService` 优先加载 ONNX
- 失败回退 P0 显式打分

---

## Stage 5：LLM4Rec

```text
train/llm4rec/
  encode_text.py
  semantic_id.py
  rerank_offline.py
```

优先级：

1. 标题/caption embedding
2. 冷启内容召回
3. semantic ID 离线实验
4. 小候选 LLM rerank
5. 最后才考虑生成式召回插件

原则：

- 离线先验证
- 线上必须超时降级
- 不替换精排
- 不虚构 AB 收益

---

# 八、模型选择矩阵

| 数据量 | 推荐模型 |
|---|---|
| seed 6000 曝光 | 热门、ItemCF、MF、显式打分 |
| 百万级曝光 | Two-Tower、DeepFM/DCN、DIN |
| 千万级曝光 | MMoE、PLE、SIM |
| 有级联目标 | ESMM + PLE |
| 有文本/多模态 | LLM embedding、内容召回 |
| 要生成式召回 | TIGER/HSTU 插件，离线验证 |

延迟约束：

| 阶段 | 延迟敏感度 |
|---|---|
| 召回 | 高，优先双塔/ANN |
| 粗排 | 中，轻量模型 |
| 精排 | 高，ONNX/小模型 |
| 重排 | 低，规则/轻量 |
| LLM rerank | 极低 QPS，必须降级 |

---

# 九、评估与常见坑

## 评估指标

- 召回：Recall@K、NDCG@K、覆盖率、新颖性
- 排序：AUC、GAUC、LogLoss、校准
- 多任务：每任务 AUC、任务间相关性、gate 熵、expert 利用率
- 序列：next-item HR/NDCG、序列长度分层
- LLM4Rec：有效 ID 率、候选覆盖、延迟、成本、AB

## 常见坑

1. **next_ep 标签泄漏**：只能用曝光前的进度
2. **样本选择偏差**：CVR 只在点击样本上训练会偏
3. **位置偏差**：`pos` 不能当普通特征乱用
4. **gate 塌缩**：MMoE/PLE 需要看 expert 使用率
5. **小数据上大模型**：6000 曝光上 MMoE 会过拟合
6. **离线涨线上不涨**：候选分布、延迟、位置偏差都会导致
7. **LLM 无效 ID**：生成式召回必须做可服务词表约束
8. **公开数据污染主链路**：公开数据走 adapter，不直接混 seed

---

# 十、面试讲法

可以这样收尾：

> 这个项目我会按阶段演进：P0 先用显式多任务打分把工程闭环打通；P1 先用双塔做召回、DIN 做序列、MMoE 做多任务 baseline；如果任务冲突明显再升级 PLE，如果做严格级联再引入 ESMM。LLM4Rec 不会一上来替换精排，而是先做标题/caption embedding、冷启内容召回和 semantic ID 离线实验，最后才考虑生成式召回插件。所有模型升级都通过 artifact 和 ONNX 与在线服务解耦，失败回退 P0。

一句话：

**热门/CF 是底线，MF/FM 是基础，双塔负责召回，DIN/SASRec 负责序列，MMoE/PLE 负责多任务，ESMM 负责级联，LLM4Rec 负责语义和生成式探索，P0 显式打分永远是 fallback。**

# 交接说明

给接手人的轻量讲解：业务单元、在线链路、发布契约、降级与实验。实现细节以代码和 `docs/` 为准。

能力基线快照见 [docs/version/v1.md](docs/version/v1.md)（阶段拆分、Python 训 / Java 推、LLM4Rec/决策边界）。

## 代码怎么读

关键 `.py` / `.java` / `.sh` 文件头都有统一注释：

```text
模块：xxx
作用：一句话说明干什么
```

建议阅读顺序：

1. `RecommendationService`：整条在线链路入口
2. `recall/*` → `PrerankService` → `RankService` → `RerankService`
3. `nearline/publish_local.py`：artifact 怎么发
4. `train/train_baseline.py` + `export_rank_model.py`：模型怎么训、怎么导出
5. `offline/local_pipeline.py`：seed 怎么变样本

## 业务单元

短剧信息流的消费单元是**剧**，播放单元是**集**。

- 召回按剧出候选，避免同剧多集互相挤压。
- 在线按用户进度展开「下一集」。
- 重排保证同剧只出一条，并处理已看完、题材扎堆、新剧配额。

多任务标签：

```text
click / valid_play / finish / next_ep
```

分别对应点击、有效播放、完播、续播。融合权重由实验层下发。

## 在线链路

```text
RecommendController
  -> ExperimentService          稳定哈希分桶
  -> FeatureStore               P0 读本地 CSV / 特征快照
  -> RecallOrchestrator         popular / genre / vector / i2i / exploration / generative
  -> PrerankService             合并去重、下一集、轻量截断
  -> RankService                四任务打分 + 实验权重融合
  -> RerankService              多样性、新剧配额、系列约束
```

入口：`online/rec-server-java/src/main/java/com/uc/drama/rec/`。  
同契约重写：`online/rec-server-go/`、`online/rec-server-cpp/`（见 [docs/version/v3.md](docs/version/v3.md)；`make parity` 对拍）。

当前默认「模型」水平（细节见 [docs/version/v1.md](docs/version/v1.md) §2.1）：

| 阶段 | 现在是什么 |
|------|------------|
| 召回 | 规则为主；vector=本地向量近邻（非双塔）；generative=哈希 embedding 插件（非真 LLM） |
| 粗排 | 规则合并/截断，无独立模型 |
| 精排 | hashed 多任务 LR（有 artifact）或 P0 规则打分；融合用实验权重或线性 decision |
| 重排 | 业务规则，无模型 |

生成式召回只保留插件位与 Mock，不宣称已上线 LLM 召回。当前实现是 **Embedding 近邻**（非自回归生成）；Embedding vs 生成式原理与选型见 [docs/version/v2.md §5.5](docs/version/v2.md)。

## Artifact 契约

近线发布写出不可变目录，再原子切换指针：

```text
artifacts/{version}/
  manifest.json
  index_manifest.json
  item_vectors.json
  feature_schema.json
  metrics.json
  （可选）rank_model / feature_store / hnsw / generative / decision_model

artifacts/current     # 当前服务加载的版本名
artifacts/previous    # 回滚目标
```

规则：

- 在线服务只认 `current` 指向的版本，不在进程内训练。
- 加载失败保留上一已加载版本。
- 模型升级 = 新 version + 切 `current`，而不是改 Java 里写死权重。

本地发布：`make publish` → `nearline/publish_local.py`。

## 实验

配置：`conf/local/exp_layers.yaml`、`conf/prod/exp_layers.yaml`。

- 稳定哈希：`hash(user_id + salt)`。
- 两层：`rank_fusion`（多任务融合权重）、`recall_quota`（各路配额）。
- 响应带回 `exp_bucket`，便于对账。

## 降级

| 场景 | 行为 |
|------|------|
| 用户画像缺失 | 匿名画像 + 热门保底，`user_profile_miss` |
| 单路召回超时 | 取消该路，`recall_timeout:<channel>` |
| 粗排后为空 | 热门兜底，`empty_after_prerank` |
| 重排后为空 | `empty_after_rerank` |
| artifact 指针缺失 | 使用 `mock-0.1.0` 继续服务 |

健康检查：`GET /health` 报告数据和 artifact 版本。热加载：`POST /admin/reload`。

## P0 与模型替换

- **P0**：全链路可跑，精排是显式多任务打分，不伪装成已上线 MMoE。
- **训练入口**：`train/train_baseline.py`、`evaluate.py`、`publish_gate.py`、`export_rank_model.py`。默认数据是 seed/warehouse。
- **替换原则**：保持候选结构、特征 schema、`manifest` 字段；换 `RankService` 或召回实现后走 publish gate，再切 `current`。

接手做模型优化时建议顺序：

1. 用自己的数据对齐 `data/seed` schema（见 `data/README.md`）。
2. `make pipeline` 出 warehouse 样本。
3. `make train evaluate gate`，门禁通过后再 `rank-export` + `publish`。
4. `make smoke` 看 `model_version`、`rank_scores`、`degrade_flag`。

# 架构说明

## 1. 设计目标

系统服务于 UC 短剧信息流，核心单元是「剧 + 集」，排序必须理解追更进度、系列连续性和新剧探索。工程目标不是堆模型，而是把数据、特征、模型版本、在线服务、实验与降级串成可解释闭环。

## 2. 数据流

```text
ODS 曝光/播放/互动
  -> DWD 曝光对齐消费
  -> 用户/剧/序列特征
  -> 精排与召回样本
  -> 训练（P1）
  -> artifacts/{version}
  -> nearline current 切换
  -> rec-server
```

本地模式：

```text
data/seed/*.csv
  -> offline/local_pipeline.py
  -> data/warehouse/dt=YYYYMMDD
  -> nearline/publish_local.py
  -> artifacts/{version}
```

生产模式用 Hive/Spark/Faiss/Redis 替换同名语义层，不改变在线契约。

## 3. 在线时序

```text
client
  -> RecommendController
  -> RecommendationService
       -> ExperimentService（稳定哈希分桶）
       -> LocalCsvFeatureStore（P0 内存特征，P2 换 Redis）
       -> RecallOrchestrator（并行多路召回）
       -> PrerankService（合并去重、下一集、截断）
       -> RankService（多任务打分与融合）
       -> RerankService（多样性、新剧配额、系列约束）
  -> RecommendResponse
```

## 4. 模块职责

| 模块 | 职责 | 未来拆分 |
|------|------|----------|
| `api` | HTTP 契约、异常、健康检查、管理接口 | gateway |
| `experiment` | 稳定分桶、权重和配额下发 | experiment service |
| `feature` | 用户/剧/序列/上下文特征 | feature service + Redis |
| `recall` | 多路召回与插件 | recall service + Faiss/HNSW |
| `prerank` | 候选合并、下一集选择、轻量打分 | prerank service |
| `rank` | 多任务精排与融合 | rank service + ONNX Runtime |
| `rerank` | 多样性、配额、系列约束 | rerank service |
| `degrade` | 超时、空结果、缺失兜底 | 独立 fallback service |
| `observe` | 日志、指标、trace | Prometheus/日志平台 |

## 5. 关键取舍

1. **单进程模块化而不是多微服务**：本地可跑、边界清晰；流量和团队边界上来后再拆服务，不把空壳服务当架构。
2. **剧级召回 + 集级展开**：剧是消费单元，集是播放单元；直接按集召回会让同剧候选互相挤压。
3. **多任务显式拆开**：点击、有效播放、完播、续播目标不同，P0 先验证融合逻辑，P1 再替换 MMoE。
4. **本地候选与生产契约一致**：P0 用确定性打分，但响应、降级、实验字段与生产一致，避免演示和线上是两套东西。
5. **生成式召回只留插件位**：当前是 Embedding 近邻，不是自回归生成；没有真实生成模型时不宣称上线。详见 [version/v2.md §5.5](version/v2.md)。

## 6. 失败模式

- 用户画像缺失：匿名画像 + 热门保底。
- 单路召回超时：取消该路，其他路继续。
- artifact 指针损坏：保留上一个已加载版本。
- 实验配置损坏：回退内置默认层。
- 本地数据缺失：启动失败并提示执行 seed 脚本，避免带空数据假启动。

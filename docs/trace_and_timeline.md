# 请求链路与时序

以 `POST /api/v1/recommend` 为例。

## 1. 请求

```json
{
  "user_id": "u0001",
  "channel": "feed",
  "device": "ios",
  "limit": 10,
  "debug": true
}
```

## 2. 时序

```text
Controller
  -> validate user_id / clamp limit
  -> ExperimentService
       stable hash(user_id + salt) -> rank_fusion / recall_quota bucket
  -> FeatureSnapshot
       user profile, drama meta, episode meta, progress, genre affinity
  -> RecallOrchestrator
       popular | genre | vector | i2i | exploration | generative
       per-channel quota, parallel, per-path timeout
  -> PrerankService
       merge by drama_id, max score, union recall tags
       filter blacklist, missing drama, completed drama
       attach next episode by progress
       score / truncate
  -> RankService
       click / valid_play / finish / next_ep
       experiment weights -> final score
  -> RerankService
       genre cap, new-drama quota, one item per drama
  -> metrics + structured log
  -> response
```

## 3. 响应

```json
{
  "trace_id": "...",
  "exp_bucket": "rank_fusion=A;recall_quota=B",
  "model_version": "demo-20261203",
  "items": [
    {
      "drama_id": "d012",
      "drama_title": "心动信号·12",
      "genre": "甜宠",
      "episode_id": "d012-e04",
      "episode_no": 4,
      "score": 0.58,
      "recall_tags": ["genre", "vector"],
      "rank_scores": {
        "click": 0.61,
        "valid_play": 0.55,
        "finish": 0.47,
        "next_ep": 0.51
      }
    }
  ],
  "degrade_flag": false,
  "degrade_reasons": [],
  "debug": {
    "latency_ms": 12,
    "recall_sizes": {
      "popular": 30,
      "genre": 30,
      "vector": 30,
      "i2i": 20,
      "exploration": 12,
      "generative": 0
    },
    "rank_weights": {
      "click": 0.25,
      "valid_play": 0.30,
      "finish": 0.25,
      "next_ep": 0.20
    }
  }
}
```

## 4. 定位路径

| 现象 | 先看 |
|------|------|
| 结果为空 | `recall_sizes`、`degrade_reasons`、artifact 指针、seed 数据 |
| 点击高但完播低 | `rank_scores`、时长分布、是否只优化 click |
| 同题材霸屏 | rerank 的 genre cap、召路配额 |
| 冷启用户效果差 | 画像 miss、popular/exploration 配额 |
| 新剧无曝光 | exploration 配额、new-drama slots、热度先验 |
| 延迟升高 | `recall_max_latency_ms`、`prerank_ms`、`rank_ms`、`rerank_ms` |

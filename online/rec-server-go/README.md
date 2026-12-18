# rec-server-go

Java 版 `online/rec-server-java` 的 Go 等价实现（v3）：同样的 HTTP 契约、同样的 artifact 目录、同样的
召回 → 粗排 → 精排 → 重排 链路，只依赖标准库。

## 为什么有这份实现

- **契约一致**：`/health`、`/api/v1/version`、`/api/v1/metrics`、`/metrics`、`POST /api/v1/recommend`、
  `POST /admin/reload` 的字段与 Java 版对齐；`scripts/smoke.sh` 可直接复用。
- **零依赖**：`net/http` + `encoding/json` + 标准库，部署只有一个二进制。
- **同 artifact**：读 `artifacts/{current}` 指向的版本目录（manifest/index_manifest/item_vectors/
  user_vectors/feature_store/rank_model/decision_model/title_embeddings/generative_manifest），
  canary 灰度、热加载、降级、实验分桶（复刻 Java `String.hashCode`）都与 Java 相同。

## 目录

```
online/rec-server-go/
├── cmd/rec-server/main.go       # 入口：读配置、装配、优雅退出
├── internal/api/                # HTTP 路由与错误响应
├── internal/artifact/           # current/canary 指针、stable/canary 分流
├── internal/config/             # application.yml + 环境变量
├── internal/experiment/         # 多层实验分桶（复刻 Java String.hashCode）
├── internal/feature/            # CSV 特征仓 + feature_store + LRU 缓存
├── internal/metrics/            # JSON 快照 + Prometheus 文本
├── internal/model/              # 剧/集/用户/快照/候选
├── internal/prerank/            # 多路合并、挂下一集、粗排打分
├── internal/rank/               # hashed 多任务线性 + 决策融合 + P0 规则兜底
├── internal/recall/             # popular/genre/i2i/exploration/vector/generative + 并行编排
├── internal/rerank/            # 题材上限、新剧配额、同剧去重
├── internal/service/            # 主链路编排
└── internal/yamlmini/           # 最小 YAML 子集解析（只服务 conf）
```

## 构建 / 运行 / 测试

```bash
cd online/rec-server-go
go build ./...
go test ./...
go run ./cmd/rec-server --config ../../conf/local/application.yml
```

默认端口 `:8080`，可用 `SERVER_PORT` / `REC_*` 环境变量覆盖，与 Java 版一致：

```bash
REC_DATA_DIR=$(pwd)/data/seed \
REC_ARTIFACTS_DIR=$(pwd)/artifacts \
REC_EXPERIMENT_CONFIG=$(pwd)/conf/local/exp_layers.yaml \
SERVER_PORT=18080 \
go run ./cmd/rec-server --config conf/local/application.yml
```

## 冒烟

```bash
SERVER_PORT=18080 bash scripts/smoke.sh
```

或手工：

```bash
curl -s localhost:18080/health | python3 -m json.tool
curl -s localhost:18080/api/v1/recommend \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"u0001","channel":"feed","limit":10,"debug":true}' | python3 -m json.tool
```

## 与 Java 版的已知差异

| 项 | Java | Go |
|---|---|---|
| 召回并行 | 线程池 + Future 超时 | goroutine + `time.After` 超时 |
| 向量检索 | HNSW 图搜索 + 暴力回退 | 同算法（图搜索 + 暴力回退），单线程 |
| 精排模型 | hashed 多任务逻辑回归 | 同（FNV-1a + sigmoid），分桶/特征名逐字对齐 |
| ORM/框架 | Spring Boot | 标准库 |
| 序列化 | Jackson（snake_case） | `encoding/json` 结构体 tag |

指标名、降级原因（`user_profile_miss` / `rank_model_fallback` / `recall_timeout:*` /
`empty_after_prerank` / `empty_after_rerank` / `fallback_popular`）与 Java 版保持同名。

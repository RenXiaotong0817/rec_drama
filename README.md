# rec_drama

短剧信息流推荐工程：本地数仓 DAG、训练与发布门禁、近线 artifact、Java 在线服务（召回 → 粗排 → 精排 → 重排）、实验分桶、降级与发布回滚。

本仓库是可独立运行的交接版本。不包含公开大数据集和面试过程稿。默认用 `data/seed` 打通闭环；模型优化请自行换数据与训练参数。

交接阅读顺序：[README.md](README.md) → [HANDOFF.md](HANDOFF.md) → [docs/architecture.md](docs/architecture.md) → [docs/version/v1.md](docs/version/v1.md)  
模型优化目标：[docs/version/v2.md](docs/version/v2.md) · 多语言在线对齐：[docs/version/v3.md](docs/version/v3.md) · 操作：[docs/run/run1.md](docs/run/run1.md) / [docs/run/run2.md](docs/run/run2.md)

关键源码文件头有 `模块 / 作用` 注释；看代码前可先翻 [HANDOFF.md 的「代码怎么读」](HANDOFF.md#代码怎么读)。

---

## 依赖

- Java 17
- Gradle 8.14+（本机可用系统 Gradle；无 wrapper）
- Python 3.9+

```bash
make verify
```

## 一键启动

```bash
make demo
```

会重新生成 seed、跑数仓 DAG、发布 artifact、构建并前台启动服务。

另开终端冒烟：

```bash
make smoke
```

分步：

```bash
make seed
make pipeline DT=20261203
make publish DT=20261203
make build
make run PORT=8080
```

推荐请求：

```bash
curl -s http://127.0.0.1:8080/api/v1/recommend \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"u0001","channel":"feed","device":"ios","limit":10,"debug":true}' \
  | python3 -m json.tool
```

运维：

```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/api/v1/metrics
curl -X POST http://127.0.0.1:8080/admin/reload \
  -H 'X-Admin-Token: local-admin-token'
```

---

## Go / C++ 版服务

同一套契约的两个重写实现，接口（`/api/v1/recommend`、`/health`、`/api/v1/version`、`/api/v1/metrics`、`/metrics`、`/admin/reload`）与 Java 版一致。

```bash
make go-run   PORT=8081    # Go
make cpp-run  PORT=8082    # C++17
make go-test               # go test ./...
make cpp-test              # make test
make parity                # 三端响应对拍（需三端已启动）
```

版本说明见 [docs/version/v3.md](docs/version/v3.md)；实现细节见 `online/rec-server-go/README.md`、`online/rec-server-cpp/README.md`。

---

## 文件夹结构

```text
rec_drama/
├── README.md                 # 本文件：启动与目录说明
├── HANDOFF.md                # 业务、链路、契约（交接讲解）
├── Makefile                  # 本地/发布命令入口
├── conf/                     # 运行配置
│   ├── local/                # 本地 application.yml + 实验层
│   └── prod/                 # 生产形态配置（同语义）
├── data/
│   ├── seed/                 # 可复现小样本（用户/剧/集/曝光/播放）
│   └── README.md             # warehouse 生成方式；如何换自己的数据
├── sql/hive/                 # 生产语义 DDL / ETL
│   ├── ddl/                  # ODS / DWD / 特征 / 样本 / 评估建表
│   └── etl/                  # 日常作业 SQL
├── offline/                  # 本地数仓 DAG（无 Spark 也可跑）
├── train/                    # 基线训练、评估、门禁、精排导出
├── nearline/                 # 特征仓快照、向量索引、发布 current
├── artifacts/                # 运行时生成的不可变版本；仓库内为空
├── online/rec-server-java/        # Spring Boot 在线推荐服务
├── online/rec-server-go/     # Go 重写版在线服务（契约与 Java 版一致）
├── online/rec-server-cpp/    # C++17 重写版在线服务（契约与 Java 版一致）
├── deploy/compose/           # Docker Compose
├── scripts/                  # seed / 构建 / demo / 冒烟 / 发布回滚
└── docs/
    ├── architecture.md       # 架构与取舍
    ├── table_dictionary.md   # 表字典
    ├── trace_and_timeline.md # 请求时序
    └── ops.md                # 发布、回滚、冒烟 checklist
```

一眼对应职责：

| 路径 | 干什么 | 接手改这里当… |
|------|--------|----------------|
| `data/seed/` | 本地样本 | 换业务数据的对照 schema |
| `sql/hive/` | 生产表与 ETL | 上 Hive/Spark 时对齐语义 |
| `offline/` | seed → warehouse | 改离线特征/样本 DAG |
| `train/` | 训练 / 评估 / 门禁 | 做模型优化 |
| `nearline/` | 打 index、发版 | 改发布产物 |
| `artifacts/` | 版本化模型与索引 | 看 `current` 指针 |
| `online/rec-server-java/` | 在线链路（Java） | 改召回/粗排/精排/重排 |
| `online/rec-server-go/` | 在线链路（Go 重写） | 多语言实现对齐 |
| `online/rec-server-cpp/` | 在线链路（C++17 重写） | 多语言实现对齐 |
| `conf/` | 端口、数据目录、实验层 | 改本地/生产配置 |
| `deploy/` | Compose | 容器化部署 |
| `scripts/` | 运维脚本 | 改 CI / 发布流程 |

---

## 数据流

```text
data/seed/*.csv
  -> offline/local_pipeline.py
  -> data/warehouse/dt=YYYYMMDD          # gitignore，本地生成
  -> train/（可选）+ nearline/publish_local.py
  -> artifacts/{version} + artifacts/current
  -> online/rec-server-java
       experiment -> feature -> recall -> prerank -> rank -> rerank
```

生产用 Hive/Spark/Redis/Faiss 替换同名语义层，不改变在线 HTTP 与 artifact 契约。

---

## Make 目标

| 目标 | 作用 |
|------|------|
| `make seed` | 生成确定性本地 seed |
| `make pipeline DT=...` | 跑本地数仓 DAG |
| `make publish DT=...` | 发布 `artifacts/demo-<DT>` 并切换 `current` |
| `make build` / `make run` | 构建 / 启动 rec-server |
| `make demo` | seed → pipeline → publish → build → run |
| `make smoke` | 接口冒烟（服务需已启动） |
| `make verify` | 环境 + 契约校验 |
| `make train` / `evaluate` / `gate` | 基线训练、评估、发布门禁 |
| `make rank-train` / `rank-export` | 基于 seed 的精排训练与导出 |
| `make release` / `rollback` | 发布与回滚 |
| `make ci` | CI 冒烟（含训练开关） |
| `make canary-drill` | 灰度演练（需已有 artifact） |
| `make load-test` | 压测 |
| `make compose` | Docker Compose |

训练默认读 `data/seed` 与 `data/warehouse`。换数据时覆盖变量，例如：

```bash
make train TRAIN_DATA=/path/to/your_seed WAREHOUSE_DIR=/path/to/your_warehouse DT=20261207
```

---

## 在线包边界

```text
api -> experiment -> feature -> recall -> prerank -> rank -> rerank
                                      \-> degrade
                                      \-> observe
```

P0 精排是显式多任务打分；替换模型时改 `RankService` 与 artifact，保留候选/特征契约。

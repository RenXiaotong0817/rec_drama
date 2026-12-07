# 运维 checklist

本地无 Docker 也可跑通：`make demo` + `make smoke`。Compose 见 `deploy/compose/`。

## 环境

```bash
make verify
```

要求 Java 17、Gradle 8.14+、Python 3.9+。首次无 artifact 时，先 `make seed pipeline publish` 再跑依赖 `artifacts/current` 的校验。

## 日常本地闭环

```bash
make seed
make pipeline DT=20261203
make publish DT=20261203
make build
make run PORT=8080
```

另一终端：

```bash
make smoke
```

## 发布

```bash
make release DT=20261203
```

等价于 `scripts/release.sh --dt 20261203 --version release-20261203`：

1. 环境检查
2. 生成 seed
3. 校验 seed 契约
4. 跑 warehouse DAG
5. 校验 warehouse
6. 发布 artifact 并写 `artifacts/current`
7. 校验 artifact 契约

失败时脚本会尝试把 `current` 恢复到发布前版本。

自定义版本：

```bash
bash scripts/release.sh --dt 20261203 --version release-20261203
```

## 回滚

```bash
make rollback
```

默认读 `artifacts/previous`。指定版本：

```bash
bash scripts/rollback.sh --version demo-20261203
```

回滚后建议 `POST /admin/reload` 或重启进程，确认 `/health` 中的 artifact 版本。

## 灰度演练

需要已有 `artifacts/current`：

```bash
make canary-drill
```

底层：`scripts/canary.sh`（`status` / `set` / `promote` / `abort`）。演练结束会尝试恢复原 stable 指针。

## CI

```bash
make ci
```

`scripts/ci_smoke.sh` 会起临时端口（默认 18080）做端到端冒烟。`REC_TRAIN_MODEL=1` 时走训练相关断言。

## 压测

服务先起来：

```bash
make load-test LOAD_REQUESTS=100 LOAD_CONCURRENCY=10
```

结果写到 `data/load-tests/latest.json`（gitignore）。

## 热加载

```bash
curl -X POST http://127.0.0.1:8080/admin/reload \
  -H 'X-Admin-Token: local-admin-token'
```

Token 来自 `conf/local/application.yml` 的 `rec.admin-token`。

## Docker

```bash
make compose
```

当前以无 Docker 的 Make 路径为完整可执行基线。

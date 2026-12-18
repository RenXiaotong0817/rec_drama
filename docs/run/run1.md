# run1：v1 怎么跑

对应能力说明：[docs/version/v1.md](../version/v1.md)

**`v1.md` 本身不能执行**——它是能力快照。真正可跑的是仓库根目录的 `Makefile` / `scripts/`。下面按「第一次接手」写一套可照抄命令。

工作目录必须是仓库根：

```bash
cd /Users/rxt/Desktop/work/rec_drama
# 若从 GitHub clone：
# cd rec_drama
```

---

## 0. 依赖

做什么：确认本机 Java / Gradle / Python 版本够用，避免后面构建或脚本直接报错。

| 依赖 | 要求 |
|------|------|
| Java | 17 |
| Gradle | 8.14+（系统 `gradle` 即可，本仓无 wrapper） |
| Python | 3.9+ |

先检查：

```bash
make verify
```

若还没有 `artifacts/current`，`verify` 里依赖 artifact 的检查可能失败——先做完第 2 节的 seed → publish 再 `make verify`。

---

## 1. 最快：一键 demo

做什么：一条命令打通「造数 → 离线 → 发布 → 构建 → 起服务」，适合先确认环境能跑通。

一个终端：

```bash
make demo
```

等价于：生成 seed → 跑数仓 DAG → 发布 artifact → 构建 Java → **前台启动**服务（默认端口 8080）。

另开一个终端做冒烟：

```bash
cd /Users/rxt/Desktop/work/rec_drama
make smoke
```

停服务：在跑 `make demo` / `make run` 的终端里 `Ctrl+C`。

---

## 2. 分步执行（推荐第一次用这个）

做什么：把闭环拆开执行，方便看清每一步产物落在哪、哪一步挂了。

```bash
cd /Users/rxt/Desktop/work/rec_drama
```

### 2.1 环境

做什么：再检一遍依赖与目录；没有 artifact 时可先跳过，做完 2.2～2.4 再跑。

```bash
make verify
```

### 2.2 本地样本

做什么：生成可复现的用户/剧/集/曝光/播放 CSV，作为离线与在线的默认输入。

```bash
make seed
# 产物：data/seed/*.csv
```

### 2.3 离线数仓 DAG

做什么：把 seed 加工成 DWD/特征/样本表，供训练与发布使用。

```bash
make pipeline DT=20261203
# 产物：data/warehouse/.../dt=20261203/...
```

### 2.4 近线发布

做什么：打包索引/特征等到 `artifacts/{version}`，并切换 `artifacts/current` 供在线加载。

```bash
make publish DT=20261203
# 产物：artifacts/demo-20261203/ 、artifacts/current
```

### 2.5 构建在线服务

做什么：用 Gradle 编译安装 Java `rec-server` 可执行程序。

```bash
make build
# 产物：online/rec-server-java/build/install/rec-server/bin/rec-server
```

### 2.6 启动服务

做什么：前台拉起推荐服务，监听端口，准备接 HTTP 请求。

```bash
make run PORT=8080
```

### 2.7 冒烟 / 手动打接口

做什么：验证健康检查、正常用户推荐、冷启兜底是否都正常。

另开终端：

```bash
cd /Users/rxt/Desktop/work/rec_drama
make smoke
```

或手动打接口：

```bash
# 健康检查：看数据与 model_version 是否加载
curl -s http://127.0.0.1:8080/health | python3 -m json.tool

# 推荐：看召回标签、多任务分、实验桶
curl -s http://127.0.0.1:8080/api/v1/recommend \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"u0001","channel":"feed","device":"ios","limit":10,"debug":true}' \
  | python3 -m json.tool

# 冷启用户：应有结果 + degrade
curl -s http://127.0.0.1:8080/api/v1/recommend \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"new_user_001","channel":"feed","limit":5,"debug":true}' \
  | python3 -m json.tool
```

#### 冒烟时看什么

做什么：对照响应字段，确认链路不是空跑。

| 字段 | 期望 |
|------|------|
| `items` | 非空 |
| `model_version` | 如 `demo-20261203` |
| `exp_bucket` | 有分桶串 |
| `items[].recall_tags` | 有召回通道名 |
| `items[].rank_scores` | 含 click / valid_play / finish / next_ep |
| 冷启 `degrade_flag` | true，原因含 `user_profile_miss` |

---

## 3. 可选：训练 → 导出 → 再发布

做什么：在默认闭环之外，自己训精排/决策模型，导出 JSON，再发进 artifact 给 Java 加载。

默认 `make publish` **不一定**带上训练好的 `rank_model` / `decision_model`（看 publish 参数）。本地精排基线可这样走：

```bash
cd /Users/rxt/Desktop/work/rec_drama

# 需要已有 seed + warehouse
make pipeline DT=20261203

# 训精排基线并导出在线 JSON
make rank-train DT=20261203
make rank-export DT=20261203

# 带精排模型发布（显式传路径）
python3 nearline/publish_local.py \
  --version demo-rank-20261203 \
  --dt 20261203 \
  --rank-model data/seed/models/rank_model.json

# 重建并热加载（或重启 make run）
make build
# 若服务已在跑：
curl -X POST http://127.0.0.1:8080/admin/reload \
  -H 'X-Admin-Token: local-admin-token'
```

### 3.1 决策融合模型（可选）

做什么：在多任务分之上学一层融合权重，发布 `decision_model.json` 供在线 DecisionFusion 使用。

```bash
python3 train/train_decision.py \
  --dt 20261203 \
  --rank-model data/seed/models/seed-online-20261203.json \
  --out data/seed/models/decision_model.json \
  --model-version decision-20261203

python3 nearline/publish_local.py \
  --version demo-decision-20261203 \
  --dt 20261203 \
  --rank-model data/seed/models/rank_model.json \
  --decision-model data/seed/models/decision_model.json
```

### 3.2 评估与门禁

做什么：算离线 AUC 等指标，不达标则拒绝当作可发版模型。

```bash
make train DT=20261203
make evaluate DT=20261203
make gate DT=20261203
```

---

## 4. 常用运维命令

做什么：日常发版、回滚、CI 冒烟、压测的快捷入口（细节见 ops.md）。

```bash
# 发布一整套（含契约校验）
make release DT=20261203

# 回滚到 previous
make rollback

# CI 端到端（临时端口，跑完退出）
make ci

# 压测（服务需已启动）
make load-test LOAD_REQUESTS=100 LOAD_CONCURRENCY=10
```

更全的 checklist 见 [docs/ops.md](../ops.md)。

---

## 5. 常见问题

做什么：对照常见报错快速定位，少走弯路。

| 现象 | 处理 |
|------|------|
| `make verify` 报缺 artifact | 先 `make seed pipeline publish` |
| `make run` 找不到二进制 | 先 `make build` |
| 端口被占 | `make run PORT=18081`，smoke 用 `SERVER_PORT=18081 make smoke` |
| Gradle / Java 版本不对 | 确认 Java 17、`gradle --version` ≥ 8.14 |
| 推荐空列表 | 看 `/health` 是否加载了数据与 `model_version`；必要时重新 `publish` + `reload` |

---

## 6. 和 v1.md 的关系

做什么：分清「说明书」和「操作手册」，避免把能力文档当成脚本执行。

| 文件 | 用途 |
|------|------|
| [docs/version/v1.md](../version/v1.md) | **是什么**：阶段、模型边界、能力说明 |
| **本文件 run1.md** | **怎么跑**：命令、顺序、验收字段 |

跑通 run1 后，再用 v1.md 理解「每一步对应哪一层」。

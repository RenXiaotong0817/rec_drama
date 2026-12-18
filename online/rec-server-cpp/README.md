# rec-server-cpp

离线首页推荐服务的 C++17 实现，与 `online/rec-server-java`（Java）和 `online/rec-server-go` 接口契约保持一致。

## 目录

- `include/rec/`：模块头文件（类型、JSON、YAML 子集、召回、排序、服务、HTTP）
- `src/`：实现
- `tests/test_core.cpp`：核心链路测试

## 构建

```bash
cd online/rec-server-cpp
make -j4          # 产物 build/rec-server-cpp
```

或使用 CMake：

```bash
cd online/rec-server-cpp
cmake -S . -B build-cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake -j4
ctest --test-dir build-cmake --output-on-failure
```

## 运行

```bash
REC_DATA_DIR=../../data/seed \
REC_ARTIFACTS_DIR=../../artifacts \
REC_EXPERIMENT_CONFIG=../../conf/local/exp_layers.yaml \
SERVER_PORT=8080 \
./build/rec-server-cpp --config ../../conf/local/application.yml
```

配置读取顺序：命令行 `--config` → `REC_CONFIG` 环境变量 → `./conf/local/application.yml` → Java 默认配置。
YAML 支持 `${ENV:default}` 占位符，`REC_*` 环境变量可覆盖对应字段。

## 接口

| 路径 | 说明 |
| --- | --- |
| `POST /api/v1/recommend` | 首页推荐，请求字段 `user_id`、`limit`、`channel`、`device`、`debug` |
| `GET /health` | 健康检查（模型、索引、特征版本与降级状态） |
| `GET /api/v1/version` | 版本信息 |
| `GET /api/v1/metrics` | JSON 指标快照 |
| `GET /metrics` | Prometheus 文本指标 |
| `POST /admin/reload` | 热加载制品，需 `X-Admin-Token` 头 |

## 测试

```bash
cd online/rec-server-cpp
make test
```

测试依赖仓库根目录下的 `data/seed` 与 `artifacts/`，缺失时自动跳过。

## 对齐说明

- 召回通道、打分公式、降级原因与 Java 版保持一致
- 重排两轮策略与 Java `RerankService` 一致
- 排序模型、决策融合、向量索引读取 `artifacts/<version>/` 制品，缺失时按 Java 逻辑降级

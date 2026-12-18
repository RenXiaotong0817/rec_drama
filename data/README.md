# data/

本交接仓**只带**可复现的本地小样本 `seed/`。公开数据集**不拷进本仓**（方便 git）；本机可外链引用：

```text
/Users/rxt/Desktop/work/rec_system/data/public
```

KuaiRec 训练实验步骤见 [docs/run/run2kr2.md](../docs/run/run2kr2.md)。适配产物写在 `data/experiments/`（gitignore）。

## seed/

确定性生成（`make seed` → `scripts/generate_seed.py`）：

| 文件 | 内容 |
|------|------|
| `users.csv` | 用户与画像 |
| `dramas.csv` | 剧元数据 |
| `episodes.csv` | 集元数据 |
| `exposures.csv` | 曝光 |
| `plays.csv` | 播放 |
| `history.csv` | 用户消费历史 |
| `split.csv` | 训练/验证/测试划分 |
| `manifest.json` | 规模与随机种子 |
| `models/` | 可选：本地导出的 rank / feature_store / index |

规模大约：300 用户、60 部剧、6000 条曝光。在线服务默认 `REC_DATA_DIR=data/seed`。

## warehouse/

`make pipeline` 由 seed 生成，路径形如 `data/warehouse/dt=YYYYMMDD/`。已加入 `.gitignore`，不要把产物提交进仓。

表语义与 `sql/hive/`、`docs/table_dictionary.md` 一致。

## 换自己的数据

1. 按 seed 的列名与 ID 规则准备 CSV（或改 `offline/local_pipeline.py` 的读入）。
2. 指向新目录跑 DAG：

```bash
python3 offline/local_pipeline.py \
  --dt 20261207 \
  --data-dir /path/to/your_seed \
  --warehouse-dir /path/to/your_warehouse
```

3. 训练覆盖 Make 变量：

```bash
make train TRAIN_DATA=/path/to/your_seed WAREHOUSE_DIR=/path/to/your_warehouse DT=20261207
make evaluate TRAIN_DATA=/path/to/your_seed WAREHOUSE_DIR=/path/to/your_warehouse DT=20261207
make gate
```

4. 发布新 artifact 后切 `current`，再 `make smoke`。

不要把外部大数据直接混进默认 `data/seed`，以免污染可复现基线。

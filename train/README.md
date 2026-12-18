# 训练层（P1）

模型演进、算法对比和本项目落地路径见 [MODEL.md](MODEL.md)。

损失函数、优化器、训练稳定性和可优化点见 [TRAINING.md](TRAINING.md)。

P0 不依赖训练即可完整演示在线链路。P1 在此目录补齐：

- `two_tower.py`：用户塔 + 剧塔，in-batch negatives（`--loss bpr` 可选 pairwise），导出 `item_vectors.json`、`user_vectors.json`、`two_tower_manifest.json`。
- `mmoe.py`：MMoE / shared-bottom 多任务精排（embedding mean-pool + 专家 + gate + 任务塔），同口径对比 hashed 线性；导出权重 JSON + 分任务 AUC/GAUC + gate 使用率。**仅离线实验**，Java 侧尚未接前向（在线仍用 `linear_multitask_v1`）。
- `seq_ranker.py`：多任务精排变体离线实验（`--variant shared_bottom|mmoe|ple|senet|din|hstu|widedeep|deepfm|dcn|combo|epnet|ppnet|pepnet`；序列用 `seq_feature_json`，combo = HSTU 序列 + DCN cross + PLE，ep/pp/pepnet = personal prior 门控），输出 metrics JSON + `.pt`；结论：均不上线，combo 三任务 AUC 最高但 GAUC 无增益（见 `docs/run/run2kr2.md §5.6/§5.9`；完整组合空间见 `docs/model_combinations.md`）。
- `export_rank_model.py`：hashed 线性模型 → 在线可加载 `rank_model.json`（`linear_multitask_v1`，纯 Java 推理）。
- `evaluate.py`：总体 AUC/GAUC、新用户/新剧/通道分层、Recall@K、覆盖率与新颖性。
- `publish_gate.py`：读取 `metrics.json`，关键切片不达标时拒绝切换 `artifacts/current`。

训练只通过 `artifacts/{version}` 契约与在线服务交互，不在 Java 服务内嵌入训练逻辑。

# 训练层（P1）

模型演进、算法对比和本项目落地路径见 [MODEL.md](MODEL.md)。

损失函数、优化器、训练稳定性和可优化点见 [TRAINING.md](TRAINING.md)。

P0 不依赖训练即可完整演示在线链路。P1 在此目录补齐：

- `two_tower.py`：用户塔 + 剧塔，in-batch negatives，导出 `user_tower.pt`、`item_emb.npy`、`id_map.json`。
- `mmoe.py`：MMoE + 短期 target-attention + 长期剧级序列，输出四任务头和 `rank_mmoe.onnx`。
- `export_onnx.py`：固定输入 schema、动态 batch、与 `feature_schema.json` 对齐。
- `evaluate.py`：总体 AUC/GAUC、新用户/新剧/通道分层、Recall@K、覆盖率与新颖性。
- `publish_gate.py`：读取 `metrics.json`，关键切片不达标时拒绝切换 `artifacts/current`。

训练只通过 `artifacts/{version}` 契约与在线服务交互，不在 Java 服务内嵌入训练逻辑。

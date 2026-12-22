# TODO

- [ ] 给 `scripts/extract_group_images.py` 增加时间窗口参数（如 `--since` / `--until`），按指定时间段回溯群历史；当前不着急。手动收集的图片放进 `datasets/incoming/` 后，用 `scripts/import_manual_images.py` 导入。
- [ ] 继续扩充样本并提升模型精度：正在补充不同画风/卡通/低分辨率正样本，以及真实熊猫、普通熊猫表情包等困难负样本；新数据放好后用 `python scripts/retrain.py` 一键补训（导入、抽帧、增量切分、训练、导出 ONNX）。当前模型基于 207 张数据（val F1 0.968 / test F1 0.944 @0.45），旧 199 张模型备份在 `runs/baseline_v2/`；当前基线不视为最终精度。
- [X] 为插件推理补回归测试：固定若干张正/负样本，检查 ONNX 与 PyTorch 输出一致、阈值判断稳定、日志格式、消息级撤回与数据切分；运行方式见 `tests/README.md`。
- [ ] 日志中明确区分显示阈值和撤回阈值：当前 `detected` 使用模型元数据的显示阈值（0.45），自动撤回使用独立的 `recall_threshold`（当前 0.64），例如 0.497 会显示命中但不会撤回。建议在图片日志/撤回事件中打印 `recall_threshold` 和是否达到撤回阈值，减少误判；可在 v1.0.1 顺手处理。
- [ ] 撤回前增加发送者角色预检：发送者为 `admin` / `owner` 时直接跳过撤回并记录原因，避免 OneBot 接口调用成功但 QQ 实际未撤回时仍记录 `recall_success=true`；当前不着急实现。

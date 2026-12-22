# 回归测试

这个目录放自动化回归测试，主要覆盖两层：

- **模型/推理**：固定回归样本的判定、静态/动态帧采样、ONNX 与 PyTorch 输出一致性、test 集质量门槛；
- **插件/软件**：真实 `Image`/`File` 组件处理、目标群过滤、WebChat 输出与日志、消息级撤回、成功/失败事件；
- **数据流程**：近重复分组、增量切分保留旧 val/test、当前数据集的 split 一致性。

所有插件测试使用假事件和假 OneBot bot，不会连接 QQ，也不会真实调用 `delete_msg`。

## 一键运行

从仓库根目录：

```bash
bash scripts/run_tests.sh
```

脚本会分两步：

1. 在 `qqadmin` conda 环境运行 `tests/unit/`；
2. 把 `tests/` 复制到正在运行的 `astrbot` 容器的 `/tmp/meme_admin_tests`，在其中运行 `tests/plugin/`。

## 前置条件

- 模型测试：需要 `qqadmin` 环境，以及本机的 `datasets/` 和 `runs/baseline/`。缺少这些目录时相关测试会 skip，而不是误报失败。
- 插件测试：需要 `astrbot` 容器正在运行，并且容器中已安装 `onnxruntime`（插件依赖）。测试脚本会用 `docker cp` 把测试目录临时放进容器。
- 没有真实 QQ 权限或网络依赖；真实群聊冒烟测试仍需手动做。

## 固定回归样本

`tests/unit/test_model_inference.py` 中的 `FIXED_CASES` 是当前模型的固定回归样本，覆盖：

- 静态正样本、动态 GIF 正样本、hard_positive；
- 清楚负样本、hard_negative（包括当前分数接近撤回阈值的样本）。

测试里写死了当前线上撤回阈值 `0.64`。如果以后修改撤回阈值或模型，失败时应人工确认变化，再更新样本清单和阈值，不要直接忽略。

## 单独运行

```bash
# 模型与数据流程
conda run --no-capture-output -n qqadmin python -m unittest discover -s tests/unit -v

# 插件测试（在容器内，手动复制后运行）
docker cp tests astrbot:/tmp/meme_admin_tests
docker compose -f deploy/astrbot/docker-compose.yml exec -T astrbot \
  python -m unittest discover -s /tmp/meme_admin_tests/plugin -v
```

当前数据上的模型回归脚本会检查：

- ONNX 与 PyTorch 在固定样本上的最大输出差异 < `1e-4`；
- 固定正样本在显示阈值 `0.45` 上命中；
- 固定 hard_negative 分数低于撤回阈值 `0.64`；
- test 集 precision、recall、F1 均 ≥ `0.90`；
- 部署目录中的 `meme_admin.onnx` 与 `runs/baseline` 中的导出一致（如果部署目录存在）。

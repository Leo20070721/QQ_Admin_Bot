# QQ_Admin_Bot

一个个人学习项目：基于 [AstrBot](https://github.com/AstrBotDevs/AstrBot) 搭建 QQ 群管理机器人，通过微调 MobileNetV3-Small 判断表情包中是否包含特定角色，为后续群管理功能打基础。

> 状态：首版模型已接入 AstrBot 插件，自动撤回功能已接入；正在继续改进模型精度。
> 当前已完成：AstrBot + LLBot/QQ 链路、首版数据集、MobileNetV3-Small 基线、ONNX 导出与插件推理接入、自动撤回、回归测试。

## 项目目标

- 判断表情包中是否存在指定主体（先支持一个角色，但按多标签 sigmoid 设计，便于以后扩展可识别的角色数量）；
- 集成到 QQ 群机器人中，为后续群管理功能打基础；
- 原始由 LLM 总结得到的技术约束与路线见 [Goal.md](./Goal.md)。（另注：后续具体实现并不以此为准）

## 当前进度

- [X] Docker Compose 部署 AstrBot；
- [X] 最小 AstrBot 插件 `astrbot_plugin_meme_admin`：接收图片、计算 SHA-256；
- [X] AstrBot ChatUI 本地测试通过；
- [X] 接入 LLBot 与 QQ；
- [X] 表情包数据集首版（当前 207 张：117 正 / 90 负，持续扩充）；已用新数据重训一版模型；
- [X] MobileNetV3-Small 基线训练、评估、ONNX 导出；
- [X] 模型接入插件、日志与回归测试：ONNX 推理已在真实 QQ 群测试通过，回归测试与一键运行脚本已补充；
- [ ] 群管理功能；
- [ ] 跨端部署（手机部署并且 24h 运行）。

## 架构

目标运行时：

```text
QQ 小号 <-> LLBot（NTQQ 协议） <-> OneBot v11 <-> AstrBot <-> 插件 <-> ONNX 模型
```

当前可运行部分：

```text
QQ / WebChat <-> AstrBot <-> meme_admin 插件 <-> ONNX Runtime（CPU）
```

插件对 WebChat 回复图片 SHA-256 和分类概率；对目标 QQ 群默认只记录日志，不自动回复。开启 `recall_enabled` 后，对达到撤回阈值的普通成员消息调用 `delete_msg` 并保存图片与事件；管理员/群主发送的消息通常无法由机器人管理员撤回。

## 当前模型基线

- 训练数据：207 张唯一图片（117 正 / 90 负），train/val/test = 148/28/31；
- 模型：MobileNetV3-Small，冻结卷积骨干，只训练新的线性分类头（577 个可训练参数）；
- 输入：160×160 RGB，每个样本取 3 帧，在帧维度取最大值；
- 阈值：验证集搜索得到 0.45；
- 指标：val F1 0.968，test F1 0.944（2026-12-22，test 31 张；旧 199 张模型 test F1 0.941，备份在 `runs/baseline_v2/`）；
- 当前错误主要来自“普通真实熊猫”和“画风差别较大的熊喵喵”；后续继续补数据后可用 `scripts/retrain.py` 补训。

## 技术栈

| 组件           | 选型                  | 说明                                       |
| -------------- | --------------------- | ------------------------------------------ |
| 机器人应用框架 | AstrBot               | 消息事件、插件、WebUI/ChatUI               |
| 协议端         | LLBot                 | QQ 账号登录，输出 OneBot v11               |
| 模型           | MobileNetV3-Small     | ImageNet 预训练，共享骨干 + 多标签 sigmoid |
| 推理           | ONNX Runtime（CPU）   | 运行在 AstrBot 容器内                      |
| 部署           | Docker Compose / WSL2 | 后续评估迁移到 Android 设备                |

## 目录结构

```text
.
├── Goal.md
├── README.md
├── TODO.md
├── OPERATIONS.md                # 启停与运行手册
├── DATASETS.md                  # 数据集结构与约定
├── deploy/
│   └── astrbot/
│       ├── docker-compose.yml
│       └── data/                # 运行时数据，属于 .gitignore
├── datasets/                    # 本地数据集，属于 .gitignore
├── runs/                        # 训练产物与 ONNX，属于 .gitignore
├── plugins/
│   └── astrbot_plugin_meme_admin/
│       ├── main.py
│       ├── inference.py         # ONNX 推理与帧采样
│       ├── recall_store.py      # 撤回图片与事件存储
│       ├── requirements.txt     # onnxruntime
│       ├── _conf_schema.json
│       └── metadata.yml
├── tests/                       # 回归测试，见 tests/README.md
└── scripts/
    ├── extract_group_images.py
    ├── import_manual_images.py
    ├── label_tool.py
    ├── extract_frames.py
    ├── make_splits.py
    ├── retrain.py              # 一键补训流程
    ├── run_tests.sh            # 一键运行模型与插件测试
    ├── train_baseline.py
    └── export_onnx.py
```

## 模型训练与推理

训练环境为 `qqadmin` conda 环境：

```bash
conda activate qqadmin
cd /home/leo0721/DSH/QQ_Admin_Bot
```

数据目录结构和维护约定见 [DATASETS.md](./DATASETS.md)。

### 一键补训（推荐）

新图片放入 `datasets/incoming/xiongmiaomiao/<类别>/` 后，在 `qqadmin` 环境运行：

```bash
# 先看看会处理哪些新文件
python scripts/retrain.py --dry-run

# 只导入、抽帧、增量切分，不训练
python scripts/retrain.py --prepare-only

# 完整补训：导入 → 抽帧 → 增量切分 → 备份 → 训练 → 导出 ONNX
python scripts/retrain.py

# 训练后直接部署并重启 AstrBot（可选）
python scripts/retrain.py --deploy

# 已经训练好，只部署当前 runs/baseline（可选）
python scripts/retrain.py --deploy-only
```

`retrain.py` 默认只训练和导出，不修改线上部署；它会把 `runs/baseline` 备份到 `runs/backups/`，并打印新旧模型的验证集指标对比。新导入的源文件会自动移到对应目录的 `used/`。

### 手动逐步执行（等价流程）

```bash
python3 scripts/import_manual_images.py --source-dir "$PWD/datasets/incoming/xiongmiaomiao/positive" \
  --exclude-dir used --character xiongmiaomiao --label 1 --mark-used
python3 scripts/import_manual_images.py --source-dir "$PWD/datasets/incoming/xiongmiaomiao/hard_positive" \
  --exclude-dir used --character xiongmiaomiao --label 1 --mark-used
python3 scripts/import_manual_images.py --source-dir "$PWD/datasets/incoming/xiongmiaomiao/hard_negative" \
  --exclude-dir used --character xiongmiaomiao --label 0 --mark-used
python3 scripts/import_manual_images.py --source-dir "$PWD/datasets/incoming/xiongmiaomiao/negative" \
  --exclude-dir used --character xiongmiaomiao --label 0 --mark-used

python scripts/extract_frames.py

# 增量加入新数据时：保留已有 val/test，新组默认进 train
python scripts/make_splits.py --preserve-splits
# 如果要从零重建切分（会重新打乱 train/val/test），才使用：
# python scripts/make_splits.py

python scripts/train_baseline.py
python scripts/export_onnx.py
```

把导出的模型放到 AstrBot 容器的 data 目录（该目录不进入 Git）：

```bash
mkdir -p deploy/astrbot/data/models
cp runs/baseline/meme_admin.onnx runs/baseline/meme_admin_meta.json deploy/astrbot/data/models/
```

首次部署需要安装插件依赖并重启 AstrBot：

```bash
cd deploy/astrbot
docker compose exec astrbot python3 -m pip install -r /AstrBot/data/plugins/astrbot_plugin_meme_admin/requirements.txt
docker compose restart astrbot
```

插件配置里可以设置 `inference_enabled`、`model_path` 和 `metadata_path`；默认路径是 `/AstrBot/data/models/meme_admin.onnx` 和 `/AstrBot/data/models/meme_admin_meta.json`。

## 快速开始

前置：已安装 Docker 和 Docker Compose v2。

```bash
git clone git@github.com:Leo20070721/QQ_Admin_Bot.git
cd QQ_Admin_Bot/deploy/astrbot
docker compose up -d
docker compose logs astrbot | grep -i "password"
```

打开 http://localhost:6185，用日志里的初始密码登录。

在 ChatUI 中：

- 发送 `/memestatus` 查看插件状态和模型加载情况；
- 上传图片，插件会回复图片数量、SHA-256 前缀和每个角色的推理结果。

另注：

- 插件通过 `../../plugins:/AstrBot/data/plugins` 挂载到容器；
- `data/` 和 `runs/` 已加入 `.gitignore`，不会提交运行时数据、模型和密钥。

## 回归测试

项目自带模型/推理、数据流程和插件行为回归测试，详细说明见 [tests/README.md](./tests/README.md)。

```bash
bash scripts/run_tests.sh
```

脚本会先在 `qqadmin` 环境运行单元与模型测试，再把测试目录临时复制到运行中的 `astrbot` 容器中运行插件测试。模型测试需要本机的 `datasets/` 与 `runs/baseline/`；插件测试使用模拟事件，不会真实撤回 QQ 消息。

## 声明

1. 个人学习项目，不对安全性、稳定性的问题做保证；
2. 第三方协议端和签名服务存在账号风险，请谨慎使用。

[GitHub：Leo20070721](https://github.com/Leo20070721/)
Leo20070721@foxmail.com

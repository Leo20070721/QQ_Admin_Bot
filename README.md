# QQ_Admin_Bot

一个个人学习项目：基于 [AstrBot](https://github.com/AstrBotDevs/AstrBot) 搭建 QQ 群管理机器人，并计划通过微调 MobileNetV3-Small 用以判断表情包中是否包含特定角色，然后决定是否执行撤回策略。

> 状态：初步开发中。
> 当前已完成：AstrBot 与自定义插件的本地 ChatUI 测试

## 项目目标

- 判断表情包中是否存在指定主体（先支持一个角色，但是按照多标签 sigmoid 设计，便于以后拓展可识别的角色数量）；
- 集成到 QQ 群机器人中，为后续群管理功能打基础；
- 原始由LLM总结得到的技术约束与路线见 [Goal.md](./Goal.md)。（另注：后续具体实现并不以此为准）

## 当前进度

- [X] Docker Compose 部署 AstrBot；
- [X] 最小 AstrBot 插件 `astrbot_plugin_meme_admin`：接收图片、计算 SHA-256 并回复；
- [X] AstrBot ChatUI 本地测试通过；
- [ ] 接入 LLBot 与 QQ；
- [ ] 表情包数据集整理与标注；
- [ ] 微调 MobileNetV3-Small、评估、导出 ONNX；
- [ ] 模型接入插件、日志与回归测试；
- [ ] 群管理功能；
- [ ] 跨端部署（手机部署并且24h运行）。

## 架构

目标运行时：

```text
QQ 小号 <-> LLBot（NTQQ 协议） <-> OneBot v11 <-> AstrBot <-> 插件 <-> ONNX 模型
```

当前可运行部分：

```text
ChatUI (WebChat) <-> AstrBot <-> meme_admin 插件（接收图片 + SHA-256）
```

## 技术栈

| 组件           | 选型                  | 说明                                       |
| -------------- | --------------------- | ------------------------------------------ |
| 机器人应用框架 | AstrBot               | 消息事件、插件、WebUI/ChatUI               |
| 协议端         | LLBot（计划）         | QQ 账号登录，输出 OneBot v11               |
| 模型           | MobileNetV3-Small     | ImageNet 预训练，共享骨干 + 多标签 sigmoid |
| 推理           | ONNX Runtime（CPU）   | 详见 Goal.md                               |
| 部署           | Docker Compose / WSL2 | 后续评估迁移到 Android 设备                |

## 目录结构

```text
.
├── Goal.md
├── README.md
├── deploy/
│   └── astrbot/
│       ├── docker-compose.yml
│       └── data/                # 运行时数据，属于.gitignore
└── plugins/
    └── astrbot_plugin_meme_admin/
        ├── main.py
        └── metadata.yml
```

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

发送 /memestatus 查看插件状态；
上传图片，插件会回复收到的图片数量和 SHA-256 前缀。
另注：
插件通过 ../../plugins:/AstrBot/data/plugins 挂载到容器；
data/ 已加入 .gitignore，不会提交运行时数据和密钥。

## 声明

1. 个人学习项目，不对安全性、稳定性的问题做保证
2. 第三方协议端和签名服务存在账号风险，请谨慎使用

[GitHub：Leo20070721](https://github.com/Leo20070721/)
Leo20070721@foxmail.com

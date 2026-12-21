# 运行与启停手册

本项目的常驻服务由 Docker Compose 管理，包含两个容器：

- `astrbot`：机器人应用框架、插件、模型推理；WebUI：<http://localhost:6185>
- `llbot`：QQ 协议端、小号登录；WebUI：<http://localhost:3081>

所有数据都保存在宿主机挂载目录中，停止容器不会丢失数据：

- AstrBot 数据：`deploy/astrbot/data/`
- LLBot 数据：`deploy/llbot/data/`
- 数据集与训练产物：`datasets/`、`runs/`

## 一页命令速查

```bash
cd /home/leo0721/DSH/QQ_Admin_Bot/deploy/astrbot
docker compose ps                  # 查看状态
docker compose stop                # 停止所有服务
docker compose up -d               # 启动所有服务
docker compose logs --tail=80 astrbot
docker compose logs --tail=80 llbot
```

## 夜间/离开时关闭

推荐先停止 QQ 协议端，再停止机器人应用端：

```bash
cd /home/leo0721/DSH/QQ_Admin_Bot/deploy/astrbot
docker compose stop llbot
docker compose stop astrbot
docker compose ps
```

也可以一次停止全部：

```bash
docker compose stop
```

说明：

- `docker compose stop` 只停止容器，容器和配置都保留，第二天启动更快。
- `docker compose down` 会删除容器和网络，但不会删除宿主机的 bind mount 数据；一般不需要，保留 `stop` 即可。
- **不要删除 `deploy/astrbot/data/`、`deploy/llbot/data/`，也不要执行 `docker compose down -v`。**
- 不需要专门在 QQ 里退出小号；停止 LLBot 后它就停止收发 QQ 消息。
- Compose 使用了 `restart: unless-stopped`：通过 `docker compose stop` 手动停掉的容器，不会因为 Docker 重启而自动起来，需要下次手动 `up -d`。

如果白天只是开发插件、不想让机器人接收真实 QQ 消息，可以只停协议端：

```bash
docker compose stop llbot
```

此时 AstrBot WebUI 仍可访问，可用 ChatUI 做本地测试；要重新接 QQ 时再启动 LLBot。

## 白天重新启动

先确认 Windows 上的 Docker Desktop 已经运行，然后：

```bash
cd /home/leo0721/DSH/QQ_Admin_Bot/deploy/astrbot
docker compose up -d
docker compose ps
```

`up -d` 会按依赖启动 `astrbot` 和 `llbot`。启动后检查：

```bash
docker compose logs --tail=80 astrbot | grep -E 'aiocqhttp|ONNX 模型|meme_admin|error'
docker compose logs --tail=80 llbot | grep -iE 'login|connect|error'
```

需要确认：

1. AstrBot 正常启动并加载了模型；
2. LLBot 已连接到 AstrBot 的 OneBot 反向 WebSocket；
3. 小号登录状态正常。如果登录态失效，打开 <http://localhost:3081> 重新扫码。

## 只重启某一个服务

改插件或模型后，只重启应用端：

```bash
docker compose restart astrbot
```

改 LLBot 配置或网络连接后，只重启协议端：

```bash
docker compose restart llbot
```

只改插件代码时，也可以直接在 AstrBot WebUI 的插件页点“重载插件”。

## 验证端口与日志

```bash
docker compose ps
docker compose logs --tail=100 astrbot
docker compose logs --tail=100 llbot
```

主要端口：

- `6185`：AstrBot WebUI
- `6199`：AstrBot 的 OneBot v11 反向 WebSocket
- `3081`：LLBot WebUI（宿主机映射）
- `13000`：LLBot OneBot HTTP API（只绑定本机）

## 常见现象

- **管理员/群主发的消息触发撤回但没有真的撤回**：QQ 权限限制，机器人管理员通常不能撤回群主或其他管理员的消息；OneBot 调用可能不报错，但 QQ 端不会删除，事件里的 `recall_success=true` 只表示接口调用没有抛异常。
- **重启后 LLBot 一直重连**：先看 LLBot 是否已登录、AstrBot 是否已启动；检查两端 OneBot token 是否一致。
- **停止后 WebUI 打不开**：确认 Docker Desktop 在运行，并且是用 `docker compose up -d` 启动，而不是只启动了一个容器或只停了另一个。

import hashlib
from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import Image
from astrbot.api.star import Context, Star


class MemeAdminPlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.config = config

    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.command("memestatus")
    async def memestatus(self, event: AstrMessageEvent):
        """查看插件是否加载成功。"""
        yield event.plain_result(
            "MemeAdmin v0.1.0 已加载：可接收图片并计算 sha256，分类模型尚未接入。\n"
        )
        event.stop_event()

    @filter.event_message_type(filter.EventMessageType.ALL)
    async def on_image_message(self, event: AstrMessageEvent):
        images = [
            comp for comp in event.message_obj.message if isinstance(comp, Image)
        ]
        if not images:
            return

        platform = event.get_platform_name()
        group_id = event.get_group_id() or ""
        sender_id = event.get_sender_id()

        lines = []

        allowed_group_ids = {
            str(group).strip() for group in self.config.get("target_group_ids", [])
        }
        if platform != "webchat" and group_id not in allowed_group_ids:
            return

        for i, image in enumerate(images, 1):
            try:
                path = await image.convert_to_file_path()
                with open(path, "rb") as f:
                    digest = hashlib.sha256(f.read()).hexdigest()
                logger.info(
                    f"[meme_admin] 图{i} platform={platform} group={group_id} "
                    f"user={sender_id} path={path} sha256={digest}"
                )
                lines.append(f"图{i} sha256={digest[:16]}…")
            except Exception as e:
                logger.error(f"[meme_admin] 读取图片{i}失败: {e}")
                lines.append(f"图{i} 读取失败: {e}")

        if platform == "webchat":
            yield event.plain_result(
                f"收到 {len(images)} 张图片\n" + "\n".join(lines)
            )
            event.stop_event()

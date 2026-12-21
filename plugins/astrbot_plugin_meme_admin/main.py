import hashlib
from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import Image
from astrbot.api.star import Context, Star

class MemeAdminPlugin(Star):
	def __init__(self, context: Context):
		super().__init__(context)

	@filter.command("memestatus")
	async def memestatus(self, event: AstrMessageEvent):
		yield event.plain_result("MemeAdmin v0.1.0已加载：可计算图片 sha256，分类模型尚未接入。\n")
		event.stop_event()

	@filter.event_message_type(filter.EventMessageType.ALL)
	async def on_image_message(self, event: AstrMessageEvent):
		images = [
			comp for comp in event.message_obj.message if isinstance(comp, Image)
		]
		if not images:
			return

		lines=[]
		for i,image in enumerate(images, 1):
			try:
				path = await image.convert_to_file_path()
				with open(path, "rb") as f:
					digest = hashlib.sha256(f.read()).hexdigest()
				logger.info(f"[meme_admin] 图{i} path={path} sha256={digest}")
				lines.append(f"图{i} sha256={digest[:16]}...")
			except Exception as e:
				logger.error(f"[meme_admin] 图{i} 读取失败：{e}")
				lines.append(f"图{i} 读取失败：{e}")

		yield event.plain_result( f"收到 {len(images)} 张图片\n" + "\n".join(lines) )
		event.stop_event()

import asyncio
import hashlib
from pathlib import Path

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import File, Image
from astrbot.api.star import Context, Star

try:
    from .inference import MemeClassifier
except ImportError:  # 兼容按普通脚本方式加载
    from inference import MemeClassifier

PLUGIN_VERSION = "0.2.0"
DEFAULT_MODEL_PATH = "/AstrBot/data/models/meme_admin.onnx"
DEFAULT_METADATA_PATH = "/AstrBot/data/models/meme_admin_meta.json"
IMAGE_FILE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".jfif",
    ".png",
    ".gif",
    ".webp",
    ".bmp",
    ".avif",
    ".tif",
    ".tiff",
}


def _is_image_file_component(component: File) -> bool:
    """QQ 里以“文件”方式上传的图片仍然要参与检测。"""
    name = str(component.name or "").strip()
    return Path(name).suffix.lower() in IMAGE_FILE_SUFFIXES


class MemeAdminPlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.config = config
        self.classifier = None
        self.classifier_error = ""

        if bool(self.config.get("inference_enabled", True)):
            model_path = str(self.config.get("model_path") or DEFAULT_MODEL_PATH)
            metadata_path = str(
                self.config.get("metadata_path") or DEFAULT_METADATA_PATH
            )
            try:
                self.classifier = MemeClassifier(model_path, metadata_path)
                logger.info(
                    f"[meme_admin] ONNX 模型已加载: {model_path}, "
                    f"characters={self.classifier.characters}, "
                    f"thresholds={self.classifier.thresholds}"
                )
            except Exception as exc:
                self.classifier_error = str(exc)
                logger.warning(
                    f"[meme_admin] 模型未加载，图片仍会记录 SHA-256: {exc}"
                )

    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.command("memestatus")
    async def memestatus(self, event: AstrMessageEvent):
        """查看插件和模型是否加载成功。"""
        if self.classifier is not None:
            thresholds = ", ".join(
                f"{self.classifier.display_name(character)}="
                f"{self.classifier.thresholds.get(character, 0.5):.2f}"
                for character in self.classifier.characters
            )
            model_line = (
                f"模型已加载：{len(self.classifier.characters)} 个角色 "
                f"({', '.join(self.classifier.characters)}), 阈值: {thresholds}"
            )
        else:
            reason = self.classifier_error or "inference_enabled=false"
            model_line = f"模型未加载：{reason}"

        yield event.plain_result(
            f"MemeAdmin v{PLUGIN_VERSION} 已加载。\n"
            f"{model_line}\n"
            f"模型路径：{self.config.get('model_path') or DEFAULT_MODEL_PATH}\n"
        )
        event.stop_event()

    @filter.event_message_type(filter.EventMessageType.ALL)
    async def on_image_message(self, event: AstrMessageEvent):
        image_components = [
            comp
            for comp in event.message_obj.message
            if isinstance(comp, Image)
            or (
                isinstance(comp, File)
                and _is_image_file_component(comp)
            )
        ]
        if not image_components:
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

        for i, component in enumerate(image_components, 1):
            try:
                if isinstance(component, Image):
                    path = await component.convert_to_file_path()
                    component_kind = "image"
                else:
                    path = await component.get_file()
                    component_kind = "file"
                    if not path:
                        raise ValueError("文件下载失败或没有可用路径")

                with open(path, "rb") as f:
                    digest = hashlib.sha256(f.read()).hexdigest()
                logger.info(
                    f"[meme_admin] 图{i} component={component_kind} "
                    f"platform={platform} group={group_id} "
                    f"user={sender_id} path={path} sha256={digest}"
                )
                line = f"图{i} sha256={digest[:16]}…"

                if self.classifier is not None:
                    try:
                        result = await asyncio.to_thread(
                            self.classifier.predict_file, path
                        )
                        score_parts = []
                        for character in self.classifier.characters:
                            score = result["scores"][character]
                            threshold = result["thresholds"][character]
                            name = self.classifier.display_name(character)
                            hit = "命中" if character in result["detected"] else "未命中"
                            score_parts.append(
                                f"{name}={score:.3f}（阈值{threshold:.2f}，{hit}）"
                            )
                        line += " | " + "；".join(score_parts)
                        logger.info(
                            f"[meme_admin] 图{i} scores={result['scores']} "
                            f"detected={result['detected']} "
                            f"frames={result['sampled_frames']}/{result['total_frames']}"
                        )
                    except Exception as exc:
                        logger.error(f"[meme_admin] 图{i} 推理失败: {exc}")
                        line += f" | 推理失败: {exc}"
                else:
                    line += f" | 模型未加载: {self.classifier_error}"

                lines.append(line)
            except Exception as e:
                logger.error(f"[meme_admin] 读取图片{i}失败: {e}")
                lines.append(f"图{i} 读取失败: {e}")

        if platform == "webchat":
            yield event.plain_result(
                f"收到 {len(image_components)} 张图片\n" + "\n".join(lines)
            )
            event.stop_event()

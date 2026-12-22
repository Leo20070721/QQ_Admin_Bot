import asyncio
import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import File, Image
from astrbot.api.star import Context, Star
from astrbot.api.util import get_astrbot_data_path

try:
    from .inference import MemeClassifier
    from .recall_store import RecallStore
except ImportError:  # 兼容按普通脚本方式加载
    from inference import MemeClassifier
    from recall_store import RecallStore


def _read_plugin_version() -> str:
    """从同目录 metadata.yml 读取版本号，避免和 AstrBot 插件元数据不同步。"""
    metadata_path = Path(__file__).resolve().with_name("metadata.yml")
    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or not metadata.get("version"):
        raise ValueError(f"metadata.yml 缺少 version 字段: {metadata_path}")
    return str(metadata["version"])


PLUGIN_VERSION = _read_plugin_version()
DEFAULT_MODEL_PATH = "/AstrBot/data/models/meme_admin.onnx"
DEFAULT_METADATA_PATH = "/AstrBot/data/models/meme_admin_meta.json"
DEFAULT_RECALL_THRESHOLD = 0.64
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

        self.recall_enabled = bool(self.config.get("recall_enabled", False))
        try:
            self.recall_threshold = float(
                self.config.get("recall_threshold", DEFAULT_RECALL_THRESHOLD)
            )
        except (TypeError, ValueError):
            self.recall_threshold = DEFAULT_RECALL_THRESHOLD
        self.recall_store = None
        self.recall_store_error = ""

        if self.recall_enabled:
            try:
                base_dir = (
                    Path(get_astrbot_data_path())
                    / "plugin_data"
                    / "astrbot_plugin_meme_admin"
                    / "recalled"
                )
                self.recall_store = RecallStore(base_dir)
                logger.info(
                    f"[meme_admin] 撤回图片保存目录: {self.recall_store.base_dir}"
                )
            except Exception as exc:
                self.recall_store_error = str(exc)
                logger.error(f"[meme_admin] 撤回图片保存目录初始化失败: {exc}")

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

        if self.recall_store is not None:
            recall_line = (
                f"自动撤回：开启，阈值 {self.recall_threshold:.2f}；"
                "触发时调用 delete_msg，成功后保存图片和事件"
            )
        elif self.recall_enabled:
            recall_line = (
                f"自动撤回：开启但初始化失败 ({self.recall_store_error})，"
                f"阈值 {self.recall_threshold:.2f}"
            )
        else:
            recall_line = f"自动撤回：关闭，阈值 {self.recall_threshold:.2f}"

        yield event.plain_result(
            f"MemeAdmin v{PLUGIN_VERSION} 已加载。\n"
            f"{model_line}\n"
            f"{recall_line}\n"
            f"模型路径：{self.config.get('model_path') or DEFAULT_MODEL_PATH}\n"
        )
        event.stop_event()

    async def _recall_message(
        self,
        event: AstrMessageEvent,
        candidates,
        *,
        platform: str,
        group_id: str,
        sender_id: str,
        sender_name: str,
        message_id: str,
        message_text: str,
    ) -> None:
        """消息级撤回：先保存候选图片，再调用一次 delete_msg。

        撤回成功后保留本次新增图片并写入一条消息级事件；
        撤回失败时清理本次新增图片，事件记录仍然保留以便排查。
        """
        if self.recall_store is None:
            return

        now = time.time()
        timestamp = datetime.fromtimestamp(now, timezone.utc).isoformat()
        prepared = []  # (image_record, destination, created)

        for candidate in candidates:
            result = candidate["result"]
            triggered = (
                self.classifier is not None
                and any(
                    result["scores"][character] >= self.recall_threshold
                    for character in self.classifier.characters
                )
            )
            image_record = {
                "index": candidate["index"],
                "sha256": candidate["digest"],
                "component": candidate["component_kind"],
                "component_name": candidate["component_name"],
                "scores": result["scores"],
                "thresholds": result["thresholds"],
                "detected": result["detected"],
                "sampled_frames": result["sampled_frames"],
                "total_frames": result["total_frames"],
                "recall_triggered": triggered,
                "saved_file": None,
            }

            destination = None
            created = False
            try:
                source = Path(candidate["path"])
                suffix = source.suffix.lower() or ".img"
                final_path = (
                    self.recall_store.images_dir
                    / f"{candidate['digest']}{suffix}"
                )
                existed = final_path.exists()
                destination = self.recall_store.save_image(
                    candidate["path"], candidate["digest"]
                )
                image_record["saved_file"] = str(
                    destination.relative_to(self.recall_store.base_dir)
                )
                created = not existed
            except Exception as exc:
                image_record["save_error"] = str(exc)
                logger.error(
                    f"[meme_admin] 图{candidate['index']} 撤回图片保存失败: {exc}"
                )

            prepared.append((image_record, destination, created))

        event_record = {
            "timestamp": timestamp,
            "timestamp_unix": now,
            "platform": platform,
            "group_id": group_id,
            "message_id": message_id,
            "sender_id": sender_id,
            "sender_name": sender_name,
            "message_text": message_text,
            "recall_threshold": self.recall_threshold,
            "recall_attempted": False,
            "recall_success": False,
            "recall_error": "",
            "images": [record for record, _, _ in prepared],
        }

        try:
            bot = getattr(event, "bot", None)
            if bot is None or not hasattr(bot, "call_action"):
                raise RuntimeError("当前事件没有可用的 OneBot call_action")

            raw_message_id = getattr(event.message_obj, "message_id", message_id)
            api_message_id = raw_message_id
            if isinstance(raw_message_id, str) and raw_message_id.lstrip("-").isdigit():
                api_message_id = int(raw_message_id)

            event_record["recall_attempted"] = True
            await bot.call_action("delete_msg", message_id=api_message_id)
            event_record["recall_success"] = True
        except Exception as exc:
            event_record["recall_error"] = str(exc)
            logger.error(
                f"[meme_admin] 撤回消息失败 message_id={message_id}: {exc}"
            )
            # 撤回失败时不保留本次新增的图片。
            for image_record, destination, created in prepared:
                if not created or destination is None:
                    continue
                try:
                    destination.unlink(missing_ok=True)
                    image_record["saved_file"] = None
                except Exception as cleanup_exc:
                    image_record["cleanup_error"] = str(cleanup_exc)
                    logger.error(
                        f"[meme_admin] 清理未撤回图片失败 {destination}: "
                        f"{cleanup_exc}"
                    )

        event_record["saved_image_count"] = sum(
            1 for record, _, _ in prepared if record.get("saved_file")
        )

        try:
            self.recall_store.append_event(event_record)
        except Exception as exc:
            logger.error(f"[meme_admin] 撤回事件记录写入失败: {exc}")

        if event_record["recall_success"]:
            logger.info(
                f"[meme_admin] 已撤回消息 message_id={message_id}，"
                f"保存 {event_record['saved_image_count']} 张图片"
            )
        elif event_record["recall_attempted"]:
            logger.warning(
                f"[meme_admin] 撤回失败 message_id={message_id}: "
                f"{event_record['recall_error']}"
            )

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
        processed_candidates = []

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
                    component_name = ""
                else:
                    path = await component.get_file()
                    component_kind = "file"
                    component_name = str(component.name or "")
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

                        processed_candidates.append(
                            {
                                "index": i,
                                "path": path,
                                "digest": digest,
                                "component_kind": component_kind,
                                "component_name": component_name,
                                "result": result,
                            }
                        )
                        if self.recall_enabled and any(
                            result["scores"][character]
                            >= self.recall_threshold
                            for character in self.classifier.characters
                        ):
                            line += f" | 达到撤回阈值 {self.recall_threshold:.2f}"
                    except Exception as exc:
                        logger.error(f"[meme_admin] 图{i} 推理失败: {exc}")
                        line += f" | 推理失败: {exc}"
                else:
                    line += f" | 模型未加载: {self.classifier_error}"

                lines.append(line)
            except Exception as e:
                logger.error(f"[meme_admin] 读取图片{i}失败: {e}")
                lines.append(f"图{i} 读取失败: {e}")

        triggered_message = (
            platform == "aiocqhttp"
            and self.recall_enabled
            and self.recall_store is not None
            and self.classifier is not None
            and any(
                any(
                    candidate["result"]["scores"][character]
                    >= self.recall_threshold
                    for character in self.classifier.characters
                )
                for candidate in processed_candidates
            )
        )
        if triggered_message:
            try:
                await self._recall_message(
                    event,
                    processed_candidates,
                    platform=platform,
                    group_id=str(group_id),
                    sender_id=str(sender_id),
                    sender_name=str(event.get_sender_name()),
                    message_id=str(getattr(event.message_obj, "message_id", "")),
                    message_text=str(getattr(event, "message_str", "") or ""),
                )
            except Exception as exc:
                logger.error(f"[meme_admin] 处理消息撤回失败: {exc}")

        if platform == "webchat":
            yield event.plain_result(
                f"收到 {len(image_components)} 张图片\n" + "\n".join(lines)
            )
            event.stop_event()

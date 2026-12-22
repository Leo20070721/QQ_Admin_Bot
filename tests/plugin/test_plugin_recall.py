"""AstrBot 插件侧回归测试。

在正在运行的 AstrBot 容器里执行；使用真实 Image/File 组件和假的事件/bot，
不会连接 QQ，也不会真正调用 delete_msg。
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from PIL import Image as PILImage
from astrbot.api.message_components import File, Image

PLUGIN_DIR = Path(
    os.environ.get(
        "MEME_ADMIN_PLUGIN_DIR",
        "/AstrBot/data/plugins/astrbot_plugin_meme_admin",
    )
)
if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))

import main  # noqa: E402

TARGET_GROUP = "625653645"
CHARACTER = "xiongmiaomiao"


def make_image_file(path: Path, color=(255, 0, 0)) -> Path:
    PILImage.new("RGB", (32, 32), color).save(path)
    return path


class StubClassifier:
    characters = [CHARACTER]
    thresholds = {CHARACTER: 0.45}
    display_names = {CHARACTER: "熊喵喵"}

    def __init__(self, default_score=0.9, scores_by_name=None):
        self.default_score = default_score
        self.scores_by_name = dict(scores_by_name or {})
        self.calls = []

    def display_name(self, character):
        return self.display_names.get(character, character)

    def predict_file(self, path):
        path = Path(path)
        self.calls.append(path)
        score = self.scores_by_name.get(path.name, self.default_score)
        return {
            "scores": {CHARACTER: score},
            "thresholds": {CHARACTER: 0.45},
            "detected": [CHARACTER] if score >= 0.45 else [],
            "sampled_frames": 1,
            "total_frames": 1,
        }


class FakeBot:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    async def call_action(self, action, **params):
        self.calls.append((action, params))
        if self.fail:
            raise RuntimeError("mock delete_msg failure")
        return None


class FakeLogger:
    def __init__(self):
        self.messages = []

    def info(self, message, *args, **kwargs):
        self.messages.append(str(message))

    def warning(self, message, *args, **kwargs):
        self.messages.append(str(message))

    def error(self, message, *args, **kwargs):
        self.messages.append(str(message))


class FakeMessageObject:
    def __init__(self, components, message_id):
        self.message = components
        self.message_id = str(message_id)


class FakeEvent:
    def __init__(
        self,
        components,
        *,
        platform="webchat",
        group_id="",
        sender_id="10001",
        sender_name="tester",
        message_id="-1001",
        message_text="test message",
        bot_fail=False,
    ):
        self.message_obj = FakeMessageObject(components, message_id)
        self.message_str = message_text
        self.bot = FakeBot(fail=bot_fail)
        self.platform = platform
        self.group_id = group_id
        self.sender_id = sender_id
        self.sender_name = sender_name
        self.results = []
        self.stopped = False

    def get_platform_name(self):
        return self.platform

    def get_group_id(self):
        return self.group_id

    def get_sender_id(self):
        return self.sender_id

    def get_sender_name(self):
        return self.sender_name

    def plain_result(self, text):
        self.results.append(text)
        return text

    def stop_event(self):
        self.stopped = True


class PluginRecallTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def make_plugin(
        self,
        classifier,
        *,
        recall_enabled=True,
        target_groups=None,
        recall_threshold=0.64,
    ):
        plugin = object.__new__(main.MemeAdminPlugin)
        plugin.config = {
            "target_group_ids": list(target_groups or [TARGET_GROUP]),
            "model_path": "unused.onnx",
            "metadata_path": "unused.json",
        }
        plugin.classifier = classifier
        plugin.classifier_error = ""
        plugin.recall_enabled = recall_enabled
        plugin.recall_threshold = recall_threshold
        plugin.recall_store = (
            main.RecallStore(self.tmp / "recalled") if recall_enabled else None
        )
        plugin.recall_store_error = ""
        return plugin

    async def collect(self, plugin, event):
        async for _ in plugin.on_image_message(event):
            pass

    def test_plugin_version_reads_metadata_yml(self):
        metadata = yaml.safe_load(
            (PLUGIN_DIR / "metadata.yml").read_text(encoding="utf-8")
        )
        self.assertEqual(main.PLUGIN_VERSION, str(metadata["version"]))

    async def test_target_group_filter_skips_other_group(self):
        path = make_image_file(self.tmp / "meme.png")
        classifier = StubClassifier()
        plugin = self.make_plugin(classifier)
        event = FakeEvent(
            [Image.fromFileSystem(str(path))],
            platform="aiocqhttp",
            group_id="999999",
        )

        await self.collect(plugin, event)

        self.assertEqual(classifier.calls, [])
        self.assertEqual(event.bot.calls, [])
        self.assertEqual(event.results, [])

    async def test_webchat_processes_image_and_logs_format(self):
        path = make_image_file(self.tmp / "meme.png")
        classifier = StubClassifier(default_score=0.9)
        plugin = self.make_plugin(classifier, recall_enabled=False)
        event = FakeEvent(
            [Image.fromFileSystem(str(path))],
            platform="webchat",
        )
        fake_logger = FakeLogger()

        with patch.object(main, "logger", fake_logger):
            await self.collect(plugin, event)

        self.assertEqual(len(event.results), 1)
        self.assertIn("收到 1 张图片", event.results[0])
        self.assertIn("熊喵喵=0.900", event.results[0])
        self.assertIn("命中", event.results[0])
        self.assertTrue(event.stopped)
        logs = "\n".join(fake_logger.messages)
        self.assertIn("component=image", logs)
        self.assertIn("sha256=", logs)
        self.assertIn("scores=", logs)
        self.assertIn("frames=1/1", logs)

    async def test_file_component_image_is_processed(self):
        path = make_image_file(self.tmp / "file_meme.png")
        classifier = StubClassifier(default_score=0.9)
        plugin = self.make_plugin(classifier, recall_enabled=False)
        event = FakeEvent(
            [File(name="file_meme.png", file=str(path))],
            platform="webchat",
        )

        await self.collect(plugin, event)

        self.assertEqual(len(event.results), 1)
        self.assertIn("收到 1 张图片", event.results[0])
        self.assertEqual(len(classifier.calls), 1)

    async def test_non_image_file_is_ignored(self):
        path = self.tmp / "note.txt"
        path.write_text("not an image", encoding="utf-8")
        classifier = StubClassifier()
        plugin = self.make_plugin(classifier, recall_enabled=False)
        event = FakeEvent(
            [File(name="note.txt", file=str(path))],
            platform="webchat",
        )

        await self.collect(plugin, event)

        self.assertEqual(event.results, [])
        self.assertEqual(classifier.calls, [])

    async def test_message_level_recall_calls_delete_once_and_saves_all_images(self):
        positive = make_image_file(self.tmp / "positive.png", (255, 0, 0))
        negative = make_image_file(self.tmp / "negative.png", (0, 0, 255))
        classifier = StubClassifier(
            scores_by_name={"positive.png": 0.9, "negative.png": 0.1}
        )
        plugin = self.make_plugin(classifier)
        event = FakeEvent(
            [
                Image.fromFileSystem(str(positive)),
                Image.fromFileSystem(str(negative)),
            ],
            platform="aiocqhttp",
            group_id=TARGET_GROUP,
            message_id="-5555",
        )

        await self.collect(plugin, event)

        self.assertEqual(event.results, [])
        self.assertEqual(len(event.bot.calls), 1)
        action, params = event.bot.calls[0]
        self.assertEqual(action, "delete_msg")
        self.assertEqual(params["message_id"], -5555)

        store = plugin.recall_store
        self.assertEqual(len(list(store.images_dir.iterdir())), 2)
        events = [
            json.loads(line)
            for line in store.events_file.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(events), 1)
        record = events[0]
        self.assertTrue(record["recall_attempted"])
        self.assertTrue(record["recall_success"])
        self.assertEqual(record["saved_image_count"], 2)
        self.assertEqual(len(record["images"]), 2)
        self.assertTrue(record["images"][0]["recall_triggered"])
        self.assertFalse(record["images"][1]["recall_triggered"])
        self.assertTrue(record["images"][0]["saved_file"])
        self.assertTrue(record["images"][1]["saved_file"])

    async def test_recall_failure_cleans_new_images_and_records_error(self):
        positive = make_image_file(self.tmp / "positive.png", (255, 0, 0))
        classifier = StubClassifier(default_score=0.9)
        plugin = self.make_plugin(classifier)
        event = FakeEvent(
            [Image.fromFileSystem(str(positive))],
            platform="aiocqhttp",
            group_id=TARGET_GROUP,
            message_id="-5556",
            bot_fail=True,
        )

        await self.collect(plugin, event)

        self.assertEqual(len(event.bot.calls), 1)
        store = plugin.recall_store
        self.assertEqual(list(store.images_dir.iterdir()), [])
        events = [
            json.loads(line)
            for line in store.events_file.read_text(encoding="utf-8").splitlines()
        ]
        record = events[0]
        self.assertTrue(record["recall_attempted"])
        self.assertFalse(record["recall_success"])
        self.assertIn("mock delete_msg failure", record["recall_error"])
        self.assertEqual(record["saved_image_count"], 0)
        self.assertIsNone(record["images"][0]["saved_file"])

    async def test_score_between_display_and_recall_threshold_does_not_recall(self):
        path = make_image_file(self.tmp / "meme.png")
        classifier = StubClassifier(default_score=0.5)
        plugin = self.make_plugin(classifier)
        event = FakeEvent(
            [Image.fromFileSystem(str(path))],
            platform="aiocqhttp",
            group_id=TARGET_GROUP,
        )

        await self.collect(plugin, event)

        self.assertEqual(event.bot.calls, [])
        self.assertEqual(list(plugin.recall_store.images_dir.iterdir()), [])
        self.assertFalse(plugin.recall_store.events_file.exists())


if __name__ == "__main__":
    unittest.main()

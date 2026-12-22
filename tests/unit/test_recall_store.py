"""撤回图片存储的单元测试（不依赖 AstrBot）。"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLUGIN_DIR = ROOT / "plugins" / "astrbot_plugin_meme_admin"
if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))

from recall_store import RecallStore  # noqa: E402


class RecallStoreTests(unittest.TestCase):
    def test_save_image_deduplicates_by_sha256_and_normalizes_suffix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.PNG"
            source.write_bytes(b"fake-image-bytes")
            store = RecallStore(root / "recalled")

            first = store.save_image(source, "abc123")
            second = store.save_image(source, "abc123")

            self.assertEqual(first, second)
            self.assertEqual(first.suffix, ".png")
            self.assertEqual(first.read_bytes(), b"fake-image-bytes")
            self.assertEqual(len(list(store.images_dir.iterdir())), 1)

    def test_append_event_writes_json_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = RecallStore(root / "recalled")
            store.append_event({"message_id": "1", "sender_name": "熊喵喵测试"})
            store.append_event({"message_id": "2", "recall_success": False})

            lines = store.events_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertIn("熊喵喵测试", lines[0])
            self.assertEqual(json.loads(lines[0])["message_id"], "1")
            self.assertFalse(json.loads(lines[1])["recall_success"])


if __name__ == "__main__":
    unittest.main()

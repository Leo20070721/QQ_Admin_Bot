"""被撤回图片与事件的本地存储。

当前只负责保存原图和 JSONL 事件记录，不负责调用撤回 API。
"""

import json
import shutil
from pathlib import Path
from threading import Lock


class RecallStore:
    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        self.images_dir = self.base_dir / "images"
        self.events_file = self.base_dir / "events.jsonl"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()

    def save_image(self, source_path: str | Path, sha256: str) -> Path:
        """按 SHA-256 保存图片；同一张图片只保存一份。"""
        source = Path(source_path)
        suffix = source.suffix.lower() or ".img"
        destination = self.images_dir / f"{sha256}{suffix}"

        with self._lock:
            if not destination.exists():
                shutil.copy2(source, destination)

        return destination

    def append_event(self, record: dict) -> None:
        """追加一行 JSON，记录一次触发事件。"""
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            self.base_dir.mkdir(parents=True, exist_ok=True)
            with self.events_file.open("a", encoding="utf-8") as f:
                f.write(line)
                f.flush()

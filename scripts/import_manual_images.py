#!/usr/bin/env python3
"""把 datasets/incoming/ 中人工保存的图片导入 datasets/raw/images/。

用法：
    python3 scripts/import_manual_images.py
    python3 scripts/import_manual_images.py --character xiongmiaomiao --label 1
"""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "datasets"
DEFAULT_SOURCE = DATASETS / "incoming"
IMAGES_DIR = DATASETS / "raw" / "images"
MANUAL_JSONL = DATASETS / "raw" / "manual.jsonl"
LABELS_FILE = DATASETS / "labels.csv"


def image_ext(data: bytes) -> str:
    if data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
        return ".gif"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data[4:8] == b"ftyp" and any(
        brand in data[8:32] for brand in (b"avif", b"avis")
    ):
        return ".avif"
    return ".bin"


def read_labels() -> dict:
    labels = {}
    if LABELS_FILE.exists():
        with LABELS_FILE.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                image_id = (row.get("image_id") or "").strip()
                character = (row.get("character") or "").strip()
                raw = (row.get("label") or "").strip()
                if not image_id or not character or raw not in {"0", "1"}:
                    continue
                labels[(image_id, character)] = {
                    "label": int(raw),
                    "note": row.get("note") or "",
                }
    return labels


def write_labels(labels: dict) -> None:
    tmp = LABELS_FILE.with_suffix(LABELS_FILE.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "character", "label", "note"])
        for (image_id, character), value in sorted(labels.items()):
            writer.writerow([image_id, character, value["label"], value.get("note", "")])
    tmp.replace(LABELS_FILE)


def main() -> None:
    parser = argparse.ArgumentParser(description="导入手工收集的图片")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument(
        "--exclude-dir",
        action="append",
        default=[],
        help="跳过指定名称的子目录（可重复，例如 --exclude-dir used）",
    )
    parser.add_argument("--character", default=None, help="给导入图片打标签的角色 id")
    parser.add_argument("--label", type=int, choices=[0, 1], default=None)
    parser.add_argument(
        "--mark-used",
        action="store_true",
        help="导入成功后将源文件移动到同目录的 used/ 下",
    )
    args = parser.parse_args()

    if (args.character is None) != (args.label is None):
        parser.error("--character 和 --label 必须同时提供")

    source_dir = args.source_dir.resolve()
    if not source_dir.is_dir():
        sys.exit(f"目录不存在: {args.source_dir}")

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    labels = read_labels()
    seen_manual = set()
    if MANUAL_JSONL.exists():
        for line in MANUAL_JSONL.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            seen_manual.add((record.get("sha256"), record.get("original_file")))

    scanned = 0
    skipped = 0
    excluded = 0
    labeled = 0
    processed_paths = []
    now = int(time.time())
    exclude_dirs = set(args.exclude_dir)

    with MANUAL_JSONL.open("a", encoding="utf-8") as out:
        for path in sorted(source_dir.rglob("*")):
            if not path.is_file():
                continue
            relative_parts = path.relative_to(source_dir).parts
            if "used" in relative_parts[:-1] or any(
                part in exclude_dirs for part in relative_parts[:-1]
            ):
                excluded += 1
                continue
            scanned += 1
            data = path.read_bytes()
            ext = image_ext(data)
            if ext == ".bin":
                print(f"跳过未知格式: {path}")
                skipped += 1
                continue

            digest = hashlib.sha256(data).hexdigest()
            dest = IMAGES_DIR / f"{digest}{ext}"
            if not dest.exists():
                dest.write_bytes(data)

            key = (digest, path.name)
            if key not in seen_manual:
                record = {
                    "source": "manual",
                    "original_file": path.name,
                    "original_path": str(path.relative_to(ROOT)),
                    "sha256": digest,
                    "ext": ext,
                    "file_size": len(data),
                    "imported_at": now,
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                seen_manual.add(key)

            if args.character is not None:
                existing = labels.get((digest, args.character), {})
                labels[(digest, args.character)] = {
                    "label": args.label,
                    "note": existing.get("note", ""),
                }
                labeled += 1
            processed_paths.append(path)

    if args.character is not None:
        write_labels(labels)

    moved = 0
    if args.mark_used:
        for path in processed_paths:
            used_dir = path.parent / "used"
            used_dir.mkdir(parents=True, exist_ok=True)
            destination = used_dir / path.name
            if destination.exists():
                print(f"跳过移动（used 中已存在同名文件）: {destination}")
                continue
            path.replace(destination)
            moved += 1

    print(
        f"完成：扫描 {scanned} 个文件，跳过未知格式 {skipped} 个，"
        f"跳过排除目录 {excluded} 个，写入标签 {labeled} 条，"
        f"已处理图片唯一哈希 {len(seen_manual)} 个"
    )
    if args.mark_used:
        print(f"已移动 {moved} 个源文件到 used/")


if __name__ == "__main__":
    main()

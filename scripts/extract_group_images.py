#!/usr/bin/env python3
"""从 QQ 群历史消息中提取图片，写入 datasets/raw/。

用法：
    python3 scripts/extract_group_images.py --group-id 625653645 --max-messages 20
"""

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = REPO_ROOT / "deploy" / "astrbot" / ".env"
RAW_DIR = REPO_ROOT / "datasets" / "raw"
IMAGE_DIR = RAW_DIR / "images"
MESSAGES_FILE = RAW_DIR / "messages.jsonl"

CQ_IMAGE_RE = re.compile(r"\[CQ:image,([^\]]+)\]")


def load_env(path: Path) -> dict:
    env = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def call_api(base_url: str, token: str, action: str, params: dict) -> dict:
    request = urllib.request.Request(
        f"{base_url}/{action}",
        data=json.dumps(params).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def download_image(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=20) as response:
        return response.read()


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


def parse_cq_params(text: str) -> dict:
    params = {}
    for item in text.split(","):
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        params[key] = (
            value.replace("&amp;", "&")
            .replace("&#44;", ",")
            .replace("&#91;", "[")
            .replace("&#93;", "]")
        )
    return params


def image_segments(message: dict) -> list:
    content = message.get("message")
    if isinstance(content, list):
        return [seg for seg in content if seg.get("type") == "image"]
    if isinstance(content, str):
        return [
            {"data": parse_cq_params(match.group(1))}
            for match in CQ_IMAGE_RE.finditer(content)
        ]
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description="提取群历史图片")
    parser.add_argument("--group-id", type=int, required=True)
    parser.add_argument("--max-messages", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--api-url", default="http://127.0.0.1:13000")
    args = parser.parse_args()

    env = load_env(ENV_FILE)
    token = env.get("ONEBOT_TOKEN", "")
    if not token:
        sys.exit("未在 deploy/astrbot/.env 中找到 ONEBOT_TOKEN")

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    seen_messages = set()
    if MESSAGES_FILE.exists():
        for line in MESSAGES_FILE.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            seen_messages.add(
                (str(record.get("group_id")), str(record.get("message_id")))
            )

    cursor = None
    fetched = 0
    saved_images = 0

    with MESSAGES_FILE.open("a", encoding="utf-8") as out:
        while fetched < args.max_messages:
            count = min(args.batch_size, args.max_messages - fetched, 100)
            params = {"group_id": args.group_id, "count": count}
            if cursor is not None:
                params["message_seq"] = cursor

            try:
                response = call_api(
                    args.api_url, token, "get_group_msg_history", params
                )
            except Exception as exc:
                sys.exit(f"调用 OneBot API 失败: {exc}")

            if response.get("status") != "ok":
                sys.exit(
                    f"接口返回异常: retcode={response.get('retcode')} "
                    f"{response.get('wording') or response.get('message') or ''}"
                )

            data = response.get("data") or {}
            messages = data.get("messages", []) if isinstance(data, dict) else []
            if not messages:
                break

            for message in messages:
                fetched += 1
                group_id = str(message.get("group_id", args.group_id))
                message_id = str(message.get("message_id"))
                if (group_id, message_id) in seen_messages:
                    continue

                segments = image_segments(message)
                if not segments:
                    continue

                image_records = []
                for index, segment in enumerate(segments):
                    data_info = segment.get("data") or {}
                    url = data_info.get("url")
                    if not url:
                        print(f"message {message_id} 第 {index} 张图片没有 url，跳过")
                        continue
                    try:
                        content = download_image(url)
                    except Exception as exc:
                        print(f"下载失败 message={message_id} index={index}: {exc}")
                        continue

                    digest = hashlib.sha256(content).hexdigest()
                    ext = image_ext(content)
                    save_path = IMAGE_DIR / f"{digest}{ext}"
                    if not save_path.exists():
                        save_path.write_bytes(content)

                    image_records.append(
                        {
                            "sha256": digest,
                            "ext": ext,
                            "file_size": len(content),
                            "original_file": data_info.get("file", ""),
                            "segment_index": index,
                        }
                    )

                if not image_records:
                    continue

                record = {
                    "group_id": message.get("group_id", args.group_id),
                    "message_id": message_id,
                    "message_seq": message.get("message_seq"),
                    "time": message.get("time"),
                    "user_id": message.get("user_id"),
                    "images": image_records,
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                seen_messages.add((group_id, message_id))
                saved_images += len(image_records)

            print(f"已扫描消息 {fetched} 条，累计保存图片记录 {saved_images} 条")

            seqs = [
                m.get("message_seq")
                for m in messages
                if isinstance(m.get("message_seq"), int)
            ]
            if not seqs:
                break
            oldest_seq = min(seqs)
            if oldest_seq <= 0:
                break
            if cursor is not None and oldest_seq >= cursor:
                break
            cursor = oldest_seq - 1
            time.sleep(args.delay)

    print(f"完成：扫描消息 {fetched} 条，保存图片记录 {saved_images} 条")


if __name__ == "__main__":
    main()

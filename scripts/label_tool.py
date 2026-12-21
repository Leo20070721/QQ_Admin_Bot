#!/usr/bin/env python3
"""本地数据集标注工具：浏览器浏览图片，点击按钮写入 datasets/labels.csv。

用法：
    python3 scripts/label_tool.py
浏览器打开 http://127.0.0.1:8001
"""

import argparse
import csv
import json
import mimetypes
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "datasets"
IMAGES_DIR = DATASETS / "raw" / "images"
LABELS_FILE = DATASETS / "labels.csv"
CHARACTERS_FILE = DATASETS / "characters.csv"

_LOCK = threading.Lock()


def read_characters():
    chars = []
    if CHARACTERS_FILE.exists():
        with CHARACTERS_FILE.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                cid = (row.get("id") or "").strip()
                if cid:
                    chars.append(
                        {
                            "id": cid,
                            "display_name": (row.get("display_name") or cid).strip(),
                        }
                    )
    return chars


def read_labels():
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


def write_labels(labels):
    tmp = LABELS_FILE.with_suffix(LABELS_FILE.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "character", "label", "note"])
        for (image_id, character), value in sorted(labels.items()):
            writer.writerow([image_id, character, value["label"], value.get("note", "")])
    tmp.replace(LABELS_FILE)


def build_snapshot():
    characters = read_characters()
    labels = read_labels()
    images = []
    for path in sorted(IMAGES_DIR.glob("*")):
        if not path.is_file():
            continue
        image_id = path.stem
        images.append(
            {
                "id": image_id,
                "filename": path.name,
                "ext": path.suffix.lower(),
                "labels": {
                    c["id"]: labels.get((image_id, c["id"]), {}).get("label")
                    for c in characters
                },
            }
        )
    return {"characters": characters, "images": images}


INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>数据集标注</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background: #111; color: #eee; }
  header { display: flex; flex-wrap: wrap; gap: 16px; align-items: center; padding: 12px 20px; background: #1b1b1b; border-bottom: 1px solid #333; }
  h1 { font-size: 16px; margin: 0; }
  #progress { color: #aaa; margin-left: auto; }
  main { max-width: 1100px; margin: 24px auto; padding: 0 16px; }
  .card { background: #1b1b1b; border: 1px solid #333; border-radius: 12px; padding: 16px; }
  .meta { color: #aaa; font-size: 12px; margin-bottom: 10px; word-break: break-all; }
  .image { min-height: 300px; display: flex; align-items: center; justify-content: center; background: #0b0b0b; border-radius: 8px; padding: 12px; }
  .image img { max-width: 100%; max-height: 65vh; }
  .actions { display: flex; gap: 10px; margin-top: 16px; flex-wrap: wrap; align-items: center; }
  button { padding: 8px 16px; border-radius: 8px; border: 1px solid #444; background: #2a2a2a; color: #eee; cursor: pointer; font-size: 14px; }
  button:hover { background: #3a3a3a; }
  #yes { background: #1f6f3f; border-color: #2d8a54; }
  #no { background: #7a2b2b; border-color: #9a3a3a; }
  #empty { color: #aaa; padding: 40px; text-align: center; }
  .hint { color: #888; font-size: 12px; margin-top: 12px; line-height: 1.6; }
  a { color: #8ab4f8; }
</style>
</head>
<body>
<header>
  <h1>数据集标注</h1>
  <label>角色 <select id="character"></select></label>
  <label><input type="checkbox" id="onlyUnlabeled" checked> 只看未标注</label>
  <span id="progress"></span>
</header>
<main>
  <div id="empty" hidden></div>
  <div id="card" class="card" hidden>
    <div class="meta" id="meta"></div>
    <div class="image"><img id="image" alt=""></div>
    <div class="actions">
      <button id="yes">含角色 (1)</button>
      <button id="no">不含角色 (0)</button>
      <button id="skip">跳过</button>
      <button id="prev">上一张</button>
      <button id="replay">重播 GIF</button>
      <a id="orig" target="_blank" rel="noreferrer">打开原图</a>
    </div>
    <div class="hint">
      快捷键：1 = 含角色，0 = 不含角色，← = 上一张，→ = 跳过。<br>
      GIF 会循环播放；按“首帧、末帧、最中间一帧”检查，任意一帧命中即标 1。
    </div>
  </div>
</main>
<script>
let data = null;
let character = null;
let queue = [];
let pos = 0;

async function loadData() {
  const res = await fetch('/api/data', {cache: 'no-store'});
  data = await res.json();
  const select = document.getElementById('character');
  select.innerHTML = '';
  for (const c of data.characters) {
    const opt = document.createElement('option');
    opt.value = c.id;
    opt.textContent = c.display_name + ' (' + c.id + ')';
    select.appendChild(opt);
  }
  if (!data.characters.length) {
    document.getElementById('empty').hidden = false;
    document.getElementById('empty').textContent = 'datasets/characters.csv 里没有角色。';
    return;
  }
  character = data.characters[0].id;
  select.value = character;
  rebuild();
}

function labelOf(img, cid) {
  return img.labels[cid] === undefined ? null : img.labels[cid];
}

function currentImage() {
  if (!queue.length) return null;
  return data.images.find(img => img.id === queue[pos]) || null;
}

function rebuild() {
  const onlyUnlabeled = document.getElementById('onlyUnlabeled').checked;
  queue = data.images
    .filter(img => !onlyUnlabeled || labelOf(img, character) === null)
    .map(img => img.id);
  pos = 0;
  render();
}

function render() {
  const card = document.getElementById('card');
  const empty = document.getElementById('empty');
  const unlabeled = data.images.filter(img => labelOf(img, character) === null).length;
  document.getElementById('progress').textContent =
    `角色 ${character}：未标注 ${unlabeled} / 共 ${data.images.length} 张`;

  if (!queue.length || pos >= queue.length) {
    card.hidden = true;
    empty.hidden = false;
    empty.textContent = queue.length
      ? '这一轮看完了；未标注的仍然保留，刷新或切换筛选可继续。'
      : '当前筛选条件下没有图片。取消“只看未标注”可以查看全部并修改已有标签。';
    return;
  }
  const img = currentImage();
  if (!img) { card.hidden = true; return; }
  card.hidden = false;
  empty.hidden = true;
  const lab = labelOf(img, character);
  document.getElementById('meta').textContent =
    `${pos + 1} / ${queue.length}    ${img.filename}    当前标签：${lab === null ? '未标注' : lab}`;
  const imageEl = document.getElementById('image');
  imageEl.src = '/img/' + encodeURIComponent(img.filename);
  document.getElementById('orig').href = '/img/' + encodeURIComponent(img.filename);
}

async function setLabel(label) {
  const img = currentImage();
  if (!img) return;
  const res = await fetch('/api/label', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({image_id: img.id, character: character, label: label})
  });
  if (!res.ok) {
    alert('保存失败：' + await res.text());
    return;
  }
  img.labels[character] = label;
  const oldPos = pos;
  if (document.getElementById('onlyUnlabeled').checked) {
    queue = data.images
      .filter(x => labelOf(x, character) === null)
      .map(x => x.id);
    pos = queue.length ? Math.min(oldPos, queue.length - 1) : 0;
  } else {
    pos = Math.min(pos + 1, queue.length);
  }
  render();
}

function nextImage() {
  if (!queue.length) return;
  pos += 1;
  render();
}

function prevImage() {
  if (!queue.length) return;
  pos = Math.max(0, pos - 1);
  render();
}

function replayGif() {
  const img = currentImage();
  if (!img) return;
  const imageEl = document.getElementById('image');
  imageEl.src = '/img/' + encodeURIComponent(img.filename) + '?t=' + Date.now();
}

document.getElementById('yes').onclick = () => setLabel(1);
document.getElementById('no').onclick = () => setLabel(0);
document.getElementById('skip').onclick = nextImage;
document.getElementById('prev').onclick = prevImage;
document.getElementById('replay').onclick = replayGif;
document.getElementById('onlyUnlabeled').onchange = rebuild;
document.getElementById('character').onchange = (e) => { character = e.target.value; rebuild(); };

document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  if (e.key === '1') { e.preventDefault(); setLabel(1); }
  else if (e.key === '0') { e.preventDefault(); setLabel(0); }
  else if (e.key === 'ArrowLeft') { e.preventDefault(); prevImage(); }
  else if (e.key === 'ArrowRight') { e.preventDefault(); nextImage(); }
});

loadData();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            body = INDEX_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/data":
            self._send_json(build_snapshot())
            return
        if path.startswith("/img/"):
            name = path[len("/img/"):]
            if not name or "/" in name or "\\" in name or name in (".", ".."):
                self._send_json({"error": "bad image name"}, 400)
                return
            image_path = IMAGES_DIR / name
            if not image_path.is_file():
                self._send_json({"error": "not found"}, 404)
                return
            body = image_path.read_bytes()
            content_type = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self._send_json({"error": "not found"}, 404)

    def do_POST(self):
        path = urlparse(self.path).path
        if path != "/api/label":
            self._send_json({"error": "not found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self._send_json({"error": "invalid json"}, 400)
            return

        image_id = str(payload.get("image_id", ""))
        character = str(payload.get("character", ""))
        label = payload.get("label")
        if not image_id or not character or label not in (0, 1):
            self._send_json({"error": "invalid payload"}, 400)
            return

        with _LOCK:
            labels = read_labels()
            existing = labels.get((image_id, character), {})
            labels[(image_id, character)] = {
                "label": label,
                "note": existing.get("note", ""),
            }
            write_labels(labels)

        self._send_json({"ok": True})


def main():
    parser = argparse.ArgumentParser(description="本地数据标注工具")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"标注工具已启动: http://{args.host}:{args.port}")
    print("按 Ctrl+C 停止")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

import csv
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR = ROOT / "datasets" / "raw" / "images"
LABELS_FILE = ROOT / "datasets" / "labels.csv"
FRAMES_DIR = ROOT / "datasets" / "frames"

def sample_frames(path: Path):
    image = Image.open(path)
    n = getattr(image, "n_frames", 1)

    if n == 1:
        indices = [0, 0, 0]
    else:
        indices = [0, n // 2, n - 1]

    wanted = set(indices)
    captured = {}

    # 顺序遍历整个 GIF，避免透明/帧处置导致直接 seek 得到错误画面
    for i in range(n):
        image.seek(i)
        if i in wanted:
            frame = image.convert("RGBA")
            background = Image.new("RGBA", frame.size, (255, 255, 255, 255))
            frame = Image.alpha_composite(background, frame).convert("RGB")
            captured[i] = frame

    return [captured[i] for i in indices], n

def find_image_path(image_id: str) -> Path:
    matches = sorted(IMAGES_DIR.glob(f"{image_id}.*"))
    if not matches:
        raise FileNotFoundError(f"找不到图片：{image_id}")
    return matches[0]

def main() -> None:
    with LABELS_FILE.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    image_ids = sorted({row["image_id"] for row in rows if row["image_id"].strip()})
    print(f"标签中的图片数量：{len(image_ids)}")

    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    static_count = 0
    animated_count = 0
    total_frames = 0

    for index, image_id in enumerate(image_ids, start=1):
        image_path = find_image_path(image_id)
        frames, n = sample_frames(image_path)

        frame_dir = FRAMES_DIR / image_id
        frame_dir.mkdir(parents=True, exist_ok=True)

        for frame_index, frame in enumerate(frames):
            frame.save(frame_dir / f"{frame_index}.png", format="PNG")

        if n > 1:
            animated_count += 1
        else:
            static_count += 1
        total_frames += len(frames)

        if index % 10 == 0 or index == len(image_ids):
            print(f"处理进度：{index}/{len(image_ids)}")

    print(
        f"完成: {len(image_ids)} 张图, 静态 {static_count} 张, "
        f"动画 GIF {animated_count} 张, 共保存 {total_frames} 帧"
    )
    print(f"输出目录：{FRAMES_DIR}")

if __name__ == "__main__":
    main()
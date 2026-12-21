#!/usr/bin/env python3
"""按 dHash 近重复分组，再做分层 train/val/test 切分。"""

import csv
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "datasets"
FRAMES_DIR = DATASETS / "frames"
LABELS_FILE = DATASETS / "labels.csv"
SPLITS_FILE = DATASETS / "splits.csv"

CHARACTER = "xiongmiaomiao"
# 阈值 12：当前数据上可以合并近重复且不产生正负混组；
# 15 会把白底动漫图、牌子等无关图片和正样本错误连成一组。
HASH_THRESHOLD = 12
RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15


class UnionFind:
    def __init__(self, items):
        self.parent = {item: item for item in items}

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a, b):
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a != root_b:
            self.parent[root_b] = root_a


def dhash(path: Path) -> int:
    """64 位 dHash：灰度缩放为 9x8，比较每行相邻像素。"""
    with Image.open(path) as image:
        gray = image.convert("L").resize((9, 8))
        array = np.asarray(gray, dtype=np.int16)

    bits = (array[:, :-1] > array[:, 1:]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def load_labels() -> dict:
    labels = {}
    with LABELS_FILE.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["character"].strip() != CHARACTER:
                continue
            image_id = row["image_id"].strip()
            labels[image_id] = int(row["label"])
    return labels


def build_groups(image_ids, frame_hashes):
    uf = UnionFind(image_ids)
    ids = sorted(image_ids)

    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if any(
                (ha ^ hb).bit_count() <= HASH_THRESHOLD
                for ha in frame_hashes[a]
                for hb in frame_hashes[b]
            ):
                uf.union(a, b)

    grouped = defaultdict(list)
    for image_id in ids:
        grouped[uf.find(image_id)].append(image_id)

    # 组内顺序和组间顺序都固定下来，方便复现
    return sorted(grouped.values(), key=lambda group: group[0])


def stratified_split(groups, labels, seed):
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for group in groups:
        by_label[labels[group[0]]].append(group)

    group_to_split = {}
    for label, group_list in sorted(by_label.items()):
        rng.shuffle(group_list)
        n = len(group_list)
        n_train = round(n * TRAIN_RATIO)
        n_val = round(n * VAL_RATIO)
        n_test = n - n_train - n_val

        # 每个 split 至少保留一个组（数据足够大时通常已经满足）
        if n >= 3:
            n_train = max(1, min(n_train, n - 2))
            n_val = max(1, min(n_val, n - n_train - 1))
            n_test = n - n_train - n_val

        for index, group in enumerate(group_list):
            if index < n_train:
                split = "train"
            elif index < n_train + n_val:
                split = "val"
            else:
                split = "test"
            group_to_split[tuple(group)] = split

    return group_to_split


def print_split_summary(groups, group_to_split, labels):
    for split in ("train", "val", "test"):
        images = [
            image_id
            for group in groups
            if group_to_split[tuple(group)] == split
            for image_id in group
        ]
        positive = sum(labels[image_id] for image_id in images)
        print(
            f"{split}: groups={sum(group_to_split[tuple(g)] == split for g in groups)}, "
            f"images={len(images)}, positives={positive}, negatives={len(images) - positive}"
        )


def main() -> None:
    labels = load_labels()
    image_ids = sorted(labels)
    frame_hashes = {
        image_id: [
            dhash(FRAMES_DIR / image_id / f"{i}.png")
            for i in range(3)
        ]
        for image_id in image_ids
    }

    groups = build_groups(image_ids, frame_hashes)
    mixed = [
        group for group in groups if len({labels[image_id] for image_id in group}) > 1
    ]

    positive_groups = sum(any(labels[i] == 1 for i in group) for group in groups)
    negative_groups = len(groups) - positive_groups

    print(
        f"groups={len(groups)}, positive_groups={positive_groups}, "
        f"negative_groups={negative_groups}, mixed_groups={len(mixed)}"
    )

    if mixed:
        for group in mixed:
            print("mixed group:", [(image_id, labels[image_id]) for image_id in group])
        raise SystemExit("存在正负混组，停止，不写 splits.csv")

    group_to_split = stratified_split(groups, labels, RANDOM_SEED)

    rows = []
    for group_id, group in enumerate(groups):
        split = group_to_split[tuple(group)]
        for image_id in group:
            rows.append((image_id, group_id, split))

    rows.sort()
    with SPLITS_FILE.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "group_id", "split"])
        writer.writerows(rows)

    print_split_summary(groups, group_to_split, labels)
    print(f"wrote {SPLITS_FILE} ({len(rows)} rows)")


if __name__ == "__main__":
    main()

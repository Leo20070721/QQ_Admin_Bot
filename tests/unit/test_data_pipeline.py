"""数据切分流程的回归测试。

重点保护两件容易在补训时被破坏的事情：
1. 近重复图片必须进入同一个组；
2. 增量切分必须保留旧 train/val/test，且不能把旧组拆到不同 split。
"""

import contextlib
import csv
import io
import sys
import unittest
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import make_splits  # noqa: E402


class DataPipelineTests(unittest.TestCase):
    def test_build_groups_joins_near_duplicates(self):
        frame_hashes = {
            "a": [0],
            # 与 a 的汉明距离为 1，应合并
            "b": [1],
            # 与 a、b 的距离都大于阈值 12，应单独成组
            "c": [0xFFFF],
        }
        groups = make_splits.build_groups(list(frame_hashes), frame_hashes)
        self.assertEqual(groups, [["a", "b"], ["c"]])

    def test_preserve_splits_keeps_old_assignment_and_adds_new_to_train(self):
        groups = [["a"], ["b", "c"], ["d"]]
        existing = {"a": "val", "b": "train", "c": "train"}
        with contextlib.redirect_stdout(io.StringIO()):
            result = make_splits.preserve_splits(groups, existing)
        self.assertEqual(result[("a",)], "val")
        self.assertEqual(result[("b", "c")], "train")
        self.assertEqual(result[("d",)], "train")

    def test_preserve_splits_rejects_old_group_spanning_splits(self):
        groups = [["a", "b"]]
        existing = {"a": "train", "b": "test"}
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                make_splits.preserve_splits(groups, existing)

    def test_current_dataset_splits_are_consistent(self):
        if not (make_splits.LABELS_FILE.exists() and make_splits.SPLITS_FILE.exists()):
            self.skipTest("本机缺少 labels.csv 或 splits.csv，跳过数据集一致性检查")

        labels = make_splits.load_labels()
        existing_splits = make_splits.load_existing_splits()

        self.assertEqual(
            set(labels),
            set(existing_splits),
            "labels.csv 与 splits.csv 的图片集合不一致",
        )

        group_rows = defaultdict(list)
        with make_splits.SPLITS_FILE.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                group_rows[row["group_id"]].append(row)

        for group_id, rows in group_rows.items():
            splits = {row["split"] for row in rows}
            self.assertEqual(
                len(splits),
                1,
                f"group_id={group_id} 跨了多个 split: {splits}",
            )
            group_labels = {labels[row["image_id"]] for row in rows}
            self.assertEqual(
                len(group_labels),
                1,
                f"group_id={group_id} 混合正负标签: {group_labels}",
            )


if __name__ == "__main__":
    unittest.main()

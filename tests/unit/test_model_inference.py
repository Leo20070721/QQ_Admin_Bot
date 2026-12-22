"""模型与推理回归测试。

运行环境：qqadmin（需要 torch、onnxruntime、PIL、numpy）。
测试依赖本机的 datasets/ 和 runs/baseline/；如果这些本地数据不存在，
整组测试会 skip，而不是把缺失产物当成失败。
"""

import csv
import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
PLUGIN_DIR = ROOT / "plugins" / "astrbot_plugin_meme_admin"
SCRIPTS_DIR = ROOT / "scripts"
for path in (PLUGIN_DIR, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from inference import MemeClassifier  # noqa: E402
from train_baseline import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_model,
)

MODEL_DIR = ROOT / "runs" / "baseline"
ONNX_PATH = MODEL_DIR / "meme_admin.onnx"
META_PATH = MODEL_DIR / "meme_admin_meta.json"
CHECKPOINT_PATH = MODEL_DIR / "baseline.pt"
DATASET_DIR = ROOT / "datasets"
LABELS_FILE = DATASET_DIR / "labels.csv"
SPLITS_FILE = DATASET_DIR / "splits.csv"
IMAGES_DIR = DATASET_DIR / "raw" / "images"

ARTIFACTS_READY = all(
    path.exists()
    for path in (ONNX_PATH, META_PATH, CHECKPOINT_PATH, LABELS_FILE, SPLITS_FILE)
)

CHARACTER = "xiongmiaomiao"
DISPLAY_THRESHOLD = 0.45
# 当前线上配置的撤回阈值；这里用常量写入测试，修改线上阈值时要同步更新。
RECALL_THRESHOLD = 0.64

# 固定回归样本：至少覆盖静态图、动态图、正样本和困难负样本。
# 分数和判定要求来自当前基线模型；换模型后如果真的变好或变差，
# 需要人工确认并更新这里的样本清单，而不是直接忽略失败。
FIXED_CASES = [
    # (image_id, 类型)
    ("0b5fd594ebc63aba5a446be183841051daaa5e8f4a04dd0e51eb8f06a9c4d9cf", "positive_hit"),
    ("4bc15b7c73745f7f6858ea1dffa8ab992faac63e00adcf2ffbd971482c155f74", "positive_hit_gif"),
    ("fab87e3b691ce45d477e5c9b5069abffd4033ba0bf53a9ad2c2e8da8996f3f2d", "positive_hit_hard"),
    ("0b6fa328f829b79b9d4ec6c0a663592461e74f288619c487542d31f27f0485fb", "negative_clear"),
    ("62c3667978439b681b234989eb13e3a4dbe50c11b10d2b992f71f982ab25ea88", "hard_negative"),
    ("a5747e9e58ebef000fdeae8f79ae5c66cf6922a211bcb9517efdb7f34752c3af", "hard_negative"),
]


def image_path(image_id: str) -> Path:
    matches = sorted(IMAGES_DIR.glob(f"{image_id}.*"))
    if not matches:
        raise FileNotFoundError(f"找不到固定回归图片: {image_id}")
    return matches[0]


def load_labels() -> dict[str, int]:
    labels = {}
    with LABELS_FILE.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["character"].strip() != CHARACTER:
                continue
            labels[row["image_id"].strip()] = int(row["label"])
    return labels


def load_split_ids(split: str) -> list[str]:
    image_ids = []
    with SPLITS_FILE.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"].strip() == split:
                image_ids.append(row["image_id"].strip())
    return sorted(image_ids)


@unittest.skipUnless(ARTIFACTS_READY, "本机缺少 datasets/ 或 runs/baseline/，跳过模型回归测试")
class ModelInferenceRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classifier = MemeClassifier(str(ONNX_PATH), str(META_PATH))
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=True,
        )
        cls.checkpoint = checkpoint
        cls.torch_model = build_model(
            len(cls.classifier.characters),
            pretrained=False,
        )
        cls.torch_model.load_state_dict(checkpoint["model_state_dict"])
        cls.torch_model.eval()
        cls.labels = load_labels()

    def test_onnx_metadata_hash_matches_model_file(self):
        metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
        actual_hash = hashlib.sha256(ONNX_PATH.read_bytes()).hexdigest()
        self.assertEqual(metadata["onnx_sha256"], actual_hash)

    def test_deployed_model_matches_training_export(self):
        deployed = ROOT / "deploy" / "astrbot" / "data" / "models" / "meme_admin.onnx"
        if not deployed.exists():
            self.skipTest("部署目录不存在，跳过部署一致性检查")
        self.assertEqual(
            hashlib.sha256(deployed.read_bytes()).hexdigest(),
            hashlib.sha256(ONNX_PATH.read_bytes()).hexdigest(),
            "deploy/astrbot/data/models/meme_admin.onnx 与 runs/baseline 模型不一致",
        )

    def test_fixed_regression_samples(self):
        for image_id, policy in FIXED_CASES:
            with self.subTest(image_id=image_id[:12], policy=policy):
                result = self.classifier.predict_file(image_path(image_id))
                score = result["scores"][CHARACTER]
                detected = CHARACTER in result["detected"]

                if policy in {"positive_hit", "positive_hit_gif", "positive_hit_hard"}:
                    self.assertGreaterEqual(score, DISPLAY_THRESHOLD)
                    self.assertTrue(detected)
                elif policy == "negative_clear":
                    self.assertLess(score, DISPLAY_THRESHOLD)
                    self.assertFalse(detected)
                elif policy == "hard_negative":
                    self.assertLess(score, RECALL_THRESHOLD)
                else:  # pragma: no cover - 防止未来增加 case 时忘记处理
                    self.fail(f"未知的回归策略: {policy}")

    def test_static_and_animated_frame_sampling(self):
        static_result = self.classifier.predict_file(
            image_path("0b5fd594ebc63aba5a446be183841051daaa5e8f4a04dd0e51eb8f06a9c4d9cf")
        )
        animated_result = self.classifier.predict_file(
            image_path("4bc15b7c73745f7f6858ea1dffa8ab992faac63e00adcf2ffbd971482c155f74")
        )
        self.assertEqual(static_result["sampled_frames"], 1)
        self.assertEqual(animated_result["sampled_frames"], 3)
        self.assertGreater(animated_result["total_frames"], 1)

    def test_onnx_and_pytorch_outputs_match_on_fixed_samples(self):
        mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
        std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 3, 1, 1)

        for image_id, _ in FIXED_CASES:
            with self.subTest(image_id=image_id[:12]):
                frames, _ = self.classifier._sample_frames(image_path(image_id))
                batch = np.stack(
                    [self.classifier._preprocess(frame) for frame in frames],
                    axis=0,
                )
                onnx_output = self.classifier.session.run(
                    None,
                    {self.classifier.input_name: batch},
                )[0]

                normalized = (torch.from_numpy(batch) - torch.from_numpy(mean)) / torch.from_numpy(std)
                with torch.no_grad():
                    torch_output = torch.sigmoid(self.torch_model(normalized)).numpy()

                self.assertEqual(onnx_output.shape, torch_output.shape)
                max_diff = float(np.max(np.abs(onnx_output - torch_output)))
                self.assertLess(
                    max_diff,
                    1e-4,
                    f"ONNX 与 PyTorch 输出差异过大: {max_diff}",
                )

    def test_test_split_quality_gate(self):
        test_ids = load_split_ids("test")
        self.assertTrue(test_ids, "splits.csv 中没有 test 数据")

        threshold = self.classifier.thresholds[CHARACTER]
        tp = fp = tn = fn = 0
        for image_id in test_ids:
            label = self.labels[image_id]
            result = self.classifier.predict_file(image_path(image_id))
            predicted = int(result["scores"][CHARACTER] >= threshold)
            if label == 1 and predicted == 1:
                tp += 1
            elif label == 0 and predicted == 1:
                fp += 1
            elif label == 0 and predicted == 0:
                tn += 1
            else:
                fn += 1

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        self.assertGreaterEqual(precision, 0.90, f"precision 退化：{precision:.4f}")
        self.assertGreaterEqual(recall, 0.90, f"recall 退化：{recall:.4f}")
        self.assertGreaterEqual(f1, 0.90, f"F1 退化：{f1:.4f}")


if __name__ == "__main__":
    unittest.main()

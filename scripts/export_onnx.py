#!/usr/bin/env python3
"""把训练好的 baseline checkpoint 导出成 ONNX，并保存推理所需元数据。

导出模型的输入是 0~1 的 RGB 图像 [batch, 3, 160, 160]。
归一化和 sigmoid 已经包含在 ONNX 图里，输出是每个角色的概率 [batch, N]。
多帧取最大值留给推理端做，因为静态图和 GIF 的帧数不同。
"""

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import onnxruntime as ort
import torch
import torch.nn as nn

from train_baseline import IMAGENET_MEAN, IMAGENET_STD, build_model

ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = ROOT / "runs" / "baseline"
CHECKPOINT = RUN_DIR / "baseline.pt"
ONNX_PATH = RUN_DIR / "meme_admin.onnx"
META_PATH = RUN_DIR / "meme_admin_meta.json"
CHARACTERS_FILE = ROOT / "datasets" / "characters.csv"


def load_display_names() -> dict[str, str]:
    if not CHARACTERS_FILE.exists():
        return {}
    with CHARACTERS_FILE.open(encoding="utf-8-sig", newline="") as f:
        return {
            row["id"].strip(): (row.get("display_name") or row["id"]).strip()
            for row in csv.DictReader(f)
            if row["id"].strip()
        }


class ExportWrapper(nn.Module):
    """在模型前后加上预处理归一化和 sigmoid，导出后的模型直接输出概率。"""

    def __init__(self, model: nn.Module, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer(
            "mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        normalized = (images - self.mean) / self.std
        return torch.sigmoid(self.model(normalized))


def main() -> None:
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    characters = checkpoint["characters"]
    input_size = int(checkpoint["input_size"])
    num_frames = int(checkpoint["num_frames"])

    model = build_model(len(characters))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    wrapper = ExportWrapper(model, IMAGENET_MEAN, IMAGENET_STD).eval()
    dummy = torch.rand(1, 3, input_size, input_size)

    torch.onnx.export(
        wrapper,
        dummy,
        ONNX_PATH,
        input_names=["image"],
        output_names=["probs"],
        dynamic_axes={"image": {0: "batch"}, "probs": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # 验证导出的模型可以运行，并且输出和 PyTorch 一致
    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    test_input = torch.rand(3, 3, input_size, input_size)
    with torch.no_grad():
        torch_output = wrapper(test_input).numpy()
    onnx_output = session.run(None, {"image": test_input.numpy()})[0]
    max_diff = float(abs(torch_output - onnx_output).max())

    onnx_sha256 = hashlib.sha256(ONNX_PATH.read_bytes()).hexdigest()
    metadata = {
        "characters": characters,
        "display_names": load_display_names(),
        "input_size": input_size,
        "num_frames": num_frames,
        "thresholds": checkpoint["thresholds"],
        "epoch": checkpoint.get("epoch"),
        "val_loss": checkpoint.get("val_loss"),
        "image_mean": IMAGENET_MEAN,
        "image_std": IMAGENET_STD,
        "input": "RGB, float32, 0~1, NCHW [batch, 3, input_size, input_size]",
        "output": "sigmoid probabilities [batch, num_characters]",
        "onnx_sha256": onnx_sha256,
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }
    META_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"ONNX 已导出: {ONNX_PATH}")
    print(f"元数据已保存: {META_PATH}")
    print(f"输出形状: {onnx_output.shape}")
    print(f"PyTorch/ONNX 最大差异: {max_diff:.8f}")
    print(f"阈值: {checkpoint['thresholds']}")


if __name__ == "__main__":
    main()

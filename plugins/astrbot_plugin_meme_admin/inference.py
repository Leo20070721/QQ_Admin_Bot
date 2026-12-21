"""表情包分类推理：读取图片的三帧，调用 ONNX 模型，输出每个角色的概率。

这个模块不依赖 AstrBot，方便先在本地单独测试。
训练时的预处理是：取首/中/尾三帧 -> 白底合成 -> 160x160 RGB -> ToTensor。
归一化和 sigmoid 已经放在 ONNX 模型里，所以这里只需要把像素变成 0~1 的 float32。
"""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


class MemeClassifier:
    def __init__(self, model_path: str, metadata_path: str):
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)

        if not self.model_path.is_file():
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")
        if not self.metadata_path.is_file():
            raise FileNotFoundError(f"模型元数据不存在: {self.metadata_path}")

        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.characters = list(self.metadata.get("characters", []))
        if not self.characters:
            raise ValueError("模型元数据里没有 characters")

        self.display_names = dict(self.metadata.get("display_names", {}))
        self.thresholds = {
            str(character): float(threshold)
            for character, threshold in self.metadata.get("thresholds", {}).items()
        }
        self.input_size = int(self.metadata.get("input_size", 160))
        self.num_frames = int(self.metadata.get("num_frames", 3))

        # CPU 推理即可；限制线程数，避免一张表情包占满服务器 CPU
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def _sample_frames(self, path: Path):
        """动态图取首帧、中间帧、末帧；静态图只取一帧。

        返回 (frames, total_frames)。total_frames 是原图帧数，frames 是实际参与推理的 PIL 图像。
        """
        with Image.open(path) as image:
            total_frames = getattr(image, "n_frames", 1)
            if total_frames <= 1:
                indices = [0]
            else:
                indices = sorted({0, total_frames // 2, total_frames - 1})

            wanted = set(indices)
            captured = {}
            # 顺序遍历，避免 GIF/动态 WebP 的 disposal（帧处置）导致 seek 到错误画面
            for index in range(total_frames):
                image.seek(index)
                if index not in wanted:
                    continue
                frame = image.convert("RGBA")
                background = Image.new("RGBA", frame.size, (255, 255, 255, 255))
                frame = Image.alpha_composite(background, frame).convert("RGB")
                captured[index] = frame

        return [captured[index] for index in indices], total_frames

    def _preprocess(self, frame: Image.Image) -> np.ndarray:
        resized = frame.resize(
            (self.input_size, self.input_size),
            Image.Resampling.BILINEAR,
        )
        array = np.asarray(resized, dtype=np.float32) / 255.0
        return np.ascontiguousarray(array.transpose(2, 0, 1))

    def predict_file(self, path: str | Path) -> dict:
        frames, total_frames = self._sample_frames(Path(path))
        batch = np.stack([self._preprocess(frame) for frame in frames], axis=0)
        outputs = self.session.run(None, {self.input_name: batch})[0]

        # 每一帧一个输出，多帧对应标签“任意一帧出现就算有”，所以取最大值
        scores = outputs.max(axis=0)
        if len(scores) != len(self.characters):
            raise ValueError(
                f"模型输出维度 {len(scores)} 与 characters 数量 {len(self.characters)} 不一致"
            )

        score_map = {}
        threshold_map = {}
        detected = []
        for index, character in enumerate(self.characters):
            score = float(scores[index])
            threshold = float(self.thresholds.get(character, 0.5))
            score_map[character] = score
            threshold_map[character] = threshold
            if score >= threshold:
                detected.append(character)

        return {
            "scores": score_map,
            "thresholds": threshold_map,
            "detected": detected,
            "sampled_frames": len(frames),
            "total_frames": total_frames,
        }

    def display_name(self, character: str) -> str:
        return self.display_names.get(character, character)

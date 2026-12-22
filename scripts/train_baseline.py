#!/usr/bin/env python3
"""MobileNetV3-Small 多标签表情包分类基线。"""

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

ROOT = Path(__file__).resolve().parent.parent
FRAMES_DIR = ROOT / "datasets" / "frames"
LABELS_FILE = ROOT / "datasets" / "labels.csv"
CHARACTERS_FILE = ROOT / "datasets" / "characters.csv"
SPLITS_FILE = ROOT / "datasets" / "splits.csv"
OUT_DIR = ROOT / "runs" / "baseline"

INPUT_SIZE = 160
BATCH_SIZE = 16
MAX_EPOCHS = 60
PATIENCE = 12
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
SEED = 42
NUM_FRAMES = 3
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_characters() -> list[str]:
    with CHARACTERS_FILE.open(encoding="utf-8-sig", newline="") as f:
        return [row["id"].strip() for row in csv.DictReader(f) if row["id"].strip()]


def load_labels(characters: list[str]) -> dict:
    char_index = {character: i for i, character in enumerate(characters)}
    labels = {}
    with LABELS_FILE.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            character = row["character"].strip()
            if character not in char_index:
                raise ValueError(f"labels.csv 中的角色不在 characters.csv 中: {character}")
            image_id = row["image_id"].strip()
            if image_id not in labels:
                labels[image_id] = [None] * len(characters)
            labels[image_id][char_index[character]] = int(row["label"])
    return labels


def load_splits() -> dict[str, list[str]]:
    splits = defaultdict(list)
    with SPLITS_FILE.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            splits[row["split"].strip()].append(row["image_id"].strip())
    return splits


class MemeDataset(Dataset):
    def __init__(self, image_ids, labels, transform):
        self.image_ids = image_ids
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        frames = []
        for frame_index in range(NUM_FRAMES):
            path = FRAMES_DIR / image_id / f"{frame_index}.png"
            with Image.open(path) as image:
                frames.append(self.transform(image.convert("RGB")))
        frames = torch.stack(frames, dim=0)  # [3, C, H, W]

        raw_labels = self.labels[image_id]
        labels = torch.tensor(
            [0.0 if value is None else float(value) for value in raw_labels],
            dtype=torch.float32,
        )
        mask = torch.tensor(
            [0.0 if value is None else 1.0 for value in raw_labels],
            dtype=torch.float32,
        )
        return frames, labels, mask, image_id


def make_transform():
    return transforms.Compose(
        [
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    # 测试里加载 checkpoint 时不需要重新下载 ImageNet 预训练权重
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)

    # 冻结卷积骨干，只训练新的分类头
    for parameter in model.features.parameters():
        parameter.requires_grad = False

    in_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes),
    )
    return model


def forward_frames(model: nn.Module, frames: torch.Tensor) -> torch.Tensor:
    """frames 形状 [B, 3帧, C, H, W]；对每帧打分后取最大值。"""
    batch_size, frame_count, channels, height, width = frames.shape
    logits = model(frames.reshape(batch_size * frame_count, channels, height, width))
    logits = logits.reshape(batch_size, frame_count, -1)
    return logits.max(dim=1).values


def masked_loss(logits, labels, masks, criterion):
    loss_per_class = criterion(logits, labels)
    return (loss_per_class * masks).sum() / masks.sum().clamp_min(1.0)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_samples = 0

    for frames, labels, masks, _ in loader:
        frames = frames.to(device)
        labels = labels.to(device)
        masks = masks.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = forward_frames(model, frames)
        loss = masked_loss(logits, labels, masks, criterion)
        loss.backward()
        optimizer.step()

        batch_size = frames.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def run_inference(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    probs_list = []
    labels_list = []
    masks_list = []
    ids = []

    for frames, labels, masks, batch_ids in loader:
        frames = frames.to(device)
        labels_device = labels.to(device)
        masks_device = masks.to(device)

        logits = forward_frames(model, frames)
        loss = masked_loss(logits, labels_device, masks_device, criterion)

        batch_size = frames.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        probs_list.append(torch.sigmoid(logits).cpu())
        labels_list.append(labels)
        masks_list.append(masks)
        ids.extend(batch_ids)

    return (
        total_loss / max(total_samples, 1),
        torch.cat(probs_list),
        torch.cat(labels_list),
        torch.cat(masks_list),
        ids,
    )


def compute_metrics(probs, labels, masks, characters, thresholds):
    results = {}
    for index, character in enumerate(characters):
        mask = masks[:, index].bool()
        count = int(mask.sum())
        if count == 0:
            continue

        y_true = labels[mask, index].numpy().astype(int)
        y_prob = probs[mask, index].numpy()
        threshold = float(thresholds[character])
        y_pred = (y_prob >= threshold).astype(int)

        matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
        results[character] = {
            "threshold": threshold,
            "count": count,
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "confusion_matrix": matrix.tolist(),  # [[TN, FP], [FN, TP]]
        }
    return results


def calibrate_thresholds(probs, labels, masks, characters):
    thresholds = {}
    grid = np.arange(0.05, 0.96, 0.05)

    for index, character in enumerate(characters):
        mask = masks[:, index].bool()
        if int(mask.sum()) == 0:
            thresholds[character] = 0.5
            continue

        y_true = labels[mask, index].numpy().astype(int)
        y_prob = probs[mask, index].numpy()

        best_threshold = 0.5
        best_f1 = -1.0
        for threshold in grid:
            y_pred = (y_prob >= threshold).astype(int)
            score = f1_score(y_true, y_pred, zero_division=0)
            if score > best_f1:
                best_f1 = float(score)
                best_threshold = float(round(float(threshold), 2))
        thresholds[character] = best_threshold

    return thresholds


def print_metrics(name: str, metrics: dict) -> None:
    print(f"{name}:")
    for character, result in metrics.items():
        print(
            f"  {character}: threshold={result['threshold']:.2f}, "
            f"n={result['count']}, precision={result['precision']:.3f}, "
            f"recall={result['recall']:.3f}, f1={result['f1']:.3f}, "
            f"confusion={result['confusion_matrix']}"
        )


def save_predictions(path, image_ids, probs, labels, masks, characters, thresholds, split):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["split", "image_id", "character", "label", "probability", "threshold", "predicted"]
        )
        for row_index, image_id in enumerate(image_ids):
            for char_index, character in enumerate(characters):
                if masks[row_index, char_index] == 0:
                    continue
                label = int(labels[row_index, char_index].item())
                probability = float(probs[row_index, char_index].item())
                threshold = float(thresholds[character])
                writer.writerow(
                    [
                        split,
                        image_id,
                        character,
                        label,
                        f"{probability:.6f}",
                        f"{threshold:.2f}",
                        int(probability >= threshold),
                    ]
                )


def main() -> None:
    set_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    characters = load_characters()
    labels = load_labels(characters)
    splits = load_splits()

    transform = make_transform()
    train_dataset = MemeDataset(splits["train"], labels, transform)
    val_dataset = MemeDataset(splits["val"], labels, transform)
    test_dataset = MemeDataset(splits["test"], labels, transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"train/val/test images: {len(train_dataset)}/{len(val_dataset)}/{len(test_dataset)}")
    print(f"characters: {characters}")

    model = build_model(len(characters)).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {trainable} / {total}")

    criterion = nn.BCEWithLogitsLoss(reduction="none")
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_path = OUT_DIR / "best.pt"
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_probs, val_labels, val_masks, _ = run_inference(
            model, val_loader, criterion, device
        )
        val_metrics = compute_metrics(
            val_probs, val_labels, val_masks, characters, {c: 0.5 for c in characters}
        )
        val_f1 = val_metrics[characters[0]]["f1"] if characters else 0.0

        print(
            f"epoch {epoch:02d}/{MAX_EPOCHS}: train_loss={train_loss:.4f}, "
            f"val_loss={val_loss:.4f}, val_f1@0.5={val_f1:.3f}"
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "val_f1_at_0.5": float(val_f1),
            }
        )

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "characters": characters,
                    "input_size": INPUT_SIZE,
                    "num_frames": NUM_FRAMES,
                    "epoch": epoch,
                    "val_loss": float(val_loss),
                },
                best_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"early stop at epoch {epoch}; best epoch = {best_epoch}")
                break

    checkpoint = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])

    val_loss, val_probs, val_labels, val_masks, val_ids = run_inference(
        model, val_loader, criterion, device
    )
    thresholds = calibrate_thresholds(val_probs, val_labels, val_masks, characters)
    print(f"calibrated thresholds on val: {thresholds}")

    val_metrics_05 = compute_metrics(
        val_probs, val_labels, val_masks, characters, {c: 0.5 for c in characters}
    )
    val_metrics = compute_metrics(val_probs, val_labels, val_masks, characters, thresholds)

    test_loss, test_probs, test_labels, test_masks, test_ids = run_inference(
        model, test_loader, criterion, device
    )
    test_metrics_05 = compute_metrics(
        test_probs, test_labels, test_masks, characters, {c: 0.5 for c in characters}
    )
    test_metrics = compute_metrics(test_probs, test_labels, test_masks, characters, thresholds)

    print_metrics("val @0.5", val_metrics_05)
    print_metrics("val @calibrated", val_metrics)
    print_metrics("test @0.5", test_metrics_05)
    print_metrics("test @calibrated", test_metrics)

    save_predictions(
        OUT_DIR / "predictions_val.csv",
        val_ids, val_probs, val_labels, val_masks, characters, thresholds, "val",
    )
    save_predictions(
        OUT_DIR / "predictions_test.csv",
        test_ids, test_probs, test_labels, test_masks, characters, thresholds, "test",
    )

    checkpoint["thresholds"] = thresholds
    checkpoint["val_metrics"] = val_metrics
    checkpoint["test_metrics"] = test_metrics
    torch.save(checkpoint, OUT_DIR / "baseline.pt")

    metrics = {
        "characters": characters,
        "input_size": INPUT_SIZE,
        "num_frames": NUM_FRAMES,
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "thresholds": thresholds,
        "val_metrics_at_0.5": val_metrics_05,
        "val_metrics": val_metrics,
        "test_metrics_at_0.5": test_metrics_05,
        "test_metrics": test_metrics,
        "history": history,
    }
    metrics_path = OUT_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved checkpoint: {best_path}")
    print(f"saved baseline: {OUT_DIR / 'baseline.pt'}")
    print(f"saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()

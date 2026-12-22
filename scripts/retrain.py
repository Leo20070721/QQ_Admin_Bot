#!/usr/bin/env python3
"""一键补训：导入新数据 → 抽帧 → 增量切分 → 备份 → 训练 → 导出 ONNX。

在 qqadmin 环境中运行：
    conda activate qqadmin
    python scripts/retrain.py

新图片放入 datasets/incoming/xiongmiaomiao/<类别>/ 后执行即可。
可先加 --prepare-only 检查导入和切分结果，再正式训练。
"""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "datasets"
INCOMING = DATASETS / "incoming" / "xiongmiaomiao"
RUN_DIR = ROOT / "runs" / "baseline"
BACKUP_ROOT = ROOT / "runs" / "backups"
TORCH_CACHE = ROOT / "runs" / "torch_cache"
TMP_DIR = ROOT / "runs" / "tmp"
MODEL_DIR = ROOT / "deploy" / "astrbot" / "data" / "models"
MODEL_FILES = ("meme_admin.onnx", "meme_admin_meta.json")

# 目录名 -> 标签
IMPORT_CATEGORIES = (
    ("positive", 1),
    ("hard_positive", 1),
    ("hard_negative", 0),
    ("negative", 0),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="一键补训表情包识别模型")
    parser.add_argument(
        "--skip-import",
        action="store_true",
        help="跳过从 datasets/incoming 导入新数据",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="只导入、抽帧和增量切分，不训练",
    )
    parser.add_argument(
        "--deploy",
        action="store_true",
        help="训练完成后复制模型到 deploy/astrbot/data/models 并重启 AstrBot",
    )
    parser.add_argument(
        "--deploy-only",
        action="store_true",
        help="不训练，直接把 runs/baseline 当前模型部署并重启 AstrBot",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印会执行的步骤，不修改文件",
    )
    return parser.parse_args()


def build_env() -> dict:
    env = os.environ.copy()
    env.setdefault("TORCH_HOME", str(TORCH_CACHE))
    env.setdefault("JOBLIB_TEMP_FOLDER", str(TMP_DIR))
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def check_training_env() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch, torchvision, sklearn, onnxruntime",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if result.returncode != 0:
        raise SystemExit(
            "当前 Python 不是训练环境。请先执行：\n"
            "    conda activate qqadmin\n"
            "然后再运行：\n"
            "    python scripts/retrain.py"
        )


def run(cmd, env) -> None:
    print(f"\n>>> {shlex.join(str(x) for x in cmd)}")
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def candidate_files() -> dict:
    found = {}
    for category, _ in IMPORT_CATEGORIES:
        source = INCOMING / category
        files = []
        if source.is_dir():
            for path in sorted(source.rglob("*")):
                if not path.is_file():
                    continue
                relative_parts = path.relative_to(source).parts
                if "used" in relative_parts[:-1]:
                    continue
                files.append(path)
        found[category] = files
    return found


def import_new_data(args, env) -> None:
    if args.skip_import:
        print("\n[1/6] 跳过导入（--skip-import）")
        return

    print("\n[1/6] 导入 incoming 中的新数据")
    candidates = candidate_files()
    total = sum(len(files) for files in candidates.values())
    if total == 0:
        print("    没有发现新文件；继续使用现有数据集。")
        return

    for category, label in IMPORT_CATEGORIES:
        files = candidates[category]
        if not files:
            continue
        print(f"    {category}: {len(files)} 个文件，标签 {label}")
        if args.dry_run:
            continue
        run(
            [
                sys.executable,
                str(ROOT / "scripts" / "import_manual_images.py"),
                "--source-dir",
                str(INCOMING / category),
                "--exclude-dir",
                "used",
                "--character",
                "xiongmiaomiao",
                "--label",
                str(label),
                "--mark-used",
            ],
            env,
        )


def prepare_data(args, env) -> None:
    print("\n[2/6] 重新抽取帧")
    print("\n[3/6] 增量切分（保留已有 val/test）")
    if args.dry_run:
        print("    (dry-run) 将执行 extract_frames.py 和 make_splits.py --preserve-splits")
        return

    run([sys.executable, str(ROOT / "scripts" / "extract_frames.py")], env)

    split_cmd = [sys.executable, str(ROOT / "scripts" / "make_splits.py")]
    if (DATASETS / "splits.csv").exists():
        split_cmd.append("--preserve-splits")
    else:
        print("    尚无 splits.csv，将执行全量切分。")
    run(split_cmd, env)


def backup_current_run() -> Path | None:
    if not RUN_DIR.exists():
        print("    runs/baseline 不存在，首次训练，无需备份。")
        return None

    BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    destination = BACKUP_ROOT / f"baseline_{timestamp}"
    shutil.copytree(RUN_DIR, destination)
    print(f"    已备份到 {destination.relative_to(ROOT)}")
    return destination


def read_metrics(run_dir: Path) -> dict | None:
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        return None
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def print_metrics_summary(label: str, run_dir: Path) -> None:
    metrics = read_metrics(run_dir)
    if metrics is None:
        print(f"    {label}: 找不到 metrics.json ({run_dir})")
        return

    print(
        f"    {label}: epoch={metrics.get('best_epoch')} "
        f"thresholds={metrics.get('thresholds')}"
    )
    for split_key, split_name in (("val_metrics", "val"), ("test_metrics", "test")):
        for character, values in metrics.get(split_key, {}).items():
            print(
                f"      {split_name} {character}: "
                f"P={values['precision']:.3f} "
                f"R={values['recall']:.3f} "
                f"F1={values['f1']:.3f} "
                f"n={values['count']}"
            )


def compare_metrics(old_dir: Path | None) -> None:
    print("\n[6/6] 新旧模型指标")
    if old_dir is not None:
        print_metrics_summary("旧模型", old_dir)
    else:
        print("    没有旧模型备份，跳过旧模型对比。")
    print_metrics_summary("新模型", RUN_DIR)


def deploy_model(env) -> None:
    source = {name: RUN_DIR / name for name in MODEL_FILES}
    missing = [str(path) for path in source.values() if not path.exists()]
    if missing:
        raise SystemExit("导出产物不完整，无法部署：" + ", ".join(missing))

    if MODEL_DIR.exists():
        backup_dir = BACKUP_ROOT / (
            "deployed_" + datetime.now().strftime("%Y%m%d-%H%M%S")
        )
        backup_dir.mkdir(parents=True, exist_ok=True)
        for name in MODEL_FILES:
            current = MODEL_DIR / name
            if current.exists():
                shutil.copy2(current, backup_dir / name)
        print(f"    已备份当前部署模型到 {backup_dir.relative_to(ROOT)}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, path in source.items():
        shutil.copy2(path, MODEL_DIR / name)
    print(f"    已复制模型到 {MODEL_DIR.relative_to(ROOT)}")

    print("    重启 AstrBot 容器")
    subprocess.run(
        ["docker", "compose", "restart", "astrbot"],
        cwd=ROOT / "deploy" / "astrbot",
        env=env,
        check=True,
    )


def main() -> None:
    args = parse_args()
    if args.prepare_only and (args.deploy or args.deploy_only):
        raise SystemExit("--prepare-only 不能和 --deploy / --deploy-only 同时使用")

    env = build_env()
    print("=== 表情包模型补训流程 ===")
    print(f"仓库: {ROOT}")

    if args.deploy_only:
        if args.dry_run:
            print("[dry-run] 将复制 runs/baseline 的模型并重启 AstrBot。")
            return
        print("\n[部署]")
        deploy_model(env)
        print("\n部署完成。")
        return

    if not args.dry_run:
        check_training_env()
        TORCH_CACHE.mkdir(parents=True, exist_ok=True)
        TMP_DIR.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        print("模式: dry-run（不会写入文件）")

    import_new_data(args, env)
    prepare_data(args, env)

    if args.prepare_only:
        print("\n已完成数据准备（--prepare-only），未训练。")
        print("确认数据后运行：python scripts/retrain.py")
        return

    if args.dry_run:
        print("\n[dry-run] 后续将：备份 runs/baseline → train_baseline.py → export_onnx.py")
        if args.deploy:
            print("[dry-run] 并复制模型到 deploy/astrbot/data/models，重启 AstrBot。")
        return

    print("\n[4/6] 备份当前模型")
    old_dir = backup_current_run()

    print("\n[5/6] 训练与导出 ONNX")
    run([sys.executable, str(ROOT / "scripts" / "train_baseline.py")], env)
    run([sys.executable, str(ROOT / "scripts" / "export_onnx.py")], env)

    compare_metrics(old_dir)

    if args.deploy:
        print("\n[部署]")
        deploy_model(env)

    print("\n补训完成。")
    print(f"模型与指标: {RUN_DIR}")
    if not args.deploy:
        print("如确认新模型更好，可运行：python scripts/retrain.py --deploy-only")
        print("或手动复制 ONNX/meta 到 deploy/astrbot/data/models/ 并重启 AstrBot。")


if __name__ == "__main__":
    main()

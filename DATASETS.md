# 数据集结构与约定

`datasets/` 是本机数据目录，已加入 `.gitignore`。这里保存原始样本、生成物和暂存文件；本文档记录当前结构与维护约定。

## 当前目录（2026-12-22 快照）

```text
datasets/
├── characters.csv                  # 角色列表：id, display_name
├── labels.csv                      # 唯一数据清单与标签（长格式）
├── splits.csv                      # 图片所属组与 train/val/test
├── raw/                            # 已导入的原始数据
│   ├── images/                     # <sha256>.<ext>，当前 207 张
│   ├── manual.jsonl                # 手工导入记录，当前 163 行
│   └── messages.jsonl              # 群聊提取记录，当前 46 行（44 张唯一图片）
├── frames/                         # 抽帧缓存，207 个目录 / 621 张 PNG
├── incoming/                       # 待导入来源文件
│   └── xiongmiaomiao/
│       ├── positive/used/          # 已导入：107
│       ├── hard_positive/used/     # 已导入：8
│       ├── hard_negative/used/     # 已导入：14
│       └── negative/used/          # 已导入：34
```

当前标签统计：

- 唯一图片：207 张，正样本 117 张、负样本 90 张；
- 切分：train 148（84 正 / 64 负）、val 28（15 正 / 13 负）、test 31（18 正 / 13 负）；
- `labels.csv`、`raw/images/`、`frames/`、`splits.csv` 四者的 image_id 目前一致（207/207/207/207）。

## 数据流

```text
incoming 源文件
    │ import_manual_images.py
    ▼
raw/images/<sha256>.<ext>
raw/manual.jsonl + labels.csv
    │ extract_frames.py
    ▼
frames/<sha256>/{0,1,2}.png
    │ make_splits.py
    ▼
splits.csv → train_baseline.py → runs/baseline/
```

群聊提取路径：

```text
extract_group_images.py
    │
    ▼
raw/images + raw/messages.jsonl + labels.csv
```

## 目录用途

- `characters.csv`：角色定义，`labels.csv` 的 `character` 字段必须出现在这里。
- `labels.csv`：唯一的标签来源。格式为 `image_id,character,label,note`，一个 `(image_id, character)` 一行，支持以后扩展多个角色。
- `raw/images/`：已导入的原始图片，文件名为原图内容的 SHA-256；这是训练数据的唯一图像来源。
- `raw/manual.jsonl`：手工导入的来源记录（原始文件名、原始路径、哈希、导入时间等）。
- `raw/messages.jsonl`：群聊提取的来源记录；一行是一条群消息，里面可能包含多张图片。
- `frames/`：从 `raw/images/` 生成的 3 帧 PNG 缓存，可删除后由 `extract_frames.py` 重建。
- `incoming/xiongmiaomiao/`：新的手工收集文件。按目录含义给标签：
  - `positive/`、`hard_positive/` → 1；
  - `negative/`、`hard_negative/` → 0。
  - 导入完成后，把源文件移动到对应目录的 `used/` 下；导入脚本加 `--mark-used` 会自动完成这一步，后续导入时也会自动跳过 `used/`。
- `splits.csv`：`image_id,group_id,split`。`group_id` 来自 dHash 近重复分组；同一组必须落在同一个 split。

## 补训流程

新数据放好后，一条命令即可完成导入、抽帧、增量切分、备份和补训：

```bash
conda activate qqadmin
cd /home/leo0721/DSH/QQ_Admin_Bot
python scripts/retrain.py
```

可选参数：`--dry-run`、`--prepare-only`、`--deploy`、`--deploy-only`，详见 [README.md](./README.md)。补训会保留已有 val/test，并把旧模型备份到 `runs/backups/`。

## 维护约定

1. 新增数据先放到 `incoming/xiongmiaomiao/<类别>/`，不要直接改 `raw/images/`。
2. 使用 `import_manual_images.py` 导入，再用 `extract_frames.py` 重建抽帧。
3. 增量加入数据时使用：

   ```bash
   python scripts/make_splits.py --preserve-splits
   ```

   该模式保留已有图片的 train/val/test 归属，新组默认进入 train；如果同一个近重复组里的旧图片分属不同 split，会报错停止。
4. 只有需要从零重建切分时才使用：

   ```bash
   python scripts/make_splits.py
   ```

   全量重建会重新打乱所有组的 train/val/test，不适合用来比较新旧模型。
5. `raw/manual.jsonl` 和 `raw/messages.jsonl` 是来源日志，不要手工修改；`frames/` 和 `splits.csv` 是可以由脚本重建的派生物（`splits.csv` 在增量流程中同时承担“评估切分记录”的作用，修改前先备份）。
6. 当前 dHash 分组阈值为 12，这是数据切分/防泄漏参数，不属于模型精度指标。
7. 数据集目录不进 Git；结构与命令说明在根目录的 [DATASETS.md](./DATASETS.md) 和 [README.md](./README.md) 中维护。
8. 早期的 `datasets/reference/` 因重复度较高已删除，不再作为独立参考集使用。

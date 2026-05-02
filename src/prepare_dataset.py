"""将 YOLO 格式 images/ + labels/ 整理为 train/val 并生成 data.yaml。"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="划分 train/val 并生成 data.yaml")
    p.add_argument("--images", type=str, required=True, help="含图片的目录（可含子目录，将扁平收集）")
    p.add_argument("--labels", type=str, required=True, help="与图片同名的 .txt 标签目录")
    p.add_argument("--out", type=str, default="datasets/custom", help="输出数据集根目录")
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--names", type=str, default="vehicle", help="逗号分隔类名，顺序对应 id 0,1,2...")
    return p.parse_args()


def collect_pairs(images_dir: Path, labels_dir: Path) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for img_path in sorted(images_dir.rglob("*")):
        if img_path.suffix.lower() not in IMG_EXT:
            continue
        lab = labels_dir / f"{img_path.stem}.txt"
        if not lab.is_file():
            continue
        pairs.append((img_path, lab))
    return pairs


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    images_dir = Path(args.images)
    labels_dir = Path(args.labels)
    out_root = Path(args.out)
    (out_root / "images" / "train").mkdir(parents=True, exist_ok=True)
    (out_root / "images" / "val").mkdir(parents=True, exist_ok=True)
    (out_root / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (out_root / "labels" / "val").mkdir(parents=True, exist_ok=True)

    pairs = collect_pairs(images_dir, labels_dir)
    if not pairs:
        raise SystemExit("未找到匹配的图片与标签，请检查 --images / --labels 路径。")
    random.shuffle(pairs)
    n_val = max(1, int(len(pairs) * args.val_ratio))
    val_list = pairs[:n_val]
    train_list = pairs[n_val:]

    def copy_split(subset: list[tuple[Path, Path]], split: str) -> None:
        for ip, lp in subset:
            dst_i = out_root / "images" / split / ip.name
            dst_l = out_root / "labels" / split / f"{ip.stem}.txt"
            shutil.copy2(ip, dst_i)
            shutil.copy2(lp, dst_l)

    copy_split(val_list, "val")
    copy_split(train_list, "train")

    names_list = [x.strip() for x in args.names.split(",") if x.strip()]
    names_yaml = "\n".join(f"  {i}: {n}" for i, n in enumerate(names_list))
    data_yaml = out_root / "data.yaml"
    abs_root = out_root.resolve().as_posix()
    data_yaml.write_text(
        f"path: {abs_root}\n"
        f"train: images/train\n"
        f"val: images/val\n\n"
        f"names:\n{names_yaml}\n",
        encoding="utf-8",
    )
    print(f"完成: {len(train_list)} train, {len(val_list)} val -> {data_yaml}")


if __name__ == "__main__":
    main()

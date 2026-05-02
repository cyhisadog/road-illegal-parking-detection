"""
道路违停检测 — 统一入口（训练 / 评估 / 推理 / 数据准备）。
用法: python main.py <子命令> [参数...]
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))


def print_help() -> None:
    print(
        """
用法:
  python main.py smoke
  python main.py prepare-data --images <图目录> --labels <txt目录> [--out datasets/custom]
  python main.py train-both --data <data.yaml> [--epochs 100] [--device 0]
  python main.py eval-compare --data <data.yaml> --weights-v8 <best.pt> --weights-v11 <best.pt>
  python main.py infer --source <图片或视频或目录> [--mode compare|single] [--video-stationary]
"""
    )


def smoke() -> int:
    print("Smoke: 预训练权重推理自检 …")
    from ultralytics import YOLO

    m = YOLO("yolov8n.pt")
    url = "https://ultralytics.com/images/bus.jpg"
    r = m.predict(url, save=False, verbose=False)
    n = len(r[0].boxes) if r[0].boxes is not None else 0
    print("YOLOv8 OK, boxes:", n)
    m11 = YOLO("yolo11n.pt")
    r2 = m11.predict(url, save=False, verbose=False)
    n2 = len(r2[0].boxes) if r2[0].boxes is not None else 0
    print("YOLO11 OK, boxes:", n2)
    return 0


def main() -> int:
    if len(sys.argv) < 2:
        print_help()
        return 1
    cmd = sys.argv[1]
    tail = sys.argv[2:]
    if cmd in ("-h", "--help", "help"):
        print_help()
        return 0
    if cmd == "smoke":
        return smoke()
    if cmd == "train-both":
        sys.argv = ["train_both"] + tail
        from train_both import main as m

        m()
        return 0
    if cmd == "eval-compare":
        sys.argv = ["eval_compare"] + tail
        from eval_compare import main as m

        m()
        return 0
    if cmd == "prepare-data":
        sys.argv = ["prepare_dataset"] + tail
        from prepare_dataset import main as m

        m()
        return 0
    if cmd == "infer":
        sys.argv = ["infer_media"] + tail
        from infer_media import main as m

        m()
        return 0
    print("未知子命令:", cmd)
    print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

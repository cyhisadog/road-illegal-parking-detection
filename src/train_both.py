"""依次训练 YOLOv8 与 YOLO11，便于实验对比。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, required=True, help="data.yaml")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", type=str, default="", help="GPU 填 0；CPU 填 cpu；留空自动")
    p.add_argument("--weights-v8", type=str, default="yolov8n.pt")
    p.add_argument("--weights-v11", type=str, default="yolo11n.pt")
    p.add_argument("--project", type=str, default="runs/train_compare")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    project = Path(args.project)
    project.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"data": str(Path(args.data).resolve()), "runs": []}

    for tag, weights in [("yolov8", args.weights_v8), ("yolo11", args.weights_v11)]:
        name = f"{tag}_exp"
        model = YOLO(weights)
        dev = args.device if args.device else None
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=dev,
            project=str(project),
            name=name,
        )
        best = project / name / "weights" / "best.pt"
        manifest["runs"].append(
            {
                "model": tag,
                "weights_init": weights,
                "best_weights": str(best.resolve()) if best.is_file() else None,
                "save_dir": str((project / name).resolve()),
            }
        )

    out = project / "train_manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入 {out}")


if __name__ == "__main__":
    main()

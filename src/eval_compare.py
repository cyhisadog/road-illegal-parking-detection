"""在相同验证集上评估两个权重，输出 mAP、速度等对比 JSON。"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--weights-v8", type=str, required=True, help="yolov8 best.pt")
    p.add_argument("--weights-v11", type=str, required=True, help="yolo11 best.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", type=str, default="", help="如 0 / cpu，留空则自动")
    p.add_argument("--out", type=str, default="runs/eval_compare/report.json")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--bench-frames", type=int, default=20)
    return p.parse_args()


def _metrics_dict(metrics) -> dict:
    """兼容不同版本 Ultralytics 的 DetMetrics。"""
    out: dict = {}
    try:
        box = metrics.box
        if hasattr(box, "mp"):
            out["precision"] = float(box.mp)
        if hasattr(box, "mr"):
            out["recall"] = float(box.mr)
        if hasattr(box, "map50"):
            out["mAP50"] = float(box.map50)
        if hasattr(box, "map"):
            out["mAP50-95"] = float(box.map)
    except Exception:
        pass
    rd = getattr(metrics, "results_dict", None)
    if isinstance(rd, dict) and len(out) < 2:
        for k, v in rd.items():
            if isinstance(v, (int, float)) and k not in out:
                out[k] = float(v)
    return out


def bench_infer_speed(model: YOLO, imgsz: int, device: str, warmup: int, n: int) -> float:
    import torch

    if device:
        dev = device
    else:
        dev = "0" if torch.cuda.is_available() else "cpu"
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    for _ in range(warmup):
        model.predict(dummy, imgsz=imgsz, verbose=False, device=dev)
    t0 = time.perf_counter()
    for _ in range(n):
        model.predict(dummy, imgsz=imgsz, verbose=False, device=dev)
    return (time.perf_counter() - t0) / n * 1000.0


def main() -> None:
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: dict = {"data": str(Path(args.data).resolve()), "models": []}

    for tag, w in [("yolov8", args.weights_v8), ("yolo11", args.weights_v11)]:
        m = YOLO(w)
        dev = args.device if args.device else None
        metrics = m.val(data=args.data, imgsz=args.imgsz, device=dev, plots=False, verbose=False)
        ms = bench_infer_speed(m, args.imgsz, args.device, args.warmup, args.bench_frames)
        report["models"].append(
            {
                "tag": tag,
                "weights": str(Path(w).resolve()),
                "metrics": _metrics_dict(metrics),
                "infer_ms_mean_est": ms,
            }
        )

    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

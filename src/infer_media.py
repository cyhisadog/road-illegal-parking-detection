"""图片/视频推理：单模型或 YOLOv8+YOLO11 对比，可选 ROI 叠加与视频静止判定。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import argparse
from typing import Callable

import cv2
from ultralytics import YOLO

from pipeline import (
    get_wanted_ids,
    load_roi,
    predict_frame,
    draw_boxes_bgr,
    roi_stationary_cfg,
)
from roi_rules import draw_zones_bgr
from stationary import StationaryTracker


IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="违停检测推理")
    p.add_argument("--source", type=str, required=True)
    p.add_argument("--mode", choices=("single", "compare"), default="single")
    p.add_argument("--weights", type=str, default="yolov8n.pt", help="单模型模式权重")
    p.add_argument("--weights-v8", type=str, default="yolov8n.pt")
    p.add_argument("--weights-v11", type=str, default="yolo11n.pt")
    p.add_argument(
        "--roi",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "config" / "roi_example.json"),
    )
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--device", type=str, default="")
    p.add_argument(
        "--out-dir",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "runs" / "infer"),
    )
    p.add_argument("--vehicle-names", type=str, default="car,bus,truck,motorcycle")
    p.add_argument("--no-draw-roi", action="store_true", help="不绘制 ROI 多边形")
    p.add_argument(
        "--video-stationary",
        action="store_true",
        help="视频启用轨迹+静止判定（区分驶过与违停）",
    )
    return p.parse_args()


def _draw_roi_flag(args: argparse.Namespace) -> bool:
    return not args.no_draw_roi


def process_image(
    models: list[tuple[str, YOLO]],
    path: Path,
    roi: dict,
    wanted_ids_fn: Callable[[YOLO], set[int]],
    conf: float,
    device: str | None,
    out_dir: Path,
    draw_roi: bool,
    use_track: bool,
    summary: list,
) -> None:
    img = cv2.imread(str(path))
    if img is None:
        return
    for tag, model in models:
        tr = StationaryTracker(roi_stationary_cfg(roi)) if use_track else None
        boxes, dt_ms = predict_frame(
            model, img, roi, wanted_ids_fn(model), conf, device,
            use_track=use_track, tracker_state=tr,
        )
        summary.append({
            "file": str(path),
            "model": tag,
            "infer_ms": dt_ms,
            "num_vehicles": len(boxes),
            "illegal_count": sum(1 for b in boxes if b["parking_status"] == "illegal"),
        })
        vis = img.copy()
        if draw_roi:
            draw_zones_bgr(
                vis,
                roi.get("illegal_zones") or [],
                roi.get("legal_parking_zones") or [],
            )
        draw_boxes_bgr(vis, boxes)
        out_path = out_dir / f"{path.stem}_{tag}.jpg"
        cv2.imwrite(str(out_path), vis)


def process_video(
    models: list[tuple[str, YOLO]],
    path: Path,
    roi: dict,
    wanted_ids_fn: Callable[[YOLO], set[int]],
    conf: float,
    device: str | None,
    out_dir: Path,
    draw_roi: bool,
    use_track: bool,
    summary: list,
) -> None:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writers: dict[str, cv2.VideoWriter] = {}
    for tag, _ in models:
        outp = out_dir / f"{path.stem}_{tag}.mp4"
        writers[tag] = cv2.VideoWriter(
            str(outp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
        )
    frame_idx = 0
    trackers = {tag: StationaryTracker(roi_stationary_cfg(roi)) for tag, _ in models} if use_track else {}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for tag, model in models:
            tr = trackers.get(tag) if use_track else None
            boxes, _ = predict_frame(
                model,
                frame,
                roi,
                wanted_ids_fn(model),
                conf,
                device,
                use_track=use_track,
                tracker_state=tr,
            )
            vis = frame.copy()
            if draw_roi:
                draw_zones_bgr(
                    vis,
                    roi.get("illegal_zones") or [],
                    roi.get("legal_parking_zones") or [],
                )
            draw_boxes_bgr(vis, boxes)
            writers[tag].write(vis)
        frame_idx += 1
    cap.release()
    for wri in writers.values():
        wri.release()
    summary.append({"file": str(path), "type": "video", "frames": frame_idx})


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    roi = load_roi(args.roi)
    device = args.device or None
    draw_roi = _draw_roi_flag(args)
    use_track = bool(args.video_stationary)

    vnames = args.vehicle_names

    def wanted_ids_fn(m: YOLO) -> set[int]:
        return get_wanted_ids(m, vnames)

    if args.mode == "single":
        models = [("model", YOLO(args.weights))]
    else:
        models = [
            ("yolov8", YOLO(args.weights_v8)),
            ("yolo11", YOLO(args.weights_v11)),
        ]

    source = Path(args.source)
    summary: list = []

    def run_path(p: Path) -> None:
        if p.suffix.lower() in IMG_EXT:
            process_image(
                models, p, roi, wanted_ids_fn, args.conf, device,
                out_dir, draw_roi, False,
                summary,
            )
        elif p.suffix.lower() in VID_EXT:
            process_video(
                models, p, roi, wanted_ids_fn, args.conf, device,
                out_dir, draw_roi, use_track,
                summary,
            )

    if source.is_file():
        run_path(source)
    elif source.is_dir():
        for p in sorted(source.iterdir()):
            if p.is_file():
                run_path(p)

    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump({"runs": summary}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

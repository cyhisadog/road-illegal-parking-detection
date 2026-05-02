"""检测 + ROI +（可选）静止轨迹，输出统一结构。"""
from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import time
from typing import Any

import cv2
from ultralytics import YOLO

from roi_rules import bbox_center_xyxy, classify_parking, load_roi_config
from roi_rules import _point_in_polygon
from stationary import StationaryConfig, StationaryTracker


def vehicle_class_ids(names: dict[int, str] | list, wanted: set[str]) -> set[int]:
    if isinstance(names, dict):
        return {i for i, n in names.items() if str(n).lower() in wanted}
    return {i for i, n in enumerate(names) if str(n).lower() in wanted}


def get_wanted_ids(model: YOLO, vehicle_names_csv: str) -> set[int]:
    wanted = {x.strip().lower() for x in vehicle_names_csv.split(",") if x.strip()}
    names = model.model.names if hasattr(model, "model") else model.names
    return vehicle_class_ids(names, wanted)


def roi_stationary_cfg(roi: dict) -> StationaryConfig:
    s = roi.get("stationary") or {}
    return StationaryConfig(
        window_frames=int(s.get("window_frames", 15)),
        max_center_displacement_px=float(s.get("max_center_displacement_px", 12.0)),
        min_stationary_frames=int(s.get("min_stationary_frames", 10)),
    )


def _in_any_poly(cx: float, cy: float, polys: list) -> bool:
    for poly in polys:
        if len(poly) >= 3 and _point_in_polygon(cx, cy, poly):
            return True
    return False


def parking_status_with_motion(
    xyxy: list[float],
    illegal_polys: list,
    legal_polys: list,
    *,
    track_id: int | None,
    tracker: StationaryTracker | None,
) -> str:
    if tracker is None or track_id is None:
        return classify_parking(xyxy, illegal_polys, legal_polys)
    tracker.update(int(track_id), xyxy)
    cx, cy = bbox_center_xyxy(xyxy)
    if _in_any_poly(cx, cy, legal_polys):
        return "legal"
    if not _in_any_poly(cx, cy, illegal_polys):
        return "unknown"
    if tracker.is_long_stationary(int(track_id)):
        return "illegal"
    return "transit"


def predict_frame(
    model: YOLO,
    frame,
    roi: dict,
    wanted_ids: set[int],
    conf: float,
    device: str | None,
    *,
    use_track: bool,
    tracker_state: StationaryTracker | None,
) -> tuple[list[dict[str, Any]], float]:
    t0 = time.perf_counter()
    illegal_zones = roi.get("illegal_zones") or []
    legal_zones = roi.get("legal_parking_zones") or []

    if use_track and tracker_state is not None:
        results = model.track(
            frame,
            conf=conf,
            verbose=False,
            device=device or None,
            persist=True,
            tracker="bytetrack.yaml",
        )[0]
    else:
        results = model.predict(frame, conf=conf, verbose=False, device=device or None)[0]

    dt_ms = (time.perf_counter() - t0) * 1000.0
    boxes_out: list[dict[str, Any]] = []

    if results.boxes is None or len(results.boxes) == 0:
        return boxes_out, dt_ms

    xyxy = results.boxes.xyxy.cpu().numpy()
    cls = results.boxes.cls.cpu().numpy().astype(int)
    confs = results.boxes.conf.cpu().numpy()
    tids = None
    if use_track and results.boxes.id is not None:
        tids = results.boxes.id.cpu().numpy().astype(int)

    for i in range(len(xyxy)):
        c = int(cls[i])
        if c not in wanted_ids:
            continue
        b = xyxy[i].tolist()
        tid = int(tids[i]) if tids is not None else None
        status = parking_status_with_motion(
            b,
            illegal_zones,
            legal_zones,
            track_id=tid,
            tracker=tracker_state,
        )
        item: dict[str, Any] = {
            "xyxy": b,
            "cls": c,
            "cls_name": results.names[c],
            "conf": float(confs[i]),
            "parking_status": status,
        }
        if tid is not None:
            item["track_id"] = tid
        boxes_out.append(item)

    return boxes_out, dt_ms


def color_for_status(status: str) -> tuple[int, int, int]:
    if status == "illegal":
        return (0, 0, 255)
    if status == "legal":
        return (0, 220, 0)
    if status == "transit":
        return (0, 200, 255)
    return (160, 160, 160)


def draw_boxes_bgr(frame, boxes: list[dict]) -> None:
    for b in boxes:
        x1, y1, x2, y2 = map(int, b["xyxy"])
        col = color_for_status(b["parking_status"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        tid = b.get("track_id")
        extra = f" id{tid}" if tid is not None else ""
        label = f"{b['cls_name']}{extra} {b['parking_status']}"
        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 6, 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            col,
            1,
            cv2.LINE_AA,
        )


def load_roi(path: str | Path) -> dict:
    return load_roi_config(path)

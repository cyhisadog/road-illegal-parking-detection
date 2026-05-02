"""基于多边形 ROI 的违停规则：与检测框几何关系判定合法/非法。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2


def _point_in_polygon(x: float, y: float, poly: list[list[float]]) -> bool:
    """射线法判断点是否在多边形内。"""
    n = len(poly)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def bbox_center_xyxy(box: list[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def load_roi_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def classify_parking(
    xyxy: list[float],
    illegal_polys: list[list[list[float]]],
    legal_polys: list[list[list[float]]],
) -> str:
    """
    返回 'legal' | 'illegal' | 'unknown'。
    优先：中心在合法停车位内 -> legal；否则中心在任一非法区 -> illegal；否则 unknown。
    """
    cx, cy = bbox_center_xyxy(xyxy)
    for poly in legal_polys:
        if len(poly) >= 3 and _point_in_polygon(cx, cy, poly):
            return "legal"
    for poly in illegal_polys:
        if len(poly) >= 3 and _point_in_polygon(cx, cy, poly):
            return "illegal"
    return "unknown"


def draw_zones_bgr(
    frame,
    illegal_polys: list[list[list[float]]],
    legal_polys: list[list[list[float]]],
    *,
    illegal_color: tuple[int, int, int] = (0, 0, 200),
    legal_color: tuple[int, int, int] = (0, 180, 0),
    thickness: int = 2,
) -> None:
    """在 BGR 图像上绘制半透明 ROI（原地修改）。"""
    overlay = frame.copy()
    for poly in illegal_polys:
        if len(poly) >= 3:
            pts = np_int32_poly(poly)
            cv2.polylines(overlay, [pts], True, illegal_color, thickness)
            cv2.fillPoly(overlay, [pts], illegal_color)
    for poly in legal_polys:
        if len(poly) >= 3:
            pts = np_int32_poly(poly)
            cv2.polylines(overlay, [pts], True, legal_color, thickness)
            cv2.fillPoly(overlay, [pts], legal_color)
    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)


def np_int32_poly(poly: list[list[float]]):
    import numpy as np

    return np.array(poly, dtype=np.int32).reshape((-1, 1, 2))

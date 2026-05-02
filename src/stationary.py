"""视频流中利用轨迹中心点位移区分「驶过」与「违停静止」。"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque


@dataclass
class StationaryConfig:
    window_frames: int = 15
    max_center_displacement_px: float = 12.0
    min_stationary_frames: int = 10


def bbox_center(xyxy: list[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = xyxy
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _window_max_span(centers: Deque[tuple[float, float]]) -> float:
    if len(centers) < 2:
        return 0.0
    xs = [c[0] for c in centers]
    ys = [c[1] for c in centers]
    return max(max(xs) - min(xs), max(ys) - min(ys))


class StationaryTracker:
    """按 track_id 维护最近若干帧的中心点，估计是否静止。"""

    def __init__(self, cfg: StationaryConfig | None = None) -> None:
        self.cfg = cfg or StationaryConfig()
        self._hist: dict[int, Deque[tuple[float, float]]] = defaultdict(
            lambda: deque(maxlen=self.cfg.window_frames)
        )
        self._stationary_count: dict[int, int] = defaultdict(int)

    def reset(self) -> None:
        self._hist.clear()
        self._stationary_count.clear()

    def update(self, track_id: int, xyxy: list[float]) -> tuple[bool, int]:
        """
        更新轨迹并返回 (本帧是否视为静止片段内, 连续静止帧数)。
        静止：窗口内中心点最大跨度 < max_center_displacement_px，且窗口至少 3 个点。
        """
        tid = int(track_id)
        h = self._hist[tid]
        h.append(bbox_center(xyxy))
        span = _window_max_span(h)
        stationary_now = len(h) >= 3 and span < self.cfg.max_center_displacement_px
        if stationary_now:
            self._stationary_count[tid] += 1
        else:
            self._stationary_count[tid] = 0
        return stationary_now, self._stationary_count[tid]

    def is_long_stationary(self, track_id: int) -> bool:
        return self._stationary_count[int(track_id)] >= self.cfg.min_stationary_frames

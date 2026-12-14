"""Pretrained person detection (Ultralytics YOLO, COCO 'person' class) and a
simple rule that recognises the pitch camera from the people in the frame.

In the pitch camera (high, behind the bowler) every player is small: the batter
at the far end, fielders, the umpire near the camera at most ~40 % of the frame
height. Close-ups always contain someone much larger. Graphics (e.g. ball
tracking) can contain tiny figures too, so the pipeline also requires the score
bar to be visible.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PitchViewRule:
    max_person_height: float = 0.45   # nobody taller than this fraction of the frame
    small_height: float = 0.20        # 'small' person
    min_small: int = 1                # at least this many small people


class PersonDetector:
    def __init__(self, model: str = "yolo11n.pt", conf: float = 0.25, imgsz: int = 640,
                 device: str | None = None):
        from ultralytics import YOLO
        self.model = YOLO(model)
        self.conf, self.imgsz, self.device = conf, imgsz, device

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """Return person boxes as an (n, 5) array: x0, y0, x1, y1, score (pixels)."""
        r = self.model(frame, classes=[0], conf=self.conf, imgsz=self.imgsz,
                       device=self.device, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return np.zeros((0, 5), np.float32)
        return np.hstack([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()[:, None]])


def person_heights(boxes: np.ndarray, frame_h: int) -> np.ndarray:
    return (boxes[:, 3] - boxes[:, 1]) / frame_h if len(boxes) else np.zeros(0)


def is_pitch_view(heights: np.ndarray, rule: PitchViewRule = PitchViewRule()) -> bool:
    if len(heights) == 0:
        return False
    return bool(heights.max() <= rule.max_person_height
                and (heights <= rule.small_height).sum() >= rule.min_small)

"""Training-free pitch check: in the pitch camera the pitch is a lighter, less
saturated strip in the middle of the frame, with darker grass right next to it.
Outfield, boundary and stadium shots have no such strip; close-ups with a bright
face in the middle are more saturated in the centre, not less.

Measured on 34 real thumbnails from one broadcast (Ind v Pak, T20 WC 2022): all
25 pitch-camera frames had a brightness contrast of 12-31, all 9 other shots 5 or
less. A learned pitch detector can replace this later; the interface stays the same.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class StripRule:
    min_brightness_contrast: float = 8.0    # centre strip V minus grass-gap V
    min_desaturation: float = -10.0         # grass-gap S minus centre S
    centre: tuple = (0.42, 0.58)            # x range of the pitch strip
    gaps: tuple = ((0.30, 0.37), (0.63, 0.70))   # grass between pitch and side strips
    rows: tuple = (0.25, 0.75)              # y range (skips sky/boards and the score bar)


def strip_contrast(frame: np.ndarray, rule: StripRule = StripRule()) -> tuple[float, float]:
    small = cv2.resize(frame, (240, int(frame.shape[0] * 240 / frame.shape[1])),
                       interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, w = hsv.shape[:2]
    ys = slice(int(h * rule.rows[0]), int(h * rule.rows[1]))
    band = hsv[ys, int(w * rule.centre[0]):int(w * rule.centre[1])]
    gaps = np.concatenate([hsv[ys, int(w * a):int(w * b)] for a, b in rule.gaps], axis=1)
    dv = float(band[..., 2].mean() - gaps[..., 2].mean())
    ds = float(gaps[..., 1].mean() - band[..., 1].mean())
    return dv, ds


def is_pitch_strip(dv: float, ds: float, rule: StripRule = StripRule()) -> bool:
    return dv >= rule.min_brightness_contrast and ds >= rule.min_desaturation

"""Shot-boundary (camera cut) detection.

Compares colour histograms of consecutive sampled frames. A hard cut changes the
whole colour distribution at once; camera pans and players moving change it slowly.
An adaptive threshold (median + k * MAD of recent differences) copes with
broadcasts that are generally busier or calmer.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Shot:
    start: float          # seconds
    end: float            # seconds
    frame_idx: list       # indices into the sampled-frame list

    @property
    def duration(self) -> float:
        return self.end - self.start


def frame_hist(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(h, h).flatten()


def hist_distance(a: np.ndarray, b: np.ndarray) -> float:
    # Bhattacharyya distance: 0 = identical, 1 = no overlap
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


def detect_cuts(times: list[float], hists: list[np.ndarray],
                min_abs: float = 0.35, max_abs: float = 0.55, k: float = 6.0, window: int = 25,
                min_gap: float = 0.3) -> list[int]:
    """Return sampled-frame indices where a new shot starts (always includes 0)."""
    d = np.array([0.0] + [hist_distance(hists[i - 1], hists[i]) for i in range(1, len(hists))])
    cuts = [0]
    for i in range(1, len(d)):
        lo = max(1, i - window)
        recent = d[lo:i] if i > 1 else d[1:2]
        med = float(np.median(recent)) if len(recent) else 0.0
        mad = float(np.median(np.abs(recent - med))) if len(recent) else 0.0
        # cap: during very busy shots (crowd, fast pans) the adaptive part can
        # climb so high that the next real cut is missed
        thr = min(max_abs, max(min_abs, med + k * 1.4826 * mad))
        if d[i] > thr and times[i] - times[cuts[-1]] >= min_gap:
            cuts.append(i)
    return cuts


def split_shots(times: list[float], cuts: list[int]) -> list[Shot]:
    shots = []
    bounds = cuts + [len(times)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        end = times[b] if b < len(times) else times[-1] + (times[-1] - times[-2] if len(times) > 1 else 0.2)
        shots.append(Shot(times[a], end, list(range(a, b))))
    return shots

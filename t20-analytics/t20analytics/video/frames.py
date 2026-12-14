"""Read a match video as a stream of downscaled frames at a fixed sample rate."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np


@dataclass
class VideoInfo:
    path: str
    fps: float
    n_frames: int
    duration: float
    width: int
    height: int


def video_info(path: str) -> VideoInfo:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return VideoInfo(path, fps, n, n / fps if fps else 0.0, w, h)


def iter_frames(path: str, sample_fps: float = 5.0, width: int | None = 320,
                start: float = 0.0, end: float | None = None) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (timestamp_seconds, BGR frame resized to `width`) at ~sample_fps.

    Reads sequentially (grab/retrieve) instead of seeking: seeking is slow and
    inaccurate on most broadcast codecs. 5 fps is enough to find camera cuts and
    classify views; later phases (ball tracking) re-read at full frame rate.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps / sample_fps)))
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    idx = int(round(start * fps))
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            t = idx / fps
            if end is not None and t > end:
                break
            h, w = frame.shape[:2]
            if width is not None and w != width:
                frame = cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
            yield t, frame
        idx += 1
    cap.release()

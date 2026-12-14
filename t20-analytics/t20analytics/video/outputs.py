"""Outputs for checking delivery detection: contact sheet and per-delivery clips."""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def grab_frame(video: str, t: float, width: int = 240) -> np.ndarray | None:
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    h, w = frame.shape[:2]
    return cv2.resize(frame, (width, int(h * width / w)))


def contact_sheet(video: str, deliveries: pd.DataFrame, out_path: str,
                  cols: int = 6, width: int = 240, max_items: int = 60):
    """Grid of thumbnails, one per detected delivery (frame 1 s after it starts),
    labelled with index, time and flags. A quick way to eyeball false positives."""
    tiles = []
    for _, r in deliveries.head(max_items).iterrows():
        img = grab_frame(video, min(r["start"] + 1.0, (r["start"] + r["end"]) / 2), width)
        if img is None:
            continue
        bar_h = 34
        tile = np.full((img.shape[0] + bar_h, width, 3), 255, np.uint8)
        tile[bar_h:] = img
        m, s = divmod(r["start"], 60)
        label = f"#{int(r['delivery_idx'])}  {int(m):02d}:{s:04.1f}  {r['duration']:.1f}s"
        cv2.putText(tile, label, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (25, 25, 25), 1, cv2.LINE_AA)
        if r.get("flags"):
            cv2.putText(tile, "check: " + str(r["flags"]).split(";")[0][:30], (6, 29),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (40, 70, 236), 1, cv2.LINE_AA)
        tiles.append(tile)
    if not tiles:
        return
    th = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
             for t in tiles]
    rows = []
    for i in range(0, len(tiles), cols):
        row = tiles[i:i + cols]
        row += [np.full_like(tiles[0], 255)] * (cols - len(row))
        rows.append(np.hstack([cv2.copyMakeBorder(t, 4, 4, 4, 4, cv2.BORDER_CONSTANT,
                                                  value=(255, 255, 255)) for t in row]))
    cv2.imwrite(out_path, np.vstack(rows))


def export_clips(video: str, deliveries: pd.DataFrame, out_dir: str,
                 pad_before: float = 0.5, pad_after: float = 0.5):
    """Cut one mp4 per delivery with ffmpeg (re-encoded, so cuts are frame-accurate)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for _, r in deliveries.iterrows():
        start = max(0.0, r["start"] - pad_before)
        dur = r["end"] - r["start"] + pad_before + pad_after
        dst = out / f"delivery_{int(r['delivery_idx']):03d}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-i", video,
                        "-t", f"{dur:.2f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                        "-c:a", "aac", str(dst)], check=True)

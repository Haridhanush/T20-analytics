"""Ball detection, tracking and bounce finding for pitch-camera delivery clips.

Pipeline per delivery:
  1. detect ball candidates in every frame (YOLO fine-tuned on cricket balls, or
     COCO 'sports ball' as a weak fallback)
  2. keep candidates near the pitch (using the pitch calibration) and link them
     into tracks with a constant-velocity gate; pick the track that moves up the
     screen (from the bowler towards the batter) with the most confident points
  3. find the bounce: the image path bends at the bounce (the ball stops coming
     down and starts going up), so fit a continuous two-segment line to the
     vertical position over time and take the best breakpoint
  4. the ball is on the ground at the bounce, so the pitch homography maps that
     pixel to metres -> length (from the batter's stumps) and line
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .homography import STUMPS_HALF, to_pitch

COCO_SPORTS_BALL = 32


class BallDetector:
    """YOLO ball detector. With a fine-tuned model, give the class name or index
    of the ball; with a COCO model the 'sports ball' class is used."""

    def __init__(self, model: str = "yolo11s.pt", ball_class: str | int | None = None,
                 conf: float = 0.10, imgsz: int = 1280, device: str | None = None):
        from ultralytics import YOLO
        self.model = YOLO(model)
        names = self.model.names
        if ball_class is None:
            ball_class = next((i for i, n in names.items() if "ball" in str(n).lower()), COCO_SPORTS_BALL)
        elif isinstance(ball_class, str):
            ball_class = next(i for i, n in names.items() if str(n).lower() == ball_class.lower())
        self.cls, self.conf, self.imgsz, self.device = int(ball_class), conf, imgsz, device
        self.class_name = names.get(self.cls, str(self.cls))

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """(n, 3) array: x, y (box centre, pixels), confidence."""
        r = self.model(frame, classes=[self.cls], conf=self.conf, imgsz=self.imgsz,
                       device=self.device, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return np.zeros((0, 3), np.float32)
        b = r.boxes.xyxy.cpu().numpy()
        return np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, r.boxes.conf.cpu().numpy()]


@dataclass
class TrackConfig:
    max_gap: int = 4            # frames a track may miss
    gate_new: float = 45.0      # px: max jump from a track's first point to its second
    gate: float = 14.0          # px: base distance from the predicted position
    gate_speed: float = 0.6     # extra gate per px/frame of speed
    min_points: int = 6
    min_rise: float = 12.0      # px the ball must move up the screen (yorkers move little)
    min_path: float = 25.0      # px total movement (rules out static things, e.g. logos)
    max_flight_s: float = 1.4   # release to batter: ~0.4-0.6 s pace, up to ~1 s slow spin
    min_speed: float = 0.03     # median speed in frame widths per second: only rules out
                                # (nearly) static things; real balls measured 0.08-0.39
    corridor_x: float = 4.0     # m: keep candidates within this of the pitch centre line
    corridor_y: tuple = (-14.0, 28.0)


def in_corridor(cands: np.ndarray, H: np.ndarray | None, cfg: TrackConfig) -> np.ndarray:
    """Keep candidates whose ground projection is near the pitch. (A ball in the air
    projects a bit further along the pitch than it is, hence the loose limits.)"""
    if H is None or len(cands) == 0:
        return cands
    m = to_pitch(H, cands[:, :2])
    keep = (np.abs(m[:, 0]) <= cfg.corridor_x) & (m[:, 1] >= cfg.corridor_y[0]) & (m[:, 1] <= cfg.corridor_y[1])
    return cands[keep]


def _drop_strays(p: np.ndarray, tol: float = 10.0) -> np.ndarray:
    """Remove false detections attached at the START or END of a track: an end
    point is dropped if it is far from where the next two points say it should
    be. (Points in the middle are kept: the bounce is a real change of direction.)"""
    def bad(e, n1, n2):
        f1, f2 = n1[0], n2[0]
        w = (e[0] - f1) / (f2 - f1) if f2 != f1 else 0.0
        pred = n1[1:3] + w * (n2[1:3] - n1[1:3])
        return np.hypot(*(e[1:3] - pred)) > tol * max(1.0, abs(e[0] - f1) / 2)
    for _ in range(3):
        if len(p) >= 5 and bad(p[0], p[1], p[2]):
            p = p[1:]
        elif len(p) >= 5 and bad(p[-1], p[-2], p[-3]):
            p = p[:-1]
        else:
            break
    return p


def track_ball(cands_by_frame: list[np.ndarray], cfg: TrackConfig = TrackConfig(),
               fps: float | None = None, frame_width: int | None = None) -> pd.DataFrame:
    """Link per-frame candidates into tracks; return the best ball track as a
    DataFrame (frame, x, y, conf), or an empty one. With fps and frame_width given,
    tracks that last too long or move too slowly to be a bowled ball are rejected
    (e.g. a static object detected in every frame)."""
    tracks: list[dict] = []
    for i, cands in enumerate(cands_by_frame):
        cands = list(map(tuple, cands))
        live = [t for t in tracks if i - t["pts"][-1][0] <= cfg.max_gap]
        # predictions
        pairs = []
        for ti, t in enumerate(live):
            fi, x, y, _ = t["pts"][-1]
            dt = i - fi
            if len(t["pts"]) == 1:
                px, py, g = x, y, cfg.gate_new * min(dt, 2)
            else:
                px, py = x + t["vx"] * dt, y + t["vy"] * dt
                g = (cfg.gate + cfg.gate_speed * np.hypot(t["vx"], t["vy"])) * dt ** 0.5
            for ci, (cx, cy, cc) in enumerate(cands):
                d = np.hypot(cx - px, cy - py)
                if d <= g:
                    pairs.append((d, ti, ci))
        used_t, used_c = set(), set()
        for d, ti, ci in sorted(pairs):
            if ti in used_t or ci in used_c:
                continue
            t = live[ti]
            fi, x, y, _ = t["pts"][-1]
            cx, cy, cc = cands[ci]
            vx, vy = (cx - x) / (i - fi), (cy - y) / (i - fi)
            if len(t["pts"]) > 1:            # smooth the velocity
                vx, vy = 0.6 * vx + 0.4 * t["vx"], 0.6 * vy + 0.4 * t["vy"]
            t["vx"], t["vy"] = vx, vy
            t["pts"].append((i, cx, cy, cc))
            used_t.add(ti)
            used_c.add(ci)
        for ci, (cx, cy, cc) in enumerate(cands):
            if ci not in used_c:
                tracks.append({"pts": [(i, cx, cy, cc)], "vx": 0.0, "vy": 0.0})

    # join pieces: the bounce changes the ball's direction suddenly, which can split
    # one ball path into two tracks (end of one ~ start of the next)
    pieces = sorted([np.array(t["pts"]) for t in tracks if len(t["pts"]) >= 3], key=lambda p: p[0, 0])
    merged: list[np.ndarray] = []
    used = [False] * len(pieces)
    for i, a in enumerate(pieces):
        if used[i]:
            continue
        cur = a
        while True:
            nxt = None
            for j in range(len(pieces)):
                if used[j] or j == i or pieces[j] is cur:
                    continue
                b = pieces[j]
                gap = b[0, 0] - cur[-1, 0]
                if 0 < gap <= cfg.max_gap + 2 and np.hypot(*(b[0, 1:3] - cur[-1, 1:3])) <= cfg.gate_new \
                        and b[0, 2] <= cur[-1, 2] + 5:            # keeps moving up the screen
                    if nxt is None or b[0, 0] < pieces[nxt][0, 0]:
                        nxt = j
            if nxt is None:
                break
            used[nxt] = True
            cur = np.vstack([cur, pieces[nxt]])
        used[i] = True
        merged.append(cur)

    best, best_score = None, 0.0
    for p in merged:
        if len(p) < cfg.min_points:
            continue
        p = _drop_strays(p)
        if len(p) < cfg.min_points:
            continue
        # largest upward movement along the track (towards the batter); robust to a
        # yorker's path dipping down the screen again just before it bounces
        rise = float((np.maximum.accumulate(p[:, 2]) - p[:, 2]).max())
        path = float(np.hypot(np.diff(p[:, 1]), np.diff(p[:, 2])).sum())
        if rise < cfg.min_rise or path < cfg.min_path:
            continue
        if fps and frame_width:
            dur = (p[-1, 0] - p[0, 0]) / fps
            step = np.hypot(np.diff(p[:, 1]), np.diff(p[:, 2])) / np.maximum(np.diff(p[:, 0]), 1)
            speed = float(np.median(step)) * fps / frame_width
            if dur > cfg.max_flight_s or speed < cfg.min_speed:
                continue
        score = len(p) * p[:, 3].mean()
        if score > best_score:
            best, best_score = p, score
    if best is None:
        return pd.DataFrame(columns=["frame", "x", "y", "conf"])
    return pd.DataFrame(best, columns=["frame", "x", "y", "conf"]).astype({"frame": int})


def _hinge(f, v, k):
    """Continuous two-piece quadratic fit of v(f) with a slope break at k."""
    r = np.maximum(0.0, f - k)
    A = np.c_[np.ones_like(f), f, f * f, r, r * r]
    coef, *_ = np.linalg.lstsq(A, v, rcond=None)
    return coef, float(((A @ coef - v) ** 2).sum())


def find_bounce(track: pd.DataFrame, min_side: int = 3, min_bend: float = 0.6,
                fps: float | None = None, frame_h: int | None = None, min_bend_rel: float = 0.5):
    """Find the bounce as the point where the ball's image path bends.

    Before the bounce the ball comes down, after it goes up again, so its vertical
    image speed jumps at the bounce. Each side is fitted with a curve (quadratic: the
    path is curved by perspective and gravity) and the two curves meet at the
    breakpoint; the breakpoint with the smallest error wins. The second slope must be
    clearly more negative (moving up the screen faster): by at least `min_bend` px per
    frame, and with fps and frame height given, by at least `min_bend_rel` frame
    heights per second (a real bounce changes the ball's on-screen speed a lot;
    simulated deliveries at real broadcast scale: ~1.5). Returns
    dict(frame, x, y, slope_before, slope_after, rmse) or None."""
    if fps and frame_h:
        min_bend = max(min_bend, min_bend_rel * frame_h / fps)
    if len(track) < 2 * min_side + 1:
        return None
    f = track["frame"].to_numpy(float)
    y = track["y"].to_numpy(float)
    x = track["x"].to_numpy(float)
    f0 = f[0]
    f = f - f0                                        # better conditioned
    best = None
    for k in np.linspace(f[min_side - 1], f[-min_side], 300):
        coef, sse = _hinge(f, y, k)
        if best is None or sse < best[0]:
            best = (sse, k, coef)
    sse, k, (b0, b1, b2, c1, c2) = best
    s1 = b1 + 2 * b2 * k                              # slope just before the bounce
    s2 = s1 + c1                                      # slope just after
    if not (s2 < s1 - min_bend):
        return None
    yb = b0 + b1 * k + b2 * k * k
    cx, _ = _hinge(f, x, k)
    xb = cx[0] + cx[1] * k + cx[2] * k * k
    return {"frame": float(k + f0), "x": float(xb), "y": float(yb), "slope_before": float(s1),
            "slope_after": float(s2), "rmse": float(np.sqrt(sse / len(f)))}


# ---------------------------------------------------------------- line & length
LENGTH_BANDS = [(0, 2, "yorker"), (2, 6, "full"), (6, 8, "good"), (8, 10, "back of a length"),
                (10, 99, "short")]


def length_from_stumps(y_m: float) -> float:
    """Metres from the batter's stumps (far end, y = +10.06) to the bounce."""
    return STUMPS_HALF - y_m


def length_band(length_m: float) -> str:
    if length_m < 0:
        return "full toss / beyond stumps"
    for lo, hi, name in LENGTH_BANDS:
        if lo <= length_m < hi:
            return name
    return "short"


def line_band(x_m: float) -> str:
    """Line relative to the middle stump, as seen from the pitch camera (behind the
    bowler): 'left' / 'right' are image sides. Off/leg side depends on the batter's
    handedness; see off_leg()."""
    a = abs(x_m)
    side = "left" if x_m < 0 else "right"
    if a <= 0.15:
        return "at the stumps"
    if a <= 0.6:
        return f"just outside ({side})"
    return f"wide ({side})"


def off_leg(x_m: float, right_handed: bool, off_side_is_image_left_for_rhb: bool = True) -> str:
    """Off or leg side of the bounce. The default assumes that, from the camera behind
    the bowler, a right-handed batter's off side is on the left of the image; check it
    once on a delivery you know and flip the flag if needed."""
    left = x_m < 0
    off_left = off_side_is_image_left_for_rhb if right_handed else not off_side_is_image_left_for_rhb
    return "off" if left == off_left else "leg"

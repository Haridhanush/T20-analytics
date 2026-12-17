"""Pitch homography: image pixels <-> metres on the pitch.

Pitch coordinates (metres), origin at the centre of the pitch:
  x across the pitch (negative = left side of the image in the pitch camera),
  y along the pitch, positive towards the far (batting) end.

Calibration: once per camera end, mark 4 points in one pitch-camera frame:
the corners where each popping crease meets the return creases, i.e. the end of
each short white return-crease line nearest the middle of the pitch:
    far-left, far-right, near-right, near-left
Every delivery from that end is then lined up with the calibration frame by
feature matching (ORB + RANSAC), which absorbs small zoom / pan changes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Laws of Cricket dimensions (metres)
STUMPS_HALF = 20.12 / 2          # bowling creases (stump lines) at y = +-10.06
POPPING_HALF = STUMPS_HALF - 1.22  # popping creases at y = +-8.84
RETURN_X = 1.32                  # return creases at x = +-1.32
PITCH_HALF_W = 3.05 / 2          # pitch edges at x = +-1.525

CALIB_POINTS_M = np.float32([
    [-RETURN_X, POPPING_HALF],   # far-left
    [RETURN_X, POPPING_HALF],    # far-right
    [RETURN_X, -POPPING_HALF],   # near-right
    [-RETURN_X, -POPPING_HALF],  # near-left
])
POINT_NAMES = ["far-left", "far-right", "near-right", "near-left"]


def homography_from_points(img_pts) -> np.ndarray:
    """3x3 matrix mapping image pixels -> pitch metres."""
    H, _ = cv2.findHomography(np.float32(img_pts), CALIB_POINTS_M)
    return H


def to_pitch(H: np.ndarray, pts) -> np.ndarray:
    pts = np.float32(pts).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def to_image(H: np.ndarray, pts_m) -> np.ndarray:
    return to_pitch(np.linalg.inv(H), pts_m)


def _poly(H, pts_m):
    return to_image(H, pts_m).round().astype(np.int32)


def draw_pitch_overlay(frame: np.ndarray, H: np.ndarray, color=(0, 0, 255)) -> np.ndarray:
    """Draw the true pitch markings, projected into the frame, to check calibration."""
    out = frame.copy()
    w, s, p, r = PITCH_HALF_W, STUMPS_HALF, POPPING_HALF, RETURN_X
    cv2.polylines(out, [_poly(H, [[-w, -s], [w, -s], [w, s], [-w, s]])], True, color, 1, cv2.LINE_AA)
    for y in (-p, p):                                   # popping creases
        cv2.polylines(out, [_poly(H, [[-1.83, y], [1.83, y]])], False, (0, 255, 255), 1, cv2.LINE_AA)
    for y in (-s, s):                                   # bowling creases
        cv2.polylines(out, [_poly(H, [[-1.32, y], [1.32, y]])], False, (255, 255, 0), 1, cv2.LINE_AA)
    for x in (-r, r):                                   # return creases
        cv2.polylines(out, [_poly(H, [[x, p], [x, s + 1.22]])], False, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.polylines(out, [_poly(H, [[x, -p], [x, -s - 1.22]])], False, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def birdseye(frame: np.ndarray, H: np.ndarray, px_per_m: float = 25.0,
             width_m: float = 8.0, length_m: float = 26.0) -> np.ndarray:
    """Top-down view of the pitch area (far end at the top) with the true markings."""
    W, L = int(width_m * px_per_m), int(length_m * px_per_m)
    M = np.float64([[px_per_m, 0, W / 2], [0, -px_per_m, L / 2], [0, 0, 1]])
    top = cv2.warpPerspective(frame, M @ H, (W, L))
    def px(x, y):
        return int(W / 2 + x * px_per_m), int(L / 2 - y * px_per_m)
    for y in (-POPPING_HALF, POPPING_HALF):
        cv2.line(top, px(-1.83, y), px(1.83, y), (0, 255, 255), 1)
    for y in (-STUMPS_HALF, STUMPS_HALF):
        cv2.line(top, px(-0.2, y), px(0.2, y), (255, 255, 0), 2)
    cv2.rectangle(top, px(-PITCH_HALF_W, STUMPS_HALF), px(PITCH_HALF_W, -STUMPS_HALF), (0, 0, 255), 1)
    return top


def edge_alignment(frame: np.ndarray, H: np.ndarray) -> float:
    """How well the projected pitch edges sit on real edges in the image: mean
    brightness gradient along the projected long edges of the pitch, divided by
    the mean along parallel lines 0.6 m to either side. ~1 = no alignment."""
    h, w = frame.shape[:2]
    g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    ys = np.linspace(-7.5, 7.5, 60)

    def along(x):
        pts = to_image(H, np.c_[np.full_like(ys, x), ys])
        ok = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h * 0.84)
        if ok.sum() < 10:
            return np.nan
        p = pts[ok].astype(int)
        return float(mag[p[:, 1], p[:, 0]].mean())

    on = np.nanmean([along(-PITCH_HALF_W), along(PITCH_HALF_W)])
    off = np.nanmean([along(-PITCH_HALF_W - 0.6), along(-PITCH_HALF_W + 0.6),
                      along(PITCH_HALF_W - 0.6), along(PITCH_HALF_W + 0.6)])
    return float(on / off) if off and np.isfinite(on) and np.isfinite(off) else np.nan


def plausible(frame: np.ndarray, H: np.ndarray, min_contrast: float = 6.0) -> tuple[bool, str]:
    """Reject homographies that cannot be the pitch camera:
    geometry (pitch roughly in frame, sensible size, far end narrower than near end)
    and appearance (the projected pitch must be lighter than the grass beside it)."""
    h, w = frame.shape[:2]
    q = to_image(H, [[-PITCH_HALF_W, STUMPS_HALF], [PITCH_HALF_W, STUMPS_HALF],
                     [PITCH_HALF_W, -STUMPS_HALF], [-PITCH_HALF_W, -STUMPS_HALF]])
    if not np.isfinite(q).all():
        return False, "degenerate"
    if (q[:, 0] < -0.3 * w).any() or (q[:, 0] > 1.3 * w).any() or (q[:, 1] < -0.5 * h).any() \
            or (q[:, 1] > 1.6 * h).any():
        return False, "pitch far outside the frame"
    far_w, near_w = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])
    if not (0.03 * w < near_w < 0.9 * w) or not (0.3 < far_w / max(near_w, 1e-6) < 1.15):
        return False, "implausible pitch size / perspective"
    if not cv2.isContourConvex(q.astype(np.float32).reshape(-1, 1, 2)):
        return False, "not convex"
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2].astype(np.float32)
    def mean_in(poly_m):
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [_poly(H, poly_m)], 255)
        m[int(h * 0.84):] = 0                                    # not the score bar
        return float(v[m > 0].mean()) if (m > 0).sum() > 30 else np.nan
    inside = mean_in([[-1.0, 6], [1.0, 6], [1.0, -6], [-1.0, -6]])
    beside = np.nanmean([mean_in([[-3.2, 6], [-2.2, 6], [-2.2, -6], [-3.2, -6]]),
                         mean_in([[2.2, 6], [3.2, 6], [3.2, -6], [2.2, -6]])])
    if not np.isfinite(inside) or not np.isfinite(beside) or inside - beside < min_contrast:
        return False, f"no pitch strip where expected (contrast {inside - beside:.1f})"
    return True, "ok"


# ------------------------------------------------------------- alignment
_ORB = None


def _features(gray, mask):
    global _ORB
    if _ORB is None:
        _ORB = cv2.ORB_create(nfeatures=3000, fastThreshold=10)
    return _ORB.detectAndCompute(gray, mask)


def _mask(shape, boxes=None, rows=(0.12, 0.84), logo_w=0.16, logo_h=0.25, pad=10):
    """Where to look for features: the picture, without the parts that do not move
    with the camera: the score bar, the corner logos, and people (they move between
    frames)."""
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    m[int(h * rows[0]):int(h * rows[1]), :] = 255
    m[:int(h * logo_h), :int(w * logo_w)] = 0
    m[:int(h * logo_h), int(w * (1 - logo_w)):] = 0
    if boxes is not None:
        for b in boxes:
            x0, y0, x1, y1 = (int(v) for v in b[:4])
            m[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad] = 0
    return m


def align(frame: np.ndarray, ref: np.ndarray, frame_boxes=None, ref_boxes=None,
          model: str = "similarity") -> tuple[np.ndarray | None, int]:
    """Transform mapping `frame` pixels onto `ref` pixels, and the inlier count.

    model="similarity" (default): zoom + shift + small rotation, which is how the
    pitch camera moves between deliveries from the same end. It cannot twist the
    picture, so noisy matches give a slightly-off result instead of a wild one.
    model="homography": full perspective (8 degrees of freedom)."""
    g1 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    sx, sy = g2.shape[1] / g1.shape[1], g2.shape[0] / g1.shape[0]
    if g1.shape != g2.shape:
        g1 = cv2.resize(g1, (g2.shape[1], g2.shape[0]))
        if frame_boxes is not None and len(frame_boxes):
            frame_boxes = np.asarray(frame_boxes, np.float32)[:, :4] * np.float32([sx, sy, sx, sy])
    k1, d1 = _features(g1, _mask(g1.shape, frame_boxes))
    k2, d2 = _features(g2, _mask(g2.shape, ref_boxes))
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return None, 0
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.8 * n.distance]
    if len(good) < 12:
        return None, len(good)
    src = np.float32([k1[m.queryIdx].pt for m in good])
    dst = np.float32([k2[m.trainIdx].pt for m in good])
    if model == "similarity":
        A, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                             ransacReprojThreshold=3.0, maxIters=5000,
                                             confidence=0.995)
        if A is None:
            return None, 0
        Hfr = np.vstack([A, [0, 0, 1]])
    else:
        Hfr, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        if Hfr is None:
            return None, 0
    if (sx, sy) != (1.0, 1.0):                    # account for the resize above
        Hfr = Hfr @ np.diag([sx, sy, 1.0])
    return Hfr, int(inl.sum())


@dataclass
class EndCalibration:
    name: str
    image: str            # path to the calibration frame
    points: list          # 4 image points (far-left, far-right, near-right, near-left)
    over: int | None = None   # over (0-based) the calibration frame comes from

    def __post_init__(self):
        self.ref = cv2.imread(self.image)
        if self.ref is None:
            raise FileNotFoundError(self.image)
        self.H = homography_from_points(self.points)
        self.ref_boxes = None          # people in the calibration frame (filled lazily)


class PitchCalibration:
    """One calibration per camera end. The pitch camera switches ends every over,
    so when the over is known, a delivery uses the end calibrated on an over of
    the same parity (even/odd); otherwise the end with the best feature match."""

    def __init__(self, ends: list[EndCalibration], min_inliers: int = 25):
        self.ends, self.min_inliers = ends, min_inliers

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        return cls([EndCalibration(**e) for e in d["ends"]], d.get("min_inliers", 25))

    def save(self, path):
        Path(path).write_text(json.dumps({"min_inliers": self.min_inliers, "ends": [
            {"name": e.name, "image": e.image, "over": e.over,
             "points": [list(map(float, p)) for p in e.points]}
            for e in self.ends]}, indent=2))

    def ends_for_over(self, over: int | None):
        if over is None:
            return self.ends
        same = [e for e in self.ends if e.over is not None and e.over % 2 == over % 2]
        return same or [e for e in self.ends if e.over is None] or self.ends

    def estimate(self, frame: np.ndarray, over: int | None = None, boxes=None,
                 detector=None, model: str = "similarity"):
        """Returns (H image->pitch metres, end name, inliers, reason); H is None when
        no calibration lines up plausibly with this frame."""
        best, reason = (None, None, 0), "no match"
        candidates = self.ends_for_over(over)
        other_end = over is not None and not any(
            e.over is not None and e.over % 2 == over % 2 for e in self.ends)
        for e in candidates:
            if detector is not None and e.ref_boxes is None:
                e.ref_boxes = detector.detect(e.ref)
            Hfr, n = align(frame, e.ref, boxes, e.ref_boxes, model)
            if Hfr is None or n < self.min_inliers or n <= best[2]:
                continue
            H = e.H @ Hfr
            ok, why = plausible(frame, H)
            if ok:
                best, reason = (H, e.name, n), "ok (other end not calibrated: check)" if other_end else "ok"
            elif best[0] is None:
                reason = why
        return (*best, reason)
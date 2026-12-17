"""Camera-view classification for broadcast cricket.

Classes:
  main      - the main pitch camera (from behind the bowler, or the batter's end),
              the view every delivery is shown in
  field     - wide / tracking shots of the outfield (following the ball, fielders)
  closeup   - close-ups of players, umpires, celebrations
  crowd     - crowd and stands
  graphics  - full-screen graphics, scorecards, adverts
  other     - anything else (studio, aerial, transitions)

Two ways to classify:
  1. heuristic_main_score(): no training needed. Scores how much a frame looks like
     the main pitch view (green field with a light-brown pitch strip down the
     middle). Used to bootstrap labelling and as a fallback.
  2. ViewClassifier: gradient boosting on hand-crafted colour/edge/layout features,
     trained on a few hundred labelled frames from your own broadcasts. No GPU
     and no pretrained network needed; broadcast views differ strongly in colour
     and layout, so this works well once trained on the target broadcaster.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

VIEW_CLASSES = ["main", "field", "closeup", "crowd", "graphics", "other"]
FEAT_SIZE = (160, 90)  # w, h


def _masks(hsv: np.ndarray):
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (h >= 30) & (h <= 90) & (s >= 50) & (v >= 40)
    # pitch: dry beige / light brown, fairly low saturation, bright
    pitch = (h >= 8) & (h <= 30) & (s >= 25) & (s <= 150) & (v >= 110)
    skin = (h <= 20) & (s >= 40) & (s <= 170) & (v >= 80)
    low_sat = s < 30
    return green, pitch, skin, low_sat


def heuristic_main_score(frame: np.ndarray) -> float:
    """0..1: how much the frame looks like the main pitch camera."""
    small = cv2.resize(frame, FEAT_SIZE, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    green, pitch, _, _ = _masks(hsv)
    w, h = FEAT_SIZE
    rows = slice(int(h * 0.25), int(h * 0.75))          # pitch is narrow here (perspective)
    centre_pitch = pitch[rows, int(w * 0.42):int(w * 0.58)].mean()
    # just outside the strip it must be grass, not more 'pitch colour' (a face or a
    # shirt in a close-up is much wider than the pitch strip)
    beside = np.concatenate([pitch[rows, int(w * 0.25):int(w * 0.36)],
                             pitch[rows, int(w * 0.64):int(w * 0.75)]], axis=1).mean()
    beside_green = np.concatenate([green[rows, int(w * 0.20):int(w * 0.36)],
                                   green[rows, int(w * 0.64):int(w * 0.80)]], axis=1).mean()
    overall_green = green.mean()
    strip = max(0.0, centre_pitch - 2 * beside)
    score = (min(1.0, strip / 0.35) * 0.5
             + min(1.0, beside_green / 0.6) * 0.35
             + min(1.0, overall_green / 0.5) * 0.15)
    if overall_green < 0.15:
        score *= 0.3
    return float(score)


def frame_features(frame: np.ndarray) -> np.ndarray:
    """Fixed-length feature vector: per-cell colour-class fractions, brightness,
    saturation and edge density on a 3x3 grid, plus global hue histogram,
    the main-view heuristic and a text/graphics cue."""
    small = cv2.resize(frame, FEAT_SIZE, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 160) > 0
    green, pitch, skin, low_sat = _masks(hsv)
    H, W = gray.shape
    feats = []
    for gy in range(3):
        for gx in range(3):
            ys = slice(gy * H // 3, (gy + 1) * H // 3)
            xs = slice(gx * W // 3, (gx + 1) * W // 3)
            feats += [green[ys, xs].mean(), pitch[ys, xs].mean(), skin[ys, xs].mean(),
                      low_sat[ys, xs].mean(), hsv[ys, xs, 1].mean() / 255,
                      hsv[ys, xs, 2].mean() / 255, hsv[ys, xs, 2].std() / 255,
                      edges[ys, xs].mean()]
    # global hue histogram weighted by saturation
    hh = np.histogram(hsv[..., 0], bins=12, range=(0, 180), weights=hsv[..., 1] / 255)[0]
    hh = hh / (hh.sum() + 1e-6)
    # colour entropy (crowds are colourful and busy)
    q = (hsv[..., 0] // 15).astype(int) * 4 + (hsv[..., 2] // 64).astype(int)
    p = np.bincount(q.ravel(), minlength=48) / q.size
    entropy = -(p[p > 0] * np.log2(p[p > 0])).sum() / np.log2(48)
    # strong horizontal/vertical straight edges are typical of graphics
    gx_ = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0)).mean() / 255
    gy_ = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1)).mean() / 255
    feats += list(hh) + [entropy, edges.mean(), gx_, gy_, heuristic_main_score(frame)]
    return np.asarray(feats, dtype=np.float32)


class ViewClassifier:
    def __init__(self):
        self.model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                                    random_state=0)
        self.classes_: list[str] = []

    def fit(self, X: np.ndarray, y: list[str]):
        self.model.fit(X, y)
        self.classes_ = list(self.model.classes_)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "classes": self.classes_}, path)

    @classmethod
    def load(cls, path):
        obj = cls()
        d = joblib.load(path)
        obj.model, obj.classes_ = d["model"], d["classes"]
        return obj


def load_labelled_folder(folder: str | Path) -> tuple[np.ndarray, list[str], list[str]]:
    """Read frames from <folder>/<class_name>/*.jpg. Returns (X, y, paths)."""
    X, y, paths = [], [], []
    for cls_dir in sorted(Path(folder).iterdir()):
        if not cls_dir.is_dir() or cls_dir.name.startswith("_"):
            continue
        for p in sorted(cls_dir.glob("*.jpg")) + sorted(cls_dir.glob("*.png")):
            img = cv2.imread(str(p))
            if img is None:
                continue
            X.append(frame_features(img))
            y.append(cls_dir.name)
            paths.append(str(p))
    return np.array(X), y, paths

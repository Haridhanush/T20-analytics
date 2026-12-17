"""Generate a crude synthetic 'broadcast' (or fixed-camera) cricket video with known
ground truth, to test the video pipeline without real footage. NOT real footage:
it only checks that cuts, views, replays and deliveries are handled correctly.

Usage:
    python scripts/make_synthetic_video.py --out data/video/syn_a.mp4 --balls 30 --seed 1
    python scripts/make_synthetic_video.py --out data/video/fixed.mp4 --mode fixed --balls 20
Writes <out> and <out>.segments.csv (start, end, view, replay, live_ball).
"""
import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np

W, H, FPS = 480, 270, 25


class Painter:
    def __init__(self, rng: random.Random):
        self.rng = rng
        # per-match look: grass hue/brightness, pitch colour
        self.grass = np.array([rng.randint(40, 70), rng.randint(110, 160), rng.randint(40, 70)])
        self.pitch = np.array([rng.randint(120, 160), rng.randint(170, 200), rng.randint(190, 220)])
        self.logo_col = (30, 30, 200)

    def noise(self, img, amt=6):
        n = np.random.randint(-amt, amt + 1, img.shape, dtype=np.int16)
        return np.clip(img.astype(np.int16) + n, 0, 255).astype(np.uint8)

    def score_bug(self, img):
        cv2.rectangle(img, (10, H - 28), (200, H - 8), (60, 20, 20), -1)
        cv2.putText(img, "LIO 112/3  14.3", (16, H - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        return img

    def main_view(self, t, dur, shake):
        img = np.zeros((H, W, 3), np.uint8)
        img[:] = self.grass
        img[: int(H * 0.18)] = (90, 90, 100)                         # stands at the top
        cx = W // 2 + int(shake * np.sin(t * 7))
        pts = np.array([[cx - 22, int(H * 0.22)], [cx + 22, int(H * 0.22)],
                        [cx + 55, H], [cx - 55, H]])
        cv2.fillPoly(img, [pts], self.pitch.tolist())
        for y in (int(H * 0.27), int(H * 0.88)):                     # creases
            cv2.line(img, (cx - 40, y), (cx + 40, y), (245, 245, 245), 1)
        cv2.rectangle(img, (cx - 4, int(H * 0.22)), (cx + 4, int(H * 0.27)), (230, 230, 230), -1)
        # bowler runs in during the first ~40 % of the shot, then batter + ball
        f = t / dur
        by = int(H * (1.05 - 0.75 * min(1, f / 0.4)))
        cv2.ellipse(img, (cx + 20, by), (9, 22), 0, 0, 360, (40, 40, 160), -1)
        cv2.ellipse(img, (cx - 6, int(H * 0.25)), (5, 13), 0, 0, 360, (200, 200, 200), -1)
        if 0.4 < f < 0.7:
            yb = int(H * (0.85 - 0.6 * (f - 0.4) / 0.3))
            cv2.circle(img, (cx + 2, yb), 2, (40, 40, 220), -1)
        return self.score_bug(self.noise(img))

    def field_view(self, t, dur, seed):
        rng = np.random.default_rng(seed)
        img = np.zeros((H, W, 3), np.uint8)
        img[:] = self.grass * 0.95
        off = int(t * 40) % 40                                         # mowing stripes + pan
        for x in range(-40, W, 40):
            cv2.rectangle(img, (x + off, 0), (x + off + 20, H), (self.grass * 1.1).clip(0, 255).tolist(), -1)
        img[: int(H * 0.12)] = (110, 100, 90)
        cv2.line(img, (0, int(H * 0.2)), (W, int(H * 0.25)), (240, 240, 240), 2)   # rope
        px = int(W * (0.2 + 0.6 * t / dur))
        cv2.ellipse(img, (px, int(H * 0.6) + int(rng.integers(-5, 5))), (8, 20), 0, 0, 360,
                    (40, 40, 160), -1)
        return self.score_bug(self.noise(img))

    def closeup(self, t, seed):
        rng = np.random.default_rng(seed)
        img = np.zeros((H, W, 3), np.uint8)
        img[:] = (int(rng.integers(60, 140)), int(rng.integers(80, 150)), int(rng.integers(60, 120)))
        img = cv2.GaussianBlur(img, (31, 31), 0)
        cx = W // 2 + int(rng.integers(-60, 60)) + int(5 * np.sin(t * 3))
        cv2.rectangle(img, (cx - 110, int(H * 0.62)), (cx + 110, H), (150, 60, 30), -1)   # shirt
        cv2.ellipse(img, (cx, int(H * 0.42)), (62, 80), 0, 0, 360, (120, 160, 205), -1)    # face
        cv2.ellipse(img, (cx, int(H * 0.25)), (66, 30), 0, 180, 360, (140, 50, 20), -1)    # helmet
        return self.noise(img)

    def crowd(self, t, seed):
        rng = np.random.default_rng(seed + int(t * 5))
        small = rng.integers(0, 255, (H // 9, W // 9, 3), dtype=np.uint8)
        img = cv2.resize(small, (W, H), interpolation=cv2.INTER_NEAREST)
        return self.noise(img, 10)

    def graphics(self, seed):
        img = np.zeros((H, W, 3), np.uint8)
        for y in range(H):
            img[y] = (110 - y // 4, 40, 20)
        for i in range(5):
            y = 50 + i * 38
            cv2.rectangle(img, (60, y), (W - 60, y + 26), (200, 120, 40), -1)
            cv2.putText(img, f"PLAYER {i + 1}    {(seed * 7 + i * 13) % 90}  ({(seed + i) % 50})",
                        (70, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    def logo(self, t, base):
        img = base.copy() if base is not None else np.zeros((H, W, 3), np.uint8)
        r = int(20 + 120 * min(1, t / 0.3))
        cv2.circle(img, (W // 2, H // 2), r, self.logo_col, -1)
        cv2.circle(img, (W // 2, H // 2), int(r * 0.7), (0, 200, 250), -1)
        cv2.putText(img, "R", (W // 2 - 14, H // 2 + 14), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                    (255, 255, 255), 3, cv2.LINE_AA)
        return img


def logo_image(path):
    """The replay logo as it appears at full size (what a user would crop)."""
    p = Painter(random.Random(0))
    full = p.logo(1.0, np.zeros((H, W, 3), np.uint8))
    crop = full[H // 2 - 60: H // 2 + 60, W // 2 - 60: W // 2 + 60]
    cv2.imwrite(path, crop)


def broadcast(out, balls, seed):
    rng = random.Random(seed)
    np.random.seed(seed)
    p = Painter(rng)
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    segs, t0 = [], 0.0

    def emit(view, dur, live=False, replay=False, **kw):
        nonlocal t0
        n = int(dur * FPS)
        s = rng.randint(0, 10_000)
        shake = rng.uniform(0, 4)
        for i in range(n):
            t = i / FPS
            if view == "main":
                fr = p.main_view(t * (0.5 if replay else 1.0), dur * (0.5 if replay else 1.0), shake)
            elif view == "field":
                fr = p.field_view(t, dur, s)
            elif view == "closeup":
                fr = p.closeup(t, s)
            elif view == "crowd":
                fr = p.crowd(t, s)
            elif view == "graphics":
                fr = p.graphics(s)
            else:
                fr = p.logo(t, kw.get("base"))
            vw.write(fr)
        segs.append([round(t0, 2), round(t0 + n / FPS, 2), view, int(replay), int(live)])
        t0 += n / FPS

    for b in range(balls):
        if b and b % 6 == 0:                                   # end of over
            emit("graphics", rng.uniform(4, 8))
            emit("crowd", rng.uniform(2, 4))
        emit("closeup", rng.uniform(1.5, 4))                   # bowler at top of mark
        emit("main", rng.uniform(5, 9), live=True)             # THE DELIVERY
        if rng.random() < 0.6:
            emit("field", rng.uniform(2, 6))
        if rng.random() < 0.3:
            emit("crowd", rng.uniform(1.5, 3))
        emit("closeup", rng.uniform(1.5, 4))
        if rng.random() < 0.4:                                 # replay of the ball
            emit("logo", 0.6)
            emit("main", rng.uniform(4, 7), replay=True)
            emit("logo", 0.6)
        if rng.random() < 0.15:                                # replay WITHOUT logo (hard case)
            emit("main", rng.uniform(3, 5), replay=True)
            emit("closeup", rng.uniform(1.5, 3))
        # bowler walking back to the mark: real broadcasts average ~35-45 s per ball
        emit(rng.choice(["closeup", "field", "crowd"]), rng.uniform(6, 14))
    vw.release()
    return segs


def fixed(out, balls, seed):
    """One static camera behind the bowler: a run-up + shot every ~30-45 s, small
    fielder movements in between."""
    rng = random.Random(seed)
    np.random.seed(seed)
    p = Painter(rng)
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    segs, t0 = [], 0.0
    for b in range(balls):
        gap = rng.uniform(25, 40)
        n = int(gap * FPS)
        for i in range(n):
            fr = p.main_view(0.0, 1.0, 0)                      # idle: bowler at the bottom
            if rng.random() < 0.02:                            # occasional fielder movement
                cv2.circle(fr, (rng.randint(0, W), rng.randint(60, H)), 6, (40, 40, 160), -1)
            vw.write(fr)
        t0 += n / FPS
        dur = rng.uniform(5, 7)
        m = int(dur * FPS)
        for i in range(m):
            vw.write(p.main_view(i / FPS, dur, 0))
        segs.append([round(t0, 2), round(t0 + m / FPS, 2), "main", 0, 1])
        t0 += m / FPS
    vw.release()
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["broadcast", "fixed"], default="broadcast")
    ap.add_argument("--balls", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--logo-out", help="also save a crop of the replay logo here")
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    segs = (broadcast if args.mode == "broadcast" else fixed)(args.out, args.balls, args.seed)
    with open(args.out + ".segments.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start", "end", "view", "replay", "live_ball"])
        w.writerows(segs)
    if args.logo_out:
        logo_image(args.logo_out)
    print(f"wrote {args.out} ({segs[-1][1] / 60:.1f} min, {sum(s[4] for s in segs)} live balls)")


if __name__ == "__main__":
    main()

"""Save one key frame per delivery (the pitch camera just after the shot starts),
plus zoomed, gridded crops of one frame to read the crease corner coordinates.

Usage:
    python scripts/key_frames.py --video test_5overs.mp4 \
        --deliveries reports/test_5overs/score/deliveries.csv --grid 5
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import pandas as pd  # noqa: E402


def grab(video, t):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    cap.release()
    return f if ok else None


def grid_crop(img, x0, x1, y0, y1, scale=3):
    """Zoomed crop with grid lines every 10 px (labelled every 50) in frame coordinates."""
    c = cv2.resize(img[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    for x in range(x0 - x0 % 10 + 10, x1, 10):
        major = x % 50 == 0
        cv2.line(c, ((x - x0) * scale, 0), ((x - x0) * scale, c.shape[0]),
                 (0, 0, 255) if major else (0, 220, 255), 1)
        if major:
            cv2.putText(c, str(x), ((x - x0) * scale + 3, 14), 0, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
    for y in range(y0 - y0 % 10 + 10, y1, 10):
        major = y % 50 == 0
        cv2.line(c, (0, (y - y0) * scale), (c.shape[1], (y - y0) * scale),
                 (0, 0, 255) if major else (0, 220, 255), 1)
        if major:
            cv2.putText(c, str(y), (3, (y - y0) * scale - 3), 0, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--deliveries", required=True)
    ap.add_argument("--offset", type=float, default=0.4, help="seconds after the delivery start")
    ap.add_argument("--grid", type=int, help="delivery_idx to make gridded crops of")
    ap.add_argument("--out", help="output folder (default: next to deliveries.csv)")
    args = ap.parse_args()

    d = pd.read_csv(args.deliveries)
    out = Path(args.out) if args.out else Path(args.deliveries).parent / "keyframes"
    out.mkdir(parents=True, exist_ok=True)
    def over_of(r):
        """0-based over of the ball: from Cricsheet if linked, else from the score bar
        ('3.2' -> over 3; '4.0' is the 6th ball of over 3)."""
        cs = getattr(r, "cs_ball", None)
        if isinstance(cs, (int, float)) and cs == cs:
            return int(cs)
        o, b = str(r.overs_after).split(".")
        return int(o) - 1 if int(b) == 0 else int(o)

    for r in d.itertuples():
        f = grab(args.video, r.start + args.offset)
        if f is not None:
            name = f"del_{r.delivery_idx:03d}_ov{over_of(r)}_{str(r.overs_after).replace('.', '-')}.jpg"
            cv2.imwrite(str(out / name), f)
    print(f"saved {len(d)} key frames to {out}/")

    if args.grid:
        r = d[d.delivery_idx == args.grid].iloc[0]
        f = grab(args.video, r.start + args.offset)
        h, w = f.shape[:2]
        x0, x1 = int(w * 0.25), int(w * 0.75)
        cv2.imwrite(str(out / f"grid_far_{args.grid:03d}.jpg"), grid_crop(f, x0, x1, int(h * 0.12), int(h * 0.45)))
        cv2.imwrite(str(out / f"grid_near_{args.grid:03d}.jpg"), grid_crop(f, x0, x1, int(h * 0.45), int(h * 0.84)))
        print(f"saved grid_far_{args.grid:03d}.jpg and grid_near_{args.grid:03d}.jpg: "
              "read the 4 crease corners from these (frame pixel coordinates)")


if __name__ == "__main__":
    main()

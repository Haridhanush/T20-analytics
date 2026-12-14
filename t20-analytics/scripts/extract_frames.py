"""Sample frames from match videos for labelling camera views.

Frames are pre-sorted with the no-training heuristic: likely main-view frames go to
<out>/main, the rest to <out>/_unsorted. Then create folders field/, closeup/,
crowd/, graphics/, other/ and move frames into the right one (and fix any wrong
ones in main/). A few hundred frames across 2-3 matches is enough to start.

Usage:
    python scripts/extract_frames.py --videos match1.mp4 match2.mp4 --every 3 --out labels/
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402

from t20analytics.video.frames import iter_frames  # noqa: E402
from t20analytics.video.views import VIEW_CLASSES, heuristic_main_score  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--every", type=float, default=3.0, help="seconds between saved frames")
    ap.add_argument("--out", default="labels")
    ap.add_argument("--width", type=int, default=480)
    args = ap.parse_args()

    out = Path(args.out)
    for c in VIEW_CLASSES:
        (out / c).mkdir(parents=True, exist_ok=True)
    (out / "_unsorted").mkdir(exist_ok=True)

    n = {"main": 0, "_unsorted": 0}
    for v in args.videos:
        stem = Path(v).stem
        for t, frame in iter_frames(v, sample_fps=1 / args.every, width=args.width):
            dest = "main" if heuristic_main_score(frame) >= 0.55 else "_unsorted"
            cv2.imwrite(str(out / dest / f"{stem}_{t:08.1f}.jpg"), frame)
            n[dest] += 1
    print(f"saved {n['main']} likely-main and {n['_unsorted']} other frames to {out}/")
    print("now sort _unsorted/ into: " + ", ".join(VIEW_CLASSES[1:]) + "  (and check main/)")


if __name__ == "__main__":
    main()

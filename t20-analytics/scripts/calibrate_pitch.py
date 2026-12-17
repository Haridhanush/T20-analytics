"""Create / update the pitch calibration from 4 marked points on one key frame.

Points, in this order: far-left, far-right, near-right, near-left = where each
popping crease meets a return crease (the end of each short white return-crease
line nearest the middle of the pitch).

Usage:
    python scripts/calibrate_pitch.py --image .../keyframes/del_005_2-0.jpg \
        --points 332,142 492,145 510,321 310,320 --end A \
        --calib reports/test_5overs/score/calibration.json
Writes <calib>, plus calib_<end>_overlay.jpg and calib_<end>_birdseye.jpg to check:
the projected red/yellow lines must sit on the real pitch edges and creases.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402

from t20analytics.video.homography import (EndCalibration, PitchCalibration,  # noqa: E402
                                           birdseye, draw_pitch_overlay)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--points", nargs=4, required=True, metavar="X,Y")
    ap.add_argument("--end", default="A", help="name for this camera end (A / B)")
    ap.add_argument("--calib", required=True, help="calibration JSON to create or update")
    ap.add_argument("--over", type=int, help="over of this frame (read from the key-frame name if omitted)")
    args = ap.parse_args()

    pts = [[float(v) for v in p.split(",")] for p in args.points]
    over = args.over
    if over is None:
        m = re.search(r"_ov(\d+)_", Path(args.image).name)
        over = int(m.group(1)) if m else None
    end = EndCalibration(args.end, str(Path(args.image).resolve()), pts, over)
    path = Path(args.calib)
    ends = []
    if path.exists():
        ends = [e for e in PitchCalibration.load(path).ends if e.name != args.end]
    cal = PitchCalibration(ends + [end])
    cal.save(path)

    out = path.parent
    ov = draw_pitch_overlay(end.ref, end.H)
    for p in pts:
        cv2.circle(ov, (int(p[0]), int(p[1])), 4, (255, 0, 255), 1)
    cv2.imwrite(str(out / f"calib_{args.end}_overlay.jpg"), ov)
    cv2.imwrite(str(out / f"calib_{args.end}_birdseye.jpg"), birdseye(end.ref, end.H))
    print(f"saved {path} (ends: {[(e.name, 'over ' + str(e.over)) for e in cal.ends]})")
    if over is None:
        print("note: over unknown - ends will be chosen by feature matching only")
    print(f"check {out}/calib_{args.end}_overlay.jpg and calib_{args.end}_birdseye.jpg")


if __name__ == "__main__":
    main()

"""Apply the pitch calibration to every delivery key frame: pitch overlay +
player positions in metres on the pitch.

Usage:
    python scripts/map_deliveries.py --keyframes reports/test_5overs/score/keyframes \
        --calib reports/test_5overs/score/calibration.json

Outputs in <keyframes>/../pitch/:
    overlay_sheet.jpg  every key frame with the projected pitch markings (check these)
    players.csv        one row per detected person: pixel foot point, x_m, y_m, zone
    positions.jpg      top-down plot of everyone's position at the delivery start
    mapping.csv        per delivery: which calibration end matched, inlier count
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from t20analytics.video.homography import (PITCH_HALF_W, POPPING_HALF, STUMPS_HALF,  # noqa: E402
                                           PitchCalibration, draw_pitch_overlay, edge_alignment,
                                           to_pitch)
from t20analytics.video.players import PersonDetector  # noqa: E402


def zone(x, y):
    if abs(x) <= 3 and 7 <= y <= 25:
        return "far_end"        # striker, wicket-keeper, slips
    if abs(x) <= 4 and -16 <= y <= -7:
        return "near_end"       # bowler, non-striker, umpire
    return "field"


def sheet(images, cols=5, w=300):
    tiles = [cv2.resize(i, (w, int(i.shape[0] * w / i.shape[1]))) for i in images]
    h = max(t.shape[0] for t in tiles)
    tiles += [np.full((h, w, 3), 255, np.uint8)] * (-len(tiles) % cols)
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def positions_plot(df, px=18):
    W, L = int(16 * px), int(36 * px)
    img = np.full((L, W, 3), (70, 140, 60), np.uint8)
    P = lambda x, y: (int(W / 2 + x * px), int(L / 2 - y * px))
    cv2.rectangle(img, P(-PITCH_HALF_W, STUMPS_HALF), P(PITCH_HALF_W, -STUMPS_HALF), (170, 200, 215), -1)
    for y in (-POPPING_HALF, POPPING_HALF):
        cv2.line(img, P(-1.83, y), P(1.83, y), (255, 255, 255), 1)
    colors = {"far_end": (230, 120, 40), "near_end": (40, 40, 220), "field": (40, 220, 240)}
    for r in df.itertuples():
        if abs(r.x_m) < 8 and abs(r.y_m) < 18:
            cv2.circle(img, P(r.x_m, r.y_m), 3, colors[r.zone], -1)
    cv2.putText(img, "far end (batting)", (6, 16), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, "near end (bowler)", (6, L - 8), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keyframes", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--yolo", default="yolo11n.pt")
    ap.add_argument("--model", choices=["similarity", "homography"], default="similarity",
                    help="how frames are lined up with the calibration frame")
    args = ap.parse_args()

    cal = PitchCalibration.load(args.calib)
    det = PersonDetector(args.yolo)
    out = Path(args.keyframes).parent / "pitch"
    out.mkdir(parents=True, exist_ok=True)
    rows, maps, overlays = [], [], []
    for p in sorted(Path(args.keyframes).glob("del_*.jpg")):
        frame = cv2.imread(str(p))
        idx = int(p.stem.split("_")[1])
        m = re.search(r"_ov(\d+)_", p.name)
        over = int(m.group(1)) if m else None
        boxes = det.detect(frame)
        H, end, n, why = cal.estimate(frame, over, boxes=boxes, detector=det, model=args.model)
        maps.append({"delivery_idx": idx, "over": over, "frame": p.name, "end": end, "inliers": n,
                     "ok": H is not None, "reason": why,
                     "edge_score": round(edge_alignment(frame, H), 2) if H is not None else None})
        if H is None:
            ov = frame.copy()
            cv2.putText(ov, f"#{idx} NO PITCH: {why}"[:48], (10, 30), 0, 0.7, (0, 0, 255), 2)
            overlays.append(ov)
            continue
        ov = draw_pitch_overlay(frame, H)
        if len(boxes):
            feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
            for (fx, fy), (xm, ym) in zip(feet, to_pitch(H, feet)):
                z = zone(xm, ym)
                rows.append({"delivery_idx": idx, "foot_x_px": round(fx), "foot_y_px": round(fy),
                             "x_m": round(float(xm), 2), "y_m": round(float(ym), 2), "zone": z})
                cv2.circle(ov, (int(fx), int(fy)), 4, (255, 0, 255), -1)
        cv2.putText(ov, f"#{idx} end {end} ({n} matches)", (10, 25), 0, 0.7, (255, 255, 255), 2)
        overlays.append(ov)

    pd.DataFrame(maps).to_csv(out / "mapping.csv", index=False)
    players = pd.DataFrame(rows)
    players.to_csv(out / "players.csv", index=False)
    if overlays:
        cv2.imwrite(str(out / "overlay_sheet.jpg"), sheet(overlays))
    if len(players):
        cv2.imwrite(str(out / "positions.jpg"), positions_plot(players))
    ok = sum(m["ok"] for m in maps)
    print(f"{ok}/{len(maps)} key frames matched to a calibration; {len(players)} people mapped")
    if len(players):
        print(players.groupby("zone").size().to_string())
    print(f"saved -> {out}/")


if __name__ == "__main__":
    main()
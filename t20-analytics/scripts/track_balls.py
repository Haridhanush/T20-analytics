"""Track the ball in every delivery, find the bounce, and work out line and length.

Usage:
    python scripts/track_balls.py --video test_5overs.mp4 \
        --deliveries reports/test_5overs/score/deliveries.csv \
        --calib reports/test_5overs/score/calibration.json \
        --model runs/detect/ball/weights/best.pt

Outputs in <deliveries folder>/balls/:
    balls.csv        per delivery: bounce time and pixel, x_m / y_m on the pitch,
                     length from the batter's stumps, length and line bands, status
    pitch_map.jpg    all bounces on a top-down pitch, coloured by length band
    debug/del_*.jpg  the bounce frame with the ball track, bounce point and pitch lines
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from t20analytics.video.ball import (BallDetector, TrackConfig, find_bounce, in_corridor,  # noqa: E402
                                     length_band, length_from_stumps, line_band, track_ball)
from t20analytics.video.frames import iter_frames, video_info  # noqa: E402
from t20analytics.video.homography import (PITCH_HALF_W, POPPING_HALF, STUMPS_HALF,  # noqa: E402
                                           PitchCalibration, draw_pitch_overlay, to_pitch)
from t20analytics.video.players import PersonDetector  # noqa: E402

BAND_COLORS = {"yorker": (60, 60, 230), "full": (40, 160, 250), "good": (60, 200, 60),
               "back of a length": (220, 160, 40), "short": (200, 60, 160),
               "full toss / beyond stumps": (90, 90, 90)}


class ColorBallDetector:
    """Testing only: finds small, strongly red blobs (used with synthetic test clips)."""
    def detect(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        m = (((hsv[..., 0] < 8) | (hsv[..., 0] > 172)) & (hsv[..., 1] > 170) & (hsv[..., 2] > 120)).astype(np.uint8)
        n, _, st, cen = cv2.connectedComponentsWithStats(m)
        keep = [(cen[i][0], cen[i][1], 0.9) for i in range(1, n) if 2 <= st[i, cv2.CC_STAT_AREA] <= 80]
        return np.array(keep, np.float32).reshape(-1, 3)


def over_of(r):
    cs = getattr(r, "cs_ball", None)
    if isinstance(cs, (int, float)) and cs == cs:
        return int(cs)
    o, b = str(r.overs_after).split(".")
    return int(o) - 1 if int(b) == 0 else int(o)


def pitch_map(rows: pd.DataFrame, px: int = 22) -> np.ndarray:
    """Top-down view of the batter's half: stumps at the top, length band lines."""
    W, L = int(6 * px), int(16 * px)
    top = 1.0                                     # metres shown behind the stumps
    img = np.full((L + 40, W + 150, 3), 255, np.uint8)
    P = lambda x, y: (int(W / 2 + x * px), int((STUMPS_HALF + top - y) * px))   # y in pitch metres
    cv2.rectangle(img, (0, 0), (W, L), (90, 150, 80), -1)
    cv2.rectangle(img, P(-PITCH_HALF_W, STUMPS_HALF + top), P(PITCH_HALF_W, STUMPS_HALF + top - 16),
                  (170, 205, 220), -1)
    cv2.line(img, P(-1.83, POPPING_HALF), P(1.83, POPPING_HALF), (255, 255, 255), 1)
    cv2.line(img, P(-0.12, STUMPS_HALF), P(0.12, STUMPS_HALF), (40, 40, 40), 3)
    for d, name in [(2, "2 m"), (6, "6 m"), (8, "8 m"), (10, "10 m")]:
        y = STUMPS_HALF - d
        cv2.line(img, P(-PITCH_HALF_W, y), P(PITCH_HALF_W, y), (120, 120, 120), 1, cv2.LINE_AA)
        cv2.putText(img, name, (P(PITCH_HALF_W, y)[0] + 4, P(0, y)[1] + 4), 0, 0.35, (255, 255, 255), 1)
    for r in rows.itertuples():
        if np.isfinite(r.x_m) and np.isfinite(r.y_m):
            c = P(r.x_m, r.y_m)
            if 0 <= c[1] < L and 0 <= c[0] < W:
                cv2.circle(img, c, 5, BAND_COLORS.get(r.length_band, (0, 0, 0)), -1, cv2.LINE_AA)
                if isinstance(r.cs_wicket, str) and r.cs_wicket:
                    cv2.circle(img, c, 8, (0, 0, 0), 1, cv2.LINE_AA)
    y = 14
    for name, col in BAND_COLORS.items():
        cv2.circle(img, (W + 14, y - 4), 5, col, -1)
        cv2.putText(img, name, (W + 24, y), 0, 0.38, (40, 40, 40), 1, cv2.LINE_AA)
        y += 18
    cv2.circle(img, (W + 14, y - 4), 8, (0, 0, 0), 1)
    cv2.putText(img, "wicket", (W + 24, y), 0, 0.38, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.putText(img, "batter's stumps at the top; seen from behind the bowler", (4, L + 24), 0, 0.38,
                (40, 40, 40), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--deliveries", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--model", default="yolo11s.pt",
                    help="fine-tuned ball model (best.pt); a COCO model uses 'sports ball' (weak)")
    ap.add_argument("--ball-class", help="class name of the ball in the fine-tuned model")
    ap.add_argument("--detector", choices=["yolo", "color"], default="yolo",
                    help="'color' is only for synthetic test clips")
    ap.add_argument("--max-window", type=float, default=8.0,
                    help="at most this many seconds from the delivery start")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--only", type=int, nargs="*", help="only these delivery_idx")
    args = ap.parse_args()

    d = pd.read_csv(args.deliveries)
    if args.only:
        d = d[d.delivery_idx.isin(args.only)]
    cal = PitchCalibration.load(args.calib)
    people = PersonDetector()
    det = ColorBallDetector() if args.detector == "color" else \
        BallDetector(args.model, args.ball_class, args.conf, args.imgsz)
    if args.detector == "yolo":
        print(f"ball class: {det.class_name!r} from {args.model}")
    fps = video_info(args.video).fps
    out = Path(args.deliveries).parent / "balls"
    (out / "debug").mkdir(parents=True, exist_ok=True)
    cfg = TrackConfig()
    rows = []
    for r in d.itertuples():
        row = {"delivery_idx": r.delivery_idx, "overs_after": r.overs_after,
               **{c: getattr(r, c, None) for c in ["cs_ball", "cs_bowler", "cs_batter", "cs_runs", "cs_wicket"]}}
        # the delivery's own pitch-camera stretch (+1 s), at least 2.5 s, at most --max-window
        t_end = max(float(r.start) + 2.5, min(float(r.end) + 1.0, float(r.start) + args.max_window))
        frames = list(iter_frames(args.video, sample_fps=fps, width=None,
                                  start=float(r.start), end=t_end))
        if not frames:
            rows.append({**row, "status": "no frames"})
            continue
        over = over_of(r)
        f0 = frames[min(len(frames) - 1, int(0.4 * fps))][1]
        H0, end, n, why = cal.estimate(f0, over, boxes=people.detect(f0), detector=people)
        if H0 is None:
            rows.append({**row, "status": f"no pitch match ({why})"})
            continue
        cands = [in_corridor(det.detect(f), H0, cfg) for _, f in frames]
        track = track_ball(cands, cfg, fps=fps, frame_width=frames[0][1].shape[1])
        row["track_points"] = len(track)
        fh = frames[0][1].shape[0]
        b = find_bounce(track, fps=fps, frame_h=fh) if len(track) else None
        status = "ok"
        end_ym = float(to_pitch(H0, [[track.iloc[-1].x, track.iloc[-1].y]])[0][1]) if len(track) else np.nan
        if b is None and len(track) >= cfg.min_points and 4.0 <= end_ym <= 12.5:
            # no visible bend: typical of a yorker (pitches right at the batter, the
            # path after the bounce is a few frames or hidden by bat and pads).
            # Estimate from the end of the track, where the ball is lowest.
            last = track.iloc[-1]
            b = {"frame": float(last.frame), "x": float(last.x), "y": float(last.y),
                 "slope_before": np.nan, "slope_after": np.nan, "rmse": np.nan}
            status = "estimated (no visible bounce: yorker / full toss?)"
        if b is None:
            rows.append({**row, "status": "no ball track" if not len(track) else "no bounce found"})
            continue
        k = int(round(b["frame"]))
        fb = frames[min(k, len(frames) - 1)][1]
        Hb, _, _, _ = cal.estimate(fb, over, boxes=people.detect(fb), detector=people)
        H = Hb if Hb is not None else H0
        xm, ym = to_pitch(H, [[b["x"], b["y"]]])[0]
        L = length_from_stumps(float(ym))
        rows.append({**row, "status": status, "bounce_t": round(float(r.start) + b["frame"] / fps, 3),
                     "bounce_px_x": round(b["x"], 1), "bounce_px_y": round(b["y"], 1),
                     "x_m": round(float(xm), 2), "y_m": round(float(ym), 2),
                     "length_m": round(L, 2), "length_band": length_band(L), "line_band": line_band(float(xm)),
                     "slope_before": round(b["slope_before"], 2), "slope_after": round(b["slope_after"], 2),
                     "fit_rmse_px": round(b["rmse"], 2)})
        dbg = draw_pitch_overlay(fb, H)
        for p in track.itertuples():
            cv2.circle(dbg, (int(p.x), int(p.y)), 3, (0, 255, 255), -1)
        cv2.drawMarker(dbg, (int(b["x"]), int(b["y"])), (255, 0, 255), cv2.MARKER_CROSS, 18, 2)
        cv2.putText(dbg, f"#{r.delivery_idx} {r.overs_after}: {length_band(L)}, {L:.1f} m, {line_band(float(xm))}",
                    (10, 28), 0, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(out / "debug" / f"del_{r.delivery_idx:03d}.jpg"), dbg)

    res = pd.DataFrame(rows)
    res.to_csv(out / "balls.csv", index=False)
    ok = res[res.status.astype(str).str.startswith(("ok", "estimated"))] if "status" in res else res.iloc[0:0]
    if len(ok):
        cv2.imwrite(str(out / "pitch_map.jpg"), pitch_map(ok))
    print(f"\n{len(ok)}/{len(res)} deliveries with a bounce")
    if len(res):
        print(res.status.value_counts().to_string())
    if len(ok):
        print(ok[["delivery_idx", "overs_after", "length_m", "length_band", "line_band", "status"]].to_string(index=False))
    print(f"saved -> {out}/")


if __name__ == "__main__":
    main()

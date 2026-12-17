"""Find deliveries with pretrained models: score bar OCR + person detection.

Step 1 – check the score-bar crop on a few frames (fast):
    python scripts/read_deliveries.py --video test_5overs.mp4 --preview --at 60 300 600

Step 2 – run the whole clip:
    python scripts/read_deliveries.py --video test_5overs.mp4 \
        --cricsheet data/t20/<match_id>.json --clips

Outputs in reports/<video name>/score/:
    deliveries.csv    one row per delivery: start, end (the live ball), the
                      window it must lie in, over.ball, runs/wickets added and,
                      with --cricsheet, the matching Cricsheet ball
    score_timeline.csv every OCR reading (to debug misreads)
    samples.csv       per-sample people count + pitch-camera flag
    contact_sheet.jpg one thumbnail per delivery
    clips/            one mp4 per delivery (with --clips)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import pandas as pd  # noqa: E402

from t20analytics.video.outputs import contact_sheet, export_clips  # noqa: E402
from t20analytics.video.score_pipeline import (PipelineConfig, link_cricsheet,  # noqa: E402
                                               pick_deliveries, scan_video)
from t20analytics.video.scorebar import (DEFAULT_CROP, ScoreReader,  # noqa: E402
                                         clean_timeline, crop_scorebar, delivery_events)


def preview(video, crop, times, out):
    reader = ScoreReader(crop)
    cap = cv2.VideoCapture(video)
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            print(f"t={t}: could not read frame")
            continue
        h, w = frame.shape[:2]
        y0, y1, x0, x1 = crop
        boxed = frame.copy()
        cv2.rectangle(boxed, (int(w * x0), int(h * y0)), (int(w * x1), int(h * y1)), (0, 0, 255), 2)
        cv2.imwrite(str(out / f"preview_{t:.0f}.jpg"), boxed)
        cv2.imwrite(str(out / f"crop_{t:.0f}.jpg"), crop_scorebar(frame, crop))
        r = reader.read(frame, t)
        overs = [f"{b // 6}.{b % 6}" for b in r.ball_candidates]
        print(f"t={t:>6.1f}s  OCR: {r.text!r}\n          -> score {r.runs}-{r.wkts}  overs {overs}  "
              f"target {r.target}  valid={r.valid}")
    print(f"\nsaved preview_*.jpg (red box = crop) and crop_*.jpg to {out}/")
    print("If the box misses the score or overs, adjust --crop y0 y1 x0 x1 (fractions of the frame).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--crop", nargs=4, type=float, default=list(DEFAULT_CROP),
                    metavar=("Y0", "Y1", "X0", "X1"), help="score-bar box as frame fractions")
    ap.add_argument("--preview", action="store_true", help="only test the crop + OCR")
    ap.add_argument("--at", nargs="+", type=float, default=[60, 300, 600],
                    help="seconds to grab for --preview")
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--yolo", default="yolo11n.pt", help="YOLO model (yolo11s.pt is more accurate)")
    ap.add_argument("--cricsheet", help="match JSON, to link each delivery to its ball")
    ap.add_argument("--clips", action="store_true")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    out = Path(args.out) / Path(args.video).stem / "score"
    out.mkdir(parents=True, exist_ok=True)
    crop = tuple(args.crop)
    if args.preview:
        preview(args.video, crop, args.at, out)
        return

    cfg = PipelineConfig(sample_fps=args.fps, crop=crop, yolo_model=args.yolo)
    samples, readings, cut_times = scan_video(args.video, cfg)
    samples.to_csv(out / "samples.csv", index=False)
    pd.DataFrame([{"t": round(r.t, 2), "text": r.text, "runs": r.runs, "wkts": r.wkts,
                   "overs_candidates": ";".join(f"{b // 6}.{b % 6}" for b in r.ball_candidates),
                   "target": r.target, "valid": r.valid} for r in readings]
                 ).to_csv(out / "score_timeline.csv", index=False)

    states = clean_timeline(readings)
    events = delivery_events(states, clip_start=float(samples["t"].min()) if len(samples) else 0.0)
    dels = pick_deliveries(events, samples, cut_times, cfg)
    if args.cricsheet and len(dels):
        dels = link_cricsheet(dels, args.cricsheet)
    dels.to_csv(out / "deliveries.csv", index=False)

    n_valid = sum(r.valid for r in readings)
    print(f"\nOCR reads: {len(readings)} ({n_valid} with a readable score)")
    print(f"pitch-camera samples: {int(samples['pitch_view'].sum())} / {len(samples)}")
    if states:
        a, b = states[0], states[-1]
        print(f"score went from {a.runs}-{a.wkts} ({a.balls // 6}.{a.balls % 6}) "
              f"to {b.runs}-{b.wkts} ({b.balls // 6}.{b.balls % 6}), innings {b.innings}")
    print(f"deliveries: {len(dels)}  (extras suspected: {int(dels['flags'].str.contains('extra').sum()) if len(dels) else 0}, "
          f"no pitch view found: {int(dels['flags'].str.contains('no_pitch').sum()) if len(dels) else 0}, "
          f"score jumped >1 ball: {int(dels['flags'].str.contains('jumped').sum()) if len(dels) else 0})")
    if "cs_match" in dels:
        print(f"linked to Cricsheet: {int(dels['cs_match'].sum())} / {len(dels)}")
    if len(dels):
        contact_sheet(args.video, dels, str(out / "contact_sheet.jpg"))
        if args.clips:
            export_clips(args.video, dels, str(out / "clips"))
    print(f"saved -> {out}/")


if __name__ == "__main__":
    main()

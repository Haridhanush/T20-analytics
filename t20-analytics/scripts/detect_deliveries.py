"""Detect deliveries in a match video.

Broadcast footage:
    python scripts/detect_deliveries.py --video match.mp4 \
        --view-model models/view_clf.joblib --replay-logo logo.png \
        --cricsheet data/t20/1234567.json --clips

Own footage from one fixed camera behind the bowler:
    python scripts/detect_deliveries.py --video club_match.mp4 --mode fixed

Outputs in reports/<video name>/video/:
    deliveries.csv    one row per detected delivery: start, end, duration, confidence, flags
    shots.csv         every camera shot with its view (broadcast mode, for debugging)
    contact_sheet.jpg one thumbnail per delivery, to eyeball mistakes quickly
    clips/            one mp4 per delivery (with --clips)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from t20analytics.video.deliveries import (BroadcastConfig, FixedCamConfig,  # noqa: E402
                                           analyse_shots, deliveries_fixed_camera,
                                           deliveries_from_shots, load_replay_logo, shots_table)
from t20analytics.video.frames import video_info  # noqa: E402
from t20analytics.video.outputs import contact_sheet, export_clips  # noqa: E402
from t20analytics.video.views import ViewClassifier  # noqa: E402


def expected_balls(cricsheet_path):
    """Number of deliveries (incl. wides/no-balls) per innings in the Cricsheet file."""
    data = json.load(open(cricsheet_path))
    return [sum(len(o["deliveries"]) for o in inn["overs"])
            for inn in data["innings"] if not inn.get("super_over")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--mode", choices=["broadcast", "fixed"], default="broadcast")
    ap.add_argument("--view-model", help="trained view classifier (else heuristic)")
    ap.add_argument("--replay-logo", help="image of the broadcaster's replay-logo wipe")
    ap.add_argument("--cricsheet", help="match JSON, to compare the ball count")
    ap.add_argument("--clips", action="store_true", help="export one clip per delivery")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    info = video_info(args.video)
    print(f"{args.video}: {info.width}x{info.height}, {info.fps:.2f} fps, {info.duration / 60:.1f} min")
    out = Path(args.out) / Path(args.video).stem / "video"
    out.mkdir(parents=True, exist_ok=True)

    if args.mode == "broadcast":
        cfg = BroadcastConfig()
        clf = ViewClassifier.load(args.view_model) if args.view_model else None
        if clf is None:
            print("no --view-model given: using the main-view heuristic (less accurate)")
        logo = load_replay_logo(args.replay_logo, info.width) if args.replay_logo else None
        records, logo_hits = analyse_shots(args.video, clf, cfg, logo)
        dels = deliveries_from_shots(records, logo_hits, cfg)
        shots_table(records).to_csv(out / "shots.csv", index=False)
        print(f"{len(records)} shots, {sum(r.view == 'main' for r in records)} main-view, "
              f"{sum(r.replay for r in records)} marked as replays by the logo")
        dropped = dels.attrs.get("dropped_as_replay", [])
        if dropped:
            print(f"{len(dropped)} candidates dropped as likely replays without a logo "
                  f"(< {dels.attrs.get('gap_threshold_s')} s after a kept ball): "
                  + ", ".join(f"{d['start']:.0f}s" for d in dropped))
    else:
        dels = deliveries_fixed_camera(args.video, FixedCamConfig())

    dels.to_csv(out / "deliveries.csv", index=False)
    flagged = int((dels["flags"].astype(str) != "").sum()) if len(dels) else 0
    print(f"detected {len(dels)} deliveries ({flagged} flagged for checking)")
    if args.cricsheet:
        exp = expected_balls(args.cricsheet)
        print(f"Cricsheet has {sum(exp)} deliveries ({' + '.join(map(str, exp))}); "
              f"detected/expected = {len(dels) / max(1, sum(exp)):.0%}  "
              "(highlights packages will be far below 100%)")
    if len(dels):
        contact_sheet(args.video, dels, str(out / "contact_sheet.jpg"))
        if args.clips:
            export_clips(args.video, dels, str(out / "clips"))
    print(f"saved -> {out}/")


if __name__ == "__main__":
    main()

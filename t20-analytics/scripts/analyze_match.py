"""Post-match analysis for one T20 match (Cricsheet JSON).

Usage:
    python scripts/analyze_match.py --match data/t20s_json/1234567.json \
        --model models/winprob.joblib --out reports/

Outputs (in --out/<match_id>/):
    report.png          win probability, worm, Manhattan, momentum
    deliveries.csv      per-ball table with win prob, WPA, momentum, pressure
    phases.csv          phase-by-phase comparison
    turning_points.csv  biggest win-probability swings
    players.csv         win probability added per player
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from t20analytics import analysis as A  # noqa: E402
from t20analytics.parser import load_match  # noqa: E402
from t20analytics.plots import match_report_figure  # noqa: E402
from t20analytics.winprob import WinProbModel  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", required=True)
    ap.add_argument("--model", default="models/winprob.joblib")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--top", type=int, default=5, help="number of turning points")
    args = ap.parse_args()

    meta, df = load_match(args.match)
    model = WinProbModel.load(args.model)
    df = model.score_match(df.reset_index(drop=True))
    df["momentum"] = A.momentum(df)
    df["pressure"] = A.pressure_index(df)

    phases = A.phase_summary(df)
    tp = A.turning_points(df, args.top)
    players = A.player_wpa(df)
    overs = A.over_summary(df)

    out = Path(args.out) / meta["match_id"]
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "deliveries.csv", index=False)
    phases.to_csv(out / "phases.csv", index=False)
    tp.to_csv(out / "turning_points.csv", index=False)
    players.to_csv(out / "players.csv", index=False)
    match_report_figure(df, overs, tp, meta, str(out / "report.png"))

    pd.set_option("display.width", 160)
    print(f"\n{' vs '.join(meta['teams'])}  –  winner: {meta['winner'] or meta['result']}\n")
    print("PHASES\n", phases[["batting_team", "phase", "runs", "wickets", "run_rate",
                             "dot_pct", "boundary_pct", "wpa_batting"]].to_string(index=False))
    print("\nTURNING POINTS\n", tp.to_string(index=False))
    print("\nTOP PLAYERS BY WPA\n", players.head(6)[["team", "player", "bat_wpa", "bowl_wpa",
                                                     "total_wpa", "runs", "wickets"]].to_string(index=False))
    print(f"\nsaved -> {out}/")


if __name__ == "__main__":
    main()

"""Compare detected deliveries with hand-labelled (or synthetic) ground truth.

Ground truth CSV needs columns start, end, live_ball (1 = a real delivery). A
detection counts as correct if its start is within --tol seconds of a true one.

Usage:
    python scripts/eval_deliveries.py --pred reports/match/video/deliveries.csv --truth truth.csv
"""
import argparse

import numpy as np
import pandas as pd


def evaluate(pred: pd.DataFrame, truth: pd.DataFrame, tol: float = 2.0) -> dict:
    gt = truth[truth["live_ball"] == 1].sort_values("start")["start"].to_numpy()
    ps = pred.sort_values("start")["start"].to_numpy() if len(pred) else np.array([])
    used, matches = set(), []
    for t in gt:
        if len(ps) == 0:
            break
        d = np.abs(ps - t)
        d[list(used)] = np.inf
        j = int(np.argmin(d))
        if d[j] <= tol:
            used.add(j)
            matches.append(ps[j] - t)
    tp = len(matches)
    extra = {}
    if {"window_start", "change_time"} <= set(pred.columns) and len(pred):
        # score-bar pipeline: is every true ball inside exactly one window?
        w = pred[["window_start", "change_time"]].to_numpy()
        inside = [int(((w[:, 0] <= t) & (t <= w[:, 1])).sum()) for t in gt]
        per_win = [int(((gt >= a) & (gt <= b)).sum()) for a, b in w]
        extra = {"balls_inside_a_window": f"{sum(i >= 1 for i in inside)}/{len(gt)}",
                 "windows_with_exactly_1_ball": f"{sum(n == 1 for n in per_win)}/{len(w)}"}
    return {"true_balls": len(gt), "detected": len(ps), "correct": tp,
            "precision": round(tp / max(1, len(ps)), 3), "recall": round(tp / max(1, len(gt)), 3),
            "mean_abs_start_error_s": round(float(np.mean(np.abs(matches))), 2) if matches else None,
            "false_positives_at": [round(float(ps[j]), 1) for j in range(len(ps)) if j not in used],
            **extra}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--tol", type=float, default=2.0)
    args = ap.parse_args()
    r = evaluate(pd.read_csv(args.pred), pd.read_csv(args.truth), args.tol)
    for k, v in r.items():
        print(f"{k:24s} {v}")


if __name__ == "__main__":
    main()

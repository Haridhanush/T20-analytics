"""Match-level analysis on a scored delivery table (output of WinProbModel.score_match)."""
from __future__ import annotations

import numpy as np
import pandas as pd

PHASES = ["powerplay", "middle", "death"]


def phase_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Runs, run rate, wickets, dot % and boundary % per innings and phase."""
    g = df.groupby(["innings", "batting_team", "phase"], sort=False)
    out = g.agg(
        runs=("runs_total", "sum"),
        balls=("is_legal", "sum"),
        wickets=("is_wicket", "sum"),
        dots=("is_dot", "sum"),
        fours=("is_four", "sum"),
        sixes=("is_six", "sum"),
        wpa_batting=("wpa_batting", "sum"),
    ).reset_index()
    out["run_rate"] = (out["runs"] / out["balls"] * 6).round(2)
    out["dot_pct"] = (out["dots"] / out["balls"] * 100).round(1)
    out["boundary_pct"] = ((out["fours"] + out["sixes"]) / out["balls"] * 100).round(1)
    out["wpa_batting"] = (out["wpa_batting"] * 100).round(1)   # in percentage points
    out["phase"] = pd.Categorical(out["phase"], PHASES, ordered=True)
    return out.sort_values(["innings", "phase"]).reset_index(drop=True)


def momentum(df: pd.DataFrame, window: int = 12) -> pd.Series:
    """Momentum = rolling sum of win-probability change (team1 perspective) over
    the last `window` deliveries, reset at the start of each innings.
    Positive = swinging towards team1, negative = towards team2."""
    return (df.groupby("innings")["wpa_team1"]
              .transform(lambda s: s.rolling(window, min_periods=1).sum()))


def pressure_index(df: pd.DataFrame) -> pd.Series:
    """Simple batting-side pressure score per delivery (higher = more pressure):
    dot-ball streak, balls since last boundary, wickets in the last 18 balls,
    and (in a chase) how far the required rate exceeds the current rate."""
    out = []
    for _, inn in df.groupby("innings", sort=False):
        dot_streak = since_boundary = 0
        recent_wkts: list[int] = []
        for _, r in inn.iterrows():
            dot_streak = dot_streak + 1 if r["is_dot"] else 0
            since_boundary = 0 if (r["is_four"] or r["is_six"]) else since_boundary + int(r["is_legal"])
            recent_wkts = (recent_wkts + [int(r["is_wicket"])])[-18:]
            rr_gap = 0.0
            if r["innings"] == 2 and r["balls_left_after"] > 0:
                bowled = 120 - r["balls_left_after"]
                cur = r["runs_after"] / bowled * 6 if bowled else 0
                req = (r["target"] - r["runs_after"]) / r["balls_left_after"] * 6
                rr_gap = max(0.0, req - cur)
            out.append(0.6 * dot_streak + 0.15 * since_boundary
                       + 2.0 * sum(recent_wkts) + 0.8 * rr_gap)
    return pd.Series(out, index=df.index)


def turning_points(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """The n deliveries with the largest absolute win-probability swing."""
    cols = ["innings", "label", "batting_team", "batter", "bowler", "runs_total",
            "is_wicket", "wicket_kind", "wp_before", "wp_after", "wpa_team1"]
    top = df.reindex(df["wpa_team1"].abs().sort_values(ascending=False).index).head(n)
    out = top[cols].copy()
    names = {0: "dot", 1: "1 run", 2: "2 runs", 3: "3 runs", 4: "FOUR", 5: "5 runs", 6: "SIX"}
    out["event"] = np.where(out["is_wicket"],
                            "WICKET (" + out["wicket_kind"].fillna("") + ")",
                            out["runs_total"].map(names).fillna(out["runs_total"].astype(str) + " runs"))
    for c in ["wp_before", "wp_after", "wpa_team1"]:
        out[c] = (out[c] * 100).round(1)
    return out.drop(columns=["is_wicket", "wicket_kind", "runs_total"]).reset_index(drop=True)


def player_wpa(df: pd.DataFrame) -> pd.DataFrame:
    """Win probability added per player (percentage points), batting + bowling.
    Batting WPA goes to the striker; bowling WPA = minus the batting WPA of
    the balls they bowled."""
    bat = (df.groupby(["batting_team", "batter"])
             .agg(bat_wpa=("wpa_batting", "sum"), runs=("runs_batter", "sum"),
                  balls=("is_legal", "sum"))
             .reset_index().rename(columns={"batting_team": "team", "batter": "player"}))
    bowl = (df.assign(bowl_wpa=-df["wpa_batting"])
              .groupby(["bowling_team", "bowler"])
              .agg(bowl_wpa=("bowl_wpa", "sum"), wickets=("is_wicket", "sum"),
                   conceded=("runs_total", "sum"), balls_bowled=("is_legal", "sum"))
              .reset_index().rename(columns={"bowling_team": "team", "bowler": "player"}))
    out = bat.merge(bowl, on=["team", "player"], how="outer").fillna(0)
    out["bat_wpa"] = (out["bat_wpa"] * 100).round(1)
    out["bowl_wpa"] = (out["bowl_wpa"] * 100).round(1)
    out["total_wpa"] = out["bat_wpa"] + out["bowl_wpa"]
    return out.sort_values("total_wpa", ascending=False).reset_index(drop=True)


def over_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Runs and wickets per over per innings (for worm / Manhattan charts)."""
    o = (df.groupby(["innings", "batting_team", "over"])
           .agg(runs=("runs_total", "sum"), wickets=("is_wicket", "sum"))
           .reset_index())
    o["cum_runs"] = o.groupby("innings")["runs"].cumsum()
    return o

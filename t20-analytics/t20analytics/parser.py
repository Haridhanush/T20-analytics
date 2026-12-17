"""Parse Cricsheet T20 JSON files into a per-delivery table with match state.

Cricsheet JSON format: https://cricsheet.org/format/json/
Each row of the output is one delivery (including wides / no-balls), with the
match state BEFORE and AFTER that ball, from the batting team's perspective.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

BALLS_PER_INNINGS = 120


def phase_of(over_idx: int) -> str:
    """over_idx is 0-based (Cricsheet style)."""
    if over_idx < 6:
        return "powerplay"
    if over_idx < 15:
        return "middle"
    return "death"


def load_match(path: str | Path) -> tuple[dict, pd.DataFrame]:
    """Return (match_info, deliveries_df) for one Cricsheet JSON file."""
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    info = data["info"]
    match_id = path.stem
    teams = info["teams"]
    outcome = info.get("outcome", {})
    winner = outcome.get("winner")
    if winner is None and "eliminator" in outcome:  # tie decided by super over
        winner = outcome["eliminator"]

    meta = {
        "match_id": match_id,
        "date": (info.get("dates") or [None])[0],
        "venue": info.get("venue"),
        "event": (info.get("event") or {}).get("name"),
        "teams": teams,
        "toss_winner": (info.get("toss") or {}).get("winner"),
        "toss_decision": (info.get("toss") or {}).get("decision"),
        "winner": winner,
        "result": outcome.get("result"),          # 'tie' / 'no result' / None
        "method": outcome.get("method"),          # e.g. 'D/L' for rain-affected
        "match_overs": info.get("overs", 20),
        "match_type": info.get("match_type"),
    }

    rows = []
    regular = [inn for inn in data.get("innings", []) if not inn.get("super_over")]
    first_innings_total = None
    inn_end = {}  # innings -> (runs, wickets, legal balls, balls available)

    for inn_idx, inn in enumerate(regular[:2], start=1):
        bat = inn["team"]
        bowl = teams[1] if teams[0] == bat else teams[0]
        target = None
        target_balls = BALLS_PER_INNINGS
        if inn_idx == 2:
            t = inn.get("target") or {}
            target = t.get("runs", (first_innings_total or 0) + 1)
            if t.get("overs"):
                target_balls = int(round(float(t["overs"]) * 6))

        runs = wkts = legal = 0
        for ov in inn.get("overs", []):
            over_idx = ov["over"]
            legal_in_over = 0
            for d in ov["deliveries"]:
                extras = d.get("extras", {})
                is_legal = not ("wides" in extras or "noballs" in extras)
                r = d["runs"]
                wk = d.get("wickets", [])

                before = dict(runs=runs, wkts=wkts, legal=legal)
                runs += r["total"]
                wkts += len(wk)
                if is_legal:
                    legal += 1
                    legal_in_over += 1

                rows.append({
                    "match_id": match_id,
                    "innings": inn_idx,
                    "batting_team": bat,
                    "bowling_team": bowl,
                    "over": over_idx,                       # 0-based
                    "ball_in_over": legal_in_over if is_legal else legal_in_over + 1,
                    "label": f"{over_idx}.{legal_in_over if is_legal else legal_in_over + 1}",
                    "phase": phase_of(over_idx),
                    "batter": d["batter"],
                    "non_striker": d["non_striker"],
                    "bowler": d["bowler"],
                    "runs_batter": r["batter"],
                    "runs_extras": r["extras"],
                    "runs_total": r["total"],
                    "extra_type": next(iter(extras), None),
                    "is_legal": is_legal,
                    "is_wicket": len(wk) > 0,
                    "wicket_kind": wk[0]["kind"] if wk else None,
                    "player_out": wk[0]["player_out"] if wk else None,
                    "is_four": r["batter"] == 4 and not d.get("runs", {}).get("non_boundary"),
                    "is_six": r["batter"] == 6,
                    "is_dot": is_legal and r["total"] == 0,
                    # state before the ball
                    "runs_before": before["runs"],
                    "wkts_before": before["wkts"],
                    "balls_left_before": target_balls - before["legal"],
                    # state after the ball
                    "runs_after": runs,
                    "wkts_after": wkts,
                    "balls_left_after": target_balls - legal,
                    "target": target,
                })
        if inn_idx == 1:
            first_innings_total = runs
        inn_end[inn_idx] = (runs, wkts, legal, target_balls)

    meta["n_innings"] = len(regular)
    meta["target_overs"] = ((regular[1].get("target") or {}).get("overs")
                            if len(regular) > 1 else None)
    meta["curtailed"] = _is_curtailed(inn_end, first_innings_total)

    df = pd.DataFrame(rows)
    if not df.empty:
        df["ball_seq"] = range(len(df))
        df["batting_team_won"] = (df["batting_team"] == winner).astype("Int64") if winner else pd.NA
    return meta, df


def _is_curtailed(inn_end: dict, first_total) -> bool:
    """True if the match did not run as a full 20-over-a-side game.
    Checked from the ball-by-ball data, so it also catches matches that were
    shortened before the start (no DLS method recorded, scheduled overs still 20)."""
    if 1 not in inn_end or 2 not in inn_end:
        return True                                   # innings missing / abandoned
    r1, w1, b1, _ = inn_end[1]
    r2, w2, b2, avail2 = inn_end[2]
    if avail2 < BALLS_PER_INNINGS:
        return True                                   # chase reduced (target overs < 20)
    if b1 < BALLS_PER_INNINGS and w1 < 10:
        return True                                   # 1st innings stopped early, not all out
    if b2 < avail2 and w2 < 10 and r2 <= first_total:
        return True                                   # chase stopped before a result
    return False


def load_folder(folder: str | Path, t20_only: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse every *.json in a folder. Returns (matches_df, deliveries_df)."""
    metas, dfs = [], []
    for p in sorted(Path(folder).glob("*.json")):
        try:
            meta, df = load_match(p)
        except (KeyError, json.JSONDecodeError) as e:
            print(f"skip {p.name}: {e}")
            continue
        if t20_only and meta["match_type"] not in ("T20", "IT20"):
            continue
        metas.append(meta)
        if not df.empty:
            dfs.append(df)
    matches = pd.DataFrame(metas)
    deliveries = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    return matches, deliveries


def training_matches(matches: pd.DataFrame) -> pd.Series:
    """Match ids usable for win-probability training: full 20-over matches with a
    clear winner, no ties, no rain-rule results, and not curtailed in any way."""
    ok = (
        matches["winner"].notna()
        & matches["result"].isna()
        & matches["method"].isna()
        & (matches["match_overs"] == 20)
        & ~matches["curtailed"].astype(bool)
    )
    return matches.loc[ok, "match_id"]

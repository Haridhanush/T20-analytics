"""Generate synthetic T20 matches in Cricsheet JSON format, for testing the
pipeline without real data. NOT real cricket data.

Usage:
    python scripts/make_synthetic.py --n 2000 --out data/synthetic
"""
import argparse
import json
import random
from pathlib import Path

TEAMS = ["Lions", "Falcons", "Sharks", "Wolves", "Tigers", "Eagles", "Bulls", "Cobras"]


def outcome_probs(over, wkts, aggression):
    # base probabilities for 0,1,2,3,4,6,W,wide
    if over < 6:
        p = [0.40, 0.30, 0.06, 0.01, 0.13, 0.05, 0.035, 0.03]
    elif over < 15:
        p = [0.33, 0.40, 0.09, 0.01, 0.08, 0.045, 0.035, 0.03]
    else:
        p = [0.28, 0.32, 0.09, 0.01, 0.12, 0.09, 0.07, 0.03]
    # more caution with wickets down, more risk with aggression
    caution = max(0.0, (wkts - 4) * 0.04)
    p[4] *= (1 - caution) * aggression
    p[5] *= (1 - caution) * aggression
    p[6] *= aggression ** 1.5
    s = sum(p)
    return [x / s for x in p]


def play_innings(bat, bowl, rng, target=None, strength=1.0):
    batters = [f"{bat} B{i}" for i in range(1, 12)]
    bowlers = [f"{bowl} P{i}" for i in range(1, 7)]
    striker, non_striker, nxt = 0, 1, 2
    runs = wkts = legal = 0
    overs = []
    last_bowler = None
    quota = {b: 0 for b in bowlers}
    for ov in range(20):
        choices = [b for b in bowlers if b != last_bowler and quota[b] < 4]
        bowler = rng.choice(choices)
        quota[bowler] += 1
        last_bowler = bowler
        deliveries, legal_in_over = [], 0
        while legal_in_over < 6:
            aggression = strength
            if target is not None:
                balls_left = 120 - legal
                req = (target - runs) / max(balls_left, 1) * 6
                aggression *= min(1.8, max(0.7, 0.75 + req / 30))
            p = outcome_probs(ov, wkts, aggression)
            o = rng.choices(["0", "1", "2", "3", "4", "6", "W", "wd"], p)[0]
            d = {"batter": batters[striker], "bowler": bowler,
                 "non_striker": batters[non_striker]}
            if o == "wd":
                d["runs"] = {"batter": 0, "extras": 1, "total": 1}
                d["extras"] = {"wides": 1}
                runs += 1
            elif o == "W":
                d["runs"] = {"batter": 0, "extras": 0, "total": 0}
                kind = rng.choice(["caught", "caught", "bowled", "lbw", "run out"])
                d["wickets"] = [{"player_out": batters[striker], "kind": kind}]
                wkts += 1
                legal += 1
                legal_in_over += 1
                if wkts < 10:
                    striker, nxt = nxt, nxt + 1
            else:
                r = int(o)
                d["runs"] = {"batter": r, "extras": 0, "total": r}
                runs += r
                legal += 1
                legal_in_over += 1
                if r % 2 == 1:
                    striker, non_striker = non_striker, striker
            deliveries.append(d)
            if wkts >= 10 or (target is not None and runs >= target):
                break
        overs.append({"over": ov, "deliveries": deliveries})
        striker, non_striker = non_striker, striker
        if wkts >= 10 or (target is not None and runs >= target):
            break
    return {"team": bat, "overs": overs}, runs


def make_match(i, rng):
    a, b = rng.sample(TEAMS, 2)
    sa, sb = rng.uniform(0.85, 1.15), rng.uniform(0.85, 1.15)
    inn1, r1 = play_innings(a, b, rng, strength=sa)
    inn2, r2 = play_innings(b, a, rng, target=r1 + 1, strength=sb)
    inn2["target"] = {"overs": 20, "runs": r1 + 1}
    if r2 > r1:
        outcome = {"winner": b, "by": {"wickets": 10 - sum(
            len(d.get("wickets", [])) for o in inn2["overs"] for d in o["deliveries"])}}
    elif r1 > r2:
        outcome = {"winner": a, "by": {"runs": r1 - r2}}
    else:
        outcome = {"result": "tie"}
    return {
        "meta": {"data_version": "1.1.0", "note": "SYNTHETIC – not real data"},
        "info": {
            "teams": [a, b], "match_type": "T20", "overs": 20, "gender": "male",
            "dates": [f"2026-{(i % 12) + 1:02d}-{(i % 28) + 1:02d}"],
            "venue": "Synthetic Ground", "event": {"name": "Synthetic League"},
            "toss": {"winner": a, "decision": "bat"}, "outcome": outcome,
        },
        "innings": [inn1, inn2],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(args.n):
        with open(out / f"syn{i:05d}.json", "w") as f:
            json.dump(make_match(i, rng), f)
    print(f"wrote {args.n} synthetic matches to {out}")


if __name__ == "__main__":
    main()

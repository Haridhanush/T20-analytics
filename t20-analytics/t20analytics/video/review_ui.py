"""Review detected deliveries in Colab / Jupyter: watch each clip, click a verdict.

    from t20analytics.video.review_ui import review_clips, missed_balls, summary
    review_clips("reports/test_5overs/score")            # click through the clips
    summary("reports/test_5overs/score")                 # precision from your verdicts
    missed_balls("reports/test_5overs/score", "data/t20/<match_id>.json")

Verdicts are saved to <folder>/review.csv after every click, so you can stop and
resume (it continues from the first clip without a verdict).
"""
from __future__ import annotations

import base64
from pathlib import Path

import pandas as pd

VERDICTS = {
    "ok": "✓ live ball",
    "replay": "✗ replay",
    "not_ball": "✗ not a delivery",
    "late_early": "~ ball, but clip starts too late/early",
}


def _video_html(path: Path, width: int = 640) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode()
    return (f'<video width="{width}" controls autoplay muted>'
            f'<source src="data:video/mp4;base64,{b64}" type="video/mp4"></video>')


def review_clips(folder: str, width: int = 640):
    import ipywidgets as w
    from IPython.display import display

    folder = Path(folder)
    dels = pd.read_csv(folder / "deliveries.csv")
    out_csv = folder / "review.csv"
    verdicts = (pd.read_csv(out_csv).set_index("delivery_idx")["verdict"].to_dict()
                if out_csv.exists() else {})
    idxs = list(dels["delivery_idx"])
    state = {"k": next((i for i, d in enumerate(idxs) if d not in verdicts), len(idxs))}

    player, info = w.HTML(), w.HTML()
    btns = {v: w.Button(description=label, layout=w.Layout(width="230px"))
            for v, label in VERDICTS.items()}
    back = w.Button(description="◀ back", button_style="warning")

    def save():
        pd.DataFrame({"delivery_idx": list(verdicts), "verdict": list(verdicts.values())}
                     ).to_csv(out_csv, index=False)

    def show():
        k = state["k"]
        if k >= len(idxs):
            player.value = "<b>All clips reviewed.</b> Run summary(...) next."
            info.value = ""
            return
        row = dels.iloc[k]
        clip = folder / "clips" / f"delivery_{int(row.delivery_idx):03d}.mp4"
        player.value = _video_html(clip, width) if clip.exists() else f"(missing {clip.name})"
        cs = ""
        if "cs_ball" in dels.columns and pd.notna(row.get("cs_ball")):
            cs = (f" · Cricsheet {row.cs_ball}: {row.cs_bowler} to {row.cs_batter}, "
                  f"{row.cs_runs} run(s)" + (f", {row.cs_wicket}" if pd.notna(row.cs_wicket) else "")
                  + (f", {row.cs_extra}" if pd.notna(row.cs_extra) else ""))
        info.value = (f"<b>{k + 1} / {len(idxs)}</b> · delivery #{int(row.delivery_idx)} · "
                      f"over {row.overs_after} · {row.start:.1f}–{row.end:.1f}s{cs}"
                      f"<br>current verdict: {verdicts.get(int(row.delivery_idx), '—')}")

    def mark(v):
        if state["k"] >= len(idxs):
            return
        verdicts[int(idxs[state["k"]])] = v
        save()
        state["k"] += 1
        show()

    def go_back(_):
        state["k"] = max(0, state["k"] - 1)
        show()

    for v, b in btns.items():
        b.on_click(lambda _, v=v: mark(v))
    back.on_click(go_back)
    display(w.VBox([info, player, w.HBox(list(btns.values())), back]))
    show()
    return {"buttons": btns, "back": back, "state": state, "verdicts": verdicts}


def summary(folder: str) -> dict:
    folder = Path(folder)
    rv = pd.read_csv(folder / "review.csv")
    n = len(rv)
    counts = rv["verdict"].value_counts().to_dict()
    ok = counts.get("ok", 0) + counts.get("late_early", 0)
    res = {"reviewed": n, "live_ball": ok, "of_which_timing_off": counts.get("late_early", 0),
           "replay": counts.get("replay", 0), "not_a_delivery": counts.get("not_ball", 0),
           "precision": f"{ok / n:.0%}" if n else None}
    for k, v in res.items():
        print(f"{k:22s} {v}")
    bad = rv[rv["verdict"] != "ok"]
    if len(bad):
        print("check these:", ", ".join(f"#{r.delivery_idx} ({r.verdict})" for r in bad.itertuples()))
    return res


def missed_balls(folder: str, cricsheet_json: str) -> pd.DataFrame:
    """Cricsheet balls between the first and last detected delivery that have no
    detection = balls the pipeline missed (or merged into one event)."""
    from ..parser import load_match
    dels = pd.read_csv(Path(folder) / "deliveries.csv")
    _, cs = load_match(cricsheet_json)
    cs = cs.copy()
    cs["legal_after"] = 120 - cs["balls_left_after"]
    inn = int(dels["innings"].mode().iloc[0])
    cs = cs[cs["innings"] == inn].reset_index(drop=True)
    keys = set(zip(dels["runs_after"], dels["wkts_after"], dels["balls_after"]))
    hit = cs.apply(lambda r: (r.runs_after, r.wkts_after, r.legal_after) in keys, axis=1)
    if not hit.any():
        print("no detected delivery matches Cricsheet: check the match file and innings")
        return cs.iloc[0:0]
    first, last = hit.idxmax(), hit[::-1].idxmax()
    span = cs.loc[first:last]
    missed = span[~hit.loc[first:last]]
    print(f"innings {inn}: Cricsheet balls {span.label.iloc[0]} to {span.label.iloc[-1]} = "
          f"{len(span)} deliveries; detected {int(hit.loc[first:last].sum())}; missed {len(missed)}")
    if len(missed):
        print(missed[["label", "bowler", "batter", "runs_total", "extra_type", "wicket_kind"]]
              .to_string(index=False))
    return missed

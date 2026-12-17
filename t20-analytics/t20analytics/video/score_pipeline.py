"""Delivery detection driven by pretrained models:

  1. score bar OCR (EasyOCR)   -> confirmed score states -> one event per delivery,
                                  with a time window [previous change, this change]
  2. person detection (YOLO)    -> which samples show the pitch camera
  3. camera-cut detection        -> snap the delivery start to the shot boundary
  4. optional Cricsheet linking  -> which ball (over.ball, batter, bowler) it was

The live ball is taken as the last pitch-camera stretch that starts before the
score changes; replays come after the change, so they are never picked.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd

from .frames import iter_frames
from .pitch import StripRule, is_pitch_strip, strip_contrast
from .players import PersonDetector, PitchViewRule, is_pitch_view, person_heights
from .scorebar import DEFAULT_CROP, ScoreReader, clean_timeline, delivery_events
from .shots import detect_cuts, frame_hist


@dataclass
class PipelineConfig:
    sample_fps: float = 4.0
    crop: tuple = DEFAULT_CROP
    force_ocr_every: float = 3.0     # re-read the bar at least this often (s)
    crop_change_px: int = 25         # changed pixels that trigger a new OCR read
    yolo_model: str = "yolo11n.pt"
    yolo_width: int = 640
    pick_min_lead: float = 2.0       # delivery starts at least this long before the change
    pick_merge_gap: float = 2.0      # pitch-view stretches closer than this are merged
    pick_min_len: float = 1.0
    rule: PitchViewRule = field(default_factory=PitchViewRule)
    strip: StripRule = field(default_factory=StripRule)
    require_bar: bool = False        # also require a readable score bar for 'pitch view'
    merge_within: float = 12.0       # score changes closer than this are one ball
                                     # (runs tick up one at a time as batters run)


def scan_video(video: str, cfg: PipelineConfig = PipelineConfig(), progress: bool = True):
    """Single pass over the video. Returns (samples_df, readings, cut_times)."""
    reader = ScoreReader(cfg.crop)
    detector = PersonDetector(cfg.yolo_model)
    samples, readings, times, hists = [], [], [], []
    last_crop, last_ocr_t, last_valid = None, -1e9, False

    for i, (t, frame) in enumerate(iter_frames(video, cfg.sample_fps, width=None)):
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (320, int(h * 320 / w)), interpolation=cv2.INTER_AREA)
        times.append(t)
        hists.append(frame_hist(small))

        # --- score bar: OCR only when the bar changed, or every few seconds
        y0, y1, x0, x1 = cfg.crop
        crop = cv2.cvtColor(frame[int(h * y0):int(h * y1), int(w * x0):int(w * x1)],
                            cv2.COLOR_BGR2GRAY)
        changed = last_crop is None or int((cv2.absdiff(crop, last_crop) > 40).sum()) > cfg.crop_change_px
        if changed or t - last_ocr_t >= cfg.force_ocr_every:
            r = reader.read(frame, t)
            readings.append(r)
            last_crop, last_ocr_t, last_valid = crop, t, r.valid

        # --- people -> pitch camera?
        scale = cfg.yolo_width / w
        yimg = cv2.resize(frame, (cfg.yolo_width, int(h * scale))) if scale < 1 else frame
        hts = person_heights(detector.detect(yimg), yimg.shape[0])
        dv, ds = strip_contrast(frame, cfg.strip)
        people_ok = is_pitch_view(hts, cfg.rule)
        strip_ok = is_pitch_strip(dv, ds, cfg.strip)
        samples.append({
            "t": round(t, 2), "bar_visible": last_valid, "n_people": len(hts),
            "max_person_h": round(float(hts.max()), 3) if len(hts) else 0.0,
            "strip_dv": round(dv, 1), "strip_ds": round(ds, 1),
            "people_ok": people_ok, "strip_ok": strip_ok,
            "pitch_view": people_ok and strip_ok and (last_valid or not cfg.require_bar),
        })
        if progress and i % int(cfg.sample_fps * 120) == 0:
            print(f"  {t / 60:6.1f} min processed", flush=True)

    cut_idx = detect_cuts(times, hists)
    cut_times = [times[k] for k in cut_idx]
    return pd.DataFrame(samples), readings, cut_times


def _runs(ts: np.ndarray, flags: np.ndarray, step: float, merge_gap: float):
    runs, cur = [], None
    for t, f in zip(ts, flags):
        if not f:
            continue
        if cur and t - cur[1] <= merge_gap + step:
            cur[1] = t
        else:
            if cur:
                runs.append(cur)
            cur = [t, t]
    if cur:
        runs.append(cur)
    return [(a, b + step) for a, b in runs]


def merge_events(events: list[dict], merge_within: float = 12.0) -> list[dict]:
    """Join score changes that belong to one ball. The bar adds runs one at a time
    as the batters run (8 -> 9 -> 10), and a wicket can appear a moment before the
    over count; a real wide is only re-bowled 20+ s later. Also drops a multi-ball
    jump at the very start of the clip (the state before it was not really seen)."""
    out: list[dict] = []
    for ev in events:
        if out and ev["innings"] == out[-1]["innings"] \
                and ev["change_time"] - out[-1]["last_change"] <= merge_within:
            m = out[-1]
            for k in ("runs_added", "wkts_added", "legal_balls_added"):
                m[k] += ev[k]
            for k in ("overs_after", "balls_after", "runs_after", "wkts_after"):
                m[k] = ev[k]
            m["last_change"] = ev["change_time"]
            m["merged_changes"] += 1
        else:
            out.append(dict(ev, last_change=ev["change_time"], merged_changes=1))
    for m in out:
        m["extra_suspected"] = m["legal_balls_added"] == 0
        m["multiple_balls"] = m["legal_balls_added"] > 1
    if out and out[0]["multiple_balls"]:
        out = out[1:]
    return out


def pick_deliveries(events: list[dict], samples: pd.DataFrame, cut_times: list[float],
                    cfg: PipelineConfig = PipelineConfig()) -> pd.DataFrame:
    step = 1.0 / cfg.sample_fps
    cuts = np.array(cut_times)
    rows = []
    for ev in merge_events(events, cfg.merge_within):
        w0, ch = ev["window_start"], ev["change_time"]
        s = samples[(samples["t"] >= w0) & (samples["t"] < ch)]
        runs = _runs(s["t"].to_numpy(), s["pitch_view"].to_numpy(), step, cfg.pick_merge_gap)
        runs = [r for r in runs if r[0] <= ch - cfg.pick_min_lead and r[1] - r[0] >= cfg.pick_min_len]
        # the score can jump 2 balls if the bar was hidden: one row per ball,
        # using the last n pitch-camera stretches in the window
        n = max(1, ev["legal_balls_added"])
        picks = runs[-n:] if runs else []
        for j in range(n):
            row = dict(ev, n_candidates=len(runs), ball_in_jump=j + 1, jump_size=n)
            flags = []
            if n > 1:
                row["balls_after"] = ev["balls_after"] - (n - 1 - j)
                row["overs_after"] = f"{row['balls_after'] // 6}.{row['balls_after'] % 6}"
                flags.append("score_jumped_more_than_one_ball")
            pk = picks[j - (n - len(picks))] if j >= n - len(picks) else None
            if pk:
                a, b = pk
                near = cuts[(cuts >= a - 1.0) & (cuts <= a + 0.5)]
                if len(near):
                    a = float(near[np.argmin(np.abs(near - a))])
                row.update(start=round(a, 2), end=round(min(b, ch), 2))
            else:
                row.update(start=w0, end=ch)
                flags.append("no_pitch_view_found_using_window")
            if ev["extra_suspected"]:
                flags.append("extra_wide_or_noball")
            if ev["merged_changes"] > 1:
                flags.append(f"merged_{ev['merged_changes']}_score_updates")
            row["duration"] = round(row["end"] - row["start"], 2)
            row["flags"] = ";".join(f for f in flags if not f.startswith("merged_"))
            row["notes"] = ";".join(f for f in flags if f.startswith("merged_"))
            rows.append(row)
    for k, r in enumerate(rows, start=1):
        r["delivery_idx"] = k
    cols = ["delivery_idx", "innings", "overs_after", "start", "end", "duration",
            "window_start", "change_time", "runs_added", "wkts_added", "legal_balls_added",
            "balls_after", "runs_after", "wkts_after", "n_candidates", "jump_size", "flags", "notes"]
    df = pd.DataFrame(rows)
    return df[cols] if len(df) else pd.DataFrame(columns=cols)


def link_cricsheet(deliveries: pd.DataFrame, cricsheet_json: str) -> pd.DataFrame:
    """Attach the matching Cricsheet ball (over.ball, batter, bowler, runs, wicket)
    by the score state after the ball: (innings, runs, wickets, legal balls)."""
    from ..parser import load_match
    _, cs = load_match(cricsheet_json)
    cs = cs.copy()
    cs["legal_after"] = 120 - cs["balls_left_after"]
    key = {(r.innings, r.runs_after, r.wkts_after, r.legal_after): r for r in cs.itertuples()}
    by_ball = {(r.innings, r.legal_after): r for r in cs.itertuples() if r.is_legal}
    out = deliveries.copy()
    cols = {"cs_ball": [], "cs_batter": [], "cs_bowler": [], "cs_runs": [], "cs_wicket": [],
            "cs_extra": [], "cs_match": []}
    for r in out.itertuples():
        m = key.get((r.innings, r.runs_after, r.wkts_after, r.balls_after))
        if m is None and r.legal_balls_added >= 1:
            m = by_ball.get((r.innings, r.balls_after))
        cols["cs_match"].append(m is not None)
        cols["cs_ball"].append(m.label if m is not None else None)
        cols["cs_batter"].append(m.batter if m is not None else None)
        cols["cs_bowler"].append(m.bowler if m is not None else None)
        cols["cs_runs"].append(int(m.runs_total) if m is not None else None)
        cols["cs_wicket"].append(m.wicket_kind if m is not None else None)
        cols["cs_extra"].append(m.extra_type if m is not None else None)
    for c, v in cols.items():
        out[c] = v
    return out

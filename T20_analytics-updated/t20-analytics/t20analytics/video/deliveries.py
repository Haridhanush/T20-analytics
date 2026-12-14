"""Find individual deliveries in match video.

Two modes:

broadcast  TV footage with many cameras. Every delivery is shown from the main
           pitch camera, and the director cuts away once the ball is hit or the
           play is over. So: split the video into shots, classify each shot's
           view, and every main-view shot of plausible length is one delivery.
           Replays (also shown in the main view) are removed using the
           broadcaster's replay-logo wipe and/or a minimum gap between balls.

fixed      A single fixed camera behind the bowler (e.g. your own club footage).
           There are no cuts, so deliveries are found as bursts of motion
           (bowler's run-up + batter's shot) separated by quiet periods.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd

from .frames import iter_frames
from .shots import Shot, detect_cuts, frame_hist, split_shots
from .views import ViewClassifier, frame_features, heuristic_main_score


@dataclass
class BroadcastConfig:
    sample_fps: float = 5.0
    main_threshold: float = 0.55      # shot is 'main' if mean P(main) >= this
    merge_gap: float = 0.8            # merge main shots split by a false cut (s)
    min_duration: float = 2.5         # shorter main shots are not deliveries (s)
    max_duration: float = 45.0        # longer ones are flagged (camera held between balls)
    min_ball_gap: float = 18.0        # live balls are rarely closer than this (s)
    drop_close: bool = True           # drop a candidate this close after a kept ball
                                      # (= replay without a logo); False = only flag it
    replay_logo_threshold: float = 0.75
    logo_gap: float = 1.5             # max gap between a logo wipe and the replay shot (s)
    replay_after_live: float = 25.0   # replays follow the live ball within this (s)


@dataclass
class FixedCamConfig:
    sample_fps: float = 10.0
    roi: tuple = (0.2, 0.1, 0.8, 0.95)   # x0, y0, x1, y1 fractions: pitch area
    smooth_s: float = 0.8
    k: float = 4.0                       # threshold = median + k * MAD
    min_burst: float = 1.2               # s
    merge_within: float = 3.0            # s
    min_ball_gap: float = 20.0           # s
    floor_frac: float = 0.3              # threshold >= this x 99th pct of motion


@dataclass
class ShotRecord:
    shot: Shot
    p_main: float
    view: str
    replay: bool = False
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------- broadcast mode
def analyse_shots(video: str, classifier: ViewClassifier | None = None,
                  cfg: BroadcastConfig = BroadcastConfig(),
                  replay_logo: np.ndarray | None = None,
                  progress: bool = True) -> tuple[list[ShotRecord], list[float]]:
    """One pass over the video: cut detection, per-frame view scores and replay-logo
    matches. Returns (shot records, timestamps where the replay logo was seen)."""
    times, hists, p_main, views = [], [], [], []
    logo_hits = []
    logo_small = replay_logo
    for i, (t, frame) in enumerate(iter_frames(video, cfg.sample_fps)):
        times.append(t)
        hists.append(frame_hist(frame))
        if classifier is not None:
            pr = classifier.predict_proba(frame_features(frame)[None, :])[0]
            cls = classifier.classes_
            p_main.append(float(pr[cls.index("main")]) if "main" in cls else 0.0)
            views.append(cls[int(np.argmax(pr))])
        else:
            s = heuristic_main_score(frame)
            p_main.append(s)
            views.append("main" if s >= cfg.main_threshold else "non-main")
        if logo_small is not None:
            if _logo_match(frame, logo_small) >= cfg.replay_logo_threshold:
                logo_hits.append(t)
        if progress and i % 500 == 0:
            print(f"  {t / 60:6.1f} min processed", flush=True)

    shots = split_shots(times, detect_cuts(times, hists))
    records = []
    for s in shots:
        pm = float(np.mean([p_main[i] for i in s.frame_idx]))
        vs = pd.Series([views[i] for i in s.frame_idx]).mode()
        rec = ShotRecord(s, pm, "main" if pm >= cfg.main_threshold else str(vs.iloc[0]))
        rec.extra["times"] = [times[i] for i in s.frame_idx]
        rec.extra["p_main"] = [p_main[i] for i in s.frame_idx]
        records.append(rec)
        # a shot that is only partly main view usually means a missed cut: keep it as
        # a main candidate if it has a long enough run of main-view frames
        if rec.view != "main":
            run = _main_run(rec.extra["times"], rec.extra["p_main"], cfg.main_threshold)
            if run and run[1] - run[0] >= cfg.min_duration:
                rec.view, rec.p_main = "main", float(np.mean(
                    [p for t, p in zip(rec.extra["times"], rec.extra["p_main"]) if run[0] <= t <= run[1]]))
    return records, logo_hits


def _logo_match(frame: np.ndarray, logo: np.ndarray) -> float:
    """Max normalised template-match score of the replay logo, at a few scales.
    `logo` must already be scaled to the sampled-frame width (see load_replay_logo)."""
    best = 0.0
    fh, fw = frame.shape[:2]
    for scale in (0.8, 0.9, 1.0, 1.1, 1.25):
        lw, lh = int(logo.shape[1] * scale), int(logo.shape[0] * scale)
        if lw < 8 or lh < 8 or lw >= fw or lh >= fh:
            continue
        tpl = cv2.resize(logo, (lw, lh))
        r = cv2.matchTemplate(frame, tpl, cv2.TM_CCOEFF_NORMED)
        best = max(best, float(r.max()))
    return best


def _main_run(times: list[float], p_main: list[float], thr: float):
    """(start, end) of the longest run of consecutive main-view frames, or None."""
    best, cur = None, None
    step = (times[1] - times[0]) if len(times) > 1 else 0.2
    for t, p in zip(times, p_main):
        if p >= thr:
            cur = [cur[0], t + step] if cur else [t, t + step]
            if best is None or cur[1] - cur[0] > best[1] - best[0]:
                best = list(cur)
        else:
            cur = None
    return best


def load_replay_logo(logo_path: str, source_width: int, sample_width: int = 320) -> np.ndarray:
    """Load a crop of the broadcaster's replay logo (cut from a full-size frame of a
    video `source_width` pixels wide) and scale it to the sampled-frame size."""
    logo = cv2.imread(logo_path)
    if logo is None:
        raise FileNotFoundError(logo_path)
    f = sample_width / source_width
    return cv2.resize(logo, (max(8, int(logo.shape[1] * f)), max(8, int(logo.shape[0] * f))))


def _logo_events(logo_hits: list[float]) -> list[tuple[float, float]]:
    """Collapse frames where the logo was seen into (start, end) wipe events."""
    events: list[list[float]] = []
    for t in sorted(logo_hits):
        if not events or t - events[-1][1] > 1.5:
            events.append([t, t])
        else:
            events[-1][1] = t
    return [(a, b) for a, b in events]


def deliveries_from_shots(records: list[ShotRecord], logo_hits: list[float] | None = None,
                          cfg: BroadcastConfig = BroadcastConfig()) -> pd.DataFrame:
    # 1. mark replays. Broadcasters open (and usually close) a replay with a logo
    #    wipe. A main-view shot is a replay if a wipe ends just before it starts, or
    #    if a wipe starts just after it ends and a live ball was shown shortly before
    #    (covers a missed opening wipe). Pairing wipes two-by-two is avoided on
    #    purpose: one missed wipe would flip every later live ball into a 'replay'.
    events = _logo_events(logo_hits or [])
    last_live_end = -1e9
    for r in records:
        if r.view != "main":
            continue
        before = any(0 <= r.shot.start - b <= cfg.logo_gap for _, b in events)
        after = any(0 <= a - r.shot.end <= cfg.logo_gap for a, _ in events)
        r.replay = before or (after and r.shot.start - last_live_end <= cfg.replay_after_live)
        if not r.replay:
            last_live_end = r.shot.end

    # 2. merge main shots separated by tiny non-main blips (false cuts / flashes)
    merged: list[list[ShotRecord]] = []
    for r in records:
        if r.view != "main" or r.replay:
            continue
        if merged and r.shot.start - merged[-1][-1].shot.end <= cfg.merge_gap:
            merged[-1].append(r)
        else:
            merged.append([r])

    rows = []
    for grp in merged:
        start, end = grp[0].shot.start, grp[-1].shot.end
        # trim to the frames that really show the main view (guards against a
        # missed cut gluing a close-up or crowd shot onto the delivery)
        ts = [t for g in grp for t in g.extra.get("times", [])]
        ps = [p for g in grp for p in g.extra.get("p_main", [])]
        run = _main_run(ts, ps, cfg.main_threshold) if ts else None
        if run:
            start, end = max(start, run[0]), min(end, run[1])
        dur = end - start
        if dur < cfg.min_duration:
            continue
        rows.append({"start": round(start, 2), "end": round(end, 2), "duration": round(dur, 2),
                     "p_main": round(float(np.mean([g.p_main for g in grp])), 3),
                     "n_shots": len(grp), "flags": []})
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["delivery_idx", "start", "end", "duration", "p_main",
                                     "confidence", "flags"])

    # 3. replays without a logo, and other sanity checks. The live ball always
    #    comes before its replay, so of two candidates closer than min_ball_gap the
    #    first one is kept.
    # adaptive gap: half the typical spacing between candidates (75th percentile, so
    # replays mixed in among the candidates do not drag it down),
    # capped at min_ball_gap, so fast-paced footage doesn't lose real balls
    gaps = np.diff(df["start"].to_numpy())
    gap_thr = min(cfg.min_ball_gap, 0.5 * float(np.percentile(gaps, 75))) if len(gaps) >= 3 else cfg.min_ball_gap
    df.attrs["gap_threshold_s"] = round(gap_thr, 1)
    keep, dropped, last_kept = [], [], -1e9
    for i in range(len(df)):
        if df.at[i, "start"] - last_kept < gap_thr:
            if cfg.drop_close:
                dropped.append(i)
                continue
            df.at[i, "flags"].append("too_close_to_previous_possible_replay")
        if df.at[i, "duration"] > cfg.max_duration:
            df.at[i, "flags"].append("long_shot_may_hold_several_balls")
        keep.append(i)
        last_kept = df.at[i, "start"]
    df.attrs["dropped_as_replay"] = df.loc[dropped, ["start", "end"]].to_dict("records")
    df = df.loc[keep].reset_index(drop=True)
    df["confidence"] = (df["p_main"].clip(0, 1)
                        * np.where(df["flags"].str.len() > 0, 0.5, 1.0)).round(3)
    df["flags"] = df["flags"].apply(lambda f: ";".join(f))
    df.insert(0, "delivery_idx", range(1, len(df) + 1))
    return df


# ---------------------------------------------------------------- fixed-camera mode
def motion_series(video: str, cfg: FixedCamConfig = FixedCamConfig()) -> tuple[np.ndarray, np.ndarray]:
    times, energy = [], []
    prev = None
    for t, frame in iter_frames(video, cfg.sample_fps, width=320):
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = cfg.roi
        roi = cv2.cvtColor(frame[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)], cv2.COLOR_BGR2GRAY)
        roi = cv2.GaussianBlur(roi, (5, 5), 0)
        if prev is not None:
            diff = cv2.absdiff(roi, prev)
            energy.append(float((diff > 18).mean()))
            times.append(t)
        prev = roi
    return np.array(times), np.array(energy)


def deliveries_fixed_camera(video: str, cfg: FixedCamConfig = FixedCamConfig()) -> pd.DataFrame:
    t, e = motion_series(video, cfg)
    if len(e) == 0:
        return pd.DataFrame()
    win = max(1, int(cfg.smooth_s * cfg.sample_fps))
    es = np.convolve(e, np.ones(win) / win, mode="same")
    med = np.median(es)
    mad = np.median(np.abs(es - med)) * 1.4826 + 1e-6
    # with a static camera the scene is often perfectly still between balls, so
    # median/MAD collapse to ~0 and any flicker would count. Floor the threshold
    # at a fraction of the strongest sustained motion in the video (deliveries are
    # the biggest regular motion events: run-up, shot, running between wickets).
    floor = cfg.floor_frac * float(np.percentile(es, 99))
    active = es > max(med + cfg.k * mad, floor)

    bursts = []
    i = 0
    while i < len(active):
        if active[i]:
            j = i
            while j + 1 < len(active) and active[j + 1]:
                j += 1
            bursts.append([t[i], t[j], float(es[i:j + 1].max())])
            i = j + 1
        else:
            i += 1
    merged = []
    for b in bursts:
        if merged and b[0] - merged[-1][1] <= cfg.merge_within:
            merged[-1][1] = b[1]
            merged[-1][2] = max(merged[-1][2], b[2])
        else:
            merged.append(b)
    merged = [b for b in merged if b[1] - b[0] >= cfg.min_burst]
    # keep the strongest burst within any min_ball_gap window
    keep = []
    for b in sorted(merged, key=lambda b: -b[2]):
        if all(abs(b[0] - k[0]) >= cfg.min_ball_gap for k in keep):
            keep.append(b)
    keep.sort()
    peak = max((b[2] for b in keep), default=1.0)
    df = pd.DataFrame([{"start": round(max(0, a - 1.0), 2), "end": round(b + 1.0, 2),
                        "duration": round(b - a + 2.0, 2),
                        "confidence": round(min(1.0, s / peak), 3), "flags": ""}
                       for a, b, s in keep])
    if not df.empty:
        df.insert(0, "delivery_idx", range(1, len(df) + 1))
    return df


def shots_table(records: list[ShotRecord]) -> pd.DataFrame:
    return pd.DataFrame([{"start": round(r.shot.start, 2), "end": round(r.shot.end, 2),
                          "duration": round(r.shot.duration, 2), "view": r.view,
                          "p_main": round(r.p_main, 3), "replay": r.replay} for r in records])

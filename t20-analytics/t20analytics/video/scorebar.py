"""Read the broadcast score bar with OCR and turn it into delivery events.

The over count on the score bar goes up after every legal ball (2.4 -> 2.5), and
the runs go up after wides / no-balls. Every confirmed change of the score state is
one delivery that was bowled shortly BEFORE the change. Replays come after the
change, so they never get mistaken for the live ball.

Pretrained OCR (EasyOCR) reads a fixed crop of the score bar. The crop is given
as fractions of the frame (y0, y1, x0, x1) and must cover the score and overs
(e.g. "PAK v IND 17-2 P 3.5 TARGET 160"); use scripts/read_deliveries.py
--preview to check it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import cv2
import numpy as np

# ICC Men's T20 World Cup 2022 graphic (centre box of the bottom bar)
DEFAULT_CROP = (0.86, 0.955, 0.37, 0.62)
MAX_OVERS = 20

SCORE_RE = re.compile(r"(\d{1,3})\s*[-/]\s*(\d{1,2})")
TARGET_RE = re.compile(r"TARGET\s*:?\s*(\d{1,3})", re.I)
OVERS_DOT_RE = re.compile(r"\b(\d{1,2})\s*[.,]\s*(\d)\b")
BARE_NUM_RE = re.compile(r"\b(\d{1,3})\b")


@dataclass
class Reading:
    t: float
    text: str
    runs: int | None = None
    wkts: int | None = None
    ball_candidates: list = field(default_factory=list)   # legal balls bowled
    target: int | None = None

    @property
    def valid(self) -> bool:
        return self.runs is not None and bool(self.ball_candidates)


def crop_scorebar(frame: np.ndarray, crop=DEFAULT_CROP, upscale: float = 3.0) -> np.ndarray:
    h, w = frame.shape[:2]
    y0, y1, x0, x1 = crop
    c = frame[int(h * y0):int(h * y1), int(w * x0):int(w * x1)]
    return cv2.resize(c, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)


def parse_scorebar_text(text: str, t: float = 0.0) -> Reading:
    """Parse OCR text such as 'PAK v IND 17-2 P 35 TARGET 160'.
    OCR sometimes drops the decimal point of the overs ('35' for 3.5), so a bare
    number gives candidates; the timeline cleaner picks the one that fits."""
    r = Reading(t=t, text=text)
    m = TARGET_RE.search(text)
    if m:
        r.target = int(m.group(1))
        text = text[:m.start()] + " " + text[m.end():]
    sm = None
    for cand in SCORE_RE.finditer(text):
        if int(cand.group(2)) <= 10:
            sm = cand
            break
    if not sm:
        return r
    r.runs, r.wkts = int(sm.group(1)), int(sm.group(2))
    rest = text[sm.end():]
    dm = OVERS_DOT_RE.search(rest)
    if dm and int(dm.group(2)) <= 6 and int(dm.group(1)) <= MAX_OVERS:
        r.ball_candidates = [int(dm.group(1)) * 6 + int(dm.group(2))]
        return r
    bm = BARE_NUM_RE.search(rest)
    if bm:
        tok = bm.group(1)
        cands = []
        if len(tok) >= 2 and int(tok[-1]) <= 6 and int(tok[:-1]) <= MAX_OVERS:
            cands.append(int(tok[:-1]) * 6 + int(tok[-1]))       # '35' -> 3.5
        if int(tok) <= MAX_OVERS:
            cands.append(int(tok) * 6)                            # '4'  -> 4.0
        r.ball_candidates = cands
    return r


class ScoreReader:
    """EasyOCR wrapper. Downloads its models (~100 MB) on first use."""

    def __init__(self, crop=DEFAULT_CROP, gpu: bool | None = None):
        import easyocr
        if gpu is None:
            try:
                import torch
                gpu = torch.cuda.is_available()
            except ImportError:
                gpu = False
        self.reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)
        self.crop = crop

    def read(self, frame: np.ndarray, t: float = 0.0) -> Reading:
        img = crop_scorebar(frame, self.crop)
        tokens = self.reader.readtext(img, detail=0, paragraph=False)
        return parse_scorebar_text(" ".join(tokens), t)


# ------------------------------------------------------------------ timeline
@dataclass
class State:
    t: float          # first time this state was seen on screen
    balls: int        # legal balls bowled in the innings
    runs: int
    wkts: int
    innings: int


def clean_timeline(readings: list[Reading], confirm: int = 2,
                   max_ball_jump: int = 3, max_run_jump: int = 13,
                   retract_reads: int = 3, retract_secs: float = 6.0) -> list[State]:
    """Turn noisy OCR readings into a sequence of confirmed score states.

    A new state is accepted only when it (a) moves forward consistently from the
    current state (balls, runs, wickets never decrease; jumps are small) and
    (b) is read `confirm` times in a row among the valid readings. A large drop in
    balls + runs together is treated as the start of a new innings.

    Retraction: a still score bar gives the same misread every time it is re-read
    (e.g. '2.0' read as '2.2'), so confirmation alone cannot catch it. If, after a
    state was accepted, a slightly *earlier* state (between the previous state and
    the current one) is read consistently (`retract_reads` times over at least
    `retract_secs`), the current state was a misread: it is dropped and replaced.
    """
    states: list[State] = []
    pending: tuple | None = None
    pending_n, pending_t = 0, 0.0
    back: tuple | None = None
    back_n, back_t = 0, 0.0

    for r in readings:
        if not r.valid:
            continue
        innings = 2 if r.target else 1
        cur = states[-1] if states else None
        prev = states[-2] if len(states) >= 2 else None
        choice = None
        for b in r.ball_candidates:
            if cur is None:
                choice = b
                break
            new_innings = innings > cur.innings or (b < cur.balls - 6 and r.runs < cur.runs)
            if new_innings:
                choice = b
                break
            if (cur.balls <= b <= cur.balls + max_ball_jump
                    and cur.runs <= r.runs <= cur.runs + max_run_jump
                    and cur.wkts <= r.wkts <= cur.wkts + 2):
                choice = b
                break
        if choice is None:
            # behind the current state but not behind the previous one: maybe the
            # current state was a misread
            if cur is not None and prev is not None and innings == cur.innings:
                for b in r.ball_candidates:
                    key = (b, r.runs, r.wkts, innings)
                    if (prev.balls <= b <= cur.balls and prev.runs <= r.runs <= cur.runs
                            and prev.wkts <= r.wkts <= cur.wkts
                            and key != (cur.balls, cur.runs, cur.wkts, cur.innings)):
                        if key == back:
                            back_n += 1
                        else:
                            back, back_n, back_t = key, 1, r.t
                        if back_n >= retract_reads and r.t - back_t >= retract_secs:
                            states.pop()
                            if key != (prev.balls, prev.runs, prev.wkts, prev.innings):
                                states.append(State(back_t, *key))
                            back, back_n = None, 0
                            pending, pending_n = None, 0
                        break
            continue
        key = (choice, r.runs, r.wkts, innings)
        back, back_n = None, 0
        if cur is not None and key == (cur.balls, cur.runs, cur.wkts, cur.innings):
            pending, pending_n = None, 0
            continue
        if key == pending:
            pending_n += 1
        else:
            pending, pending_n, pending_t = key, 1, r.t
        if pending_n >= confirm:
            states.append(State(pending_t, *pending))
            pending, pending_n = None, 0
    return states


def delivery_events(states: list[State], clip_start: float = 0.0) -> list[dict]:
    """One event per confirmed change of state. The ball was bowled inside
    [window_start, change_time]: after the previous change, before this one."""
    events = []
    for i in range(1, len(states)):
        a, b = states[i - 1], states[i]
        if b.innings != a.innings:
            continue
        balls_added = b.balls - a.balls
        events.append({
            "innings": b.innings,
            "window_start": round(a.t, 2),
            "change_time": round(b.t, 2),
            "overs_before": f"{a.balls // 6}.{a.balls % 6}",
            "overs_after": f"{b.balls // 6}.{b.balls % 6}",
            "balls_after": b.balls, "runs_after": b.runs, "wkts_after": b.wkts,
            "legal_balls_added": balls_added,
            "runs_added": b.runs - a.runs,
            "wkts_added": b.wkts - a.wkts,
            "extra_suspected": balls_added == 0,
            "multiple_balls": balls_added > 1,
        })
    # the first window starts when the first state was seen (the ball before the
    # first change may have been bowled before that, if the bar was hidden)
    if events:
        events[0]["window_start"] = round(max(clip_start, states[0].t - 45), 2)
    return events
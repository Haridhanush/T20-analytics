# T20 Post-Match Analytics – Phase 1: Match Spine

Ball-by-ball match analysis for T20 cricket from Cricsheet data. No computer vision yet:
this phase builds the per-delivery table, the win-probability model and the match-level
analysis that every later CV module plugs into.

## What it does
For any T20 match it produces:
- **Win probability** for every ball (team batting first's perspective)
- **Win probability added (WPA)** per ball, per phase and per player (batting + bowling)
- **Turning points**: the balls with the biggest win-probability swings
- **Momentum**: rolling 12-ball win-probability swing
- **Pressure index**: dot streaks, balls since boundary, recent wickets, required-rate gap
- **Phase comparison**: powerplay (1–6), middle (7–15), death (16–20): run rate, dot %, boundary %, wickets, WPA
- **Report figure**: win-probability chart, worm, Manhattan, momentum

## Setup
```bash
pip install -r requirements.txt
```

## Get the data
Download T20 JSON data from https://cricsheet.org/downloads/ and unzip it, for example:
- `t20s_json.zip` (all T20 internationals)
- `ipl_json.zip`, `bbl_json.zip`, `psl_json.zip`, … (leagues)

More matches = a better model. T20Is + IPL + BBL + other leagues together give ~10k matches.
```bash
mkdir -p data/t20 && unzip t20s_json.zip -d data/t20 && unzip ipl_json.zip -d data/t20
```

## Run
```bash
# 1. train the win-probability model (prints log loss, Brier score, calibration table)
python scripts/train_winprob.py --data data/t20 --out models/winprob.joblib

# 2. analyse a match
python scripts/analyze_match.py --match data/t20/<match_id>.json --model models/winprob.joblib
```
Outputs go to `reports/<match_id>/`: `report.png`, `deliveries.csv`, `phases.csv`,
`turning_points.csv`, `players.csv`.

### Testing without real data
```bash
python scripts/make_synthetic.py --n 2000 --out data/synthetic
python scripts/train_winprob.py --data data/synthetic
python scripts/analyze_match.py --match data/synthetic/syn00042.json
```
Synthetic matches come from a crude simulator: they test the pipeline, but the
numbers mean nothing about real cricket.

## Project layout
```
t20analytics/
  parser.py     Cricsheet JSON -> per-delivery table with match state before/after each ball
  winprob.py    win-probability model (two bagged, monotonic gradient-boosting models)
  analysis.py   phases, momentum, pressure, turning points, player WPA, over summary
  plots.py      match report figure
scripts/
  train_winprob.py, analyze_match.py, make_synthetic.py
```

## Model notes
- Separate models per innings. Innings 1: runs, wickets, balls left. Innings 2: runs
  needed, wickets, balls left, target, required rate.
- **Monotonic constraints** (more runs needed → lower chase probability, etc.) stop the
  curve from doing things that make no cricketing sense.
- **Bagging by match** (5 models, each on a bootstrap sample of whole matches) smooths
  the step-shaped output of tree models.
- Train/test split is **by match**, not by ball. Balls from the same match are
  correlated, so a split by ball would leak results.
- Training uses only full 20-over matches with a winner. Skipped: ties, no-results,
  DLS/rain-rule results, and any match **curtailed** in the ball-by-ball data
  (reduced chase target overs, 1st innings stopped early without being all out,
  chase stopped before a result, missing innings). This also catches games shortened
  before the start, which Cricsheet still lists as 20-over matches.
- Exact values are used at terminal states (chase complete, all out, last ball).

## Known limitations & next improvements
- Rain-shortened (DLS) matches are excluded from training, and their analysis uses the revised target only roughly.
- No venue/era/team-strength features yet. Adding a venue par score
  (rolling average first-innings total at the venue) is the best next feature.
- Scoring changed a lot after ~2023 (Impact Player rule in IPL, higher totals):
  weight recent seasons more, or train per competition.
- WPA credits the striker for every ball, including run-outs of the non-striker.
- The last ball of innings 1 and the first ball of innings 2 come from different
  models, so the curve can jump slightly at the break.

## Next phases
2. Video processing: view classification, delivery detection
3. Video ↔ data sync via scoreboard OCR (fills `video_start_ts` / `video_end_ts`)
4. CV features per ball (line/length, shot type), added as columns of `deliveries.csv`

---

# Phase 2: Video Processing – Finding Deliveries

Turns a match video into a list of deliveries with start/end timestamps, ready to be
matched to the ball-by-ball data in phase 3.

## How it works
**Broadcast mode** (TV footage, many cameras)
1. **Shot detection:** sample frames at 5 fps and find camera cuts with colour-histogram
   differences against an adaptive, capped threshold (`video/shots.py`).
2. **View classification:** label every frame as `main` (the pitch camera every ball is
   shown from), `field`, `closeup`, `crowd`, `graphics` or `other` (`video/views.py`).
   - A trained classifier (gradient boosting on colour/layout/edge features, no GPU needed), or
   - a no-training heuristic (green field + narrow light-brown pitch strip) to get started.
3. **Delivery = main-view shot** of plausible length, trimmed to the frames that really
   show the main view (`video/deliveries.py`).
4. **Replay removal:**
   - the broadcaster's **replay-logo wipe** (template matching): a main shot right after
     a wipe, or right before one shortly after a live ball, is a replay;
   - a backup rule: a candidate closer to the previous ball than half the typical
     spacing (capped at 18 s) is dropped, since the live ball always comes first.

**Fixed mode** (your own footage, one static camera behind the bowler): no cuts, so
deliveries are bursts of motion (run-up + shot) in the pitch area, separated by quiet periods.

## Workflow for real broadcast footage
```bash
# 1. sample frames from 3+ matches of the SAME broadcaster, pre-sorted by the heuristic
python scripts/extract_frames.py --videos m1.mp4 m2.mp4 m3.mp4 --every 3 --out labels/
#    -> sort labels/_unsorted into field/ closeup/ crowd/ graphics/ other/, check main/
#       (300-800 frames is a good start; ~1 hour of clicking)

# 2. train the view classifier (cross-validated by video)
python scripts/train_view_classifier.py --labels labels/ --out models/view_clf.joblib

# 3. crop the replay logo from one full-size frame of the wipe -> logo.png

# 4. detect deliveries
python scripts/detect_deliveries.py --video match.mp4 --view-model models/view_clf.joblib \
    --replay-logo logo.png --cricsheet data/t20/<match_id>.json --clips

# 5. measure accuracy on one hand-labelled match (CSV with start,end,live_ball)
python scripts/eval_deliveries.py --pred reports/match/video/deliveries.csv --truth truth.csv
```
Own footage: `python scripts/detect_deliveries.py --video club.mp4 --mode fixed`

Outputs (`reports/<video>/video/`): `deliveries.csv`, `shots.csv`, `contact_sheet.jpg`
(one thumbnail per detected ball for a quick visual check), `clips/` (with `--clips`).

## Test results on synthetic video
`scripts/make_synthetic_video.py` draws a crude fake broadcast with known ground truth
(views, replays with and without logo, ~40 s between balls). Classifier trained on 2
videos, tested on a third (30 balls):

| Setup | Precision | Recall | Start error |
|---|---|---|---|
| Heuristic only + replay logo | 0.65 | 0.67 | 0.3 s |
| Trained classifier, no logo | 0.68 | 1.00 | 0.1 s |
| **Trained classifier + replay logo** | **1.00** | **1.00** | **0.1 s** |
| Fixed-camera mode (20 balls) | 1.00 | 1.00 | 0.7 s |

Synthetic frames are far cleaner than real TV, so expect lower numbers on real footage.
The ranking is what carries over: **train the classifier on your broadcaster, and use
the replay logo.** Without the logo, most replays get through as extra "deliveries".

## Known limitations
- Dissolve/fade transitions can be missed by the cut detector (the main-view trimming
  covers most of the damage).
- Replays without a logo wipe that come >~15 s after the live ball are not removed;
  phase 3 (matching to Cricsheet) will catch most of them.
- Highlights packages skip most balls; detected/expected will be far below 100%.
- The classifier is broadcaster-specific: retrain (or add labelled frames) for a new
  broadcaster, league or season graphics package.

---

# Phase 2b: Delivery detection with pretrained models (recommended)

Simpler than the view-classifier route: **no labelling or training needed.**

1. **Score bar OCR** (EasyOCR, pretrained): the over count goes up after every legal
   ball and the runs go up after wides / no-balls. Each confirmed change of the score
   is one delivery, bowled between the previous change and this one. Replays come
   *after* the change, so they are never mistaken for the live ball.
2. **Pitch camera = small people + a pitch strip.** Person detection (YOLO11,
   COCO-pretrained) rejects close-ups (someone large in frame). A training-free pitch
   check (`video/pitch.py`) rejects outfield, boundary and stadium shots: in the pitch
   camera the centre strip is clearly lighter and less saturated than the grass next
   to it. On 34 real thumbnails (Ind v Pak 2022) it separated all 25 pitch-camera
   frames from all 9 other shots.
3. **Camera cuts** snap the delivery start to the exact shot boundary.
4. **Cricsheet linking** by the score after the ball (innings, runs, wickets, legal
   balls) gives the over.ball, batter, bowler, runs and wicket for every clip.
   This is most of phase 3.

```bash
# 1. check the score-bar crop + OCR on a few frames (fast)
python scripts/read_deliveries.py --video test_5overs.mp4 --preview --at 60 300 600
# 2. full run
python scripts/read_deliveries.py --video test_5overs.mp4 --cricsheet data/t20/<id>.json --clips
# 3. accuracy against hand-labelled truth
python scripts/eval_deliveries.py --pred reports/test_5overs/score/deliveries.csv --truth truth.csv
```
The default crop fits the ICC Men's T20 World Cup 2022 graphic. For another broadcaster,
set `--crop Y0 Y1 X0 X1` (fractions of the frame) so the red box in the preview covers
the score and overs.

**Speed:** about real time on a 2-core CPU at 4 samples/s. Use a GPU runtime in Colab,
or `--fps 2` to halve it.

**Test:** a 4.4-minute video built from 3 real broadcast frames with a redrawn,
changing score bar (9 balls incl. 2 wides, a four, a six, a wicket; replays with the
bar hidden): 9/9 found, 0 false, 0.12 s start error, 9/9 linked to Cricsheet.
Real footage will be harder; measure it with `eval_deliveries.py`.

**Score-bar quirks handled** (seen on real footage): runs tick up one at a time as the
batters run, and a wicket can appear a moment before the over count. Score changes less
than 12 s apart are merged into one ball (a real wide is only re-bowled 20+ s later).
A multi-ball jump (bar hidden) is split into one row per ball. A jump at the very start
of a clip is dropped.

**First real run (Ind v Pak 2022, overs 1.3-6.0, before these fixes):** 34 detections, 9
wrong clips; the 34 raw score changes replayed through the new merging give exactly the
27 balls of overs 1.4-6.0, with runs per ball matching Cricsheet.

**Limitations**
- If the score bar is hidden for a long stretch (ad break, review), two balls can
  merge into one event (flagged `score_jumped_more_than_one_ball`).
- The pitch-camera rule uses people sizes only; a bowler very close to the camera, or a
  wide shot of fielders, can fool it. Pitch detection (next step) will make it stricter.
- OCR misreads are filtered (scores only go up, by small steps, and must be read twice).

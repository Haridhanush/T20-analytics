"""Static match-report figure (matplotlib)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TEAM1 = "#257de0"     # categorical slot 1 (blue)
TEAM2 = "#f47230"     # categorical slot 2 (orange)
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
PHASE_BG = {"powerplay": "#f5f5f5", "middle": "#ffffff", "death": "#f5f5f5"}


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, fontweight="bold", pad=10)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def match_report_figure(df: pd.DataFrame, overs: pd.DataFrame, tp: pd.DataFrame,
                        meta: dict, out_path: str):
    team1 = df.loc[df["innings"] == 1, "batting_team"].iloc[0]
    team2 = df.loc[df["innings"] == 1, "bowling_team"].iloc[0]
    x = np.arange(len(df))
    inn2_start = int(np.argmax(df["innings"].to_numpy() == 2)) if (df["innings"] == 2).any() else len(df)

    fig = plt.figure(figsize=(14, 12), facecolor="white")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.3, 1, 1], hspace=0.45, wspace=0.18)
    title = f"{team1} vs {team2}"
    sub = " · ".join(str(s) for s in [meta.get("event"), meta.get("venue"), meta.get("date")] if s)
    result = f"Winner: {meta['winner']}" if meta.get("winner") else (meta.get("result") or "")
    fig.suptitle(title, x=0.06, y=0.995, ha="left", fontsize=17, fontweight="bold", color=TEXT)
    fig.text(0.06, 0.945, f"{sub}   |   {result}", fontsize=10, color=TEXT2)

    # ---- 1. win probability ----
    ax = fig.add_subplot(gs[0, :])
    _style(ax, f"Win probability – {team1} (batting first) vs {team2} (chasing)")
    for (inn, ph), seg in df.groupby(["innings", "phase"], sort=False):
        ax.axvspan(seg.index.min() - df.index.min() - 0.5, seg.index.max() - df.index.min() + 0.5,
                   color=PHASE_BG[ph], zorder=0, lw=0)
    ax.axhline(50, color=TEXT2, lw=0.8, ls=(0, (3, 3)))
    ax.axvline(inn2_start - 0.5, color=TEXT2, lw=1)
    wp = df["wp_after"].to_numpy() * 100
    # colour the area between the curve and 50%: team1 ahead above, team2 ahead below
    ax.fill_between(x, wp, 50, where=wp >= 50, interpolate=True, color=TEAM1, alpha=0.30, lw=0)
    ax.fill_between(x, wp, 50, where=wp <= 50, interpolate=True, color=TEAM2, alpha=0.30, lw=0)
    # the line itself, split into segments coloured by who is ahead
    xi, yi = [x[0]], [wp[0]]
    for i in range(1, len(x)):
        a, b = wp[i - 1], wp[i]
        if (a - 50) * (b - 50) < 0:                       # crosses 50: add the crossing point
            t = (50 - a) / (b - a)
            xi.append(x[i - 1] + t); yi.append(50.0)
        xi.append(x[i]); yi.append(b)
    xi, yi = np.array(xi), np.array(yi)
    ax.plot(xi, np.where(yi >= 50, yi, np.nan), color=TEAM1, lw=2)
    ax.plot(xi, np.where(yi <= 50, yi, np.nan), color=TEAM2, lw=2)
    for yy, team, col, arrow in [(0.75, team1, TEAM1, "▲"), (0.25, team2, TEAM2, "▼")]:
        ax.text(1.008, yy, "■", transform=ax.transAxes, ha="left", va="center",
                fontsize=11, color=col)
        ax.text(1.022, yy, f"{arrow} {team}\nahead", transform=ax.transAxes, ha="left",
                va="center", fontsize=9, color=TEXT, fontweight="bold", linespacing=1.2)
    wk = df["is_wicket"].to_numpy()
    ax.scatter(x[wk], wp[wk], s=46, facecolor=TEXT, edgecolor="white", lw=2, zorder=5)
    # numbered markers for the top 3 turning points, explained in a key
    pos = {lab_inn: i for i, lab_inn in enumerate(zip(df["label"], df["innings"]))}
    key = []
    for k, (_, r) in enumerate(tp.head(3).iterrows(), start=1):
        i = pos.get((r["label"], r["innings"]))
        if i is None:
            continue
        y = wp[i]
        ax.annotate(str(k), xy=(i, y), xytext=(0, 14 if y < 85 else -18),
                    textcoords="offset points", ha="center", va="center", fontsize=8,
                    color="white", fontweight="bold",
                    bbox=dict(boxstyle="circle,pad=0.25", fc=TEXT, ec="white", lw=1.5))
        key.append(f"{k}  inns {r['innings']} · {r['label']} · {r['event']} · "
                   f"{r['wpa_team1']:+.0f} pts for {team1}")
    if key:
        ax.text(0.005, 0.97, "Biggest swings\n" + "\n".join(key), transform=ax.transAxes,
                va="top", fontsize=8, color=TEXT, linespacing=1.5,
                bbox=dict(fc="white", ec=GRID, boxstyle="round,pad=0.5", alpha=0.92))
    ax.set_ylim(0, 100)
    ax.set_xlim(-1, len(df))
    ax.set_ylabel("%", color=TEXT2)
    ax.set_xticks([inn2_start / 2, inn2_start + (len(df) - inn2_start) / 2])
    ax.set_xticklabels([f"1st innings – {team1} batting", f"2nd innings – {team2} chasing"])
    ax.text(1.0, -0.13, f"y-axis = {team1}'s chance; {team2}'s chance = 100 − y  ·  "
            "dots = wickets  ·  grey bands = powerplay / death", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color=TEXT2)

    # ---- 2. worm ----
    ax = fig.add_subplot(gs[1, 0])
    _style(ax, "Worm – cumulative runs")
    ends = []
    for inn, col in [(1, TEAM1), (2, TEAM2)]:
        o = overs[overs["innings"] == inn]
        if o.empty:
            continue
        xs = np.r_[0, o["over"].to_numpy() + 1]
        ys = np.r_[0, o["cum_runs"].to_numpy()]
        ax.plot(xs, ys, color=col, lw=2, label=o["batting_team"].iloc[0])
        w = o[o["wickets"] > 0]
        ax.scatter(w["over"] + 1, w["cum_runs"], s=40, facecolor=col, edgecolor="white", lw=2, zorder=5)
        ends.append((xs[-1], ys[-1]))
    # end-of-innings totals, nudged apart if they would collide
    if len(ends) == 2 and abs(ends[0][1] - ends[1][1]) < 8:
        hi = 0 if ends[0][1] >= ends[1][1] else 1
        offs = {hi: 5, 1 - hi: -5}
    else:
        offs = {0: 0, 1: 0}
    for k, (ex, ey) in enumerate(ends):
        ax.text(ex + 0.4, ey + offs[k], f"{ey}", color=TEXT, fontsize=9, va="center")
    ax.set_xlim(0, 21.8)
    ax.set_xlabel("over", color=TEXT2)
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    # ---- 3. Manhattan ----
    ax = fig.add_subplot(gs[1, 1])
    _style(ax, "Manhattan – runs per over")
    wdt = 0.38
    for inn, col, off in [(1, TEAM1, -wdt / 2 - 0.02), (2, TEAM2, wdt / 2 + 0.02)]:
        o = overs[overs["innings"] == inn]
        if o.empty:
            continue
        ax.bar(o["over"] + 1 + off, o["runs"], width=wdt, color=col,
               label=o["batting_team"].iloc[0])
        w = o[o["wickets"] > 0]
        ax.scatter(w["over"] + 1 + off, w["runs"] + 1.2, marker="v", s=30, color=TEXT, zorder=5)
    ax.set_xticks(range(1, 21, 2))
    ax.set_xlabel("over  (▼ = wicket in over)", color=TEXT2)
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    # ---- 4. momentum ----
    ax = fig.add_subplot(gs[2, :])
    _style(ax, "Momentum – win-probability swing over last 12 balls")
    m = df["momentum"].to_numpy() * 100
    ax.bar(x, np.where(m > 0, m, 0), width=1.0, color=TEAM1, label=f"towards {team1}")
    ax.bar(x, np.where(m < 0, m, 0), width=1.0, color=TEAM2, label=f"towards {team2}")
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.axvline(inn2_start - 0.5, color=TEXT2, lw=1)
    ax.set_xlim(-1, len(df))
    ax.set_xticks([])
    ax.set_ylabel("pts", color=TEXT2)
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

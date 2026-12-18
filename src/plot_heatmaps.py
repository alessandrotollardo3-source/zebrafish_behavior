"""
Bout-frequency heatmaps, fed vs unfed, from Megabouts (BehaviorScreen) bouts.csv files.
No statistics. Each figure has three panels: fed, unfed, unfed - fed.

  heatmap_by_side.png               rows = bout category x turn direction (left / right)
                                    columns = pause, then prey size x prey side ("0.1 mm, left")
  heatmap_by_side_time_windows.png  as above, each column split into 0-5, 5-10 and 10-20 s
                                    from the start of the window (like BehaviorScreen's plot)
  heatmap_ipsi_contra.png           rows = bout category x direction relative to the prey
                                    (ipsi = toward the side where the prey starts, contra = away);
                                    same columns as heatmap_by_side.png

Windows: each 20 s prey presentation, and the first 20 s after each presentation (pause).
In the pause, ipsi/contra refer to the side of the presentation that has just ended.
Frequency: per fish, bouts of that category and direction in the column's windows divided by
their total time; then mean across fish.
Bouts and fish are filtered as in analyze_fed_unfed.py (proba > 0.5, no heading_flip,
capture swims removed).

Usage (the script must stay in the same folder as analyze_fed_unfed.py):
    python src/plot_heatmaps.py --input day1/bouts.csv day2/bouts.csv --out results/run_name
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_fed_unfed import (CATEGORY_NAMES, EXCLUDE_CATEGORIES, PRESENTATION_S,  # noqa: E402
                               build_schedule, load_bouts)

SHORT = ["AS", "S1", "S2", "SCS", "LCS", "BS", "JT", "HAT", "RT", "SAT", "O", "LLC", "SLC"]
CATS = [i for i in range(len(CATEGORY_NAMES)) if i not in EXCLUDE_CATEGORIES]

# Side conventions.
# Prey: in the ZebVR protocol an arc starting at -20 deg is in the fish's left visual field,
# +20 deg in the right one.
PREY_LEFT_SIGN = -1
# Bout: BehaviorScreen labels sign -1 as LEFT. Consistent with the prey convention above: a turn
# toward the prey (ipsi) has the same sign as the prey arc.
BOUT_LEFT_SIGN = -1

PAUSE_S = 20.0                                  # first 20 s after each presentation
TIME_SPLITS = [(0, 5), (5, 10), (10, 20)]       # sub-windows for the time-window figure (s)
VMAX = 0.3                                      # top of the frequency colour scale (bouts per s)


def _style():
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


# ---------------------------------------------------------------- windows and bouts
def windows(schedule):
    """Prey presentations and the pause right after each one."""
    side = np.where(schedule["prey_side_sign"] == PREY_LEFT_SIGN, "left", "right")
    prey = schedule.assign(kind="prey", start=schedule["onset_s"], side=side, dur=PRESENTATION_S)
    pause = schedule.assign(kind="pause", start=schedule["onset_s"] + PRESENTATION_S, side=side, dur=PAUSE_S)
    return pd.concat([prey, pause], ignore_index=True)[
        ["kind", "start", "dur", "prey_diameter_mm", "side", "prey_side_sign"]]


def bouts_in_windows(df, win):
    parts = []
    for _, w in win.iterrows():
        sel = df[(df["time_start"] >= w["start"]) & (df["time_start"] < w["start"] + w["dur"])]
        parts.append(sel.assign(kind=w["kind"], prey_diameter_mm=w["prey_diameter_mm"], side=w["side"],
                                prey_side_sign=w["prey_side_sign"], t=sel["time_start"] - w["start"]))
    b = pd.concat(parts, ignore_index=True)
    b = b[b["category"].isin(CATS)].copy()
    b["turn"] = np.where(b["sign"] == BOUT_LEFT_SIGN, "left", "right")
    b["rel"] = np.where(b["sign"] == b["prey_side_sign"], "ipsi", "contra")
    return b


# ---------------------------------------------------------------- columns
def _fmt(s):
    return f"{s:g} mm"


def columns(sizes, split_time):
    """List of (label, kind, size or None, side or None, t0, t1)."""
    spans = TIME_SPLITS if split_time else [(0, None)]
    def lab(base, t0, t1):
        return base if not split_time else f"{base}, {t0}–{t1} s"
    cols = [(lab("pause", t0, t1), "pause", None, None, t0, t1) for t0, t1 in spans]
    for s in sizes:
        for side in ("left", "right"):
            cols += [(lab(f"{_fmt(s)}, {side}", t0, t1), "prey", s, side, t0, t1) for t0, t1 in spans]
    return cols


def column_of_bouts(b, cols):
    """Column label for each bout (NaN if it falls in none)."""
    lab = pd.Series(np.nan, index=b.index, dtype=object)
    for label, kind, s, side, t0, t1 in cols:
        m = (b["kind"] == kind) & (b["t"] >= t0)
        if t1 is not None:
            m &= b["t"] < t1
        if kind == "prey":
            m &= np.isclose(b["prey_diameter_mm"], s) & (b["side"] == side)
        lab[m] = label
    return lab


def column_time(win, cols):
    """Total observation time (s) behind each column, the same for every fish."""
    t = {}
    for label, kind, s, side, t0, t1 in cols:
        w = win[win["kind"] == kind]
        if kind == "prey":
            w = w[np.isclose(w["prey_diameter_mm"], s) & (w["side"] == side)]
        t[label] = len(w) * ((t1 if t1 is not None else w["dur"].iloc[0]) - t0)
    return pd.Series(t)


# ---------------------------------------------------------------- matrices
def rate_matrices(b, win, fish_info, cols, row_mode):
    """Mean across fish of bouts per s; rows = category x (turn: left/right | rel: ipsi/contra)."""
    levels = ("left", "right") if row_mode == "turn" else ("ipsi", "contra")
    rows = [(c, lv) for c in CATS for lv in levels]
    labels = [c[0] for c in cols]
    b = b.assign(col=column_of_bouts(b, cols)).dropna(subset=["col"])
    t_col = column_time(win, cols)[labels].values
    out = {}
    for cond in ("fed", "unfed"):
        fish = fish_info.loc[fish_info["condition"] == cond, "fish"]
        n = (b[b["fish"].isin(fish)].groupby(["fish", "category", row_mode, "col"]).size()
               .unstack("col", fill_value=0).reindex(columns=labels, fill_value=0))
        full = pd.MultiIndex.from_tuples([(f, c, lv) for f in fish for c, lv in rows])
        rate = (n / t_col).reindex(full, fill_value=0.0)
        out[cond] = rate.groupby(level=[1, 2]).mean().reindex(rows).values
    return out, [f"{SHORT[c]} {lv}" for c, lv in rows], labels


# ---------------------------------------------------------------- figure
def plot_three(mats, row_labels, col_labels, n_fish, fname, pause_cols, group_every, vertical=False):
    """fed, unfed, unfed - fed. White lines between categories, after the pause and between
    stimulus groups; fed and unfed share one colour scale."""
    _style()
    diff = mats["unfed"] - mats["fed"]
    dmax = np.nanmax(np.abs(diff))
    n_cols = len(col_labels)
    if vertical:
        fig, axes = plt.subplots(3, 1, figsize=(12, 15), sharex=True, layout="constrained")
    else:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), sharey=True, layout="constrained")
    titles = [f"fed (n = {n_fish.get('fed', 0)} fish)", f"unfed (n = {n_fish.get('unfed', 0)} fish)",
              "unfed − fed"]
    for i, (ax, data, title) in enumerate(zip(axes, [mats["fed"], mats["unfed"], diff], titles)):
        is_diff = i == 2
        im = ax.imshow(data, aspect="auto", interpolation="nearest",
                       cmap="RdBu_r" if is_diff else "inferno",
                       vmin=-dmax if is_diff else 0, vmax=dmax if is_diff else VMAX)
        line = "#BBBBBB" if is_diff else "white"
        for y in np.arange(2, data.shape[0], 2) - 0.5:
            ax.axhline(y, color=line, lw=0.5)
        ax.axvline(pause_cols - 0.5, color="#444444" if is_diff else "white", lw=1.0)
        for x in np.arange(pause_cols + group_every, n_cols, group_every) - 0.5:
            ax.axvline(x, color=line, lw=0.4)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_yticks(range(len(row_labels)), row_labels)
        if not vertical or i == 2:
            ax.set_xticks(range(n_cols), col_labels, rotation=90 if vertical else 60,
                          ha="center" if vertical else "right", rotation_mode="default" if vertical else "anchor")
        if vertical or i > 0:
            cb = fig.colorbar(im, ax=ax, fraction=0.03 if vertical else 0.05, pad=0.01 if vertical else 0.03)
            cb.ax.tick_params(labelsize=7)
            cb.set_label("unfed − fed (bouts per s)" if is_diff else "bouts per s", fontsize=8)
    if vertical:
        for ax in axes:
            ax.set_ylabel("bout category")
    else:
        axes[0].set_ylabel("bout category")
    fig.supxlabel("epoch (dot diameter, side where the stimulus starts)", fontsize=9)
    fig.savefig(fname)
    plt.close(fig)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="+", required=True, help="one or more bouts.csv files")
    ap.add_argument("--exclude", default=None, help="CSV with a 'fish' column listing fish to exclude")
    ap.add_argument("--out", required=True, help="output folder")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df, fish_info, log = load_bouts(args.input, args.exclude)
    schedule = build_schedule(df)
    sizes = sorted(schedule["prey_diameter_mm"].unique())
    win = windows(schedule)
    b = bouts_in_windows(df, win)
    n_fish = fish_info["condition"].value_counts().to_dict()

    figures = [  # name, row mode, split time, vertical layout
        ("heatmap_by_side", "turn", False, False),
        ("heatmap_by_side_time_windows", "turn", True, True),
        ("heatmap_ipsi_contra", "rel", False, False),
    ]
    for name, row_mode, split, vertical in figures:
        cols = columns(sizes, split)
        mats, rows, labels = rate_matrices(b, win, fish_info, cols, row_mode)
        plot_three(mats, rows, labels, n_fish, out / f"{name}.png",
                   pause_cols=len(TIME_SPLITS) if split else 1,
                   group_every=len(TIME_SPLITS) if split else 2, vertical=vertical)
        for cond in ("fed", "unfed"):
            pd.DataFrame(mats[cond], index=rows, columns=labels).to_csv(out / f"{name}_{cond}.csv")

    print("\n".join(log))
    print(f"Heatmaps written to {out.resolve()}")


if __name__ == "__main__":
    main()

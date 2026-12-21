"""
Fed vs unfed analysis of Megabouts (BehaviorScreen) bouts.csv files.

Two behaviours are analysed during the virtual prey presentations:
  - ipsilateral J-turns  (turn toward the side of prey onset: approach / hunting)
  - contralateral routine turns (turn away from the side of prey onset: avoidance)

For each behaviour, two analyses:
  1. Count per prey size: rate per fish and prey size (2 presentations x 20 s), compared between
     conditions with a Poisson GEE (fish as cluster, prey size and recording day as covariates);
     unfed/fed rate ratio overall and per size (Benjamini-Hochberg over the 7 sizes).
  2. Time course within the 20 s presentation: rate per fish in 2 s bins (14 presentations summed),
     compared with a Poisson GEE with a condition x time interaction (time as continuous), plus
     unfed/fed per bin (time as categorical, Benjamini-Hochberg over the 10 bins).
     Time course figures are drawn in 0.5 s bins with Gaussian smoothing (pooled and per prey size).

Usage (from the repo folder, in the conda env of environment.yml):

    python src/analyze_fed_unfed.py --input day1/bouts.csv day2/bouts.csv --out results/run_name
    (optional: --exclude config/excluded_fish.csv)

Fish = one value of the `file` column; condition (WTfed / WTunfed) and recording date are read
from that name. Bouts kept: classifier probability > 0.5, no head/tail inversion (heading_flip),
capture swims removed (categories 3, 4).
Prey presentations follow the fixed ZebVR protocol: 600 s dark baseline, then for each prey size
one 20 s presentation at 600 + 100k s and one at 640 + 100k s; size and side are read from the data.
"""

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

# ---------------------------------------------------------------- settings
PROBA_MIN = 0.5               # same filter as BehaviorScreen heatmaps
EXCLUDE_HEADING_FLIP = True   # drop bouts with head/tail inversion in tracking
# Removed after classification, NOT with Megabouts' exclude_CS=True: that option sets the
# capture-swim logits to -inf, so those bouts would be reassigned to another category.
EXCLUDE_CATEGORIES = [3, 4]   # short and long capture swim

BASELINE_END_S = 600.0
PRESENTATION_S = 20.0
PREY_STIM_CODE = 6
SIZE_BLOCK_S = 100.0
N_SIZES = 7
SECOND_SIDE_DELAY_S = 40.0
TIME_BIN_S = 2.0              # bin width for the time course
TIME_BIN_BY_SIZE_S = 0.5      # bin width for the time course figures by prey size
SMOOTH_SIGMA_S = 0.75         # Gaussian smoothing (SD) of each fish's curve in those figures

# Megabouts category order (index = value in the `category` column)
CATEGORY_NAMES = [
    "approach_swim", "slow1", "slow2", "short_capture_swim", "long_capture_swim",
    "burst_swim", "J_turn", "high_angle_turn", "routine_turn", "spot_avoidance_turn",
    "O_bend", "long_latency_C_start", "short_latency_C_start",
]

# behaviour key: (category, side relative to prey, label for figures, file stem)
BEHAVIOURS = {
    "jturn_ipsi": (CATEGORY_NAMES.index("J_turn"), "ipsi",
                   "Ipsilateral J-turns per s", "jturn_ipsi"),
    "rt_contra": (CATEGORY_NAMES.index("routine_turn"), "contra",
                  "Contralateral routine turns per s", "routine_turn_contra"),
}

FED_COLOR, UNFED_COLOR = "#ED1C24", "#22AAE1"  # as in Zaupa et al. 2024, Neuron (fed red, not fed blue)

# Top of the y axis in the prey size figures (None = all points in range). Fish above it are drawn as
# triangles on the top edge; means, SEM and statistics always include them.
RATE_AXIS_MAX = {"jturn_ipsi": 0.6, "rt_contra": 0.6}

# test names in stats_tests.csv, also used to annotate the figures
TEST_OVERALL = "GEE Poisson, unfed/fed, all sizes"
TEST_SIZE_INTERACTION = "GEE Poisson, condition x size interaction"
TEST_TIME_INTERACTION = "GEE Poisson time course, condition x time (ratio per s)"

GROUPS = [("fed", FED_COLOR, "o"), ("unfed", UNFED_COLOR, "s")]


# ---------------------------------------------------------------- loading
def parse_fish_name(name):
    """Condition and date from e.g. '03_08dpf_WTunfed5_Fri_04_Dec_2026_13h48min30sec_fish_1'."""
    m_cond = re.search(r"WT(unfed|fed)", name)
    m_date = re.search(r"_(\d{2}_[A-Za-z]{3}_\d{4})_", name)
    if m_cond is None or m_date is None:
        raise ValueError(f"Cannot read condition/date from fish name: {name}")
    return {"condition": m_cond.group(1), "day": m_date.group(1)}


def load_bouts(paths, exclude_path=None):
    df = pd.concat([pd.read_csv(p, low_memory=False) for p in paths], ignore_index=True)
    df = df.rename(columns={"file": "fish"})
    fish_info = pd.DataFrame([{"fish": f, **parse_fish_name(f)} for f in df["fish"].unique()])
    n_fish_all = len(fish_info)

    if exclude_path:
        excluded = pd.read_csv(exclude_path)["fish"].astype(str).str.strip().tolist()
        unknown = set(excluded) - set(fish_info["fish"])
        if unknown:
            print(f"WARNING: {len(unknown)} excluded fish not found in the data: {sorted(unknown)}")
        fish_info = fish_info[~fish_info["fish"].isin(excluded)]

    n_all = len(df)
    df = df[df["fish"].isin(fish_info["fish"]) & (df["proba"] > PROBA_MIN)]
    n_flip = int(df["heading_flip"].astype(bool).sum())
    if EXCLUDE_HEADING_FLIP:
        df = df[~df["heading_flip"].astype(bool)]
    n_cat = int(df["category"].isin(EXCLUDE_CATEGORIES).sum())
    df = df[~df["category"].isin(EXCLUDE_CATEGORIES)].merge(fish_info, on="fish", how="left")

    log = [
        f"Input files: {', '.join(str(p) for p in paths)}",
        f"Fish in data: {n_fish_all}; excluded by list: {n_fish_all - len(fish_info)}; kept: {len(fish_info)}",
        f"Kept fish per condition: {fish_info['condition'].value_counts().to_dict()}",
        f"Kept fish per day: {fish_info.groupby(['day', 'condition']).size().to_dict()}",
        f"Bouts: {n_all} in data; after proba > {PROBA_MIN}: {n_flip} with heading_flip "
        f"{'removed' if EXCLUDE_HEADING_FLIP else 'kept'}; {n_cat} capture swims removed; {len(df)} analysed",
    ]
    return df, fish_info, log


# ---------------------------------------------------------------- protocol
def build_schedule(df):
    """One row per prey presentation: onset, prey diameter, side of onset."""
    prey = df[df["stim"] == PREY_STIM_CODE]
    rows = []
    for k in range(N_SIZES):
        for onset in (BASELINE_END_S + k * SIZE_BLOCK_S,
                      BASELINE_END_S + k * SIZE_BLOCK_S + SECOND_SIDE_DELAY_S):
            sel = prey[np.isclose(prey["stim_start_time"], onset, atol=1.0)]
            if sel.empty:
                raise ValueError(f"No prey bouts at onset {onset} s: cannot read size/side.")
            if sel["prey_radius_mm"].nunique() > 1 or sel["prey_arc_start_deg"].nunique() > 1:
                print(f"WARNING: presentation at {onset} s differs across fish; using the most common.")
            radius = sel["prey_radius_mm"].mode().iloc[0]
            start_deg = sel["prey_arc_start_deg"].mode().iloc[0]
            rows.append({"presentation": len(rows), "onset_s": onset,
                         "prey_diameter_mm": round(2 * radius, 3),
                         "prey_side_sign": int(np.sign(start_deg))})
    return pd.DataFrame(rows)


def prey_bouts(df, schedule):
    """Bouts that start during a prey presentation, with presentation, time from onset and side."""
    parts = []
    for _, p in schedule.iterrows():
        sel = df[(df["time_start"] >= p["onset_s"]) & (df["time_start"] < p["onset_s"] + PRESENTATION_S)]
        parts.append(sel.assign(presentation=p["presentation"], t=sel["time_start"] - p["onset_s"],
                                prey_diameter_mm=p["prey_diameter_mm"],
                                ipsi=sel["sign"] == p["prey_side_sign"]))
    return pd.concat(parts, ignore_index=True)


def select_behaviour(pb, key):
    cat, side, _, _ = BEHAVIOURS[key]
    sel = pb[pb["category"] == cat]
    return sel[sel["ipsi"]] if side == "ipsi" else sel[~sel["ipsi"]]


# ---------------------------------------------------------------- counts
def counts_per_size(b, fish_info, schedule):
    """Count per fish x prey size (2 presentations summed, 40 s), zeros included."""
    grid = fish_info.merge(pd.DataFrame({"prey_diameter_mm": sorted(schedule["prey_diameter_mm"].unique())}),
                           how="cross")
    c = b.groupby(["fish", "prey_diameter_mm"]).size().rename("count").reset_index()
    out = grid.merge(c, on=["fish", "prey_diameter_mm"], how="left").fillna({"count": 0})
    n_pres = schedule.groupby("prey_diameter_mm").size()
    out["exposure_s"] = out["prey_diameter_mm"].map(n_pres) * PRESENTATION_S
    return out


def counts_per_time_bin(b, fish_info, schedule, bin_s=TIME_BIN_S):
    """Count per fish x presentation x time bin, zeros included."""
    n_bins = int(round(PRESENTATION_S / bin_s))
    b = b.assign(bin=np.clip((b["t"] // bin_s).astype(int), 0, n_bins - 1))
    c = b.groupby(["fish", "presentation", "bin"]).size().rename("count").reset_index()
    grid = (fish_info.merge(schedule[["presentation", "prey_diameter_mm"]], how="cross")
                     .merge(pd.DataFrame({"bin": range(n_bins)}), how="cross"))
    out = grid.merge(c, on=["fish", "presentation", "bin"], how="left").fillna({"count": 0})
    out["t_center_s"] = (out["bin"] + 0.5) * bin_s
    out["exposure_s"] = bin_s
    return out


# ---------------------------------------------------------------- statistics
def gee_poisson(data, formula):
    model = smf.gee(formula, groups="fish", data=data, family=sm.families.Poisson(),
                    cov_struct=sm.cov_struct.Exchangeable(), offset=np.log(data["exposure_s"]))
    return model.fit()


def _prep(d):
    d = d.copy()
    d["condition"] = pd.Categorical(d["condition"], ["fed", "unfed"])
    d["size"] = d["prey_diameter_mm"].astype(str)
    return d


def _wald_terms(res, prefix):
    terms = [n for n in res.params.index if n.startswith(prefix)]
    return float(res.wald_test(", ".join(f"{n} = 0" for n in terms), scalar=True).pvalue)


def stats_per_size(ps, key):
    d = _prep(ps)
    day = " + C(day)" if d["day"].nunique() > 1 else ""
    cond = "C(condition)[T.unfed]"
    lines, rows = [], []

    res = gee_poisson(d, f"count ~ C(condition) + C(size){day}")
    rr, (lo, hi), p = np.exp(res.params[cond]), np.exp(res.conf_int().loc[cond]), res.pvalues[cond]
    lines.append(f"{key}, all sizes: rate ratio unfed/fed = {rr:.2f} (95% CI {lo:.2f}-{hi:.2f}), Wald p = {p:.3g}")
    rows.append({"behaviour": key, "test": TEST_OVERALL,
                 "estimate": rr, "ci_low": lo, "ci_high": hi, "p": p})

    res_i = gee_poisson(d, f"count ~ C(condition) * C(size){day}")
    names = list(res_i.params.index)
    size_rows = []
    for sz in sorted(d["size"].unique(), key=float):
        c = np.zeros(len(names))
        c[names.index(cond)] = 1
        inter = f"{cond}:C(size)[T.{sz}]"
        if inter in names:
            c[names.index(inter)] = 1
        t = res_i.t_test(c)
        est, se = float(np.squeeze(t.effect)), float(np.squeeze(t.sd))
        size_rows.append({"behaviour": key, "prey_diameter_mm": float(sz), "rate_ratio": np.exp(est),
                          "ci_low": np.exp(est - 1.96 * se), "ci_high": np.exp(est + 1.96 * se),
                          "p": float(np.squeeze(t.pvalue))})
    by_size = pd.DataFrame(size_rows)
    by_size["q_BH"] = multipletests(by_size["p"], method="fdr_bh")[1]
    p_int = _wald_terms(res_i, f"{cond}:")
    lines.append(f"{key}: condition x size interaction, Wald p = {p_int:.3g}")
    rows.append({"behaviour": key, "test": TEST_SIZE_INTERACTION,
                 "estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": p_int})

    if day:
        p_day = _wald_terms(gee_poisson(d, "count ~ C(condition) * C(day) + C(size)"), f"{cond}:")
        lines.append(f"{key}: condition x day interaction, Wald p = {p_day:.3g}")
        rows.append({"behaviour": key, "test": "GEE Poisson, condition x day interaction",
                     "estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": p_day})
    return pd.DataFrame(rows), by_size, lines


def stats_time_course(tc, key):
    d = _prep(tc)
    day = " + C(day)" if d["day"].nunique() > 1 else ""
    res = gee_poisson(d, f"count ~ C(condition) * t_center_s + C(size){day}")
    p = res.params
    inter = "C(condition)[T.unfed]:t_center_s"
    lo, hi = np.exp(res.conf_int().loc[inter])
    slope_fed, slope_unfed = np.exp(p["t_center_s"]), np.exp(p["t_center_s"] + p[inter])
    line = (f"{key}, time course ({TIME_BIN_S:g} s bins, time continuous): change per s "
            f"fed x{slope_fed:.3f}, unfed x{slope_unfed:.3f}; condition x time = {np.exp(p[inter]):.3f} per s "
            f"(95% CI {lo:.3f}-{hi:.3f}), Wald p = {res.pvalues[inter]:.3g}")
    row = {"behaviour": key, "test": TEST_TIME_INTERACTION,
           "estimate": np.exp(p[inter]), "ci_low": lo, "ci_high": hi, "p": res.pvalues[inter]}

    # per-bin unfed/fed contrasts from a model with time as categorical, BH over the bins
    res_b = gee_poisson(d, f"count ~ C(condition) * C(bin) + C(size){day}")
    names = list(res_b.params.index)
    cond = "C(condition)[T.unfed]"
    bin_rows = []
    for bn in sorted(d["bin"].unique()):
        c = np.zeros(len(names))
        c[names.index(cond)] = 1
        it = f"{cond}:C(bin)[T.{bn}]"
        if it in names:
            c[names.index(it)] = 1
        t = res_b.t_test(c)
        est, se = float(np.squeeze(t.effect)), float(np.squeeze(t.sd))
        bin_rows.append({"behaviour": key, "bin": int(bn),
                         "time_s": f"{bn * TIME_BIN_S:g}-{(bn + 1) * TIME_BIN_S:g}",
                         "rate_ratio": np.exp(est), "ci_low": np.exp(est - 1.96 * se),
                         "ci_high": np.exp(est + 1.96 * se), "p": float(np.squeeze(t.pvalue))})
    by_bin = pd.DataFrame(bin_rows)
    by_bin["q_BH"] = multipletests(by_bin["p"], method="fdr_bh")[1]
    return pd.DataFrame([row]), by_bin, [line]


# ---------------------------------------------------------------- figures
def _style():
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def _stars(q):
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""


def _p_text(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.1 else f"p = {p:.2f}"


def plot_per_size(ps, by_size, tests, key, out):
    """Rate per prey size: individual fish (faint points) and mean ± SEM across fish.

    Annotation: per-size stars (BH q), overall unfed/fed rate ratio and condition x size interaction.
    """
    _style()
    ylabel, stem = BEHAVIOURS[key][2], BEHAVIOURS[key][3]
    ps = ps.assign(rate=ps["count"] / ps["exposure_s"])
    sizes = sorted(ps["prey_diameter_mm"].unique())
    x = np.arange(len(sizes))
    rng = np.random.default_rng(0)
    cap = RATE_AXIS_MAX[key]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for cond, col, mk in GROUPS:
        # means of both groups sit on the size tick; only the single-fish points are set side by side
        dx = -0.13 if cond == "fed" else 0.13
        d = ps[ps["condition"] == cond]
        xi = x[np.searchsorted(sizes, d["prey_diameter_mm"])] + dx + rng.uniform(-0.06, 0.06, len(d))
        above = d["rate"].to_numpy() > (np.inf if cap is None else cap)
        ax.scatter(xi[~above], d["rate"][~above], s=4, color=col, alpha=0.35, linewidths=0, zorder=1)
        for i, sz in enumerate(sizes):   # side by side, so that each one can be counted
            n = int((above & np.isclose(d["prey_diameter_mm"], sz)).sum())
            ax.scatter(i + dx + 0.13 * (np.arange(n) - (n - 1) / 2), np.full(n, (cap or 0) * 1.04), s=10,
                       marker="^", color=col, alpha=0.7, linewidths=0, zorder=4, clip_on=False)
        g = d.groupby("prey_diameter_mm")["rate"]
        ax.errorbar(x, g.mean().reindex(sizes), yerr=g.sem().reindex(sizes), fmt=mk + "-",
                    color=col, ms=4, lw=1.2, capsize=2, label=f"{cond} (n = {d['fish'].nunique()})", zorder=3)
    ymax = ps["rate"].max()
    if cap is None:   # stars and tests inside the axes, above the points
        ax.set_ylim(-0.02 * ymax, ymax * 1.35)
        y_stars, y_note, y_legend = ymax * 1.04, 1.0, 1.0
    else:             # stars and tests above the axes
        ax.set_ylim(-0.02 * cap, cap * 1.04)
        y_stars, y_note, y_legend = cap * 1.07, 1.25, 1.24
    for i, sz in enumerate(sizes):
        q = by_size.loc[np.isclose(by_size["prey_diameter_mm"], sz), "q_BH"].iloc[0]
        ax.text(i, y_stars, _stars(q), ha="center", va="bottom", fontsize=8)
    tests = tests.set_index("test")
    t = tests.loc[TEST_OVERALL]
    note = (f"unfed/fed = {t['estimate']:.2f} [{t['ci_low']:.2f}–{t['ci_high']:.2f}], {_p_text(t['p'])}\n"
            f"condition × size: {_p_text(tests.loc[TEST_SIZE_INTERACTION, 'p'])}")
    ax.text(0.98, y_note, note, transform=ax.transAxes, ha="right", va="top", fontsize=7)
    ax.set_xticks(x, [f"{s:g}" for s in sizes])
    ax.set_xlabel("Dot diameter (mm)")
    ax.set_ylabel(ylabel)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, y_legend), ncol=2)
    fig.savefig(out / f"{stem}_by_prey_size.png")
    plt.close(fig)
    return fig


def plot_time_course(tc_fine, tests, key, out):
    """Rate over the presentation, all sizes pooled, fed vs unfed, mean ± SEM across fish.

    Each fish's rate pools the 14 presentations in 0.5 s bins (tc_fine) and is smoothed with a
    Gaussian kernel (SMOOTH_SIGMA_S) before averaging. The p value is the condition x time test,
    computed on the TIME_BIN_S counts (not on the smoothed curves).
    """
    _style()
    ylabel, stem = BEHAVIOURS[key][2], BEHAVIOURS[key][3]
    bin_s = float(tc_fine["exposure_s"].iloc[0])
    counts = (tc_fine.groupby(["condition", "fish", "bin"])
                     .agg(count=("count", "sum"), exposure_s=("exposure_s", "sum")))
    rate = (counts["count"] / counts["exposure_s"]).unstack("bin")   # rows: condition, fish
    smooth = pd.DataFrame(_gaussian_smooth(rate.to_numpy(), SMOOTH_SIGMA_S / bin_s),
                          index=rate.index, columns=rate.columns)
    t = (rate.columns.to_numpy() + 0.5) * bin_s
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    top = 0.0
    for cond, col, _ in GROUPS:
        s = smooth.xs(cond, level="condition")
        m, e = s.mean().to_numpy(), s.sem().to_numpy()
        ax.fill_between(t, m - e, m + e, color=col, alpha=0.2, lw=0)
        ax.plot(t, m, "-", color=col, lw=1.2, label=f"{cond} (n = {len(s)})")
        top = max(top, np.nanmax(m + e))
    p_int = tests.set_index("test").loc[TEST_TIME_INTERACTION, "p"]
    ax.text(0.98, 0.99, f"condition × time: {_p_text(p_int)}", transform=ax.transAxes,
            ha="right", va="top", fontsize=7)
    ax.set_xlim(0, PRESENTATION_S)
    ax.set_xticks(np.arange(0, PRESENTATION_S + 1, 5))
    ax.set_ylim(0, top * 1.15)
    ax.set_xlabel("Time from stimulus onset (s)")
    ax.set_ylabel(ylabel)
    ax.legend(loc="lower right", ncol=2)
    fig.text(0.5, -0.04, f"{bin_s:g} s bins, Gaussian smoothing σ = {SMOOTH_SIGMA_S:g} s, mean ± SEM; "
             f"test on {TIME_BIN_S:g} s bins", ha="center", va="top", fontsize=6)
    fig.savefig(out / f"{stem}_time_course.png")
    plt.close(fig)
    return fig


def _gaussian_smooth(rate, sigma_bins):
    """Gaussian smoothing along the last axis; the kernel is renormalised at the edges (0 and 20 s),
    so that the curve does not drop artificially where the window leaves the presentation."""
    half = int(np.ceil(4 * sigma_bins))
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma_bins) ** 2)
    num = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), -1, rate)
    den = np.convolve(np.ones(rate.shape[-1]), k, mode="same")
    return num / den


def plot_time_course_by_size(tc, key, out):
    """Rate over the presentation, one panel per prey size, fed vs unfed, mean ± SEM across fish.

    Each fish's rate per size and bin pools the 2 presentations of that size; each fish's curve is
    smoothed with a Gaussian kernel (SMOOTH_SIGMA_S) before averaging. Same y axis in all panels.
    Descriptive only: no test on these figures.
    """
    _style()
    ylabel, stem = BEHAVIOURS[key][2], BEHAVIOURS[key][3]
    bin_s = float(tc["exposure_s"].iloc[0])
    sizes = sorted(tc["prey_diameter_mm"].unique())
    counts = (tc.groupby(["condition", "fish", "prey_diameter_mm", "bin"])
                .agg(count=("count", "sum"), exposure_s=("exposure_s", "sum")))
    rate = (counts["count"] / counts["exposure_s"]).unstack("bin")   # rows: condition, fish, size
    smooth = pd.DataFrame(_gaussian_smooth(rate.to_numpy(), SMOOTH_SIGMA_S / bin_s),
                          index=rate.index, columns=rate.columns)
    t = (rate.columns.to_numpy() + 0.5) * bin_s

    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.8), sharex=True, sharey=True)
    axes = axes.ravel()
    top = 0.0
    for ax, sz in zip(axes, sizes):
        for cond, col, _ in GROUPS:
            s = smooth.xs((cond, sz), level=["condition", "prey_diameter_mm"])
            m, e = s.mean().to_numpy(), s.sem().to_numpy()
            ax.fill_between(t, m - e, m + e, color=col, alpha=0.2, lw=0)
            ax.plot(t, m, "-", color=col, lw=1.2, label=f"{cond} (n = {len(s)})")
            top = max(top, np.nanmax(m + e))
        ax.set_title(f"{sz:g} mm", fontsize=8)
        ax.set_xlim(0, PRESENTATION_S)
        ax.set_xticks(np.arange(0, PRESENTATION_S + 1, 5))
    axes[0].set_ylim(0, top * 1.05)
    for ax in axes[len(sizes):]:   # spare panel: legend and note
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[-1].legend(handles, labels, loc="upper left")
    axes[-1].text(0.0, 0.45, f"{bin_s:g} s bins, Gaussian smoothing\nσ = {SMOOTH_SIGMA_S:g} s, "
                  "mean ± SEM across fish", transform=axes[-1].transAxes, ha="left", va="top", fontsize=7)
    fig.supxlabel("Time from stimulus onset (s)", fontsize=9)
    fig.supylabel(ylabel, fontsize=9)
    fig.savefig(out / f"{stem}_time_course_by_prey_size.png")
    plt.close(fig)
    return fig


# ---------------------------------------------------------------- main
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
    pb = prey_bouts(df, schedule)
    schedule.to_csv(out / "protocol_schedule.csv", index=False)

    all_tests, all_by_size, all_by_bin, report = [], [], [], log + [""]
    for key in BEHAVIOURS:
        stem = BEHAVIOURS[key][3]
        b = select_behaviour(pb, key)
        ps = counts_per_size(b, fish_info, schedule)
        tc = counts_per_time_bin(b, fish_info, schedule)
        t1, by_size, l1 = stats_per_size(ps, key)
        t2, by_bin, l2 = stats_time_course(tc, key)
        ps.to_csv(out / f"{stem}_counts_per_size.csv", index=False)
        tc.to_csv(out / f"{stem}_counts_per_time_bin.csv", index=False)
        tc_fine = counts_per_time_bin(b, fish_info, schedule, TIME_BIN_BY_SIZE_S)
        tc_fine.to_csv(out / f"{stem}_counts_per_time_bin_{TIME_BIN_BY_SIZE_S:g}s.csv", index=False)
        plot_per_size(ps, by_size, t1, key, out)
        plot_time_course(tc_fine, t2, key, out)
        plot_time_course_by_size(tc_fine, key, out)
        all_tests += [t1, t2]
        all_by_size.append(by_size)
        all_by_bin.append(by_bin)
        report += l1 + l2 + [
            "", f"{key}: unfed/fed per prey diameter (BH-corrected q over the 7 sizes):",
            by_size.drop(columns="behaviour").round(4).to_string(index=False),
            "", f"{key}: unfed/fed per {TIME_BIN_S:g} s time bin (BH-corrected q over the bins):",
            by_bin.drop(columns=["behaviour", "bin"]).round(4).to_string(index=False), ""]

    pd.concat(all_tests, ignore_index=True).to_csv(out / "stats_tests.csv", index=False)
    pd.concat(all_by_size, ignore_index=True).to_csv(out / "stats_by_prey_size.csv", index=False)
    pd.concat(all_by_bin, ignore_index=True).to_csv(out / "stats_by_time_bin.csv", index=False)
    (out / "stats_summary.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"Results written to {out.resolve()}")


if __name__ == "__main__":
    main()

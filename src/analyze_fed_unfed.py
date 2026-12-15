"""
Fed vs unfed analysis of Megabouts (BehaviorScreen) bouts.csv files.

Usage (from the repo folder, in the conda env that has pandas/scipy/statsmodels/matplotlib):

    python src/analyze_fed_unfed.py --input /path/to/bouts.csv --out results/run_name
    python src/analyze_fed_unfed.py --input day1/bouts.csv day2/bouts.csv --exclude config/excluded_fish.csv --out results/all_days

What it does (same definitions as the methods doc "metodi-analisi-fed-unfed"):
  1. Reads one or more bouts.csv files; one fish = one value of the `file` column.
     Condition (fed/unfed) and recording date are read from that name.
  2. Keeps bouts with classifier probability > 0.5 and without head/tail inversion
     (heading_flip == False); removes capture swims (categories 3, 4); drops fish listed in --exclude.
  3. Prey presentations come from the fixed ZebVR protocol: 600 s dark baseline, then
     for each prey size a 20 s presentation at onset 600+100k s and another at 640+100k s.
     Size and side of each presentation are read from the data (stim == 6 rows).
  4. Per fish and per presentation: J-turn counts, split ipsilateral/contralateral
     (ipsi = bout sign equal to the sign of the prey's starting angle).
  5. Stats, one value per fish or a model that knows which bouts come from the same fish:
     - Poisson GEE: J-turn count per fish and size (2 presentations, 40 s offset)
       ~ condition + size + day, exchangeable correlation, fish as cluster -> rate ratio unfed/fed.
     - Same model with condition x size interaction -> unfed/fed per size, Benjamini-Hochberg.
     - Mann-Whitney U on the per-fish change in J-turn share (prey minus baseline).
  6. Writes CSV tables, a stats text file and two figures into --out.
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
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

# ---------------------------------------------------------------- settings
PROBA_MIN = 0.5            # same filter as BehaviorScreen heatmaps
EXCLUDE_HEADING_FLIP = True  # drop bouts with head/tail inversion in tracking (heading_flip == True)
# Bout categories removed before analysis. 3 = short capture swim, 4 = long capture swim.
# Removed here, after classification, NOT with Megabouts' exclude_CS=True: that option sets the
# capture-swim logits to -inf, so those bouts are reassigned to another category (e.g. J-turn).
EXCLUDE_CATEGORIES = [3, 4]
BASELINE_END_S = 600.0     # first 600 s = dark baseline
PRESENTATION_S = 20.0      # each prey presentation lasts 20 s
PREY_STIM_CODE = 6         # value of `stim` during prey presentations
SIZE_BLOCK_S = 100.0       # one prey size every 100 s
N_SIZES = 7
SECOND_SIDE_DELAY_S = 40.0 # second presentation of a size starts 40 s after the first

# Megabouts category order (index = value in the `category` column)
CATEGORY_NAMES = [
    "approach_swim", "slow1", "slow2", "short_capture_swim", "long_capture_swim",
    "burst_swim", "J_turn", "high_angle_turn", "routine_turn", "spot_avoidance_turn",
    "O_bend", "long_latency_C_start", "short_latency_C_start",
]
JTURN = CATEGORY_NAMES.index("J_turn")  # = 6

FED_COLOR, UNFED_COLOR = "#4C72B0", "#DD8452"


# ---------------------------------------------------------------- loading
def parse_fish_name(name: str) -> dict:
    """Read condition and recording date from a fish name like
    '03_08dpf_WTunfed5_Fri_04_Dec_2026_13h48min30sec_fish_1'."""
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

    excluded = []
    if exclude_path:
        excluded = pd.read_csv(exclude_path)["fish"].astype(str).str.strip().tolist()
        unknown = set(excluded) - set(fish_info["fish"])
        if unknown:
            print(f"WARNING: {len(unknown)} excluded fish not found in the data: {sorted(unknown)}")
        fish_info = fish_info[~fish_info["fish"].isin(excluded)]

    n_bouts_all = len(df)
    df = df[df["fish"].isin(fish_info["fish"]) & (df["proba"] > PROBA_MIN)].copy()
    n_flip = int(df["heading_flip"].astype(bool).sum())
    if EXCLUDE_HEADING_FLIP:
        df = df[~df["heading_flip"].astype(bool)]
    n_before_cat = len(df)
    n_cat_excl = int(df["category"].isin(EXCLUDE_CATEGORIES).sum())
    df = df[~df["category"].isin(EXCLUDE_CATEGORIES)]
    df = df.merge(fish_info, on="fish", how="left")

    log = [
        f"Input files: {', '.join(str(p) for p in paths)}",
        f"Fish in data: {n_fish_all}; excluded by list: {n_fish_all - len(fish_info)}; kept: {len(fish_info)}",
        f"Kept fish per condition: {fish_info['condition'].value_counts().to_dict()}",
        f"Kept fish per day: {fish_info.groupby(['day', 'condition']).size().to_dict()}",
        f"Bouts: {n_bouts_all} in data; {n_flip} with head/tail inversion (heading_flip) "
        f"{'removed' if EXCLUDE_HEADING_FLIP else 'kept'}; {n_before_cat} kept after fish exclusion, "
        f"proba > {PROBA_MIN}{' and heading_flip' if EXCLUDE_HEADING_FLIP else ''}; "
        f"of those, {n_cat_excl} in excluded categories "
        f"{[CATEGORY_NAMES[c] for c in EXCLUDE_CATEGORIES]} removed -> {len(df)} analysed",
    ]
    return df, fish_info, log


# ---------------------------------------------------------------- protocol
def build_schedule(df):
    """One row per prey presentation: onset, size (radius, mm), starting angle (side)."""
    prey = df[df["stim"] == PREY_STIM_CODE]
    rows = []
    for k in range(N_SIZES):
        for j, onset in enumerate([BASELINE_END_S + k * SIZE_BLOCK_S,
                                   BASELINE_END_S + k * SIZE_BLOCK_S + SECOND_SIDE_DELAY_S]):
            sel = prey[np.isclose(prey["stim_start_time"], onset, atol=1.0)]
            if sel.empty:
                raise ValueError(f"No prey bouts at onset {onset} s: cannot read size/side.")
            radius = sel["prey_radius_mm"].mode().iloc[0]
            start_deg = sel["prey_arc_start_deg"].mode().iloc[0]
            if sel["prey_radius_mm"].nunique() > 1 or sel["prey_arc_start_deg"].nunique() > 1:
                print(f"WARNING: presentation at {onset} s has different sizes/sides across fish; using the most common.")
            rows.append({"presentation": len(rows), "onset_s": onset, "prey_radius_mm": radius,
                         "prey_diameter_mm": round(2 * radius, 3), "prey_start_deg": start_deg,
                         "prey_side_sign": int(np.sign(start_deg))})
    return pd.DataFrame(rows)


def assign_presentation(df, schedule):
    """Mark each bout with the presentation it starts in (NaN = not during prey)."""
    df["presentation"] = np.nan
    for _, p in schedule.iterrows():
        in_p = (df["time_start"] >= p["onset_s"]) & (df["time_start"] < p["onset_s"] + PRESENTATION_S)
        df.loc[in_p, "presentation"] = p["presentation"]
    df = df.merge(schedule[["presentation", "prey_diameter_mm", "prey_side_sign"]], on="presentation", how="left")
    df["is_jturn"] = df["category"] == JTURN
    df["ipsi"] = df["sign"] == df["prey_side_sign"]
    return df


# ---------------------------------------------------------------- per-fish tables
def per_presentation_counts(df, fish_info, schedule):
    """J-turn counts per fish x presentation, with zeros for presentations without bouts."""
    grid = fish_info.merge(schedule, how="cross")
    j = df[df["is_jturn"] & df["presentation"].notna()]
    counts = (j.groupby(["fish", "presentation"])
                .agg(jturn=("is_jturn", "size"), jturn_ipsi=("ipsi", "sum"))
                .reset_index())
    out = grid.merge(counts, on=["fish", "presentation"], how="left").fillna({"jturn": 0, "jturn_ipsi": 0})
    out["jturn_contra"] = out["jturn"] - out["jturn_ipsi"]
    return out


def per_fish_summary(df, fish_info, counts):
    base = df[df["time_start"] < BASELINE_END_S]
    prey = df[df["presentation"].notna()]
    t_prey = PRESENTATION_S * counts["presentation"].nunique()

    s = fish_info.set_index("fish").copy()
    s["baseline_bouts_per_s"] = base.groupby("fish").size().reindex(s.index, fill_value=0) / BASELINE_END_S
    s["prey_bouts_per_s"] = prey.groupby("fish").size().reindex(s.index, fill_value=0) / t_prey
    s["prey_jturn_per_s"] = counts.groupby("fish")["jturn"].sum().reindex(s.index) / t_prey
    share = lambda d: d.groupby("fish")["is_jturn"].mean()
    s["jturn_share_baseline"] = share(base).reindex(s.index)
    s["jturn_share_prey"] = share(prey).reindex(s.index)
    s["jturn_share_change"] = s["jturn_share_prey"] - s["jturn_share_baseline"]
    s["presentations_with_jturn"] = (counts.assign(r=counts["jturn"] > 0)
                                     .groupby("fish")["r"].mean().reindex(s.index))
    return s.reset_index()


# ---------------------------------------------------------------- statistics
def gee_poisson(data, formula):
    model = smf.gee(formula, groups="fish", data=data, family=sm.families.Poisson(),
                    cov_struct=sm.cov_struct.Exchangeable(), offset=np.log(data["exposure_s"]))
    return model.fit()


def run_stats(counts, summary):
    # two presentations per size summed -> one count per fish x size, 40 s of observation
    per_size = (counts.groupby(["fish", "condition", "day", "prey_diameter_mm"], as_index=False)
                      [["jturn", "jturn_ipsi", "jturn_contra"]].sum())
    per_size["exposure_s"] = 2 * PRESENTATION_S
    per_size["condition"] = pd.Categorical(per_size["condition"], ["fed", "unfed"])
    per_size["size"] = per_size["prey_diameter_mm"].astype(str)

    lines, rows = [], []
    multi_day = per_size["day"].nunique() > 1
    day_term = " + C(day)" if multi_day else ""

    # main effect, all J-turns, then ipsi and contra separately
    for outcome in ["jturn", "jturn_ipsi", "jturn_contra"]:
        res = gee_poisson(per_size, f"{outcome} ~ C(condition) + C(size){day_term}")
        name = "C(condition)[T.unfed]"
        rr = np.exp(res.params[name])
        lo, hi = np.exp(res.conf_int().loc[name])
        p = res.pvalues[name]
        rows.append({"test": f"GEE Poisson {outcome}, unfed/fed", "estimate": rr, "ci_low": lo, "ci_high": hi, "p": p})
        lines.append(f"{outcome}: rate ratio unfed/fed = {rr:.2f} (95% CI {lo:.2f}-{hi:.2f}), Wald p = {p:.3g}")

    # per-size contrasts from the interaction model
    res_i = gee_poisson(per_size, f"jturn ~ C(condition) * C(size){day_term}")
    names = list(res_i.params.index)
    sizes = sorted(per_size["size"].unique(), key=float)
    size_rows = []
    for sz in sizes:
        c = np.zeros(len(names))
        c[names.index("C(condition)[T.unfed]")] = 1
        inter = f"C(condition)[T.unfed]:C(size)[T.{sz}]"
        if inter in names:
            c[names.index(inter)] = 1
        t = res_i.t_test(c)
        est = float(np.squeeze(t.effect)); se = float(np.squeeze(t.sd))
        size_rows.append({"prey_diameter_mm": float(sz), "rate_ratio": np.exp(est),
                          "ci_low": np.exp(est - 1.96 * se), "ci_high": np.exp(est + 1.96 * se),
                          "p": float(np.squeeze(t.pvalue))})
    by_size = pd.DataFrame(size_rows)
    by_size["q_BH"] = multipletests(by_size["p"], method="fdr_bh")[1]
    inter_terms = [n for n in names if n.startswith("C(condition)[T.unfed]:")]
    wald = res_i.wald_test(", ".join(f"{n} = 0" for n in inter_terms), scalar=True)
    lines.append(f"condition x size interaction: Wald p = {float(wald.pvalue):.3g}")

    if multi_day:
        res_d = gee_poisson(per_size, "jturn ~ C(condition) * C(day) + C(size)")
        dterms = [n for n in res_d.params.index if n.startswith("C(condition)[T.unfed]:")]
        wd = res_d.wald_test(", ".join(f"{n} = 0" for n in dterms), scalar=True)
        lines.append(f"condition x day interaction: Wald p = {float(wd.pvalue):.3g}")

    # per-fish Mann-Whitney tests
    for col in ["jturn_share_change", "presentations_with_jturn", "baseline_bouts_per_s"]:
        fed = summary.loc[summary["condition"] == "fed", col].dropna()
        unfed = summary.loc[summary["condition"] == "unfed", col].dropna()
        u, p = mannwhitneyu(unfed, fed, alternative="two-sided")
        rows.append({"test": f"Mann-Whitney {col}", "estimate": unfed.mean() - fed.mean(),
                     "ci_low": np.nan, "ci_high": np.nan, "p": p})
        lines.append(f"{col}: fed median {fed.median():.4f} / mean {fed.mean():.4f} (n={len(fed)}), "
                     f"unfed median {unfed.median():.4f} / mean {unfed.mean():.4f} (n={len(unfed)}), "
                     f"Mann-Whitney p = {p:.3g}")

    return pd.DataFrame(rows), by_size, per_size, lines


# ---------------------------------------------------------------- figures
def mean_sem(d, col):
    g = d.groupby("condition")[col]
    return g.mean(), g.sem()


def plot_jturn_by_size(per_size, by_size, out):
    per_size = per_size.assign(rate=per_size["jturn"] / per_size["exposure_s"])
    sizes = sorted(per_size["prey_diameter_mm"].unique())
    x = np.arange(len(sizes))
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for cond, col, dx in [("fed", FED_COLOR, -0.1), ("unfed", UNFED_COLOR, 0.1)]:
        d = per_size[per_size["condition"] == cond].groupby("prey_diameter_mm")["rate"]
        ax.errorbar(x + dx, d.mean().reindex(sizes), yerr=d.sem().reindex(sizes),
                    fmt="o-", color=col, label=cond, capsize=3)
    top = per_size.groupby(["condition", "prey_diameter_mm"])["rate"].agg(lambda s: s.mean() + s.sem()).max()
    for i, sz in enumerate(sizes):
        q = by_size.loc[np.isclose(by_size["prey_diameter_mm"], sz), "q_BH"].iloc[0]
        star = "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""
        ax.text(i, top * 1.05, star, ha="center")
    ax.set_xticks(x, [f"{s:g}" for s in sizes])
    ax.set_xlabel("Prey diameter (mm)")
    ax.set_ylabel("J-turns per s (mean ± SEM)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "jturn_rate_by_prey_size.png", dpi=200)
    plt.close(fig)


def plot_jturn_share(summary, out):
    fig, ax = plt.subplots(figsize=(2.8, 3.5))
    rng = np.random.default_rng(0)
    for i, (cond, col) in enumerate([("fed", FED_COLOR), ("unfed", UNFED_COLOR)]):
        v = summary.loc[summary["condition"] == cond, "jturn_share_change"].dropna() * 100
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=12, color=col, alpha=0.6)
        ax.errorbar(i, v.mean(), yerr=v.sem(), fmt="_", color="k", markersize=20, capsize=4)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks([0, 1], ["fed", "unfed"])
    ax.set_ylabel("J-turn share, prey − baseline\n(percentage points)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "jturn_share_change.png", dpi=200)
    plt.close(fig)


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
    df = assign_presentation(df, schedule)
    counts = per_presentation_counts(df, fish_info, schedule)
    summary = per_fish_summary(df, fish_info, counts)
    tests, by_size, per_size, stat_lines = run_stats(counts, summary)

    schedule.to_csv(out / "protocol_schedule.csv", index=False)
    counts.to_csv(out / "jturn_counts_per_presentation.csv", index=False)
    summary.to_csv(out / "per_fish_summary.csv", index=False)
    tests.to_csv(out / "stats_tests.csv", index=False)
    by_size.to_csv(out / "stats_by_prey_size.csv", index=False)
    plot_jturn_by_size(per_size, by_size, out)
    plot_jturn_share(summary, out)

    report = log + [""] + stat_lines + ["", "Unfed/fed per prey diameter (BH-corrected q):",
                                        by_size.round(4).to_string(index=False)]
    (out / "stats_summary.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"\nResults written to {out.resolve()}")


if __name__ == "__main__":
    main()

# zebrafish_behavior

Analysis code for zebrafish larval behaviour (Baier lab, MPI for Biological Intelligence).
Data are not stored here: raw videos, tracking files and `bouts.csv` live on the NAS.

## Setup (once per computer)

```bash
conda env create -f environment.yml
conda activate zf_analysis
```

## Fed vs unfed analysis

Input: one or more `bouts.csv` files from Megabouts (BehaviorScreen).
Fish names must contain `WTfed` or `WTunfed` and the recording date (e.g. `04_Dec_2026`).

```bash
python src/analyze_fed_unfed.py \
    --input /path/to/day1/bouts.csv /path/to/day2/bouts.csv \
    --exclude config/excluded_fish.csv \
    --out results/fed_unfed_YYYY-MM-DD
```

`config/excluded_fish.csv` lists fish to drop (column `fish` = exact fish name, column `reason`),
e.g. fish with > 70% interpolated frames in the SLEAP → Lightning Pose conversion report.

Outputs in `--out`:

- `stats_summary.txt`: fish counts, main GEE results, per-size contrasts, Mann-Whitney tests
- `stats_tests.csv`, `stats_by_prey_size.csv`: the same numbers as tables
- `per_fish_summary.csv`: one row per fish (bout rates, J-turn share, response rate)
- `jturn_counts_per_presentation.csv`: J-turn counts (all, ipsi, contra) per fish and presentation
- `protocol_schedule.csv`: prey presentations as read from the data (onset, diameter, side)
- `jturn_rate_by_prey_size.png`, `jturn_share_change.png`

Methods are described in the project doc "metodi-analisi-fed-unfed".

## Layout

```
config/     parameters, exclusion list, metadata
src/        analysis scripts
notebooks/  exploration
```

## Upstream pipeline (video → bouts.csv)

- Pose estimation: SLEAP (sleap-nn 0.3.5), model with 12 points: Head, Swim_Bladder, Tail_0–9; trained models on the NAS
- Conversion: `src/slp_to_lp.py` (SLEAP .slp → Lightning Pose CSV format)
- Classification: Megabouts 0.1.2 via BehaviorScreen, fork
  https://github.com/alessandrotollardo3-source/BehaviorScreen, branch `alessandro-zebvr-format`, commit `c5ff5b6`
  (`exclude_CS=False`; capture swims are removed later in `analyze_fed_unfed.py`)
- Batch run: `src/prelim_exp.sh <experiment folder on NAS>`

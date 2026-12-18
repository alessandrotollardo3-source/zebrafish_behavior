# zebrafish_behavior

Analysis code for zebrafish larval behaviour 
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
e.g. fish with > 40% interpolated frames in the SLEAP → Lightning Pose conversion report.

Outputs in `--out`:

- `stats_summary.txt`: fish counts, main GEE results, contrasts by prey size and by time bin
- `stats_tests.csv`: overall effect and interactions (condition × size, × day, × time)
- `stats_by_prey_size.csv`, `stats_by_time_bin.csv`: unfed/fed rate ratio for each size and each 2 s bin
- `protocol_schedule.csv`: prey presentations as read from the data (onset, diameter, side)
- For each behaviour (`jturn_ipsi`, `routine_turn_contra`):
  - `*_counts_per_size.csv`, `*_counts_per_time_bin.csv`, `*_counts_per_time_bin_0.5s.csv`: counts per fish
  - `*_by_prey_size.png`, `*_time_course.png` (all sizes pooled), `*_time_course_by_prey_size.png` (one panel per prey size): figures; time courses drawn in 0.5 s bins with Gaussian smoothing, tests on 2 s bins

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

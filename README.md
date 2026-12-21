# zebrafish_behavior

Analysis code for zebrafish larval behaviour (prey capture, fed vs unfed).

Workflow:

1. **Video → `bouts.csv`** (Linux server): pose estimation, conversion, Megabouts classification
2. **Statistics** fed vs unfed: `src/analyze_fed_unfed.py`
3. **Heatmaps** fed vs unfed: `src/plot_heatmaps.py`

Steps 2 and 3 read the same `bouts.csv` files and can be run in either order.

## Setup (once per computer)

```bash
conda env create -f environment.yml
conda activate zf_analysis
```

Run every command below from the repository folder (`zebrafish_behavior`) with `zf_analysis` active.

## 1. Video → bouts.csv (upstream pipeline)

- Pose estimation: SLEAP (sleap-nn 0.3.5), model with 12 points: Head, Swim_Bladder, Tail_0–9; trained models on the NAS
- Conversion: `src/slp_to_lp.py` (SLEAP .slp → Lightning Pose CSV format)
- Classification: Megabouts 0.1.2 via BehaviorScreen, fork
  https://github.com/alessandrotollardo3-source/BehaviorScreen, branch `alessandro-zebvr-format`, commit `c5ff5b6`
  (`exclude_CS=False`; capture swims are removed later in `analyze_fed_unfed.py`)

Batch run on the server, one experiment folder at a time:

```bash
bash src/prelim_exp.sh /path/to/experiment_folder
```

The script converts the predictions, excludes fish with > 40% interpolated frames, runs Megabouts and
draws BehaviorScreen's own preliminary heatmaps. It copies the results into
`<experiment_folder>/prelim/`, including **`bouts.csv`**: this is the input for steps 2 and 3.

## 2. Fed vs unfed statistics

Input: one or more `bouts.csv` files (one per recording day).
Fish names must contain `WTfed` or `WTunfed` and the recording date (e.g. `04_Dec_2026`).

```bash
python src/analyze_fed_unfed.py --input DAY1/bouts.csv DAY2/bouts.csv --exclude config/excluded_fish.csv --out results/fed_unfed_YYYY-MM-DD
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

## 3. Fed vs unfed heatmaps

Same input and same options as step 2 (no statistics, descriptive only):

```bash
python src/plot_heatmaps.py --input DAY1/bouts.csv DAY2/bouts.csv --exclude config/excluded_fish.csv --out results/heatmaps_YYYY-MM-DD
```

`plot_heatmaps.py` imports functions from `analyze_fed_unfed.py`: keep the two scripts in the same folder.
Bouts and fish are filtered exactly as in step 2.

Outputs in `--out` (each figure has three panels: fed, unfed, unfed − fed; values = bouts per s, mean across fish):

- `heatmap_by_side.png`: rows = bout category × turn direction (left / right);
  columns = pause, then prey size × side where the stimulus starts ("0.1 mm, left")
- `heatmap_by_side_time_windows.png`: as above, each column split into 0–5, 5–10 and 10–20 s
- `heatmap_ipsi_contra.png`: rows = bout category × direction relative to the prey
  (ipsi = toward the side where the prey starts, contra = away); same columns as `heatmap_by_side.png`
- `<figure name>_fed.csv`, `<figure name>_unfed.csv`: the numbers behind each figure

Columns: each 20 s prey presentation, and the "pause" (the first 20 s after each presentation).
Side convention: prey at −20° = left visual field; bout sign −1 = left.

## Passing several bouts.csv files

After `--input`, list the paths **separated by spaces**, no commas. Put each path in quotes if it contains spaces.
Example in PowerShell (Windows), on one line:

```powershell
python src/plot_heatmaps.py --input "J:\_Projects\Alessandro_T\Prey_capture\03Dec26\prelim\bouts.csv" "J:\_Projects\Alessandro_T\Prey_capture\17Dec26\preprocessed\bouts.csv" --exclude config/excluded_fish.csv --out results/heatmaps_YYYY-MM-DD
```

- To split a long command over several lines: in PowerShell end each line with a backtick `` ` ``,
  in bash with `\`. The `\` does not work in PowerShell.
- If you build the list in Python (a notebook or a script), put a **comma** after every path:
  without it Python joins two paths into one and you get
  `FileNotFoundError: ...bouts.csvj:\...bouts.csv`.

  ```python
  paths = [
      r"J:\_Projects\Alessandro_T\Prey_capture\03Dec26\prelim\bouts.csv",
      r"J:\_Projects\Alessandro_T\Prey_capture\17Dec26\preprocessed\bouts.csv",
  ]
  ```

## Methods

Full methods in [docs/METHODS.md](docs/METHODS.md) and in the project doc "metodi-analisi-fed-unfed".

## Layout

```
config/     parameters, exclusion list, metadata
docs/       methods
src/        analysis scripts
results/    outputs (not tracked by git)
```

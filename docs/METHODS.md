# Methods and statistics: fed vs unfed analysis (Megabouts, 27 Nov + 3–4 Dec 2026)

*Version of 15 Dec 2026. Code: this repository (`src/prelim_exp.sh`, `src/slp_to_lp.py`, `src/analyze_fed_unfed.py`, `src/plot_heatmaps.py`); bout classification with BehaviorScreen, fork `alessandrotollardo3-source/BehaviorScreen`, branch `alessandro-zebvr-format`, commit `c5ff5b6`. All numbers in section 4 come from `analyze_fed_unfed.py`.*

## 1. Data and filters

- **Experiments:** three recording days (27 Nov, 3 Dec, 4 Dec). Larvae at 8 dpf, fed or unfed (24 h without food).
- **ZebVR protocol** (`prey_capture_alessandro_ok.vr`), 1400 s:
  - 600 s of darkness (baseline);
  - 7 sizes of a virtual UV prey, diameter 0.1, 0.3, 0.5, 0.7, 1, 2, 3 mm (1–30°);
  - for each size: 20 s of prey on one side, 20 s pause, 20 s on the other side, 40 s pause (140 s after the last size);
  - prey arc from ±20° to ±90° at 90°/s; −20° = left visual field, +20° = right.
  - The order of sizes is fixed: 0.1, 0.7, 3, 0.3, 1, 0.5, 2 mm.
- **Pipeline:** SLEAP (sleap-nn 0.3.5) → `slp_to_lp.py` (Lightning Pose format; missing keypoints interpolated) → Megabouts 0.1.2 via BehaviorScreen (`exclude_CS=False`) → `bouts.csv`. Run as a whole by `prelim_exp.sh`.
- **Fish exclusion:** before Megabouts, `prelim_exp.sh` excludes fish with **more than 40% interpolated frames** (at least one keypoint missing in the frame). Excluded fish do not appear in `bouts.csv`. **42 fed and 39 unfed** fish remain.
- **Bout filters** (in `analyze_fed_unfed.py` and `plot_heatmaps.py`):
  - classifier probability > 0.5;
  - no head–tail inversion (`heading_flip`): 5,842 bouts removed;
  - capture swims (short and long, categories 3 and 4) removed after classification: 11,122 bouts. Megabouts' `exclude_CS=True` is not used, because that option **reassigns** capture swims to the next most likely category (e.g. J-turn) instead of removing them.
  - **104,470 bouts** of 129,596 remain.

## 2. Behaviours and measures

- **Ipsilateral J-turns** (approach): J-turns whose bout sign equals the sign of the prey's starting angle, i.e. toward the side where the prey appears.
- **Contralateral routine turns**: routine turns with the opposite sign, i.e. away from the side of the prey. Proposed interpretation: avoidance (to be confirmed, see Limitations).
- The ipsi/contra definition **does not depend** on how the sides are named.
- **Count per prey size:** per fish, bouts in the 2 presentations of that size, divided by 40 s. A fish with no bouts counts as 0.
- **Time course within the 20 s:** per fish, bouts in 2 s bins from prey onset, summed over the 14 presentations and divided by 28 s.

## 3. Statistics, explained from scratch

### Why the fish is the unit
Bouts from the same fish are not independent: an active fish makes many bouts of every kind. Treating them as independent would inflate significance. A model that knows which measures come from the same fish (GEE) is therefore used.

### Model: Poisson GEE
- **Poisson:** a distribution suited to counts of events in a time interval; the model estimates a rate (bouts per second), with observation time as an offset.
- **GEE (generalized estimating equations):** accounts for measures from the same fish being correlated (fish = cluster, exchangeable correlation).
- **Covariates:** prey size and recording day, so the effect of hunger is estimated "at equal size and day".
- **Rate ratio (RR):** unfed rate / fed rate. RR 1.59 = 59% more in unfed fish; RR 0.5 = half.
- **95% CI:** the range in which the true value is plausible; if it does not include 1, the effect is significant.
- **p-value:** the probability of a difference at least this large if hunger had no effect. * < 0.05, ** < 0.01, *** < 0.001.

### Analysis 1: by prey size
- `count ~ condition + size + day` → overall RR.
- Same model with a **condition × size** interaction → RR for each size, corrected with **Benjamini–Hochberg** over the 7 sizes (corrected value = **q**), and a test of the interaction (does the effect change with size?).
- **Condition × day** interaction: is the effect the same on the three days?

### Analysis 2: time course within the 20 s
- Time as a continuous variable: `count ~ condition × time + size + day`. The interaction tests whether the response rises or falls over time differently in the two groups.
- Time as a category (10 bins of 2 s): unfed/fed RR for each bin, corrected with Benjamini–Hochberg over the 10 bins (reported in `stats_by_time_bin.csv`, not in the figures).

### Statistics shown in the figures
- **By prey size:** stars for each size (q), plus the overall RR with 95% CI and p-value, and the p-value of the condition × size interaction. If the interaction is not significant, stars on single sizes do not show that the effect is limited to those sizes.
- **Axis range (both figures by prey size):** the y axis stops at 0.6 per s so that the means are readable. Fish above it are drawn as triangles on the top edge; they are included in means, SEM and statistics (`RATE_AXIS_MAX` in the script).
- **Time course:** only the p-value of the condition × time interaction.
- All contrasts by size and by bin are in `stats_by_prey_size.csv` and `stats_by_time_bin.csv`.

### Error bars and bands
Mean ± **SEM** across fish: it shows how precise the mean is, not how much fish vary (the points of individual fish show that).

## 4. Results (three days, 39 fed / 42 unfed)

### Ipsilateral J-turns
- **All sizes:** RR **1.59** (95% CI 1.19–2.13, p = 0.002). Same effect on the three days (condition × day p = 0.65).
- **By size:** significant at 0.1 mm (RR 2.01, q = 0.012) and 0.3 mm (RR 1.88, q = 0.008); not significant at the other sizes (3 mm: RR 2.12, q = 0.099). The shape of the curve does not change (condition × size p = 0.22); peak at 0.3 mm in both groups.
- **Time course:** in unfed fish the rate increases over time, in fed fish it does not (condition × time p = 0.007). No difference in the first 4 s (0–2 s q = 0.41; 2–4 s q = 0.88); significant difference in every bin from 4 to 20 s (RR 1.56–2.23, q 0.004–0.044).

### Contralateral routine turns
- **All sizes:** RR 0.81 (CI 0.65–1.02, p = 0.08), not significant.
- **By size:** the effect depends on size (condition × size p = 0.009). Fewer contralateral routine turns in unfed fish at 0.1 mm (RR 0.48, q < 0.001), 0.3 mm (RR 0.65, q = 0.019) and 0.7 mm (RR 0.66, q = 0.019); no difference from 1 to 3 mm.
- **Time course:** same shape of the curve (condition × time p = 0.30); no significant bin (all q > 0.5).

## 5. Heatmaps (`plot_heatmaps.py`, no statistics)
- Windows: each 20 s presentation and the first 20 s after each presentation (pause).
- Per fish, bouts per category and direction divided by time; then mean across fish. Three panels: fed, unfed, unfed − fed.
- Three figures: by turn side (left/right), by ipsi/contra, and by side with each window split into 0–5, 5–10 and 10–20 s.
- Colours: inferno 0–0.3 bouts/s for rates; red–blue centred on 0 for the difference.

## 6. Limitations
- **Fixed order of sizes:** size and position in the session are confounded.
- **One presentation per size and side** per fish: single-fish measures are noisy.
- **Left/right convention:** prey −20° = left visual field (corrected on 18 Dec 2026; earlier heatmaps had prey sides swapped), bout sign −1 = left (BehaviorScreen). The two are consistent: J-turns toward the prey have the same sign as the prey arc. The ipsi/contra analyses never depended on the naming.
- **Contralateral routine turns as avoidance:** to be confirmed. In an exploratory analysis their rate during prey did not exceed the rate expected from the pauses; the fed/unfed difference may partly reflect fewer routine turns overall in unfed fish.
- **Oscillations in the time course** (peaks about every 3 s in both groups): probably linked to prey motion, to be checked against the protocol.
- No correction for multiple comparisons across behaviours and across analyses.

## 7. Methods paragraph

> Pose was estimated with SLEAP and missing keypoints were interpolated; fish with more than 40% interpolated frames were excluded before bout classification (39 fed, 42 unfed fish over three recording days). Bouts were classified with Megabouts; bouts with classifier probability ≤ 0.5 or with head–tail inversion in the tracking were discarded, and capture swims were removed after classification. Ipsilateral J-turns and contralateral routine turns were defined by whether the bout direction matched the side of prey onset. Counts per fish were compared between conditions with Poisson generalized estimating equations (exchangeable correlation, fish as cluster, log observation time as offset) including prey size and recording day as covariates; effects are reported as rate ratios with 95% confidence intervals and Wald tests. Size- and time-bin-specific contrasts were obtained from models with condition × size or condition × time-bin interactions and corrected with the Benjamini–Hochberg procedure; changes over the presentation were tested with a condition × time (continuous) interaction. Data are shown as mean ± SEM across fish.

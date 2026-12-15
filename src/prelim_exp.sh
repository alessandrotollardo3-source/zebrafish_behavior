#!/bin/bash
EXP="$1"
T="$HOME/prelim_$(basename "$EXP")"
PY="$(uv tool dir)/sleap/bin/python"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
mkdir -p "$T/results"
ln -sf "$EXP"/results/*_fish_*.mp4 "$EXP"/results/*_fish_*.metadata "$EXP"/results/stim_*_fish_*.json "$EXP"/results/tracking_*_fish_*.csv "$EXP"/results/[0-9]*_fish_*.csv "$T/results/"
echo "link: $(ls "$T"/results/*.metadata | wc -l) metadata, $(ls "$T"/results/stim_* | wc -l) stim, $(ls "$T"/results/tracking_* | wc -l) tracking, $(ls "$T"/results/*.mp4 | wc -l) video"
echo "##### CONVERSIONE"
for s in "$EXP"/predictions/*_fish_*.slp; do
  b=$(basename "${s%.slp}")
  case "$b" in *.partial) continue;; esac
  echo "=== $b"
  "$PY" ~/projects/slp_to_lp.py "$s" "$T" >> "$T/conversion_report.txt" 2>&1 || echo "ERRORE conversione $b"
done
conda activate BehaviorScreen
echo "##### ESCLUSIONE (>40% interpolati)"
python - "$T" <<'PY'
import sys, glob, os, re, shutil, pandas as pd
T = sys.argv[1]
os.makedirs(f'{T}/results/_excluded', exist_ok=True); os.makedirs(f'{T}/lightning_pose/_excluded', exist_ok=True)
for f in sorted(glob.glob(f'{T}/lightning_pose/*.csv')):
    d = pd.read_csv(f, header=[0,1,2], index_col=0)
    p = (d.xs('likelihood', axis=1, level=2) == 0).any(axis=1).mean() * 100
    b = os.path.basename(f)[:-4]
    out = p > 40
    print(f"{p:5.1f}%  {b[3:]}  {'ESCLUSO' if out else ''}")
    if out:
        shutil.move(f, f'{T}/lightning_pose/_excluded/')
        m = re.match(r'(.*min)\d+sec_(fish_\d+)$', b)
        meta = glob.glob(f'{T}/results/{m[1]}*sec_{m[2]}.metadata')
        print('   metadata spostati:', [os.path.basename(x) for x in meta])
        for x in meta: shutil.move(x, f'{T}/results/_excluded/')
PY
echo "##### MEGABOUTS"
cd ~/projects/BehaviorScreen
QT_QPA_PLATFORM=offscreen python -m BehaviorScreen.megabouts "$T" --cpu --metadata results --stimuli results --tracking results --lightning-pose lightning_pose --video results --video-timestamp results || { echo "ERRORE Megabouts"; exit 1; }
echo "##### HEATMAP"
python - "$T" <<'PY'
import sys, pandas as pd
T = sys.argv[1]
b = pd.read_csv(f'{T}/bouts.csv'); f = b['file'].astype(str)
b[f.str.contains('_WTfed')].to_csv(f'{T}/bouts_fed.csv', index=False)
b[f.str.contains('_WTunfed')].to_csv(f'{T}/bouts_unfed.csv', index=False)
fish = f.str.extract(r'dpf_([^_]+)_')[0] + ' ' + f.str.extract(r'(\d+h\d+min)')[0] + ' ' + f.str.extract(r'(fish_\d+)')[0]
print(fish.value_counts().sort_index().to_string())
print('fed:', f.str.contains('_WTfed').sum(), ' unfed:', f.str.contains('_WTunfed').sum(), ' totale:', len(b))
PY
export MPLBACKEND=Agg
python -m BehaviorScreen.plot "$T" BehaviorScreen/alessandro_prey.yaml --bouts-csv bouts_fed.csv --bouts-png bouts_fed.png
mv "$T/bout_frequency.csv" "$T/bout_frequency_fed.csv"
python -m BehaviorScreen.plot "$T" BehaviorScreen/alessandro_prey.yaml --bouts-csv bouts_unfed.csv --bouts-png bouts_unfed.png
mv "$T/bout_frequency.csv" "$T/bout_frequency_unfed.csv"
mkdir -p "$EXP/prelim"
cp "$T"/*.png "$T"/*.csv "$T/conversion_report.txt" "$EXP/prelim/"
echo "FINITO"

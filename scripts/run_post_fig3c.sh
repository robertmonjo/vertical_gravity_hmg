#!/usr/bin/env bash
set -e
SCRIPTS=/c/Users/rober/OneDrive/Documents/Codex_Portatil/vertical_gravity_hmg/scripts
OUT=/c/Users/rober/OneDrive/Documents/Codex_Portatil/vertical_gravity_hmg/outputs

echo "[$(date '+%H:%M:%S')] post-fig3c: Waiting for all 100 draws..."
while true; do
  N=$(ls "$OUT"/fig3c_stochastic_mc100_fig3c_*_radial.csv 2>/dev/null | wc -l)
  echo "[$(date '+%H:%M:%S')] post-fig3c: $N/100 radial draws done"
  if [ "$N" -ge 100 ]; then
    break
  fi
  sleep 60
done

echo "[$(date '+%H:%M:%S')] post-fig3c: Waiting for summary.csv..."
while [ ! -f "$OUT/fig3c_stochastic_mc100_summary.csv" ]; do
  sleep 10
done

echo "[$(date '+%H:%M:%S')] post-fig3c: Running HMG common-s fit..."
cd "$SCRIPTS"
python fit_hmg_common_s_fig3c.py

echo "[$(date '+%H:%M:%S')] post-fig3c: HMG fit done. Generating figure..."
python make_fig3c_common_baryon_radial_vertical.py

echo "[$(date '+%H:%M:%S')] post-fig3c: All done."

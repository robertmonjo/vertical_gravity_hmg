#!/usr/bin/env bash
set -e
SCRIPTS=/c/Users/rober/OneDrive/Documents/Codex_Portatil/vertical_gravity_hmg/scripts
OUT=/c/Users/rober/OneDrive/Documents/Codex_Portatil/vertical_gravity_hmg/outputs

echo "[post-mc100] Waiting for all 100 draws..."
while true; do
  N=$(ls "$OUT"/fig2c_weighted_hybrid_mc100_fig2b_*_radial.csv 2>/dev/null | wc -l)
  echo "[post-mc100] $N/100 radial draws done"
  if [ "$N" -ge 100 ]; then
    break
  fi
  sleep 60
done

echo "[post-mc100] All draws done. Waiting for summary.csv..."
while [ ! -f "$OUT/fig2c_weighted_hybrid_mc100_summary.csv" ]; do
  sleep 10
done

echo "[post-mc100] Build complete. Running HMG common-s fit..."
cd "$SCRIPTS"
python fit_hmg_common_s_fig2c.py

echo "[post-mc100] HMG fit done. Generating figure..."
python make_fig2c_common_baryon_radial_vertical.py

echo "[post-mc100] Figure done."

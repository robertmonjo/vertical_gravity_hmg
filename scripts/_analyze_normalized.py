"""Normalized comparison: chi2_nu / chi2_nu_Einasto(same draw)."""
import csv, numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "outputs"

rows = []
with open(OUT / "qcopula_mc100_einasto_vs_hmg_detail.csv") as f:
    for row in csv.DictReader(f):
        rows.append({k: float(v) if k not in ("scenario", "winner") else v
                     for k, v in row.items()})

ein  = np.array([r["chi2_nu_einasto"] for r in rows])
hmg  = np.array([r["chi2_nu_hmg_k1"]  for r in rows])

# Normalization 1: per draw (ratio = HMG / Einasto_same_draw)
ratio = hmg / ein

# Normalization 2: per 2.52 (main pipeline CDM Einasto p50)
REF = 2.52
ein_norm = ein / REF
hmg_norm = hmg / REF

pcts = [5, 16, 50, 84, 95]

print("=== Ratio chi2_nu_HMG / chi2_nu_Einasto (same draw) ===")
print(f"  min={ratio.min():.3f}  "
      + "  ".join(f"p{p}={np.percentile(ratio,p):.3f}" for p in pcts)
      + f"  max={ratio.max():.3f}")
print(f"  HMG wins (ratio < 1): {int(np.sum(ratio < 1))}/100")
print(f"  Draws with ratio < 1.10 (within 10%): {int(np.sum(ratio < 1.10))}/100")
print(f"  Draws with ratio > 2.0  (HMG 2x worse): {int(np.sum(ratio > 2.0))}/100")

print(f"\n=== chi2_nu / 2.52 (reference = CDM Einasto p50 main pipeline) ===")
print(f"  CDM Einasto (qcopula): "
      + "  ".join(f"p{p}={np.percentile(ein_norm,p):.3f}" for p in pcts))
print(f"  HMG k=1    (qcopula): "
      + "  ".join(f"p{p}={np.percentile(hmg_norm,p):.3f}" for p in pcts))

# Draws where both models are within 1.5x the reference
both_ok = np.sum((ein_norm < 1.5) & (hmg_norm < 1.5))
print(f"\n  Draws where both < 1.5x reference: {both_ok}/100")
print(f"  Draws where HMG < 1.5x AND Einasto >= 1.5x (HMG much better): "
      f"{int(np.sum((hmg_norm < 1.5) & (ein_norm >= 1.5)))}/100")
print(f"  Draws where Einasto < 1.2x BUT HMG > 2x: "
      f"{int(np.sum((ein_norm < 1.2) & (hmg_norm > 2.0)))}/100")

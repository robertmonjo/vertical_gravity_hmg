"""
Diagnostic: compare baryon_band.csv (precomputed hybrid envelope)
vs the p16/p84 of the 100 MC100 baryonic draws (model_baryonic_radial.csv).

Both should correspond to nbar4 (MI+LW+B2+MM).
Output: internal_doc/check_baryon_band_vs_mc100.png
"""
import csv
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "release_final"
DATA = ROOT / "data"
OUT4 = ROOT / "outputs" / "nbar4"

# ── baryon_band.csv (precomputed envelope) ────────────────────────────────────
with open(DATA / "baryon_band.csv", newline="", encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh))
R_band   = np.array([float(r["R_kpc"])      for r in rows])
p16_band = np.array([float(r["hybrid_p16"])     for r in rows])
p50_band = np.array([float(r["hybrid_center"]) for r in rows])
p84_band = np.array([float(r["hybrid_p84"])     for r in rows])

# ── model_baryonic_radial.csv (MC100 draws, nbar4) ───────────────────────────
with open(OUT4 / "model_baryonic_radial.csv", newline="", encoding="utf-8") as fh:
    raw = list(csv.DictReader(fh))
# Last row is chi2 — skip it
draw_cols = [k for k in raw[0].keys() if k.startswith("b")]
rows_mc = [r for r in raw if not r["R_kpc"].startswith("chi2")]
R_mc  = np.array([float(r["R_kpc"]) for r in rows_mc])
draws = np.array([[float(r[c]) for c in draw_cols] for r in rows_mc])  # shape (N_R, 100)

p16_mc = np.percentile(draws, 16, axis=1)
p50_mc = np.percentile(draws, 50, axis=1)
p84_mc = np.percentile(draws, 84, axis=1)

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True,
                         gridspec_kw={"height_ratios": [2.5, 1], "hspace": 0.06})

ax = axes[0]
ax.fill_between(R_band, p16_band, p84_band, color="steelblue", alpha=0.25,
                label="baryon_band.csv  p16–p84 (precomputed)")
ax.plot(R_band, p50_band, color="steelblue", lw=1.8, label="baryon_band.csv  p50")

ax.fill_between(R_mc, p16_mc, p84_mc, color="tomato", alpha=0.25,
                label="MC100 draws  p16–p84 (nbar4)")
ax.plot(R_mc, p50_mc, color="tomato", lw=1.2, ls="--", label="MC100 draws  p50")

ax.set_ylabel(r"$v_N(R)$  [km/s]")
ax.set_xlim(0, 120)
ax.set_ylim(100, 350)
ax.legend(fontsize=9)
ax.set_title("Baryonic band: precomputed envelope vs MC100 draw percentiles (nbar4)", fontsize=11)
ax.grid(alpha=0.3)

# Residual panel: MC100 p50 − band p50 (interpolated to band R grid)
p50_mc_interp = np.interp(R_band, R_mc, p50_mc)
p16_mc_interp = np.interp(R_band, R_mc, p16_mc)
p84_mc_interp = np.interp(R_band, R_mc, p84_mc)

ax2 = axes[1]
ax2.axhline(0, color="k", lw=0.8)
ax2.fill_between(R_band, p16_mc_interp - p16_band, p84_mc_interp - p84_band,
                 color="gray", alpha=0.2, label="MC100 band width − precomputed band width")
ax2.plot(R_band, p50_mc_interp - p50_band, color="tomato", lw=1.2, label="Δp50 (MC − precomputed)")
ax2.axhline(0, color="steelblue", lw=0.6, ls=":")
ax2.set_ylabel(r"$\Delta v_N$  [km/s]")
ax2.set_xlabel(r"$R$  [kpc]")
ax2.legend(fontsize=8)
ax2.grid(alpha=0.3)
ax2.set_ylim(-30, 30)

out_path = Path(__file__).parent / "check_baryon_band_vs_mc100.png"
fig.savefig(out_path, dpi=160, bbox_inches="tight")
print(f"Saved: {out_path}")
plt.close(fig)

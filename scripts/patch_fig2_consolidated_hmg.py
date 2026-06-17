"""
Patch fig3c_stochastic_mc100 per-draw CSVs with the CORRECT single-s HMG
curves from fig2_consolidated_hmg_common_s_mc100_curves.npz (pre-computed by
fit_hmg_common_s_fig3c.py using target_v from generate_targets, not v_n_3d).

Also rebuilds percentile and stats-summary files using
fig2_consolidated_hmg_common_s_mc100_detail.csv.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT   = Path(__file__).resolve().parents[1]
OUT    = ROOT / "outputs"
PREFIX = "fig2_consolidated_mc100"
HMG    = "HMG anis. s>1"
HMG_B  = "HMG_anis_s1"
PCTS   = [5, 16, 50, 84, 95]


def main():
    # ── load correct single-s curves ──────────────────────────────────────────
    npz   = np.load(OUT / "fig2_consolidated_hmg_common_s_mc100_curves.npz", allow_pickle=True)
    r_rad = npz["R_kpc"]          # (1038,)
    r_vrt = npz["R_vertical_kpc"] # (44,)
    radial_curves  = npz["radial"]    # (100, 1038) – km/s
    vertical_curves = npz["vertical"] # (100, 44)   – km²/s²
    N = radial_curves.shape[0]
    print(f"Loaded {N} draws from npz: radial={radial_curves.shape} vert={vertical_curves.shape}")

    # ── load correct chi2 stats ────────────────────────────────────────────────
    detail = list(csv.DictReader((OUT / "fig2_consolidated_hmg_common_s_mc100_detail.csv")
                                 .open(encoding="utf-8", newline="")))
    chi2_nu_vals = np.array([float(r["chi2_nu"]) for r in detail])
    chi2_r_vals  = np.array([float(r["chi2_radial"]) for r in detail])
    chi2_z_vals  = np.array([float(r["chi2_vertical"]) for r in detail])
    chi2_t_vals  = np.array([float(r["chi2_total"]) for r in detail])
    print(f"chi2_nu: p16={np.percentile(chi2_nu_vals,16):.3f} "
          f"p50={np.percentile(chi2_nu_vals,50):.3f} "
          f"p84={np.percentile(chi2_nu_vals,84):.3f}")

    # ── patch per-draw radial CSVs ─────────────────────────────────────────────
    for i in range(N):
        path = OUT / f"{PREFIX}_{i+1:03d}_radial.csv"
        rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
        # The npz R_kpc grid should match the CSV R_kpc; verify first row
        if abs(float(rows[0]["R_kpc"]) - r_rad[0]) > 0.01:
            print(f"WARNING: R_kpc mismatch draw {i+1}: csv={rows[0]['R_kpc']} npz={r_rad[0]}")
        for j, row in enumerate(rows):
            row[HMG] = f"{radial_curves[i, j]:.8g}"
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        if (i + 1) % 25 == 0:
            print(f"  patched radial {i+1}/{N}")

    # ── patch per-draw vertical CSVs ──────────────────────────────────────────
    for i in range(N):
        path = OUT / f"{PREFIX}_{i+1:03d}_vertical.csv"
        rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
        for j, row in enumerate(rows):
            row[HMG] = f"{vertical_curves[i, j]:.8g}"
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        if (i + 1) % 25 == 0:
            print(f"  patched vertical {i+1}/{N}")

    # ── rebuild radial percentiles file ────────────────────────────────────────
    rad_path = OUT / f"{PREFIX}_radial_percentiles.csv"
    rad_rows = list(csv.DictReader(rad_path.open(encoding="utf-8", newline="")))
    for j, row in enumerate(rad_rows):
        vals = radial_curves[:, j]
        for p in PCTS:
            row[f"{HMG_B}_p{p}"] = f"{float(np.percentile(vals, p)):.8g}"
        row[f"{HMG_B}_min"] = f"{float(vals.min()):.8g}"
        row[f"{HMG_B}_max"] = f"{float(vals.max()):.8g}"
    with rad_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rad_rows[0].keys()))
        writer.writeheader()
        writer.writerows(rad_rows)
    print("Rebuilt radial percentiles.")

    # ── rebuild vertical percentiles file ──────────────────────────────────────
    vrt_path = OUT / f"{PREFIX}_vertical_percentiles.csv"
    vrt_rows = list(csv.DictReader(vrt_path.open(encoding="utf-8", newline="")))
    for j, row in enumerate(vrt_rows):
        vals = vertical_curves[:, j]
        for p in PCTS:
            row[f"{HMG_B}_p{p}"] = f"{float(np.percentile(vals, p)):.8g}"
        row[f"{HMG_B}_min"] = f"{float(vals.min()):.8g}"
        row[f"{HMG_B}_max"] = f"{float(vals.max()):.8g}"
    with vrt_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(vrt_rows[0].keys()))
        writer.writeheader()
        writer.writerows(vrt_rows)
    print("Rebuilt vertical percentiles.")

    # ── update stats summary ────────────────────────────────────────────────────
    stats_path = OUT / f"{PREFIX}_stats_summary.csv"
    stats_rows = list(csv.DictReader(stats_path.open(encoding="utf-8", newline="")))
    stats_rows = [r for r in stats_rows if r.get("model", "").strip() != HMG]
    fields = ["model", "quantity"] + [f"p{p}" for p in PCTS]
    for qty, vals in [("chi2_radial", chi2_r_vals), ("chi2_vertical", chi2_z_vals),
                      ("chi2_total", chi2_t_vals), ("chi2_nu", chi2_nu_vals)]:
        stats_rows.append({
            "model": HMG, "quantity": qty,
            **{f"p{p}": f"{float(np.percentile(vals, p)):.9g}" for p in PCTS},
        })
    with stats_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(stats_rows)
    print("Updated stats summary.")
    print(f"\nFinal HMG single-s chi2_nu: "
          f"p16={np.percentile(chi2_nu_vals,16):.3f} "
          f"p50={np.percentile(chi2_nu_vals,50):.3f} "
          f"p84={np.percentile(chi2_nu_vals,84):.3f}")


if __name__ == "__main__":
    main()

"""Auxiliary script — direct CDM_Einasto best-fit using Wang+2026 observations.

Uses the 34 radial points from wang2026_rotation_curve.csv and the 44 vertical
points from wang2026_vertical_potential.csv (78 total) — exactly Wang et al. 2026's
own observational dataset, not the compiled 152-point multi-source catalog.

For each baryonic config:
  1. Takes the centre of the baryon band (hybrid_center, 1 draw)
  2. Computes phi_N / vc_N with the Imig+2025 Poisson solver
  3. Directly optimises CDM_Einasto (3 params) against Wang's 78 obs points
  4. Reports chi2_nu floor and rad/vert decomposition

Does NOT overwrite any existing scripts or CSV outputs.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav.observations import vertical_arrays, load_observations
from vgrav.baryonic import load_baryon_band, make_radial_grid, imig_precompute, calibrate_imig_draw
from vgrav.solver import make_grid, phi_difference, radial_speed, blend_outer
from vgrav.models import predict_cdm_einasto_per_draw
from vgrav.chi2 import chi2_radial, chi2_vertical
from vgrav._constants import G

CONFIGS = {
    "mcgaugh_imig": "baryon_band_mcgaugh_imig.csv",
    "lian_wang":    "baryon_band_lian_wang.csv",
    "de_salas":     "baryon_band_de_salas.csv",
    "mcmillan":     "baryon_band_mcmillan.csv",
}
MODEL_K = 3  # CDM_Einasto: log10_rho_local, log10_rs, alpha


def load_wang_radial() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load Wang+2026 rotation curve: 34 points, sigma = sigma_total_kms."""
    p = ROOT / "data" / "wang2026_rotation_curve.csv"
    rr, vv, ss = [], [], []
    with open(p, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rr.append(float(row["R_kpc"]))
            vv.append(float(row["vc_kms"]))
            ss.append(float(row["sigma_total_kms"]))
    return np.array(rr), np.array(vv), np.array(ss)


def main() -> None:
    # Wang+2026 radial: 34 pts
    rr_w, vv_w, ss_w = load_wang_radial()
    # Wang+2026 vertical: 44 pts
    _rot, vert = load_observations()
    rv, zv, phi_obs, sig_phi, sig_z = vertical_arrays(vert=vert)

    n_rad  = len(rr_w)   # 34
    n_vert = len(rv)     # 44
    n_wang = n_rad + n_vert  # 78
    dof    = n_wang - MODEL_K  # 75

    print("=== CDM_Einasto direct best-fit — Wang+2026 observations only ===")
    print(f"Radial: {n_rad} pts (wang2026_rotation_curve.csv, sigma_total_kms)")
    print(f"Vertical: {n_vert} pts (wang2026_vertical_potential.csv)")
    print(f"N_Wang={n_wang}  k={MODEL_K}  dof={dof}")
    print()
    print("Building Imig+2025 Poisson basis (13 solves, one-time)...", flush=True)
    cyl_grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
    precomp  = imig_precompute(cyl_grid)
    print("Basis ready.\n")

    r_grid = make_radial_grid(r_obs=rr_w)

    print(f"{'Config':<16} {'vc_bar@8':<10} {'chi2_nu':<10} {'chi2_nu_rad':<13} {'chi2_nu_vert'}")
    print("-" * 65)

    for config, band_file in CONFIGS.items():
        band_path = ROOT / "data" / band_file
        if not band_path.exists():
            print(f"{config:<16} band CSV not found — skipping")
            continue

        band     = load_baryon_band(band_path)
        vc_center = band["hybrid_center"]
        r_band    = band["R_kpc"]
        vc_at8    = float(np.interp(8.0, r_band, vc_center))

        # Single Poisson solve for the band centre
        _rho, total_mass, phi_N, _w = calibrate_imig_draw(precomp, vc_center, r_band)
        vc_N = radial_speed(cyl_grid, phi_N, r_grid)
        vc_N = blend_outer(r_grid, vc_N, np.sqrt(G * total_mass / np.maximum(r_grid, 1e-9)))
        phi_n = phi_difference(cyl_grid, phi_N, rv, zv)

        # Optimise CDM_Einasto against Wang's 78 obs points
        vc_m, phi_m, _theta = predict_cdm_einasto_per_draw(
            r_grid, vc_N, phi_n, rv, zv,
            rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
        )

        cr = chi2_radial(vc_m, r_grid, rr_w, vv_w, ss_w)
        cz = chi2_vertical(phi_m, rv, zv, rv, zv, phi_obs, sig_phi, sig_z)
        chi2_nu      = (cr + cz) / dof
        chi2_nu_rad  = cr / dof
        chi2_nu_vert = cz / dof

        print(f"{config:<16} {vc_at8:<10.1f} {chi2_nu:<10.3f} {chi2_nu_rad:<13.3f} {chi2_nu_vert:.3f}")

    print()
    print("(MC100 p50 uses 196 pts compiled catalog; this script uses Wang's 78 pts directly)")


if __name__ == "__main__":
    main()

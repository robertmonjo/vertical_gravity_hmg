"""Reproduce Wang+2026 Table 1 using their exact disc model.

Wang+2026 (arXiv:2605.10857) uses:
  - Disc: stellar_density() with rho_sun_thin=0.0462, rho_sun_thick=0.00511 Msun/pc^3
    (same functional form / geometry as baryonic.py, but fitted local normalisations)
  - Gas: HI + H2 (identical to baryonic.py)
  - Bulge: 2-Gaussian (identical to baryonic.py)
  - Observational data: 34 radial + 44 vertical = 78 points

Key finding: baryonic.py already encodes Wang+2026's disc model exactly.
The only difference is 2 free parameters (rho_sun_thin, rho_sun_thick) vs
our 12-weight Imig calibration.

This script:
  1. Builds Wang's disc density using their best-fit normalisations
  2. Solves Poisson ONCE (no Imig calibration)
  3. Fits CDM_Einasto, CDM_NFW, and evaluates QUMOND variants
  4. Uses Wang's 34+44=78 observational points
  5. Compares chi2_nu directly with Wang+2026 Table 1

Wang+2026 Table 1 (total errors, Scenario 2):
  CDM_Einasto = 1.22
  CDM_NFW     = 1.27
  STVG        = 1.58
  Simple MOND = 3.94
  Std MOND    = 4.21
  RAR MOND    = 3.90
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

sys.meta_path = [f for f in sys.meta_path if getattr(f, '__name__', '') != '_EditableFinder']

from vgrav.observations import load_observations, vertical_arrays
from vgrav.baryonic import stellar_density, gas_density, bulge_density, make_radial_grid
from vgrav.solver import make_grid, solve_newtonian, phi_difference, radial_speed, blend_outer
from vgrav.models import predict_cdm_einasto_per_draw, predict_cdm_nfw_per_draw, predict_mond_proxy
from vgrav.chi2 import chi2_radial, chi2_vertical
from vgrav._constants import G

# ── Wang+2026 best-fit disc normalisations (Table S4, Einasto CDM scenario) ──
# Fiducial: rho_sun_thin=0.045, rho_sun_thick=0.00525 Msun/pc^3
WANG_RHO_SUN_THIN  = 0.0462   # Msun/pc^3  (= 1.0267 × fiducial)
WANG_RHO_SUN_THICK = 0.00511  # Msun/pc^3  (= 0.9733 × fiducial)
S_THIN  = WANG_RHO_SUN_THIN  / 0.045    # 1.02667
S_THICK = WANG_RHO_SUN_THICK / 0.00525  # 0.97333

MODEL_K = {
    "cdm_einasto": 3,
    "cdm_nfw": 2,
    "qumond_simple": 0,
    "qumond_standard": 0,
    "qumond_mls": 0,
}
WANG_K_EXTRA = 2   # Wang also fits rho_sun_thin + rho_sun_thick jointly


def load_wang_radial() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load Wang+2026 rotation curve: 34 pts (sigma = sigma_total_kms)."""
    p = ROOT / "data" / "wang2026_rotation_curve.csv"
    rr, vv, ss = [], [], []
    with open(p, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rr.append(float(row["R_kpc"]))
            vv.append(float(row["vc_kms"]))
            ss.append(float(row["sigma_total_kms"]))
    return np.array(rr), np.array(vv), np.array(ss)


def main() -> None:
    # Load Wang+2026 observations
    rr_w, vv_w, ss_w = load_wang_radial()
    _rot, vert = load_observations()
    rv, zv, phi_obs, sig_phi, sig_z = vertical_arrays(vert=vert)
    n_rad, n_vert = len(rr_w), len(rv)
    n_wang = n_rad + n_vert

    print("=== Reproducing Wang+2026 Table 1 — exact disc model ===")
    print(f"Wang disc: rho_sun_thin={WANG_RHO_SUN_THIN} (s={S_THIN:.4f}),  "
          f"rho_sun_thick={WANG_RHO_SUN_THICK} (s={S_THICK:.4f}) Msun/pc^3")
    print(f"Observational data: {n_rad} radial + {n_vert} vertical = {n_wang} points")
    print()
    print("Building cylindrical grid and solving Poisson for Wang disc...", flush=True)

    cyl_grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
    RR, ZZ = np.meshgrid(cyl_grid.R, cyl_grid.z, indexing="ij")

    rho_N = (
        stellar_density(RR, ZZ, True,  scale=S_THIN)
        + stellar_density(RR, ZZ, False, scale=S_THICK)
        + gas_density(RR, ZZ, True)
        + gas_density(RR, ZZ, False)
        + bulge_density(RR, ZZ)
    )
    mass_N, phi_N = solve_newtonian(cyl_grid, rho_N)

    r_grid = make_radial_grid(r_obs=rr_w)
    vc_N = radial_speed(cyl_grid, phi_N, r_grid)
    vc_N = blend_outer(r_grid, vc_N, np.sqrt(G * mass_N / np.maximum(r_grid, 1e-9)))
    vc_at8 = float(np.interp(8.0, r_grid, vc_N))

    phi_n_at_obs = phi_difference(cyl_grid, phi_N, rv, zv)

    print(f"Wang disc vc_bar@8 = {vc_at8:.1f} km/s  (Wang reports ~153.7 for lian_wang band)")
    print(f"Total baryonic mass = {mass_N:.3e} Msun")
    print()

    results = {}

    # ── CDM_Einasto ──────────────────────────────────────────────────────────
    print("Fitting CDM_Einasto...", flush=True)
    vc_cdm_e, phi_cdm_e, theta_e = predict_cdm_einasto_per_draw(
        r_grid, vc_N, phi_n_at_obs, rv, zv,
        rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
    )
    cr_e = chi2_radial(vc_cdm_e, r_grid, rr_w, vv_w, ss_w)
    cz_e = chi2_vertical(phi_cdm_e, rv, zv, rv, zv, phi_obs, sig_phi, sig_z)
    results["cdm_einasto"] = (cr_e, cz_e, theta_e)
    print(f"  CDM_Einasto params: log10_rho={theta_e[0]:.3f}, log10_rs={theta_e[1]:.3f}, alpha={theta_e[2]:.3f}")

    # ── CDM_NFW ───────────────────────────────────────────────────────────────
    print("Fitting CDM_NFW...", flush=True)
    vc_cdm_n, phi_cdm_n, theta_n = predict_cdm_nfw_per_draw(
        r_grid, vc_N, phi_n_at_obs, rv, zv,
        rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
    )
    cr_n = chi2_radial(vc_cdm_n, r_grid, rr_w, vv_w, ss_w)
    cz_n = chi2_vertical(phi_cdm_n, rv, zv, rv, zv, phi_obs, sig_phi, sig_z)
    results["cdm_nfw"] = (cr_n, cz_n, theta_n)

    # ── QUMOND variants (algebraic proxy) ────────────────────────────────────
    # qumond_mls uses kind="rar" internally (RAR interpolation function)
    qumond_map = {"qumond_simple": "simple", "qumond_standard": "standard", "qumond_mls": "rar"}
    for tag, kind in qumond_map.items():
        print(f"Evaluating {tag}...", flush=True)
        vc_q, phi_q = predict_mond_proxy(r_grid, vc_N, phi_n_at_obs, rv, kind=kind)
        cr_q = chi2_radial(vc_q, r_grid, rr_w, vv_w, ss_w)
        cz_q = chi2_vertical(phi_q, rv, zv, rv, zv, phi_obs, sig_phi, sig_z)
        results[tag] = (cr_q, cz_q, None)

    # ── Summary table ─────────────────────────────────────────────────────────
    print()
    print("=" * 85)
    print(f"{'Model':<20} {'k_our':>6} {'chi2_nu(ours)':>14} {'k_Wang':>8} "
          f"{'chi2_nu(Wang)':>14} {'Wang Table1':>11}")
    print("=" * 85)
    wang_table1 = {
        "cdm_einasto": 1.22, "cdm_nfw": 1.27,
        "qumond_simple": 3.94, "qumond_standard": 4.21, "qumond_mls": 3.90,
    }
    for model, (cr, cz, _) in results.items():
        k_our = MODEL_K[model]
        k_wang = k_our + WANG_K_EXTRA
        dof_our  = n_wang - k_our
        dof_wang = n_wang - k_wang
        chi2_tot = cr + cz
        nu_our  = chi2_tot / dof_our
        nu_wang = chi2_tot / dof_wang
        pub = wang_table1.get(model, "—")
        pub_str = f"{pub:.2f}" if isinstance(pub, float) else pub
        print(f"  {model:<18} {k_our:>6} {nu_our:>14.3f} {k_wang:>8} {nu_wang:>14.3f} {pub_str:>11}")

    print("=" * 85)
    print()
    print("Notes:")
    print(f"  chi2_nu(ours)  = chi2_total / (N_Wang - k_model)  [disc fixed at Wang best-fit]")
    print(f"  chi2_nu(Wang)  = chi2_total / (N_Wang - k_model - 2)  [+2 disc DOF as Wang does]")
    print(f"  Wang Table 1 reports Scenario 2 (total errors)")
    print()
    print("Radial / vertical decomposition:")
    for model, (cr, cz, _) in results.items():
        k_our = MODEL_K[model]
        dof = n_wang - k_our
        print(f"  {model:<20}  chi2_nu_rad={cr/dof:.3f}  chi2_nu_vert={cz/dof:.3f}")


if __name__ == "__main__":
    main()

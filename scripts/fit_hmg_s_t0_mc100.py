"""2-parameter HMG fit (s, t0) on the MC100 ensemble.

Extends the k=1 common-s fit by also freeing the cosmic age t0
(currently fixed at the Planck value 13.80 Gyr = 14.113 kpc/(km/s)).

Free parameters (k=2):
  s   -- neighbourhood scale (>1)
  t0  -- effective Hubble time in kpc/(km/s); Planck value ~14.113

t0 enters as: (a) the boost prefactor 2c/t0 (radial) and c/t0 (vertical),
and (b) through v_H = r/t0 inside xi_s.  In the dominant regime these
partially cancel (x ~ s^{3/2} independent of t0), but the subdominant 1/6
term in epsilon_s^2 breaks the degeneracy in the outer Galaxy.

Strategy: 1D grid scan over t0 (25 values, 8-20 Gyr), minimize_scalar over
log_s for each t0, then L-BFGS-B local refinement from best grid point.

Outputs:
  outputs/fig2_consolidated_hmg_s_t0_mc100_detail.csv
  outputs/fig2_consolidated_hmg_s_t0_mc100_summary.csv
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from build_fig2_consolidated_baryonic_models import read_table
from build_fig2_consolidated_mc100 import N_DRAWS, PREFIX as BUILD_PREFIX, generate_targets
from fit_hmg_sR_sZ import integrate_delta_force
from make_fig2_radial_extended import collect_radial_fit_constraints
from reproduce_fig1_fit import vertical_force_from_phi
from run_comparisons import C_KMS, T0_KPC_PER_KMS, parse_tex_tables

OUT = ROOT / "outputs"
PREFIX = "fig2_consolidated_hmg_s_t0_mc100"
N_PRIMARY = 196
GAMMA_U = math.pi / 3.0
GAMMA_CEN = 0.49 * math.pi     # fixed, same as k=1
GYR_TO_T0 = T0_KPC_PER_KMS / 13.80   # kpc/(km/s) per Gyr


# ---------------------------------------------------------------------------
# HMG functions with t0 as free parameter
# ---------------------------------------------------------------------------

def _angular_q(x):
    """cos(gamma_s)/gamma_s with fixed gamma_U=pi/3, gamma_cen=0.49*pi."""
    x = np.maximum(np.asarray(x, dtype=float), 1e-12)
    delta = np.abs(x * x - 1.0) / (x * x + 1.0)
    s2 = (math.sin(GAMMA_U) ** 2
          + (math.sin(GAMMA_CEN) ** 2 - math.sin(GAMMA_U) ** 2) * delta)
    gamma = np.arcsin(np.sqrt(np.clip(s2, 0.0, 1.0)))
    return np.cos(gamma) / gamma


def _hmg_radial(v2_n, radius, s, t0):
    g_n = np.maximum(v2_n / np.maximum(radius, 1e-12), 1e-12)
    v_h = radius / t0
    eps = np.sqrt(2.0 * v2_n / (s ** 3 * v_h * v_h) + 1.0 / 6.0)
    x = np.sqrt(2.0 * np.maximum(v2_n, 1e-12)) / (eps * v_h)
    q = _angular_q(x)
    extra = 2.0 * C_KMS / t0 * q
    return np.sqrt(np.maximum(np.sqrt(1.0 + extra / g_n) * v2_n, 0.0))


def _hmg_vertical(Rv, zv, v2_n_vert, phi_n, s, t0):
    """Eq. 27 vertical branch with free t0."""
    r = np.sqrt(Rv * Rv + zv * zv)
    k_z_n = vertical_force_from_phi(phi_n, Rv, zv)
    g_r_n = np.maximum(v2_n_vert / np.maximum(Rv, 1e-9), 1e-12)
    g_n = np.sqrt(g_r_n * g_r_n + k_z_n * k_z_n)
    v2_space = np.maximum(r * g_n, 1e-12)
    v_h = r / t0
    eps_z = np.sqrt(2.0 * v2_space / (s ** 3 * v_h * v_h) + 1.0 / 6.0)
    x_z = np.sqrt(2.0 * v2_space) / (eps_z * v_h)
    q_z = _angular_q(x_z)
    extra_space = C_KMS / t0 * q_z
    delta_k = extra_space * zv / np.maximum(r, 1e-12)
    return phi_n + integrate_delta_force(delta_k, Rv, zv)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    band = read_table(OUT / "fig2c_weighted_hybrid_baryon_band.csv")
    r_line = band["R_kpc"]
    targets, _low, _high = generate_targets(band, r_line)

    rot, vert = parse_tex_tables()
    radial_obs, _ = collect_radial_fit_constraints(rot)
    rr, vv, ss = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    rv = np.array([row["R_kpc"] for row in vert])
    zv = np.array([row["z_kpc"] for row in vert])
    phi_obs = np.array([row["Phi_kms2"] for row in vert])
    sig_phi = np.array([row["sigma_Phi_kms2"] for row in vert])
    sig_z = np.array([row["sigma_z_kpc"] for row in vert])

    # Load k=1 results for comparison (if available)
    k1_path = OUT / "fig2_consolidated_hmg_common_s_mc100_detail.csv"
    k1_chi2 = {}
    if k1_path.exists():
        for row in csv.DictReader(k1_path.open(encoding="utf-8")):
            k1_chi2[row["scenario"]] = float(row["chi2_nu"])

    # t0 grid: 25 values from 8 to 20 Gyr
    T0_GRID = np.linspace(8.0 * GYR_TO_T0, 20.0 * GYR_TO_T0, 25)

    rows = []

    for draw_id, (_label, target_v, _u) in enumerate(targets, start=1):
        scenario = f"{draw_id:03d}"
        radial_tbl = read_table(OUT / f"{BUILD_PREFIX}_{scenario}_radial.csv")
        vertical_tbl = read_table(OUT / f"{BUILD_PREFIX}_{scenario}_vertical.csv")
        v_n_3d = radial_tbl["Baryonic_3D"]
        phi_n = vertical_tbl["Baryonic_3D"]
        v2_target = target_v * target_v
        v2_n_vert = np.interp(rv, r_line, v_n_3d * v_n_3d)

        def chi2_given_s_t0(s, t0):
            vc_line = _hmg_radial(v2_target, r_line, s, t0)
            phi = _hmg_vertical(rv, zv, v2_n_vert, phi_n, s, t0)
            vc = np.interp(rr, r_line, vc_line)
            kz = vertical_force_from_phi(phi, rv, zv)
            sig_eff = np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)
            chi_r = float(np.sum(((vc - vv) / ss) ** 2))
            chi_z = float(np.sum(((phi - phi_obs) / sig_eff) ** 2))
            return chi_r + chi_z, chi_r, chi_z

        # Step 1: grid scan over t0, optimize s for each
        best_chi2 = float("inf")
        best_s, best_t0 = 2.2, T0_KPC_PER_KMS
        for t0_trial in T0_GRID:
            res = minimize_scalar(
                lambda log_s: chi2_given_s_t0(math.exp(log_s), t0_trial)[0],
                bounds=(0.0, math.log(300.0)),
                method="bounded",
                options={"xatol": 1e-6, "maxiter": 300},
            )
            s_trial = math.exp(float(res.x))
            chi2_trial = float(res.fun)
            if chi2_trial < best_chi2:
                best_chi2 = chi2_trial
                best_s, best_t0 = s_trial, t0_trial

        # Step 2: local refinement
        t0_lo = 8.0 * GYR_TO_T0
        t0_hi = 20.0 * GYR_TO_T0
        fit = minimize(
            lambda p: chi2_given_s_t0(math.exp(p[0]), p[1])[0],
            [math.log(best_s), best_t0],
            method="L-BFGS-B",
            bounds=[(0.0, math.log(300.0)), (t0_lo, t0_hi)],
            options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 2000},
        )
        s_opt = math.exp(float(fit.x[0]))
        t0_opt = float(fit.x[1])
        t0_gyr = t0_opt / GYR_TO_T0
        chi2_val, chi_r, chi_z = chi2_given_s_t0(s_opt, t0_opt)
        chi2_nu = chi2_val / (N_PRIMARY - 2)

        k1 = k1_chi2.get(scenario, float("nan"))
        rows.append({
            "scenario": scenario,
            "s": s_opt,
            "t0_kpc_per_kms": t0_opt,
            "t0_Gyr": t0_gyr,
            "chi2_radial": chi_r,
            "chi2_vertical": chi_z,
            "chi2_total": chi2_val,
            "chi2_nu": chi2_nu,
            "chi2_nu_k1": k1,
            "delta_chi2_nu": chi2_nu - k1,
        })
        print(
            f"[{draw_id:03d}/{N_DRAWS}]  s={s_opt:.4f}"
            f"  t0={t0_gyr:.2f}Gyr"
            f"  chi2nu={chi2_nu:.4f}"
            f"  (k=1: {k1:.4f})",
            flush=True,
        )

    detail_path = OUT / f"{PREFIX}_detail.csv"
    with detail_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    percentiles = [5, 16, 50, 84, 95]
    summary_path = OUT / f"{PREFIX}_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["quantity", *[f"p{p}" for p in percentiles]])
        for key in ("s", "t0_Gyr", "chi2_radial", "chi2_vertical",
                    "chi2_total", "chi2_nu", "chi2_nu_k1", "delta_chi2_nu"):
            vals = np.array([row[key] for row in rows], dtype=float)
            writer.writerow([key, *[f"{x:.9g}" for x in np.percentile(vals, percentiles)]])

    # ASCII summary
    chi2_nu_vals = np.array([row["chi2_nu"] for row in rows])
    t0_vals = np.array([row["t0_Gyr"] for row in rows])
    print("\n=== Summary ===")
    print(f"  chi2_nu: p16={np.percentile(chi2_nu_vals,16):.4f}  "
          f"p50={np.percentile(chi2_nu_vals,50):.4f}  "
          f"p84={np.percentile(chi2_nu_vals,84):.4f}")
    print(f"  t0 [Gyr]: p16={np.percentile(t0_vals,16):.2f}  "
          f"p50={np.percentile(t0_vals,50):.2f}  "
          f"p84={np.percentile(t0_vals,84):.2f}  "
          f"(Planck: 13.80)")
    print(f"Summary written to: {summary_path}")


if __name__ == "__main__":
    main()

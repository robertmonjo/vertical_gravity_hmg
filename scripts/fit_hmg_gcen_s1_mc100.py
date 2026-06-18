"""HMG fit: s=1 fixed, gamma_cen free (k=1) on MC100 ensemble.

Curiosity check: at s=1 the dominant-regime approximation gives x ~ s^{3/2} = 1,
so delta = |x^2-1|/(x^2+1) ~ 0 and gamma_s ~ gamma_U regardless of gamma_cen.
Expected result: gamma_cen is a dead parameter and chi2_nu >> k=1 (s free).
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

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
N_PRIMARY = 196
GAMMA_U = math.pi / 3.0
S_FIXED = 1.0


def _angular_q(x, gamma_cen):
    x = np.maximum(np.asarray(x, dtype=float), 1e-12)
    delta = np.abs(x * x - 1.0) / (x * x + 1.0)
    s2 = (math.sin(GAMMA_U) ** 2
          + (math.sin(gamma_cen) ** 2 - math.sin(GAMMA_U) ** 2) * delta)
    gamma = np.arcsin(np.sqrt(np.clip(s2, 0.0, 1.0)))
    return np.cos(gamma) / gamma


def _hmg_radial(v2_n, radius, gamma_cen):
    g_n = np.maximum(v2_n / np.maximum(radius, 1e-12), 1e-12)
    v_h = radius / T0_KPC_PER_KMS
    eps = np.sqrt(2.0 * v2_n / (S_FIXED ** 3 * v_h * v_h) + 1.0 / 6.0)
    x = np.sqrt(2.0 * np.maximum(v2_n, 1e-12)) / (eps * v_h)
    q = _angular_q(x, gamma_cen)
    extra = 2.0 * C_KMS / T0_KPC_PER_KMS * q
    return np.sqrt(np.maximum(np.sqrt(1.0 + extra / g_n) * v2_n, 0.0))


def _hmg_vertical(Rv, zv, v2_n_vert, phi_n, gamma_cen):
    r = np.sqrt(Rv * Rv + zv * zv)
    k_z_n = vertical_force_from_phi(phi_n, Rv, zv)
    g_r_n = np.maximum(v2_n_vert / np.maximum(Rv, 1e-9), 1e-12)
    g_n = np.sqrt(g_r_n * g_r_n + k_z_n * k_z_n)
    v2_space = np.maximum(r * g_n, 1e-12)
    v_h = r / T0_KPC_PER_KMS
    eps_z = np.sqrt(2.0 * v2_space / (S_FIXED ** 3 * v_h * v_h) + 1.0 / 6.0)
    x_z = np.sqrt(2.0 * v2_space) / (eps_z * v_h)
    q_z = _angular_q(x_z, gamma_cen)
    extra_space = C_KMS / T0_KPC_PER_KMS * q_z
    delta_k = extra_space * zv / np.maximum(r, 1e-12)
    return phi_n + integrate_delta_force(delta_k, Rv, zv)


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

    # Load k=1 (s free) results for comparison
    k1_path = OUT / "fig2_consolidated_hmg_common_s_mc100_detail.csv"
    k1_chi2 = {}
    if k1_path.exists():
        for row in csv.DictReader(k1_path.open(encoding="utf-8")):
            k1_chi2[row["scenario"]] = float(row["chi2_nu"])

    rows = []

    for draw_id, (_label, target_v, _u) in enumerate(targets, start=1):
        scenario = f"{draw_id:03d}"
        radial_tbl = read_table(OUT / f"{BUILD_PREFIX}_{scenario}_radial.csv")
        vertical_tbl = read_table(OUT / f"{BUILD_PREFIX}_{scenario}_vertical.csv")
        v_n_3d = radial_tbl["Baryonic_3D"]
        phi_n = vertical_tbl["Baryonic_3D"]
        v2_target = target_v * target_v
        v2_n_vert = np.interp(rv, r_line, v_n_3d * v_n_3d)

        def chi2_given_gc(gc):
            vc_line = _hmg_radial(v2_target, r_line, gc)
            phi = _hmg_vertical(rv, zv, v2_n_vert, phi_n, gc)
            vc = np.interp(rr, r_line, vc_line)
            kz = vertical_force_from_phi(phi, rv, zv)
            sig_eff = np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)
            chi_r = float(np.sum(((vc - vv) / ss) ** 2))
            chi_z = float(np.sum(((phi - phi_obs) / sig_eff) ** 2))
            return chi_r + chi_z, chi_r, chi_z

        res = minimize_scalar(
            lambda gc: chi2_given_gc(gc)[0],
            bounds=(math.pi / 6.0, math.pi / 2.0 - 1e-4),
            method="bounded",
            options={"xatol": 1e-8, "maxiter": 500},
        )
        gc_opt = float(res.x)
        chi2_val, chi_r, chi_z = chi2_given_gc(gc_opt)
        chi2_nu = chi2_val / (N_PRIMARY - 1)
        x_typical = math.sqrt(2.0 * float(np.mean(v2_target))) / (
            math.sqrt(2.0 * float(np.mean(v2_target)) / (S_FIXED ** 3 * (float(np.mean(r_line)) / T0_KPC_PER_KMS) ** 2) + 1.0 / 6.0)
            * (float(np.mean(r_line)) / T0_KPC_PER_KMS)
        )

        k1 = k1_chi2.get(scenario, float("nan"))
        rows.append({
            "scenario": scenario,
            "gamma_cen_deg": math.degrees(gc_opt),
            "chi2_radial": chi_r,
            "chi2_vertical": chi_z,
            "chi2_total": chi2_val,
            "chi2_nu": chi2_nu,
            "chi2_nu_k1_s_free": k1,
        })
        print(
            f"[{draw_id:03d}/{N_DRAWS}]"
            f"  gc={math.degrees(gc_opt):.1f}deg"
            f"  chi2nu={chi2_nu:.2f}"
            f"  (s-free k=1: {k1:.3f})",
            flush=True,
        )

    detail_path = OUT / "fig2_consolidated_hmg_gcen_s1_mc100_detail.csv"
    with detail_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    percentiles = [5, 16, 50, 84, 95]
    chi2_nu_vals = np.array([r["chi2_nu"] for r in rows])
    gc_vals = np.array([r["gamma_cen_deg"] for r in rows])
    k1_vals = np.array([r["chi2_nu_k1_s_free"] for r in rows])

    print("\n=== Summary (s=1 fixed, gamma_cen free, k=1) ===")
    print(f"  chi2_nu:  p16={np.percentile(chi2_nu_vals,16):.2f}  "
          f"p50={np.percentile(chi2_nu_vals,50):.2f}  "
          f"p84={np.percentile(chi2_nu_vals,84):.2f}")
    print(f"  gc [deg]: p16={np.percentile(gc_vals,16):.1f}  "
          f"p50={np.percentile(gc_vals,50):.1f}  "
          f"p84={np.percentile(gc_vals,84):.1f}")
    print(f"  s-free k=1 reference chi2_nu p50={np.percentile(k1_vals,50):.3f}")
    print(f"Detail written to: {detail_path}")


if __name__ == "__main__":
    main()

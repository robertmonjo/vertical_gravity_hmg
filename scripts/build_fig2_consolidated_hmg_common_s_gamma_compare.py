"""Fit common-s HMG and compare gamma_cen choices on the consolidated MC100.

This script intentionally uses the same baryonic target generator as
``build_fig2c_weighted_hybrid_models.py``.  The public/release naming is
``fig2_consolidated_*``; the older ``fig2c_weighted_hybrid_*`` prefix is
accepted only as a fallback for diagnostics.
"""

from __future__ import annotations

import csv
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from build_fig2_consolidated_baryonic_models import read_table
from build_fig2c_weighted_hybrid_models import N_DRAWS, generate_targets
from compare_hmg_vertical_eq27_eq37 import integrate_delta_force
from make_fig2_radial_extended import collect_radial_fit_constraints
from reproduce_fig1_fit import vertical_force_from_phi
from run_comparisons import C_KMS, T0_KPC_PER_KMS, parse_tex_tables

OUT = ROOT / "outputs"
N_PRIMARY = 196
BUILD_PREFIX = os.environ.get("FIG2_CONSOLIDATED_PREFIX", "fig2_consolidated_mc100")
FALLBACK_PREFIX = "fig2c_weighted_hybrid_mc100"
PREFIX = "fig2_consolidated_hmg_common_s_mc100"
GAMMA_U = math.pi / 3.0


def hmg_q_from_x_gamma(x, gamma_cen):
    x = np.asarray(x, dtype=float)
    delta = np.abs(x * x - 1.0) / (1.0 + x * x)
    sin2 = math.sin(GAMMA_U) ** 2 + (math.sin(gamma_cen) ** 2 - math.sin(GAMMA_U) ** 2) * delta
    gamma = np.arcsin(np.sqrt(np.clip(sin2, 1.0e-15, 1.0)))
    return np.cos(gamma) / np.maximum(gamma, 1.0e-15)


def hmg_radial_gamma(v2_n, radius, s, gamma_cen):
    radius = np.asarray(radius, dtype=float)
    v2_n = np.asarray(v2_n, dtype=float)
    v_n = np.sqrt(np.maximum(v2_n, 1.0e-12))
    g_n = np.maximum(v2_n / radius, 1.0e-12)
    v_h = radius / T0_KPC_PER_KMS
    eps2 = 2.0 * v2_n / (s**3 * v_h * v_h) + 1.0 / 6.0
    x = np.sqrt(2.0) * v_n / (np.sqrt(np.maximum(eps2, 1.0e-15)) * v_h)
    extra = 2.0 * C_KMS / T0_KPC_PER_KMS * hmg_q_from_x_gamma(x, gamma_cen)
    return np.sqrt(np.maximum(v2_n * np.sqrt(1.0 + extra / g_n), 0.0))


def hmg_eq27_vertical_gamma(rv, zv, v2_n_vert, phi_n, s, gamma_cen):
    r = np.sqrt(rv * rv + zv * zv)
    k_z_n = vertical_force_from_phi(phi_n, rv, zv)
    g_r_n = np.maximum(v2_n_vert / np.maximum(rv, 1.0e-9), 1.0e-12)
    g_n = np.sqrt(g_r_n * g_r_n + k_z_n * k_z_n)
    v2_space = np.maximum(r * g_n, 1.0e-12)
    v_h = r / T0_KPC_PER_KMS
    eps2 = 2.0 * v2_space / (s**3 * v_h * v_h) + 1.0 / 6.0
    x = np.sqrt(2.0 * v2_space) / (
        np.sqrt(np.maximum(eps2, 1.0e-15)) * v_h
    )
    delta_kz = C_KMS / T0_KPC_PER_KMS * hmg_q_from_x_gamma(x, gamma_cen) * zv / np.maximum(r, 1.0e-9)
    delta_phi = integrate_delta_force(delta_kz, rv, zv)
    phi = phi_n + delta_phi
    return phi, delta_kz, eps2


def read_draw(prefix, draw_id):
    scenario = f"fig2b_{draw_id:02d}"
    radial_path = OUT / f"{prefix}_{scenario}_radial.csv"
    vertical_path = OUT / f"{prefix}_{scenario}_vertical.csv"
    if not radial_path.exists() or not vertical_path.exists():
        return None, None
    return read_table(radial_path), read_table(vertical_path)


def main():
    band = read_table(OUT / "fig2c_weighted_hybrid_baryon_band.csv")
    r_line, targets, _low, _high = generate_targets(band)

    rot, vert = parse_tex_tables()
    radial_obs, _ = collect_radial_fit_constraints(rot, include_model_dependent=False)
    rr, vv, ss = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    rv = np.array([row["R_kpc"] for row in vert])
    zv = np.array([row["z_kpc"] for row in vert])
    phi_obs = np.array([row["Phi_kms2"] for row in vert])
    sig_phi = np.array([row["sigma_Phi_kms2"] for row in vert])
    sig_z = np.array([row["sigma_z_kpc"] for row in vert])

    rows = []
    curves_by_gamma = {}
    gamma_cases = [
        ("0.49pi", 0.49 * math.pi),
        ("0.5pi", 0.5 * math.pi),
    ]

    for gamma_label, gamma_cen in gamma_cases:
        radial_curves = []
        vertical_curves = []
        for draw_id, (target_label, target_v, _u_line) in enumerate(targets, start=1):
            radial, vertical = read_draw(BUILD_PREFIX, draw_id)
            data_prefix = BUILD_PREFIX
            if radial is None:
                radial, vertical = read_draw(FALLBACK_PREFIX, draw_id)
                data_prefix = FALLBACK_PREFIX
            if radial is None:
                raise FileNotFoundError(
                    f"Missing draw {draw_id:02d} for both {BUILD_PREFIX} and {FALLBACK_PREFIX}"
                )

            v_n_3d = radial["Baryonic_3D"]
            phi_n = vertical["Baryonic_3D"]
            v2_n_vert = np.interp(rv, r_line, v_n_3d * v_n_3d)

            def model(log_s):
                s = math.exp(float(log_s))
                vc = hmg_radial_gamma(target_v * target_v, r_line, s, gamma_cen)
                phi, _, _ = hmg_eq27_vertical_gamma(rv, zv, v2_n_vert, phi_n, s, gamma_cen)
                return vc, phi

            def score(log_s):
                vc_line, phi = model(log_s)
                vc = np.interp(rr, r_line, vc_line)
                kz = vertical_force_from_phi(phi, rv, zv)
                sig_eff = np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)
                chi_r = float(np.sum(((vc - vv) / ss) ** 2))
                chi_z = float(np.sum(((phi - phi_obs) / sig_eff) ** 2))
                return chi_r, chi_z, chi_r + chi_z

            fit = minimize_scalar(
                lambda x: score(x)[2],
                bounds=(0.0, math.log(300.0)),
                method="bounded",
                options={"xatol": 1.0e-9, "maxiter": 500},
            )
            s = math.exp(float(fit.x))
            chi_r, chi_z, chi2 = score(fit.x)
            vc, phi = model(fit.x)
            radial_curves.append(vc)
            vertical_curves.append(phi)
            rows.append(
                {
                    "gamma_cen": gamma_label,
                    "gamma_cen_rad": gamma_cen,
                    "draw_id": draw_id,
                    "target_label": target_label,
                    "data_prefix": data_prefix,
                    "s": s,
                    "chi2_radial": chi_r,
                    "chi2_vertical": chi_z,
                    "chi2_total": chi2,
                    "chi2_nu": chi2 / (N_PRIMARY - 1),
                }
            )
            print(f"{gamma_label} [{draw_id:03d}/{N_DRAWS}] s={s:.5f} chi2nu={chi2 / (N_PRIMARY - 1):.5f}")

        curves_by_gamma[gamma_label] = (np.asarray(radial_curves), np.asarray(vertical_curves))

    detail = OUT / f"{PREFIX}_gamma_compare_detail.csv"
    with detail.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    percentiles = [5, 16, 50, 84, 95]
    summary = OUT / f"{PREFIX}_gamma_compare_summary.csv"
    with summary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["gamma_cen", "quantity", *[f"p{p}" for p in percentiles]])
        for gamma_label, _gamma_cen in gamma_cases:
            gamma_rows = [row for row in rows if row["gamma_cen"] == gamma_label]
            for key in ("s", "chi2_radial", "chi2_vertical", "chi2_total", "chi2_nu"):
                values = np.array([row[key] for row in gamma_rows], dtype=float)
                writer.writerow([gamma_label, key, *[f"{x:.9g}" for x in np.percentile(values, percentiles)]])

    np.savez_compressed(
        OUT / f"{PREFIX}_gamma_compare_curves.npz",
        R_kpc=r_line,
        R_vertical_kpc=rv,
        z_vertical_kpc=zv,
        radial_049pi=curves_by_gamma["0.49pi"][0],
        vertical_049pi=curves_by_gamma["0.49pi"][1],
        radial_05pi=curves_by_gamma["0.5pi"][0],
        vertical_05pi=curves_by_gamma["0.5pi"][1],
    )
    print(summary)


if __name__ == "__main__":
    main()

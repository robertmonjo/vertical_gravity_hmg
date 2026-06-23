"""Diagnostic HMG gamma_cen comparison on the corrected release2 MC100.

This is not part of the default publication pipeline.  It checks whether the
historical gamma_cen = 0.49*pi convention changes the common-s HMG statistics
relative to the adopted gamma_cen = pi/2 convention.
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav._constants import C_KMS, T0_KPC_PER_KMS
from vgrav.baryonic import build_mc100_draws
from vgrav.chi2 import N_PRIMARY, chi2_radial, chi2_vertical, vertical_force_from_phi
from vgrav.models import epsilon_from_s, integrate_delta_force
from vgrav.observations import load_observations, radial_fit_arrays, vertical_arrays

OUT = ROOT / "outputs"


def _read_model_csv(path: Path) -> tuple[np.ndarray, list[np.ndarray]]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    header = rows[0]
    draw_idx = [i for i, h in enumerate(header) if h.startswith("draw_")]
    data_rows = rows[1:-1]
    r = np.array([float(row[0]) for row in data_rows])
    curves = [np.array([float(row[i]) for row in data_rows]) for i in draw_idx]
    return r, curves


def _read_vertical_csv(path: Path) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    header = rows[0]
    draw_idx = [i for i, h in enumerate(header) if h.startswith("draw_")]
    data_rows = rows[1:-1]
    rv = np.array([float(row[0]) for row in data_rows])
    zv = np.array([float(row[1]) for row in data_rows])
    curves = [np.array([float(row[i]) for row in data_rows]) for i in draw_idx]
    return rv, zv, curves


def _q_from_x(x: np.ndarray, gamma_cen: float) -> np.ndarray:
    gamma_u = math.pi / 3.0
    x = np.maximum(np.asarray(x, dtype=float), 1.0e-12)
    delta = np.abs(x * x - 1.0) / (x * x + 1.0)
    sin2 = math.sin(gamma_u) ** 2 + (math.sin(gamma_cen) ** 2 - math.sin(gamma_u) ** 2) * delta
    gamma = np.arcsin(np.sqrt(np.clip(sin2, 0.0, 1.0)))
    return np.cos(gamma) / gamma


def _hmg_radial(v2_n: np.ndarray, radius: np.ndarray, s: float, gamma_cen: float) -> np.ndarray:
    radius = np.asarray(radius, dtype=float)
    v2_n = np.asarray(v2_n, dtype=float)
    g_n = np.maximum(v2_n / np.maximum(radius, 1.0e-12), 1.0e-12)
    v_h = radius / T0_KPC_PER_KMS
    eps = epsilon_from_s(v2_n, radius, s)
    x = np.sqrt(2.0 * np.maximum(v2_n, 1.0e-12)) / (eps * v_h)
    extra = 2.0 * C_KMS / T0_KPC_PER_KMS * _q_from_x(x, gamma_cen)
    factor = np.sqrt(1.0 + extra / g_n)
    return np.sqrt(np.maximum(factor * v2_n, 0.0))


def _hmg_vertical(rv, zv, v2_n_vert, phi_n, s, gamma_cen):
    rv = np.asarray(rv, dtype=float)
    zv = np.asarray(zv, dtype=float)
    r = np.sqrt(rv * rv + zv * zv)
    kz_n = vertical_force_from_phi(phi_n, rv, zv)
    gr_n = np.maximum(v2_n_vert / np.maximum(rv, 1.0e-9), 1.0e-12)
    g_n = np.sqrt(gr_n * gr_n + kz_n * kz_n)
    v2_space = np.maximum(r * g_n, 1.0e-12)
    v_h = r / T0_KPC_PER_KMS
    eps = epsilon_from_s(v2_space, r, s)
    x = np.sqrt(2.0 * v2_space) / (eps * v_h)
    extra = C_KMS / T0_KPC_PER_KMS * _q_from_x(x, gamma_cen)
    delta_k = extra * zv / np.maximum(r, 1.0e-12)
    return phi_n + integrate_delta_force(delta_k, rv, zv)


def main() -> None:
    _rot, vert = load_observations()
    rr, vv, ss = radial_fit_arrays(
        chi2_catalog_path=ROOT / "data" / "fig2_observational_catalog.csv"
    )
    rv_obs, zv_obs, phi_obs, sig_phi, sig_z = vertical_arrays(vert=vert)
    r_grid, bary_rad = _read_model_csv(OUT / "model_baryonic_radial.csv")
    rv, zv, bary_vert = _read_vertical_csv(OUT / "model_baryonic_vertical.csv")
    r_line, band_draws = build_mc100_draws()

    rows = []
    for gamma_label, gamma_cen in (("0.49pi", 0.49 * math.pi), ("0.5pi", 0.5 * math.pi)):
        for i, (_label, target_v, _u) in enumerate(band_draws[: len(bary_rad)], start=1):
            vc_n = bary_rad[i - 1]
            phi_n = bary_vert[i - 1]
            v2_n_radial = target_v * target_v
            v2_n_vert = np.interp(rv_obs, r_grid, vc_n) ** 2

            def score(log_s):
                s = math.exp(float(log_s))
                vc_line = _hmg_radial(v2_n_radial, r_line, s, gamma_cen)
                phi = _hmg_vertical(rv_obs, zv_obs, v2_n_vert, phi_n, s, gamma_cen)
                kz = vertical_force_from_phi(phi, rv_obs, zv_obs)
                sig_eff = np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)
                return (
                    chi2_radial(vc_line, r_line, rr, vv, ss)
                    + float(np.sum(((phi - phi_obs) / sig_eff) ** 2))
                )

            fit = minimize_scalar(
                score,
                bounds=(0.0, math.log(300.0)),
                method="bounded",
                options={"xatol": 1.0e-9, "maxiter": 500},
            )
            s = math.exp(float(fit.x))
            rows.append({
                "gamma_cen": gamma_label,
                "draw_label": f"draw_{i:03d}",
                "s": f"{s:.9g}",
                "chi2_total": f"{float(fit.fun):.9g}",
                "chi2_nu": f"{float(fit.fun) / (N_PRIMARY - 1):.9g}",
            })

    out = OUT / "diagnostic_hmg_gamma_compare.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(out)
    for gamma_label in ("0.49pi", "0.5pi"):
        arr = np.array([float(row["chi2_nu"]) for row in rows if row["gamma_cen"] == gamma_label])
        ss_arr = np.array([float(row["s"]) for row in rows if row["gamma_cen"] == gamma_label])
        print(
            f"{gamma_label}: chi2_nu p16/p50/p84="
            f"{np.percentile(arr,16):.4f}/{np.percentile(arr,50):.4f}/{np.percentile(arr,84):.4f}; "
            f"s p50={np.percentile(ss_arr,50):.4f}"
        )


if __name__ == "__main__":
    main()

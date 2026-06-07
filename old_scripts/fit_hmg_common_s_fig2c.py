"""Restricted HMG fit s_R = s_z = s for the central-only Fig. 2c MC30."""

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
OLD = ROOT / "old_scripts"
for path in (SCRIPTS, OLD):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

os.environ["FIG2_CENTRAL_ONLY"] = "1"
os.environ["FIG2_MC_PREFIX"] = "fig2c_weighted_hybrid_mc30"

import build_fig2b_weighted_hybrid_models as mc
from build_fig3b_baryonic_envelope_models import hmg_radial, read_table
from compare_hmg_vertical_eq27_eq37 import hmg_eq27_vertical
from make_fig2_radial_extended import collect_radial_fit_constraints
from reproduce_fig1_fit import vertical_force_from_phi
from run_comparisons import parse_tex_tables


OUT = ROOT / "outputs"
PREFIX = "fig2c_hmg_common_s_mc30"
N_PRIMARY = 196


def main():
    hybrid = read_table(OUT / "internal_weighted_hybrid_baryon_band.csv")
    r_line, targets, _low, _high = mc.generate_targets(hybrid)
    rot, vert = parse_tex_tables()
    radial_obs, _ = collect_radial_fit_constraints(rot)
    rr, vv, ss = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    rv = np.array([row["R_kpc"] for row in vert])
    zv = np.array([row["z_kpc"] for row in vert])
    phi_obs = np.array([row["Phi_kms2"] for row in vert])
    sig_phi = np.array([row["sigma_Phi_kms2"] for row in vert])
    sig_z = np.array([row["sigma_z_kpc"] for row in vert])

    free_rows = list(
        csv.DictReader(
            (OUT / "fig2c_weighted_hybrid_mc30_summary.csv").open(
                encoding="utf-8", newline=""
            )
        )
    )
    free = {
        row["scenario"]: {
            "chi2_total": float(row["chi2_total"]),
            "chi2_nu": float(row["chi2_nu"]),
            "parameters": row["parameters"],
        }
        for row in free_rows
        if row["model"] == "HMG anis. s>1"
    }

    rows = []
    radial_curves = []
    vertical_curves = []
    for draw_id, (label, target_v, _u_line) in enumerate(targets, start=1):
        scenario = f"fig2b_{draw_id:02d}"
        radial = read_table(
            OUT / f"fig2c_weighted_hybrid_mc30_{scenario}_radial.csv"
        )
        vertical = read_table(
            OUT / f"fig2c_weighted_hybrid_mc30_{scenario}_vertical.csv"
        )
        v_n_3d = radial["Baryonic_3D"]
        phi_n = vertical["Baryonic_3D"]
        v2_n_vert = np.interp(rv, r_line, v_n_3d * v_n_3d)

        def model(log_s):
            s = math.exp(float(log_s))
            vc = hmg_radial(target_v * target_v, r_line, s)
            phi, _, _ = hmg_eq27_vertical(rv, zv, v2_n_vert, phi_n, s)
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
        chi2_nu = chi2 / (N_PRIMARY - 1)
        free_row = free[scenario]
        delta_chi2 = chi2 - free_row["chi2_total"]
        vc, phi = model(fit.x)
        radial_curves.append(vc)
        vertical_curves.append(phi)
        rows.append(
            {
                "scenario": scenario,
                "label": label,
                "s": s,
                "chi2_radial": chi_r,
                "chi2_vertical": chi_z,
                "chi2_total": chi2,
                "chi2_nu": chi2_nu,
                "chi2_nu_free_sR_sz": free_row["chi2_nu"],
                "delta_chi2": delta_chi2,
            }
        )
        print(
            f"[{draw_id:02d}/30] s={s:.5f} chi2_nu={chi2_nu:.5f} "
            f"free={free_row['chi2_nu']:.5f} delta={delta_chi2:.3f}"
        )

    detail = OUT / f"{PREFIX}_detail.csv"
    with detail.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    percentiles = [5, 16, 50, 84, 95]
    summary = OUT / f"{PREFIX}_summary.csv"
    with summary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["quantity", *[f"p{p}" for p in percentiles]])
        for key in (
            "s",
            "chi2_radial",
            "chi2_vertical",
            "chi2_total",
            "chi2_nu",
            "chi2_nu_free_sR_sz",
            "delta_chi2",
        ):
            values = np.array([row[key] for row in rows], dtype=float)
            writer.writerow(
                [key, *[f"{x:.9g}" for x in np.percentile(values, percentiles)]]
            )

    np.savez_compressed(
        OUT / f"{PREFIX}_curves.npz",
        R_kpc=r_line,
        R_vertical_kpc=rv,
        z_vertical_kpc=zv,
        radial=np.asarray(radial_curves),
        vertical=np.asarray(vertical_curves),
    )
    print(summary)


if __name__ == "__main__":
    main()

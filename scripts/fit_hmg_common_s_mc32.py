"""Fit the restricted HMG closure s_R = s_z = s on the MC32 baryon family."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from build_fig2_consolidated_baryonic_models import hmg_radial, read_table
from old_scripts.build_fig3b_mc32_stochastic_baryons import generate_targets
from compare_hmg_vertical_eq27_eq37 import hmg_eq27_vertical
from make_fig2_radial_extended import collect_radial_fit_constraints
from reproduce_fig1_fit import vertical_force_from_phi
from run_comparisons import parse_tex_tables


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
N_PRIMARY = 196


def read_summary(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    envelope = read_table(OUT / "fig3b_mc20_true3d_baryonic_mass_envelope.csv")
    r_line = envelope["R_kpc"]
    targets = generate_targets(
        r_line,
        envelope["Baryonic_quadrature_low_kms"],
        envelope["Baryonic_quadrature_high_kms"],
    )

    rot, vert = parse_tex_tables()
    radial_obs, _ = collect_radial_fit_constraints(rot)
    rr, vv, ss = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    rv = np.array([row["R_kpc"] for row in vert])
    zv = np.array([row["z_kpc"] for row in vert])
    phi_obs = np.array([row["Phi_kms2"] for row in vert])
    sig_phi = np.array([row["sigma_Phi_kms2"] for row in vert])
    sig_z = np.array([row["sigma_z_kpc"] for row in vert])

    unconstrained_rows = read_summary(OUT / "fig3b_mc32_stochastic_summary.csv")
    unconstrained = {
        row["scenario"]: float(row["chi2_nu"])
        for row in unconstrained_rows
        if row["model"] == "HMG anis. s>1" and row["scenario"].startswith("mc32_")
    }

    rows = []
    radial_curves = []
    vertical_curves = []
    for draw_id, (label, target_v, _q_line) in enumerate(targets, start=1):
        scenario = f"mc32_{draw_id:02d}"
        radial = read_table(OUT / f"fig3b_mc32_stochastic_{scenario}_radial.csv")
        vertical = read_table(OUT / f"fig3b_mc32_stochastic_{scenario}_vertical.csv")

        v_n_3d = radial["Baryonic_3D"]
        phi_n = vertical["Baryonic_3D"]
        v2_n_vert = np.interp(rv, r_line, v_n_3d * v_n_3d)
        hmg_radial_v2 = target_v * target_v

        def model(log_s: float) -> tuple[np.ndarray, np.ndarray]:
            s = math.exp(float(log_s))
            vc = hmg_radial(hmg_radial_v2, r_line, s)
            phi, _, _ = hmg_eq27_vertical(rv, zv, v2_n_vert, phi_n, s)
            return vc, phi

        def score(log_s: float) -> tuple[float, float, float]:
            vc_line, phi = model(log_s)
            vc = np.interp(rr, r_line, vc_line)
            kz = vertical_force_from_phi(phi, rv, zv)
            sig_eff = np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)
            chi_r = float(np.sum(((vc - vv) / ss) ** 2))
            chi_z = float(np.sum(((phi - phi_obs) / sig_eff) ** 2))
            return chi_r, chi_z, chi_r + chi_z

        fit = minimize_scalar(
            lambda log_s: score(log_s)[2],
            bounds=(0.0, math.log(300.0)),
            method="bounded",
            options={"xatol": 1.0e-9, "maxiter": 500},
        )
        s = math.exp(float(fit.x))
        chi_r, chi_z, chi2 = score(float(fit.x))
        chi2_nu = chi2 / (N_PRIMARY - 1)
        vc, phi = model(float(fit.x))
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
                "chi2_nu_free_sR_sz": unconstrained.get(scenario, float("nan")),
            }
        )
        print(
            f"{scenario}: s={s:.6g}, chi2_nu={chi2_nu:.6g}, "
            f"free={unconstrained.get(scenario, float('nan')):.6g}"
        )

    detail_path = OUT / "hmg_common_s_mc32_fit_detail.csv"
    with detail_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    percentiles = [5, 16, 50, 84, 95]
    summary_path = OUT / "hmg_common_s_mc32_fit_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["quantity", *[f"p{p}" for p in percentiles]])
        for key in ("s", "chi2_radial", "chi2_vertical", "chi2_total", "chi2_nu", "chi2_nu_free_sR_sz"):
            values = np.array([row[key] for row in rows], dtype=float)
            writer.writerow([key, *[f"{x:.9g}" for x in np.percentile(values, percentiles)]])

    np.savez_compressed(
        OUT / "hmg_common_s_mc32_curves.npz",
        R_kpc=r_line,
        R_vertical_kpc=rv,
        z_vertical_kpc=zv,
        radial=np.asarray(radial_curves),
        vertical=np.asarray(vertical_curves),
    )
    print(f"wrote {detail_path}")
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()

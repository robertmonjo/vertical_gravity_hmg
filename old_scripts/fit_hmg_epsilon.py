import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from reproduce_fig1_fit import component_grid, component_predictions, hmg_angular_q_from_x
from run_comparisons import C_KMS, T0_KPC_PER_KMS, bulge_accel_components, parse_tex_tables


OUT = Path(__file__).resolve().parent / "outputs"


def main():
    rot, vert = parse_tex_tables()
    thin_g = component_grid("thin")
    thick_g = component_grid("thick")
    gas_g = component_grid("gas")
    thin = component_predictions(rot, vert, thin_g)
    thick = component_predictions(rot, vert, thick_g)
    gas = component_predictions(rot, vert, gas_g)

    Rrot = np.array([r["R_kpc"] for r in rot])
    Rv = np.array([r["R_kpc"] for r in vert])
    bR, _ = bulge_accel_components(Rrot, np.zeros_like(Rrot))
    v2_n = thin[0] + thick[0] + gas[0] + np.maximum(Rrot * np.abs(bR), 0.0)
    phi_n = thin[1] + thick[1] + gas[1]

    vc_obs = np.array([r["vc_kms"] for r in rot])
    sig_v = np.array([r["sigma_total_kms"] for r in rot])
    phi_obs = np.array([r["Phi_kms2"] for r in vert])
    sig_phi = np.sqrt(np.array([r["sigma_Phi_kms2"] for r in vert]) ** 2 + (0.05 * phi_obs) ** 2)

    v_n = np.sqrt(np.maximum(v2_n, 1e-12))
    g_n = np.maximum(v2_n / Rrot, 1e-12)
    v_h = Rrot / T0_KPC_PER_KMS
    v_z = np.sqrt(np.maximum(2.0 * phi_n, 1e-12))
    v_n_vert = np.interp(Rv, Rrot, v_n)

    def curves(epsilon_h: float):
        x_r = np.sqrt(2.0) * v_n / (epsilon_h * v_h)
        q_r = hmg_angular_q_from_x(x_r)
        extra = 2.0 * C_KMS / T0_KPC_PER_KMS * q_r
        f_r = np.sqrt(1.0 + extra / g_n)
        vc = np.sqrt(np.maximum(f_r * v2_n, 0.0))

        x_r_v = np.interp(Rv, Rrot, x_r)
        q_r_v = hmg_angular_q_from_x(x_r_v)
        x_z = x_r_v * v_z / np.maximum(v_n_vert, 1e-12)
        q_z = hmg_angular_q_from_x(x_z)
        lam = np.clip(q_z / np.maximum(q_r_v, 1e-12), 0.0, 1.0)
        f_r_v = np.interp(Rv, Rrot, f_r)
        phi = (1.0 + lam * (f_r_v - 1.0)) * phi_n
        return vc, phi, x_r, x_z, lam

    def score_logeps(logeps: float):
        eps = math.exp(logeps)
        vc, phi, *_ = curves(eps)
        cr = float(np.sum(((vc - vc_obs) / sig_v) ** 2))
        cz = float(np.sum(((phi - phi_obs) / sig_phi) ** 2))
        return cr + cz

    best = minimize_scalar(score_logeps, bounds=(math.log(1.0), math.log(3000.0)), method="bounded")
    rows = []
    for label, eps in [("best", math.exp(best.x)), ("55", 55.0), ("100", 100.0), ("200", 200.0), ("300", 300.0), ("400", 400.0), ("600", 600.0), ("1000", 1000.0)]:
        vc, phi, x_r, x_z, lam = curves(eps)
        cr = float(np.sum(((vc - vc_obs) / sig_v) ** 2))
        cz = float(np.sum(((phi - phi_obs) / sig_phi) ** 2))
        rows.append((label, eps, cr, cz, cr + cz, np.median(x_r), np.median(x_z), np.median(lam)))

    OUT.mkdir(exist_ok=True)
    with (OUT / "hmg_epsilon_fit_summary.csv").open("w", encoding="utf-8") as f:
        f.write("case,epsilon_H,chi2_radial,chi2_vertical,chi2_total,median_xR,median_xz,median_lambda_z\n")
        for row in rows:
            f.write(",".join([str(row[0]), *[f"{x:.8g}" for x in row[1:]]]) + "\n")

    for row in rows:
        print("%s eps=%.6g chiR=%.6g chiZ=%.6g total=%.6g xR=%.4g xz=%.4g lam=%.4g" % row)


if __name__ == "__main__":
    main()

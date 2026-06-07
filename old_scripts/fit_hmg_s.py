import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from reproduce_fig1_fit import component_grid, component_predictions, hmg_angular_q_from_x
from run_comparisons import (
    C_KMS,
    G,
    T0_KPC_PER_KMS,
    bulge_accel_components,
    parse_tex_tables,
)


OUT = Path(__file__).resolve().parent / "outputs"
FIG_DIR = Path(__file__).resolve().parent / "figures"


def hmg_s_model(rot, vert, thin, thick, gas_bulge, beta: float, s: float):
    v2_n = thin[0] + thick[0] + gas_bulge[0]
    ph_n = thin[1] + thick[1] + gas_bulge[1]
    Rrot = np.array([r["R_kpc"] for r in rot])
    Rv = np.array([r["R_kpc"] for r in vert])
    v_n = np.sqrt(np.maximum(v2_n, 1e-12))
    v_h = Rrot / T0_KPC_PER_KMS

    # Exact density-derived epsilon_H(s), using M(<R) inferred from v_N^2 R/G.
    eps2 = 2.0 * v2_n / (np.maximum(s, 1e-6) ** 3 * v_h * v_h) + 1.0 / 6.0
    x_r = np.sqrt(2.0) * v_n / (np.sqrt(eps2) * v_h)
    q_r = hmg_angular_q_from_x(x_r)
    extra = 2.0 * C_KMS / T0_KPC_PER_KMS * q_r
    g_n = np.maximum(v2_n / Rrot, 1e-12)
    f_r = np.sqrt(1.0 + beta * extra / g_n)
    vc = np.sqrt(np.maximum(f_r * v2_n, 0.0))

    v_n_vert = np.interp(Rv, Rrot, v_n, left=v_n[0], right=v_n[-1])
    f_r_vert = np.interp(Rv, Rrot, f_r, left=f_r[0], right=f_r[-1])
    x_r_vert = np.interp(Rv, Rrot, x_r, left=x_r[0], right=x_r[-1])
    q_r_vert = hmg_angular_q_from_x(x_r_vert)
    v_z = np.sqrt(np.maximum(2.0 * ph_n, 1e-12))
    x_z = x_r_vert * v_z / np.maximum(v_n_vert, 1e-12)
    q_z = hmg_angular_q_from_x(x_z)
    lam = np.clip(q_z / np.maximum(q_r_vert, 1e-12), 0.0, 1.0)
    phi = (1.0 + lam * (f_r_vert - 1.0)) * ph_n
    return vc, phi, x_r, x_z, lam


def chi2(rot, vert, vc, phi):
    vc_obs = np.array([r["vc_kms"] for r in rot])
    sig_v = np.array([r["sigma_total_kms"] for r in rot])
    phi_obs = np.array([r["Phi_kms2"] for r in vert])
    sig_phi_raw = np.array([r["sigma_Phi_kms2"] for r in vert])
    sig_phi = np.sqrt(sig_phi_raw * sig_phi_raw + (0.05 * phi_obs) ** 2)
    cr = float(np.sum(((vc - vc_obs) / sig_v) ** 2))
    cz = float(np.sum(((phi - phi_obs) / sig_phi) ** 2))
    return cr, cz, cr + cz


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
    zv = np.array([r["z_kpc"] for r in vert])
    bR, _ = bulge_accel_components(Rrot, np.zeros_like(Rrot))
    v2_b = np.maximum(Rrot * np.abs(bR), 0.0)
    # Vertical bulge is already included in the gas component by component_predictions.
    gas_bulge = (gas[0] + v2_b, gas[1])

    def objective(theta):
        log_s, log_beta = theta
        s = math.exp(log_s)
        beta = math.exp(log_beta)
        vc, phi, *_ = hmg_s_model(rot, vert, thin, thick, gas_bulge, beta, s)
        return chi2(rot, vert, vc, phi)[2]

    best = minimize(
        objective,
        x0=np.log([1.0, 0.52]),
        method="Nelder-Mead",
        options={"maxiter": 500, "xatol": 1e-5, "fatol": 1e-4},
    )
    def objective_s_only(log_s_arr):
        s = math.exp(float(log_s_arr[0]))
        vc, phi, *_ = hmg_s_model(rot, vert, thin, thick, gas_bulge, 0.52, s)
        return chi2(rot, vert, vc, phi)[2]

    def objective_s_only_beta1(log_s_arr):
        s = math.exp(float(log_s_arr[0]))
        vc, phi, *_ = hmg_s_model(rot, vert, thin, thick, gas_bulge, 1.0, s)
        return chi2(rot, vert, vc, phi)[2]

    best_s_only = minimize(
        objective_s_only,
        x0=np.log([1.0]),
        method="Nelder-Mead",
        options={"maxiter": 300, "xatol": 1e-5, "fatol": 1e-4},
    )
    best_s_only_beta1 = minimize(
        objective_s_only_beta1,
        x0=np.log([1.0]),
        method="Nelder-Mead",
        options={"maxiter": 300, "xatol": 1e-5, "fatol": 1e-4},
    )
    s_best, beta_best = np.exp(best.x)
    s_only = float(np.exp(best_s_only.x[0]))
    s_only_beta1 = float(np.exp(best_s_only_beta1.x[0]))
    vc, phi, x_r, x_z, lam = hmg_s_model(rot, vert, thin, thick, gas_bulge, beta_best, s_best)
    cr, cz, ct = chi2(rot, vert, vc, phi)
    vc_s, phi_s, x_r_s, x_z_s, lam_s = hmg_s_model(rot, vert, thin, thick, gas_bulge, 0.52, s_only)
    cr_s, cz_s, ct_s = chi2(rot, vert, vc_s, phi_s)
    vc_b1, phi_b1, x_r_b1, x_z_b1, lam_b1 = hmg_s_model(rot, vert, thin, thick, gas_bulge, 1.0, s_only_beta1)
    cr_b1, cz_b1, ct_b1 = chi2(rot, vert, vc_b1, phi_b1)
    n = len(rot) + len(vert)

    OUT.mkdir(exist_ok=True)
    with (OUT / "hmg_s_fit_summary.csv").open("w", encoding="utf-8") as f:
        f.write("case,s,beta,chi2_radial,chi2_vertical,chi2_total,reduced,median_xR,median_xz,median_lambda_z\n")
        f.write(
            f"fit_s_beta,{s_best:.8g},{beta_best:.8g},{cr:.8g},{cz:.8g},{ct:.8g},{ct/(n-2):.8g},"
            f"{np.median(x_r):.8g},{np.median(x_z):.8g},{np.median(lam):.8g}\n"
        )
        f.write(
            f"fit_s_beta_fixed_0.52,{s_only:.8g},0.52,{cr_s:.8g},{cz_s:.8g},{ct_s:.8g},{ct_s/(n-1):.8g},"
            f"{np.median(x_r_s):.8g},{np.median(x_z_s):.8g},{np.median(lam_s):.8g}\n"
        )
        f.write(
            f"fit_s_beta_fixed_1,{s_only_beta1:.8g},1,{cr_b1:.8g},{cz_b1:.8g},{ct_b1:.8g},{ct_b1/(n-1):.8g},"
            f"{np.median(x_r_b1):.8g},{np.median(x_z_b1):.8g},{np.median(lam_b1):.8g}\n"
        )
    print(f"s={s_best:.6g} beta={beta_best:.6g}")
    print(f"chi2_radial={cr:.6g} chi2_vertical={cz:.6g} chi2_total={ct:.6g} reduced_k2={ct/(n-2):.6g}")
    print(f"median x_R={np.median(x_r):.6g} median x_z={np.median(x_z):.6g} median lambda_z={np.median(lam):.6g}")
    print(f"s_only={s_only:.6g} beta=0.52")
    print(f"chi2_radial={cr_s:.6g} chi2_vertical={cz_s:.6g} chi2_total={ct_s:.6g} reduced_k1={ct_s/(n-1):.6g}")
    print(f"s_only={s_only_beta1:.6g} beta=1")
    print(f"chi2_radial={cr_b1:.6g} chi2_vertical={cz_b1:.6g} chi2_total={ct_b1:.6g} reduced_k1={ct_b1/(n-1):.6g}")


if __name__ == "__main__":
    main()

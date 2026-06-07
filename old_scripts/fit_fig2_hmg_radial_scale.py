import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from reproduce_fig1_fit import (
    GAS_SCALE,
    HMG_S_R_FIT,
    cached_arrays,
    component_grid,
    component_predictions,
    hmg_angular_q_from_x,
)
from run_comparisons import C_KMS, G, T0_KPC_PER_KMS, bulge_accel_components


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def mass_to_vcirc(m_msun, r_kpc):
    return math.sqrt(G * m_msun / r_kpc)


def build_newtonian_radial_grid():
    r_line = np.geomspace(1.0, 800.0, 280)
    rot_line = [
        {
            "R_kpc": float(r),
            "vc_kms": 0.0,
            "sigma_obs_kms": 1.0,
            "sigma_total_kms": 1.0,
        }
        for r in r_line
    ]
    vert_dummy = [{"R_kpc": 8.178, "z_kpc": 0.0, "Phi_kms2": 0.0, "sigma_Phi_kms2": 1.0, "sigma_z_kpc": 0.0}]
    thin_g = component_grid("thin")
    thick_g = component_grid("thick")
    gas_g = component_grid("gas")
    thin = cached_arrays("fig2_component_thin_radial_1_800", lambda: component_predictions(rot_line, vert_dummy, thin_g))
    thick = cached_arrays("fig2_component_thick_radial_1_800", lambda: component_predictions(rot_line, vert_dummy, thick_g))
    gas = cached_arrays("fig2_component_gas_radial_1_800", lambda: component_predictions(rot_line, vert_dummy, gas_g))
    bR, _ = bulge_accel_components(r_line, np.zeros_like(r_line))
    v2_n = thin[0] + thick[0] + GAS_SCALE * gas[0] + np.maximum(r_line * np.abs(bR), 0.0)
    return r_line, v2_n


def hmg_velocity_from_s(r_kpc, v2_n, s_r):
    v_n = np.sqrt(np.maximum(v2_n, 1e-12))
    g_n = np.maximum(v2_n / r_kpc, 1e-12)
    v_h = r_kpc / T0_KPC_PER_KMS
    eps2 = 2.0 * v2_n / (s_r**3 * v_h * v_h) + 1.0 / 6.0
    x_r = np.sqrt(2.0) * v_n / (np.sqrt(eps2) * v_h)
    q_r = hmg_angular_q_from_x(x_r)
    extra_radial = 2.0 * C_KMS / T0_KPC_PER_KMS * q_r
    f_r = np.sqrt(1.0 + extra_radial / g_n)
    return np.sqrt(np.maximum(f_r * v2_n, 0.0))


def hmg_velocity_from_epsilon(r_kpc, v2_n, epsilon_h):
    v_n = np.sqrt(np.maximum(v2_n, 1e-12))
    g_n = np.maximum(v2_n / r_kpc, 1e-12)
    v_h = r_kpc / T0_KPC_PER_KMS
    x_r = np.sqrt(2.0) * v_n / (epsilon_h * v_h)
    q_r = hmg_angular_q_from_x(x_r)
    extra_radial = 2.0 * C_KMS / T0_KPC_PER_KMS * q_r
    f_r = np.sqrt(1.0 + extra_radial / g_n)
    return np.sqrt(np.maximum(f_r * v2_n, 0.0))


def constraints():
    # Inner Wang-like rotation constraints are represented by the current Fig. 1
    # HMG curve at 10, 15, 20, and 25 kpc, with broad uncertainties so the
    # outer halo constraints can move s_R without overfitting the disc.
    m100 = 6.07e11
    dm100 = math.sqrt(0.29**2 + 1.21**2) * 1e11
    v100 = mass_to_vcirc(m100, 100.0)
    dv100 = 0.5 * v100 * dm100 / m100
    m200 = 1.17e12
    dm200 = 0.18e12
    r200 = 220.0
    dr200 = 30.0
    v200 = mass_to_vcirc(m200, r200)
    dv200 = 0.5 * v200 * math.sqrt((dm200 / m200) ** 2 + (dr200 / r200) ** 2)
    return [
        ("halo-star M(<100 kpc)", 100.0, v100, dv100),
        ("satellite virial scale", r200, v200, dv200),
        ("weak-lensing analogue low", 100.0, 190.0, 20.0),
        ("weak-lensing analogue high", 500.0, 190.0, 25.0),
    ]


def fit_family(name, r, v2_n, velocity_func, bounds):
    obs = constraints()

    def chi(log_param):
        param = math.exp(log_param)
        vc = velocity_func(r, v2_n, param)
        total = 0.0
        for _, rr, vv, sig in obs:
            pred = float(np.interp(rr, r, vc))
            total += ((pred - vv) / sig) ** 2
        return total

    res = minimize_scalar(chi, bounds=(math.log(bounds[0]), math.log(bounds[1])), method="bounded")
    param = math.exp(res.x)
    vc = velocity_func(r, v2_n, param)
    rows = []
    for label, rr, vv, sig in obs:
        pred = float(np.interp(rr, r, vc))
        rows.append((label, rr, vv, sig, pred, (pred - vv) / sig))
    return param, res.fun, rows, vc


def write_outputs(r, current, best_s, best_eps):
    OUT.mkdir(exist_ok=True)
    summary = OUT / "fig2_hmg_radial_scale_fit_summary.csv"
    with summary.open("w", encoding="utf-8") as f:
        f.write("family,param,chi2\n")
        f.write(f"s_R,current,{HMG_S_R_FIT:.8g},\n")
        f.write(f"s_R,best,{best_s[0]:.8g},{best_s[1]:.8g}\n")
        f.write(f"epsilon_H,best,{best_eps[0]:.8g},{best_eps[1]:.8g}\n")
    curves = OUT / "fig2_hmg_radial_scale_fit_curves.csv"
    with curves.open("w", encoding="utf-8") as f:
        f.write("R_kpc,HMG_current,HMG_best_sR,HMG_best_epsilonH\n")
        for i, rr in enumerate(r):
            f.write(f"{rr:.8g},{current[i]:.8g},{best_s[3][i]:.8g},{best_eps[3][i]:.8g}\n")
    details = OUT / "fig2_hmg_radial_scale_fit_residuals.csv"
    with details.open("w", encoding="utf-8") as f:
        f.write("family,label,R_kpc,vc_obs,sigma,pred,pull\n")
        for family, pack in [("s_R", best_s), ("epsilon_H", best_eps)]:
            for label, rr, vv, sig, pred, pull in pack[2]:
                f.write(f"{family},{label},{rr:.8g},{vv:.8g},{sig:.8g},{pred:.8g},{pull:.8g}\n")
    return summary, curves, details


def main():
    r, v2_n = build_newtonian_radial_grid()
    current = hmg_velocity_from_s(r, v2_n, HMG_S_R_FIT)
    best_s = fit_family("s_R", r, v2_n, hmg_velocity_from_s, (0.6, 8.0))
    best_eps = fit_family("epsilon_H", r, v2_n, hmg_velocity_from_epsilon, (1.0, 300.0))
    summary, curves, details = write_outputs(r, current, best_s, best_eps)
    print(f"current s_R = {HMG_S_R_FIT:.6f}")
    print(f"best s_R = {best_s[0]:.6f}, chi2 = {best_s[1]:.3f}")
    for row in best_s[2]:
        print("  s_R", row)
    print(f"best epsilon_H = {best_eps[0]:.6f}, chi2 = {best_eps[1]:.3f}")
    for row in best_eps[2]:
        print("  eps", row)
    print(f"wrote {summary}")
    print(f"wrote {curves}")
    print(f"wrote {details}")


if __name__ == "__main__":
    main()

import math
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution, minimize

from fit_fig2_hmg_radial_scale import build_newtonian_radial_grid, constraints, mass_to_vcirc
from reproduce_fig1_fit import HMG_S_R_FIT, hmg_angular_q_from_x
from run_comparisons import C_KMS, G, T0_KPC_PER_KMS


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"

M_MW_BAR = 6.0e10
M_M31_BAR = 1.1e11
D_M31_KPC = 780.0
RHO_VAC = 3.0 / (8.0 * math.pi * G * T0_KPC_PER_KMS * T0_KPC_PER_KMS)


def smoothstep01(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def neighbourhood_radius(r_kpc, r_lg, r_t, n):
    r_inner = HMG_S_R_FIT * r_kpc
    w = r_kpc**n / (r_kpc**n + r_t**n)
    return r_inner + (r_lg - r_inner) * w


def epsilon_environment(r_kpc, r_lg, r_t, n):
    r_nei = neighbourhood_radius(r_kpc, r_lg, r_t, n)
    # M31 enters only when the effective sphere starts to reach the M31
    # distance, with a broad transition to avoid an unphysical step.
    w_m31 = smoothstep01((r_nei - (D_M31_KPC - 160.0)) / 320.0)
    m_nei = M_MW_BAR + w_m31 * M_M31_BAR
    rho_nei = 3.0 * m_nei / (4.0 * math.pi * r_nei**3)
    eps2 = rho_nei / RHO_VAC + 1.0 / 6.0
    return np.sqrt(np.maximum(eps2, 1e-12)), r_nei, rho_nei / RHO_VAC, w_m31


def hmg_velocity_environment(r_kpc, v2_n, r_lg, r_t, n):
    v_n = np.sqrt(np.maximum(v2_n, 1e-12))
    g_n = np.maximum(v2_n / r_kpc, 1e-12)
    v_h = r_kpc / T0_KPC_PER_KMS
    eps, _, _, _ = epsilon_environment(r_kpc, r_lg, r_t, n)
    x_r = np.sqrt(2.0) * v_n / (eps * v_h)
    q_r = hmg_angular_q_from_x(x_r)
    extra_radial = 2.0 * C_KMS / T0_KPC_PER_KMS * q_r
    f_r = np.sqrt(1.0 + extra_radial / g_n)
    return np.sqrt(np.maximum(f_r * v2_n, 0.0))


def fit_environment(r, v2_n):
    obs = constraints()

    def chi_from_params(params):
        log_r_lg, log_r_t, log_n = params
        r_lg = math.exp(log_r_lg)
        r_t = math.exp(log_r_t)
        n = math.exp(log_n)
        if r_lg <= D_M31_KPC or r_t <= 5 or n <= 0:
            return 1e30
        vc = hmg_velocity_environment(r, v2_n, r_lg, r_t, n)
        total = 0.0
        for _, rr, vv, sig in obs:
            pred = float(np.interp(rr, r, vc))
            total += ((pred - vv) / sig) ** 2
        # Weak prior: the Local-Group neighbourhood should be Mpc-scale, not
        # arbitrarily enormous, and the transition should occur outside the
        # stellar disc.
        total += ((math.log(r_lg / 1200.0)) / math.log(2.5)) ** 2
        total += max(0.0, (30.0 - r_t) / 20.0) ** 2
        total += max(0.0, (n - 3.0) / 1.0) ** 2
        return total

    bounds = [
        (math.log(800.0), math.log(3500.0)),
        (math.log(25.0), math.log(350.0)),
        (math.log(0.8), math.log(4.0)),
    ]
    seed = differential_evolution(chi_from_params, bounds, polish=False, tol=1e-4, seed=8)
    res = minimize(chi_from_params, seed.x, method="Nelder-Mead", options={"maxiter": 1000})
    r_lg, r_t, n = map(math.exp, res.x)
    return r_lg, r_t, n, chi_from_params(res.x)


def write_outputs(r, v2_n, params):
    r_lg, r_t, n, chi2 = params
    vc = hmg_velocity_environment(r, v2_n, r_lg, r_t, n)
    eps, r_nei, rho_ratio, w_m31 = epsilon_environment(r, r_lg, r_t, n)
    OUT.mkdir(exist_ok=True)
    summary = OUT / "fig2_hmg_environment_fit_summary.csv"
    with summary.open("w", encoding="utf-8") as f:
        f.write("M_MW_bar,M_M31_bar,D_M31_kpc,rho_vac_Msun_kpc3,r_lg_kpc,r_t_kpc,n,chi2\n")
        f.write(f"{M_MW_BAR:.8g},{M_M31_BAR:.8g},{D_M31_KPC:.8g},{RHO_VAC:.8g},{r_lg:.8g},{r_t:.8g},{n:.8g},{chi2:.8g}\n")
    curves = OUT / "fig2_hmg_environment_curve.csv"
    with curves.open("w", encoding="utf-8") as f:
        f.write("R_kpc,vc_HMG_environment,epsilon_H,r_nei_kpc,s_equiv,rho_nei_over_rho_vac,w_M31\n")
        for i, rr in enumerate(r):
            f.write(f"{rr:.8g},{vc[i]:.8g},{eps[i]:.8g},{r_nei[i]:.8g},{r_nei[i]/rr:.8g},{rho_ratio[i]:.8g},{w_m31[i]:.8g}\n")
    residuals = OUT / "fig2_hmg_environment_residuals.csv"
    with residuals.open("w", encoding="utf-8") as f:
        f.write("label,R_kpc,vc_obs,sigma,pred,pull\n")
        for label, rr, vv, sig in constraints():
            pred = float(np.interp(rr, r, vc))
            f.write(f"{label},{rr:.8g},{vv:.8g},{sig:.8g},{pred:.8g},{(pred-vv)/sig:.8g}\n")
    return summary, curves, residuals


def main():
    r, v2_n = build_newtonian_radial_grid()
    params = fit_environment(r, v2_n)
    summary, curves, residuals = write_outputs(r, v2_n, params)
    print(f"r_lg={params[0]:.3f} kpc r_t={params[1]:.3f} kpc n={params[2]:.3f} chi2={params[3]:.3f}")
    print(f"wrote {summary}")
    print(f"wrote {curves}")
    print(f"wrote {residuals}")
    for R in [8, 10, 25, 100, 220, 500, 780]:
        vc = hmg_velocity_environment(np.array([R], dtype=float), np.interp([R], r, v2_n), params[0], params[1], params[2])[0]
        eps, rn, rrho, wm = epsilon_environment(np.array([R], dtype=float), params[0], params[1], params[2])
        print(f"R={R:5.0f} vc={vc:8.2f} eps={eps[0]:8.3f} r_nei={rn[0]:8.1f} s_eq={rn[0]/R:7.3f} rho/rhovac={rrho[0]:8.3f} wM31={wm[0]:5.3f}")


if __name__ == "__main__":
    main()

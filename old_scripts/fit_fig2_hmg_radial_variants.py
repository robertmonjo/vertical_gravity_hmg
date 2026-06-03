import math
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution, minimize, minimize_scalar

from fit_fig2_hmg_environment import TRANSITION_N, hmg_velocity_environment
from fit_fig2_hmg_radial_scale import (
    HMG_S_R_FIT,
    build_newtonian_radial_grid,
    constraints,
    hmg_velocity_from_epsilon,
    hmg_velocity_from_s,
)
from reproduce_fig1_fit import hmg_angular_q_from_x
from run_comparisons import C_KMS, G, T0_KPC_PER_KMS


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def hmg_velocity_from_s_array(r_kpc, v2_n, s_r):
    v_n = np.sqrt(np.maximum(v2_n, 1e-12))
    g_n = np.maximum(v2_n / r_kpc, 1e-12)
    v_h = r_kpc / T0_KPC_PER_KMS
    eps2 = 2.0 * v2_n / (np.maximum(s_r, 1e-9) ** 3 * v_h * v_h) + 1.0 / 6.0
    x_r = np.sqrt(2.0) * v_n / (np.sqrt(eps2) * v_h)
    q_r = hmg_angular_q_from_x(x_r)
    extra_radial = 2.0 * C_KMS / T0_KPC_PER_KMS * q_r
    f_r = np.sqrt(1.0 + extra_radial / g_n)
    return np.sqrt(np.maximum(f_r * v2_n, 0.0))


def s_saturated(r, s_out, r_t, n):
    return HMG_S_R_FIT + (s_out - HMG_S_R_FIT) * r**n / (r**n + r_t**n)


def s_powerlaw_capped(r, r_t, alpha, s_max):
    return np.minimum(s_max, HMG_S_R_FIT * (1.0 + r / r_t) ** alpha)


def hmg_velocity_fixed_neighbour(r, v2_n, r_nei):
    s = np.maximum(r_nei / r, 1e-6)
    return hmg_velocity_from_s_array(r, v2_n, s)


def observations(r, v_current):
    rows = []
    for rr in [8.0, 10.0, 15.0, 20.0, 25.0]:
        rows.append((f"inner current HMG {rr:g} kpc", rr, float(np.interp(rr, r, v_current)), 8.0, "inner"))
    for label, rr, vv, sig in constraints():
        rows.append((label, rr, vv, sig, "outer"))
    return rows


def chi_for_curve(r, vc, obs):
    total = 0.0
    inner = 0.0
    outer = 0.0
    for _, rr, vv, sig, group in obs:
        pred = float(np.interp(rr, r, vc))
        c = ((pred - vv) / sig) ** 2
        total += c
        if group == "inner":
            inner += c
        else:
            outer += c
    return total, inner, outer


def fit_scalar(name, r, v2_n, obs, func, bounds):
    def obj(logp):
        p = math.exp(logp)
        return chi_for_curve(r, func(p), obs)[0]

    res = minimize_scalar(obj, bounds=(math.log(bounds[0]), math.log(bounds[1])), method="bounded")
    p = math.exp(res.x)
    vc = func(p)
    return name, {"param": p}, vc, chi_for_curve(r, vc, obs)


def fit_vector(name, r, v2_n, obs, builder, bounds, prior=None, param_names=None, fixed_params=None):
    def obj(x):
        params = [math.exp(xx) for xx in x]
        for p, (lo, hi) in zip(params, bounds):
            if p < lo or p > hi:
                return 1e30
        vc = builder(*params)
        chi = chi_for_curve(r, vc, obs)[0]
        if prior is not None:
            chi += prior(*params)
        return chi

    log_bounds = [(math.log(a), math.log(b)) for a, b in bounds]
    seed = differential_evolution(obj, log_bounds, seed=14, polish=False, tol=1e-4)
    res = minimize(obj, seed.x, method="Nelder-Mead", options={"maxiter": 1200})
    params = [math.exp(xx) for xx in res.x]
    vc = builder(*params)
    if param_names is None:
        param_names = [f"p{i+1}" for i in range(len(params))]
    out_params = {key: value for key, value in zip(param_names, params)}
    if fixed_params:
        out_params.update(fixed_params)
    return name, out_params, vc, chi_for_curve(r, vc, obs)


def main():
    r, v2_n = build_newtonian_radial_grid()
    current = hmg_velocity_from_s(r, v2_n, HMG_S_R_FIT)
    obs = observations(r, current)

    results = []
    results.append(("constant_s_current", {"s_R": HMG_S_R_FIT}, current, chi_for_curve(r, current, obs)))
    results.append(
        fit_scalar(
            "constant_s_refit",
            r,
            v2_n,
            obs,
            lambda s: hmg_velocity_from_s(r, v2_n, s),
            (0.6, 8.0),
        )
    )
    results.append(
        fit_scalar(
            "constant_epsilon",
            r,
            v2_n,
            obs,
            lambda eps: hmg_velocity_from_epsilon(r, v2_n, eps),
            (1.0, 300.0),
        )
    )
    results.append(
        fit_scalar(
            "fixed_neighbour_radius",
            r,
            v2_n,
            obs,
            lambda rnei: hmg_velocity_fixed_neighbour(r, v2_n, rnei),
            (15.0, 400.0),
        )
    )
    results.append(
        fit_vector(
            "s_saturated",
            r,
            v2_n,
            obs,
            lambda s_out, r_t: hmg_velocity_from_s_array(r, v2_n, s_saturated(r, s_out, r_t, TRANSITION_N)),
            [(1.7, 8.0), (25.0, 350.0)],
            param_names=["s_out", "R_t"],
            fixed_params={"n_fixed": TRANSITION_N},
        )
    )
    results.append(
        fit_vector(
            "s_powerlaw_capped",
            r,
            v2_n,
            obs,
            lambda r_t, alpha, s_max: hmg_velocity_from_s_array(r, v2_n, s_powerlaw_capped(r, r_t, alpha, s_max)),
            [(20.0, 400.0), (0.05, 2.0), (2.0, 10.0)],
            param_names=["R_t", "alpha", "s_max"],
        )
    )
    results.append(
        fit_vector(
            "environment_density",
            r,
            v2_n,
            obs,
            lambda r_lg, r_t: hmg_velocity_environment(r, v2_n, r_lg, r_t, TRANSITION_N),
            [(800.0, 3500.0), (25.0, 350.0)],
            prior=lambda r_lg, r_t: ((math.log(r_lg / 1200.0)) / math.log(2.5)) ** 2
            + max(0.0, (30.0 - r_t) / 20.0) ** 2,
            param_names=["r_lg", "R_t"],
            fixed_params={"n_fixed": TRANSITION_N},
        )
    )

    OUT.mkdir(exist_ok=True)
    summary = OUT / "fig2_hmg_radial_variant_summary.csv"
    with summary.open("w", encoding="utf-8") as f:
        f.write("model,params,chi2_total,chi2_inner,chi2_outer\n")
        for name, params, _, chis in results:
            f.write(f"{name},{';'.join(f'{k}={v:.8g}' for k,v in params.items())},{chis[0]:.8g},{chis[1]:.8g},{chis[2]:.8g}\n")

    curves = OUT / "fig2_hmg_radial_variant_curves.csv"
    with curves.open("w", encoding="utf-8") as f:
        f.write("R_kpc," + ",".join(name for name, _, _, _ in results) + "\n")
        for i, rr in enumerate(r):
            f.write(f"{rr:.8g}," + ",".join(f"{vc[i]:.8g}" for _, _, vc, _ in results) + "\n")

    residuals = OUT / "fig2_hmg_radial_variant_residuals.csv"
    with residuals.open("w", encoding="utf-8") as f:
        f.write("model,label,group,R_kpc,vc_obs,sigma,pred,pull\n")
        for name, _, vc, _ in results:
            for label, rr, vv, sig, group in obs:
                pred = float(np.interp(rr, r, vc))
                f.write(f"{name},{label},{group},{rr:.8g},{vv:.8g},{sig:.8g},{pred:.8g},{(pred-vv)/sig:.8g}\n")

    print(f"wrote {summary}")
    for name, params, _, chis in results:
        print(f"{name:24s} chi2={chis[0]:7.3f} inner={chis[1]:7.3f} outer={chis[2]:7.3f} params={params}")
    print(f"wrote {curves}")
    print(f"wrote {residuals}")


if __name__ == "__main__":
    main()

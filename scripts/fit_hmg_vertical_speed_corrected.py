import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import fit_hmg_sR_sZ as base
from reproduce_fig1_fit import hmg_angular_q_from_x
from run_comparisons import C_KMS, T0_KPC_PER_KMS


OUT = Path(__file__).resolve().parent / "outputs"
N_DATA = 34 + 44


def vertical_speed(phi_n, k_z_n, zv, v2_n_vert, source):
    if source == "vN":
        return np.sqrt(np.maximum(v2_n_vert, 1e-12))
    if source == "sqrt2Phi":
        return np.sqrt(np.maximum(2.0 * phi_n, 1e-12))
    if source == "sqrt_zKz":
        return np.sqrt(np.maximum(zv * k_z_n, 1e-12))
    raise ValueError(f"unknown vertical speed source: {source}")


def epsilon_from_s_and_speed(v_z, R, s):
    v_h = R / T0_KPC_PER_KMS
    return np.sqrt(2.0 * v_z * v_z / (s**3 * v_h * v_h) + 1.0 / 6.0)


def build_base_context():
    (
        _rot,
        _vert,
        Rrot,
        Rv,
        zv,
        v2_n,
        v2_n_vert,
        phi_n,
        vc_obs,
        sig_v,
        phi_obs,
        sig_phi,
        sig_z,
    ) = base.build_inputs()
    k_z_n = base.vertical_force_from_phi(phi_n, Rv, zv)
    return Rrot, Rv, zv, v2_n, v2_n_vert, phi_n, k_z_n, vc_obs, sig_v, phi_obs, sig_phi, sig_z


def with_vertical_source(base_ctx, source):
    Rrot, Rv, zv, v2_n, v2_n_vert, phi_n, k_z_n, vc_obs, sig_v, phi_obs, sig_phi, sig_z = base_ctx
    vz = vertical_speed(phi_n, k_z_n, zv, v2_n_vert, source)
    return Rrot, Rv, zv, v2_n, phi_n, k_z_n, vz, vc_obs, sig_v, phi_obs, sig_phi, sig_z


def curves_s(ctx, s_r, s_z):
    Rrot, Rv, zv, v2_n, phi_n, k_z_n, vz, *_ = ctx

    v_n = np.sqrt(np.maximum(v2_n, 1e-12))
    g_n = np.maximum(v2_n / Rrot, 1e-12)
    v_h = Rrot / T0_KPC_PER_KMS
    eps_r = base.epsilon_from_s(v2_n, Rrot, s_r)
    x_r = np.sqrt(2.0) * v_n / (eps_r * v_h)
    q_r = hmg_angular_q_from_x(x_r)
    extra_r = 2.0 * C_KMS / T0_KPC_PER_KMS * q_r
    f_r = np.sqrt(1.0 + extra_r / g_n)
    vc = np.sqrt(np.maximum(f_r * v2_n, 0.0))

    v_h_z = Rv / T0_KPC_PER_KMS
    eps_z = epsilon_from_s_and_speed(vz, Rv, s_z)
    x_z = np.sqrt(2.0) * vz / (eps_z * v_h_z)
    q_z = hmg_angular_q_from_x(x_z)
    extra_z = 2.0 * C_KMS / T0_KPC_PER_KMS * q_z
    f_z = np.sqrt(1.0 + extra_z / k_z_n)
    phi = phi_n + base.integrate_delta_force((f_z - 1.0) * k_z_n, Rv, zv)
    return vc, phi, x_r, x_z, f_z


def curves_eps(ctx, eps_r, eps_z):
    Rrot, Rv, zv, v2_n, phi_n, k_z_n, vz, *_ = ctx

    v_n = np.sqrt(np.maximum(v2_n, 1e-12))
    g_n = np.maximum(v2_n / Rrot, 1e-12)
    v_h = Rrot / T0_KPC_PER_KMS
    x_r = np.sqrt(2.0) * v_n / (eps_r * v_h)
    q_r = hmg_angular_q_from_x(x_r)
    extra_r = 2.0 * C_KMS / T0_KPC_PER_KMS * q_r
    f_r = np.sqrt(1.0 + extra_r / g_n)
    vc = np.sqrt(np.maximum(f_r * v2_n, 0.0))

    v_h_z = Rv / T0_KPC_PER_KMS
    x_z = np.sqrt(2.0) * vz / (eps_z * v_h_z)
    q_z = hmg_angular_q_from_x(x_z)
    extra_z = 2.0 * C_KMS / T0_KPC_PER_KMS * q_z
    f_z = np.sqrt(1.0 + extra_z / k_z_n)
    phi = phi_n + base.integrate_delta_force((f_z - 1.0) * k_z_n, Rv, zv)
    return vc, phi, x_r, x_z, f_z


def score(ctx, vc, phi):
    _Rrot, Rv, zv, _v2_n, _phi_n, _k_z_n, _vz, vc_obs, sig_v, phi_obs, sig_phi, sig_z = ctx
    return base.score(vc, phi, Rv, zv, vc_obs, sig_v, phi_obs, sig_phi, sig_z)


def fit_s(base_ctx, source, bounds_r=(1.0, 10.0), bounds_z=(0.01, 300.0)):
    ctx = with_vertical_source(base_ctx, source)

    def objective(theta):
        s_r, s_z = np.exp(theta)
        if not (bounds_r[0] <= s_r <= bounds_r[1] and bounds_z[0] <= s_z <= bounds_z[1]):
            return 1e40
        vc, phi, *_ = curves_s(ctx, s_r, s_z)
        return score(ctx, vc, phi)[2]

    starts = [(1.0, 0.01), (1.0, 0.1), (1.0, 1.0), (1.7, 0.01), (3.0, 1.0)]
    log_bounds = [(math.log(bounds_r[0]), math.log(bounds_r[1])), (math.log(bounds_z[0]), math.log(bounds_z[1]))]
    best = None
    for s_r0, s_z0 in starts:
        s_r0 = min(max(s_r0, bounds_r[0] * 1.001), bounds_r[1] / 1.001)
        s_z0 = min(max(s_z0, bounds_z[0] * 1.001), bounds_z[1] / 1.001)
        res = minimize(
            objective,
            np.log([s_r0, s_z0]),
            method="L-BFGS-B",
            bounds=log_bounds,
            options={"maxiter": 250, "ftol": 1e-9},
        )
        if best is None or res.fun < best.fun:
            best = res

    s_r, s_z = np.exp(best.x)
    vc, phi, x_r, x_z, f_z = curves_s(ctx, s_r, s_z)
    cr, cz, ct = score(ctx, vc, phi)
    return result_row("s", source, s_r, s_z, cr, cz, ct, x_r, x_z, f_z)


def fit_eps(base_ctx, source, bounds_r=(0.01, 1e5), bounds_z=(0.01, 1e5)):
    ctx = with_vertical_source(base_ctx, source)

    def objective(theta):
        eps_r, eps_z = np.exp(theta)
        if not (bounds_r[0] <= eps_r <= bounds_r[1] and bounds_z[0] <= eps_z <= bounds_z[1]):
            return 1e40
        vc, phi, *_ = curves_eps(ctx, eps_r, eps_z)
        return score(ctx, vc, phi)[2]

    starts = [(100.0, 0.01), (500.0, 0.01), (500.0, 1.0), (1000.0, 0.1), (100.0, 10.0)]
    log_bounds = [(math.log(bounds_r[0]), math.log(bounds_r[1])), (math.log(bounds_z[0]), math.log(bounds_z[1]))]
    best = None
    for er0, ez0 in starts:
        er0 = min(max(er0, bounds_r[0] * 1.001), bounds_r[1] / 1.001)
        ez0 = min(max(ez0, bounds_z[0] * 1.001), bounds_z[1] / 1.001)
        res = minimize(
            objective,
            np.log([er0, ez0]),
            method="L-BFGS-B",
            bounds=log_bounds,
            options={"maxiter": 250, "ftol": 1e-9},
        )
        if best is None or res.fun < best.fun:
            best = res

    eps_r, eps_z = np.exp(best.x)
    vc, phi, x_r, x_z, f_z = curves_eps(ctx, eps_r, eps_z)
    cr, cz, ct = score(ctx, vc, phi)
    return result_row("epsilon", source, eps_r, eps_z, cr, cz, ct, x_r, x_z, f_z)


def result_row(mode, source, p_r, p_z, cr, cz, ct, x_r, x_z, f_z):
    return {
        "mode": mode,
        "vZ_source": source,
        "param_R": float(p_r),
        "param_Z": float(p_z),
        "chi2_radial": float(cr),
        "chi2_vertical": float(cz),
        "chi2_total": float(ct),
        "chi2_nu": float(ct / (N_DATA - 2)),
        "median_xR": float(np.median(x_r)),
        "median_xZ": float(np.median(x_z)),
        "median_fZ": float(np.median(f_z)),
    }


def main():
    base_ctx = build_base_context()
    rows = []
    for source in ["vN", "sqrt2Phi", "sqrt_zKz"]:
        rows.append(fit_s(base_ctx, source))
        rows.append(fit_eps(base_ctx, source))

    OUT.mkdir(exist_ok=True)
    path = OUT / "hmg_vertical_speed_corrected.csv"
    fields = [
        "mode",
        "vZ_source",
        "param_R",
        "param_Z",
        "chi2_radial",
        "chi2_vertical",
        "chi2_total",
        "chi2_nu",
        "median_xR",
        "median_xZ",
        "median_fZ",
    ]
    with path.open("w", encoding="utf-8") as f:
        f.write(",".join(fields) + "\n")
        for row in rows:
            f.write(",".join(str(row[k]) for k in fields) + "\n")
            print(
                f"{row['mode']:7s} {row['vZ_source']:9s} "
                f"pR={row['param_R']:.6g} pZ={row['param_Z']:.6g} "
                f"chi2_nu={row['chi2_nu']:.4f} "
                f"chi2=({row['chi2_radial']:.2f}+{row['chi2_vertical']:.2f}) "
                f"xZ={row['median_xZ']:.3g} fZ={row['median_fZ']:.3f}"
            )
    print(path)


if __name__ == "__main__":
    main()

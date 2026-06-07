import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from reproduce_fig1_fit import component_grid, component_predictions, hmg_angular_q_from_x
from run_comparisons import C_KMS, T0_KPC_PER_KMS, bulge_accel_components, bulge_potential, parse_tex_tables


OUT = Path(__file__).resolve().parent / "outputs"
N_DATA = 34 + 44
EPS_PHYS_MIN = math.sqrt(1.0 / 6.0)


def build_inputs(gas_scale):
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
    v2_n = thin[0] + thick[0] + gas_scale * gas[0] + np.maximum(Rrot * np.abs(bR), 0.0)
    phi_b = bulge_potential(np.sqrt(Rv * Rv + zv * zv)) - bulge_potential(Rv)
    phi_n = thin[1] + thick[1] + gas_scale * gas[1] + phi_b

    vc_obs = np.array([r["vc_kms"] for r in rot])
    sig_v = np.array([r["sigma_total_kms"] for r in rot])
    phi_obs = np.array([r["Phi_kms2"] for r in vert])
    sig_phi = np.array([r["sigma_Phi_kms2"] for r in vert])
    sig_z = np.array([r["sigma_z_kpc"] for r in vert])

    rot_v = [{"R_kpc": float(r), "vc_kms": 0.0, "sigma_obs_kms": 1.0, "sigma_total_kms": 1.0} for r in Rv]
    thin_v = component_predictions(rot_v, vert, thin_g)
    thick_v = component_predictions(rot_v, vert, thick_g)
    gas_v = component_predictions(rot_v, vert, gas_g)
    bR_v, _ = bulge_accel_components(Rv, np.zeros_like(Rv))
    v2_n_vert = thin_v[0] + thick_v[0] + gas_scale * gas_v[0] + np.maximum(Rv * np.abs(bR_v), 0.0)

    return Rrot, Rv, zv, v2_n, v2_n_vert, phi_n, vc_obs, sig_v, phi_obs, sig_phi, sig_z


def vertical_force_from_phi(phi, Rv, zv):
    kz = np.zeros_like(phi)
    for radius in sorted(set(Rv)):
        idx = np.where(np.abs(Rv - radius) < 1e-8)[0]
        order = idx[np.argsort(zv[idx])]
        z = zv[order]
        p = phi[order]
        if len(z) < 2:
            kz[order] = np.maximum(p / np.maximum(z, 1e-6), 1e-12)
            continue
        if z[0] <= 1e-12:
            z0 = z
            p0 = p
        else:
            z0 = np.r_[0.0, z]
            p0 = np.r_[0.0, p]
        k0 = np.gradient(p0, z0, edge_order=1)
        kz[order] = np.maximum(k0 if z[0] <= 1e-12 else k0[1:], 1e-12)
    return kz


def integrate_delta_force(delta_k, Rv, zv):
    out = np.zeros_like(delta_k)
    for radius in sorted(set(Rv)):
        idx = np.where(np.abs(Rv - radius) < 1e-8)[0]
        order = idx[np.argsort(zv[idx])]
        z = zv[order]
        dk = delta_k[order]
        if len(z) and z[0] <= 1e-12:
            z0 = z
            dk0 = dk
        else:
            z0 = np.r_[0.0, z]
            dk0 = np.r_[dk[0], dk]
        cumulative = np.zeros_like(z0)
        for i in range(1, len(z0)):
            cumulative[i] = cumulative[i - 1] + 0.5 * (dk0[i] + dk0[i - 1]) * (z0[i] - z0[i - 1])
        out[order] = cumulative if len(z) and z[0] <= 1e-12 else cumulative[1:]
    return out


def epsilon_from_s(v2_n, R, s):
    v_h = R / T0_KPC_PER_KMS
    return np.sqrt(2.0 * v2_n / (s**3 * v_h * v_h) + 1.0 / 6.0)


def vertical_sigma_eff(phi, Rv, zv, sig_phi, sig_z):
    kz = np.zeros_like(phi)
    for R in sorted(set(Rv)):
        idx = np.where(np.abs(Rv - R) < 1e-6)[0]
        order = idx[np.argsort(zv[idx])]
        dphi_dz = np.gradient(phi[order], zv[order], edge_order=1) if len(order) > 1 else np.zeros_like(order, dtype=float)
        kz[order] = np.abs(dphi_dz)
    return np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)


def score(ctx, vc, phi):
    Rrot, Rv, zv, _v2_n, _v2_n_vert, _phi_n, vc_obs, sig_v, phi_obs, sig_phi, sig_z = ctx
    cr = float(np.sum(((vc - vc_obs) / sig_v) ** 2))
    sig_eff = vertical_sigma_eff(phi, Rv, zv, sig_phi, sig_z)
    cz = float(np.sum(((phi - phi_obs) / sig_eff) ** 2))
    return cr, cz, cr + cz


def curves_s(ctx, s_r, s_z):
    Rrot, Rv, zv, v2_n, v2_n_vert, phi_n, *_ = ctx
    v_n = np.sqrt(np.maximum(v2_n, 1e-12))
    g_n = np.maximum(v2_n / Rrot, 1e-12)
    v_h = Rrot / T0_KPC_PER_KMS
    eps_r = epsilon_from_s(v2_n, Rrot, s_r)
    x_r = np.sqrt(2.0) * v_n / (eps_r * v_h)
    q_r = hmg_angular_q_from_x(x_r)
    extra_r = 2.0 * C_KMS / T0_KPC_PER_KMS * q_r
    vc = np.sqrt(np.maximum(np.sqrt(1.0 + extra_r / g_n) * v2_n, 0.0))

    v_z = np.sqrt(np.maximum(v2_n_vert, 1e-12))
    v_h_z = Rv / T0_KPC_PER_KMS
    eps_z = epsilon_from_s(v2_n_vert, Rv, s_z)
    x_z = np.sqrt(2.0) * v_z / (eps_z * v_h_z)
    q_z = hmg_angular_q_from_x(x_z)
    k_z_n = vertical_force_from_phi(phi_n, Rv, zv)
    f_z = np.sqrt(1.0 + (2.0 * C_KMS / T0_KPC_PER_KMS * q_z) / k_z_n)
    phi = phi_n + integrate_delta_force((f_z - 1.0) * k_z_n, Rv, zv)
    return vc, phi, x_r, x_z, f_z


def curves_eps(ctx, eps_r, eps_z):
    Rrot, Rv, zv, v2_n, v2_n_vert, phi_n, *_ = ctx
    v_n = np.sqrt(np.maximum(v2_n, 1e-12))
    g_n = np.maximum(v2_n / Rrot, 1e-12)
    v_h = Rrot / T0_KPC_PER_KMS
    x_r = np.sqrt(2.0) * v_n / (eps_r * v_h)
    q_r = hmg_angular_q_from_x(x_r)
    extra_r = 2.0 * C_KMS / T0_KPC_PER_KMS * q_r
    vc = np.sqrt(np.maximum(np.sqrt(1.0 + extra_r / g_n) * v2_n, 0.0))

    v_z = np.sqrt(np.maximum(v2_n_vert, 1e-12))
    v_h_z = Rv / T0_KPC_PER_KMS
    x_z = np.sqrt(2.0) * v_z / (eps_z * v_h_z)
    q_z = hmg_angular_q_from_x(x_z)
    k_z_n = vertical_force_from_phi(phi_n, Rv, zv)
    f_z = np.sqrt(1.0 + (2.0 * C_KMS / T0_KPC_PER_KMS * q_z) / k_z_n)
    phi = phi_n + integrate_delta_force((f_z - 1.0) * k_z_n, Rv, zv)
    return vc, phi, x_r, x_z, f_z


def fit_s(ctx, label, bounds_r=(1.0, 10.0), bounds_z=(0.01, 300.0)):
    def radial_objective(log_s_r):
        vc, phi, *_ = curves_s(ctx, math.exp(log_s_r), 1.0)
        return score(ctx, vc, phi)[0]

    def vertical_objective(log_s_z):
        vc, phi, *_ = curves_s(ctx, 1.654, math.exp(log_s_z))
        return score(ctx, vc, phi)[1]

    r_res = minimize_scalar(radial_objective, bounds=(math.log(bounds_r[0]), math.log(bounds_r[1])), method="bounded", options={"xatol": 1e-7})
    z_res = minimize_scalar(vertical_objective, bounds=(math.log(bounds_z[0]), math.log(bounds_z[1])), method="bounded", options={"xatol": 1e-7})
    z_candidates = [math.log(bounds_z[0]), z_res.x, math.log(bounds_z[1])]
    z_best = min(z_candidates, key=vertical_objective)
    s_r, s_z = math.exp(r_res.x), math.exp(z_best)
    vc, phi, x_r, x_z, f_z = curves_s(ctx, s_r, s_z)
    return row(label, "s", s_r, s_z, *score(ctx, vc, phi), x_r, x_z, f_z)


def fit_eps(ctx, label, bounds_r=(EPS_PHYS_MIN, 1e5), bounds_z=(EPS_PHYS_MIN, 1e5)):
    def radial_objective(log_eps_r):
        vc, phi, *_ = curves_eps(ctx, math.exp(log_eps_r), 1.0)
        return score(ctx, vc, phi)[0]

    def vertical_objective(log_eps_z):
        vc, phi, *_ = curves_eps(ctx, 500.0, math.exp(log_eps_z))
        return score(ctx, vc, phi)[1]

    r_res = minimize_scalar(radial_objective, bounds=(math.log(bounds_r[0]), math.log(bounds_r[1])), method="bounded", options={"xatol": 1e-7})
    z_res = minimize_scalar(vertical_objective, bounds=(math.log(bounds_z[0]), math.log(bounds_z[1])), method="bounded", options={"xatol": 1e-7})
    z_candidates = [math.log(bounds_z[0]), z_res.x, math.log(bounds_z[1])]
    z_best = min(z_candidates, key=vertical_objective)
    eps_r, eps_z = math.exp(r_res.x), math.exp(z_best)
    vc, phi, x_r, x_z, f_z = curves_eps(ctx, eps_r, eps_z)
    return row(label, "epsilon_phys", eps_r, eps_z, *score(ctx, vc, phi), x_r, x_z, f_z)


def row(label, mode, p_r, p_z, cr, cz, ct, x_r, x_z, f_z):
    return {
        "case": label,
        "mode": mode,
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
    rows = []
    for gas_scale in [1.0, 1.36]:
        ctx = build_inputs(gas_scale)
        rows.append(fit_s(ctx, f"gas{gas_scale:g}_s_free"))
        rows.append(fit_s(ctx, f"gas{gas_scale:g}_s_ge1", bounds_z=(1.0, 300.0)))
        rows.append(fit_eps(ctx, f"gas{gas_scale:g}_epsilon_phys"))

    OUT.mkdir(exist_ok=True)
    path = OUT / "hmg_gas_scale_compare.csv"
    fields = ["case", "mode", "param_R", "param_Z", "chi2_radial", "chi2_vertical", "chi2_total", "chi2_nu", "median_xR", "median_xZ", "median_fZ"]
    with path.open("w", encoding="utf-8") as f:
        f.write(",".join(fields) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in fields) + "\n")
            print(
                f"{r['case']:22s} {r['mode']:12s} pR={r['param_R']:.6g} pZ={r['param_Z']:.6g} "
                f"chi2_nu={r['chi2_nu']:.4f} chi2=({r['chi2_radial']:.2f}+{r['chi2_vertical']:.2f})"
            )
    print(path)


if __name__ == "__main__":
    main()

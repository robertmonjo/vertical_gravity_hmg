import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from reproduce_fig1_fit import GAS_SCALE, component_grid, component_predictions, hmg_angular_q_from_x
from run_comparisons import C_KMS, T0_KPC_PER_KMS, bulge_accel_components, bulge_potential, parse_tex_tables


OUT = Path(__file__).resolve().parent / "outputs"


def build_inputs():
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
    v2_n = thin[0] + thick[0] + GAS_SCALE * gas[0] + np.maximum(Rrot * np.abs(bR), 0.0)
    phi_b = bulge_potential(np.sqrt(Rv * Rv + zv * zv)) - bulge_potential(Rv)
    phi_n = thin[1] + thick[1] + GAS_SCALE * gas[1] + phi_b
    vc_obs = np.array([r["vc_kms"] for r in rot])
    sig_v = np.array([r["sigma_total_kms"] for r in rot])
    phi_obs = np.array([r["Phi_kms2"] for r in vert])
    sig_phi = np.array([r["sigma_Phi_kms2"] for r in vert])
    sig_z = np.array([r["sigma_z_kpc"] for r in vert])
    rot_v = [
        {
            "R_kpc": float(r),
            "vc_kms": 0.0,
            "sigma_obs_kms": 1.0,
            "sigma_total_kms": 1.0,
        }
        for r in Rv
    ]
    thin_v = component_predictions(rot_v, vert, thin_g)
    thick_v = component_predictions(rot_v, vert, thick_g)
    gas_v = component_predictions(rot_v, vert, gas_g)
    bR_v, _ = bulge_accel_components(Rv, np.zeros_like(Rv))
    v2_n_vert = thin_v[0] + thick_v[0] + GAS_SCALE * gas_v[0] + np.maximum(Rv * np.abs(bR_v), 0.0)
    return rot, vert, Rrot, Rv, zv, v2_n, v2_n_vert, phi_n, vc_obs, sig_v, phi_obs, sig_phi, sig_z


def epsilon_from_s(v2_n, R, s):
    v_h = R / T0_KPC_PER_KMS
    return np.sqrt(2.0 * v2_n / (s**3 * v_h * v_h) + 1.0 / 6.0)


def curves(Rrot, Rv, v2_n, v2_n_vert, phi_n, s_r, s_z):
    v_n = np.sqrt(np.maximum(v2_n, 1e-12))
    g_n = np.maximum(v2_n / Rrot, 1e-12)
    v_h = Rrot / T0_KPC_PER_KMS

    eps_r = epsilon_from_s(v2_n, Rrot, s_r)
    x_r = np.sqrt(2.0) * v_n / (eps_r * v_h)
    q_r = hmg_angular_q_from_x(x_r)
    extra = 2.0 * C_KMS / T0_KPC_PER_KMS * q_r
    f_r = np.sqrt(1.0 + extra / g_n)
    vc = np.sqrt(np.maximum(f_r * v2_n, 0.0))

    v_h_vert = Rv / T0_KPC_PER_KMS
    v_z_n = np.sqrt(np.maximum(v2_n_vert, 1e-12))
    eps_z = epsilon_from_s(v2_n_vert, Rv, s_z)
    x_z = np.sqrt(2.0) * v_z_n / (eps_z * v_h_vert)
    q_z = hmg_angular_q_from_x(x_z)
    g_z = np.maximum(2.0 * phi_n / Rv, 1e-12)
    extra_z = 2.0 * C_KMS / T0_KPC_PER_KMS * q_z
    f_z = np.sqrt(1.0 + extra_z / g_z)
    phi = f_z * phi_n
    return vc, phi, x_r, x_z, f_z


def vertical_sigma_eff(phi, Rv, zv, sig_phi, sig_z):
    kz = np.zeros_like(phi)
    for R in sorted(set(Rv)):
        idx = np.where(np.abs(Rv - R) < 1e-6)[0]
        order = idx[np.argsort(zv[idx])]
        dphi_dz = np.gradient(phi[order], zv[order], edge_order=1) if len(order) > 1 else np.zeros_like(order, dtype=float)
        kz[order] = np.abs(dphi_dz)
    return np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)


def score(vc, phi, Rv, zv, vc_obs, sig_v, phi_obs, sig_phi, sig_z):
    cr = float(np.sum(((vc - vc_obs) / sig_v) ** 2))
    sig_eff = vertical_sigma_eff(phi, Rv, zv, sig_phi, sig_z)
    cz = float(np.sum(((phi - phi_obs) / sig_eff) ** 2))
    return cr, cz, cr + cz


def fit_case(bounds_r=(0.3, 10.0), bounds_z=(0.3, 10.0), label="free"):
    inputs = build_inputs()
    _rot, _vert, Rrot, Rv, zv, v2_n, v2_n_vert, phi_n, vc_obs, sig_v, phi_obs, sig_phi, sig_z = inputs

    def objective(theta):
        s_r = math.exp(theta[0])
        s_z = math.exp(theta[1])
        if not (bounds_r[0] <= s_r <= bounds_r[1] and bounds_z[0] <= s_z <= bounds_z[1]):
            return 1e30
        vc, phi, *_ = curves(Rrot, Rv, v2_n, v2_n_vert, phi_n, s_r, s_z)
        return score(vc, phi, Rv, zv, vc_obs, sig_v, phi_obs, sig_phi, sig_z)[2]

    starts = [
        (1.0, 0.01),
        (1.0, 0.03),
        (1.0, 0.3),
        (1.0, 1.0),
        (1.0, 3.0),
        (1.0, 100.0),
        (3.0, 1.0),
        (3.0, 30.0),
        (0.7, 0.03),
        (0.7, 2.0),
    ]
    best = None
    for sr0, sz0 in starts:
        sr0 = min(max(sr0, bounds_r[0] * 1.001), bounds_r[1] / 1.001)
        sz0 = min(max(sz0, bounds_z[0] * 1.001), bounds_z[1] / 1.001)
        res = minimize(
            objective,
            x0=np.log([sr0, sz0]),
            method="Nelder-Mead",
            options={"maxiter": 500, "xatol": 1e-6, "fatol": 1e-4},
        )
        if best is None or res.fun < best.fun:
            best = res

    s_r, s_z = np.exp(best.x)
    vc, phi, x_r, x_z, f_z = curves(Rrot, Rv, v2_n, v2_n_vert, phi_n, s_r, s_z)
    cr, cz, ct = score(vc, phi, Rv, zv, vc_obs, sig_v, phi_obs, sig_phi, sig_z)
    return {
        "case": label,
        "s_R": s_r,
        "s_z": s_z,
        "chi2_radial": cr,
        "chi2_vertical": cz,
        "chi2_total": ct,
        "median_xR": float(np.median(x_r)),
        "median_xz": float(np.median(x_z)),
        "median_f_z": float(np.median(f_z)),
    }


def main():
    rows = [
        fit_case((0.3, 10.0), (0.01, 300.0), "free_0.01_300_vN_vertical"),
        fit_case((1.0, 10.0), (0.01, 300.0), "sR_ge_1_vN_vertical"),
        fit_case((1.0, 2.0), (0.01, 300.0), "sR_near_1_vN_vertical"),
    ]
    OUT.mkdir(exist_ok=True)
    with (OUT / "hmg_sR_sZ_fit_summary.csv").open("w", encoding="utf-8") as f:
        f.write("case,s_R,s_z,chi2_radial,chi2_vertical,chi2_total,reduced,median_xR,median_xz,median_f_z\n")
        for r in rows:
            red = r["chi2_total"] / (34 + 44 - 2)
            f.write(
                f"{r['case']},{r['s_R']:.8g},{r['s_z']:.8g},{r['chi2_radial']:.8g},"
                f"{r['chi2_vertical']:.8g},{r['chi2_total']:.8g},{red:.8g},"
                f"{r['median_xR']:.8g},{r['median_xz']:.8g},{r['median_f_z']:.8g}\n"
            )
            print(
                f"{r['case']} s_R={r['s_R']:.6g} s_z={r['s_z']:.6g} "
                f"chiR={r['chi2_radial']:.3f} chiZ={r['chi2_vertical']:.3f} "
                f"total={r['chi2_total']:.3f} xR={r['median_xR']:.3f} xz={r['median_xz']:.3f} "
                f"f_z={r['median_f_z']:.3f}"
            )


if __name__ == "__main__":
    main()

import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from reproduce_fig1_fit import component_grid, component_predictions, hmg_angular_q_from_x
from run_comparisons import C_KMS, G, T0_KPC_PER_KMS, bulge_accel_components, parse_tex_tables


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
    bR, _ = bulge_accel_components(Rrot, np.zeros_like(Rrot))
    v2_n = thin[0] + thick[0] + gas[0] + np.maximum(Rrot * np.abs(bR), 0.0)
    phi_n = thin[1] + thick[1] + gas[1]
    vc_obs = np.array([r["vc_kms"] for r in rot])
    sig_v = np.array([r["sigma_total_kms"] for r in rot])
    phi_obs = np.array([r["Phi_kms2"] for r in vert])
    sig_phi = np.sqrt(np.array([r["sigma_Phi_kms2"] for r in vert]) ** 2 + (0.05 * phi_obs) ** 2)
    return rot, vert, Rrot, Rv, v2_n, phi_n, vc_obs, sig_v, phi_obs, sig_phi


def score(vc, phi, vc_obs, sig_v, phi_obs, sig_phi):
    cr = float(np.sum(((vc - vc_obs) / sig_v) ** 2))
    cz = float(np.sum(((phi - phi_obs) / sig_phi) ** 2))
    return cr, cz, cr + cz


def curves(Rrot, Rv, v2_n, phi_n, epsilon_h=None, s=None, v_z_source="baryon", phi_obs=None):
    v_n = np.sqrt(np.maximum(v2_n, 1e-12))
    g_n = np.maximum(v2_n / Rrot, 1e-12)
    v_h = Rrot / T0_KPC_PER_KMS
    if epsilon_h is None:
        eps2 = 2.0 * v2_n / (max(s, 1e-8) ** 3 * v_h * v_h) + 1.0 / 6.0
        epsilon_h_arr = np.sqrt(eps2)
    else:
        epsilon_h_arr = np.full_like(Rrot, float(epsilon_h))

    x_r = np.sqrt(2.0) * v_n / (epsilon_h_arr * v_h)
    q_r = hmg_angular_q_from_x(x_r)
    extra = 2.0 * C_KMS / T0_KPC_PER_KMS * q_r
    f_r = np.sqrt(1.0 + extra / g_n)
    vc = np.sqrt(np.maximum(f_r * v2_n, 0.0))

    v_n_vert = np.interp(Rv, Rrot, v_n)
    x_r_vert = np.interp(Rv, Rrot, x_r)
    q_r_vert = hmg_angular_q_from_x(x_r_vert)
    f_r_vert = np.interp(Rv, Rrot, f_r)
    if v_z_source == "observed":
        v_z = np.sqrt(np.maximum(2.0 * phi_obs, 1e-12))
    else:
        v_z = np.sqrt(np.maximum(2.0 * phi_n, 1e-12))
    x_z = x_r_vert * v_z / np.maximum(v_n_vert, 1e-12)
    q_z = hmg_angular_q_from_x(x_z)
    lam = np.clip(q_z / np.maximum(q_r_vert, 1e-12), 0.0, 1.0)
    phi = (1.0 + lam * (f_r_vert - 1.0)) * phi_n
    return vc, phi, x_r, x_z, lam


def fit_variant(v_z_source, mode, inputs, s_bounds=(0.1, 10.0)):
    _rot, _vert, Rrot, Rv, v2_n, phi_n, vc_obs, sig_v, phi_obs, sig_phi = inputs
    if mode == "epsilon":
        def obj(logeps):
            vc, phi, *_ = curves(Rrot, Rv, v2_n, phi_n, epsilon_h=math.exp(logeps), v_z_source=v_z_source, phi_obs=phi_obs)
            return score(vc, phi, vc_obs, sig_v, phi_obs, sig_phi)[2]
        res = minimize_scalar(obj, bounds=(math.log(1.0), math.log(3000.0)), method="bounded")
        param = math.exp(res.x)
        vc, phi, x_r, x_z, lam = curves(Rrot, Rv, v2_n, phi_n, epsilon_h=param, v_z_source=v_z_source, phi_obs=phi_obs)
    else:
        def obj(logs):
            vc, phi, *_ = curves(Rrot, Rv, v2_n, phi_n, s=math.exp(logs), v_z_source=v_z_source, phi_obs=phi_obs)
            return score(vc, phi, vc_obs, sig_v, phi_obs, sig_phi)[2]
        res = minimize_scalar(obj, bounds=(math.log(s_bounds[0]), math.log(s_bounds[1])), method="bounded")
        param = math.exp(res.x)
        vc, phi, x_r, x_z, lam = curves(Rrot, Rv, v2_n, phi_n, s=param, v_z_source=v_z_source, phi_obs=phi_obs)
    cr, cz, ct = score(vc, phi, vc_obs, sig_v, phi_obs, sig_phi)
    return {
        "mode": mode,
        "v_z_source": v_z_source,
        "param": param,
        "chi2_radial": cr,
        "chi2_vertical": cz,
        "chi2_total": ct,
        "median_xR": float(np.median(x_r)),
        "median_xz": float(np.median(x_z)),
        "median_lambda_z": float(np.median(lam)),
    }


def main():
    inputs = build_inputs()
    rows = []
    rows.append(fit_variant("baryon", "epsilon", inputs))
    rows.append(fit_variant("baryon", "s", inputs, s_bounds=(0.1, 10.0)))
    constrained = fit_variant("baryon", "s", inputs, s_bounds=(1.0, 10.0))
    constrained["mode"] = "s_ge_1"
    rows.append(constrained)

    OUT.mkdir(exist_ok=True)
    path = OUT / "hmg_vertical_speed_variants.csv"
    with path.open("w", encoding="utf-8") as f:
        f.write("mode,v_z_source,param,chi2_radial,chi2_vertical,chi2_total,median_xR,median_xz,median_lambda_z\n")
        for r in rows:
            f.write(
                f"{r['mode']},{r['v_z_source']},{r['param']:.8g},{r['chi2_radial']:.8g},"
                f"{r['chi2_vertical']:.8g},{r['chi2_total']:.8g},{r['median_xR']:.8g},"
                f"{r['median_xz']:.8g},{r['median_lambda_z']:.8g}\n"
            )
    for r in rows:
        label = "epsilon_H" if r["mode"] == "epsilon" else "s"
        print(
            f"{r['v_z_source']:8s} {label:9s}={r['param']:.6g} "
            f"chiR={r['chi2_radial']:.3f} chiZ={r['chi2_vertical']:.3f} total={r['chi2_total']:.3f} "
            f"xR={r['median_xR']:.3f} xz={r['median_xz']:.3f} lam={r['median_lambda_z']:.3f}"
        )


if __name__ == "__main__":
    main()

import csv
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import reproduce_fig1_fit as rf
from run_comparisons import C_KMS, T0_KPC_PER_KMS, bulge_accel_components, bulge_potential, parse_tex_tables


OUT = Path(__file__).resolve().parent / "outputs"


def vertical_sigma_eff(phi, Rv, zv, sig_phi, sig_z):
    kz = np.zeros_like(phi)
    for R in sorted(set(Rv)):
        idx = np.where(np.abs(Rv - R) < 1e-6)[0]
        order = idx[np.argsort(zv[idx])]
        dphi_dz = np.gradient(phi[order], zv[order], edge_order=1) if len(order) > 1 else np.zeros_like(order, dtype=float)
        kz[order] = np.abs(dphi_dz)
    return np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)


def split_score(rot, vert, vc, phi, k):
    vc_obs = np.array([r["vc_kms"] for r in rot])
    sig_v = np.array([r["sigma_total_kms"] for r in rot])
    phi_obs = np.array([r["Phi_kms2"] for r in vert])
    sig_phi = np.array([r["sigma_Phi_kms2"] for r in vert])
    sig_z = np.array([r["sigma_z_kpc"] for r in vert])
    Rv = np.array([r["R_kpc"] for r in vert])
    zv = np.array([r["z_kpc"] for r in vert])
    chi_r = float(np.sum(((vc - vc_obs) / sig_v) ** 2))
    sig_eff = vertical_sigma_eff(phi, Rv, zv, sig_phi, sig_z)
    chi_z = float(np.sum(((phi - phi_obs) / sig_eff) ** 2))
    chi = chi_r + chi_z
    return chi_r, chi_z, chi, chi / max(len(rot) + len(vert) - k, 1)


def stellar_prior(thin_s, thick_s):
    return ((thin_s - 1.0) / (0.003 / 0.045)) ** 2 + ((thick_s - 1.0) / (0.0006 / 0.00525)) ** 2


def fit_mond(kind, rot, vert, thin, thick, gas_bulge):
    def objective(log_scales):
        thin_s, thick_s = np.exp(log_scales)
        vc, phi = rf.model_arrays_mond_proxy(rot, vert, thin, thick, gas_bulge, kind, thin_s, thick_s)
        return split_score(rot, vert, vc, phi, 2)[2] + stellar_prior(thin_s, thick_s)

    best = None
    starts = [(1.0, 1.0), (0.6, 1.0), (1.2, 1.0), (0.6, 1.5), (1.5, 1.5)]
    for start in starts:
        res = minimize(objective, np.log(start), method="Nelder-Mead", options={"maxiter": 500, "xatol": 1e-7, "fatol": 1e-5})
        if best is None or res.fun < best.fun:
            best = res
    thin_s, thick_s = np.exp(best.x)
    vc, phi = rf.model_arrays_mond_proxy(rot, vert, thin, thick, gas_bulge, kind, thin_s, thick_s)
    return (thin_s, thick_s), split_score(rot, vert, vc, phi, 2)


def epsilon_from_s(v2_n, R, s):
    v_h = R / T0_KPC_PER_KMS
    return np.sqrt(2.0 * v2_n / (s**3 * v_h * v_h) + 1.0 / 6.0)


def hmg_curves(rot, vert, v2_n, phi_n, s_r, s_z):
    Rrot = np.array([r["R_kpc"] for r in rot])
    Rv = np.array([r["R_kpc"] for r in vert])
    v_n = np.sqrt(np.maximum(v2_n, 1e-12))
    g_n = np.maximum(v2_n / Rrot, 1e-12)
    v_h = Rrot / T0_KPC_PER_KMS
    eps_r = epsilon_from_s(v2_n, Rrot, s_r)
    x_r = np.sqrt(2.0) * v_n / (eps_r * v_h)
    q_r = rf.hmg_angular_q_from_x(x_r)
    extra = 2.0 * C_KMS / T0_KPC_PER_KMS * q_r
    f_r = np.sqrt(1.0 + extra / g_n)
    vc = np.sqrt(np.maximum(f_r * v2_n, 0.0))

    v2_n_vert = np.interp(Rv, Rrot, v2_n)
    v_h_vert = Rv / T0_KPC_PER_KMS
    eps_z = epsilon_from_s(v2_n_vert, Rv, s_z)
    v_z_n = np.sqrt(np.maximum(2.0 * phi_n, 1e-12))
    x_z = np.sqrt(2.0) * v_z_n / (eps_z * v_h_vert)
    q_z = rf.hmg_angular_q_from_x(x_z)
    q_r_vert = rf.hmg_angular_q_from_x(np.interp(Rv, Rrot, x_r))
    lam = np.clip(q_z / np.maximum(q_r_vert, 1e-12), 0.0, 1.0)
    f_r_vert = np.interp(Rv, Rrot, f_r)
    phi = (1.0 + lam * (f_r_vert - 1.0)) * phi_n
    return vc, phi


def fit_hmg(rot, vert, thin, thick, gas_bulge):
    v2_n = thin[0] + thick[0] + gas_bulge[0]
    phi_n = thin[1] + thick[1] + gas_bulge[1]

    def objective(log_s):
        s_r, s_z = np.exp(log_s)
        if s_r < 1.0 or s_r > 20.0 or s_z < 1.0 or s_z > 30.0:
            return 1e30
        vc, phi = hmg_curves(rot, vert, v2_n, phi_n, s_r, s_z)
        return split_score(rot, vert, vc, phi, 2)[2]

    best = None
    starts = [(1.5, 10.0), (1.0, 3.0), (3.0, 10.0), (1.0, 20.0), (5.0, 20.0)]
    for start in starts:
        res = minimize(objective, np.log(start), method="Nelder-Mead", options={"maxiter": 700, "xatol": 1e-6, "fatol": 1e-4})
        if best is None or res.fun < best.fun:
            best = res
    s_r, s_z = np.exp(best.x)
    vc, phi = hmg_curves(rot, vert, v2_n, phi_n, s_r, s_z)
    return (s_r, s_z), split_score(rot, vert, vc, phi, 2)


def main():
    rot, vert = parse_tex_tables()
    thin_g = rf.component_grid("thin")
    thick_g = rf.component_grid("thick")
    gas_g = rf.component_grid("gas")
    thin = rf.cached_arrays("component_thin_obs", lambda: rf.component_predictions(rot, vert, thin_g))
    thick = rf.cached_arrays("component_thick_obs", lambda: rf.component_predictions(rot, vert, thick_g))
    gas = rf.cached_arrays("component_gas_obs", lambda: rf.component_predictions(rot, vert, gas_g))

    Rrot = np.array([r["R_kpc"] for r in rot])
    Rv = np.array([r["R_kpc"] for r in vert])
    zv = np.array([r["z_kpc"] for r in vert])
    bR, _ = bulge_accel_components(Rrot, np.zeros_like(Rrot))
    v2_b = np.maximum(Rrot * np.abs(bR), 0.0)
    ph_b = bulge_potential(np.sqrt(Rv * Rv + zv * zv)) - bulge_potential(Rv)

    rows = []
    for gas_scale in (1.0, 1.36, 2.0):
        gas_bulge = (gas_scale * gas[0] + v2_b, gas_scale * gas[1] + ph_b)
        base = (rot, vert, thin, thick, gas_bulge)

        for kind, label, k in (("nfw", "CDM NFW", 4), ("einasto", "CDM Einasto", 5)):
            res, _ = rf.fit_cdm_model(kind, base)
            vc, phi = rf.model_arrays_cdm(rot, vert, thin, thick, gas_bulge, kind, res.x)
            chi_r, chi_z, chi, red = split_score(rot, vert, vc, phi, k)
            rows.append([gas_scale, label, chi_r, chi_z, chi, red, ";".join(f"{x:.8g}" for x in res.x)])

        for kind, label in (("simple", "Simple MOND"), ("standard", "Standard MOND"), ("rar", "RAR MOND")):
            params, stats = fit_mond(kind, rot, vert, thin, thick, gas_bulge)
            chi_r, chi_z, chi, red = stats
            rows.append([gas_scale, label, chi_r, chi_z, chi, red, ";".join(f"{x:.8g}" for x in params)])

        params, stats = fit_hmg(rot, vert, thin, thick, gas_bulge)
        chi_r, chi_z, chi, red = stats
        rows.append([gas_scale, "HMG anisotropic", chi_r, chi_z, chi, red, ";".join(f"{x:.8g}" for x in params)])

    OUT.mkdir(exist_ok=True)
    path = OUT / "gas_refit_sensitivity.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["gas_scale", "model", "chi2_R", "chi2_z", "chi2_total", "chi2_nu", "params"])
        writer.writerows(rows)

    for row in rows:
        print(f"gas={row[0]:.2f} {row[1]:18s} chi2_nu={row[5]:.3f} params={row[6]}")
    print(path)


if __name__ == "__main__":
    main()

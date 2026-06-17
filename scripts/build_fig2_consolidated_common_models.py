"""Fit Fig. 3b models on one common McGaugh+Imig three-dimensional density.

This internal comparison propagates the same Newtonian potential through:
QUMOND simple/standard, STVG with fixed mu and fitted alpha, spherical NFW
and Einasto haloes, and anisotropic HMG with fitted s_R,s_z >= 1.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from build_qumond_calibrated_3d import blend_outer, monopole_boundary, radial_speed, solve_newtonian
from build_qumond_mcgaugh_imig_3d import build_density
from compare_hmg_vertical_eq27_eq37 import hmg_eq27_vertical
from cylindrical_solver import gradients, interp2, make_grid, solve_axisymmetric
from make_fig2_radial_extended import collect_radial_fit_constraints
from reproduce_fig1_fit import halo_v2_phi, hmg_angular_q_from_x, vertical_force_from_phi
from run_comparisons import C_KMS, G, T0_KPC_PER_KMS, parse_tex_tables


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
MU_STVG = 0.0678


def read_table(path: Path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def phi_difference(grid, phi, radius, height):
    return interp2(grid, phi, radius, height) - interp2(grid, phi, radius, np.zeros_like(height))


def point_stvg_speed(radius, mass, alpha, mu):
    radius = np.maximum(np.asarray(radius, dtype=float), 1.0e-8)
    factor = 1.0 + alpha - alpha * np.exp(-mu * radius) * (1.0 + mu * radius)
    return np.sqrt(np.maximum(G * mass * factor / radius, 0.0))


def yukawa_unit_boundary(grid, mass, mu):
    RR, ZZ = np.meshgrid(grid.R, grid.z, indexing="ij")
    rr = np.sqrt(RR * RR + ZZ * ZZ)
    return G * mass * np.exp(-mu * rr) / np.maximum(rr, 1.0e-6)


def epsilon_from_s(v2_n, radius, s):
    v_h = radius / T0_KPC_PER_KMS
    return np.sqrt(2.0 * v2_n / (s**3 * v_h * v_h) + 1.0 / 6.0)


def hmg_radial(v2_n, radius, s_r):
    g_n = np.maximum(v2_n / np.maximum(radius, 1.0e-12), 1.0e-12)
    v_h = radius / T0_KPC_PER_KMS
    eps = epsilon_from_s(v2_n, radius, s_r)
    x = np.sqrt(2.0 * np.maximum(v2_n, 1.0e-12)) / (eps * v_h)
    q = hmg_angular_q_from_x(x)
    extra = 2.0 * C_KMS / T0_KPC_PER_KMS * q
    factor = np.sqrt(1.0 + extra / g_n)
    return np.sqrt(np.maximum(factor * v2_n, 0.0))


def main():
    OUT.mkdir(exist_ok=True)
    grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
    rho, *_ = build_density(grid)
    mass, phi_n = solve_newtonian(grid, rho)
    rot, vert = parse_tex_tables()
    radial_obs, _ = collect_radial_fit_constraints(rot)
    rr, vv, ss = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    rv = np.array([row["R_kpc"] for row in vert])
    zv = np.array([row["z_kpc"] for row in vert])
    phi_obs = np.array([row["Phi_kms2"] for row in vert])
    sig_phi = np.array([row["sigma_Phi_kms2"] for row in vert])
    sig_z = np.array([row["sigma_z_kpc"] for row in vert])
    r_line = read_table(OUT / "fig2_hybrid_baryonic_vn.csv")["R_kpc"]

    v_n_inner = radial_speed(grid, phi_n, np.minimum(r_line, 60.0))
    v_n_outer = np.sqrt(G * mass / np.maximum(r_line, 1.0e-30))
    v_n = blend_outer(r_line, v_n_inner, v_n_outer)
    v2_n = v_n * v_n
    v2_n_vert = np.interp(rv, r_line, v2_n)
    phi_n_vert = phi_difference(grid, phi_n, rv, zv)

    radial = {"R_kpc": r_line, "Newtonian_mcgaugh_3d": v_n}
    vertical = {"R_kpc": rv, "z_kpc": zv}
    qumond_r = read_table(OUT / "qumond_mcgaugh_imig_3d_radial.csv")
    qumond_z = read_table(OUT / "qumond_mcgaugh_imig_3d_vertical.csv")
    radial["QUMOND simple 3D"] = qumond_r["QUMOND_simple"]
    radial["QUMOND standard 3D"] = qumond_r["QUMOND_standard"]
    vertical["QUMOND simple 3D"] = qumond_z["QUMOND_simple"]
    vertical["QUMOND standard 3D"] = qumond_z["QUMOND_standard"]

    def score(vc_line, phi):
        vc = np.interp(rr, r_line, vc_line)
        kz = vertical_force_from_phi(phi, rv, zv)
        sig_eff = np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)
        chi_r = float(np.sum(((vc - vv) / ss) ** 2))
        chi_z = float(np.sum(((phi - phi_obs) / sig_eff) ** 2))
        return chi_r, chi_z, chi_r + chi_z

    # STVG: solve the unit-alpha Yukawa field once because the equation and
    # boundary are linear in alpha. The fitted branch shares the same rho_b.
    phi_y_unit = solve_axisymmetric(
        grid,
        -4.0 * math.pi * G * rho,
        yukawa_unit_boundary(grid, mass, MU_STVG),
        mu=MU_STVG,
    )
    v_y_unit_inner = radial_speed(grid, phi_y_unit, np.minimum(r_line, 60.0))
    # radial_speed loses the sign. Recover the signed radial derivative.
    dphi_y_dR, _ = gradients(grid, phi_y_unit)
    v2_y_inner = np.minimum(r_line, 60.0) * interp2(
        grid, dphi_y_dR, np.minimum(r_line, 60.0), np.zeros_like(r_line)
    )
    phi_y_vert = phi_difference(grid, phi_y_unit, rv, zv)

    def stvg_curve(alpha):
        v2_inner = (1.0 + alpha) * np.interp(np.minimum(r_line, 60.0), r_line, v2_n) + alpha * v2_y_inner
        inner = np.sqrt(np.maximum(v2_inner, 0.0))
        outer = point_stvg_speed(r_line, mass, alpha, MU_STVG)
        vc = blend_outer(r_line, inner, outer)
        phi = (1.0 + alpha) * phi_n_vert + alpha * phi_y_vert
        return vc, phi

    stvg_fit = minimize_scalar(lambda x: score(*stvg_curve(float(x)))[2], bounds=(0.05, 40.0), method="bounded")
    radial["STVG"] , vertical["STVG"] = stvg_curve(float(stvg_fit.x))

    def halo_curve(model, theta):
        v2_h, _ = halo_v2_phi([{"R_kpc": float(x)} for x in r_line], [{"R_kpc": float(rv[0]), "z_kpc": 0.0}], model, theta)
        _, phi_h = halo_v2_phi(rot, vert, model, theta)
        return np.sqrt(np.maximum(v2_n + v2_h, 0.0)), phi_n_vert + phi_h

    nfw_fit = minimize(lambda x: score(*halo_curve("nfw", x))[2], [-0.51, 1.27], method="L-BFGS-B", bounds=[(-3.0, 1.0), (0.0, 2.3)])
    ein_fit = minimize(lambda x: score(*halo_curve("einasto", x))[2], [-0.48, 1.15, 0.41], method="L-BFGS-B", bounds=[(-3.0, 1.0), (0.0, 2.3), (0.05, 1.0)])
    radial["CDM NFW"], vertical["CDM NFW"] = halo_curve("nfw", nfw_fit.x)
    radial["CDM Einasto"], vertical["CDM Einasto"] = halo_curve("einasto", ein_fit.x)

    def hmg_curve(log_s):
        s_r, s_z = np.exp(log_s)
        vc = hmg_radial(v2_n, r_line, s_r)
        phi, _, _ = hmg_eq27_vertical(rv, zv, v2_n_vert, phi_n_vert, s_z)
        return vc, phi

    hmg_fit = minimize(lambda x: score(*hmg_curve(x))[2], np.log([1.2, 2.0]), method="Nelder-Mead", bounds=[(0.0, math.log(300.0)), (0.0, math.log(300.0))], options={"maxiter": 900, "xatol": 1e-7, "fatol": 1e-5})
    radial["HMG anis. s>1"], vertical["HMG anis. s>1"] = hmg_curve(hmg_fit.x)

    # Single-parameter HMG: s_R = s_Z = s (k=1)
    hmg1_fit = minimize_scalar(
        lambda ls: score(*hmg_curve([ls, ls]))[2],
        bounds=(0.0, math.log(300.0)), method="bounded",
        options={"xatol": 1e-7})
    radial["HMG s>1"], vertical["HMG s>1"] = hmg_curve([hmg1_fit.x, hmg1_fit.x])

    params = {
        "QUMOND simple 3D": "fixed McGaugh+Imig rho_b",
        "QUMOND standard 3D": "fixed McGaugh+Imig rho_b",
        "STVG": f"alpha={float(stvg_fit.x):.8g};mu_fixed={MU_STVG:.8g}",
        "CDM NFW": f"logrho={nfw_fit.x[0]:.8g};logrs={nfw_fit.x[1]:.8g}",
        "CDM Einasto": f"logrho={ein_fit.x[0]:.8g};logrs={ein_fit.x[1]:.8g};alpha={ein_fit.x[2]:.8g}",
        "HMG anis. s>1": f"s_R={math.exp(hmg_fit.x[0]):.8g};s_z={math.exp(hmg_fit.x[1]):.8g}",
        "HMG s>1": f"s={math.exp(hmg1_fit.x):.8g}",
    }
    kmap = {"QUMOND simple 3D": 0, "QUMOND standard 3D": 0, "STVG": 1, "CDM NFW": 2, "CDM Einasto": 3, "HMG anis. s>1": 2, "HMG s>1": 1}
    models = list(params)
    with (OUT / "fig2_consolidated_common_mcgaugh_imig_radial.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(radial) + "\n")
        for row in zip(*radial.values()):
            f.write(",".join(f"{float(x):.8g}" for x in row) + "\n")
    with (OUT / "fig2_consolidated_common_mcgaugh_imig_vertical.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(vertical) + "\n")
        for row in zip(*vertical.values()):
            f.write(",".join(f"{float(x):.8g}" for x in row) + "\n")
    with (OUT / "fig2_consolidated_common_mcgaugh_imig_summary.csv").open("w", encoding="utf-8") as f:
        f.write("model,k,N_primary,chi2_radial,chi2_vertical,chi2_total,chi2_nu,parameters\n")
        for model in models:
            chi_r, chi_z, total = score(radial[model], vertical[model])
            k = kmap[model]
            f.write(f"{model},{k},{len(rr)+len(phi_obs)},{chi_r:.8g},{chi_z:.8g},{total:.8g},{total/max(len(rr)+len(phi_obs)-k,1):.8g},{params[model]}\n")
            print(f"{model}: chi2_r={chi_r:.4g} chi2_z={chi_z:.4g} chi2_nu={total/max(len(rr)+len(phi_obs)-k,1):.4g} {params[model]}")
    with (OUT / "fig2_consolidated_common_mcgaugh_imig_metadata.csv").open("w", encoding="utf-8") as f:
        f.write("quantity,value\n")
        f.write(f"baryonic_mass_Msun,{mass:.8g}\n")
        f.write("rho_b,McGaugh_surface_densities_plus_Imig_stellar_vertical_closure\n")
        f.write("fit_vector,152_radial_plus_44_vertical_model_independent_points\n")


if __name__ == "__main__":
    main()


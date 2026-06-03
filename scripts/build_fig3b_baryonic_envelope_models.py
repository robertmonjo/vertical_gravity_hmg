"""Propagate a first statistical baryonic band through the Fig. 3b models.

The McGaugh+Imig density is scaled coherently using the McGaugh (2018)
stellar-mass uncertainty, M*=6.16 +/- 0.31e10 Msun.  This is deliberately a
normalisation-only 68% statistical audit.  Alternative baryonic
reconstructions remain a separate systematic envelope.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from build_fig3b_common_mcgaugh_imig_models import (
    MU_STVG,
    epsilon_from_s,
    hmg_radial,
    phi_difference,
    point_stvg_speed,
    read_table,
    yukawa_unit_boundary,
)
from build_qumond_calibrated_3d import blend_outer, radial_speed, solve_newtonian
from build_qumond_mcgaugh_imig_3d import build_density
from build_qumond_regularized_3d import solve_qumond
from compare_hmg_vertical_eq27_eq37 import hmg_eq27_vertical
from cylindrical_solver import gradients, interp2, make_grid, solve_axisymmetric
from make_fig2_radial_extended import collect_radial_fit_constraints
from reproduce_fig1_fit import halo_v2_phi, vertical_force_from_phi
from run_comparisons import A0_KMS2_PER_KPC, G, nu_mond, parse_tex_tables


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
SCENARIOS = ("p16", "p50", "p84")
MODELS = (
    "QUMOND simple 3D",
    "QUMOND standard 3D",
    "STVG",
    "CDM NFW",
    "CDM Einasto",
    "HMG anis. s>1",
)
KMAP = {
    "QUMOND simple 3D": 0,
    "QUMOND standard 3D": 0,
    "STVG": 1,
    "CDM NFW": 2,
    "CDM Einasto": 3,
    "HMG anis. s>1": 2,
}


def safe_name(label: str) -> str:
    return (
        label.replace(" ", "_")
        .replace(".", "")
        .replace(">", "gt")
        .replace("<", "lt")
    )


def monte_carlo_scales():
    rng = np.random.default_rng(20260601)
    draws = rng.normal(loc=1.0, scale=0.31 / 6.16, size=200_000)
    targets = np.quantile(draws, [0.16, 0.50, 0.84])
    selected = {}
    for label, target in zip(SCENARIOS, targets):
        selected[label] = float(draws[np.argmin(np.abs(draws - target))])
    return draws, selected


def write_table(path: Path, table: dict[str, np.ndarray]):
    with path.open("w", encoding="utf-8") as handle:
        handle.write(",".join(table) + "\n")
        for row in zip(*table.values()):
            handle.write(",".join(f"{float(value):.8g}" for value in row) + "\n")


def fit_scenario(
    scenario,
    scale,
    grid,
    rho_base,
    r_line,
    rr,
    vv,
    ss,
    rot,
    vert,
    rv,
    zv,
    phi_obs,
    sig_phi,
    sig_z,
    radial_vn=None,
    hmg_radial_vn=None,
):
    rho = scale * rho_base
    mass, phi_n = solve_newtonian(grid, rho)
    v_n_inner = radial_speed(grid, phi_n, np.minimum(r_line, 60.0))
    v_n_outer = np.sqrt(G * mass / np.maximum(r_line, 1.0e-30))
    v_n = blend_outer(r_line, v_n_inner, v_n_outer)
    v2_n = v_n * v_n
    radial_base_v = v_n if radial_vn is None else np.asarray(radial_vn, dtype=float)
    radial_base_v2 = radial_base_v * radial_base_v
    v2_n_vert = np.interp(rv, r_line, v2_n)
    phi_n_vert = phi_difference(grid, phi_n, rv, zv)

    radial = {"R_kpc": r_line, "Newtonian_mcgaugh_imig": v_n}
    vertical = {"R_kpc": rv, "z_kpc": zv, "Baryonic_3D": phi_n_vert}

    def score(vc_line, phi):
        vc = np.interp(rr, r_line, vc_line)
        kz = vertical_force_from_phi(phi, rv, zv)
        sig_eff = np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)
        chi_r = float(np.sum(((vc - vv) / ss) ** 2))
        chi_z = float(np.sum(((phi - phi_obs) / sig_eff) ** 2))
        return chi_r, chi_z, chi_r + chi_z

    for kind, model in (("simple", "QUMOND simple 3D"), ("standard", "QUMOND standard 3D")):
        vc_3d, vertical[model] = solve_qumond(grid, rho, mass, phi_n, kind, r_line, rv, zv)
        if radial_vn is None:
            radial[model] = vc_3d
        else:
            g_base = radial_base_v2 / np.maximum(r_line, 1.0e-12)
            radial[model] = np.sqrt(np.maximum(nu_mond(g_base / A0_KMS2_PER_KPC, kind) * radial_base_v2, 0.0))

    phi_y_unit = solve_axisymmetric(
        grid,
        -4.0 * math.pi * G * rho,
        yukawa_unit_boundary(grid, mass, MU_STVG),
        mu=MU_STVG,
    )
    dphi_y_dR, _ = gradients(grid, phi_y_unit)
    v2_y_inner = np.minimum(r_line, 60.0) * interp2(
        grid, dphi_y_dR, np.minimum(r_line, 60.0), np.zeros_like(r_line)
    )
    phi_y_vert = phi_difference(grid, phi_y_unit, rv, zv)

    def stvg_curve(alpha):
        base_inner = np.interp(np.minimum(r_line, 60.0), r_line, radial_base_v2)
        v2_inner = (1.0 + alpha) * base_inner + alpha * v2_y_inner
        inner = np.sqrt(np.maximum(v2_inner, 0.0))
        outer = point_stvg_speed(r_line, mass, alpha, MU_STVG)
        return blend_outer(r_line, inner, outer), (1.0 + alpha) * phi_n_vert + alpha * phi_y_vert

    stvg_fit = minimize_scalar(lambda x: score(*stvg_curve(float(x)))[2], bounds=(0.05, 40.0), method="bounded")
    radial["STVG"], vertical["STVG"] = stvg_curve(float(stvg_fit.x))

    def halo_curve(model, theta):
        v2_h, _ = halo_v2_phi(
            [{"R_kpc": float(x)} for x in r_line],
            [{"R_kpc": float(rv[0]), "z_kpc": 0.0}],
            model,
            theta,
        )
        _, phi_h = halo_v2_phi(rot, vert, model, theta)
        return np.sqrt(np.maximum(radial_base_v2 + v2_h, 0.0)), phi_n_vert + phi_h

    nfw_fit = minimize(
        lambda x: score(*halo_curve("nfw", x))[2],
        [-0.51, 1.27],
        method="L-BFGS-B",
        bounds=[(-3.0, 1.0), (0.0, 2.3)],
    )
    ein_fit = minimize(
        lambda x: score(*halo_curve("einasto", x))[2],
        [-0.48, 1.15, 0.41],
        method="L-BFGS-B",
        bounds=[(-3.0, 1.0), (0.0, 2.3), (0.05, 1.0)],
    )
    radial["CDM NFW"], vertical["CDM NFW"] = halo_curve("nfw", nfw_fit.x)
    radial["CDM Einasto"], vertical["CDM Einasto"] = halo_curve("einasto", ein_fit.x)

    hmg_radial_v2 = radial_base_v2 if hmg_radial_vn is None else np.asarray(hmg_radial_vn, dtype=float) ** 2

    def hmg_curve(log_s):
        s_r, s_z = np.exp(log_s)
        vc = hmg_radial(hmg_radial_v2, r_line, s_r)
        phi, _, _ = hmg_eq27_vertical(rv, zv, v2_n_vert, phi_n_vert, s_z)
        return vc, phi

    hmg_fit = minimize(
        lambda x: score(*hmg_curve(x))[2],
        np.log([2.4, 2.5]),
        method="Nelder-Mead",
        bounds=[(0.0, math.log(300.0)), (0.0, math.log(300.0))],
        options={"maxiter": 900, "xatol": 1e-7, "fatol": 1e-5},
    )
    radial["HMG anis. s>1"], vertical["HMG anis. s>1"] = hmg_curve(hmg_fit.x)

    params = {
        "QUMOND simple 3D": "fixed",
        "QUMOND standard 3D": "fixed",
        "STVG": f"alpha={float(stvg_fit.x):.8g};mu_fixed={MU_STVG:.8g}",
        "CDM NFW": f"logrho={nfw_fit.x[0]:.8g};logrs={nfw_fit.x[1]:.8g}",
        "CDM Einasto": f"logrho={ein_fit.x[0]:.8g};logrs={ein_fit.x[1]:.8g};alpha={ein_fit.x[2]:.8g}",
        "HMG anis. s>1": f"s_R={math.exp(hmg_fit.x[0]):.8g};s_z={math.exp(hmg_fit.x[1]):.8g}",
    }
    rows = []
    for model in MODELS:
        chi_r, chi_z, total = score(radial[model], vertical[model])
        k = KMAP[model]
        chi_nu = total / max(len(rr) + len(phi_obs) - k, 1)
        rows.append((scenario, scale, mass, model, k, len(rr) + len(phi_obs), chi_r, chi_z, total, chi_nu, params[model]))
        print(f"{scenario} {model}: chi2_nu={chi_nu:.4g} {params[model]}")
    return radial, vertical, rows


def main():
    OUT.mkdir(exist_ok=True)
    _draws, scales = monte_carlo_scales()
    grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
    rho_base, *_ = build_density(grid)
    rot, vert = parse_tex_tables()
    radial_obs, _ = collect_radial_fit_constraints(rot)
    rr, vv, ss = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    rv = np.array([row["R_kpc"] for row in vert])
    zv = np.array([row["z_kpc"] for row in vert])
    phi_obs = np.array([row["Phi_kms2"] for row in vert])
    sig_phi = np.array([row["sigma_Phi_kms2"] for row in vert])
    sig_z = np.array([row["sigma_z_kpc"] for row in vert])
    r_line = read_table(OUT / "fig2_hybrid_baryonic_vn.csv")["R_kpc"]

    all_rows = []
    for scenario in SCENARIOS:
        radial, vertical, rows = fit_scenario(
            scenario, scales[scenario], grid, rho_base, r_line, rr, vv, ss,
            rot, vert, rv, zv, phi_obs, sig_phi, sig_z
        )
        write_table(OUT / f"fig3b_baryonic_envelope_{scenario}_radial.csv", radial)
        write_table(OUT / f"fig3b_baryonic_envelope_{scenario}_vertical.csv", vertical)
        all_rows.extend(rows)

    with (OUT / "fig3b_baryonic_envelope_summary.csv").open("w", encoding="utf-8") as handle:
        handle.write("scenario,rho_scale,baryonic_mass_Msun,model,k,N_primary,chi2_radial,chi2_vertical,chi2_total,chi2_nu,parameters\n")
        for row in all_rows:
            handle.write(",".join(str(value) for value in row) + "\n")
    with (OUT / "fig3b_baryonic_envelope_metadata.csv").open("w", encoding="utf-8") as handle:
        handle.write("quantity,value\n")
        handle.write("statistical_source,McGaugh2018_Mstar_6.16_plusminus_0.31e10_Msun\n")
        handle.write("statistical_scope,coherent_normalisation_only_initial_audit\n")
        handle.write("mc_draws,200000\n")
        handle.write("mc_seed,20260601\n")
        for scenario in SCENARIOS:
            handle.write(f"rho_scale_{scenario},{scales[scenario]:.10g}\n")
        handle.write("systematic_envelope,separate_Wang_Lian_Imig_branches_not_included_in_68percent_band\n")


if __name__ == "__main__":
    main()

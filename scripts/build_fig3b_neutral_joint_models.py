"""Fit Fig. 3b models on a neutral joint Lian+Imig baryonic surrogate.

Lian et al. (2025) publish both a local stellar surface density and a total
stellar mass, but their machine-readable radial mass profile is not public.
This internal audit preserves the Lian (2022) radial geometry at the solar
radius and applies a one-parameter smooth inner correction so each coherent
realization matches both Lian (2025) constraints.  Population-resolved Imig
et al. (2025) profiles provide the vertical conditional shape.

This is a documented neutral surrogate, not a reconstruction of an
author-supplied Lian (2025) radial table.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from audit_baryonic_3d_branches import (
    lian_wang_stellar_surface_density,
    radial_reweight,
)
from build_fig3b_baryonic_envelope_models import fit_scenario, read_table, write_table
from build_qumond_imig2025_3d import imig_stellar_density
from cylindrical_solver import make_grid
from make_fig2_radial_extended import collect_radial_fit_constraints
from run_comparisons import R_SUN, bulge_density, gas_density, parse_tex_tables


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
SCENARIOS = ("p16", "p50", "p84")
SIGMA_STAR_SUN = 31.563
SIGMA_STAR_SUN_ERR = math.sqrt(2.813**2 + 0.024**2)
MSTAR = 2.607e10
MSTAR_ERR = math.sqrt(0.353**2 + 0.085**2) * 1.0e10


def monte_carlo_latent():
    """Use one latent systematic coordinate for an interpretable first audit."""
    rng = np.random.default_rng(20260601)
    draws = rng.normal(size=200_000)
    targets = np.quantile(draws, [0.16, 0.50, 0.84])
    selected = {}
    for label, target in zip(SCENARIOS, targets):
        selected[label] = float(draws[np.argmin(np.abs(draws - target))])
    return draws, selected


def inner_modifier(radius, beta):
    x = np.clip((R_SUN - np.asarray(radius, dtype=float)) / R_SUN, 0.0, None)
    return np.exp(beta * x * x)


def target_surface_density(grid, sigma_sun_pc2, mstar):
    base = lian_wang_stellar_surface_density(grid.R)
    base *= sigma_sun_pc2 * 1.0e6 / float(lian_wang_stellar_surface_density(np.array([R_SUN]))[0])

    def mass_residual(beta):
        sigma = base * inner_modifier(grid.R, beta)
        mass = float(np.sum(2.0 * math.pi * grid.R * sigma * grid.dR))
        return mass - mstar

    beta = float(brentq(mass_residual, -10.0, 10.0))
    return base * inner_modifier(grid.R, beta), beta


def build_density(grid, sigma_sun_pc2, mstar):
    RR, ZZ = np.meshgrid(grid.R, grid.z, indexing="ij")
    stellar_shape, _stellar_mass, populations = imig_stellar_density(grid, tapered=False)
    sigma_target, beta = target_surface_density(grid, sigma_sun_pc2, mstar)
    stellar, _weights, _source_sigma, _target_sigma = radial_reweight(grid, stellar_shape, sigma_target)
    gas = gas_density(RR, ZZ, True) + gas_density(RR, ZZ, False)
    bulge = bulge_density(RR, ZZ)
    return stellar + gas + bulge, beta, populations


def main():
    OUT.mkdir(exist_ok=True)
    _draws, latent = monte_carlo_latent()
    grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
    rot, vert = parse_tex_tables()
    radial_obs, _ = collect_radial_fit_constraints(rot)
    rr, vv, ss = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    rv = np.array([row["R_kpc"] for row in vert])
    zv = np.array([row["z_kpc"] for row in vert])
    phi_obs = np.array([row["Phi_kms2"] for row in vert])
    sig_phi = np.array([row["sigma_Phi_kms2"] for row in vert])
    sig_z = np.array([row["sigma_z_kpc"] for row in vert])
    r_line = read_table(OUT / "fig2_hybrid_baryonic_vn.csv")["R_kpc"]

    scenario_metadata = []
    all_rows = []
    for scenario in SCENARIOS:
        u = latent[scenario]
        sigma_sun = SIGMA_STAR_SUN + u * SIGMA_STAR_SUN_ERR
        mstar = MSTAR + u * MSTAR_ERR
        rho, beta, populations = build_density(grid, sigma_sun, mstar)
        radial, vertical, rows = fit_scenario(
            scenario, 1.0, grid, rho, r_line, rr, vv, ss,
            rot, vert, rv, zv, phi_obs, sig_phi, sig_z
        )
        radial["Newtonian_neutral_joint"] = radial.pop("Newtonian_mcgaugh_imig")
        write_table(OUT / f"fig3b_neutral_joint_{scenario}_radial.csv", radial)
        write_table(OUT / f"fig3b_neutral_joint_{scenario}_vertical.csv", vertical)
        all_rows.extend(rows)
        scenario_metadata.append((scenario, u, sigma_sun, mstar, beta, populations))

    with (OUT / "fig3b_neutral_joint_summary.csv").open("w", encoding="utf-8") as handle:
        handle.write("scenario,rho_scale,baryonic_mass_Msun,model,k,N_primary,chi2_radial,chi2_vertical,chi2_total,chi2_nu,parameters\n")
        for row in all_rows:
            handle.write(",".join(str(value) for value in row) + "\n")
    with (OUT / "fig3b_neutral_joint_metadata.csv").open("w", encoding="utf-8") as handle:
        handle.write("quantity,value\n")
        handle.write("scope,neutral_joint_Lian2025_constraints_plus_Imig2025_vertical_shapes\n")
        handle.write("status,documented_surrogate_not_author_supplied_Lian2025_radial_table\n")
        handle.write(f"Sigma_star_sun_central_Msun_pc2,{SIGMA_STAR_SUN:.8g}\n")
        handle.write(f"Sigma_star_sun_sigma_Msun_pc2,{SIGMA_STAR_SUN_ERR:.8g}\n")
        handle.write(f"Mstar_central_Msun,{MSTAR:.8g}\n")
        handle.write(f"Mstar_sigma_Msun,{MSTAR_ERR:.8g}\n")
        handle.write("correlation_assumption,one_shared_latent_systematic_coordinate\n")
        handle.write("mc_draws,200000\n")
        handle.write("mc_seed,20260601\n")
        handle.write("fixed_components,McMillan_gas_plus_Wang2026_gaussian_bulge\n")
        handle.write("external_systematic,McGaugh2018_RAR_conditioned_branch_not_in_neutral_likelihood\n")
        for scenario, u, sigma_sun, mstar, beta, populations in scenario_metadata:
            handle.write(f"{scenario}_latent_u,{u:.10g}\n")
            handle.write(f"{scenario}_Sigma_star_sun_Msun_pc2,{sigma_sun:.10g}\n")
            handle.write(f"{scenario}_Mstar_Msun,{mstar:.10g}\n")
            handle.write(f"{scenario}_inner_beta,{beta:.10g}\n")
            handle.write(f"{scenario}_Imig_population_count,{populations}\n")


if __name__ == "__main__":
    main()

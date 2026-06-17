"""Fit every Fig. 3b gravity family on the literal low Wang/Lian 3D density.

Unlike the historical radial hybrid diagnostic, this branch is one
self-consistent rho_b(R,z): Lian/Wang stellar discs, McMillan gas discs, and
the Wang Gaussian bulge used by the common control pipeline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from build_fig2_consolidated_baryonic_models import fit_scenario, read_table, write_table
from build_qumond_calibrated_3d import wang2026_baryon_density
from cylindrical_solver import make_grid
from make_fig2_radial_extended import collect_radial_fit_constraints
from run_comparisons import parse_tex_tables


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "outputs"
    grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
    RR, ZZ = np.meshgrid(grid.R, grid.z, indexing="ij")
    rho = wang2026_baryon_density(RR, ZZ)
    rot, vert = parse_tex_tables()
    radial_obs, _ = collect_radial_fit_constraints(rot)
    rr, vv, ss = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    rv = np.array([row["R_kpc"] for row in vert])
    zv = np.array([row["z_kpc"] for row in vert])
    phi_obs = np.array([row["Phi_kms2"] for row in vert])
    sig_phi = np.array([row["sigma_Phi_kms2"] for row in vert])
    sig_z = np.array([row["sigma_z_kpc"] for row in vert])
    r_line = read_table(out / "fig2_hybrid_baryonic_vn.csv")["R_kpc"]

    radial, vertical, rows = fit_scenario(
        "wang_lian_low", 1.0, grid, rho, r_line, rr, vv, ss,
        rot, vert, rv, zv, phi_obs, sig_phi, sig_z
    )
    radial["Newtonian_wang_lian_low"] = radial.pop("Newtonian_mcgaugh_imig")
    write_table(out / "fig2_consolidated_wang_lian_low_radial.csv", radial)
    write_table(out / "fig2_consolidated_wang_lian_low_vertical.csv", vertical)
    with (out / "fig2_consolidated_wang_lian_low_summary.csv").open("w", encoding="utf-8") as handle:
        handle.write("scenario,rho_scale,baryonic_mass_Msun,model,k,N_primary,chi2_radial,chi2_vertical,chi2_total,chi2_nu,parameters\n")
        for row in rows:
            handle.write(",".join(str(value) for value in row) + "\n")
    with (out / "fig2_consolidated_wang_lian_low_metadata.csv").open("w", encoding="utf-8") as handle:
        handle.write("quantity,value\n")
        handle.write("scope,self_consistent_literal_Wang_Lian_low_3D_branch\n")
        handle.write("components,Lian_Wang_stellar_discs_plus_McMillan_gas_plus_Wang_gaussian_bulge\n")
        handle.write("historical_radial_hybrid,visual_diagnostic_only_not_passed_to_gravity_solver\n")
        handle.write(f"baryonic_mass_Msun,{rows[0][2]:.10g}\n")


if __name__ == "__main__":
    main()

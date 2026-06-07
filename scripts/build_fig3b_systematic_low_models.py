"""Fit every Fig. 3b gravity family on the regularized low baryonic branch.

The low branch preserves population-resolved Imig vertical shapes and
calibrates a smooth positive radial stellar-density weight against the
historical McGaugh--L22 hybrid radial diagnostic.  It is an explicitly
favourable baryonic-model sensitivity branch, not a 16th percentile draw.
"""

from __future__ import annotations

import numpy as np

from build_fig3b_baryonic_envelope_models import fit_scenario, read_table, write_table
from build_qumond_calibrated_3d import radial_speed, solve_newtonian
from build_qumond_imig2025_3d import FIT_R, calibrate_surface_density, imig_stellar_density
from scipy.interpolate import PchipInterpolator
from cylindrical_solver import make_grid
from make_fig2_radial_extended import collect_radial_fit_constraints
from run_comparisons import bulge_density, gas_density, parse_tex_tables


def main():
    from pathlib import Path

    root = Path(__file__).resolve().parent
    out = root / "outputs"
    target = read_table(out / "fig2_hybrid_baryonic_vn.csv")
    r_line, target_v = target["R_kpc"], target["vN_kms"]
    grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
    RR, ZZ = np.meshgrid(grid.R, grid.z, indexing="ij")
    stellar, _stellar_mass, populations = imig_stellar_density(grid, tapered=False)
    fixed = gas_density(RR, ZZ, True) + gas_density(RR, ZZ, False) + bulge_density(RR, ZZ)
    weights, rho = calibrate_surface_density(
        grid, stellar, fixed, r_line, target_v
    )
    mass, phi_n = solve_newtonian(grid, rho)
    target_fit = PchipInterpolator(r_line, target_v, extrapolate=True)(FIT_R)
    current_fit = radial_speed(grid, phi_n, FIT_R)
    rms = float(np.sqrt(np.mean((current_fit - target_fit) ** 2)))

    rot, vert = parse_tex_tables()
    radial_obs, _ = collect_radial_fit_constraints(rot)
    rr, vv, ss = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    rv = np.array([row["R_kpc"] for row in vert])
    zv = np.array([row["z_kpc"] for row in vert])
    phi_obs = np.array([row["Phi_kms2"] for row in vert])
    sig_phi = np.array([row["sigma_Phi_kms2"] for row in vert])
    sig_z = np.array([row["sigma_z_kpc"] for row in vert])
    radial, vertical, rows = fit_scenario(
        "systematic_low", 1.0, grid, rho, r_line, rr, vv, ss,
        rot, vert, rv, zv, phi_obs, sig_phi, sig_z
    )
    radial["Newtonian_systematic_low"] = radial.pop("Newtonian_mcgaugh_imig")
    write_table(out / "fig3b_systematic_low_radial.csv", radial)
    write_table(out / "fig3b_systematic_low_vertical.csv", vertical)
    with (out / "fig3b_systematic_low_summary.csv").open("w", encoding="utf-8") as handle:
        handle.write("scenario,rho_scale,baryonic_mass_Msun,model,k,N_primary,chi2_radial,chi2_vertical,chi2_total,chi2_nu,parameters\n")
        for row in rows:
            handle.write(",".join(str(value) for value in row) + "\n")
    with (out / "fig3b_systematic_low_metadata.csv").open("w", encoding="utf-8") as handle:
        handle.write("quantity,value\n")
        handle.write("scope,favourable_systematic_low_not_statistical_p16\n")
        handle.write("stellar_vertical_shapes,Imig2025_population_resolved\n")
        handle.write("radial_target,historical_McGaugh_L22_hybrid_diagnostic\n")
        handle.write(f"baryonic_mass_Msun,{mass:.10g}\n")
        handle.write(f"rms_vN_1_60_kms,{rms:.10g}\n")
        handle.write(f"Imig_population_count,{populations}\n")
        handle.write(f"minimum_radial_weight,{weights.min():.10g}\n")
        handle.write(f"maximum_radial_weight,{weights.max():.10g}\n")
    with (out / "fig3b_systematic_low_residuals.csv").open("w", encoding="utf-8") as handle:
        handle.write("R_kpc,target_vN_kms,reconstructed_vN_kms,residual_kms\n")
        for radius, wanted, actual in zip(FIT_R, target_fit, current_fit):
            handle.write(f"{radius:.8g},{wanted:.8g},{actual:.8g},{actual-wanted:.8g}\n")


if __name__ == "__main__":
    main()

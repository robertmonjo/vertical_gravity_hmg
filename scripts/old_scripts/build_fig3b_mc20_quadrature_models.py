"""Refit Fig. 3b models over the radial-quadrature baryonic family.

This script uses the displayed quadrature baryonic envelope as a set of radial
targets, reconstructs a regularised three-dimensional density for each target,
and refits all gravity models for every draw.  It is intentionally separate
from the older normalisation-only and McGaugh/Imig-only diagnostics.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from build_fig3b_baryonic_envelope_models import fit_scenario, read_table, write_table
from build_fig3b_mc20_radialcal_mcgaugh_hybrid import (
    CSV_COLUMN,
    MODELS,
    calibrate_imig_density,
    params_to_dict,
    write_percentiles,
    append_baryon_minmax,
)
from cylindrical_solver import make_grid
from make_fig2_radial_extended import collect_radial_fit_constraints
from run_comparisons import parse_tex_tables


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
N_DRAWS = 20


def main():
    OUT.mkdir(exist_ok=True)
    grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
    envelope = read_table(OUT / "fig3b_mc20_true3d_baryonic_mass_envelope.csv")
    r_line = envelope["R_kpc"]
    low = envelope["Baryonic_quadrature_low_kms"]
    high = envelope["Baryonic_quadrature_high_kms"]
    center = 0.5 * (low + high)

    rot, vert = parse_tex_tables()
    radial_obs, _ = collect_radial_fit_constraints(rot)
    rr, vv, ss = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    rv = np.array([row["R_kpc"] for row in vert])
    zv = np.array([row["z_kpc"] for row in vert])
    phi_obs = np.array([row["Phi_kms2"] for row in vert])
    sig_phi = np.array([row["sigma_Phi_kms2"] for row in vert])
    sig_z = np.array([row["sigma_z_kpc"] for row in vert])

    all_rows = []
    draw_rows = []
    radial_draws = {model: [] for model in MODELS}
    vertical_draws = {model: [] for model in MODELS}
    bary_draws = []
    q_values = np.linspace(0.0, 1.0, N_DRAWS)
    for draw_id, q in enumerate(q_values, start=1):
        target_v = (1.0 - q) * low + q * high
        rho, mass, weights, rms = calibrate_imig_density(grid, r_line, target_v)
        scenario = f"quadrature_{draw_id:02d}"
        radial, vertical, rows = fit_scenario(
            scenario,
            1.0,
            grid,
            rho,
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
        )
        radial["Baryonic_3D"] = radial.pop("Newtonian_mcgaugh_imig")
        write_table(OUT / f"fig3b_mc20_quadrature_{scenario}_radial.csv", radial)
        write_table(OUT / f"fig3b_mc20_quadrature_{scenario}_vertical.csv", vertical)
        bary_draws.append(radial["Baryonic_3D"])
        for model in MODELS:
            radial_draws[model].append(radial[model])
            vertical_draws[model].append(vertical[model])
        all_rows.extend(rows)
        draw_rows.append(
            (
                draw_id,
                q,
                mass,
                rms,
                float(weights.min()),
                float(weights.max()),
                float(np.sqrt(np.mean((radial["Baryonic_3D"] - target_v) ** 2))),
            )
        )

    radial_draws = {key: np.asarray(value) for key, value in radial_draws.items()}
    vertical_draws = {key: np.asarray(value) for key, value in vertical_draws.items()}
    bary_draws = np.asarray(bary_draws)
    radial_values = {"Baryonic baseline": bary_draws}
    radial_values.update(radial_draws)
    radial_path = OUT / "fig3b_mc20_quadrature_radial_percentiles.csv"
    write_percentiles(radial_path, {"R_kpc": r_line}, radial_values)
    append_baryon_minmax(radial_path, bary_draws)
    write_percentiles(
        OUT / "fig3b_mc20_quadrature_vertical_percentiles.csv",
        {"R_kpc": rv, "z_kpc": zv},
        vertical_draws,
    )

    with (OUT / "fig3b_mc20_quadrature_summary.csv").open("w", encoding="utf-8") as handle:
        handle.write("scenario,rho_scale,baryonic_mass_Msun,model,k,N_primary,chi2_radial,chi2_vertical,chi2_total,chi2_nu,parameters\n")
        for row in all_rows:
            handle.write(",".join(str(value) for value in row) + "\n")

    stats = {}
    params = {model: {} for model in MODELS}
    for row in all_rows:
        model = row[3]
        stats.setdefault(model, []).append(float(row[9]))
        for key, value in params_to_dict(row[10]).items():
            params[model].setdefault(key, []).append(value)
    with (OUT / "fig3b_mc20_quadrature_stats_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "quantity", "p16", "p50", "p84", "p95"])
        for model in MODELS:
            writer.writerow([model, "chi2_nu", *[f"{x:.9g}" for x in np.percentile(stats[model], [16, 50, 84, 95])]])
            for key, values in sorted(params[model].items()):
                writer.writerow([model, key, *[f"{x:.9g}" for x in np.percentile(values, [16, 50, 84, 95])]])

    with (OUT / "fig3b_mc20_quadrature_draws.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "draw_id",
            "q_envelope",
            "baryonic_mass_Msun",
            "rms_vN_fit_kms",
            "min_stellar_weight",
            "max_stellar_weight",
            "rms_vN_target_full_grid_kms",
        ])
        writer.writerows(draw_rows)

    with (OUT / "fig3b_mc20_quadrature_metadata.csv").open("w", encoding="utf-8") as handle:
        handle.write("quantity,value\n")
        handle.write(f"draws,{N_DRAWS}\n")
        handle.write("draw_distribution,equally_spaced_between_quadrature_low_and_high\n")
        handle.write("method,radial_quadrature_target_regularised_3D_density_solve_and_model_refit_per_draw\n")
        handle.write("source_envelope,fig3b_mc20_true3d_baryonic_mass_envelope.csv\n")
        handle.write("stellar_vertical_closure,Imig2025_population_resolved_tapered_shape\n")
        handle.write("fit_vector,152_radial_plus_44_vertical_model_independent_points\n")
        handle.write(f"center_target_rms_width_kms,{float(np.sqrt(np.mean((high-low)**2))):.8g}\n")


if __name__ == "__main__":
    main()

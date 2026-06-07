"""Internal MC50 audit with equal weights for two baryonic model families.

The ensemble contains 25 McGaugh-informed 3D targets and 25 targets centred
on the lower Wang/L22 outer-continuation branch.  Within each family, smooth
antithetic Gaussian-process perturbations vary with log radius.  This avoids
assigning prior weight according to the number of numerical variants that
happen to exist for either literature branch.

This is an internal diagnostic.  It does not replace the publication MC32
products unless it is explicitly promoted after review.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from build_fig3b_baryonic_envelope_models import fit_scenario, read_table, write_table
from build_fig3b_mc20_radialcal_mcgaugh_hybrid import (
    CSV_COLUMN,
    MODELS,
    calibrate_imig_density,
    params_to_dict,
)
from cylindrical_solver import make_grid
from make_fig2_radial_extended import collect_radial_fit_constraints
from run_comparisons import parse_tex_tables


OUT = ROOT / "outputs"
PREFIX = "internal_mc50_stratified"
SEED = 20260605
N_PER_FAMILY = 25
KNOT_R = np.array(
    [1.0, 1.6, 2.5, 4.0, 6.5, 10.0, 16.0, 25.0, 40.0, 65.0, 100.0, 160.0, 250.0, 400.0]
)
LOGR_CORRELATION_LENGTH = 0.72
WITHIN_FAMILY_FRACTION = 0.30
WITHIN_FAMILY_FLOOR_KMS = 0.35


def safe_column(name):
    return CSV_COLUMN.get(name, name)


def correlated_standard_normal(rng):
    logr = np.log(KNOT_R)
    dist = logr[:, None] - logr[None, :]
    cov = np.exp(-0.5 * (dist / LOGR_CORRELATION_LENGTH) ** 2)
    cov += 1.0e-8 * np.eye(len(KNOT_R))
    return rng.multivariate_normal(np.zeros(len(KNOT_R)), cov)


def antithetic_family_draws(r_line, center, sigma, rng):
    """Return 25 smooth targets: centre plus 12 antithetic GP pairs."""
    line_logr = np.log(r_line)
    knot_logr = np.log(KNOT_R)
    draws = [center.copy()]
    for _ in range((N_PER_FAMILY - 1) // 2):
        z_knots = correlated_standard_normal(rng)
        z_line = PchipInterpolator(knot_logr, z_knots, extrapolate=True)(line_logr)
        z_line = np.clip(z_line, -2.5, 2.5)
        draws.append(center + sigma * z_line)
        draws.append(center - sigma * z_line)
    return draws


def generate_targets():
    current = read_table(OUT / "fig3b_mc32_stochastic_target_percentiles.csv")
    r_line = current["R_kpc"]
    p16 = current["Baryonic_target_p16"]
    p84 = current["Baryonic_target_p84"]
    absolute = read_table(OUT / "fig3b_mc20_true3d_baryonic_mass_envelope.csv")
    absolute_low = np.interp(
        r_line, absolute["R_kpc"], absolute["Baryonic_quadrature_low_kms"]
    )
    absolute_high = np.interp(
        r_line, absolute["R_kpc"], absolute["Baryonic_quadrature_high_kms"]
    )

    mcgaugh_3d = read_table(OUT / "fig3b_common_mcgaugh_imig_radial.csv")
    mcgaugh_center = np.interp(
        r_line, mcgaugh_3d["R_kpc"], mcgaugh_3d["Newtonian_mcgaugh_3d"]
    )
    wang_outer = read_table(OUT / "fig2_hybrid_baryonic_vn.csv")
    wang_center = np.interp(r_line, wang_outer["R_kpc"], wang_outer["vN_kms"])

    # The within-family uncertainty is deliberately smaller than the
    # between-family systematic separation.  Its radial shape is inherited
    # from the already audited MC32 one-sigma width.
    sigma = np.maximum(
        WITHIN_FAMILY_FLOOR_KMS,
        WITHIN_FAMILY_FRACTION * 0.5 * (p84 - p16),
    )
    rng = np.random.default_rng(SEED)
    family_specs = (
        ("mcgaugh_informed_3d", mcgaugh_center),
        ("wang_l22_outer_continuation", wang_center),
    )
    targets = []
    for family, center in family_specs:
        family_draws = antithetic_family_draws(r_line, center, sigma, rng)
        for within_id, target in enumerate(family_draws, start=1):
            clipped = np.clip(target, absolute_low, absolute_high)
            targets.append((family, within_id, clipped))
    return r_line, targets, sigma, mcgaugh_center, wang_center, absolute_low, absolute_high


def write_percentiles(path, coordinate, values_by_name, percentiles=(5, 16, 50, 84, 95)):
    fields = list(coordinate)
    for name in values_by_name:
        fields.extend([f"{safe_column(name)}_p{p}" for p in percentiles])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        n = len(next(iter(coordinate.values())))
        for i in range(n):
            row = [coordinate[key][i] for key in coordinate]
            for values in values_by_name.values():
                row.extend(np.percentile(values[:, i], percentiles))
            writer.writerow([f"{float(x):.9g}" for x in row])


def write_target_audit(
    r_line,
    targets,
    sigma,
    mcgaugh_center,
    wang_center,
    absolute_low,
    absolute_high,
):
    target_values = np.asarray([target for _family, _within_id, target in targets])
    path = OUT / f"{PREFIX}_target_percentiles.csv"
    write_percentiles(path, {"R_kpc": r_line}, {"Baryonic target": target_values})

    audit = OUT / f"{PREFIX}_target_audit.csv"
    percentiles = np.percentile(target_values, [5, 16, 50, 84, 95], axis=0)
    with audit.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "R_kpc",
                "McGaugh_informed_3D_kms",
                "Wang_L22_outer_continuation_kms",
                "within_family_sigma_kms",
                "p5_kms",
                "p16_kms",
                "p50_kms",
                "p84_kms",
                "p95_kms",
                "absolute_low_kms",
                "absolute_high_kms",
            ]
        )
        for row in zip(
            r_line,
            mcgaugh_center,
            wang_center,
            sigma,
            *percentiles,
            absolute_low,
            absolute_high,
        ):
            writer.writerow([f"{float(value):.9g}" for value in row])
    return target_values


def run_refits(r_line, targets):
    grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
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
    baryonic_radial = []
    baryonic_vertical = []
    radial_draws = {model: [] for model in MODELS}
    vertical_draws = {model: [] for model in MODELS}

    for draw_id, (family, within_id, target_v) in enumerate(targets, start=1):
        scenario = f"mc50_{draw_id:02d}"
        radial_path = OUT / f"{PREFIX}_{scenario}_radial.csv"
        vertical_path = OUT / f"{PREFIX}_{scenario}_vertical.csv"
        rho, mass, weights, rms = calibrate_imig_density(grid, r_line, target_v)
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
            radial_vn=target_v,
            hmg_radial_vn=target_v,
        )
        radial["Baryonic_3D"] = radial.pop("Newtonian_mcgaugh_imig")
        write_table(radial_path, radial)
        write_table(vertical_path, vertical)

        baryonic_radial.append(radial["Baryonic_3D"])
        baryonic_vertical.append(vertical["Baryonic_3D"])
        for model in MODELS:
            radial_draws[model].append(radial[model])
            vertical_draws[model].append(vertical[model])
        all_rows.extend(rows)
        draw_rows.append(
            (
                draw_id,
                family,
                within_id,
                mass,
                rms,
                float(weights.min()),
                float(weights.max()),
                float(np.sqrt(np.mean((radial["Baryonic_3D"] - target_v) ** 2))),
            )
        )
        print(
            f"[{draw_id:02d}/50] {family} draw={within_id:02d} "
            f"mass={mass:.6g} rms={rms:.3f}",
            flush=True,
        )

    baryonic_radial = np.asarray(baryonic_radial)
    baryonic_vertical = np.asarray(baryonic_vertical)
    radial_draws = {key: np.asarray(value) for key, value in radial_draws.items()}
    vertical_draws = {key: np.asarray(value) for key, value in vertical_draws.items()}

    radial_values = {"Baryonic reconstructed": baryonic_radial}
    radial_values.update(radial_draws)
    write_percentiles(
        OUT / f"{PREFIX}_radial_percentiles.csv",
        {"R_kpc": r_line},
        radial_values,
    )
    vertical_values = {"Baryonic reconstructed": baryonic_vertical}
    vertical_values.update(vertical_draws)
    write_percentiles(
        OUT / f"{PREFIX}_vertical_percentiles.csv",
        {"R_kpc": rv, "z_kpc": zv},
        vertical_values,
    )

    with (OUT / f"{PREFIX}_summary.csv").open("w", encoding="utf-8") as handle:
        handle.write(
            "scenario,rho_scale,baryonic_mass_Msun,model,k,N_primary,"
            "chi2_radial,chi2_vertical,chi2_total,chi2_nu,parameters\n"
        )
        for row in all_rows:
            handle.write(",".join(str(value) for value in row) + "\n")

    stats = {}
    params = {model: {} for model in MODELS}
    for row in all_rows:
        model = row[3]
        stats.setdefault(model, []).append(float(row[9]))
        for key, value in params_to_dict(row[10]).items():
            params[model].setdefault(key, []).append(value)
    with (OUT / f"{PREFIX}_stats_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "quantity", "p5", "p16", "p50", "p84", "p95"])
        for model in MODELS:
            writer.writerow(
                [
                    model,
                    "chi2_nu",
                    *[
                        f"{value:.9g}"
                        for value in np.percentile(stats[model], [5, 16, 50, 84, 95])
                    ],
                ]
            )
            for key, values in sorted(params[model].items()):
                writer.writerow(
                    [
                        model,
                        key,
                        *[
                            f"{value:.9g}"
                            for value in np.percentile(values, [5, 16, 50, 84, 95])
                        ],
                    ]
                )

    with (OUT / f"{PREFIX}_draws.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "draw_id",
                "family",
                "within_family_id",
                "baryonic_mass_Msun",
                "rms_calibration_kms",
                "min_stellar_weight",
                "max_stellar_weight",
                "rms_target_full_grid_kms",
            ]
        )
        writer.writerows(draw_rows)


def main():
    OUT.mkdir(exist_ok=True)
    (
        r_line,
        targets,
        sigma,
        mcgaugh_center,
        wang_center,
        absolute_low,
        absolute_high,
    ) = generate_targets()
    write_target_audit(
        r_line,
        targets,
        sigma,
        mcgaugh_center,
        wang_center,
        absolute_low,
        absolute_high,
    )
    run_refits(r_line, targets)
    with (OUT / f"{PREFIX}_metadata.csv").open("w", encoding="utf-8") as handle:
        handle.write("quantity,value\n")
        handle.write("draws,50\n")
        handle.write("families,McGaugh_informed_3D;Wang_L22_outer_continuation\n")
        handle.write("draws_per_family,25;25\n")
        handle.write("family_prior_weights,0.5;0.5\n")
        handle.write(f"seed,{SEED}\n")
        handle.write(
            "within_family_sampling,centre_plus_12_antithetic_"
            "Gaussian_process_pairs_in_logR\n"
        )
        handle.write(f"logR_correlation_length,{LOGR_CORRELATION_LENGTH:.8g}\n")
        handle.write(
            f"within_family_sigma_fraction_of_MC32_halfwidth,"
            f"{WITHIN_FAMILY_FRACTION:.8g}\n"
        )
        handle.write(
            "fit_vector,152_radial_plus_44_vertical_model_independent_points\n"
        )
        handle.write("status,internal_diagnostic_not_promoted_to_main_tex\n")


if __name__ == "__main__":
    main()

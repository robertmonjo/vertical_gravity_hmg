"""Internal MC30 audit for McGaugh/Imig + Wang/Lian + McMillan.

This diagnostic is intentionally separate from the publication MC32 products.
Each family receives the same number of smooth radial realizations.  The
non-McGaugh families are anchored to the McGaugh/Imig baryonic response in
the inner Galaxy and are smoothly released to their native outer branch.
Each radial target is then converted to the common regularised 3D density
used by the current Fig. 2 pipeline before the gravity models are refitted.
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
PREFIX = "internal_mc30_threefamily_conditioned"
SEED = 20260606
N_PER_FAMILY = 10
KNOT_R = np.array(
    [1.0, 1.6, 2.5, 4.0, 6.5, 10.0, 16.0, 25.0, 40.0, 65.0, 100.0, 160.0, 250.0, 400.0]
)
LOGR_CORRELATION_LENGTH = 0.72
WITHIN_FAMILY_FRACTION = 0.30
WITHIN_FAMILY_FLOOR_KMS = 0.35
CONDITION_INNER_KPC = 25.0
CONDITION_OUTER_KPC = 60.0


def safe_column(name):
    return CSV_COLUMN.get(name, name)


def smoothstep(values):
    values = np.clip(np.asarray(values, dtype=float), 0.0, 1.0)
    return values * values * (3.0 - 2.0 * values)


def conditioned_target(native_curve, common_curve, r_line):
    release = smoothstep(
        (r_line - CONDITION_INNER_KPC)
        / (CONDITION_OUTER_KPC - CONDITION_INNER_KPC)
    )
    return (1.0 - release) * common_curve + release * native_curve


def correlated_standard_normal(rng):
    logr = np.log(KNOT_R)
    dist = logr[:, None] - logr[None, :]
    cov = np.exp(-0.5 * (dist / LOGR_CORRELATION_LENGTH) ** 2)
    cov += 1.0e-8 * np.eye(len(KNOT_R))
    return rng.multivariate_normal(np.zeros(len(KNOT_R)), cov)


def antithetic_family_draws(r_line, center, sigma, rng):
    line_logr = np.log(r_line)
    knot_logr = np.log(KNOT_R)
    draws = []
    for pair_id in range(1, N_PER_FAMILY // 2 + 1):
        z_knots = correlated_standard_normal(rng)
        z_line = PchipInterpolator(knot_logr, z_knots, extrapolate=True)(line_logr)
        z_line = np.clip(z_line, -2.5, 2.5)
        draws.append((pair_id, "minus", center - sigma * z_line))
        draws.append((pair_id, "plus", center + sigma * z_line))
    return draws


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


def generate_targets():
    envelope = read_table(OUT / "fig3b_mc20_true3d_baryonic_mass_envelope.csv")
    current = read_table(OUT / "fig3b_mc32_stochastic_target_percentiles.csv")
    r_line = envelope["R_kpc"]
    low = envelope["Baryonic_quadrature_low_kms"]
    high = envelope["Baryonic_quadrature_high_kms"]
    p16 = np.interp(r_line, current["R_kpc"], current["Baryonic_target_p16"])
    p84 = np.interp(r_line, current["R_kpc"], current["Baryonic_target_p84"])

    mcgaugh = read_table(OUT / "fig3b_common_mcgaugh_imig_radial.csv")
    mcgaugh_center = np.interp(
        r_line, mcgaugh["R_kpc"], mcgaugh["Newtonian_mcgaugh_3d"]
    )

    wang = read_table(OUT / "fig2_hybrid_baryonic_vn.csv")
    wang_native = np.interp(r_line, wang["R_kpc"], wang["vN_kms"])
    wang_center = conditioned_target(wang_native, mcgaugh_center, r_line)

    central = read_table(OUT / "internal_mc50_multiauthor_central_curves.csv")
    mcmillan_native = np.interp(
        r_line,
        central["R_kpc"],
        central["McMillan2017_native"],
    )
    mcmillan_center = conditioned_target(mcmillan_native, mcgaugh_center, r_line)

    sigma = np.maximum(
        WITHIN_FAMILY_FLOOR_KMS,
        WITHIN_FAMILY_FRACTION * 0.5 * (p84 - p16),
    )
    rng = np.random.default_rng(SEED)
    family_specs = (
        ("McGaugh2018_Imig2025", mcgaugh_center),
        ("Wang2026_Lian2022_conditioned", wang_center),
        ("McMillan2017_conditioned", mcmillan_center),
    )
    targets = []
    for family, center in family_specs:
        for pair_id, sign, target in antithetic_family_draws(r_line, center, sigma, rng):
            clipped = np.clip(target, low, high)
            targets.append((family, pair_id, sign, clipped))
    return r_line, targets, sigma, low, high, family_specs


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
    target_draws = []
    radial_baryons = []
    vertical_baryons = []
    radial_draws = {model: [] for model in MODELS}
    vertical_draws = {model: [] for model in MODELS}

    for draw_id, (family, pair_id, sign, target_v) in enumerate(targets, start=1):
        scenario = f"mc30tf_{draw_id:02d}"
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
        write_table(OUT / f"{PREFIX}_{scenario}_radial.csv", radial)
        write_table(OUT / f"{PREFIX}_{scenario}_vertical.csv", vertical)
        target_draws.append(target_v)
        radial_baryons.append(radial["Baryonic_3D"])
        vertical_baryons.append(vertical["Baryonic_3D"])
        for model in MODELS:
            radial_draws[model].append(radial[model])
            vertical_draws[model].append(vertical[model])
        all_rows.extend(rows)
        draw_rows.append(
            (
                draw_id,
                family,
                pair_id,
                sign,
                mass,
                rms,
                float(weights.min()),
                float(weights.max()),
                float(np.sqrt(np.mean((radial["Baryonic_3D"] - target_v) ** 2))),
            )
        )
        print(
            f"[{draw_id:02d}/{len(targets):02d}] {family} pair={pair_id} {sign} "
            f"mass={mass:.6g} rms={rms:.3f}",
            flush=True,
        )

    target_draws = np.asarray(target_draws)
    radial_baryons = np.asarray(radial_baryons)
    vertical_baryons = np.asarray(vertical_baryons)
    radial_draws = {key: np.asarray(value) for key, value in radial_draws.items()}
    vertical_draws = {key: np.asarray(value) for key, value in vertical_draws.items()}

    write_percentiles(
        OUT / f"{PREFIX}_target_percentiles.csv",
        {"R_kpc": r_line},
        {"Baryonic target": target_draws},
    )
    radial_values = {"Baryonic reconstructed": radial_baryons}
    radial_values.update(radial_draws)
    write_percentiles(
        OUT / f"{PREFIX}_radial_percentiles.csv",
        {"R_kpc": r_line},
        radial_values,
    )
    vertical_values = {"Baryonic reconstructed": vertical_baryons}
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
                    *[f"{value:.9g}" for value in np.percentile(stats[model], [5, 16, 50, 84, 95])],
                ]
            )
            for key, values in sorted(params[model].items()):
                writer.writerow(
                    [
                        model,
                        key,
                        *[f"{value:.9g}" for value in np.percentile(values, [5, 16, 50, 84, 95])],
                    ]
                )

    with (OUT / f"{PREFIX}_draws.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "draw_id",
                "family",
                "pair_id",
                "antithetic_sign",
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
    r_line, targets, sigma, low, high, family_specs = generate_targets()
    run_refits(r_line, targets)
    with (OUT / f"{PREFIX}_metadata.csv").open("w", encoding="utf-8") as handle:
        handle.write("quantity,value\n")
        handle.write(f"draws,{len(targets)}\n")
        handle.write("families,McGaugh2018_Imig2025;Wang2026_Lian2022_conditioned;McMillan2017_conditioned\n")
        handle.write("draws_per_family,10;10;10\n")
        handle.write("family_prior_weights,1/3_each\n")
        handle.write(f"seed,{SEED}\n")
        handle.write(
            "conditioning,non_McGaugh_centres_equal_McGaugh_Imig_for_R_le_25_kpc_"
            "and_smoothly_release_to_native_branch_by_60_kpc\n"
        )
        handle.write(
            "within_family_sampling,5_antithetic_Gaussian_process_pairs_in_logR\n"
        )
        handle.write(f"logR_correlation_length,{LOGR_CORRELATION_LENGTH:.8g}\n")
        handle.write(f"within_family_sigma_fraction_of_MC32_halfwidth,{WITHIN_FAMILY_FRACTION:.8g}\n")
        handle.write("fit_vector,152_radial_plus_44_vertical_model_independent_points\n")
        handle.write("status,internal_diagnostic_not_promoted_to_main_tex\n")


if __name__ == "__main__":
    main()

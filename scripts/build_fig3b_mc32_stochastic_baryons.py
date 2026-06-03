"""Stochastic baryonic Monte Carlo and model refits for Fig. 3b.

Unlike the earlier equally-spaced low--high scan, this script samples smooth
radial baryonic curves inside the quadrature envelope with finite correlation
length in log R.  A draw may therefore be high in the inner Galaxy and low in
the outskirts, which is more plausible than assuming one coherent sign of the
baryonic error at all radii.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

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


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
N_DRAWS = 32
SEED = 20260603
KNOT_R = np.array([1.0, 1.6, 2.5, 4.0, 6.5, 10.0, 16.0, 25.0, 40.0, 65.0, 100.0, 160.0, 250.0, 400.0])
LOGIT_SIGMA = 0.90
CORRELATION_SMOOTHING = 0.45


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x)))


def logit(x):
    x = np.clip(np.asarray(x), 1.0e-4, 1.0 - 1.0e-4)
    return np.log(x / (1.0 - x))


def smooth_random_knots(rng, n):
    raw = rng.normal(0.0, LOGIT_SIGMA, n)
    if n < 3:
        return raw
    smooth = raw.copy()
    for _ in range(2):
        padded = np.r_[smooth[0], smooth, smooth[-1]]
        smooth = (
            CORRELATION_SMOOTHING * padded[:-2]
            + padded[1:-1]
            + CORRELATION_SMOOTHING * padded[2:]
        ) / (1.0 + 2.0 * CORRELATION_SMOOTHING)
    return smooth


def generate_targets(r_line, low, high):
    old = read_table(OUT / "fig2_hybrid_baryonic_vn.csv")
    old_v = np.interp(r_line, old["R_kpc"], old["vN_kms"])
    width = np.maximum(high - low, 1.0e-9)
    old_q = np.clip((old_v - low) / width, 0.03, 0.97)
    mid_q = np.full_like(r_line, 0.5)
    knot_logr = np.log(KNOT_R)
    line_logr = np.log(r_line)
    old_q_knots = np.interp(knot_logr, line_logr, old_q)
    rng = np.random.default_rng(SEED)

    draws = []
    draws.append(("old_fig3_branch", old_q))
    draws.append(("mid_envelope", mid_q))
    for idx in range(N_DRAWS - 2):
        z_knots = logit(old_q_knots) + smooth_random_knots(rng, len(KNOT_R))
        q_knots = sigmoid(z_knots)
        q_line = PchipInterpolator(knot_logr, q_knots, extrapolate=True)(line_logr)
        q_line = np.clip(q_line, 0.02, 0.98)
        draws.append((f"stochastic_{idx + 1:02d}", q_line))
    return [(label, low + q * width, q) for label, q in draws]


def safe_column(name):
    return CSV_COLUMN.get(name, name)


def write_percentiles(path, coordinate, values_by_name, percentiles=(5, 15, 50, 84, 95)):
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


def append_minmax(path, bary_draws):
    table = read_table(path)
    fields = list(table.dtype.names) + ["Baryonic_baseline_min", "Baryonic_baseline_max"]
    low = np.min(bary_draws, axis=0)
    high = np.max(bary_draws, axis=0)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for i in range(len(table)):
            writer.writerow(
                [f"{float(table[name][i]):.9g}" for name in table.dtype.names]
                + [f"{float(low[i]):.9g}", f"{float(high[i]):.9g}"]
            )


def main():
    OUT.mkdir(exist_ok=True)
    grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
    envelope = read_table(OUT / "fig3b_mc20_true3d_baryonic_mass_envelope.csv")
    r_line = envelope["R_kpc"]
    low = envelope["Baryonic_quadrature_low_kms"]
    high = envelope["Baryonic_quadrature_high_kms"]
    targets = generate_targets(r_line, low, high)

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
    radial_draws = {model: [] for model in MODELS}
    vertical_draws = {model: [] for model in MODELS}
    bary_draws = []
    for draw_id, (label, target_v, q_line) in enumerate(targets, start=1):
        rho, mass, weights, rms = calibrate_imig_density(grid, r_line, target_v)
        scenario = f"mc32_{draw_id:02d}"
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
        write_table(OUT / f"fig3b_mc32_stochastic_{scenario}_radial.csv", radial)
        write_table(OUT / f"fig3b_mc32_stochastic_{scenario}_vertical.csv", vertical)
        target_draws.append(target_v)
        bary_draws.append(radial["Baryonic_3D"])
        for model in MODELS:
            radial_draws[model].append(radial[model])
            vertical_draws[model].append(vertical[model])
        all_rows.extend(rows)
        draw_rows.append(
            (
                draw_id,
                label,
                mass,
                rms,
                float(weights.min()),
                float(weights.max()),
                float(np.sqrt(np.mean((radial["Baryonic_3D"] - target_v) ** 2))),
                float(np.min(q_line)),
                float(np.max(q_line)),
            )
        )

    target_draws = np.asarray(target_draws)
    bary_draws = np.asarray(bary_draws)
    radial_draws = {key: np.asarray(value) for key, value in radial_draws.items()}
    vertical_draws = {key: np.asarray(value) for key, value in vertical_draws.items()}

    target_values = {"Baryonic target": target_draws}
    write_percentiles(OUT / "fig3b_mc32_stochastic_target_percentiles.csv", {"R_kpc": r_line}, target_values)
    radial_values = {"Baryonic reconstructed": bary_draws}
    radial_values.update(radial_draws)
    radial_path = OUT / "fig3b_mc32_stochastic_radial_percentiles.csv"
    write_percentiles(radial_path, {"R_kpc": r_line}, radial_values)
    append_minmax(radial_path, bary_draws)
    write_percentiles(
        OUT / "fig3b_mc32_stochastic_vertical_percentiles.csv",
        {"R_kpc": rv, "z_kpc": zv},
        vertical_draws,
    )

    with (OUT / "fig3b_mc32_stochastic_summary.csv").open("w", encoding="utf-8") as handle:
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
    with (OUT / "fig3b_mc32_stochastic_stats_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "quantity", "p5", "p15", "p50", "p84", "p95"])
        for model in MODELS:
            writer.writerow([model, "chi2_nu", *[f"{x:.9g}" for x in np.percentile(stats[model], [5, 15, 50, 84, 95])]])
            for key, values in sorted(params[model].items()):
                writer.writerow([model, key, *[f"{x:.9g}" for x in np.percentile(values, [5, 15, 50, 84, 95])]])

    with (OUT / "fig3b_mc32_stochastic_draws.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "draw_id",
            "label",
            "baryonic_mass_Msun",
            "rms_vN_fit_kms",
            "min_stellar_weight",
            "max_stellar_weight",
            "rms_vN_target_full_grid_kms",
            "min_q_envelope",
            "max_q_envelope",
        ])
        writer.writerows(draw_rows)

    with (OUT / "fig3b_mc32_stochastic_metadata.csv").open("w", encoding="utf-8") as handle:
        handle.write("quantity,value\n")
        handle.write(f"draws,{N_DRAWS}\n")
        handle.write(f"seed,{SEED}\n")
        handle.write("draw_model,smooth_logR_random_field_inside_quadrature_envelope\n")
        handle.write("included_control_draws,old_fig3_branch;mid_envelope\n")
        handle.write(f"logit_sigma,{LOGIT_SIGMA:.8g}\n")
        handle.write(f"correlation_smoothing,{CORRELATION_SMOOTHING:.8g}\n")
        handle.write("display_interval,p5_p95_for_baryonic_target_and_all_models\n")
        handle.write("fit_vector,152_radial_plus_44_vertical_model_independent_points\n")


if __name__ == "__main__":
    main()

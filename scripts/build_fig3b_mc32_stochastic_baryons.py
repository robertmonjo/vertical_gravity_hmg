"""Stochastic baryonic Monte Carlo and model refits for Fig. 3b.

Unlike the earlier equally-spaced low--high scan, this script samples smooth
radial baryonic curves inside the quadrature envelope with finite correlation
length in log R.  A draw may therefore be high in the inner Galaxy and low in
the outskirts, which is more plausible than assuming one coherent sign of the
baryonic error at all radii.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import ndtr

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


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
N_DRAWS = 36
SEED = 20260603
USE_CACHED_MODEL_DRAWS = True
KNOT_R = np.array([1.0, 1.6, 2.5, 4.0, 6.5, 10.0, 16.0, 25.0, 40.0, 65.0, 100.0, 160.0, 250.0, 400.0])
LOGR_CORRELATION_LENGTH = 0.72
CSV_COLUMN["Baryonic reconstructed"] = "Baryonic_reconstructed"


def gp_uniform_knots(rng):
    logr = np.log(KNOT_R)
    dist = logr[:, None] - logr[None, :]
    cov = np.exp(-0.5 * (dist / LOGR_CORRELATION_LENGTH) ** 2)
    cov += 1.0e-8 * np.eye(len(KNOT_R))
    gaussian = rng.multivariate_normal(np.zeros(len(KNOT_R)), cov)
    return ndtr(gaussian)


def generate_targets(r_line, low, high):
    old = read_table(OUT / "fig2_hybrid_baryonic_vn.csv")
    old_v = np.interp(r_line, old["R_kpc"], old["vN_kms"])
    width = np.maximum(high - low, 1.0e-9)
    old_q = np.clip((old_v - low) / width, 0.03, 0.97)
    mid_q = np.full_like(r_line, 0.5)
    knot_logr = np.log(KNOT_R)
    line_logr = np.log(r_line)
    rng = np.random.default_rng(SEED)

    draws = []
    draws.append(("low_envelope", np.zeros_like(r_line)))
    draws.append(("low_soft_envelope", np.full_like(r_line, 0.03)))
    draws.append(("old_fig3_branch", old_q))
    draws.append(("mid_envelope", mid_q))
    draws.append(("high_soft_envelope", np.full_like(r_line, 0.97)))
    draws.append(("high_envelope", np.ones_like(r_line)))
    for idx in range(N_DRAWS - 2):
        if len(draws) >= N_DRAWS:
            break
        q_knots = gp_uniform_knots(rng)
        q_line = PchipInterpolator(knot_logr, q_knots, extrapolate=True)(line_logr)
        q_line = np.clip(q_line, 0.001, 0.999)
        draws.append((f"stochastic_{idx + 1:02d}", q_line))
    return [(label, low + q * width, q) for label, q in draws]


def safe_column(name):
    return CSV_COLUMN.get(name, name)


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


def read_csv_rows(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_preserved_csv(path):
    rows = read_csv_rows(path)
    if not rows:
        return {}
    out = {key: [] for key in rows[0]}
    for row in rows:
        for key, value in row.items():
            try:
                out[key].append(float(value))
            except (TypeError, ValueError):
                out[key].append(value)
    for key, values in out.items():
        if values and isinstance(values[0], float):
            out[key] = np.asarray(values, dtype=float)
    return out


def existing_summary_by_scenario(path):
    if not path.exists():
        return {}
    rows = {}
    for row in read_csv_rows(path):
        rows.setdefault(row["scenario"], []).append(
            (
                row["scenario"],
                float(row["rho_scale"]),
                float(row["baryonic_mass_Msun"]),
                row["model"],
                int(row["k"]),
                int(row["N_primary"]),
                float(row["chi2_radial"]),
                float(row["chi2_vertical"]),
                float(row["chi2_total"]),
                float(row["chi2_nu"]),
                row["parameters"],
            )
        )
    return rows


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


def append_value_minmax(path, values_by_name):
    table = read_table(path)
    extra_fields = []
    extra_values = []
    for name, values in values_by_name.items():
        column = safe_column(name)
        extra_fields.extend([f"{column}_min", f"{column}_max"])
        extra_values.append((np.min(values, axis=0), np.max(values, axis=0)))

    fields = list(table.dtype.names) + extra_fields
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for i in range(len(table)):
            row = [f"{float(table[name][i]):.9g}" for name in table.dtype.names]
            for low, high in extra_values:
                row.extend([f"{float(low[i]):.9g}", f"{float(high[i]):.9g}"])
            writer.writerow(row)


def append_common_mcgaugh_imig_control(
    r_line,
    rv,
    zv,
    target_draws,
    bary_draws,
    radial_draws,
    vertical_draws,
    vertical_bary_draws,
    all_rows,
    draw_rows,
):
    """Include the already-published common McGaugh/Imig fit as a control draw.

    The stochastic targets are recalibrated through the regularised 3D density
    solver.  The earlier Fig. 3b common McGaugh/Imig solution is itself a
    valid baryonic realization, but it is not reproduced exactly when used
    only as a radial target and passed through the newer regularised inversion.
    We therefore include the published common solution explicitly so the
    percentile bands bracket that reference branch.
    """

    common_radial = read_preserved_csv(OUT / "fig3b_common_mcgaugh_imig_radial.csv")
    common_vertical = read_preserved_csv(OUT / "fig3b_common_mcgaugh_imig_vertical.csv")
    common_summary = read_csv_rows(OUT / "fig3b_common_mcgaugh_imig_summary.csv")

    bary = np.interp(r_line, common_radial["R_kpc"], common_radial["Newtonian_mcgaugh_3d"])
    target_draws.append(bary)
    bary_draws.append(bary)
    vertical_bary_column = None
    for candidate in ("Newtonian_mcgaugh_3d", "Baryonic_3D"):
        if candidate in common_vertical:
            vertical_bary_column = candidate
            break
    if vertical_bary_column is not None:
        vertical_bary_draws.append(
            np.array([
                common_vertical[vertical_bary_column][
                    np.argmin((common_vertical["R_kpc"] - r) ** 2 + (common_vertical["z_kpc"] - z) ** 2)
                ]
                for r, z in zip(rv, zv)
            ])
        )
    for model in MODELS:
        radial_draws[model].append(np.interp(r_line, common_radial["R_kpc"], common_radial[model]))
        vertical_draws[model].append(
            np.array([
                common_vertical[model][
                    np.argmin((common_vertical["R_kpc"] - r) ** 2 + (common_vertical["z_kpc"] - z) ** 2)
                ]
                for r, z in zip(rv, zv)
            ])
        )

    for row in common_summary:
        all_rows.append(
            (
                "common_mcgaugh_imig_control",
                1.0,
                float("nan"),
                row["model"],
                int(row["k"]),
                int(row["N_primary"]),
                float(row["chi2_radial"]),
                float(row["chi2_vertical"]),
                float(row["chi2_total"]),
                float(row["chi2_nu"]),
                row["parameters"],
            )
        )
    draw_rows.append(
        (
            len(draw_rows) + 1,
            "common_mcgaugh_imig_published_fit",
            float("nan"),
            0.0,
            float("nan"),
            float("nan"),
            0.0,
            float("nan"),
            float("nan"),
        )
    )


def append_cached_joint_hmg_control(r_line, rv, zv, radial_draws, vertical_draws, all_rows):
    """Append the exact HMG branch shown in fig3_joint_radial_vertical_hmg.

    The historical figure constructed its HMG radial branch from
    fig2_hmg_s_ge1_radial_curve.csv and its vertical branch from the cached
    joint vertical curves.  This branch is not the same as the later
    common-McGaugh/Imig 3D refit, so it must be carried as a separate
    systematic control if we want the new envelope to include the old Fig. 3
    HMG curve.
    """

    hmg_radial = read_preserved_csv(OUT / "fig2_hmg_s_ge1_radial_curve.csv")
    hmg_vertical = read_preserved_csv(OUT / "fig3_joint_vertical_curves.csv")
    hmg_summary = read_csv_rows(OUT / "fig3_cached_joint_chi2_summary.csv")
    radial_draws["HMG anis. s>1"].append(
        np.interp(r_line, hmg_radial["R_kpc"], hmg_radial["vc_HMG_s_ge1_kms"])
    )
    hmg_v_col = "HMG epsilon (This Work)"
    vertical_draws["HMG anis. s>1"].append(
        np.array([
            hmg_vertical[hmg_v_col][
                np.argmin((hmg_vertical["R_kpc"] - r) ** 2 + (hmg_vertical["z_kpc"] - z) ** 2)
            ]
            for r, z in zip(rv, zv)
        ])
    )
    for row in hmg_summary:
        if row["model"] != "HMG anis. s>1":
            continue
        all_rows.append(
            (
                "cached_joint_hmg_control",
                1.0,
                float("nan"),
                "HMG anis. s>1",
                int(row["k"]),
                int(row["N_primary"]),
                float(row["chi2_radial_primary"]),
                float(row["chi2_vertical"]),
                float(row["chi2_total_primary"]),
                float(row["chi2_nu_primary"]),
                "cached_joint_fig3_hmg_s_ge1",
            )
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
    vertical_bary_draws = []
    cached_rows = existing_summary_by_scenario(OUT / "fig3b_mc32_stochastic_summary.csv")
    for draw_id, (label, target_v, q_line) in enumerate(targets, start=1):
        scenario = f"mc32_{draw_id:02d}"
        radial_path = OUT / f"fig3b_mc32_stochastic_{scenario}_radial.csv"
        vertical_path = OUT / f"fig3b_mc32_stochastic_{scenario}_vertical.csv"
        if USE_CACHED_MODEL_DRAWS and radial_path.exists() and vertical_path.exists() and scenario in cached_rows:
            radial = read_preserved_csv(radial_path)
            vertical = read_preserved_csv(vertical_path)
            rows = cached_rows[scenario]
            mass = float("nan")
            weights = np.array([float("nan")])
            rms = float(np.sqrt(np.mean((radial["Baryonic_3D"] - target_v) ** 2)))
        else:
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
        target_draws.append(target_v)
        bary_draws.append(radial["Baryonic_3D"])
        vertical_bary_draws.append(vertical["Baryonic_3D"])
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

    append_common_mcgaugh_imig_control(
        r_line,
        rv,
        zv,
        target_draws,
        bary_draws,
        radial_draws,
        vertical_draws,
        vertical_bary_draws,
        all_rows,
        draw_rows,
    )
    append_cached_joint_hmg_control(r_line, rv, zv, radial_draws, vertical_draws, all_rows)

    target_draws = np.asarray(target_draws)
    bary_draws = np.asarray(bary_draws)
    radial_draws = {key: np.asarray(value) for key, value in radial_draws.items()}
    vertical_draws = {key: np.asarray(value) for key, value in vertical_draws.items()}
    vertical_bary_draws = np.asarray(vertical_bary_draws)

    target_values = {"Baryonic target": target_draws}
    write_percentiles(OUT / "fig3b_mc32_stochastic_target_percentiles.csv", {"R_kpc": r_line}, target_values)
    radial_values = {"Baryonic reconstructed": bary_draws}
    radial_values.update(radial_draws)
    radial_path = OUT / "fig3b_mc32_stochastic_radial_percentiles.csv"
    write_percentiles(radial_path, {"R_kpc": r_line}, radial_values)
    append_minmax(radial_path, bary_draws)
    append_value_minmax(radial_path, radial_values)
    vertical_path = OUT / "fig3b_mc32_stochastic_vertical_percentiles.csv"
    vertical_values = {"Baryonic reconstructed": vertical_bary_draws}
    vertical_values.update(vertical_draws)
    write_percentiles(
        vertical_path,
        {"R_kpc": rv, "z_kpc": zv},
        vertical_values,
    )
    append_value_minmax(vertical_path, vertical_values)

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
        writer.writerow(["model", "quantity", "p5", "p16", "p50", "p84", "p95"])
        for model in MODELS:
            writer.writerow([model, "chi2_nu", *[f"{x:.9g}" for x in np.percentile(stats[model], [5, 16, 50, 84, 95])]])
            for key, values in sorted(params[model].items()):
                writer.writerow([model, key, *[f"{x:.9g}" for x in np.percentile(values, [5, 16, 50, 84, 95])]])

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
        handle.write("draw_model,Gaussian_process_in_logR_transformed_to_uniform_quantiles_inside_quadrature_envelope\n")
        handle.write("included_control_draws,low_envelope;low_soft_envelope;old_fig3_branch;mid_envelope;high_soft_envelope;high_envelope\n")
        handle.write("included_published_control,fig3b_common_mcgaugh_imig_radial_and_vertical\n")
        handle.write("included_hmg_control,fig3_joint_radial_vertical_hmg_cached_s_ge1_branch\n")
        handle.write(f"logR_correlation_length,{LOGR_CORRELATION_LENGTH:.8g}\n")
        handle.write("display_interval,one_sigma_p16_p84_for_public_plot;stored_p5_p95_for_internal_diagnostics\n")
        handle.write("fit_vector,152_radial_plus_44_vertical_model_independent_points\n")


if __name__ == "__main__":
    main()


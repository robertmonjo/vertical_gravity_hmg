"""Build Fig. 2c fits from the weighted hybrid baryonic distribution.

This candidate analysis reads the target baryonic distribution from
``fig2c_weighted_hybrid_baryon_band.csv``:

* the centre is the radius-dependent weighted multi-author mean;
* p16--p84 is treated as the central one-sigma interval;
* p5--p95 is treated as a vetted-author systematic truncation envelope.

The MC100 sample uses a smooth Gaussian-copula construction in log R.  The
empirical marginal distribution is rank-mapped at every radius onto the
piecewise quantile function defined by p5, p16, p50, p84 and p95.  The
stratification uses a Gaussian (normal CDF) spacing so that draws are more
probable near the weighted-hybrid centre (p50) than near the p16/p84 edges.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.stats import norm as _norm

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from build_fig2_consolidated_baryonic_models import fit_scenario, read_table, write_table
from build_fig2_consolidated_radialcal_hybrid import (
    CSV_COLUMN,
    MODELS,
    calibrate_imig_density,
)
from cylindrical_solver import make_grid
from make_fig2_radial_extended import collect_radial_fit_constraints
from run_comparisons import parse_tex_tables

OUT = ROOT / "outputs"
CENTRAL_ONLY = os.environ.get("FIG2_CENTRAL_ONLY", "1") == "1"
PREFIX = os.environ.get(
    "FIG2_MC_PREFIX",
    "fig2c_weighted_hybrid_mc100" if CENTRAL_ONLY else "fig2b_weighted_hybrid_mc100",
)
N_DRAWS = 100
SEED = 20260606
KNOT_R = np.array([1.0, 1.6, 2.5, 4.0, 6.5, 10.0, 16.0, 25.0, 40.0, 65.0, 100.0, 160.0, 250.0, 400.0])
LOGR_CORRELATION_LENGTH = 0.72
CSV_COLUMN["Baryonic reconstructed"] = "Baryonic_reconstructed"


def safe_column(name):
    return CSV_COLUMN.get(name, name)


def correlated_standard_normal(rng, r_line):
    logr = np.log(KNOT_R)
    dist = logr[:, None] - logr[None, :]
    cov = np.exp(-0.5 * (dist / LOGR_CORRELATION_LENGTH) ** 2)
    cov += 1.0e-8 * np.eye(len(KNOT_R))
    z = rng.multivariate_normal(np.zeros(len(KNOT_R)), cov)
    z_line = PchipInterpolator(logr, z, extrapolate=True)(np.log(r_line))
    return np.clip(z_line, -2.25, 2.25)


def quantile_map(u, q05, q16, q50, q84, q95):
    probs = np.array([0.05, 0.16, 0.50, 0.84, 0.95])
    values = np.vstack([q05, q16, q50, q84, q95])
    out = np.empty_like(u)
    for i in range(u.shape[1]):
        out[:, i] = np.interp(u[:, i], probs, values[:, i], left=q05[i], right=q95[i])
    return out


def generate_targets(table):
    r_line = table["R_kpc"]
    q05 = table["hybrid_p5"]
    q16 = table["hybrid_p16"]
    q50 = table["hybrid_center"]
    q84 = table["hybrid_p84"]
    q95 = table["hybrid_p95"]
    rng = np.random.default_rng(SEED)

    fields = np.asarray([correlated_standard_normal(rng, r_line) for _ in range(N_DRAWS)])
    u = np.empty_like(fields)
    # Exact marginal stratification at every radius, while the ranks retain the
    # smooth radial copula inherited from the Gaussian-process fields.
    if CENTRAL_ONLY:
        # Gaussian-concentrated: z-scores uniform in [-1,+1] map through Phi
        # to quantiles peaked at 0.50 (p50) and tapering to 0.16/0.84 (p16/p84)
        stratified = _norm.cdf(np.linspace(-1.0, 1.0, N_DRAWS))
    else:
        stratified = (np.arange(N_DRAWS) + 0.5) / N_DRAWS
    for j in range(fields.shape[1]):
        order = np.argsort(fields[:, j])
        u[order, j] = stratified
    curves = quantile_map(u, q05, q16, q50, q84, q95)
    targets = [(f"qcopula_{i + 1:02d}", curves[i], u[i]) for i in range(N_DRAWS)]
    return r_line, targets, q05, q95


def write_percentiles(path, coordinate, values_by_name, percentiles=(5, 16, 50, 84, 95)):
    fields = list(coordinate)
    for name in values_by_name:
        column = safe_column(name)
        fields.extend([f"{column}_p{p}" for p in percentiles])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        n = len(next(iter(coordinate.values())))
        for i in range(n):
            row = [coordinate[key][i] for key in coordinate]
            for values in values_by_name.values():
                row.extend(np.percentile(values[:, i], percentiles))
            writer.writerow([f"{float(x):.9g}" for x in row])


def append_minmax(path, values_by_name):
    table = read_table(path)
    fields = list(table.dtype.names)
    extra = []
    for name, values in values_by_name.items():
        column = safe_column(name)
        fields.extend([f"{column}_min", f"{column}_max"])
        extra.append((np.min(values, axis=0), np.max(values, axis=0)))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for i in range(len(table)):
            row = [f"{float(table[name][i]):.9g}" for name in table.dtype.names]
            for low, high in extra:
                row.extend([f"{float(low[i]):.9g}", f"{float(high[i]):.9g}"])
            writer.writerow(row)


def summarize_rows(rows):
    stats = {}
    for model in MODELS:
        model_rows = [row for row in rows if row[3] == model]
        for quantity, idx in (
            ("chi2_radial", 6),
            ("chi2_vertical", 7),
            ("chi2_total", 8),
            ("chi2_nu", 9),
        ):
            values = np.array([float(row[idx]) for row in model_rows], dtype=float)
            stats[(model, quantity)] = np.percentile(values, [5, 16, 50, 84, 95])
    with (OUT / f"{PREFIX}_stats_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "quantity", "p5", "p16", "p50", "p84", "p95"])
        for (model, quantity), values in stats.items():
            writer.writerow([model, quantity, *[f"{x:.9g}" for x in values]])


def main():
    OUT.mkdir(exist_ok=True)
    hybrid = read_table(OUT / "fig2c_weighted_hybrid_baryon_band.csv")
    r_line, targets, low, high = generate_targets(hybrid)

    grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
    rot, vert = parse_tex_tables()
    radial_obs, _ = collect_radial_fit_constraints(rot)
    rr, vv, ss = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    rv = np.array([row["R_kpc"] for row in vert])
    zv = np.array([row["z_kpc"] for row in vert])
    phi_obs = np.array([row["Phi_kms2"] for row in vert])
    sig_phi = np.array([row["sigma_Phi_kms2"] for row in vert])
    sig_z = np.array([row["sigma_z_kpc"] for row in vert])

    target_draws = []
    radial_baryons = []
    vertical_baryons = []
    radial_draws = {model: [] for model in MODELS}
    vertical_draws = {model: [] for model in MODELS}
    all_rows = []
    draw_rows = []

    for draw_id, (label, target_v, u_line) in enumerate(targets, start=1):
        scenario = f"fig2b_{draw_id:02d}"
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
        target_draws.append(target_v)
        radial_baryons.append(radial["Baryonic_3D"])
        vertical_baryons.append(vertical["Baryonic_3D"])
        for model in MODELS:
            radial_draws[model].append(radial[model])
            vertical_draws[model].append(vertical[model])
        all_rows.extend(rows)
        draw_rows.append(
            [
                draw_id,
                label,
                mass,
                rms,
                float(np.nanmin(weights)),
                float(np.nanmax(weights)),
                float(np.mean((u_line >= 0.16) & (u_line <= 0.84))),
                float(np.nanmin(u_line)),
                float(np.nanmax(u_line)),
            ]
        )
        print(
            f"[{draw_id:03d}/{N_DRAWS}] {label} mass={mass:.6g} rms={rms:.3f} "
            f"inside_p16p84={draw_rows[-1][6]:.3f}",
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
    write_percentiles(
        OUT / f"{PREFIX}_radial_percentiles.csv",
        {"R_kpc": r_line},
        {"Baryonic reconstructed": radial_baryons, **radial_draws},
    )
    write_percentiles(
        OUT / f"{PREFIX}_vertical_percentiles.csv",
        {"R_kpc": rv, "z_kpc": zv},
        {"Baryonic reconstructed": vertical_baryons, **vertical_draws},
    )
    append_minmax(OUT / f"{PREFIX}_target_percentiles.csv", {"Baryonic target": target_draws})
    append_minmax(OUT / f"{PREFIX}_radial_percentiles.csv", {"Baryonic reconstructed": radial_baryons, **radial_draws})
    append_minmax(OUT / f"{PREFIX}_vertical_percentiles.csv", {"Baryonic reconstructed": vertical_baryons, **vertical_draws})

    with (OUT / f"{PREFIX}_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "scenario",
                "rho_scale",
                "baryonic_mass_Msun",
                "model",
                "k",
                "N_primary",
                "chi2_radial",
                "chi2_vertical",
                "chi2_total",
                "chi2_nu",
                "parameters",
            ]
        )
        writer.writerows(all_rows)
    summarize_rows(all_rows)

    with (OUT / f"{PREFIX}_draws.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "draw_id",
                "label",
                "baryonic_mass_Msun",
                "radial_calibration_rms_kms",
                "density_weight_min",
                "density_weight_max",
                "fraction_of_radii_inside_p16p84",
                "u_min",
                "u_max",
            ]
        )
        writer.writerows(draw_rows)
    with (OUT / f"{PREFIX}_metadata.csv").open("w", encoding="utf-8") as handle:
        handle.write("quantity,value\n")
        handle.write("status,internal_prospective_not_promoted_to_main_tex\n")
        handle.write(f"draws,{N_DRAWS}\n")
        handle.write("seed,20260606\n")
        handle.write("target_source,internal_weighted_hybrid_baryon_band.csv\n")
        handle.write("central_interval,hybrid_p16_to_hybrid_p84_as_one_sigma\n")
        handle.write(
            "systematic_truncation,"
            + ("hybrid_p16_to_hybrid_p84_central_only\n" if CENTRAL_ONLY else "hybrid_p5_to_hybrid_p95_vetted_author_envelope\n")
        )
        handle.write(f"sampling,{N_DRAWS}_smooth_logR_gaussian_copula_gaussian_concentrated_stratification_rank_mapped_to_p5_p16_p50_p84_p95_quantile_function\n")
        handle.write("fit_vector,152_radial_plus_44_vertical_model_independent_points\n")


if __name__ == "__main__":
    main()

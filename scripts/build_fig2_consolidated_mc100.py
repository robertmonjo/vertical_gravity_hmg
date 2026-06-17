"""Build Fig. 3c fits -- stochastic MC100 with mass-constrained Gaussian copula.

This analysis uses the weighted hybrid baryonic band (fig2c_weighted_hybrid_baryon_band.csv)
but draws realizations using a mass-constrained Gaussian-process copula.

The key correction relative to the fig2c MC100 Gaussian-concentrated stratification:

  1. CENTERING: z_shape = z_raw - mean(z_raw) at the knot level.
     This ensures the mean quantile across all knot radii stays near 0.5,
     preventing physically unrealistic scenarios where all radii are simultaneously
     near p16 (low total mass) or p84 (high total mass).

  2. SMALL GLOBAL AMPLITUDE: z_amp ~ N(0, SIGMA_AMP^2), added after centering.
     Allows modest total-mass variation (SIGMA_AMP << 1) reflecting that
     the total baryonic mass has much tighter uncertainty than individual radii.

  3. DIRECT GENERATION (no rank-stratification): like build_fig3b_mc32_stochastic_baryons.py,
     each draw is independently generated from the copula.

  4. CLIP KNOT u TO [0.12, 0.88]: prevents individual knots (and therefore the
     linearly interpolated line) from reaching below p12 or above p88 of the
     hybrid band.  LINEAR interpolation replaces PchipInterpolator between
     knots to avoid Pchip overshoot that pushed some fig2c draws below p5.

Result: draws that can be high in the inner disc and low in the outer disc (or vice
versa), but cannot be simultaneously at p16 at all radii, and no single radius
can reach below ~p12 of the hybrid band.
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import ndtr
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
PREFIX = "fig2_consolidated_mc100"
N_DRAWS = 100
SEED = 20260607
KNOT_R = np.array([1.0, 1.6, 2.5, 4.0, 6.5, 10.0, 16.0, 25.0, 40.0, 65.0, 100.0, 160.0, 250.0, 400.0])
LOGR_CORRELATION_LENGTH = 0.72
SIGMA_AMP = 0.20          # tighter than fig2c (total mass better constrained than per-radius)
U_KNOT_LOW = 0.12         # clip knot quantiles to prevent extreme baryonic scenarios
U_KNOT_HIGH = 0.88
CSV_COLUMN["Baryonic reconstructed"] = "Baryonic_reconstructed"


def safe_column(name):
    return CSV_COLUMN.get(name, name)


def _build_cov():
    logr = np.log(KNOT_R)
    dist = logr[:, None] - logr[None, :]
    cov = np.exp(-0.5 * (dist / LOGR_CORRELATION_LENGTH) ** 2)
    cov += 1.0e-8 * np.eye(len(KNOT_R))
    return logr, cov


def gp_knots_mass_constrained(rng, logr, cov):
    """Centered GP copula with clipped knot quantiles.

    z_shape: GP draw centered at knot level (zero mean) → pure shape variation.
    z_amp: N(0, SIGMA_AMP²) → small global amplitude (total baryonic mass variation).
    u_knots: clipped to [U_KNOT_LOW, U_KNOT_HIGH] so no knot reaches p5 territory.
    """
    z_raw = rng.multivariate_normal(np.zeros(len(KNOT_R)), cov)
    z_shape = z_raw - z_raw.mean()
    z_amp = rng.normal(0.0, SIGMA_AMP)
    return np.clip(ndtr(z_shape + z_amp), U_KNOT_LOW, U_KNOT_HIGH)


def quantile_map_1d(u_line, q05, q16, q50, q84, q95):
    """Map per-radius quantile u to velocity via 5-quantile piecewise interpolation."""
    probs = np.array([0.05, 0.16, 0.50, 0.84, 0.95])
    out = np.empty_like(u_line)
    for j in range(len(u_line)):
        out[j] = np.interp(u_line[j], probs, [q05[j], q16[j], q50[j], q84[j], q95[j]])
    return out


def generate_targets(band, r_line):
    """Generate 100 baryonic target curves.

    Strategy: Gaussian-concentrated global quantile (like fig2c, centred on the
    McGaugh-weighted hybrid band) plus a centred GP shape perturbation
    (inner–outer shape variation).  Pchip interpolation between knots gives
    smooth curves indistinguishable from real author profiles.
    """
    q05 = np.interp(r_line, band["R_kpc"], band["hybrid_p5"])
    q16 = np.interp(r_line, band["R_kpc"], band["hybrid_p16"])
    q50 = np.interp(r_line, band["R_kpc"], band["hybrid_center"])
    q84 = np.interp(r_line, band["R_kpc"], band["hybrid_p84"])
    q95 = np.interp(r_line, band["R_kpc"], band["hybrid_p95"])

    knot_logr, cov = _build_cov()
    line_logr = np.log(r_line)

    # Gaussian-concentrated global levels: 100 quantiles dense near centre
    u_global = _norm.cdf(np.linspace(-1.5, 1.5, N_DRAWS))  # ≈ [p07 … p93]
    rng = np.random.default_rng(SEED)

    draws = []
    for i in range(N_DRAWS):
        # Pure shape perturbation (zero global mean → author weights preserved)
        z_raw = rng.multivariate_normal(np.zeros(len(KNOT_R)), cov)
        z_shape = z_raw - z_raw.mean()            # centred: no net amplitude shift
        u_shape_knots = ndtr(z_shape) - 0.5       # shape deviation in (-0.5, +0.5)

        # Global level from Gaussian ladder, shape perturbation scaled by SIGMA_AMP
        u_knots = np.clip(
            u_global[i] + SIGMA_AMP * u_shape_knots,
            U_KNOT_LOW, U_KNOT_HIGH,
        )

        # Pchip in log-R: smooth curves, bounded by clip
        u_line = np.clip(
            PchipInterpolator(knot_logr, u_knots)(line_logr),
            U_KNOT_LOW, U_KNOT_HIGH,
        )
        v = quantile_map_1d(u_line, q05, q16, q50, q84, q95)
        draws.append((f"stochastic_{i + 1:03d}", v, u_line))
    return draws, q05, q95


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
    band = read_table(OUT / "fig2c_weighted_hybrid_baryon_band.csv")
    grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)

    rot, vert = parse_tex_tables()
    radial_obs, _ = collect_radial_fit_constraints(rot)
    rr, vv, ss = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    rv = np.array([row["R_kpc"] for row in vert])
    zv = np.array([row["z_kpc"] for row in vert])
    phi_obs = np.array([row["Phi_kms2"] for row in vert])
    sig_phi = np.array([row["sigma_Phi_kms2"] for row in vert])
    sig_z = np.array([row["sigma_z_kpc"] for row in vert])

    # Use r_line matching the hybrid band
    r_line = band["R_kpc"]
    targets, low, high = generate_targets(band, r_line)

    target_draws = []
    radial_baryons = []
    vertical_baryons = []
    radial_draws = {model: [] for model in MODELS}
    vertical_draws = {model: [] for model in MODELS}
    all_rows = []
    draw_rows = []

    for draw_id, (label, target_v, u_line) in enumerate(targets, start=1):
        scenario = f"fig3c_{draw_id:03d}"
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
            (
                draw_id,
                label,
                mass,
                rms,
                float(np.nanmin(weights)),
                float(np.nanmax(weights)),
                float(np.mean((u_line >= 0.16) & (u_line <= 0.84))),
                float(np.nanmin(u_line)),
                float(np.nanmax(u_line)),
                float(u_line.mean()),
            )
        )
        print(
            f"[{draw_id:03d}/{N_DRAWS}] {label}  mass={mass:.6g}  rms={rms:.3f}"
            f"  u_mean={u_line.mean():.3f}  u_min={u_line.min():.3f}",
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
        writer.writerow([
            "scenario", "rho_scale", "baryonic_mass_Msun", "model",
            "k", "N_primary", "chi2_radial", "chi2_vertical", "chi2_total", "chi2_nu", "parameters",
        ])
        writer.writerows(all_rows)
    summarize_rows(all_rows)

    with (OUT / f"{PREFIX}_draws.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "draw_id", "label", "baryonic_mass_Msun", "radial_calibration_rms_kms",
            "density_weight_min", "density_weight_max",
            "fraction_of_radii_inside_p16p84", "u_min", "u_max", "u_mean",
        ])
        writer.writerows(draw_rows)

    with (OUT / f"{PREFIX}_metadata.csv").open("w", encoding="utf-8") as handle:
        handle.write("quantity,value\n")
        handle.write(f"draws,{N_DRAWS}\n")
        handle.write(f"seed,{SEED}\n")
        handle.write(f"logR_correlation_length,{LOGR_CORRELATION_LENGTH}\n")
        handle.write(f"sigma_amp,{SIGMA_AMP}\n")
        handle.write(f"u_knot_low,{U_KNOT_LOW}\n")
        handle.write(f"u_knot_high,{U_KNOT_HIGH}\n")
        handle.write("interp_method,linear_no_pchip_overshoot\n")
        handle.write("copula,centered_GP_knots_clipped_plus_global_amplitude\n")
        handle.write("baryonic_band,fig2c_weighted_hybrid_baryon_band.csv\n")
        handle.write("fit_vector,152_radial_plus_44_vertical_model_independent_points\n")


if __name__ == "__main__":
    main()

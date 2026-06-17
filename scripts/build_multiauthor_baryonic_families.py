"""Internal five-family, equally weighted baryonic MC50 analysis.

Five literature-informed baryonic density families receive equal prior
weight: McGaugh+Imig, Wang/Lian, McMillan (2017), de Salas et al. (2019)
model B2, and Barros et al. (2016) model MI.  Only baryonic components are
used; every dark-halo component in the source papers is excluded.

Each family contributes five antithetic pairs of smooth radial density
perturbations.  The perturbations preserve the family's vertical profile
while allowing the uncertainty to vary with Galactocentric radius.  The
result is an internal robustness calculation, not a posterior probability
distribution over Milky Way baryonic models.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import lsq_linear


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from build_fig2_consolidated_baryonic_models import fit_scenario, read_table, write_table
from build_fig2_consolidated_radialcal_hybrid import CSV_COLUMN, MODELS, params_to_dict
from build_qumond_calibrated_3d import (
    blend_outer,
    radial_speed,
    radial_v2,
    solve_newtonian,
)
from build_qumond_mcgaugh_imig_3d import build_density as build_mcgaugh_imig_density
from cylindrical_solver import make_grid
from make_fig2_radial_extended import collect_radial_fit_constraints
from run_comparisons import G, R_SUN, baryon_density, parse_tex_tables


OUT = ROOT / "outputs"
PREFIX = "fig2c_multiauthor"
SEED = 20260605
N_PER_FAMILY = 10
KNOT_R = np.array(
    [0.5, 1.0, 1.6, 2.5, 4.0, 6.5, 10.0, 16.0, 25.0, 40.0, 65.0, 100.0]
)
LOGR_CORRELATION_LENGTH = 0.72
R0_BARROS = 8.0
CONDITION_INNER_KPC = 25.0
CONDITION_OUTER_KPC = 60.0
CONDITION_ITERATIONS = 4


FAMILIES = (
    "McGaugh2018_Imig2025",
    "Wang2026_Lian2022",
    "McMillan2017",
    "deSalas2019_B2",
    "Barros2016_MI",
)

# Fractional density uncertainty used for the smooth within-family process.
# The outer term rises gradually because extrapolation of the accumulated
# baryonic mass dominates beyond the directly constrained stellar disc.
FAMILY_SIGMA_INNER_OUTER = {
    "McGaugh2018_Imig2025": (0.025, 0.18),
    "Wang2026_Lian2022": (0.035, 0.22),
    "McMillan2017": (0.040, 0.24),
    "deSalas2019_B2": (0.050, 0.28),
    "Barros2016_MI": (0.040, 0.25),
}

CALIBRATION_R = np.array(
    [0.0, 2.0, 4.0, 6.0, R_SUN, 10.0, 14.0, 20.0, 30.0, 45.0, 60.0, 70.0]
)
CALIBRATION_FIT_R = np.geomspace(1.0, 60.0, 140)
CALIBRATION_SIGMA_KMS = 0.75
CALIBRATION_SMOOTH_STRENGTH = 0.50


def safe_column(name):
    return CSV_COLUMN.get(name, name)


def sech2(x):
    return 1.0 / np.cosh(np.clip(x, -350.0, 350.0)) ** 2


def hernquist_density(R, z, mass, scale):
    r = np.sqrt(R * R + z * z)
    safe_r = np.maximum(r, 0.02)
    return mass * scale / (2.0 * math.pi * safe_r * (safe_r + scale) ** 3)


def double_exponential_density(R, z, mass, rd, zd):
    norm = mass / (4.0 * math.pi * zd * rd * rd)
    return norm * np.exp(-R / rd - np.abs(z) / zd)


def build_mcmillan2017_density(grid):
    """Baryon-only density from McMillan (2017), best-fit parameters."""
    R, z = np.meshgrid(grid.R, grid.z, indexing="ij")
    rho = np.zeros_like(R)
    for sigma0_pc2, rd, zd in (
        (896.0, 2.50, 0.300),
        (183.0, 3.02, 0.900),
    ):
        sigma0 = sigma0_pc2 * 1.0e6
        rho += sigma0 / (2.0 * zd) * np.exp(-R / rd - np.abs(z) / zd)
    safe_R = np.maximum(R, 1.0e-4)
    for sigma0_pc2, rd, rm, zd in (
        (53.1, 7.0, 4.0, 0.085),
        (2180.0, 1.5, 12.0, 0.045),
    ):
        sigma0 = sigma0_pc2 * 1.0e6
        rho += (
            sigma0
            / (4.0 * zd)
            * np.exp(-rm / safe_R - safe_R / rd)
            * sech2(z / (2.0 * zd))
        )
    rp = np.sqrt(R * R + (z / 0.5) ** 2)
    rho += (
        9.84e10
        / (1.0 + rp / 0.075) ** 1.8
        * np.exp(-(rp / 2.1) ** 2)
    )
    return rho


def build_desalas2019_b2_density(grid):
    """de Salas et al. (2019) baryonic model B2, equations 2--4."""
    R, z = np.meshgrid(grid.R, grid.z, indexing="ij")
    rho = hernquist_density(R, z, 1.55e10, 0.7)
    for mass, rd, zd in (
        (3.65e10, 2.35, 0.14),
        (7.0e7, 5.0, 0.10),
        (2.2e5, 3.3, 0.09),
        (1.3e9, 2.57, 0.08),
    ):
        rho += double_exponential_density(R, z, mass, rd, zd)

    mass_hi, rd_hi, zd_hi, rt_hi = 8.2e9, 18.24, 0.52, 2.75
    rho0_hi = mass_hi / (
        4.0
        * math.pi
        * zd_hi
        * rd_hi
        * (rt_hi + rd_hi)
        * math.exp(-rt_hi / rd_hi)
    )
    rho += rho0_hi * np.exp(-R / rd_hi - np.abs(z) / zd_hi)
    return rho


def barros_stellar_component(R, z, rd, rch, hz, sigma_sun_pc2):
    safe_R = np.maximum(R, 0.02)
    sigma = sigma_sun_pc2 * 1.0e6 * np.exp(
        -(safe_R - R0_BARROS) / rd
        - rch * (1.0 / safe_R - 1.0 / R0_BARROS)
    )
    return sigma / (2.0 * hz) * np.exp(-np.abs(z) / hz)


def barros_gas_component(R, z, rd, rch, zhalf, sigma_sun_pc2, power):
    safe_R = np.maximum(R, 0.02)
    sigma = sigma_sun_pc2 * 1.0e6 * np.exp(
        -(safe_R**power - R0_BARROS**power) / rd**power
        - rch**2 * (1.0 / safe_R**2 - 1.0 / R0_BARROS**2)
    )
    return sigma / (2.12 * zhalf) * np.exp(-(z / (1.18 * zhalf)) ** 2)


def build_barros2016_mi_density(grid):
    """Observation-based Barros et al. (2016) disc plus MI Hernquist bulge."""
    R, z = np.meshgrid(grid.R, grid.z, indexing="ij")
    rho = hernquist_density(R, z, 2.61e10, 0.44)
    rho += barros_stellar_component(R, z, 2.12, 2.07, 0.205, 30.2)
    rho += barros_stellar_component(R, z, 3.05, 0.0, 0.640, 7.0)
    rho += barros_gas_component(R, z, 9.50, 1.90, 0.180, 17.0, 1.5)
    rho += barros_gas_component(R, z, 1.48, 4.20, 0.100, 3.0, 1.0)
    return rho


def central_family_densities(grid):
    R, z = np.meshgrid(grid.R, grid.z, indexing="ij")
    mcgaugh, *_ = build_mcgaugh_imig_density(grid)
    return {
        "McGaugh2018_Imig2025": mcgaugh,
        "Wang2026_Lian2022": baryon_density(R, z),
        "McMillan2017": build_mcmillan2017_density(grid),
        "deSalas2019_B2": build_desalas2019_b2_density(grid),
        "Barros2016_MI": build_barros2016_mi_density(grid),
    }


def solve_baryonic_curve(grid, rho, r_line):
    mass, phi_n = solve_newtonian(grid, rho)
    inner = radial_speed(grid, phi_n, np.minimum(r_line, 60.0))
    outer = np.sqrt(G * mass / np.maximum(r_line, 1.0e-30))
    return mass, phi_n, blend_outer(r_line, inner, outer)


def smoothstep(values):
    values = np.clip(np.asarray(values, dtype=float), 0.0, 1.0)
    return values * values * (3.0 - 2.0 * values)


def conditioned_target(native_curve, common_curve, r_line):
    """Common inner baryons, smoothly releasing to the native outer branch."""
    release = smoothstep(
        (r_line - CONDITION_INNER_KPC)
        / (CONDITION_OUTER_KPC - CONDITION_INNER_KPC)
    )
    return (1.0 - release) * common_curve + release * native_curve


def calibration_hat_weights(radius):
    weights = []
    for index in range(CALIBRATION_R.size):
        values = np.zeros_like(CALIBRATION_R)
        values[index] = 1.0
        weights.append(np.interp(radius, CALIBRATION_R, values))
    return weights


def condition_density_to_target(grid, rho, r_line, target_curve):
    """Regularized Poisson calibration retaining the author's z profile."""
    target = PchipInterpolator(r_line, target_curve, extrapolate=True)(
        CALIBRATION_FIT_R
    )
    basis_rho = [
        radial_weight[:, None] * rho
        for radial_weight in calibration_hat_weights(grid.R)
    ]
    basis_phi = [solve_newtonian(grid, component)[1] for component in basis_rho]
    design = np.column_stack(
        [radial_v2(grid, phi, CALIBRATION_FIT_R) for phi in basis_phi]
    )
    sigma_v2 = np.maximum(2.0 * target * CALIBRATION_SIGMA_KMS, 1.0)
    rows = [design / sigma_v2[:, None]]
    values = [target * target / sigma_v2]

    smooth = np.zeros((CALIBRATION_R.size - 2, CALIBRATION_R.size))
    for row in range(CALIBRATION_R.size - 2):
        smooth[row, row : row + 3] = (
            CALIBRATION_SMOOTH_STRENGTH * np.array([1.0, -2.0, 1.0])
        )
    rows.append(smooth)
    values.append(np.zeros(smooth.shape[0]))

    result = lsq_linear(
        np.vstack(rows),
        np.concatenate(values),
        bounds=(np.full(CALIBRATION_R.size, 0.05), np.full(CALIBRATION_R.size, 4.0)),
        lsmr_tol="auto",
    )
    correction = PchipInterpolator(CALIBRATION_R, result.x, extrapolate=True)
    return np.clip(correction(grid.R), 0.05, 4.0)[:, None] * rho


def fractional_sigma(family, radius):
    inner, outer = FAMILY_SIGMA_INNER_OUTER[family]
    x = np.clip((np.asarray(radius) - 15.0) / 85.0, 0.0, 1.0)
    taper = x * x * (3.0 - 2.0 * x)
    return inner + (outer - inner) * taper


def correlated_standard_normal(rng):
    logr = np.log(KNOT_R)
    dist = logr[:, None] - logr[None, :]
    cov = np.exp(-0.5 * (dist / LOGR_CORRELATION_LENGTH) ** 2)
    cov += 1.0e-8 * np.eye(len(KNOT_R))
    return rng.multivariate_normal(np.zeros(len(KNOT_R)), cov)


def family_density_draws(grid, family, rho_center, rng):
    """Five antithetic pairs; pairwise arithmetic mean equals the centre."""
    knot_logr = np.log(KNOT_R)
    line_logr = np.log(np.maximum(grid.R, KNOT_R[0]))
    sigma = fractional_sigma(family, grid.R)
    draws = []
    for pair_id in range(1, N_PER_FAMILY // 2 + 1):
        z_knots = correlated_standard_normal(rng)
        z_line = PchipInterpolator(knot_logr, z_knots, extrapolate=True)(line_logr)
        z_line = np.clip(z_line, -2.25, 2.25)
        delta = np.clip(sigma * z_line, -0.55, 0.55)
        draws.append((pair_id, "minus", rho_center * (1.0 - delta[:, None])))
        draws.append((pair_id, "plus", rho_center * (1.0 + delta[:, None])))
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


def build_targets(grid, r_line):
    native_centers = central_family_densities(grid)
    rng = np.random.default_rng(SEED)
    center_rows = []
    draw_specs = []
    native_curves = {}
    center_curves = {}
    common_mass, _common_phi, common_curve = solve_baryonic_curve(
        grid, native_centers["McGaugh2018_Imig2025"], r_line
    )
    conditioned_centers = {}
    for family in FAMILIES:
        native_mass, _native_phi, native_curve = solve_baryonic_curve(
            grid, native_centers[family], r_line
        )
        native_curves[family] = native_curve
        if family == "McGaugh2018_Imig2025":
            rho_center = native_centers[family]
        else:
            target = conditioned_target(native_curve, common_curve, r_line)
            rho_center = condition_density_to_target(
                grid, native_centers[family], r_line, target
            )
        conditioned_centers[family] = rho_center
        mass, _phi, curve = solve_baryonic_curve(grid, rho_center, r_line)
        center_curves[family] = curve
        center_rows.append((family, native_mass, mass))
        for pair_id, sign, rho in family_density_draws(
            grid, family, rho_center, rng
        ):
            draw_specs.append((family, pair_id, sign, rho))

    with (OUT / f"{PREFIX}_central_curves.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "R_kpc",
                *[f"{name}_native" for name in FAMILIES],
                *[f"{name}_conditioned" for name in FAMILIES],
            ]
        )
        for row in zip(
            r_line,
            *(native_curves[name] for name in FAMILIES),
            *(center_curves[name] for name in FAMILIES),
        ):
            writer.writerow([f"{float(value):.9g}" for value in row])
    with (OUT / f"{PREFIX}_central_masses.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "family",
                "native_grid_baryonic_mass_Msun",
                "conditioned_grid_baryonic_mass_Msun",
            ]
        )
        writer.writerows(center_rows)
    return draw_specs, center_curves


def run_analysis(targets_only=False):
    OUT.mkdir(exist_ok=True)
    grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
    envelope = read_table(OUT / "fig3b_mc20_true3d_baryonic_mass_envelope.csv")
    r_line = envelope["R_kpc"]
    draw_specs, center_curves = build_targets(grid, r_line)

    target_curves = []
    draw_metadata = []
    for draw_id, (family, pair_id, sign, rho) in enumerate(draw_specs, start=1):
        mass, _phi, curve = solve_baryonic_curve(grid, rho, r_line)
        target_curves.append(curve)
        draw_metadata.append((draw_id, family, pair_id, sign, mass))
        print(
            f"[target {draw_id:02d}/50] {family} pair={pair_id} {sign} "
            f"mass={mass:.6g}",
            flush=True,
        )
    target_curves = np.asarray(target_curves)
    write_percentiles(
        OUT / f"{PREFIX}_target_percentiles.csv",
        {"R_kpc": r_line},
        {"Baryonic target": target_curves},
    )
    with (OUT / f"{PREFIX}_draws.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["draw_id", "family", "pair_id", "antithetic_sign", "baryonic_mass_Msun"]
        )
        writer.writerows(draw_metadata)

    if targets_only:
        return

    rot, vert = parse_tex_tables()
    radial_obs, _ = collect_radial_fit_constraints(rot)
    rr, vv, ss = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    rv = np.array([row["R_kpc"] for row in vert])
    zv = np.array([row["z_kpc"] for row in vert])
    phi_obs = np.array([row["Phi_kms2"] for row in vert])
    sig_phi = np.array([row["sigma_Phi_kms2"] for row in vert])
    sig_z = np.array([row["sigma_z_kpc"] for row in vert])

    all_rows = []
    radial_baryons = []
    vertical_baryons = []
    radial_draws = {model: [] for model in MODELS}
    vertical_draws = {model: [] for model in MODELS}
    for draw_id, ((family, pair_id, sign, rho), target_v) in enumerate(
        zip(draw_specs, target_curves), start=1
    ):
        scenario = f"mc50_multi_{draw_id:02d}"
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
        radial_baryons.append(radial["Baryonic_3D"])
        vertical_baryons.append(vertical["Baryonic_3D"])
        for model in MODELS:
            radial_draws[model].append(radial[model])
            vertical_draws[model].append(vertical[model])
        all_rows.extend(rows)
        print(
            f"[refit {draw_id:02d}/50] {family} pair={pair_id} {sign}",
            flush=True,
        )

    radial_baryons = np.asarray(radial_baryons)
    vertical_baryons = np.asarray(vertical_baryons)
    radial_draws = {key: np.asarray(value) for key, value in radial_draws.items()}
    vertical_draws = {key: np.asarray(value) for key, value in vertical_draws.items()}
    radial_values = {"Baryonic reconstructed": radial_baryons}
    radial_values.update(radial_draws)
    vertical_values = {"Baryonic reconstructed": vertical_baryons}
    vertical_values.update(vertical_draws)
    write_percentiles(
        OUT / f"{PREFIX}_radial_percentiles.csv",
        {"R_kpc": r_line},
        radial_values,
    )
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

    with (OUT / f"{PREFIX}_metadata.csv").open("w", encoding="utf-8") as handle:
        handle.write("quantity,value\n")
        handle.write("draws,50\n")
        handle.write(f"families,{';'.join(FAMILIES)}\n")
        handle.write("draws_per_family,10\n")
        handle.write("family_prior_weight,0.2_each\n")
        handle.write(f"seed,{SEED}\n")
        handle.write(
            "within_family_sampling,5_antithetic_Gaussian_process_pairs_"
            "multiplying_each_author_density_in_R\n"
        )
        handle.write(f"logR_correlation_length,{LOGR_CORRELATION_LENGTH:.8g}\n")
        handle.write(
            f"common_inner_conditioning_kpc,0_to_{CONDITION_INNER_KPC:.8g}\n"
        )
        handle.write(
            f"conditioning_release_kpc,{CONDITION_INNER_KPC:.8g}_to_"
            f"{CONDITION_OUTER_KPC:.8g}\n"
        )
        handle.write(
            "conditioning_reference,McGaugh2018_Imig2025_common_inner_"
            "baryonic_response\n"
        )
        handle.write("dark_halo_components,excluded_from_all_families\n")
        handle.write(
            "fit_vector,152_radial_plus_44_vertical_model_independent_points\n"
        )
        handle.write("status,promoted_reproducibility_input_for_fig2c_candidate\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--targets-only",
        action="store_true",
        help="Build central curves and the MC50 baryonic target band without gravity-model refits.",
    )
    args = parser.parse_args()
    run_analysis(targets_only=args.targets_only)


if __name__ == "__main__":
    main()

"""True-3D radial-calibrated baryonic envelope for Fig. 3b.

The previous ``mc20_true3d`` branch used a globally scaled
McGaugh+Imig density.  That is internally coherent, but it does not preserve
the radial baryonic curve used in the older Fig. 3 around 40--100 kpc.

This diagnostic instead treats the adopted McGaugh/hybrid radial baryonic
curve as the lower envelope and constructs twenty smooth target curves up to
the estimated p95 branch.  For each target curve we solve a regularised
three-dimensional density calibration, then refit all gravity models.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import lsq_linear

from build_fig2_consolidated_baryonic_models import fit_scenario, read_table, write_table
from build_qumond_calibrated_3d import radial_speed, radial_v2, solve_newtonian
from build_qumond_imig2025_3d import imig_stellar_density
from cylindrical_solver import make_grid
from make_fig2_radial_extended import collect_radial_fit_constraints
from run_comparisons import R_SUN, bulge_density, gas_density, parse_tex_tables


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
N_DRAWS = 20
CONTROL_R = np.array([0.0, 2.0, 4.0, 6.0, R_SUN, 10.0, 14.0, 20.0, 30.0, 45.0, 60.0, 70.0])
FIT_R = np.geomspace(1.0, 60.0, 140)
SIGMA_TARGET_KMS = 2.5
SIGMA_SOLAR_WEIGHT = 0.25
SIGMA_OUTER_WEIGHT = 0.45
SMOOTH_STRENGTH = 2.0
MODELS = (
    "QUMOND simple 3D",
    "QUMOND standard 3D",
    "STVG",
    "CDM NFW",
    "CDM Einasto",
    "HMG anis. s>1",
)
CSV_COLUMN = {
    "QUMOND standard 3D": "QUMOND_standard_3D",
    "QUMOND simple 3D": "QUMOND_simple_3D",
    "STVG": "STVG",
    "CDM NFW": "CDM_NFW",
    "CDM Einasto": "CDM_Einasto",
    "HMG anis. s>1": "HMG_anis_s1",
}


def hat_weights(rr):
    weights = []
    for index in range(CONTROL_R.size):
        values = np.zeros_like(CONTROL_R)
        values[index] = 1.0
        weights.append(np.interp(rr, CONTROL_R, values))
    return weights


def interpolation_row(radius):
    return np.array([np.interp(radius, CONTROL_R, column) for column in np.eye(CONTROL_R.size)])


def calibrate_imig_density(grid, target_r, target_v):
    rr, zz = np.meshgrid(grid.R, grid.z, indexing="ij")
    stellar, _stellar_mass, _population_count = imig_stellar_density(grid, tapered=True)
    fixed = gas_density(rr, zz, True) + gas_density(rr, zz, False) + bulge_density(rr, zz)
    target = PchipInterpolator(target_r, target_v, extrapolate=True)(FIT_R)
    _, phi_fixed = solve_newtonian(grid, fixed)
    basis_rho = [hat * stellar for hat in hat_weights(rr)]
    basis_phi = [solve_newtonian(grid, rho)[1] for rho in basis_rho]
    design = np.column_stack([radial_v2(grid, phi, FIT_R) for phi in basis_phi])
    rhs = target * target - radial_v2(grid, phi_fixed, FIT_R)
    sigma_v2 = np.maximum(2.0 * target * SIGMA_TARGET_KMS, 1.0)
    rows = [design / sigma_v2[:, None]]
    values = [rhs / sigma_v2]

    smooth = np.zeros((CONTROL_R.size - 2, CONTROL_R.size))
    for row in range(CONTROL_R.size - 2):
        smooth[row, row : row + 3] = SMOOTH_STRENGTH * np.array([1.0, -2.0, 1.0])
    rows.append(smooth)
    values.append(np.zeros(smooth.shape[0]))

    solar = interpolation_row(R_SUN)
    rows.append(solar[None, :] / SIGMA_SOLAR_WEIGHT)
    values.append(np.array([1.0 / SIGMA_SOLAR_WEIGHT]))
    for radius in (60.0, 70.0):
        outer = interpolation_row(radius)
        rows.append(outer[None, :] / SIGMA_OUTER_WEIGHT)
        values.append(np.array([1.0 / SIGMA_OUTER_WEIGHT]))

    result = lsq_linear(
        np.vstack(rows),
        np.concatenate(values),
        bounds=(np.full(CONTROL_R.size, 0.15), np.full(CONTROL_R.size, 5.0)),
        lsmr_tol="auto",
    )
    correction = PchipInterpolator(CONTROL_R, result.x, extrapolate=True)
    rho = np.clip(correction(rr), 0.15, 5.0) * stellar + fixed
    mass, phi_n = solve_newtonian(grid, rho)
    current = radial_speed(grid, phi_n, FIT_R)
    rms = float(np.sqrt(np.mean((current - target) ** 2)))
    return rho, mass, result.x, rms


def safe_column(name):
    return CSV_COLUMN.get(name, name)


def write_percentiles(path, coordinate, values_by_name):
    fields = list(coordinate)
    for name in values_by_name:
        fields.extend(
            [f"{safe_column(name)}_p16", f"{safe_column(name)}_p50", f"{safe_column(name)}_p84", f"{safe_column(name)}_p95"]
        )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        n = len(next(iter(coordinate.values())))
        for i in range(n):
            row = [coordinate[key][i] for key in coordinate]
            for values in values_by_name.values():
                row.extend(np.percentile(values[:, i], [16, 50, 84, 95]))
            writer.writerow([f"{float(x):.9g}" for x in row])


def append_baryon_minmax(path, bary_draws):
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


def params_to_dict(text):
    out = {}
    for item in str(text).split(";"):
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        try:
            out[key] = float(value)
        except ValueError:
            pass
    return out


def main():
    OUT.mkdir(exist_ok=True)
    grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
    target_low = read_table(OUT / "fig2_hybrid_baryonic_vn.csv")
    r_line = target_low["R_kpc"]
    low_v = target_low["vN_kms"]
    mcgaugh_high = read_table(OUT / "fig3b_mc20_true3d_radial_percentiles.csv")
    high_v = np.interp(r_line, mcgaugh_high["R_kpc"], mcgaugh_high["Baryonic_baseline_p95"])
    high_v = np.maximum(high_v, low_v)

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
        target_v = (1.0 - q) * low_v + q * high_v
        rho, mass, weights, rms = calibrate_imig_density(grid, r_line, target_v)
        scenario = f"radcal_{draw_id:02d}"
        radial, vertical, rows = fit_scenario(
            scenario, 1.0, grid, rho, r_line, rr, vv, ss,
            rot, vert, rv, zv, phi_obs, sig_phi, sig_z
        )
        radial["Baryonic_3D"] = radial.pop("Newtonian_mcgaugh_imig")
        write_table(OUT / f"fig3b_mc20_radcal_{scenario}_radial.csv", radial)
        write_table(OUT / f"fig3b_mc20_radcal_{scenario}_vertical.csv", vertical)
        bary_draws.append(radial["Baryonic_3D"])
        for model in MODELS:
            radial_draws[model].append(radial[model])
            vertical_draws[model].append(vertical[model])
        all_rows.extend(rows)
        draw_rows.append((draw_id, q, mass, rms, float(weights.min()), float(weights.max())))

    radial_draws = {key: np.asarray(value) for key, value in radial_draws.items()}
    vertical_draws = {key: np.asarray(value) for key, value in vertical_draws.items()}
    bary_draws = np.asarray(bary_draws)
    radial_values = {"Baryonic baseline": bary_draws}
    radial_values.update(radial_draws)
    radial_path = OUT / "fig3b_mc20_radcal_radial_percentiles.csv"
    write_percentiles(radial_path, {"R_kpc": r_line}, radial_values)
    append_baryon_minmax(radial_path, bary_draws)
    write_percentiles(
        OUT / "fig3b_mc20_radcal_vertical_percentiles.csv",
        {"R_kpc": rv, "z_kpc": zv},
        vertical_draws,
    )

    with (OUT / "fig3b_mc20_radcal_summary.csv").open("w", encoding="utf-8") as handle:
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
    with (OUT / "fig3b_mc20_radcal_stats_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "quantity", "p16", "p50", "p84", "p95"])
        for model in MODELS:
            writer.writerow([model, "chi2_nu", *[f"{x:.9g}" for x in np.percentile(stats[model], [16, 50, 84, 95])]])
            for key, values in sorted(params[model].items()):
                writer.writerow([model, key, *[f"{x:.9g}" for x in np.percentile(values, [16, 50, 84, 95])]])

    with (OUT / "fig3b_mc20_radcal_draws.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["draw_id", "q_envelope", "baryonic_mass_Msun", "rms_vN_fit_kms", "min_stellar_weight", "max_stellar_weight"])
        writer.writerows(draw_rows)

    with (OUT / "fig3b_mc20_radcal_metadata.csv").open("w", encoding="utf-8") as handle:
        handle.write("quantity,value\n")
        handle.write(f"draws,{N_DRAWS}\n")
        handle.write("draw_distribution,equally_spaced_between_fig3_hybrid_McGaugh_low_and_estimated_p95\n")
        handle.write("method,radial_target_calibrated_3D_density_solve_and_model_refit_per_draw\n")
        handle.write("low_branch,fig2_hybrid_baryonic_vN_old_Fig3_shape\n")
        handle.write("high_branch,estimated_McGaugh_Imig_p95_radial_target\n")
        handle.write("stellar_vertical_closure,Imig2025_population_resolved_tapered_shape\n")
        handle.write("fixed_components,Wang2026_gas_plus_bulge_shapes_only_not_outer_radial_normalisation_driver\n")


if __name__ == "__main__":
    main()


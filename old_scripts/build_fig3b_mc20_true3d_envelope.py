"""True-3D baryonic envelope propagation for Fig. 3b.

This script is deliberately heavier than the cached MC100 diagnostic.  It
constructs 20 coherent McGaugh+Imig three-dimensional baryonic densities
between the McGaugh+Imig p16 branch and an estimated p95 branch.  Each density
is passed through the Newtonian/QUMOND/STVG/CDM/HMG machinery and the
adjustable models are refitted on the same radial--vertical data vector.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from build_fig3b_baryonic_envelope_models import fit_scenario, monte_carlo_scales, read_table, write_table
from build_qumond_mcgaugh_imig_3d import build_density
from cylindrical_solver import make_grid
from make_fig2_radial_extended import collect_radial_fit_constraints
from run_comparisons import parse_tex_tables


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
N_DRAWS = 20
P95_FACTOR = (0.95 - 0.50) / (0.84 - 0.50)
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


def branch_scale(q, scales):
    p16 = scales["p16"]
    p50 = scales["p50"]
    p84 = scales["p84"]
    p95 = p50 + P95_FACTOR * (p84 - p50)
    q = float(q)
    scale = (1.0 - q) * p16 + q * p95
    return "mcgaugh_p16_to_estimated_p95", q, scale


def density_for_q(q, rho_mcgaugh_imig, scales):
    segment, t, scale = branch_scale(q, scales)
    return scale * rho_mcgaugh_imig, scale, segment


def safe_column(name):
    return CSV_COLUMN.get(name, name)


def write_percentiles(path, coordinate, values_by_name):
    fields = list(coordinate)
    for name in values_by_name:
        fields.extend([f"{safe_column(name)}_p16", f"{safe_column(name)}_p50", f"{safe_column(name)}_p84", f"{safe_column(name)}_p95"])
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
    text = str(text)
    if text == "fixed":
        return {}
    out = {}
    for item in text.split(";"):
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
    _draws, scales = monte_carlo_scales()
    grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
    rho_mcgaugh_imig, *_ = build_density(grid)

    rot, vert = parse_tex_tables()
    radial_obs, _ = collect_radial_fit_constraints(rot)
    rr, vv, ss = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    rv = np.array([row["R_kpc"] for row in vert])
    zv = np.array([row["z_kpc"] for row in vert])
    phi_obs = np.array([row["Phi_kms2"] for row in vert])
    sig_phi = np.array([row["sigma_Phi_kms2"] for row in vert])
    sig_z = np.array([row["sigma_z_kpc"] for row in vert])
    r_line = read_table(OUT / "fig2_hybrid_baryonic_vn.csv")["R_kpc"]

    q_values = np.linspace(0.0, 1.0, N_DRAWS)
    all_rows = []
    draw_rows = []
    radial_draws = {model: [] for model in MODELS}
    vertical_draws = {model: [] for model in MODELS}
    bary_draws = []

    for draw_id, q in enumerate(q_values, start=1):
        rho, scale, segment = density_for_q(float(q), rho_mcgaugh_imig, scales)
        scenario = f"mc20_{draw_id:02d}"
        radial, vertical, rows = fit_scenario(
            scenario, 1.0, grid, rho, r_line, rr, vv, ss,
            rot, vert, rv, zv, phi_obs, sig_phi, sig_z
        )
        radial["Baryonic_3D"] = radial.pop("Newtonian_mcgaugh_imig")
        write_table(OUT / f"fig3b_mc20_true3d_{scenario}_radial.csv", radial)
        write_table(OUT / f"fig3b_mc20_true3d_{scenario}_vertical.csv", vertical)
        bary_draws.append(radial["Baryonic_3D"])
        for model in MODELS:
            radial_draws[model].append(radial[model])
            vertical_draws[model].append(vertical[model])
        for row in rows:
            all_rows.append(row)
        draw_rows.append((draw_id, q, segment, scale))

    radial_draws = {key: np.asarray(value) for key, value in radial_draws.items()}
    vertical_draws = {key: np.asarray(value) for key, value in vertical_draws.items()}
    bary_draws = np.asarray(bary_draws)
    radial_values = {"Baryonic baseline": bary_draws}
    radial_values.update(radial_draws)
    radial_path = OUT / "fig3b_mc20_true3d_radial_percentiles.csv"
    write_percentiles(radial_path, {"R_kpc": r_line}, radial_values)
    append_baryon_minmax(radial_path, bary_draws)
    write_percentiles(
        OUT / "fig3b_mc20_true3d_vertical_percentiles.csv",
        {"R_kpc": rv, "z_kpc": zv},
        vertical_draws,
    )

    with (OUT / "fig3b_mc20_true3d_summary.csv").open("w", encoding="utf-8") as handle:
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
    with (OUT / "fig3b_mc20_true3d_stats_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "quantity", "p16", "p50", "p84", "p95"])
        for model in MODELS:
            writer.writerow([model, "chi2_nu", *[f"{x:.9g}" for x in np.percentile(stats[model], [16, 50, 84, 95])]])
            for key, values in sorted(params[model].items()):
                writer.writerow([model, key, *[f"{x:.9g}" for x in np.percentile(values, [16, 50, 84, 95])]])

    with (OUT / "fig3b_mc20_true3d_draws.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["draw_id", "q_envelope", "segment", "mcgaugh_imig_scale"])
        writer.writerows(draw_rows)

    inside = bool(np.all(bary_draws >= np.min(bary_draws, axis=0)[None, :] - 1e-10) and np.all(bary_draws <= np.max(bary_draws, axis=0)[None, :] + 1e-10))
    with (OUT / "fig3b_mc20_true3d_metadata.csv").open("w", encoding="utf-8") as handle:
        handle.write("quantity,value\n")
        handle.write(f"draws,{N_DRAWS}\n")
        handle.write("draw_distribution,equally_spaced_between_McGaugh_Imig_p16_and_estimated_p95\n")
        handle.write("method,full_3D_density_solve_and_model_refit_per_draw\n")
        handle.write("low_branch,McGaugh_Imig_p16_3D_density\n")
        handle.write("high_branch,estimated_McGaugh_Imig_p95_density\n")
        handle.write(f"p95_estimation_factor_from_p50_to_p84,{P95_FACTOR:.9g}\n")
        handle.write(f"all_baryonic_curves_inside_own_absolute_minmax,{inside}\n")


if __name__ == "__main__":
    main()

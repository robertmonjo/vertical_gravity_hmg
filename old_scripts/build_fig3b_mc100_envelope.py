"""Monte Carlo propagation of the Fig. 3b baryonic-model envelope.

This fast internal audit samples 100 curves inside the total baryonic
envelope.  Sixty-eight draws are restricted to the statistical McGaugh+Imig
p16--p84 band, while thirty-two explore the wider Wang/Lian-low to estimated
p95 systematic envelope.  Twenty of those wide draws are evenly spaced across
the absolute envelope.  Model curves and fitted parameters are interpolated
between already solved/refitted coherent branches, so this is a cached
Monte-Carlo propagation, not 100 new Poisson solves.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
P95_FACTOR = (0.95 - 0.50) / (0.84 - 0.50)
MODELS = [
    "QUMOND standard 3D",
    "QUMOND simple 3D",
    "STVG",
    "CDM NFW",
    "CDM Einasto",
    "HMG anis. s>1",
]
CSV_COLUMN = {
    "QUMOND standard 3D": "QUMOND_standard_3D",
    "QUMOND simple 3D": "QUMOND_simple_3D",
    "STVG": "STVG",
    "CDM NFW": "CDM_NFW",
    "CDM Einasto": "CDM_Einasto",
    "HMG anis. s>1": "HMG_anis_s1",
}
BRANCH_FILES = {
    "low": ("fig3b_wang_lian_low_radial.csv", "fig3b_wang_lian_low_vertical.csv", "fig3b_wang_lian_low_summary.csv", "Newtonian_wang_lian_low"),
    "p16": ("fig3b_baryonic_envelope_p16_radial.csv", "fig3b_baryonic_envelope_p16_vertical.csv", "fig3b_baryonic_envelope_summary.csv", "Newtonian_mcgaugh_imig"),
    "p50": ("fig3b_baryonic_envelope_p50_radial.csv", "fig3b_baryonic_envelope_p50_vertical.csv", "fig3b_baryonic_envelope_summary.csv", "Newtonian_mcgaugh_imig"),
    "p84": ("fig3b_baryonic_envelope_p84_radial.csv", "fig3b_baryonic_envelope_p84_vertical.csv", "fig3b_baryonic_envelope_summary.csv", "Newtonian_mcgaugh_imig"),
}


def read_table(path: Path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def branch_summary(name):
    radial_file, vertical_file, summary_file, bary_col = BRANCH_FILES[name]
    radial = read_table(OUT / radial_file)
    vertical = read_table(OUT / vertical_file)
    rows = read_table(OUT / summary_file)
    if name in ("p16", "p50", "p84"):
        rows = rows[np.array([str(row["scenario"]) == name for row in rows])]
    return radial, vertical, rows, bary_col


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


def interp_arrays(a, b, t):
    return (1.0 - t) * np.asarray(a, dtype=float) + t * np.asarray(b, dtype=float)


def branch_value(branches, branch, table_kind, column):
    if branch == "p95":
        p50 = branch_value(branches, "p50", table_kind, column)
        p84 = branch_value(branches, "p84", table_kind, column)
        return p50 + P95_FACTOR * (p84 - p50)
    table = branches[branch][0 if table_kind == "radial" else 1]
    return table[column]


def branch_names_for_envelope():
    return ("low", "p16", "p50", "p84", "p95")


def baryon_column_for_branch(branch):
    if branch == "p95":
        return BRANCH_FILES["p84"][3]
    return BRANCH_FILES[branch][3]


def interpolate_branch(branches, q, table_kind, column):
    # q in [0, 1].  The wider systematic interval spans low--estimated p95,
    # with p16, p50 and p84 as internal landmarks.
    knots = [0.0, 0.16, 0.50, 0.84, 0.95, 1.0]
    names = ["low", "p16", "p50", "p84", "p95", "p95"]
    if q <= knots[1]:
        lo, hi, t = names[0], names[1], (q - knots[0]) / (knots[1] - knots[0])
    elif q <= knots[2]:
        lo, hi, t = names[1], names[2], (q - knots[1]) / (knots[2] - knots[1])
    elif q <= knots[3]:
        lo, hi, t = names[2], names[3], (q - knots[2]) / (knots[3] - knots[2])
    elif q <= knots[4]:
        lo, hi, t = names[3], names[4], (q - knots[3]) / (knots[4] - knots[3])
    else:
        lo, hi, t = names[4], names[5], 0.0
    return interp_arrays(branch_value(branches, lo, table_kind, column), branch_value(branches, hi, table_kind, column), t)


def summary_entry(summary_by_branch, branch, model):
    if branch != "p95":
        return summary_by_branch[branch][model]
    p50 = summary_by_branch["p50"][model]
    p84 = summary_by_branch["p84"][model]
    out = {
        "chi2_nu": p50["chi2_nu"] + P95_FACTOR * (p84["chi2_nu"] - p50["chi2_nu"]),
        "params": {},
    }
    for key in set(p50["params"]) & set(p84["params"]):
        out["params"][key] = p50["params"][key] + P95_FACTOR * (p84["params"][key] - p50["params"][key])
    return out


def interpolate_summary(summary_by_branch, q, model):
    knots = [0.0, 0.16, 0.50, 0.84, 0.95, 1.0]
    names = ["low", "p16", "p50", "p84", "p95", "p95"]
    if q <= knots[1]:
        lo, hi, t = names[0], names[1], (q - knots[0]) / (knots[1] - knots[0])
    elif q <= knots[2]:
        lo, hi, t = names[1], names[2], (q - knots[1]) / (knots[2] - knots[1])
    elif q <= knots[3]:
        lo, hi, t = names[2], names[3], (q - knots[2]) / (knots[3] - knots[2])
    elif q <= knots[4]:
        lo, hi, t = names[3], names[4], (q - knots[3]) / (knots[4] - knots[3])
    else:
        lo, hi, t = names[4], names[5], 0.0
    a = summary_entry(summary_by_branch, lo, model)
    b = summary_entry(summary_by_branch, hi, model)
    out = {"chi2_nu": (1.0 - t) * a["chi2_nu"] + t * b["chi2_nu"]}
    keys = set(a["params"]) | set(b["params"])
    for key in keys:
        if key in a["params"] and key in b["params"]:
            out[key] = (1.0 - t) * a["params"][key] + t * b["params"][key]
    return out


def write_percentile_table(path, coordinate, data):
    fields = list(coordinate)
    for name in data:
        fields.extend([f"{name}_p16", f"{name}_p50", f"{name}_p84", f"{name}_p95"])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        n = len(next(iter(coordinate.values())))
        for i in range(n):
            row = [coordinate[key][i] for key in coordinate]
            for name, values in data.items():
                p = np.percentile(values[:, i], [16, 50, 84, 95])
                row.extend(p)
            writer.writerow([f"{float(x):.9g}" for x in row])


def append_baryonic_absolute_envelope(path, branches):
    """Append the deterministic low--high baryonic envelope to the radial table.

    The stochastic p16--p84 interval is useful for the MC distribution, but
    the plotted baryonic baseline interval requested for Fig. 3b is the total
    documented max--min envelope.  Its lower edge must include the literal
    Wang/Lian-low branch even if no random draw lands exactly at q=0.
    """
    table = read_table(path)
    branch_values = np.vstack([
        branch_value(branches, name, "radial", baryon_column_for_branch(name))
        for name in branch_names_for_envelope()
    ])
    low = np.min(branch_values, axis=0)
    high = np.max(branch_values, axis=0)
    fields = list(table.dtype.names) + ["Baryonic baseline_min", "Baryonic baseline_max"]
    rows = []
    for i in range(len(table)):
        rows.append([table[name][i] for name in table.dtype.names] + [min(low[i], high[i]), max(low[i], high[i])])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for row in rows:
            writer.writerow([f"{float(x):.9g}" for x in row])


def main():
    branches = {name: branch_summary(name) for name in BRANCH_FILES}
    summary_by_branch = {}
    for name, (_radial, _vertical, rows, _bary_col) in branches.items():
        summary_by_branch[name] = {}
        for row in np.atleast_1d(rows):
            model = str(row["model"])
            summary_by_branch[name][model] = {
                "chi2_nu": float(row["chi2_nu"]),
                "params": params_to_dict(row["parameters"]),
            }

    rng = np.random.default_rng(20260601)
    q_core = rng.uniform(0.16, 0.84, 68)
    q_wide_grid = np.linspace(0.0, 1.0, 20)
    q_wide_random = rng.uniform(0.0, 1.0, 12)
    q_all = np.concatenate([q_core, q_wide_grid, q_wide_random])
    classes = np.array(
        ["core68"] * q_core.size
        + ["wide_grid20"] * q_wide_grid.size
        + ["wide_random12"] * q_wide_random.size
    )
    order = rng.permutation(q_all.size)
    q_all = q_all[order]
    classes = classes[order]

    radial0 = branches["p50"][0]
    vertical0 = branches["p50"][1]
    radial_draws = {model: [] for model in MODELS}
    vertical_draws = {model: [] for model in MODELS}
    bary_draws = []
    stat_rows = []
    for draw_id, q in enumerate(q_all, start=1):
        bary_draws.append(interpolate_baryon(branches, q))
        for model in MODELS:
            radial_draws[model].append(interpolate_branch(branches, q, "radial", CSV_COLUMN[model]))
            vertical_draws[model].append(interpolate_branch(branches, q, "vertical", CSV_COLUMN[model]))
            stat = interpolate_summary(summary_by_branch, q, model)
            stat_rows.append((draw_id, q, model, stat))

    radial_draws = {key: np.asarray(value) for key, value in radial_draws.items()}
    vertical_draws = {key: np.asarray(value) for key, value in vertical_draws.items()}
    bary_draws = np.asarray(bary_draws)
    bary_branch_values = np.vstack([
        branch_value(branches, name, "radial", baryon_column_for_branch(name))
        for name in branch_names_for_envelope()
    ])
    bary_abs_min = np.min(bary_branch_values, axis=0)
    bary_abs_max = np.max(bary_branch_values, axis=0)
    bary_inside_absolute_envelope = bool(
        np.all(bary_draws >= bary_abs_min[None, :] - 1.0e-10)
        and np.all(bary_draws <= bary_abs_max[None, :] + 1.0e-10)
    )

    radial_data = {"Baryonic baseline": bary_draws}
    radial_data.update(radial_draws)
    write_percentile_table(
        OUT / "fig3b_mc100_radial_percentiles.csv",
        {"R_kpc": radial0["R_kpc"]},
        radial_data,
    )
    append_baryonic_absolute_envelope(OUT / "fig3b_mc100_radial_percentiles.csv", branches)
    write_percentile_table(
        OUT / "fig3b_mc100_vertical_percentiles.csv",
        {"R_kpc": vertical0["R_kpc"], "z_kpc": vertical0["z_kpc"]},
        vertical_draws,
    )

    with (OUT / "fig3b_mc100_draws.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["draw_id", "q_envelope", "class"])
        for i, (q, draw_class) in enumerate(zip(q_all, classes), start=1):
            writer.writerow([i, f"{q:.9g}", draw_class])

    by_model = {model: [] for model in MODELS}
    by_param = {model: {} for model in MODELS}
    for _draw_id, _q, model, stat in stat_rows:
        by_model[model].append(stat["chi2_nu"])
        for key, value in stat.items():
            if key == "chi2_nu":
                continue
            by_param[model].setdefault(key, []).append(value)
    with (OUT / "fig3b_mc100_stats_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "quantity", "p16", "p50", "p84", "p95"])
        for model in MODELS:
            p = np.percentile(by_model[model], [16, 50, 84, 95])
            writer.writerow([model, "chi2_nu", *[f"{x:.9g}" for x in p]])
            for key, values in sorted(by_param[model].items()):
                if len(values) < 2:
                    continue
                p = np.percentile(values, [16, 50, 84, 95])
                writer.writerow([model, key, *[f"{x:.9g}" for x in p]])
    with (OUT / "fig3b_mc100_metadata.csv").open("w", encoding="utf-8") as handle:
        handle.write("quantity,value\n")
        handle.write("draws,100\n")
        handle.write("core_draws_inside_statistical_band,68\n")
        handle.write("wide_draws_inside_total_envelope,32\n")
        handle.write("wide_equally_spaced_draws_inside_total_envelope,20\n")
        handle.write("wide_random_draws_inside_total_envelope,12\n")
        handle.write("seed,20260601\n")
        handle.write("method,cached_branch_interpolation_not_100_new_poisson_solves\n")
        handle.write("branches,Wang_Lian_low,p16,p50,p84,p95_estimated\n")
        handle.write(f"p95_estimation_factor_from_p50_to_p84,{P95_FACTOR:.9g}\n")
        handle.write(f"all_baryonic_mc_curves_inside_absolute_minmax,{bary_inside_absolute_envelope}\n")


def interpolate_baryon(branches, q):
    def bary(branch):
        radial, _vertical, _rows, column = branches[branch]
        return radial[column]
    if q <= 0.16:
        return interp_arrays(bary("low"), bary("p16"), q / 0.16)
    if q <= 0.50:
        return interp_arrays(bary("p16"), bary("p50"), (q - 0.16) / 0.34)
    if q <= 0.84:
        return interp_arrays(bary("p50"), bary("p84"), (q - 0.50) / 0.34)
    p95 = bary("p50") + P95_FACTOR * (bary("p84") - bary("p50"))
    if q <= 0.95:
        return interp_arrays(bary("p84"), p95, (q - 0.84) / 0.11)
    return p95.copy()


if __name__ == "__main__":
    main()

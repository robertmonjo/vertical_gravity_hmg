"""Internal Fig. 2-style plot for the McGaugh+Wang+McMillan MC50 subset."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy.interpolate import PchipInterpolator


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import make_fig3_alternative_qumond as base
from make_fig3b_alternative_common_mcgaugh_imig import MODELS, STYLES
from run_comparisons import parse_tex_tables


OUT = ROOT / "outputs"
FIG_DIR = ROOT / "outputs"
PREFIX = "internal_mc50_threefamily"
DRAW_IDS = range(1, 31)
CSV_COLUMN = {
    "Baryonic reconstructed": "Baryonic_reconstructed",
    "QUMOND standard 3D": "QUMOND_standard_3D",
    "QUMOND simple 3D": "QUMOND_simple_3D",
    "STVG": "STVG",
    "CDM NFW": "CDM_NFW",
    "CDM Einasto": "CDM_Einasto",
    "HMG anis. s>1": "HMG_anis_s1",
}


def read_table(path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def safe_column(name):
    return CSV_COLUMN.get(name, name)


def write_percentiles(path, coordinate, values_by_name, percentiles=(16, 50, 84)):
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


def build_subset_percentiles():
    radial_values = {"Baryonic reconstructed": []}
    vertical_values = {"Baryonic reconstructed": []}
    target_values = {"Baryonic target": []}
    for model in MODELS:
        radial_values[model] = []
        vertical_values[model] = []

    first_radial = None
    first_vertical = None
    for draw_id in DRAW_IDS:
        scenario = f"mc50_multi_{draw_id:02d}"
        radial = read_table(OUT / f"internal_mc50_multiauthor_{scenario}_radial.csv")
        vertical = read_table(OUT / f"internal_mc50_multiauthor_{scenario}_vertical.csv")
        if first_radial is None:
            first_radial = radial
            first_vertical = vertical
        target_values["Baryonic target"].append(radial["Baryonic_3D"])
        radial_values["Baryonic reconstructed"].append(radial["Baryonic_3D"])
        vertical_values["Baryonic reconstructed"].append(vertical["Baryonic_3D"])
        for model in MODELS:
            column = safe_column(model)
            radial_values[model].append(radial[column])
            vertical_values[model].append(vertical[column])

    radial_values = {key: np.asarray(value) for key, value in radial_values.items()}
    vertical_values = {key: np.asarray(value) for key, value in vertical_values.items()}
    target_values = {key: np.asarray(value) for key, value in target_values.items()}
    write_percentiles(
        OUT / f"{PREFIX}_radial_percentiles.csv",
        {"R_kpc": first_radial["R_kpc"]},
        radial_values,
    )
    write_percentiles(
        OUT / f"{PREFIX}_vertical_percentiles.csv",
        {"R_kpc": first_vertical["R_kpc"], "z_kpc": first_vertical["z_kpc"]},
        vertical_values,
    )
    write_percentiles(
        OUT / f"{PREFIX}_target_percentiles.csv",
        {"R_kpc": first_radial["R_kpc"]},
        target_values,
    )
    return (
        OUT / f"{PREFIX}_radial_percentiles.csv",
        OUT / f"{PREFIX}_vertical_percentiles.csv",
        OUT / f"{PREFIX}_target_percentiles.csv",
    )


def stats_chi():
    rows = list(csv.DictReader((OUT / "internal_mc50_multiauthor_summary.csv").open()))
    result = {}
    for model in MODELS:
        values = [
            float(row["chi2_nu"])
            for row in rows
            if int(row["scenario"].rsplit("_", 1)[1]) in DRAW_IDS
            and row["model"] == model
        ]
        result[model] = float(np.median(values))
    return result


def dense_curve(z, phi):
    zbase = np.r_[0.0, z]
    pbase = np.r_[0.0, phi]
    zdense = np.linspace(0.0, 1.1, 100)
    return zdense, PchipInterpolator(zbase, pbase, extrapolate=True)(zdense)


def main():
    radial_path, vertical_path, target_path = build_subset_percentiles()
    base.PLOTTED_MODELS = MODELS
    base.STYLES.update(STYLES)
    rot, vert = parse_tex_tables()
    radial = read_table(radial_path)
    vertical = read_table(vertical_path)
    target = read_table(target_path)
    chi = stats_chi()
    radial_curves = {
        model: (radial["R_kpc"], radial[f"{CSV_COLUMN[model]}_p50"])
        for model in MODELS
    }

    plt.rcParams.update(
        {
            "font.size": 12.0,
            "axes.labelsize": 13.0,
            "xtick.labelsize": 11.0,
            "ytick.labelsize": 11.0,
            "legend.fontsize": 9.4,
        }
    )
    fig = plt.figure(figsize=(12.8, 12.1))
    gs = fig.add_gridspec(
        3,
        1,
        height_ratios=[1.26, 0.15, 1.0],
        hspace=0.035,
        left=0.068,
        right=0.985,
        bottom=0.058,
        top=0.892,
    )
    gs_vert = gs[2].subgridspec(3, 3, hspace=0.30, wspace=0.12)
    ax = fig.add_subplot(gs[0])
    rline = radial["R_kpc"]
    target_p16 = np.interp(rline, target["R_kpc"], target["Baryonic_target_p16"])
    target_p84 = np.interp(rline, target["R_kpc"], target["Baryonic_target_p84"])
    ax.fill_between(
        rline, target_p16, target_p84, color="#6baed6", alpha=0.18, lw=0, zorder=0
    )
    for model in MODELS:
        color, _ls, _lw, _alpha = STYLES[model]
        col = CSV_COLUMN[model]
        ax.fill_between(
            rline,
            radial[f"{col}_p16"],
            radial[f"{col}_p84"],
            color=color,
            alpha=0.12 if model == "HMG anis. s>1" else 0.085,
            lw=0,
            zorder=0.1,
        )

    old_state = (
        base.BARYON_CURVE_PATH,
        base.BARYON_SHOW_BASELINE_LEGEND,
        base.BARYON_STAT_LOW_PATH,
        base.BARYON_STAT_HIGH_PATH,
        base.BARYON_SYSTEMATIC_PATH,
        base.EXTRA_DEPENDENT_HANDLES,
    )
    base.BARYON_CURVE_PATH = OUT / "does_not_exist_for_internal_threefamily.csv"
    base.BARYON_SHOW_BASELINE_LEGEND = False
    base.BARYON_STAT_LOW_PATH = None
    base.BARYON_STAT_HIGH_PATH = None
    base.BARYON_SYSTEMATIC_PATH = None
    base.EXTRA_DEPENDENT_HANDLES = [
        Patch(
            facecolor="#6baed6",
            alpha=0.18,
            label=r"Baryonic multi-author $p_{16}$--$p_{84}$",
        )
    ]
    base.plot_radial_panel(ax, rot, radial_curves, chi)
    (
        base.BARYON_CURVE_PATH,
        base.BARYON_SHOW_BASELINE_LEGEND,
        base.BARYON_STAT_LOW_PATH,
        base.BARYON_STAT_HIGH_PATH,
        base.BARYON_SYSTEMATIC_PATH,
        base.EXTRA_DEPENDENT_HANDLES,
    ) = old_state

    fig.add_subplot(gs[1]).axis("off")
    rv = vertical["R_kpc"]
    zv = vertical["z_kpc"]
    for i, radius in enumerate(sorted(set(rv))):
        axp = fig.add_subplot(gs_vert[i // 3, i % 3])
        obs = [v for v in vert if abs(v["R_kpc"] - radius) < 1.0e-8]
        zobs = np.array([v["z_kpc"] for v in obs])
        phiobs = np.array([v["Phi_kms2"] for v in obs])
        sig = np.array([v["sigma_Phi_kms2"] for v in obs])
        order_obs = np.argsort(zobs)
        axp.fill_between(
            zobs[order_obs],
            phiobs[order_obs] - sig[order_obs],
            phiobs[order_obs] + sig[order_obs],
            color="#ff9999",
            alpha=0.24,
            lw=0,
        )
        axp.errorbar(
            zobs,
            phiobs,
            yerr=sig,
            xerr=np.array([v["sigma_z_kpc"] for v in obs]),
            fmt="o",
            ms=3.2,
            color="black",
            ecolor="black",
            elinewidth=0.95,
            capsize=2.6,
            capthick=0.95,
        )
        idx = np.where(np.abs(rv - radius) < 1.0e-8)[0]
        order = idx[np.argsort(zv[idx])]
        bary_col = CSV_COLUMN["Baryonic reconstructed"]
        zdense, b16 = dense_curve(zv[order], vertical[f"{bary_col}_p16"][order])
        _, b50 = dense_curve(zv[order], vertical[f"{bary_col}_p50"][order])
        _, b84 = dense_curve(zv[order], vertical[f"{bary_col}_p84"][order])
        axp.fill_between(zdense, b16, b84, color="#6baed6", alpha=0.14, lw=0)
        axp.plot(zdense, b50, color="#6baed6", linestyle="-", lw=3.1, alpha=0.32)
        for model in MODELS:
            color, ls, lw, alpha = STYLES[model]
            col = CSV_COLUMN[model]
            zdense, p16 = dense_curve(zv[order], vertical[f"{col}_p16"][order])
            _, p50 = dense_curve(zv[order], vertical[f"{col}_p50"][order])
            _, p84 = dense_curve(zv[order], vertical[f"{col}_p84"][order])
            axp.fill_between(
                zdense,
                np.minimum(p16, p84),
                np.maximum(p16, p84),
                color=color,
                alpha=0.12 if model == "HMG anis. s>1" else 0.085,
                lw=0,
            )
            axp.plot(
                zdense,
                p50,
                color=color,
                linestyle=ls,
                lw=max(lw, 2.15) if model in ("QUMOND standard 3D", "STVG") else lw,
                alpha=max(alpha, 0.86),
            )
        axp.set_title(rf"$R={radius:.2f}$", pad=2, fontsize=12.5)
        axp.set_xlim(0, 1.12)
        axp.set_ylim(0, 1500)
        if i % 3 == 0:
            axp.set_ylabel(r"$\Phi_z$ [km$^2$ s$^{-2}$]")
        else:
            axp.tick_params(labelleft=False)
        if i // 3 == 2:
            axp.set_xlabel(r"$z$ [kpc]")
        else:
            axp.tick_params(labelbottom=False)
        axp.grid(alpha=0.14)

    path = FIG_DIR / "internal_fig2_mc50_mcgaugh_wang_mcmillan.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()

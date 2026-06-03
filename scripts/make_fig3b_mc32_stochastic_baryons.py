"""Render Fig. 3b from stochastic baryonic MC32 refits.

The plot uses a very faint full control envelope for every fitted model and a
slightly more visible p15--p84 core band.  The full envelope is needed because
the published common McGaugh/Imig control fit is a deterministic branch, not a
large-statistics random draw.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy.interpolate import PchipInterpolator

import make_fig3_alternative_qumond as base
from make_fig3b_alternative_common_mcgaugh_imig import MODELS, STYLES
from run_comparisons import FIG_DIR, parse_tex_tables


OUT = base.OUT
CSV_COLUMN = {
    "Baryonic reconstructed": "Baryonic_reconstructed",
    "QUMOND standard 3D": "QUMOND_standard_3D",
    "QUMOND simple 3D": "QUMOND_simple_3D",
    "STVG": "STVG",
    "CDM NFW": "CDM_NFW",
    "CDM Einasto": "CDM_Einasto",
    "HMG anis. s>1": "HMG_anis_s1",
}


def dense_curve(z, phi):
    zbase = np.r_[0.0, z]
    pbase = np.r_[0.0, phi]
    zdense = np.linspace(0.0, 1.1, 100)
    return zdense, PchipInterpolator(zbase, pbase, extrapolate=True)(zdense)


def stats_chi(stats):
    return {
        str(row["model"]): float(row["p50"])
        for row in stats
        if str(row["quantity"]) == "chi2_nu"
    }


def fill_dual(ax, x, outer_low, p15, p84, outer_high, color, outer_alpha, inner_alpha, zorder=0):
    ax.fill_between(x, outer_low, outer_high, color=color, alpha=outer_alpha, lw=0, zorder=zorder)
    ax.fill_between(x, p15, p84, color=color, alpha=inner_alpha, lw=0, zorder=zorder + 0.1)


def model_band_alphas(model):
    if model == "HMG anis. s>1":
        return 0.175, 0.165
    if model.startswith("CDM"):
        return 0.016, 0.075
    return 0.026, 0.095


def draw_hmg_envelope_edges(ax, x, low, high, color):
    ax.plot(x, low, color=color, lw=1.05, alpha=0.46, zorder=0.25)
    ax.plot(x, high, color=color, lw=1.05, alpha=0.46, zorder=0.25)


def main():
    base.PLOTTED_MODELS = MODELS
    base.STYLES.update(STYLES)
    rot, vert = parse_tex_tables()
    radial = base.read_table(OUT / "fig3b_mc32_stochastic_radial_percentiles.csv")
    vertical = base.read_table(OUT / "fig3b_mc32_stochastic_vertical_percentiles.csv")
    target = base.read_table(OUT / "fig3b_mc32_stochastic_target_percentiles.csv")
    stats = base.read_table(OUT / "fig3b_mc32_stochastic_stats_summary.csv")
    chi = stats_chi(stats)
    radial_curves = {
        model: (radial["R_kpc"], radial[f"{CSV_COLUMN[model]}_p50"])
        for model in MODELS
    }

    plt.rcParams.update({
        "font.size": 12.0,
        "axes.labelsize": 13.0,
        "xtick.labelsize": 11.0,
        "ytick.labelsize": 11.0,
        "legend.fontsize": 9.4,
    })
    fig = plt.figure(figsize=(12.8, 12.1))
    gs = fig.add_gridspec(
        3, 1, height_ratios=[1.26, 0.15, 1.0], hspace=0.035,
        left=0.068, right=0.985, bottom=0.058, top=0.892
    )
    gs_vert = gs[2].subgridspec(3, 3, hspace=0.30, wspace=0.12)
    ax = fig.add_subplot(gs[0])
    rline = radial["R_kpc"]
    target_p = {
        key: np.interp(rline, target["R_kpc"], target[f"Baryonic_target_{key}"])
        for key in ("p5", "p15", "p84", "p95")
    }
    fill_dual(
        ax,
        rline,
        target_p["p5"],
        target_p["p15"],
        target_p["p84"],
        target_p["p95"],
        "#6baed6",
        outer_alpha=0.075,
        inner_alpha=0.16,
    )
    for model in MODELS:
        color, _ls, _lw, _alpha = STYLES[model]
        col = CSV_COLUMN[model]
        outer_alpha, inner_alpha = model_band_alphas(model)
        fill_dual(
            ax,
            rline,
            radial[f"{col}_min"],
            radial[f"{col}_p15"],
            radial[f"{col}_p84"],
            radial[f"{col}_max"],
            color,
            outer_alpha=outer_alpha,
            inner_alpha=inner_alpha,
        )
        if model == "HMG anis. s>1":
            draw_hmg_envelope_edges(ax, rline, radial[f"{col}_min"], radial[f"{col}_max"], color)

    old_path = base.BARYON_CURVE_PATH
    old_show = base.BARYON_SHOW_BASELINE_LEGEND
    old_stat_low = base.BARYON_STAT_LOW_PATH
    old_stat_high = base.BARYON_STAT_HIGH_PATH
    old_systematic = base.BARYON_SYSTEMATIC_PATH
    old_extra = base.EXTRA_DEPENDENT_HANDLES
    base.BARYON_CURVE_PATH = OUT / "does_not_exist_for_mc32_stochastic.csv"
    base.BARYON_SHOW_BASELINE_LEGEND = False
    base.BARYON_STAT_LOW_PATH = None
    base.BARYON_STAT_HIGH_PATH = None
    base.BARYON_SYSTEMATIC_PATH = None
    base.EXTRA_DEPENDENT_HANDLES = [
        Patch(facecolor="#6baed6", alpha=0.16, label="Baryonic MC target p15-p84; p5-p95 faint")
    ]
    base.plot_radial_panel(ax, rot, radial_curves, chi)
    base.BARYON_CURVE_PATH = old_path
    base.BARYON_SHOW_BASELINE_LEGEND = old_show
    base.BARYON_STAT_LOW_PATH = old_stat_low
    base.BARYON_STAT_HIGH_PATH = old_stat_high
    base.BARYON_SYSTEMATIC_PATH = old_systematic
    base.EXTRA_DEPENDENT_HANDLES = old_extra

    ax_stats = fig.add_subplot(gs[1])
    ax_stats.axis("off")
    rv = vertical["R_kpc"]
    zv = vertical["z_kpc"]
    radii = sorted(set(rv))
    for i, radius in enumerate(radii):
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
            lw=0.95,
            capsize=2.6,
            capthick=0.95,
        )
        idx = np.where(np.abs(rv - radius) < 1.0e-8)[0]
        order = idx[np.argsort(zv[idx])]
        bary_col = CSV_COLUMN["Baryonic reconstructed"]
        if f"{bary_col}_p50" in vertical.dtype.names:
            zdense, bmin = dense_curve(zv[order], vertical[f"{bary_col}_min"][order])
            _, b15 = dense_curve(zv[order], vertical[f"{bary_col}_p15"][order])
            _, b50 = dense_curve(zv[order], vertical[f"{bary_col}_p50"][order])
            _, b84 = dense_curve(zv[order], vertical[f"{bary_col}_p84"][order])
            _, bmax = dense_curve(zv[order], vertical[f"{bary_col}_max"][order])
            fill_dual(
                axp,
                zdense,
                np.minimum(bmin, bmax),
                np.minimum(b15, b84),
                np.maximum(b15, b84),
                np.maximum(bmin, bmax),
                "#6baed6",
                outer_alpha=0.055,
                inner_alpha=0.12,
                zorder=-0.4,
            )
            axp.plot(zdense, b50, color="#6baed6", linestyle="-", lw=3.1, alpha=0.30, zorder=-0.2)
        for model in MODELS:
            color, ls, lw, alpha = STYLES[model]
            col = CSV_COLUMN[model]
            outer_alpha, inner_alpha = model_band_alphas(model)
            zdense, pmin = dense_curve(zv[order], vertical[f"{col}_min"][order])
            _, p15 = dense_curve(zv[order], vertical[f"{col}_p15"][order])
            _, p50 = dense_curve(zv[order], vertical[f"{col}_p50"][order])
            _, p84 = dense_curve(zv[order], vertical[f"{col}_p84"][order])
            _, pmax = dense_curve(zv[order], vertical[f"{col}_max"][order])
            fill_dual(
                axp,
                zdense,
                np.minimum(pmin, pmax),
                np.minimum(p15, p84),
                np.maximum(p15, p84),
                np.maximum(pmin, pmax),
                color,
                outer_alpha=outer_alpha,
                inner_alpha=inner_alpha,
            )
            if model == "HMG anis. s>1":
                draw_hmg_envelope_edges(
                    axp,
                    zdense,
                    np.minimum(pmin, pmax),
                    np.maximum(pmin, pmax),
                    color,
                )
            line_lw = max(lw, 2.15) if model in ("QUMOND standard 3D", "STVG") else lw
            line_zorder = 3.8 if model == "STVG" else (3.4 if model == "QUMOND standard 3D" else 2.6)
            axp.plot(zdense, p50, color=color, linestyle=ls, lw=line_lw, alpha=max(alpha, 0.86), zorder=line_zorder)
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

    path = FIG_DIR / "fig3b_mc32_stochastic_refit.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

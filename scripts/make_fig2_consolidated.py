"""Render Fig. 3c -- mass-constrained stochastic MC100 radial/vertical comparison."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import make_fig3_alternative_qumond as base
from old_scripts.make_fig3b_alternative_common_mcgaugh_imig import MODELS, STYLES
from run_comparisons import parse_tex_tables

OUT = ROOT / "outputs"
PREFIX = "fig2_consolidated_mc100"
PNG = ROOT / "figures" / "fig2_consolidated.png"

CSV_COLUMN = {
    "Baryonic reconstructed": "Baryonic_reconstructed",
    "QUMOND standard 3D": "QUMOND_standard_3D",
    "QUMOND simple 3D": "QUMOND_simple_3D",
    "STVG": "STVG",
    "CDM NFW": "CDM_NFW",
    "CDM Einasto": "CDM_Einasto",
    "HMG anis. s>1": "HMG_anis_s1",
}


def read_table(path: Path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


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


def main():
    base.PLOTTED_MODELS = MODELS
    base.STYLES.update(STYLES)
    rot, vert = parse_tex_tables()
    radial = read_table(OUT / f"{PREFIX}_radial_percentiles.csv")
    vertical = read_table(OUT / f"{PREFIX}_vertical_percentiles.csv")
    target = read_table(OUT / f"{PREFIX}_target_percentiles.csv")
    stats = read_table(OUT / f"{PREFIX}_stats_summary.csv")
    chi = stats_chi(stats)
    rline = radial["R_kpc"]
    radial_curves = {
        model: (rline, radial[f"{CSV_COLUMN[model]}_p50"])
        for model in MODELS
    }

    plt.rcParams.update(
        {
            "font.size": 12.0,
            "axes.labelsize": 13.0,
            "xtick.labelsize": 11.0,
            "ytick.labelsize": 11.0,
            "legend.fontsize": 9.2,
        }
    )
    fig = plt.figure(figsize=(12.8, 12.1))
    gs = fig.add_gridspec(
        3, 1,
        height_ratios=[1.26, 0.15, 1.0],
        hspace=0.035,
        left=0.068, right=0.985, bottom=0.058, top=0.84,
    )
    gs_vert = gs[2].subgridspec(3, 3, hspace=0.30, wspace=0.12)
    ax = fig.add_subplot(gs[0])

    _sm = lambda v: gaussian_filter1d(np.interp(rline, target["R_kpc"], v), sigma=6)
    target_p5  = _sm(target["Baryonic_target_p5"])
    target_p16 = _sm(target["Baryonic_target_p16"])
    target_p84 = _sm(target["Baryonic_target_p84"])
    target_p95 = _sm(target["Baryonic_target_p95"])
    ax.fill_between(rline, target_p5,  target_p95, color="#6baed6", alpha=0.075, lw=0, zorder=0)
    ax.fill_between(rline, target_p16, target_p84, color="#6baed6", alpha=0.18,  lw=0, zorder=0.05)

    BAND_CSV = OUT / "fig2c_weighted_hybrid_baryon_band.csv"
    if BAND_CSV.exists():
        band = read_table(BAND_CSV)
        _FAMILIES = [
            "McGaugh2018_Imig2025", "Wang2026_Lian2022",
            "McMillan2017", "deSalas2019_B2", "Barros2016_MI",
        ]
        _COLORS = {
            "McGaugh2018_Imig2025": "#2b8cbe",
            "Wang2026_Lian2022":    "#d95f02",
            "McMillan2017":         "#31a354",
            "deSalas2019_B2":       "#756bb1",
            "Barros2016_MI":        "#c51b7d",
        }
        for fam in _FAMILIES:
            ax.plot(
                band["R_kpc"], band[f"center_{fam}"],
                color=_COLORS[fam], lw=1.4, linestyle=":", alpha=0.65, zorder=0.08,
            )

    for model in MODELS:
        color, _ls, _lw, _alpha = STYLES[model]
        col = CSV_COLUMN[model]
        ax.fill_between(
            rline,
            radial[f"{col}_p16"],
            radial[f"{col}_p84"],
            color=color,
            alpha=0.12 if model == "HMG anis. s>1" else 0.08,
            lw=0, zorder=0.1,
        )

    old_state = (
        base.BARYON_CURVE_PATH,
        base.BARYON_SHOW_BASELINE_LEGEND,
        base.BARYON_STAT_LOW_PATH,
        base.BARYON_STAT_HIGH_PATH,
        base.BARYON_SYSTEMATIC_PATH,
        base.EXTRA_DEPENDENT_HANDLES,
        base.LEGEND_INDEP_NCOL,
        base.LEGEND_INDEP_ANCHOR,
        base.LEGEND_INDEP_LOC,
        base.LEGEND_DEP_NCOL,
        base.LEGEND_DEP_ANCHOR,
        base.LEGEND_DEP_LOC,
        base.LEGEND_MODEL_TITLE,
        base.LEGEND_MODEL_NCOL,
        base.LEGEND_MODEL_IN_FIG,
        base.LEGEND_MODEL_ANCHOR,
        base.LEGEND_MODEL_LOC,
        base.XSCALE,
    )
    base.BARYON_CURVE_PATH = OUT / "does_not_exist_for_fig3c.csv"
    base.BARYON_SHOW_BASELINE_LEGEND = False
    base.BARYON_STAT_LOW_PATH = None
    base.BARYON_STAT_HIGH_PATH = None
    base.BARYON_SYSTEMATIC_PATH = None
    # Four side-by-side legends in the top margin
    base.LEGEND_INDEP_NCOL   = 1
    base.LEGEND_INDEP_ANCHOR = (0.015, 0.995)
    base.LEGEND_INDEP_LOC    = "upper left"
    base.LEGEND_DEP_NCOL     = 1
    base.LEGEND_DEP_ANCHOR   = (0.285, 0.995)
    base.LEGEND_DEP_LOC      = "upper left"
    base.LEGEND_MODEL_TITLE  = "Gravity models"
    base.LEGEND_MODEL_NCOL   = 1
    base.LEGEND_MODEL_IN_FIG = True
    base.LEGEND_MODEL_ANCHOR = (0.985, 0.995)
    base.LEGEND_MODEL_LOC    = "upper right"
    base.XSCALE              = "asinh"
    base.EXTRA_DEPENDENT_HANDLES = []
    _bary_handles = [
        Patch(facecolor="#6baed6", alpha=0.18,
              label=r"mass-constrained MC $p_{16}$--$p_{84}$"),
        Patch(facecolor="#6baed6", alpha=0.075,
              label=r"mass-constrained MC $p_5$--$p_{95}$"),
        Line2D([], [], color="#2b8cbe", lw=1.4, linestyle=":", alpha=0.65, label="McGaugh/Imig"),
        Line2D([], [], color="#d95f02", lw=1.4, linestyle=":", alpha=0.65, label="Wang/Lian"),
        Line2D([], [], color="#31a354", lw=1.4, linestyle=":", alpha=0.65, label="McMillan 2017"),
        Line2D([], [], color="#756bb1", lw=1.4, linestyle=":", alpha=0.65, label="de Salas 2019 B2"),
        Line2D([], [], color="#c51b7d", lw=1.4, linestyle=":", alpha=0.65, label="Barros 2016 MI"),
    ]
    base.plot_radial_panel(ax, rot, radial_curves, chi)
    (
        base.BARYON_CURVE_PATH,
        base.BARYON_SHOW_BASELINE_LEGEND,
        base.BARYON_STAT_LOW_PATH,
        base.BARYON_STAT_HIGH_PATH,
        base.BARYON_SYSTEMATIC_PATH,
        base.EXTRA_DEPENDENT_HANDLES,
        base.LEGEND_INDEP_NCOL,
        base.LEGEND_INDEP_ANCHOR,
        base.LEGEND_INDEP_LOC,
        base.LEGEND_DEP_NCOL,
        base.LEGEND_DEP_ANCHOR,
        base.LEGEND_DEP_LOC,
        base.LEGEND_MODEL_TITLE,
        base.LEGEND_MODEL_NCOL,
        base.LEGEND_MODEL_IN_FIG,
        base.LEGEND_MODEL_ANCHOR,
        base.LEGEND_MODEL_LOC,
        base.XSCALE,
    ) = old_state

    ax.figure.legend(
        handles=_bary_handles,
        loc="upper left",
        bbox_to_anchor=(0.545, 0.995),
        ncol=1,
        frameon=False,
        title=r"Baryonic estimates ($v_N$)",
        fontsize=9.4,
        title_fontsize=11.2,
        handlelength=1.35,
        handletextpad=0.35,
        columnspacing=0.72,
        labelspacing=0.10,
    )

    fig.add_subplot(gs[1]).axis("off")
    rv = vertical["R_kpc"]
    zv = vertical["z_kpc"]
    bary_col = CSV_COLUMN["Baryonic reconstructed"]

    for i, radius in enumerate(sorted(set(rv))):
        axp = fig.add_subplot(gs_vert[i // 3, i % 3])
        obs = [v for v in vert if abs(v["R_kpc"] - radius) < 1.0e-8]
        zobs   = np.array([v["z_kpc"] for v in obs])
        phiobs = np.array([v["Phi_kms2"] for v in obs])
        sig    = np.array([v["sigma_Phi_kms2"] for v in obs])
        order_obs = np.argsort(zobs)
        axp.fill_between(
            zobs[order_obs],
            phiobs[order_obs] - sig[order_obs],
            phiobs[order_obs] + sig[order_obs],
            color="#ff9999", alpha=0.24, lw=0,
        )
        axp.errorbar(
            zobs, phiobs, yerr=sig,
            xerr=np.array([v["sigma_z_kpc"] for v in obs]),
            fmt="o", ms=3.2, color="black", ecolor="black",
            elinewidth=0.95, capsize=2.6, capthick=0.95,
        )
        idx = np.where(np.abs(rv - radius) < 1.0e-8)[0]
        order = idx[np.argsort(zv[idx])]
        zdense, b16 = dense_curve(zv[order], vertical[f"{bary_col}_p16"][order])
        _,      b50 = dense_curve(zv[order], vertical[f"{bary_col}_p50"][order])
        _,      b84 = dense_curve(zv[order], vertical[f"{bary_col}_p84"][order])
        axp.fill_between(zdense, b16, b84, color="#6baed6", alpha=0.14, lw=0)
        axp.plot(zdense, b50, color="#6baed6", linestyle="-", lw=3.1, alpha=0.30)

        for model in MODELS:
            color, ls, lw, alpha = STYLES[model]
            col = CSV_COLUMN[model]
            zdense, p16 = dense_curve(zv[order], vertical[f"{col}_p16"][order])
            _,      p50 = dense_curve(zv[order], vertical[f"{col}_p50"][order])
            _,      p84 = dense_curve(zv[order], vertical[f"{col}_p84"][order])
            axp.fill_between(
                zdense,
                np.minimum(p16, p84), np.maximum(p16, p84),
                color=color,
                alpha=0.12 if model == "HMG anis. s>1" else 0.08,
                lw=0,
            )
            axp.plot(
                zdense, p50, color=color, linestyle=ls,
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

    fig.savefig(PNG, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(PNG)


if __name__ == "__main__":
    main()

"""Render the Fig. 3b statistical baryonic-normalisation sensitivity band."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator

import make_fig3_alternative_qumond as base
from make_fig3b_alternative_common_mcgaugh_imig import MODELS, STYLES
from run_comparisons import FIG_DIR, parse_tex_tables


OUT = base.OUT
SCENARIOS = ("p16", "p50", "p84")
PREFIX = "fig3b_baryonic_envelope"
OUT_NAME = "fig3b_alternative_baryonic_envelope.png"
BARYON_SPEED_COLUMN = "Newtonian_mcgaugh_imig"
SYSTEMATIC_PATH = OUT / "fig2_hybrid_baryonic_vn.csv"
SYSTEMATIC_SPEED_COLUMN = "vN_kms"
MODEL_LOW_RADIAL_PATH = OUT / "fig3b_wang_lian_low_radial.csv"
MODEL_LOW_VERTICAL_PATH = OUT / "fig3b_wang_lian_low_vertical.csv"
CSV_COLUMN = {
    "QUMOND simple 3D": "QUMOND_simple_3D",
    "QUMOND standard 3D": "QUMOND_standard_3D",
    "STVG": "STVG",
    "CDM NFW": "CDM_NFW",
    "CDM Einasto": "CDM_Einasto",
    "HMG anis. s>1": "HMG_anis_s1",
}


def table(kind, scenario):
    return base.read_table(OUT / f"{PREFIX}_{scenario}_{kind}.csv")


def dense_curve(z, phi):
    zbase = np.r_[0.0, z]
    pbase = np.r_[0.0, phi]
    zdense = np.linspace(0.0, 1.1, 100)
    return zdense, PchipInterpolator(zbase, pbase, extrapolate=True)(zdense)


def main():
    base.PLOTTED_MODELS = MODELS
    base.STYLES.update(STYLES)
    base.BARYON_CURVE_PATH = OUT / f"{PREFIX}_p50_radial.csv"
    base.BARYON_RADIUS_COLUMN = "R_kpc"
    base.BARYON_SPEED_COLUMN = BARYON_SPEED_COLUMN
    base.BARYON_STAT_LOW_PATH = OUT / f"{PREFIX}_p16_radial.csv"
    base.BARYON_STAT_HIGH_PATH = OUT / f"{PREFIX}_p84_radial.csv"
    base.BARYON_SYSTEMATIC_PATH = SYSTEMATIC_PATH
    base.BARYON_SYSTEMATIC_SPEED_COLUMN = SYSTEMATIC_SPEED_COLUMN
    base.BARYON_SYSTEMATIC_SHOW_EDGE = False
    base.BARYON_SHOW_BASELINE_LEGEND = False

    rot, vert = parse_tex_tables()
    radial = {scenario: table("radial", scenario) for scenario in SCENARIOS}
    vertical = {scenario: table("vertical", scenario) for scenario in SCENARIOS}
    model_low_radial = base.read_table(MODEL_LOW_RADIAL_PATH) if MODEL_LOW_RADIAL_PATH is not None else radial["p16"]
    model_low_vertical = base.read_table(MODEL_LOW_VERTICAL_PATH) if MODEL_LOW_VERTICAL_PATH is not None else vertical["p16"]
    summary = base.read_table(OUT / f"{PREFIX}_summary.csv")
    p50 = radial["p50"]
    radial_curves = {model: (p50["R_kpc"], p50[CSV_COLUMN[model]]) for model in MODELS}
    central_rows = [row for row in summary if str(row["scenario"]) == "p50"]
    chi = {str(row["model"]): float(row["chi2_nu"]) for row in central_rows}

    plt.rcParams.update({"font.size": 12.0, "axes.labelsize": 13.0, "xtick.labelsize": 11.0, "ytick.labelsize": 11.0, "legend.fontsize": 9.4})
    fig = plt.figure(figsize=(12.8, 12.1))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.26, 0.15, 1.0], hspace=0.035, left=0.068, right=0.985, bottom=0.058, top=0.892)
    gs_vert = gs[2].subgridspec(3, 3, hspace=0.30, wspace=0.12)
    ax = fig.add_subplot(gs[0])
    rline = p50["R_kpc"]
    for model in MODELS:
        color, _ls, _lw, _alpha = STYLES[model]
        ax.fill_between(
            rline,
            model_low_radial[CSV_COLUMN[model]],
            radial["p84"][CSV_COLUMN[model]],
            color=color,
            alpha=0.11 if model != "HMG anis. s>1" else 0.15,
            lw=0,
            zorder=0,
        )
    base.plot_radial_panel(ax, rot, radial_curves, chi)
    ax_stats = fig.add_subplot(gs[1])
    ax_stats.axis("off")

    rv = vertical["p50"]["R_kpc"]
    zv = vertical["p50"]["z_kpc"]
    radii = sorted(set(rv))
    for i, radius in enumerate(radii):
        axp = fig.add_subplot(gs_vert[i // 3, i % 3])
        obs = [v for v in vert if abs(v["R_kpc"] - radius) < 1.0e-8]
        zobs = np.array([v["z_kpc"] for v in obs])
        phiobs = np.array([v["Phi_kms2"] for v in obs])
        sig = np.array([v["sigma_Phi_kms2"] for v in obs])
        order_obs = np.argsort(zobs)
        axp.fill_between(zobs[order_obs], phiobs[order_obs] - sig[order_obs], phiobs[order_obs] + sig[order_obs], color="#ff9999", alpha=0.24, lw=0)
        axp.errorbar(zobs, phiobs, yerr=sig, xerr=np.array([v["sigma_z_kpc"] for v in obs]), fmt="o", ms=3.2, color="black", ecolor="black", elinewidth=0.95, lw=0.95, capsize=2.6, capthick=0.95)
        idx = np.where(np.abs(rv - radius) < 1.0e-8)[0]
        order = idx[np.argsort(zv[idx])]
        for model in MODELS:
            color, ls, lw, alpha = STYLES[model]
            zdense, plow = dense_curve(zv[order], model_low_vertical[CSV_COLUMN[model]][order])
            _, pmid = dense_curve(zv[order], vertical["p50"][CSV_COLUMN[model]][order])
            _, phigh = dense_curve(zv[order], vertical["p84"][CSV_COLUMN[model]][order])
            axp.fill_between(zdense, np.minimum(plow, phigh), np.maximum(plow, phigh), color=color, alpha=0.11 if model != "HMG anis. s>1" else 0.15, lw=0)
            axp.plot(zdense, pmid, color=color, linestyle=ls, lw=lw, alpha=alpha)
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

    path = FIG_DIR / OUT_NAME
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

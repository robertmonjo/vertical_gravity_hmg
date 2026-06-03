"""Render Fig. 3b with all displayed models propagated from one rho_b(R,z)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator

import make_fig3_alternative_qumond as base
from run_comparisons import FIG_DIR, parse_tex_tables


OUT = base.OUT
MODELS = [
    "QUMOND standard 3D",
    "QUMOND simple 3D",
    "STVG",
    "CDM NFW",
    "CDM Einasto",
    "HMG anis. s>1",
]
STYLES = {
    "QUMOND simple 3D": ("#74c476", "-", 1.9, 0.78),
    "QUMOND standard 3D": ("#00bfff", "-.", 1.8, 0.68),
    "STVG": ("#a6a600", ":", 2.0, 0.74),
    "CDM NFW": ("#ff8c00", "--", 2.0, 0.74),
    "CDM Einasto": ("#e41a1c", "--", 2.0, 0.74),
    "HMG anis. s>1": ("#b784d7", "-", 4.0, 0.74),
}
CSV_COLUMN = {
    "QUMOND simple 3D": "QUMOND_simple_3D",
    "QUMOND standard 3D": "QUMOND_standard_3D",
    "STVG": "STVG",
    "CDM NFW": "CDM_NFW",
    "CDM Einasto": "CDM_Einasto",
    "HMG anis. s>1": "HMG_anis_s1",
}


def main():
    base.PLOTTED_MODELS = MODELS
    base.STYLES.update(STYLES)
    base.BARYON_CURVE_PATH = OUT / "fig3b_common_mcgaugh_imig_radial.csv"
    base.BARYON_RADIUS_COLUMN = "R_kpc"
    base.BARYON_SPEED_COLUMN = "Newtonian_mcgaugh_3d"

    rot, vert = parse_tex_tables()
    radial_table = base.read_table(OUT / "fig3b_common_mcgaugh_imig_radial.csv")
    vertical_table = base.read_table(OUT / "fig3b_common_mcgaugh_imig_vertical.csv")
    summary = base.read_table(OUT / "fig3b_common_mcgaugh_imig_summary.csv")
    radial_curves = {model: (radial_table["R_kpc"], radial_table[CSV_COLUMN[model]]) for model in MODELS}
    vertical_curves = {model: vertical_table[CSV_COLUMN[model]] for model in MODELS}
    chi = {str(row["model"]): float(row["chi2_nu"]) for row in summary}

    plt.rcParams.update({"font.size": 12.0, "axes.labelsize": 13.0, "xtick.labelsize": 11.0, "ytick.labelsize": 11.0, "legend.fontsize": 9.4})
    fig = plt.figure(figsize=(12.8, 12.1))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.26, 0.15, 1.0], hspace=0.035, left=0.068, right=0.985, bottom=0.058, top=0.892)
    gs_vert = gs[2].subgridspec(3, 3, hspace=0.30, wspace=0.12)
    ax = fig.add_subplot(gs[0])
    base.plot_radial_panel(ax, rot, radial_curves, chi)
    ax_stats = fig.add_subplot(gs[1])
    ax_stats.axis("off")

    rv = vertical_table["R_kpc"]
    zv = vertical_table["z_kpc"]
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
            zbase = np.r_[0.0, zv[order]]
            pbase = np.r_[0.0, vertical_curves[model][order]]
            zdense = np.linspace(0.0, 1.1, 100)
            axp.plot(zdense, PchipInterpolator(zbase, pbase, extrapolate=True)(zdense), color=color, linestyle=ls, lw=lw, alpha=alpha)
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

    path = FIG_DIR / "fig3b_alternative_common_mcgaugh_imig.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()


"""Render Fig. 3b using the 20-draw true-3D McGaugh/Imig propagation."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy.interpolate import PchipInterpolator

import make_fig3_alternative_qumond as base
from make_fig3b_alternative_common_mcgaugh_imig import MODELS, STYLES
from run_comparisons import FIG_DIR, parse_tex_tables


OUT = base.OUT
MASS_SCALE_LOW = 0.70
MASS_SCALE_HIGH = 1.10
MASS_TAPER_INNER_KPC = 20.0
MASS_TAPER_OUTER_KPC = 100.0
CSV_COLUMN = {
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


def smoothstep(x):
    x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def baryonic_quadrature_envelope(radial):
    rline = radial["R_kpc"]
    center = radial["Baryonic_baseline_p50"]
    branch_low = radial["Baryonic_baseline_min"].copy()
    branch_high = radial["Baryonic_baseline_max"].copy()
    old_path = OUT / "fig2_hybrid_baryonic_vn.csv"
    if old_path.exists():
        old = base.read_table(old_path)
        old_v = np.interp(rline, old["R_kpc"], old["vN_kms"])
        branch_low = np.minimum(branch_low, old_v)
        branch_high = np.maximum(branch_high, old_v)

    author_sigma_low = np.maximum(center - branch_low, 0.0)
    author_sigma_high = np.maximum(branch_high - center, 0.0)
    taper = smoothstep((rline - MASS_TAPER_INNER_KPC) / (MASS_TAPER_OUTER_KPC - MASS_TAPER_INNER_KPC))
    mass_sigma_low = taper * center * (1.0 - np.sqrt(MASS_SCALE_LOW))
    mass_sigma_high = taper * center * (np.sqrt(MASS_SCALE_HIGH) - 1.0)
    low = center - np.sqrt(author_sigma_low * author_sigma_low + mass_sigma_low * mass_sigma_low)
    high = center + np.sqrt(author_sigma_high * author_sigma_high + mass_sigma_high * mass_sigma_high)
    return np.maximum(low, 0.0), high, branch_low, branch_high, taper


def main():
    base.PLOTTED_MODELS = MODELS
    base.STYLES.update(STYLES)
    rot, vert = parse_tex_tables()
    radial = base.read_table(OUT / "fig3b_mc20_true3d_radial_percentiles.csv")
    vertical = base.read_table(OUT / "fig3b_mc20_true3d_vertical_percentiles.csv")
    stats = base.read_table(OUT / "fig3b_mc20_true3d_stats_summary.csv")
    chi = {
        str(row["model"]): float(row["p50"])
        for row in stats
        if str(row["quantity"]) == "chi2_nu"
    }
    radial_curves = {
        model: (radial["R_kpc"], radial[f"{CSV_COLUMN[model]}_p50"])
        for model in MODELS
    }

    plt.rcParams.update({"font.size": 12.0, "axes.labelsize": 13.0, "xtick.labelsize": 11.0, "ytick.labelsize": 11.0, "legend.fontsize": 9.4})
    fig = plt.figure(figsize=(12.8, 12.1))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.26, 0.15, 1.0], hspace=0.035, left=0.068, right=0.985, bottom=0.058, top=0.892)
    gs_vert = gs[2].subgridspec(3, 3, hspace=0.30, wspace=0.12)
    ax = fig.add_subplot(gs[0])
    rline = radial["R_kpc"]
    baryon_low, baryon_high, branch_low, branch_high, mass_taper = baryonic_quadrature_envelope(radial)
    ax.fill_between(
        rline,
        baryon_low,
        baryon_high,
        color="#6baed6",
        alpha=0.19,
        lw=0,
        zorder=0,
    )
    for model in MODELS:
        color, _ls, _lw, _alpha = STYLES[model]
        col = CSV_COLUMN[model]
        ax.fill_between(
            rline,
            radial[f"{col}_p16"],
            radial[f"{col}_p95"],
            color=color,
            alpha=0.10 if model != "HMG anis. s>1" else 0.13,
            lw=0,
            zorder=0,
        )
    old_path = base.BARYON_CURVE_PATH
    old_show = base.BARYON_SHOW_BASELINE_LEGEND
    old_stat_low = base.BARYON_STAT_LOW_PATH
    old_stat_high = base.BARYON_STAT_HIGH_PATH
    old_systematic = base.BARYON_SYSTEMATIC_PATH
    old_extra = base.EXTRA_DEPENDENT_HANDLES
    base.BARYON_CURVE_PATH = OUT / "does_not_exist_for_mc20_true3d.csv"
    base.BARYON_SHOW_BASELINE_LEGEND = False
    base.BARYON_STAT_LOW_PATH = None
    base.BARYON_STAT_HIGH_PATH = None
    base.BARYON_SYSTEMATIC_PATH = None
    base.EXTRA_DEPENDENT_HANDLES = [
        Patch(facecolor="#6baed6", alpha=0.19, label="Baryonic interval, quadrature errors")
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
        axp.fill_between(zobs[order_obs], phiobs[order_obs] - sig[order_obs], phiobs[order_obs] + sig[order_obs], color="#ff9999", alpha=0.24, lw=0)
        axp.errorbar(zobs, phiobs, yerr=sig, xerr=np.array([v["sigma_z_kpc"] for v in obs]), fmt="o", ms=3.2, color="black", ecolor="black", elinewidth=0.95, lw=0.95, capsize=2.6, capthick=0.95)
        idx = np.where(np.abs(rv - radius) < 1.0e-8)[0]
        order = idx[np.argsort(zv[idx])]
        for model in MODELS:
            color, ls, lw, alpha = STYLES[model]
            col = CSV_COLUMN[model]
            zdense, plow = dense_curve(zv[order], vertical[f"{col}_p16"][order])
            _, pmid = dense_curve(zv[order], vertical[f"{col}_p50"][order])
            _, phigh = dense_curve(zv[order], vertical[f"{col}_p95"][order])
            axp.fill_between(zdense, np.minimum(plow, phigh), np.maximum(plow, phigh), color=color, alpha=0.10 if model != "HMG anis. s>1" else 0.13, lw=0)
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

    path = FIG_DIR / "fig3b_mc20_true3d_mcgaugh_p16_p95.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    np.savetxt(
        OUT / "fig3b_mc20_true3d_baryonic_mass_envelope.csv",
        np.column_stack([rline, baryon_low, baryon_high, branch_low, branch_high, mass_taper]),
        delimiter=",",
        header="R_kpc,Baryonic_quadrature_low_kms,Baryonic_quadrature_high_kms,Author_branch_low_kms,Author_branch_high_kms,Mass_uncertainty_taper",
        comments="",
    )
    with (OUT / "fig3b_mc20_true3d_mass_envelope_metadata.csv").open("w", encoding="utf-8") as handle:
        handle.write("quantity,value\n")
        handle.write(f"mass_scale_low,{MASS_SCALE_LOW:.8g}\n")
        handle.write(f"mass_scale_high,{MASS_SCALE_HIGH:.8g}\n")
        handle.write(f"mass_taper_inner_kpc,{MASS_TAPER_INNER_KPC:.8g}\n")
        handle.write(f"mass_taper_outer_kpc,{MASS_TAPER_OUTER_KPC:.8g}\n")
        handle.write("combination,quadrature_author_branch_spread_plus_radially_tapered_total_mass_uncertainty\n")
        handle.write("radial_velocity_scaling,sqrt(M_b/M_ref)_applied_as_uncertainty_component\n")
        handle.write("purpose,diagnostic_baryonic_band_only_no_gravity_model_refit\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

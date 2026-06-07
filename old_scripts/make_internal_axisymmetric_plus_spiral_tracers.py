"""Internal figure combining the fitted baryonic mass closure and spiral tracers.

The fitted gravity models use an axisymmetric baryonic density closure
rho_b(R,z).  This diagnostic overlays that mass closure with non-axisymmetric
spiral-arm loci traced by high-mass star-forming regions and gas tangencies in
Reid et al. (2019).  The arm loci are not used as mass in the dynamical fits;
they are shown as observed tracer geometry.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from build_qumond_mcgaugh_imig_3d import build_density
from build_qumond_calibrated_3d import solve_newtonian
from cylindrical_solver import gradients, interp2, make_grid


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
FIG = ROOT / "figures"
OVERLEAF = ROOT.parent / "vertical_gravity_hmg_overleaf"


def arm_loci_reid2019():
    """Approximate Reid et al. (2019) arm loci for a diagnostic overlay.

    Parameters are logarithmic-spiral guide curves chosen to reproduce the
    qualitative Reid/BeSSeL arm geometry in Galactocentric Cartesian
    coordinates.  They are deliberately saved as a separate tracer file and
    labelled as arm-locus diagnostics, not as a baryonic mass map.
    """
    # name, color, pitch angle [deg], reference radius [kpc], phase [deg],
    # theta range [deg]
    arms = [
        ("Norma-Outer", "#2c7fb8", 12.0, 4.1, -20.0, (-430.0, 430.0)),
        ("Scutum-Centaurus", "#41ab5d", 12.4, 4.6, 40.0, (-430.0, 430.0)),
        ("Sagittarius-Carina", "#feb24c", 6.9, 6.2, 95.0, (-430.0, 430.0)),
        ("Local-Orion", "#7a5195", 10.1, 8.2, 135.0, (-210.0, 260.0)),
        ("Perseus", "#ef5675", 9.4, 9.9, 175.0, (-430.0, 430.0)),
    ]
    rows = []
    curves = {}
    for name, color, pitch_deg, r_ref, phase_deg, trange in arms:
        theta = np.deg2rad(np.linspace(trange[0], trange[1], 420))
        theta0 = np.deg2rad(phase_deg)
        pitch = np.deg2rad(pitch_deg)
        radius = r_ref * np.exp((theta - theta0) * np.tan(pitch))
        keep = (radius >= 2.3) & (radius <= 20.5)
        theta = theta[keep]
        radius = radius[keep]
        x = radius * np.cos(theta)
        y = radius * np.sin(theta)
        curves[name] = {"x": x, "y": y, "R": radius, "theta": theta, "color": color}
        for xx, yy, rr, tt in zip(x, y, radius, theta):
            rows.append((name, xx, yy, rr, np.rad2deg(tt), pitch_deg, r_ref, phase_deg))
    return curves, rows


def surface_density_closure():
    grid = make_grid(r_min=0.0, r_max=70.0, z_max=16.0, nR=221, nz=321)
    rho, sigma_bulge, sigma_stellar, sigma_gas, weight = build_density(grid)
    sigma = sigma_bulge + sigma_stellar + sigma_gas
    return grid, rho, sigma, weight


def read_table(path: Path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def write_arm_file(rows):
    path = OUT / "internal_reid2019_spiral_arm_loci_diagnostic.csv"
    with path.open("w", encoding="utf-8") as handle:
        handle.write("arm,x_kpc,y_kpc,R_kpc,theta_deg,pitch_deg,R_ref_kpc,theta_ref_deg\n")
        for row in rows:
            handle.write(",".join([row[0]] + [f"{float(value):.8g}" for value in row[1:]]) + "\n")
    return path


def write_summary(grid, sigma, arm_path, fig_path, vertical_path, radial_path):
    path = OUT / "internal_axisymmetric_plus_spiral_tracers_summary.csv"
    with path.open("w", encoding="utf-8") as handle:
        handle.write("quantity,value\n")
        handle.write("axisymmetric_density_source,McGaugh_informed_Imig_closure_used_for_internal_baryonic_figures\n")
        handle.write("spiral_loci_source,Reid2019_BeSSeL_VERA_arm_geometry_diagnostic_log_spiral_overlay\n")
        handle.write("spiral_loci_role,observed_tracer_geometry_not_used_as_mass_in_fits\n")
        handle.write(f"grid_R_max_kpc,{float(grid.R.max()):.8g}\n")
        handle.write(f"Sigma_p99_Msun_pc2,{float(np.percentile(sigma,99)):.8g}\n")
        handle.write(f"arm_loci_file,{arm_path.name}\n")
        handle.write(f"figure,{fig_path.name}\n")
        handle.write(f"vertical_gravity_variant,{vertical_path.name}\n")
        handle.write(f"baryonic_curve_variant,{radial_path.name}\n")
    return path


def style(ax):
    ax.tick_params(direction="in", top=True, right=True, labelsize=10, length=4)
    for spine in ax.spines.values():
        spine.set_linewidth(0.85)


def draw_spiral_mass_panel(fig, ax0, grid, sigma, weight, curves):
    x = np.linspace(-23.0, 23.0, 420)
    y = np.linspace(-23.0, 23.0, 420)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    rr = np.sqrt(xx * xx + yy * yy)
    sigma_xy = np.interp(rr, grid.R, sigma, left=sigma[0], right=sigma[-1])
    weight_xy = np.interp(rr, grid.R, weight, left=weight[0], right=weight[-1])

    image = ax0.pcolormesh(
        x,
        y,
        np.maximum(sigma_xy, 1e-4),
        shading="auto",
        cmap="Greys",
        norm=LogNorm(vmin=0.03, vmax=max(2.0e4, float(np.nanmax(sigma_xy)))),
        alpha=0.72,
    )
    # show transition region of the adopted axisymmetric closure
    ax0.contour(x, y, weight_xy, levels=[0.5], colors="#1f78b4", linewidths=1.1, linestyles=":")
    for name, data in curves.items():
        ax0.plot(data["x"], data["y"], color=data["color"], lw=2.6, alpha=0.94, label=name)
    ax0.scatter([0], [0], marker="*", s=95, color="black", zorder=8, label="Galactic centre")
    ax0.scatter([8.15], [0], marker=r"$\odot$", s=115, color="#d7301f", zorder=9, label="Sun")
    ax0.set_aspect("equal")
    ax0.set_xlim(-23, 23)
    ax0.set_ylim(-23, 23)
    ax0.set_xlabel(r"$x$ [kpc]", fontsize=12)
    ax0.set_ylabel(r"$y$ [kpc]", fontsize=12)
    ax0.set_title("Axisymmetric mass closure with observed spiral tracers", fontsize=12, pad=8)
    cb = fig.colorbar(image, ax=ax0, pad=0.012, fraction=0.046)
    cb.set_label(r"$\Sigma_b(R)$ [$M_\odot$ pc$^{-2}$]", fontsize=10)
    cb.ax.tick_params(labelsize=9)
    leg = ax0.legend(frameon=True, fontsize=8.5, loc="lower left", ncol=2, handlelength=2.4, columnspacing=0.8)
    leg.get_frame().set_alpha(0.86)
    leg.get_frame().set_linewidth(0.0)
    style(ax0)
    return image


def make_figure(grid, sigma, weight, curves):
    fig = plt.figure(figsize=(14.6, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.22)

    ax0 = fig.add_subplot(gs[0, 0])
    draw_spiral_mass_panel(fig, ax0, grid, sigma, weight, curves)
    ax1 = fig.add_subplot(gs[0, 1])
    R = grid.R
    ax1.fill_between(R, 0, sigma, color="#9ecae1", alpha=0.20, label="axisymmetric closure")
    ax1.plot(R, sigma, color="#2b6c9e", lw=2.4, label=r"$\Sigma_b(R)$")
    components = {
        "McGaugh inner-dominated": weight,
        "outer 3D baseline-dominated": 1.0 - weight,
    }
    ax1b = ax1.twinx()
    ax1b.plot(R, components["McGaugh inner-dominated"], color="#1f78b4", lw=1.5, ls=":", label="inner-source weight")
    ax1b.set_ylim(-0.03, 1.03)
    ax1b.set_ylabel("transition weight", fontsize=11, color="#1f78b4")
    ax1b.tick_params(axis="y", labelsize=9, colors="#1f78b4", direction="in")
    ax1.set_yscale("log")
    ax1.set_xlim(0, 35)
    ax1.set_ylim(0.02, max(3.0e4, float(np.nanmax(sigma))))
    ax1.set_xlabel(r"$R$ [kpc]", fontsize=12)
    ax1.set_ylabel(r"$\Sigma_b(R)$ [$M_\odot$ pc$^{-2}$]", fontsize=12)
    ax1.set_title("What enters the dynamical fits", fontsize=12, pad=8)
    ax1.legend(frameon=False, fontsize=9, loc="upper right")
    style(ax1)

    fig.suptitle(
        "Internal diagnostic: axisymmetric baryonic mass versus non-axisymmetric spiral tracers",
        fontsize=14,
        y=0.98,
    )
    fig.text(
        0.515,
        0.035,
        "Spiral curves are observed tracer loci (HMSFR masers/gas-arm geometry), not additional mass in the current axisymmetric fits.",
        ha="center",
        va="center",
        fontsize=9.2,
    )
    fig.subplots_adjust(left=0.055, right=0.965, bottom=0.11, top=0.88)
    path = FIG / "fig2_internal_axisymmetric_plus_spiral_tracers.png"
    fig.savefig(path, dpi=260)
    plt.close(fig)
    return path


def make_vertical_gravity_variant(grid, rho, sigma, weight, curves):
    _mass, phi = solve_newtonian(grid, rho)
    _dphi_dR, dphi_dz = gradients(grid, phi)
    kz = np.abs(dphi_dz)

    fig = plt.figure(figsize=(14.6, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.24)
    ax0 = fig.add_subplot(gs[0, 0])
    draw_spiral_mass_panel(fig, ax0, grid, sigma, weight, curves)

    ax1 = fig.add_subplot(gs[0, 1])
    R = grid.R
    z = grid.z[grid.z >= 0]
    kz_pos = kz[:, grid.z >= 0]
    mask_R = (R >= 1.0) & (R <= 35.0)
    mask_z = (z >= 0.05) & (z <= 8.0)
    image = ax1.pcolormesh(
        R[mask_R],
        z[mask_z],
        np.maximum(kz_pos[np.ix_(mask_R, mask_z)].T, 1.0),
        shading="auto",
        cmap="Greys",
        norm=LogNorm(vmin=10.0, vmax=max(3.0e4, float(np.nanpercentile(kz_pos[np.ix_(mask_R, mask_z)], 99.5)))),
    )
    levels = [30, 100, 300, 1000, 3000, 10000]
    cs = ax1.contour(
        R[mask_R],
        z[mask_z],
        kz_pos[np.ix_(mask_R, mask_z)].T,
        levels=levels,
        colors="white",
        linewidths=0.65,
        alpha=0.78,
    )
    ax1.clabel(cs, inline=True, fontsize=7, fmt="%g")
    cb = fig.colorbar(image, ax=ax1, pad=0.012, fraction=0.047)
    cb.set_label(r"$|K_{z,N}|=|\partial\Phi_N/\partial z|$ [km$^2$ s$^{-2}$ kpc$^{-1}$]", fontsize=9.5)
    cb.ax.tick_params(labelsize=9)
    ax1.set_xlabel(r"$R$ [kpc]", fontsize=12)
    ax1.set_ylabel(r"$z$ [kpc]", fontsize=12)
    ax1.set_title(r"Newtonian vertical gravity, $R>0$, $z>0$", fontsize=12, pad=8)
    style(ax1)

    fig.suptitle(
        "Internal diagnostic: spiral tracers and the axisymmetric vertical baryonic field",
        fontsize=14,
        y=0.98,
    )
    fig.text(
        0.515,
        0.035,
        "Left: non-axisymmetric tracers over the axisymmetric mass closure. Right: the vertical field actually supplied by the axisymmetric baryonic potential.",
        ha="center",
        va="center",
        fontsize=9.2,
    )
    fig.subplots_adjust(left=0.055, right=0.965, bottom=0.11, top=0.88)
    path = FIG / "fig2_internal_spiral_tracers_plus_vertical_gravity.png"
    fig.savefig(path, dpi=260)
    plt.close(fig)
    return path


def make_density_quadrant_variant(grid, rho, sigma, weight, curves):
    rho_pc3 = rho / 1.0e9

    fig = plt.figure(figsize=(14.6, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.24)
    ax0 = fig.add_subplot(gs[0, 0])
    draw_spiral_mass_panel(fig, ax0, grid, sigma, weight, curves)

    ax1 = fig.add_subplot(gs[0, 1])
    R = grid.R
    z = grid.z[grid.z >= 0]
    rho_pos = rho_pc3[:, grid.z >= 0]
    mask_R = (R >= 0.0) & (R <= 35.0)
    mask_z = (z >= 0.0) & (z <= 8.0)
    image = ax1.pcolormesh(
        R[mask_R],
        z[mask_z],
        np.maximum(rho_pos[np.ix_(mask_R, mask_z)].T, 1.0e-8),
        shading="auto",
        cmap="Greys",
        norm=LogNorm(vmin=1.0e-7, vmax=max(1.0e1, float(np.nanpercentile(rho_pos[np.ix_(mask_R, mask_z)], 99.8)))),
    )
    levels = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0]
    cs = ax1.contour(
        R[mask_R],
        z[mask_z],
        rho_pos[np.ix_(mask_R, mask_z)].T,
        levels=levels,
        colors="white",
        linewidths=0.65,
        alpha=0.78,
    )
    ax1.clabel(cs, inline=True, fontsize=7, fmt=lambda x: rf"$10^{{{int(np.log10(x))}}}$")
    cb = fig.colorbar(image, ax=ax1, pad=0.012, fraction=0.047)
    cb.set_label(r"$\rho_b$ [$M_\odot$ pc$^{-3}$]", fontsize=9.5)
    cb.ax.tick_params(labelsize=9)
    ax1.set_xlabel(r"$R$ [kpc]", fontsize=12)
    ax1.set_ylabel(r"$z$ [kpc]", fontsize=12)
    ax1.set_title(r"Central baryonic density closure, $R>0$, $z>0$", fontsize=12, pad=8)
    style(ax1)

    fig.suptitle(
        "Internal diagnostic: spiral tracers and the axisymmetric baryonic density quadrant",
        fontsize=14,
        y=0.98,
    )
    fig.text(
        0.515,
        0.035,
        "Left: observed non-axisymmetric tracer geometry. Right: the axisymmetric density closure used to compute the baryonic potential.",
        ha="center",
        va="center",
        fontsize=9.2,
    )
    fig.subplots_adjust(left=0.055, right=0.935, bottom=0.11, top=0.88)
    path = FIG / "fig2_internal_spiral_tracers_plus_density_quadrant.png"
    fig.savefig(path, dpi=260)
    plt.close(fig)
    return path


def make_baryonic_curve_variant(grid, sigma, weight, curves):
    radial = read_table(OUT / "fig3b_mc32_stochastic_radial_percentiles.csv")

    fig = plt.figure(figsize=(14.6, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.24)
    ax0 = fig.add_subplot(gs[0, 0])
    draw_spiral_mass_panel(fig, ax0, grid, sigma, weight, curves)

    ax1 = fig.add_subplot(gs[0, 1])
    R = radial["R_kpc"]
    X = np.log1p(R)
    ax1.fill_between(
        X,
        radial["Baryonic_baseline_min"],
        radial["Baryonic_baseline_max"],
        color="#88bde6",
        alpha=0.13,
        linewidth=0,
        label="full envelope",
    )
    ax1.fill_between(
        X,
        radial["Baryonic_reconstructed_p16"],
        radial["Baryonic_reconstructed_p84"],
        color="#6fa8dc",
        alpha=0.32,
        linewidth=0,
        label=r"$p_{16}$--$p_{84}$",
    )
    ax1.plot(X, radial["Baryonic_reconstructed_p50"], color="#2b6c9e", lw=2.8, label=r"final $v_N$ median")
    ticks = np.array([1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 100, 200, 400], dtype=float)
    ax1.set_xlim(np.log1p(1), np.log1p(400))
    ax1.set_ylim(0, 230)
    ax1.set_xticks(np.log1p(ticks))
    ax1.set_xticklabels([str(int(t)) for t in ticks])
    ax1.set_xlabel(r"$R$ [kpc]", fontsize=12)
    ax1.set_ylabel(r"$v_N(R)$ [km s$^{-1}$]", fontsize=12)
    ax1.set_title("Final baryonic circular-speed baseline", fontsize=12, pad=8)
    ax1.legend(frameon=False, fontsize=9.5, loc="upper right")
    style(ax1)

    inset = ax1.inset_axes([0.095, 0.105, 0.52, 0.36])
    zoom = (R >= 1.0) & (R <= 25.0)
    inset.fill_between(
        R[zoom],
        radial["Baryonic_baseline_min"][zoom],
        radial["Baryonic_baseline_max"][zoom],
        color="#88bde6",
        alpha=0.14,
        linewidth=0,
    )
    inset.fill_between(
        R[zoom],
        radial["Baryonic_reconstructed_p16"][zoom],
        radial["Baryonic_reconstructed_p84"][zoom],
        color="#6fa8dc",
        alpha=0.34,
        linewidth=0,
    )
    inset.plot(R[zoom], radial["Baryonic_reconstructed_p50"][zoom], color="#2b6c9e", lw=2.1)
    inset.set_xlim(1, 25)
    inset.set_ylim(120, 220)
    inset.set_xticks([1, 5, 10, 15, 20, 25])
    inset.set_yticks([140, 170, 200])
    inset.tick_params(labelsize=7.8, direction="in", top=True, right=True, length=3)
    inset.set_title(r"inner detail", fontsize=8.2, pad=2)
    for spine in inset.spines.values():
        spine.set_linewidth(0.75)

    fig.suptitle(
        "Internal diagnostic: spiral tracers and the final radial baryonic baseline",
        fontsize=14,
        y=0.98,
    )
    fig.text(
        0.515,
        0.035,
        "Left: observed non-axisymmetric tracer geometry. Right: the axisymmetric radial baryonic baseline used by the stochastic model refits.",
        ha="center",
        va="center",
        fontsize=9.2,
    )
    fig.subplots_adjust(left=0.055, right=0.965, bottom=0.11, top=0.88)
    path = FIG / "fig2_internal_spiral_tracers_plus_baryonic_curve.png"
    fig.savefig(path, dpi=260)
    plt.close(fig)
    return path


def copy_to_overleaf(paths):
    if not OVERLEAF.exists():
        return
    (OVERLEAF / "figures").mkdir(exist_ok=True)
    (OVERLEAF / "data").mkdir(exist_ok=True)
    (OVERLEAF / "scripts").mkdir(exist_ok=True)
    for path in paths:
        if path.suffix.lower() == ".png":
            target = OVERLEAF / "figures" / path.name
        else:
            target = OVERLEAF / "data" / path.name
        target.write_bytes(path.read_bytes())
    (OVERLEAF / "scripts" / Path(__file__).name).write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")


def main():
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    grid, rho, sigma, weight = surface_density_closure()
    curves, rows = arm_loci_reid2019()
    arm_path = write_arm_file(rows)
    fig_path = make_figure(grid, sigma, weight, curves)
    vertical_path = make_vertical_gravity_variant(grid, rho, sigma, weight, curves)
    density_quadrant_path = make_density_quadrant_variant(grid, rho, sigma, weight, curves)
    radial_path = make_baryonic_curve_variant(grid, sigma, weight, curves)
    summary_path = write_summary(grid, sigma, arm_path, fig_path, vertical_path, radial_path)
    copy_to_overleaf([fig_path, vertical_path, density_quadrant_path, radial_path, arm_path, summary_path])
    print(f"wrote {fig_path}")
    print(f"wrote {vertical_path}")
    print(f"wrote {density_quadrant_path}")
    print(f"wrote {radial_path}")
    print(f"wrote {arm_path}")
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()

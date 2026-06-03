"""Internal baryonic-field and baryonic-density diagnostic figures.

These figures are not part of the publication manuscript by default.  They
visualize the common baryonic input used by the stochastic Fig. 1 analysis:

1. A cylindrical diagnostic of the adopted Newtonian baryonic field and its
   radial/vertical uncertainty.
2. A Cartesian view of the central three-dimensional baryonic density closure.

The density panel is a model closure, not a direct observational map.  The
uncertainty bands in the field diagnostic come from the same stochastic
radial--vertical baryonic family used in the main comparison.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  needed for projection="3d"

from build_qumond_mcgaugh_imig_3d import build_density
from build_qumond_calibrated_3d import radial_speed, solve_newtonian
from cylindrical_solver import gradients, interp2, make_grid


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
FIG = ROOT / "figures"
OVERLEAF = ROOT.parent / "vertical_gravity_hmg_overleaf"


def read_table(path: Path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def smooth_positive(values, floor=1.0e-30):
    return np.maximum(np.asarray(values, dtype=float), floor)


def style_axes(ax):
    ax.tick_params(labelsize=10, direction="in", top=True, right=True, length=4)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


def compute_central_closure():
    grid = make_grid(r_min=0.0, r_max=70.0, z_max=16.0, nR=221, nz=321)
    rho, sigma_bulge, sigma_stellar, sigma_gas, weight = build_density(grid)
    mass, phi = solve_newtonian(grid, rho)
    dphi_dR, dphi_dz = gradients(grid, phi)
    return grid, rho, phi, dphi_dR, dphi_dz, sigma_bulge, sigma_stellar, sigma_gas, weight, mass


def make_field_figure(grid, phi, dphi_dz):
    radial = read_table(OUT / "fig3b_mc32_stochastic_radial_percentiles.csv")
    vertical = read_table(OUT / "fig3b_mc32_stochastic_vertical_percentiles.csv")

    fig = plt.figure(figsize=(14.5, 5.1), constrained_layout=False)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.18, 1.0, 1.05], wspace=0.34)

    # Panel A: median Newtonian vertical potential map from the central 3D closure.
    ax0 = fig.add_subplot(gs[0, 0])
    R_map = grid.R
    z_map = grid.z[grid.z >= 0]
    phi_pos = phi[:, grid.z >= 0]
    phi_mid = interp2(grid, phi, R_map, np.zeros_like(R_map))
    delta_phi = phi_pos - phi_mid[:, None]
    delta_phi = np.maximum(delta_phi, 0.0)
    mask_R = (R_map >= 1.0) & (R_map <= 35.0)
    mask_z = z_map <= 8.0
    image = ax0.pcolormesh(
        R_map[mask_R],
        z_map[mask_z],
        delta_phi[np.ix_(mask_R, mask_z)].T,
        shading="auto",
        cmap="cividis",
        norm=LogNorm(vmin=30.0, vmax=max(3.0e4, float(np.nanmax(delta_phi[np.ix_(mask_R, mask_z)])))),
    )
    levels = [100, 300, 1000, 3000, 10000, 30000]
    cs = ax0.contour(
        R_map[mask_R],
        z_map[mask_z],
        delta_phi[np.ix_(mask_R, mask_z)].T,
        levels=levels,
        colors="white",
        linewidths=0.65,
        alpha=0.75,
    )
    ax0.clabel(cs, inline=True, fontsize=7, fmt="%g")
    cb = fig.colorbar(image, ax=ax0, pad=0.015, fraction=0.048)
    cb.set_label(r"$\Delta\Phi_N(R,z)$ [km$^2$ s$^{-2}$]", fontsize=10)
    cb.ax.tick_params(labelsize=9)
    ax0.set_xlabel(r"$R$ [kpc]", fontsize=12)
    ax0.set_ylabel(r"$z$ [kpc]", fontsize=12)
    ax0.set_title("Newtonian vertical potential", fontsize=12, pad=7)
    style_axes(ax0)

    # Panel B: vertical profiles from the stochastic baryonic family.
    ax1 = fig.add_subplot(gs[0, 1])
    target_R = [7.79, 8.17, 9.14, 9.88, 10.95]
    colors = plt.cm.magma(np.linspace(0.18, 0.82, len(target_R)))
    for rr, color in zip(target_R, colors):
        sel = np.isclose(vertical["R_kpc"], rr)
        if np.count_nonzero(sel) < 2:
            continue
        order = np.argsort(vertical["z_kpc"][sel])
        z = vertical["z_kpc"][sel][order]
        p16 = vertical["Baryonic_reconstructed_p16"][sel][order]
        p50 = vertical["Baryonic_reconstructed_p50"][sel][order]
        p84 = vertical["Baryonic_reconstructed_p84"][sel][order]
        ax1.fill_between(z, p16, p84, color=color, alpha=0.18, linewidth=0)
        ax1.plot(z, p50, color=color, lw=2.0, label=fr"$R={rr:.2f}$ kpc")
    ax1.set_xlabel(r"$z$ [kpc]", fontsize=12)
    ax1.set_ylabel(r"$\Delta\Phi_N$ [km$^2$ s$^{-2}$]", fontsize=12)
    ax1.set_title("Vertical baryonic profiles", fontsize=12, pad=7)
    ax1.legend(frameon=False, fontsize=9, loc="upper left", handlelength=1.7)
    style_axes(ax1)

    # Panel C: radial baryonic circular-speed family used by the refits.
    ax2 = fig.add_subplot(gs[0, 2])
    R = radial["R_kpc"]
    ax2.fill_between(
        R,
        radial["Baryonic_baseline_min"],
        radial["Baryonic_baseline_max"],
        color="#88bde6",
        alpha=0.13,
        linewidth=0,
        label="full envelope",
    )
    ax2.fill_between(
        R,
        radial["Baryonic_reconstructed_p16"],
        radial["Baryonic_reconstructed_p84"],
        color="#6fa8dc",
        alpha=0.30,
        linewidth=0,
        label=r"$p_{16}$--$p_{84}$",
    )
    ax2.plot(R, radial["Baryonic_reconstructed_p50"], color="#377eb8", lw=2.6, label=r"$p_{50}$")
    # Consistency check: directly reconstructed central 3D radial speed.
    r_sample = R[(R >= 1.0) & (R <= 60.0)]
    vn_direct = radial_speed(grid, phi, r_sample)
    ax2.plot(r_sample, vn_direct, color="black", lw=1.0, alpha=0.55, ls=":", label="central 3D closure")
    ax2.set_xscale("log")
    ax2.set_xlim(1, 400)
    ax2.set_ylim(0, 230)
    ax2.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 400])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel(r"$R$ [kpc]", fontsize=12)
    ax2.set_ylabel(r"$v_N(R)$ [km s$^{-1}$]", fontsize=12)
    ax2.set_title("Radial baryonic translation", fontsize=12, pad=7)
    ax2.legend(frameon=False, fontsize=9, loc="upper right", handlelength=2.2)
    style_axes(ax2)

    fig.suptitle("Internal diagnostic: common baryonic field used by the radial--vertical fits", fontsize=14, y=0.99)
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.15, top=0.88)
    path = FIG / "fig2_internal_baryonic_field_uncertainty.png"
    fig.savefig(path, dpi=250)
    plt.close(fig)
    return path


def interp_rho_to_cartesian(grid, rho, x, y, z):
    R = np.sqrt(x * x + y * y)
    return interp2(grid, rho, np.asarray(R).ravel(), np.asarray(z).ravel()).reshape(np.shape(R))


def make_density_figure(grid, rho, sigma_bulge, sigma_stellar, sigma_gas):
    rho_pc3 = rho / 1.0e9
    sigma_total = sigma_bulge + sigma_stellar + sigma_gas

    fig = plt.figure(figsize=(14.8, 5.2), constrained_layout=False)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.02, 1.05, 1.35], wspace=0.28)

    # Face-on projected surface density in Cartesian coordinates.
    ax0 = fig.add_subplot(gs[0, 0])
    x = np.linspace(-25, 25, 260)
    y = np.linspace(-25, 25, 260)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    rr = np.sqrt(xx * xx + yy * yy)
    sigma_xy = np.interp(rr, grid.R, sigma_total, left=sigma_total[0], right=sigma_total[-1])
    im0 = ax0.pcolormesh(
        x,
        y,
        smooth_positive(sigma_xy),
        shading="auto",
        cmap="mako" if "mako" in plt.colormaps() else "viridis",
        norm=LogNorm(vmin=0.02, vmax=max(1.0e4, float(np.nanmax(sigma_xy)))),
    )
    ax0.contour(x, y, sigma_xy, levels=[0.1, 1, 10, 100, 1000], colors="white", linewidths=0.55, alpha=0.7)
    cb0 = fig.colorbar(im0, ax=ax0, pad=0.012, fraction=0.047)
    cb0.set_label(r"$\Sigma_b$ [$M_\odot$ pc$^{-2}$]", fontsize=10)
    cb0.ax.tick_params(labelsize=9)
    ax0.set_aspect("equal")
    ax0.set_xlabel(r"$x$ [kpc]", fontsize=12)
    ax0.set_ylabel(r"$y$ [kpc]", fontsize=12)
    ax0.set_title("Face-on column density", fontsize=12, pad=7)
    style_axes(ax0)

    # Edge-on volume density at y=0.
    ax1 = fig.add_subplot(gs[0, 1])
    x2 = np.linspace(-35, 35, 330)
    z2 = np.linspace(-8, 8, 220)
    xx2, zz2 = np.meshgrid(x2, z2, indexing="xy")
    rho_xz = interp_rho_to_cartesian(grid, rho_pc3, xx2, np.zeros_like(xx2), zz2)
    im1 = ax1.pcolormesh(
        x2,
        z2,
        smooth_positive(rho_xz, 1e-8),
        shading="auto",
        cmap="cividis",
        norm=LogNorm(vmin=1e-7, vmax=max(1e-1, float(np.nanmax(rho_xz)))),
    )
    ax1.contour(x2, z2, rho_xz, levels=[1e-6, 1e-5, 1e-4, 1e-3, 1e-2], colors="white", linewidths=0.55, alpha=0.75)
    cb1 = fig.colorbar(im1, ax=ax1, pad=0.012, fraction=0.047)
    cb1.set_label(r"$\rho_b$ [$M_\odot$ pc$^{-3}$]", fontsize=10)
    cb1.ax.tick_params(labelsize=9)
    ax1.set_xlabel(r"$x$ [kpc]", fontsize=12)
    ax1.set_ylabel(r"$z$ [kpc]", fontsize=12)
    ax1.set_title("Edge-on volume density", fontsize=12, pad=7)
    style_axes(ax1)

    # Three-dimensional Cartesian slice stack: several z slices plus a vertical cut.
    ax2 = fig.add_subplot(gs[0, 2], projection="3d")
    x3 = np.linspace(-22, 22, 95)
    y3 = np.linspace(-22, 22, 95)
    xx3, yy3 = np.meshgrid(x3, y3, indexing="xy")
    norm = LogNorm(vmin=1e-7, vmax=max(1e-2, float(np.nanpercentile(rho_pc3, 99.5))))
    cmap = plt.get_cmap("cividis")
    for zlev, alpha in [(0.0, 0.72), (0.8, 0.42), (2.0, 0.25), (4.0, 0.18)]:
        rho_slice = interp_rho_to_cartesian(grid, rho_pc3, xx3, yy3, np.full_like(xx3, zlev))
        colors = cmap(norm(smooth_positive(rho_slice, 1e-8)))
        colors[..., -1] = alpha
        ax2.plot_surface(xx3, yy3, np.full_like(xx3, zlev), rstride=2, cstride=2, facecolors=colors, linewidth=0, shade=False)
    # Add one vertical meridional curtain for scale and vertical structure.
    xcur = np.linspace(-22, 22, 110)
    zcur = np.linspace(0, 7, 70)
    xxcur, zzcur = np.meshgrid(xcur, zcur, indexing="xy")
    rhocur = interp_rho_to_cartesian(grid, rho_pc3, xxcur, np.zeros_like(xxcur), zzcur)
    colors = cmap(norm(smooth_positive(rhocur, 1e-8)))
    colors[..., -1] = 0.42
    ax2.plot_surface(xxcur, np.zeros_like(xxcur), zzcur, rstride=1, cstride=2, facecolors=colors, linewidth=0, shade=False)
    ax2.set_xlabel(r"$x$ [kpc]", labelpad=8, fontsize=10)
    ax2.set_ylabel(r"$y$ [kpc]", labelpad=8, fontsize=10)
    ax2.set_zlabel(r"$z$ [kpc]", labelpad=6, fontsize=10)
    ax2.set_xlim(-22, 22)
    ax2.set_ylim(-22, 22)
    ax2.set_zlim(0, 7)
    ax2.view_init(elev=24, azim=-55)
    ax2.set_title("Cartesian density slices", fontsize=12, pad=8)
    ax2.tick_params(labelsize=8, pad=1)
    ax2.xaxis.pane.set_alpha(0.0)
    ax2.yaxis.pane.set_alpha(0.0)
    ax2.zaxis.pane.set_alpha(0.0)

    fig.suptitle("Internal diagnostic: central 3D baryonic density closure", fontsize=14, y=0.99)
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.12, top=0.88)
    path = FIG / "fig2_internal_baryonic_density_cartesian_3d.png"
    fig.savefig(path, dpi=250)
    plt.close(fig)
    return path


def write_summary(grid, rho, mass, field_path, density_path):
    rho_pc3 = rho / 1.0e9
    rows = [
        ("baryonic_mass_Msun", mass),
        ("grid_R_min_kpc", float(grid.R.min())),
        ("grid_R_max_kpc", float(grid.R.max())),
        ("grid_z_min_kpc", float(grid.z.min())),
        ("grid_z_max_kpc", float(grid.z.max())),
        ("rho_p50_Msun_pc3", float(np.percentile(rho_pc3, 50))),
        ("rho_p95_Msun_pc3", float(np.percentile(rho_pc3, 95))),
        ("rho_p99_Msun_pc3", float(np.percentile(rho_pc3, 99))),
        ("field_figure", field_path.name),
        ("density_figure", density_path.name),
    ]
    path = OUT / "internal_baryonic_3d_figure_summary.csv"
    with path.open("w", encoding="utf-8") as handle:
        handle.write("quantity,value\n")
        for key, value in rows:
            handle.write(f"{key},{value}\n")
    return path


def copy_to_overleaf(paths):
    if not OVERLEAF.exists():
        return
    (OVERLEAF / "figures").mkdir(exist_ok=True)
    (OVERLEAF / "data").mkdir(exist_ok=True)
    for path in paths:
        target_dir = OVERLEAF / ("figures" if path.suffix.lower() == ".png" else "data")
        target = target_dir / path.name
        target.write_bytes(path.read_bytes())


def main():
    FIG.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    grid, rho, phi, _dphi_dR, dphi_dz, sigma_bulge, sigma_stellar, sigma_gas, _weight, mass = compute_central_closure()
    field_path = make_field_figure(grid, phi, dphi_dz)
    density_path = make_density_figure(grid, rho, sigma_bulge, sigma_stellar, sigma_gas)
    summary_path = write_summary(grid, rho, mass, field_path, density_path)
    copy_to_overleaf([field_path, density_path, summary_path])
    print(f"wrote {field_path}")
    print(f"wrote {density_path}")
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()

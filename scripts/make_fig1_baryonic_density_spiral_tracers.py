"""Make the publication baryonic-density/tracer figure.

This figure separates the axisymmetric baryonic mass closure used in the
dynamical fits from non-axisymmetric spiral-arm tracer geometry.  The spiral
curves are diagnostic arm loci, not additional mass in the axisymmetric
potential.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from build_qumond_mcgaugh_imig_3d import build_density
from cylindrical_solver import make_grid


ROOT = Path(__file__).resolve().parents[1]s[1]
FIG = ROOT / "figures"
OUT = ROOT / "data"


def arm_loci_reid2019():
    arms = [
        ("Norma--Outer", "#2c7fb8", 12.0, 4.1, -20.0, (-430.0, 430.0)),
        ("Scutum--Centaurus", "#41ab5d", 12.4, 4.6, 40.0, (-430.0, 430.0)),
        ("Sagittarius--Carina", "#feb24c", 6.9, 6.2, 95.0, (-430.0, 430.0)),
        ("Local--Orion", "#7a5195", 10.1, 8.2, 135.0, (-210.0, 260.0)),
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
        curves[name] = {"x": x, "y": y, "color": color}
        for xx, yy, rr, tt in zip(x, y, radius, theta):
            rows.append((name, xx, yy, rr, np.rad2deg(tt), pitch_deg, r_ref, phase_deg))
    return curves, rows


def write_loci(rows):
    OUT.mkdir(exist_ok=True)
    path = OUT / "fig1_spiral_arm_loci_diagnostic.csv"
    with path.open("w", encoding="utf-8") as handle:
        handle.write("arm,x_kpc,y_kpc,R_kpc,theta_deg,pitch_deg,R_ref_kpc,theta_ref_deg\n")
        for row in rows:
            handle.write(",".join([row[0]] + [f"{float(value):.8g}" for value in row[1:]]) + "\n")


def style(ax):
    ax.tick_params(direction="in", top=True, right=True, labelsize=10, length=4)
    for spine in ax.spines.values():
        spine.set_linewidth(0.85)


def main():
    FIG.mkdir(exist_ok=True)
    grid = make_grid(r_min=0.0, r_max=70.0, z_max=16.0, nR=221, nz=321)
    rho, sigma_bulge, sigma_stellar, sigma_gas, _weight = build_density(grid)
    rho_pc3 = rho / 1.0e9
    sigma = sigma_bulge + sigma_stellar + sigma_gas
    curves, rows = arm_loci_reid2019()
    write_loci(rows)

    fig = plt.figure(figsize=(12.8, 5.7))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.04], wspace=0.25)

    ax0 = fig.add_subplot(gs[0, 0])
    x = np.linspace(-23.0, 23.0, 420)
    y = np.linspace(-23.0, 23.0, 420)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    rr = np.sqrt(xx * xx + yy * yy)
    sigma_xy = np.interp(rr, grid.R, sigma, left=sigma[0], right=sigma[-1])
    im0 = ax0.pcolormesh(
        x,
        y,
        np.maximum(sigma_xy, 1e-4),
        shading="auto",
        cmap="Greys",
        norm=LogNorm(vmin=0.03, vmax=max(2.0e4, float(np.nanmax(sigma_xy)))),
        alpha=0.72,
    )
    for name, data in curves.items():
        ax0.plot(data["x"], data["y"], color=data["color"], lw=2.55, alpha=0.94, label=name)
    ax0.scatter([0], [0], marker="*", s=95, color="black", zorder=8, label="Galactic centre")
    ax0.scatter([8.15], [0], marker=r"$\odot$", s=115, color="#d7301f", zorder=9, label="Sun")
    ax0.set_aspect("equal")
    ax0.set_xlim(-23, 23)
    ax0.set_ylim(-23, 23)
    ax0.set_xlabel(r"$x$ [kpc]", fontsize=12)
    ax0.set_ylabel(r"$y$ [kpc]", fontsize=12)
    ax0.text(0.025, 0.965, "(a)", transform=ax0.transAxes, ha="left", va="top", fontsize=12)
    cb0 = fig.colorbar(im0, ax=ax0, pad=0.012, fraction=0.046)
    cb0.set_label(r"$\Sigma_b$ [$M_\odot$ pc$^{-2}$]", fontsize=10)
    cb0.ax.tick_params(labelsize=9)
    leg = ax0.legend(frameon=True, fontsize=8.3, loc="lower left", ncol=2, handlelength=2.25, columnspacing=0.75)
    leg.get_frame().set_alpha(0.86)
    leg.get_frame().set_linewidth(0.0)
    style(ax0)

    ax1 = fig.add_subplot(gs[0, 1])
    R = grid.R
    z = grid.z[grid.z >= 0]
    rho_pos = rho_pc3[:, grid.z >= 0]
    mask_R = (R >= 0.0) & (R <= 35.0)
    mask_z = (z >= 0.0) & (z <= 8.0)
    im1 = ax1.pcolormesh(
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
        alpha=0.82,
    )
    ax1.clabel(cs, inline=True, fontsize=7, fmt=lambda x: rf"$10^{{{int(np.log10(x))}}}$")
    ax1.set_xlabel(r"$R$ [kpc]", fontsize=12)
    ax1.set_ylabel(r"$z$ [kpc]", fontsize=12)
    ax1.text(0.025, 0.965, "(b)", transform=ax1.transAxes, ha="left", va="top", fontsize=12)
    cb1 = fig.colorbar(im1, ax=ax1, pad=0.012, fraction=0.046)
    cb1.set_label(r"$\rho_b$ [$M_\odot$ pc$^{-3}$]", fontsize=10)
    cb1.ax.tick_params(labelsize=9)
    style(ax1)

    fig.subplots_adjust(left=0.055, right=0.965, bottom=0.12, top=0.965)
    path = FIG / "fig1_baryonic_density_spiral_tracers.png"
    fig.savefig(path, dpi=260)
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()


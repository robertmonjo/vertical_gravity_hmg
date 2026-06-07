"""Make the publication baryonic-density/tracer figure.

Panel (a): face-on surface density with Reid+2019 spiral arm loci.
Panel (b): meridional density cross-section.

Density is the Imig 3D structure calibrated to the weighted hybrid baryonic
centre velocity (fig2c_weighted_hybrid_baryon_band.csv), consistent with the
stochastic MC100 ensemble used in all model fits.

Spiral arm curves are purely diagnostic tracer geometry; they are NOT added as
non-axisymmetric mass in the axisymmetric baryonic potential used for the fits.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from build_fig3b_mc20_radialcal_mcgaugh_hybrid import calibrate_imig_density
from cylindrical_solver import make_grid
from SpiralMap import models_ as spiral_models

ROOT   = Path(__file__).resolve().parents[1]
FIG    = ROOT / "figures"
OUT    = ROOT / "data"
R_SUN  = 8.277          # kpc (Reid+2019)
X_SUN_GC = -R_SUN       # GC convention: Sun at (-Rsun, 0)

# Colour scheme matched to the Reid/BeSSeL Scientific American chart.
# 'Outer' arm shown as the unified Norma-Outer red spiral.
REID_STYLE = {
    # name: (hex_color, legend_label, lw)
    "3-kpc":   ("#1a78b4", "3-kpc Arm",                  2.4),
    "Sct-Cen": ("#22b98f", "Scutum–Centaurus Arm",  3.4),
    "Sgr-Car": ("#ba5aa9", "Sagittarius–Carina Arm",3.0),
    "Local":   ("#78c7dd", "Local Arm",                  2.7),
    "Perseus": ("#f39b45", "Perseus Arm",                3.0),
    "Outer":   ("#ef3b3a", "Norma–Outer Arm",       3.0),
}

# Display beta ranges (degrees) per arm, tuned to match the BeSSeL/Reid reference chart.
# Sgr-Car: the visually prominent portion is at β < 0 (the "Carina" side, lower-left of
# the BeSSeL view).  The confirmed VLBI segment (β=2° to 97°) is the "Sagittarius" side
# (right of the display axis) but the arm must extend to β≈-150° to show the full
# Carina portion curving to the lower-left as in the reference images.
DISPLAY_RANGES = {
    "3-kpc":   (-170.0, 165.0),  # nearly full ring around GC at R≈3.5 kpc
    "Sct-Cen": (-340.0, 180.0),  # extended outer arc pointing upward
    "Sgr-Car": (-150.0, 175.0),  # Carina (lower-left) through inner Sagittarius
    "Local":   ( -55.0,  42.0),
    "Perseus": ( -40.0, 180.0),
    "Outer":   ( -50.0, 450.0),  # unified Norma-Outer, inner end touches 3-kpc ring
}


def bessel_view(x_gc, y_gc):
    """Sun-centred display transform: GC appears below the Sun.

    Returns (display_x, display_y) where the Sun is at (0, 0) and the
    Galactic centre is at (0, X_SUN_GC) = (0, -R_SUN).
    """
    return np.asarray(y_gc), X_SUN_GC - np.asarray(x_gc)


def arm_loci_reid2019():
    """Return Reid+2019 spiral arm loci.

    Each arm is drawn over its full DISPLAY_RANGES beta interval.  The
    confirmed (VLBI-georeferenced) segment is overlaid slightly thicker to
    distinguish it from the extrapolated extension.

    Returns
    -------
    curves : dict  {arm_name: {...}}
    rows   : list  (arm, x_gc, y_gc, R_gc, beta_deg, source)
    """
    reid = spiral_models.reid_spiral()
    curves = {}
    rows = []

    for name, (color, label, lw) in REID_STYLE.items():
        params  = reid.getparams(name)
        b0_min, b0_max = params["beta_min"], params["beta_max"]

        # Full display range (extension + confirmed)
        d_min, d_max = DISPLAY_RANGES.get(name, (b0_min - 80, b0_max + 80))
        params_disp = dict(params)
        params_disp["beta_min"] = d_min
        params_disp["beta_max"] = d_max
        xk_d, yk_d = reid.model_(params_disp)[:2]
        xp_d, yp_d = bessel_view(xk_d, yk_d)

        # Confirmed (georeferenced) segment for the thicker overlay
        xk, yk = reid.model_(params)[:2]
        xp_c, yp_c = bessel_view(xk, yk)

        # CSV rows for the confirmed segment only
        rgc  = np.sqrt(xk**2 + yk**2)
        beta = np.degrees(np.arctan2(yk, -xk))
        for xx, yy, rr, bb in zip(xk, yk, rgc, beta):
            rows.append((name, float(xx), float(yy), float(rr), float(bb),
                         "Reid_2019_observed_segment"))

        curves[name] = {
            "x_disp": xp_d, "y_disp": yp_d,   # full display arc
            "x_conf": xp_c, "y_conf": yp_c,   # confirmed segment (thicker)
            "color":  color,
            "label":  label,
            "lw":     lw,
        }

    return curves, rows


def write_loci(rows):
    OUT.mkdir(exist_ok=True)
    path = OUT / "fig1_spiral_arm_loci_diagnostic.csv"
    with path.open("w", encoding="utf-8") as fh:
        fh.write("arm,x_gc_kpc,y_gc_kpc,R_gc_kpc,beta_deg,source\n")
        for row in rows:
            fh.write(
                ",".join(
                    [row[0]]
                    + [f"{float(v):.8g}" for v in row[1:-1]]
                    + [row[-1]]
                ) + "\n"
            )


def style(ax):
    ax.tick_params(direction="in", top=True, right=True, labelsize=10, length=4)
    for spine in ax.spines.values():
        spine.set_linewidth(0.85)


def main():
    FIG.mkdir(exist_ok=True)

    # ── density model: Imig structure calibrated to weighted hybrid centre ──
    grid = make_grid(r_min=0.0, r_max=70.0, z_max=16.0, nR=221, nz=321)
    band = np.genfromtxt(
        ROOT / "outputs" / "fig2c_weighted_hybrid_baryon_band.csv",
        delimiter=",", names=True, dtype=None, encoding="utf-8",
    )
    rho, _mass, _weights, _rms = calibrate_imig_density(
        grid, band["R_kpc"], band["hybrid_center"]
    )
    rho_pc3 = rho / 1.0e9
    # Surface density: integrate over |z|, factor 2 for disc symmetry
    sigma = 2.0 * np.trapezoid(rho[:, grid.z >= 0], x=grid.z[grid.z >= 0], axis=1) / 1e6

    # ── spiral arm loci ──────────────────────────────────────
    curves, rows = arm_loci_reid2019()
    write_loci(rows)

    # ── figure layout (explicit axes positions) ──────────────
    # Panel (a) xlim range = 52 kpc, ylim range = 48 kpc → ratio 52/48.
    # Setting axes box to exactly that ratio means set_aspect("equal") fills
    # the box perfectly with zero whitespace on any side.
    # Panel (b) gets the same box dimensions → both panels visually identical size.
    # All margins in absolute inches so FW is fully determined, not guessed.
    # GAP must fit: tick-labels+ylabel of cbar(a)  +  yticks+ylabel of panel(b).
    # RM  must fit: tick-labels+ylabel of cbar(b).
    _AH  = 4.00            # axes height [in]
    _AW  = _AH * 52 / 48   # axes width  [in]  (= 4.333; exact 52:48 → no whitespace)
    _CBW = 0.20            # colorbar width [in]
    _CBP = 0.07            # axes → colorbar pad [in]
    _LM  = 0.85            # left margin [in]
    _BOT = 0.62            # bottom margin [in]
    _GAP = 1.35            # gap cbar(a) right-edge → panel(b) left-edge [in]
    _RM  = 0.90            # right margin [in]  (tick-labels + ylabel of cbar b)
    FH   = 4.75
    FW   = _LM + _AW + _CBP + _CBW + _GAP + _AW + _CBP + _CBW + _RM

    AH  = _AH  / FH;  AW  = _AW  / FW
    CBW = _CBW / FW;  CBP = _CBP / FW
    GAP = _GAP / FW;  L0  = _LM  / FW;  BOT = _BOT / FH

    X1 = L0  + AW  + CBP          # colorbar (a) left
    X2 = X1  + CBW + GAP          # panel    (b) left
    X3 = X2  + AW  + CBP          # colorbar (b) left

    fig  = plt.figure(figsize=(FW, FH))
    ax0  = fig.add_axes([L0, BOT, AW,  AH])
    cax0 = fig.add_axes([X1, BOT, CBW, AH])
    ax1  = fig.add_axes([X2, BOT, AW,  AH])
    cax1 = fig.add_axes([X3, BOT, CBW, AH])

    # ── Panel (a): face-on map ────────────────────────────────

    # surface-density background
    x  = np.linspace(-26.0, 26.0, 460)
    y  = np.linspace(-32.0, 16.0, 460)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    x_gc  = X_SUN_GC - yy      # inverse of bessel_view
    y_gc  = xx
    rr    = np.sqrt(x_gc**2 + y_gc**2)
    sigma_xy = np.interp(rr, grid.R, sigma, left=sigma[0], right=sigma[-1])
    im0 = ax0.pcolormesh(
        x, y,
        np.maximum(sigma_xy, 1e-4),
        shading="auto",
        cmap="Greys",
        norm=LogNorm(vmin=float(np.nanmin(sigma_xy[sigma_xy > 0])),
                     vmax=1.0e3),
        alpha=0.72,
    )

    # spiral arms: full display arc first, confirmed segment slightly thicker on top
    for name, data in curves.items():
        lbl = data["label"] if data["label"] is not None else "_nolegend_"
        ax0.plot(data["x_disp"], data["y_disp"],
                 color=data["color"], lw=data["lw"] * 0.65,
                 alpha=0.50, zorder=5)
        ax0.plot(data["x_conf"], data["y_conf"],
                 color=data["color"], lw=data["lw"],
                 alpha=0.90, zorder=6, label=lbl)

    # crosshair at Sun
    ax0.axhline(0.0, color="white", lw=0.8, alpha=0.42, zorder=4)
    ax0.axvline(0.0, color="white", lw=0.8, alpha=0.42, zorder=4)

    # markers
    ax0.scatter([0], [X_SUN_GC], marker="*",       s=95,  color="black",   zorder=8,
                label="Galactic centre")
    ax0.scatter([0], [0],        marker=r"$\odot$", s=160, color="#f4df3a", zorder=9,
                linewidth=0.0, label="Sun")

    ax0.set_aspect("equal")
    ax0.set_xlim(-26, 26)
    ax0.set_ylim(-32, 16)
    ax0.set_xlabel(r"$x_\odot$ [kpc]", fontsize=12)
    ax0.set_ylabel(r"$y_\odot$ [kpc]", fontsize=12)
    ax0.text(0.025, 0.965, "(a)", transform=ax0.transAxes,
             ha="left", va="top", fontsize=12)

    cb0 = fig.colorbar(im0, cax=cax0)
    cb0.set_label(r"$\Sigma_b$ [$M_\odot$ pc$^{-2}$]", fontsize=10)
    cb0.ax.tick_params(labelsize=9)

    leg = ax0.legend(frameon=True, fontsize=7.8, loc="lower left",
                     ncol=2, handlelength=2.0, columnspacing=0.6)
    leg.set_zorder(30)
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_alpha(0.58)
    leg.get_frame().set_linewidth(0.0)
    style(ax0)

    # ── Panel (b): meridional cross-section ───────────────────
    R     = grid.R
    z     = grid.z[grid.z >= 0]
    rho_pos = rho_pc3[:, grid.z >= 0]
    mask_R = (R >= 0.0) & (R <= 35.0)
    mask_z = (z >= 0.0) & (z <= 8.0)
    im1 = ax1.pcolormesh(
        R[mask_R], z[mask_z],
        np.maximum(rho_pos[np.ix_(mask_R, mask_z)].T, 1.0e-8),
        shading="auto",
        cmap="Greys",
        norm=LogNorm(
            vmin=1.0e-7,
            vmax=max(1.0e1, float(np.nanpercentile(rho_pos[np.ix_(mask_R, mask_z)], 99.8))),
        ),
    )
    levels = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0]
    cs = ax1.contour(
        R[mask_R], z[mask_z],
        rho_pos[np.ix_(mask_R, mask_z)].T,
        levels=levels,
        colors="white",
        linewidths=0.65,
        alpha=0.82,
    )
    ax1.clabel(cs, inline=True, fontsize=7,
               fmt=lambda x: rf"$10^{{{int(np.log10(x))}}}$")
    ax1.set_xlabel(r"$R$ [kpc]", fontsize=12)
    ax1.set_ylabel(r"$z$ [kpc]", fontsize=12)
    ax1.text(0.025, 0.965, "(b)", transform=ax1.transAxes,
             ha="left", va="top", fontsize=12)
    cb1 = fig.colorbar(im1, cax=cax1)
    cb1.set_label(r"$\rho_b$ [$M_\odot$ pc$^{-3}$]", fontsize=10)
    cb1.ax.tick_params(labelsize=9)
    style(ax1)

    path = FIG / "fig1_baryonic_density_spiral_tracers.png"
    fig.savefig(path, dpi=260)
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

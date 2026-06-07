"""Solve QUMOND from the common Wang et al. (2026) 3D baryonic density.

The stellar discs, gas discs, and bulge are used literally.  No radius-
dependent calibration weights or hybrid radial curve enter this calculation.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from cylindrical_solver import cylindrical_divergence, gradients, interp2, make_grid, solve_axisymmetric
from make_fig2_radial_extended import collect_radial_fit_constraints
from reproduce_fig1_fit import vertical_force_from_phi
from run_comparisons import A0_KMS2_PER_KPC, G, bulge_density, gas_density, nu_mond, stellar_density


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
R_SOLVE_MAX = 60.0
R_BLEND_START = 48.0


def read_table(path: Path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def monopole_boundary(grid, mass: float, mond_kind: str | None = None):
    RR, ZZ = np.meshgrid(grid.R, grid.z, indexing="ij")
    rr = np.sqrt(RR * RR + ZZ * ZZ)
    if mond_kind is None:
        return -G * mass / np.maximum(rr, 1e-6)
    # Integrate the spherical MOND acceleration.  The deep-MOND primitive is
    # logarithmic; using -g(r) * r would incorrectly make the outer boundary
    # almost constant.
    r_eval = np.maximum(rr, 1e-5)
    r_grid = np.geomspace(1e-5, float(np.max(r_eval)) * 1.001, 4000)
    g_n = G * mass / np.maximum(r_grid * r_grid, 1e-12)
    g = nu_mond(g_n / A0_KMS2_PER_KPC, mond_kind) * g_n
    dr = np.diff(r_grid)
    primitive = np.zeros_like(r_grid)
    primitive[1:] = np.cumsum(0.5 * (g[:-1] + g[1:]) * dr)
    return np.interp(r_eval, r_grid, primitive)


def wang2026_baryon_density(RR, ZZ):
    return (
        stellar_density(RR, ZZ, True)
        + stellar_density(RR, ZZ, False)
        + gas_density(RR, ZZ, True)
        + gas_density(RR, ZZ, False)
        + bulge_density(RR, ZZ)
    )


def solve_newtonian(grid, rho):
    mass = float(np.sum(rho * (2.0 * math.pi * grid.R[:, None] * grid.dR * grid.dz)))
    phi = solve_axisymmetric(grid, 4.0 * math.pi * G * rho, monopole_boundary(grid, mass))
    return mass, phi


def radial_speed(grid, phi, radii):
    dphi_dR, _ = gradients(grid, phi)
    return np.sqrt(np.maximum(radii * interp2(grid, dphi_dR, radii, np.zeros_like(radii)), 0.0))


def radial_v2(grid, phi, radii):
    dphi_dR, _ = gradients(grid, phi)
    return radii * interp2(grid, dphi_dR, radii, np.zeros_like(radii))


def outer_speed(radius, mass, kind):
    g_n = G * mass / np.maximum(radius * radius, 1e-30)
    return np.sqrt(np.maximum(radius * nu_mond(g_n / A0_KMS2_PER_KPC, kind) * g_n, 0.0))


def blend_outer(radii, inner, outer):
    result = np.asarray(inner, dtype=float).copy()
    outer_mask = radii >= R_SOLVE_MAX
    result[outer_mask] = outer[outer_mask]
    mid = (radii > R_BLEND_START) & (radii < R_SOLVE_MAX)
    t = (radii[mid] - R_BLEND_START) / (R_SOLVE_MAX - R_BLEND_START)
    smooth = 3.0 * t * t - 2.0 * t * t * t
    result[mid] = (1.0 - smooth) * result[mid] + smooth * outer[mid]
    return result


def main():
    r_line = np.geomspace(1.0, 800.0, 280)
    grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=321)
    RR, ZZ = np.meshgrid(grid.R, grid.z, indexing="ij")
    rho_thin = stellar_density(RR, ZZ, True)
    rho_thick = stellar_density(RR, ZZ, False)
    rho_fixed = gas_density(RR, ZZ, True) + gas_density(RR, ZZ, False) + bulge_density(RR, ZZ)
    mass_thin, phi_thin = solve_newtonian(grid, rho_thin)
    mass_thick, phi_thick = solve_newtonian(grid, rho_thick)
    mass_fixed, phi_fixed = solve_newtonian(grid, rho_fixed)

    from run_comparisons import parse_tex_tables
    rot, vert_obs = parse_tex_tables()
    rv = np.array([row["R_kpc"] for row in vert_obs])
    zv = np.array([row["z_kpc"] for row in vert_obs])
    z0 = np.zeros_like(zv)
    radial_obs, _ = collect_radial_fit_constraints(rot)
    radial_sensitivity, _ = collect_radial_fit_constraints(rot, include_model_dependent=True)
    rr, vv, ss = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    phi_obs = np.array([row["Phi_kms2"] for row in vert_obs])
    sig_phi = np.array([row["sigma_Phi_kms2"] for row in vert_obs])
    sig_z = np.array([row["sigma_z_kpc"] for row in vert_obs])

    def evaluate(kind, scales):
        thin_scale, thick_scale = scales
        rho = thin_scale * rho_thin + thick_scale * rho_thick + rho_fixed
        phi_n = thin_scale * phi_thin + thick_scale * phi_thick + phi_fixed
        mass = thin_scale * mass_thin + thick_scale * mass_thick + mass_fixed
        dphi_dR, dphi_dz = gradients(grid, phi_n)
        gabs = np.sqrt(dphi_dR * dphi_dR + dphi_dz * dphi_dz)
        nu = nu_mond(gabs / A0_KMS2_PER_KPC, kind)
        source = 4.0 * math.pi * G * rho + cylindrical_divergence(grid, (nu - 1.0) * dphi_dR, (nu - 1.0) * dphi_dz)
        phi_q = solve_axisymmetric(grid, source, monopole_boundary(grid, mass, kind))
        v_inner = radial_speed(grid, phi_q, np.minimum(r_line, R_SOLVE_MAX))
        v_outer = outer_speed(r_line, mass, kind)
        vc = blend_outer(r_line, v_inner, v_outer)
        phi = interp2(grid, phi_q, rv, zv) - interp2(grid, phi_q, rv, z0)
        return mass, phi_n, vc, phi

    def primary_chi2(kind, scales):
        _mass, _phi_n, vc, phi = evaluate(kind, scales)
        kz = vertical_force_from_phi(phi, rv, zv)
        sig_eff = np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)
        chi_r = np.sum(((np.interp(rr, r_line, vc) - vv) / ss) ** 2)
        chi_z = np.sum(((phi - phi_obs) / sig_eff) ** 2)
        prior = ((scales[0] - 1.0) / (0.003 / 0.045)) ** 2 + ((scales[1] - 1.0) / (0.0006 / 0.00525)) ** 2
        return float(chi_r + chi_z + prior)

    radial = {"R_kpc": r_line}
    vertical = {"R_kpc": rv, "z_kpc": zv}
    best = {}
    for kind in ("simple", "standard", "rar"):
        fiducial_mass, fiducial_phi_n, fiducial_vc, fiducial_phi = evaluate(kind, np.array([1.0, 1.0]))
        radial[f"QUMOND_{kind}_fiducial"] = fiducial_vc
        vertical[f"QUMOND_{kind}_fiducial"] = fiducial_phi
        result = minimize(
            lambda scales: primary_chi2(kind, scales),
            np.array([1.0, 1.0]),
            method="Nelder-Mead",
            bounds=[(0.3, 2.5), (0.3, 2.5)],
            options={"xatol": 2e-3, "fatol": 1e-2, "maxiter": 90},
        )
        mass, phi_n, vc, phi = evaluate(kind, result.x)
        best[kind] = (result.x, mass, phi_n)
        radial[f"QUMOND_{kind}"] = vc
        vertical[f"QUMOND_{kind}"] = phi
        print(f"QUMOND {kind}: thin={result.x[0]:.6g} thick={result.x[1]:.6g} objective={result.fun:.6g}")

    fiducial_mass = mass_thin + mass_thick + mass_fixed
    fiducial_phi = phi_thin + phi_thick + phi_fixed
    fiducial_inner = radial_speed(grid, fiducial_phi, np.minimum(r_line, R_SOLVE_MAX))
    fiducial_outer = np.sqrt(G * fiducial_mass / np.maximum(r_line, 1e-30))
    radial["Newtonian_fiducial"] = blend_outer(r_line, fiducial_inner, fiducial_outer)

    rr_sens, vv_sens, ss_sens = radial_sensitivity[:, 0], radial_sensitivity[:, 1], radial_sensitivity[:, 2]
    summary = []
    for kind in ("simple", "standard", "rar"):
        for solution, suffix in (("fiducial", "_fiducial"), ("stellar_scales_fit", "")):
            vc = np.interp(rr, radial["R_kpc"], radial[f"QUMOND_{kind}{suffix}"])
            phi = vertical[f"QUMOND_{kind}{suffix}"]
            kz = vertical_force_from_phi(phi, rv, zv)
            sig_eff = np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)
            chi_r = float(np.sum(((vc - vv) / ss) ** 2))
            vc_sens = np.interp(rr_sens, radial["R_kpc"], radial[f"QUMOND_{kind}{suffix}"])
            chi_r_sens = float(np.sum(((vc_sens - vv_sens) / ss_sens) ** 2))
            chi_z = float(np.sum(((phi - phi_obs) / sig_eff) ** 2))
            n_primary = len(rr) + len(phi_obs)
            n_sensitivity = len(rr_sens) + len(phi_obs)
            summary.append(
                (
                    kind, solution, len(rr), chi_r, chi_r / len(rr),
                    n_primary, chi_z, chi_r + chi_z,
                    (chi_r + chi_z) / n_primary,
                    n_sensitivity, chi_r_sens, chi_r_sens + chi_z,
                    (chi_r_sens + chi_z) / n_sensitivity,
                )
            )

    with (OUT / "qumond_wang2026_3d_metadata.csv").open("w", encoding="utf-8") as f:
        f.write("branch,thin_scale,thick_scale,baryonic_mass_Msun,radial_stellar_weights,bulge_scale\n")
        for kind in ("simple", "standard", "rar"):
            scales, mass, _phi_n = best[kind]
            f.write(f"{kind},{scales[0]:.8g},{scales[1]:.8g},{mass:.8g},none,1\n")
    with (OUT / "qumond_wang2026_3d_radial.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(radial) + "\n")
        for row in zip(*radial.values()):
            f.write(",".join(f"{float(value):.8g}" for value in row) + "\n")
    with (OUT / "qumond_wang2026_3d_vertical.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(vertical) + "\n")
        for row in zip(*vertical.values()):
            f.write(",".join(f"{float(value):.8g}" for value in row) + "\n")
    with (OUT / "qumond_wang2026_3d_summary.csv").open("w", encoding="utf-8") as f:
        f.write("branch,solution,N_radial_fit,chi2_radial_fit,chi2_nu_radial_fit,N_primary_diagnostic,chi2_vertical_propagated,chi2_total_primary_diagnostic,chi2_nu_primary_diagnostic,N_sensitivity,chi2_radial_sensitivity,chi2_total_sensitivity,chi2_nu_sensitivity\n")
        for row in summary:
            f.write(",".join([row[0], row[1]] + [f"{value:.8g}" for value in row[2:]]) + "\n")
    print(f"wrote Wang2026-density QUMOND outputs with fiducial mass={fiducial_mass:.8g} Msun")


if __name__ == "__main__":
    main()


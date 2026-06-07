"""Calibrate a smooth 3D stellar surface density and solve QUMOND.

This is an independent robustness audit.  The target radial baryonic curve is
the adopted McGaugh--L22 diagnostic baseline used by Fig. 3.  The calibrated
density preserves the Wang et al. (2026) vertical profiles and flaring:

    rho_star(R,z) -> w(R) rho_star(R,z).

The correction w(R) is positive, smooth, anchored near the solar circle, and
regularised towards the published outer-disc profile.  Gas and bulge densities
remain fixed.  The resulting three-dimensional density is then passed to the
QUMOND solver without any vertical refit.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import lsq_linear

from build_qumond_calibrated_3d import (
    blend_outer,
    monopole_boundary,
    outer_speed,
    radial_speed,
    radial_v2,
    solve_newtonian,
)
from cylindrical_solver import cylindrical_divergence, gradients, interp2, make_grid, solve_axisymmetric
from make_fig2_radial_extended import collect_radial_fit_constraints
from reproduce_fig1_fit import vertical_force_from_phi
from run_comparisons import A0_KMS2_PER_KPC, G, R_SUN, bulge_density, gas_density, nu_mond, parse_tex_tables, stellar_density


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
CONTROL_R = np.array([0.0, 2.0, 4.0, 6.0, R_SUN, 10.0, 14.0, 20.0, 30.0, 45.0, 60.0, 70.0])
FIT_R = np.geomspace(1.0, 60.0, 140)
SIGMA_TARGET_KMS = 3.0
SIGMA_SOLAR_WEIGHT = 0.20
SIGMA_OUTER_WEIGHT = 0.35
SMOOTH_STRENGTH = 3.0


def read_table(path: Path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def hat_weights(RR):
    weights = []
    for index in range(CONTROL_R.size):
        values = np.zeros_like(CONTROL_R)
        values[index] = 1.0
        weights.append(np.interp(RR, CONTROL_R, values))
    return weights


def interpolation_row(radius):
    return np.array([np.interp(radius, CONTROL_R, column) for column in np.eye(CONTROL_R.size)])


def calibrate_surface_density(grid, target_r, target_v):
    RR, ZZ = np.meshgrid(grid.R, grid.z, indexing="ij")
    stellar = stellar_density(RR, ZZ, True) + stellar_density(RR, ZZ, False)
    fixed = gas_density(RR, ZZ, True) + gas_density(RR, ZZ, False) + bulge_density(RR, ZZ)
    target = PchipInterpolator(target_r, target_v, extrapolate=True)(FIT_R)
    _, phi_fixed = solve_newtonian(grid, fixed)
    basis_rho = [hat * stellar for hat in hat_weights(RR)]
    basis_phi = [solve_newtonian(grid, rho)[1] for rho in basis_rho]
    design = np.column_stack([radial_v2(grid, phi, FIT_R) for phi in basis_phi])
    rhs = target * target - radial_v2(grid, phi_fixed, FIT_R)
    sigma_v2 = np.maximum(2.0 * target * SIGMA_TARGET_KMS, 1.0)
    rows = [design / sigma_v2[:, None]]
    values = [rhs / sigma_v2]

    smooth = np.zeros((CONTROL_R.size - 2, CONTROL_R.size))
    for row in range(CONTROL_R.size - 2):
        smooth[row, row : row + 3] = SMOOTH_STRENGTH * np.array([1.0, -2.0, 1.0])
    rows.append(smooth)
    values.append(np.zeros(smooth.shape[0]))

    solar = interpolation_row(R_SUN)
    rows.append(solar[None, :] / SIGMA_SOLAR_WEIGHT)
    values.append(np.array([1.0 / SIGMA_SOLAR_WEIGHT]))
    for radius in (60.0, 70.0):
        outer = interpolation_row(radius)
        rows.append(outer[None, :] / SIGMA_OUTER_WEIGHT)
        values.append(np.array([1.0 / SIGMA_OUTER_WEIGHT]))

    result = lsq_linear(
        np.vstack(rows),
        np.concatenate(values),
        bounds=(np.full(CONTROL_R.size, 0.20), np.full(CONTROL_R.size, 4.0)),
        lsmr_tol="auto",
    )
    correction = PchipInterpolator(CONTROL_R, result.x, extrapolate=True)
    rho = np.clip(correction(RR), 0.20, 4.0) * stellar + fixed
    mass, phi_n = solve_newtonian(grid, rho)
    current = radial_speed(grid, phi_n, FIT_R)
    rms = float(np.sqrt(np.mean((current - target) ** 2)))
    return result.x, rho, mass, phi_n, target, current, rms


def solve_qumond(grid, rho, mass, phi_n, kind, r_line, rv, zv):
    dphi_dR, dphi_dz = gradients(grid, phi_n)
    gabs = np.sqrt(dphi_dR * dphi_dR + dphi_dz * dphi_dz)
    nu = nu_mond(gabs / A0_KMS2_PER_KPC, kind)
    source = 4.0 * math.pi * G * rho + cylindrical_divergence(
        grid, (nu - 1.0) * dphi_dR, (nu - 1.0) * dphi_dz
    )
    phi_q = solve_axisymmetric(grid, source, monopole_boundary(grid, mass, kind))
    v_inner = radial_speed(grid, phi_q, np.minimum(r_line, 60.0))
    vc = blend_outer(r_line, v_inner, outer_speed(r_line, mass, kind))
    phi_z = interp2(grid, phi_q, rv, zv) - interp2(grid, phi_q, rv, np.zeros_like(zv))
    return vc, phi_z


def main():
    OUT.mkdir(exist_ok=True)
    target = read_table(OUT / "fig2_hybrid_baryonic_vn.csv")
    r_line = target["R_kpc"]
    target_v = target["vN_kms"]
    grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=321)
    weights, rho, mass, phi_n, target_fit, current_fit, rms = calibrate_surface_density(grid, r_line, target_v)
    print(
        f"regularized 3D calibration: mass={mass:.7g} rms_vN={rms:.4f} "
        f"weight_range=[{weights.min():.4f},{weights.max():.4f}] solar={np.interp(R_SUN, CONTROL_R, weights):.4f}"
    )

    rot, vert = parse_tex_tables()
    rv = np.array([row["R_kpc"] for row in vert])
    zv = np.array([row["z_kpc"] for row in vert])
    radial_obs, _ = collect_radial_fit_constraints(rot)
    rr, vv, ss = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    phi_obs = np.array([row["Phi_kms2"] for row in vert])
    sig_phi = np.array([row["sigma_Phi_kms2"] for row in vert])
    sig_z = np.array([row["sigma_z_kpc"] for row in vert])

    vn_inner = radial_speed(grid, phi_n, np.minimum(r_line, 60.0))
    vn_outer = np.sqrt(G * mass / np.maximum(r_line, 1e-30))
    radial = {"R_kpc": r_line, "Newtonian_regularized": blend_outer(r_line, vn_inner, vn_outer)}
    vertical = {"R_kpc": rv, "z_kpc": zv}
    summary = []
    for kind in ("simple", "standard", "rar"):
        vc, phi_z = solve_qumond(grid, rho, mass, phi_n, kind, r_line, rv, zv)
        radial[f"QUMOND_{kind}"] = vc
        vertical[f"QUMOND_{kind}"] = phi_z
        kz = vertical_force_from_phi(phi_z, rv, zv)
        sigma_eff = np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)
        chi_r = float(np.sum(((np.interp(rr, r_line, vc) - vv) / ss) ** 2))
        chi_z = float(np.sum(((phi_z - phi_obs) / sigma_eff) ** 2))
        summary.append((kind, len(rr), chi_r, chi_z, chi_r + chi_z, (chi_r + chi_z) / (len(rr) + len(phi_obs))))
        print(f"QUMOND {kind}: chi2_r={chi_r:.4g} chi2_z={chi_z:.4g} chi2_nu={summary[-1][-1]:.4g}")

    with (OUT / "qumond_regularized_3d_weights.csv").open("w", encoding="utf-8") as f:
        f.write("R_kpc,stellar_surface_density_weight\n")
        for radius, weight in zip(CONTROL_R, weights):
            f.write(f"{radius:.8g},{weight:.8g}\n")
    with (OUT / "qumond_regularized_3d_baryonic_residuals.csv").open("w", encoding="utf-8") as f:
        f.write("R_kpc,target_vN_kms,reconstructed_vN_kms,residual_kms\n")
        for radius, wanted, actual in zip(FIT_R, target_fit, current_fit):
            f.write(f"{radius:.8g},{wanted:.8g},{actual:.8g},{actual - wanted:.8g}\n")
    with (OUT / "qumond_regularized_3d_metadata.csv").open("w", encoding="utf-8") as f:
        f.write("quantity,value\n")
        f.write(f"baryonic_mass_Msun,{mass:.8g}\n")
        f.write(f"rms_vN_kms,{rms:.8g}\n")
        f.write(f"solar_weight,{np.interp(R_SUN, CONTROL_R, weights):.8g}\n")
        f.write(f"minimum_weight,{weights.min():.8g}\n")
        f.write(f"maximum_weight,{weights.max():.8g}\n")
        f.write(f"sigma_target_kms,{SIGMA_TARGET_KMS:.8g}\n")
        f.write(f"smooth_strength,{SMOOTH_STRENGTH:.8g}\n")
    with (OUT / "qumond_regularized_3d_radial.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(radial) + "\n")
        for row in zip(*radial.values()):
            f.write(",".join(f"{float(value):.8g}" for value in row) + "\n")
    with (OUT / "qumond_regularized_3d_vertical.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(vertical) + "\n")
        for row in zip(*vertical.values()):
            f.write(",".join(f"{float(value):.8g}" for value in row) + "\n")
    with (OUT / "qumond_regularized_3d_summary.csv").open("w", encoding="utf-8") as f:
        f.write("branch,N_radial,chi2_radial,chi2_vertical,chi2_total,chi2_nu_diagnostic\n")
        for row in summary:
            f.write(",".join([row[0]] + [f"{value:.8g}" for value in row[1:]]) + "\n")


if __name__ == "__main__":
    main()


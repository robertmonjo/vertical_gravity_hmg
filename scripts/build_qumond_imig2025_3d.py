"""Solve QUMOND with the population-resolved Imig et al. (2025) stellar disc.

This is an internal robustness audit.  Imig et al. publish fitted three-
dimensional shapes and integrated stellar masses for 186 APOGEE populations.
Each population is normalised here to its published mass using the physical
cylindrical volume element.  Gas and bulge components remain those used by
the Wang et al. (2026) control pipeline.

The APOGEE reconstruction is constrained over R <= 20 kpc.  We therefore
export both a literal extrapolation of the published functional form and a
conservative branch with a smooth outer taper between 20 and 30 kpc.
Neither branch is used by the primary article figure.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.interpolate import PchipInterpolator
from scipy.optimize import lsq_linear

from build_qumond_calibrated_3d import blend_outer, monopole_boundary, outer_speed, radial_speed, radial_v2, solve_newtonian
from cylindrical_solver import cylindrical_divergence, gradients, interp2, make_grid, solve_axisymmetric
from make_fig2_radial_extended import collect_radial_fit_constraints
from reproduce_fig1_fit import vertical_force_from_phi
from run_comparisons import A0_KMS2_PER_KPC, G, bulge_density, gas_density, nu_mond, parse_tex_tables


ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent if ROOT.name == "article" else ROOT
OUT = ROOT / "outputs"
IMIG_TABLE = PROJECT_ROOT / "data" / "external" / "mw_density_imig2025" / "results" / "mw_density_params.fits"
R_SUN_IMIG = 8.122
R_OBS_MAX = 20.0
R_TAPER_MAX = 30.0
CONTROL_R = np.array([0.0, 2.0, 4.0, 6.0, R_SUN_IMIG, 10.0, 14.0, 20.0, 30.0, 45.0, 60.0, 70.0])
FIT_R = np.geomspace(1.0, 60.0, 140)
SIGMA_TARGET_KMS = 3.0
SIGMA_SOLAR_WEIGHT = 0.20
SIGMA_OUTER_WEIGHT = 0.35
SMOOTH_STRENGTH = 3.0


def read_table(path: Path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def radial_broken_exp(h_r_in, h_r_out, r_peak, radius):
    """Imig et al. radial profile, normalised to unity at the solar radius."""
    radius = np.abs(np.asarray(radius, dtype=float))
    rp_in = -h_r_in * (r_peak - R_SUN_IMIG)
    rp_out = -h_r_out * (r_peak - R_SUN_IMIG)
    norm_constant = rp_in - rp_out
    values = np.where(
        radius <= r_peak,
        np.exp(-h_r_in * (radius - R_SUN_IMIG) - norm_constant),
        np.exp(-h_r_out * (radius - R_SUN_IMIG)),
    )
    if r_peak <= R_SUN_IMIG:
        values *= np.exp(norm_constant)
    return values


def population_shape(RR, ZZ, params):
    h_r_in, h_r_out, h_z0, r_peak, a_flare = params
    h_z = h_z0 + a_flare * (np.abs(RR) - R_SUN_IMIG)
    if np.any(h_z <= 0.0):
        raise ValueError("Imig population has a non-positive scale height on the solver grid")
    return radial_broken_exp(h_r_in, h_r_out, r_peak, RR) * np.exp(-np.abs(ZZ) / h_z)


def outer_taper(radius):
    """Unity inside the observed domain and smoothly zero outside 30 kpc."""
    radius = np.asarray(radius, dtype=float)
    weight = np.ones_like(radius)
    weight[radius >= R_TAPER_MAX] = 0.0
    mid = (radius > R_OBS_MAX) & (radius < R_TAPER_MAX)
    t = (radius[mid] - R_OBS_MAX) / (R_TAPER_MAX - R_OBS_MAX)
    weight[mid] = 0.5 * (1.0 + np.cos(math.pi * t))
    return weight


def imig_stellar_density(grid, tapered):
    RR, ZZ = np.meshgrid(grid.R, grid.z, indexing="ij")
    table = fits.getdata(IMIG_TABLE)
    valid = np.isfinite(table["LOG_STELLAR_MASS"]) & np.isfinite(table["PARAMS_MED"][:, 0])
    density = np.zeros_like(RR)
    requested_mass = 0.0
    taper = outer_taper(RR) if tapered else np.ones_like(RR)
    volume = 2.0 * math.pi * RR * grid.dR * grid.dz
    for params, log_mass in zip(table["PARAMS_MED"][valid], table["LOG_STELLAR_MASS"][valid]):
        shape = population_shape(RR, ZZ, np.asarray(params, dtype=float)) * taper
        norm = float(np.sum(shape * volume))
        mass = float(10.0**log_mass)
        density += mass * shape / norm
        requested_mass += mass
    return density, requested_mass, int(np.sum(valid))


def interpolation_row(radius):
    return np.array([np.interp(radius, CONTROL_R, column) for column in np.eye(CONTROL_R.size)])


def calibrate_surface_density(grid, stellar, fixed, target_r, target_v):
    RR, _ZZ = np.meshgrid(grid.R, grid.z, indexing="ij")
    target = PchipInterpolator(target_r, target_v, extrapolate=True)(FIT_R)
    _, phi_fixed = solve_newtonian(grid, fixed)
    basis_phi = []
    for index in range(CONTROL_R.size):
        control = np.zeros(CONTROL_R.size)
        control[index] = 1.0
        basis = np.interp(RR, CONTROL_R, control) * stellar
        basis_phi.append(solve_newtonian(grid, basis)[1])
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

    solar = interpolation_row(R_SUN_IMIG)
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
    return result.x, rho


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
    RR, ZZ = np.meshgrid(grid.R, grid.z, indexing="ij")
    fixed = gas_density(RR, ZZ, True) + gas_density(RR, ZZ, False) + bulge_density(RR, ZZ)

    rot, vert = parse_tex_tables()
    radial_obs, _ = collect_radial_fit_constraints(rot)
    rr, vv, ss = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    rv = np.array([row["R_kpc"] for row in vert])
    zv = np.array([row["z_kpc"] for row in vert])
    phi_obs = np.array([row["Phi_kms2"] for row in vert])
    sig_phi = np.array([row["sigma_Phi_kms2"] for row in vert])
    sig_z = np.array([row["sigma_z_kpc"] for row in vert])

    radial = {"R_kpc": r_line}
    vertical = {"R_kpc": rv, "z_kpc": zv}
    summary = []
    metadata = []
    weights = None
    for branch, tapered in (("literal_extrapolation", False), ("outer_taper_20_30", True), ("radial_weight_regularized", False)):
        stellar, stellar_mass, populations = imig_stellar_density(grid, tapered)
        if branch == "radial_weight_regularized":
            weights, rho = calibrate_surface_density(grid, stellar, fixed, r_line, target_v)
        else:
            rho = stellar + fixed
        baryonic_mass, phi_n = solve_newtonian(grid, rho)
        vn_inner = radial_speed(grid, phi_n, np.minimum(r_line, 60.0))
        vn_outer = np.sqrt(G * baryonic_mass / np.maximum(r_line, 1e-30))
        vn = blend_outer(r_line, vn_inner, vn_outer)
        radial[f"Newtonian_{branch}"] = vn
        fit_mask = (r_line >= 1.0) & (r_line <= 60.0)
        rms_all = float(np.sqrt(np.mean((vn[fit_mask] - target_v[fit_mask]) ** 2)))
        inner_mask = (r_line >= 5.0) & (r_line <= 20.0)
        rms_inner = float(np.sqrt(np.mean((vn[inner_mask] - target_v[inner_mask]) ** 2)))
        metadata.append((branch, populations, stellar_mass, baryonic_mass, rms_all, rms_inner))
        print(
            f"{branch}: populations={populations} stellar_mass={stellar_mass:.7g} "
            f"baryonic_mass={baryonic_mass:.7g} rms_vN_1_60={rms_all:.4f} rms_vN_5_20={rms_inner:.4f}"
        )
        for kind in ("simple", "standard", "rar"):
            vc, phi_z = solve_qumond(grid, rho, baryonic_mass, phi_n, kind, r_line, rv, zv)
            radial[f"QUMOND_{kind}_{branch}"] = vc
            vertical[f"QUMOND_{kind}_{branch}"] = phi_z
            kz = vertical_force_from_phi(phi_z, rv, zv)
            sigma_eff = np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)
            chi_r = float(np.sum(((np.interp(rr, r_line, vc) - vv) / ss) ** 2))
            chi_z = float(np.sum(((phi_z - phi_obs) / sigma_eff) ** 2))
            chi_total = chi_r + chi_z
            chi_nu = chi_total / (len(rr) + len(phi_obs))
            summary.append((branch, kind, len(rr), len(phi_obs), chi_r, chi_z, chi_total, chi_nu))
            print(f"  QUMOND {kind}: chi2_r={chi_r:.4g} chi2_z={chi_z:.4g} chi2_nu={chi_nu:.4g}")

    with (OUT / "qumond_imig2025_3d_metadata.csv").open("w", encoding="utf-8") as f:
        f.write("branch,N_stellar_populations,stellar_mass_Msun,baryonic_mass_Msun,rms_vN_1_60_kms,rms_vN_5_20_kms\n")
        for row in metadata:
            f.write(",".join([row[0]] + [f"{value:.8g}" for value in row[1:]]) + "\n")
    with (OUT / "qumond_imig2025_3d_weights.csv").open("w", encoding="utf-8") as f:
        f.write("R_kpc,stellar_surface_density_weight\n")
        for radius, weight in zip(CONTROL_R, weights):
            f.write(f"{radius:.8g},{weight:.8g}\n")
    with (OUT / "qumond_imig2025_3d_radial.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(radial) + "\n")
        for row in zip(*radial.values()):
            f.write(",".join(f"{float(value):.8g}" for value in row) + "\n")
    with (OUT / "qumond_imig2025_3d_vertical.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(vertical) + "\n")
        for row in zip(*vertical.values()):
            f.write(",".join(f"{float(value):.8g}" for value in row) + "\n")
    with (OUT / "qumond_imig2025_3d_summary.csv").open("w", encoding="utf-8") as f:
        f.write("branch,QUMOND_branch,N_radial,N_vertical,chi2_radial,chi2_vertical,chi2_total,chi2_nu_diagnostic\n")
        for row in summary:
            f.write(",".join([row[0], row[1]] + [f"{value:.8g}" for value in row[2:]]) + "\n")


if __name__ == "__main__":
    main()


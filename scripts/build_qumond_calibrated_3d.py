"""Build a common calibrated 3D baryonic density and solve QUMOND.

The public McGaugh radial components constrain v_N(R), while the L22/Wang
broken-exponential discs provide rho(R,z).  A smooth radial stellar-density
weight is iterated until the Newtonian field of the 3D model follows the
adopted radial baseline.  The same calibrated density is then passed to every
QUMOND interpolation branch.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import lsq_linear

from cylindrical_solver import cylindrical_divergence, gradients, interp2, make_grid, solve_axisymmetric
from make_fig2_radial_extended import collect_radial_fit_constraints
from reproduce_fig1_fit import vertical_force_from_phi
from run_comparisons import A0_KMS2_PER_KPC, G, bulge_density, gas_density, nu_mond, stellar_density


ROOT = Path(__file__).resolve().parent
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
    g_n = G * mass / np.maximum(rr * rr, 1e-12)
    g = nu_mond(g_n / A0_KMS2_PER_KPC, mond_kind) * g_n
    # Only potential differences matter. This local spherical primitive is
    # a controlled finite-box boundary approximation.
    return -g * rr


def density_from_weight(RR, ZZ, weight, bulge_scale=1.0):
    stellar = stellar_density(RR, ZZ, True) + stellar_density(RR, ZZ, False)
    return (
        weight(RR) * stellar
        + gas_density(RR, ZZ, True)
        + gas_density(RR, ZZ, False)
        + bulge_scale * bulge_density(RR, ZZ)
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


def calibrate_density(grid, target_r, target_v):
    RR, ZZ = np.meshgrid(grid.R, grid.z, indexing="ij")
    control_r = np.array([0.0, 2.0, 5.0, 8.0, 12.0, 20.0, 35.0, 50.0, 70.0])
    fit_r = np.geomspace(1.0, 45.0, 90)
    target = PchipInterpolator(target_r, target_v, extrapolate=True)(fit_r)
    stellar = stellar_density(RR, ZZ, True) + stellar_density(RR, ZZ, False)
    gas = gas_density(RR, ZZ, True) + gas_density(RR, ZZ, False)
    bulge = bulge_density(RR, ZZ)

    def hat(index):
        values = np.zeros_like(control_r)
        values[index] = 1.0
        return np.interp(RR, control_r, values)

    # Newtonian gravity is linear in density. Solve a fixed smooth radial
    # basis once, then determine all stellar weights and the bulge scale in
    # one globally coupled bounded least-squares problem.
    _, phi_gas = solve_newtonian(grid, gas)
    _, phi_bulge = solve_newtonian(grid, bulge)
    basis_rho = [hat(index) * stellar for index in range(control_r.size)]
    basis_phi = [solve_newtonian(grid, component)[1] for component in basis_rho]
    fixed_v2 = radial_v2(grid, phi_gas, fit_r)
    columns = [radial_v2(grid, phi_bulge, fit_r)]
    columns.extend(radial_v2(grid, phi, fit_r) for phi in basis_phi)
    design = np.column_stack(columns)
    rhs = target * target - fixed_v2

    # Penalise unnecessary radial curvature while allowing the public
    # McGaugh baseline to set the resolved structure of the disc.
    regularisation = 1200.0
    smooth = np.zeros((control_r.size - 2, control_r.size + 1))
    for row in range(control_r.size - 2):
        smooth[row, row + 1 : row + 4] = regularisation * np.array([1.0, -2.0, 1.0])
    design_aug = np.vstack([design, smooth])
    rhs_aug = np.r_[rhs, np.zeros(smooth.shape[0])]
    lower = np.r_[0.05, np.full(control_r.size, 0.05)]
    upper = np.r_[3.0, np.full(control_r.size, 6.0)]
    result = lsq_linear(design_aug, rhs_aug, bounds=(lower, upper), lsmr_tol="auto")
    bulge_scale = float(result.x[0])
    weight_values = result.x[1:]
    weight = PchipInterpolator(control_r, weight_values, extrapolate=True)
    rho = density_from_weight(RR, ZZ, lambda r: np.clip(weight(r), 0.05, 6.0), bulge_scale)
    mass, phi = solve_newtonian(grid, rho)
    current = radial_speed(grid, phi, fit_r)
    rms = float(np.sqrt(np.mean((current - target) ** 2)))
    print(f"global calibration mass={mass:.6g} bulge_scale={bulge_scale:.6g} rms_vN={rms:.4f}")
    return control_r, weight_values, bulge_scale, rho, mass, phi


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
    baseline = read_table(OUT / "fig2_hybrid_baryonic_vn.csv")
    r_line = baseline["R_kpc"]
    v_target = baseline["vN_kms"]
    grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=321)
    control_r, weights, bulge_scale, rho, mass, phi_n = calibrate_density(grid, r_line, v_target)

    v_n_inner = radial_speed(grid, phi_n, np.minimum(r_line, R_SOLVE_MAX))
    v_n_outer = np.sqrt(G * mass / np.maximum(r_line, 1e-30))
    v_n = blend_outer(r_line, v_n_inner, v_n_outer)

    vert = read_table(OUT / "reproduced_fig1_vertical_curves.csv")
    # The observational rows carry the required R,z sampling.
    from run_comparisons import parse_tex_tables
    _, vert_obs = parse_tex_tables()
    rv = np.array([row["R_kpc"] for row in vert_obs])
    zv = np.array([row["z_kpc"] for row in vert_obs])
    z0 = np.zeros_like(zv)

    dphi_dR, dphi_dz = gradients(grid, phi_n)
    gabs = np.sqrt(dphi_dR * dphi_dR + dphi_dz * dphi_dz)
    radial = {"R_kpc": r_line, "Newtonian_calibrated": v_n}
    vertical = {"R_kpc": rv, "z_kpc": zv}
    for kind in ("simple", "standard", "rar"):
        nu = nu_mond(gabs / A0_KMS2_PER_KPC, kind)
        source = 4.0 * math.pi * G * rho + cylindrical_divergence(grid, (nu - 1.0) * dphi_dR, (nu - 1.0) * dphi_dz)
        phi_q = solve_axisymmetric(grid, source, monopole_boundary(grid, mass, kind))
        v_inner = radial_speed(grid, phi_q, np.minimum(r_line, R_SOLVE_MAX))
        v_outer = outer_speed(r_line, mass, kind)
        radial[f"QUMOND_{kind}"] = blend_outer(r_line, v_inner, v_outer)
        vertical[f"QUMOND_{kind}"] = interp2(grid, phi_q, rv, zv) - interp2(grid, phi_q, rv, z0)

    rot, vert_obs = parse_tex_tables()
    radial_obs, _ = collect_radial_fit_constraints(rot)
    radial_sensitivity, _ = collect_radial_fit_constraints(rot, include_model_dependent=True)
    rr, vv, ss = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    rr_sens, vv_sens, ss_sens = radial_sensitivity[:, 0], radial_sensitivity[:, 1], radial_sensitivity[:, 2]
    phi_obs = np.array([row["Phi_kms2"] for row in vert_obs])
    sig_phi = np.array([row["sigma_Phi_kms2"] for row in vert_obs])
    sig_z = np.array([row["sigma_z_kpc"] for row in vert_obs])
    summary = []
    for kind in ("simple", "standard", "rar"):
        vc = np.interp(rr, radial["R_kpc"], radial[f"QUMOND_{kind}"])
        phi = vertical[f"QUMOND_{kind}"]
        kz = vertical_force_from_phi(phi, rv, zv)
        sig_eff = np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)
        chi_r = float(np.sum(((vc - vv) / ss) ** 2))
        vc_sens = np.interp(rr_sens, radial["R_kpc"], radial[f"QUMOND_{kind}"])
        chi_r_sens = float(np.sum(((vc_sens - vv_sens) / ss_sens) ** 2))
        chi_z = float(np.sum(((phi - phi_obs) / sig_eff) ** 2))
        n_primary = len(rr) + len(phi_obs)
        n_sensitivity = len(rr_sens) + len(phi_obs)
        summary.append(
            (
                kind, len(rr), chi_r, chi_r / len(rr),
                n_primary, chi_z, chi_r + chi_z,
                (chi_r + chi_z) / n_primary,
                n_sensitivity, chi_r_sens, chi_r_sens + chi_z,
                (chi_r_sens + chi_z) / n_sensitivity,
            )
        )

    with (OUT / "qumond_calibrated_3d_weights.csv").open("w", encoding="utf-8") as f:
        f.write(f"# bulge_scale={bulge_scale:.8g}\n")
        f.write("R_kpc,stellar_density_weight\n")
        for radius, value in zip(control_r, weights):
            f.write(f"{radius:.8g},{value:.8g}\n")
    with (OUT / "qumond_calibrated_3d_radial.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(radial) + "\n")
        for row in zip(*radial.values()):
            f.write(",".join(f"{float(value):.8g}" for value in row) + "\n")
    with (OUT / "qumond_calibrated_3d_vertical.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(vertical) + "\n")
        for row in zip(*vertical.values()):
            f.write(",".join(f"{float(value):.8g}" for value in row) + "\n")
    with (OUT / "qumond_calibrated_3d_summary.csv").open("w", encoding="utf-8") as f:
        f.write("branch,N_radial_fit,chi2_radial_fit,chi2_nu_radial_fit,N_primary_diagnostic,chi2_vertical_propagated,chi2_total_primary_diagnostic,chi2_nu_primary_diagnostic,N_sensitivity,chi2_radial_sensitivity,chi2_total_sensitivity,chi2_nu_sensitivity\n")
        for row in summary:
            f.write(",".join([row[0]] + [f"{value:.8g}" for value in row[1:]]) + "\n")
    print(f"wrote calibrated QUMOND outputs with mass={mass:.8g} Msun")


if __name__ == "__main__":
    main()

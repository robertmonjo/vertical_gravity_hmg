"""Audit common three-dimensional Milky Way baryonic-density branches.

This internal script compares three Newtonian baryonic reconstructions without
changing the publication figure:

  A. the literal population-resolved Imig et al. (2025) stellar disc, with the
     McMillan gas discs and the Wang et al. (2026) Gaussian bulge;
  B. the same Imig vertical shapes, radially renormalized to the Lian (2022)
     geometry and Wang et al. (2026) local stellar-density priors;
  C. branch B with the Gaussian bulge replaced by the azimuthally averaged
     analytic Sormani et al. (2022) bar distributed with AGAMA.
  D. the same Lian (2022) geometry normalized to the lower local stellar
     surface density reported by Lian et al. (2025);
  E. branch D with the Sormani bar replacing the Gaussian bulge.

Branch C is a controlled first bar audit.  It is not yet the complete
Hunter et al. (2024) potential, which additionally contains nuclear
components and requires either AGAMA compilation or a separate validated
translation.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from build_qumond_calibrated_3d import blend_outer, radial_speed, solve_newtonian
from build_qumond_imig2025_3d import imig_stellar_density
from cylindrical_solver import interp2, make_grid
from run_comparisons import G, R_SUN, bulge_density, gas_density, parse_tex_tables, stellar_density


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
R_LINE = np.geomspace(0.2, 70.0, 260)
NPHI_BAR = 96
LIAN2025_SIGMA_STAR_SUN = 31.563e6


def read_table(path: Path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def lian_wang_stellar_density(RR, ZZ):
    """Lian/Wang broken-exponential stellar density with fiducial local priors."""
    return stellar_density(RR, ZZ, True) + stellar_density(RR, ZZ, False)


def lian_wang_stellar_surface_density(radius):
    """Analytic Sigma_star(R) for the two fiducial Lian/Wang stellar discs."""
    radius = np.asarray(radius, dtype=float)
    total = np.zeros_like(radius)
    for rho_sun_pc3, rb, houter, hz_sun in (
        (0.045, 7.46, 2.08, 0.39),
        (0.00525, 7.31, 1.47, 0.85),
    ):
        sigma_sun = 2.0 * hz_sun * rho_sun_pc3 * 1e9
        sigma_b = sigma_sun * math.exp((R_SUN - rb) / houter)
        total += np.where(radius <= rb, sigma_b, sigma_b * np.exp(-(radius - rb) / houter))
    return total


def mcmillan_gas_surface_density(radius):
    """Analytic Sigma_HI+Sigma_H2(R) for the adopted McMillan gas discs."""
    radius = np.maximum(np.asarray(radius, dtype=float), 1e-8)
    total = np.zeros_like(radius)
    for sigma0, rd, rm in ((53.1e6, 7.0, 4.0), (2180.0e6, 1.5, 12.0)):
        total += sigma0 * np.exp(-rm / radius - radius / rd)
    return total


def radial_surface_density(grid, density):
    """Integrate an axisymmetric volume density over the solver z grid."""
    return np.sum(density, axis=1) * grid.dz


def radial_reweight(grid, stellar, target_sigma):
    """Preserve Imig vertical shapes while matching a target Sigma_star(R)."""
    source_sigma = radial_surface_density(grid, stellar)
    weight = target_sigma / np.maximum(source_sigma, 1e-30)
    return weight[:, None] * stellar, weight, source_sigma, target_sigma


def make_xbar(x, y, z):
    """Sormani et al. (2022) short/thick X-shaped bar density."""
    (
        density_norm, x0, y0, z0, cpar, cperp, m, outer_cutoff_radius,
        alpha, c, n, xc, yc,
    ) = (
        3.16273226e9, 4.90209137e-1, 3.92017253e-1, 2.29482096e-1,
        1.99110223, 2.23179266, 8.73227940e-1, 4.36983774,
        6.25670015e-1, 1.34152138, 1.94025114, 7.50504078e-1,
        4.68875471e-1,
    )
    radius = np.sqrt(x * x + y * y + z * z)
    a = (
        ((np.abs(x) / x0) ** cperp + (np.abs(y) / y0) ** cperp) ** (cpar / cperp)
        + (np.abs(z) / z0) ** cpar
    ) ** (1.0 / cpar)
    ap = np.sqrt(((x + c * z) / xc) ** 2 + (y / yc) ** 2)
    am = np.sqrt(((x - c * z) / xc) ** 2 + (y / yc) ** 2)
    return (
        density_norm
        / np.cosh(a**m)
        * np.exp(-(radius / outer_cutoff_radius) ** 2)
        * (1.0 + alpha * (np.exp(-(ap**n)) + np.exp(-(am**n))))
    )


def make_long_bar(x, y, z, params):
    """One Sormani et al. (2022) long-bar density term."""
    (
        density_norm, x0, y0, scale_height, cperp, cpar,
        outer_cutoff_radius, inner_cutoff_radius,
        outer_cutoff_strength, inner_cutoff_strength,
    ) = params
    radius = np.sqrt(x * x + y * y)
    safe_radius = np.maximum(radius, 1e-30)
    a = ((np.abs(x) / x0) ** cperp + (np.abs(y) / y0) ** cperp) ** (1.0 / cperp)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return (
            density_norm
            / np.cosh(z / scale_height) ** 2
            * np.exp(
                -(a**cpar)
                - (radius / outer_cutoff_radius) ** outer_cutoff_strength
                - (inner_cutoff_radius / safe_radius) ** inner_cutoff_strength
            )
        )


def sormani_bar_density_axisymmetric(RR, ZZ, nphi=NPHI_BAR):
    """Azimuthally average the public AGAMA Sormani-bar density."""
    long_bar_1 = (
        4.95381575e8, 5.36363324, 9.58522229e-1, 6.10542494e-1,
        9.69645220e-1, 3.05125124, 3.19043585, 5.58255674e-1,
        1.67310332e1, 3.19575493,
    )
    long_bar_2 = (
        1.74304936e13, 4.77961423e-1, 2.66853061e-1, 2.51516920e-1,
        1.87882599, 9.80136710e-1, 2.20415408, 7.60708626,
        -2.72907665e1, 1.62966434,
    )
    result = np.zeros_like(RR)
    for phi in np.linspace(0.0, 2.0 * math.pi, nphi, endpoint=False):
        x = RR * math.cos(phi)
        y = RR * math.sin(phi)
        result += (
            make_xbar(x, y, ZZ)
            + make_long_bar(x, y, ZZ, long_bar_1)
            + make_long_bar(x, y, ZZ, long_bar_2)
        )
    return result / nphi


def newtonian_observables(grid, rho, rv, zv):
    mass, phi = solve_newtonian(grid, rho)
    vn_inner = radial_speed(grid, phi, np.minimum(R_LINE, 60.0))
    vn_outer = np.sqrt(G * mass / np.maximum(R_LINE, 1e-30))
    vn = blend_outer(R_LINE, vn_inner, vn_outer)
    phi_z = interp2(grid, phi, rv, zv) - interp2(grid, phi, rv, np.zeros_like(zv))
    return mass, phi, vn, phi_z


def at_radius(grid, values, radius):
    return float(np.interp(radius, grid.R, values))


def main():
    OUT.mkdir(exist_ok=True)
    # dz=0.0625 kpc is the converged working compromise identified by
    # audit_gas_vertical_resolution.py for the thin McMillan gas discs.
    grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
    RR, ZZ = np.meshgrid(grid.R, grid.z, indexing="ij")
    _rot, vert = parse_tex_tables()
    hybrid = read_table(OUT / "fig2_hybrid_baryonic_vn.csv")
    hybrid_vn = np.interp(R_LINE, hybrid["R_kpc"], hybrid["vN_kms"])
    mask_1_20 = (R_LINE >= 1.0) & (R_LINE <= 20.0)
    mask_5_20 = (R_LINE >= 5.0) & (R_LINE <= 20.0)
    rv = np.array([row["R_kpc"] for row in vert])
    zv = np.array([row["z_kpc"] for row in vert])

    stellar_imig, stellar_mass_imig, populations = imig_stellar_density(grid, tapered=False)
    sigma_lian_wang = lian_wang_stellar_surface_density(grid.R)
    lian2025_scale = LIAN2025_SIGMA_STAR_SUN / float(lian_wang_stellar_surface_density(np.array([R_SUN]))[0])
    stellar_reweighted_wang, weights_wang, sigma_imig, sigma_lian_wang = radial_reweight(
        grid, stellar_imig, sigma_lian_wang
    )
    stellar_reweighted_lian2025, weights_lian2025, _sigma_imig, sigma_lian2025 = radial_reweight(
        grid, stellar_imig, lian2025_scale * sigma_lian_wang
    )
    rho_gas = gas_density(RR, ZZ, True) + gas_density(RR, ZZ, False)
    rho_gaussian_bulge = bulge_density(RR, ZZ)
    rho_sormani_bar = sormani_bar_density_axisymmetric(RR, ZZ)

    components = {
        "stellar_imig_literal": stellar_imig,
        "stellar_imig_lian2022_wang2026_reweighted": stellar_reweighted_wang,
        "stellar_imig_lian2025norm_reweighted": stellar_reweighted_lian2025,
        "gas_mcmillan": rho_gas,
        "bulge_wang_gaussian": rho_gaussian_bulge,
        "bar_sormani_axisymmetric": rho_sormani_bar,
    }
    branches = {
        "A_imig_literal_gaussian_bulge": stellar_imig + rho_gas + rho_gaussian_bulge,
        "B_imig_lian2022_wang2026_reweighted_gaussian_bulge": stellar_reweighted_wang + rho_gas + rho_gaussian_bulge,
        "C_imig_lian2022_wang2026_reweighted_sormani_bar": stellar_reweighted_wang + rho_gas + rho_sormani_bar,
        "D_imig_lian2025norm_reweighted_gaussian_bulge": stellar_reweighted_lian2025 + rho_gas + rho_gaussian_bulge,
        "E_imig_lian2025norm_reweighted_sormani_bar": stellar_reweighted_lian2025 + rho_gas + rho_sormani_bar,
    }

    radial = {"R_kpc": R_LINE}
    vertical = {"R_kpc": rv, "z_kpc": zv}
    summary = []
    component_summary = []
    sigma_sun_reference = {
        "stellar_imig_literal": at_radius(grid, radial_surface_density(grid, stellar_imig), R_SUN),
        "stellar_imig_lian2022_wang2026_reweighted": float(lian_wang_stellar_surface_density(np.array([R_SUN]))[0]),
        "stellar_imig_lian2025norm_reweighted": LIAN2025_SIGMA_STAR_SUN,
        "gas_mcmillan": float(mcmillan_gas_surface_density(np.array([R_SUN]))[0]),
        "bulge_wang_gaussian": at_radius(grid, radial_surface_density(grid, rho_gaussian_bulge), R_SUN),
        "bar_sormani_axisymmetric": at_radius(grid, radial_surface_density(grid, rho_sormani_bar), R_SUN),
    }
    for name, rho in components.items():
        mass, _phi, vn, phi_z = newtonian_observables(grid, rho, rv, zv)
        radial[f"vN_{name}_kms"] = vn
        vertical[f"Phi_z_{name}_kms2"] = phi_z
        component_summary.append((name, mass, sigma_sun_reference[name]))
        print(f"component {name}: mass={mass:.7g} Msun")

    for name, rho in branches.items():
        mass, _phi, vn, phi_z = newtonian_observables(grid, rho, rv, zv)
        radial[f"vN_{name}_kms"] = vn
        vertical[f"Phi_z_{name}_kms2"] = phi_z
        if name.startswith("A_"):
            stellar_name, central_name = "stellar_imig_literal", "bulge_wang_gaussian"
        elif name.startswith(("B_", "C_")):
            stellar_name = "stellar_imig_lian2022_wang2026_reweighted"
            central_name = "bar_sormani_axisymmetric" if name.startswith("C_") else "bulge_wang_gaussian"
        else:
            stellar_name = "stellar_imig_lian2025norm_reweighted"
            central_name = "bar_sormani_axisymmetric" if name.startswith("E_") else "bulge_wang_gaussian"
        sigma_sun = sigma_sun_reference[stellar_name] + sigma_sun_reference["gas_mcmillan"] + sigma_sun_reference[central_name]
        rms_1_20 = float(np.sqrt(np.mean((vn[mask_1_20] - hybrid_vn[mask_1_20]) ** 2)))
        rms_5_20 = float(np.sqrt(np.mean((vn[mask_5_20] - hybrid_vn[mask_5_20]) ** 2)))
        summary.append((name, mass, sigma_sun, rms_1_20, rms_5_20))
        print(f"branch {name}: mass={mass:.7g} Msun Sigma_sun={sigma_sun / 1e6:.6g} Msun/pc^2")

    with (OUT / "baryonic_3d_branch_summary.csv").open("w", encoding="utf-8") as f:
        f.write("branch,baryonic_mass_Msun,Sigma_total_Rsun_Msun_pc2,rms_vN_vs_adopted_hybrid_1_20_kms,rms_vN_vs_adopted_hybrid_5_20_kms\n")
        for name, mass, sigma_sun, rms_1_20, rms_5_20 in summary:
            f.write(f"{name},{mass:.8g},{sigma_sun / 1e6:.8g},{rms_1_20:.8g},{rms_5_20:.8g}\n")
    with (OUT / "baryonic_3d_component_summary.csv").open("w", encoding="utf-8") as f:
        f.write("component,mass_Msun,Sigma_Rsun_Msun_pc2\n")
        for name, mass, sigma_sun in component_summary:
            f.write(f"{name},{mass:.8g},{sigma_sun / 1e6:.8g}\n")
    with (OUT / "baryonic_3d_radial_curves.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(radial) + "\n")
        for row in zip(*radial.values()):
            f.write(",".join(f"{float(value):.8g}" for value in row) + "\n")
    with (OUT / "baryonic_3d_vertical_predictions.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(vertical) + "\n")
        for row in zip(*vertical.values()):
            f.write(",".join(f"{float(value):.8g}" for value in row) + "\n")
    reference_phi_z = vertical["Phi_z_B_imig_lian2022_wang2026_reweighted_gaussian_bulge_kms2"]
    with (OUT / "baryonic_3d_vertical_branch_deltas.csv").open("w", encoding="utf-8") as f:
        f.write("branch,max_abs_delta_Phi_z_vs_B_kms2,rms_delta_Phi_z_vs_B_kms2\n")
        for name in branches:
            phi_z = vertical[f"Phi_z_{name}_kms2"]
            f.write(
                f"{name},{np.max(np.abs(phi_z - reference_phi_z)):.8g},"
                f"{np.sqrt(np.mean((phi_z - reference_phi_z) ** 2)):.8g}\n"
            )
    with (OUT / "baryonic_3d_imig_lian_weights.csv").open("w", encoding="utf-8") as f:
        f.write("R_kpc,Sigma_Imig_Msun_pc2,Sigma_Lian2022_Wang2026_Msun_pc2,weight_Lian2022_Wang2026_over_Imig,Sigma_Lian2025norm_Msun_pc2,weight_Lian2025norm_over_Imig\n")
        for radius, source, target_wang, weight_wang, target_lian, weight_lian in zip(
            grid.R, sigma_imig, sigma_lian_wang, weights_wang, sigma_lian2025, weights_lian2025
        ):
            f.write(
                f"{radius:.8g},{source / 1e6:.8g},{target_wang / 1e6:.8g},"
                f"{weight_wang:.8g},{target_lian / 1e6:.8g},{weight_lian:.8g}\n"
            )
    with (OUT / "baryonic_3d_metadata.csv").open("w", encoding="utf-8") as f:
        f.write("key,value\n")
        f.write(f"imig_population_count,{populations}\n")
        f.write(f"imig_requested_stellar_mass_Msun,{stellar_mass_imig:.8g}\n")
        f.write(f"sormani_axisymmetric_phi_samples,{NPHI_BAR}\n")
        f.write(f"grid_dz_kpc,{grid.dz:.8g}\n")
        f.write(f"lian2025_over_lian2022_wang2026_local_surface_density_scale,{lian2025_scale:.8g}\n")
        f.write("surface_density_reporting,analytic_where_available\n")
        f.write("potential_resolution_caution,run_gas_vertical_resolution_audit_before_physical_use\n")
        f.write("branch_C_scope,Sormani_bar_only_not_full_Hunter2024\n")


if __name__ == "__main__":
    main()

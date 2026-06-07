"""Build and solve a McGaugh-informed, Imig-closure 3D QUMOND branch.

Inside 25 kpc, the projected bulge, stellar-disc, and gas surface densities
are taken literally from McGaugh's public MW2018modelWSD.dat table.  Between
25 and 45 kpc they are blended into the Wang/Lian three-dimensional baseline.
The vertical stellar conditional profile is inherited from the
population-resolved Imig et al. (2025) reconstruction and normalized column
by column.  This is therefore an explicitly RAR-conditioned robustness
branch, not a theory-neutral mass reconstruction.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from build_qumond_calibrated_3d import blend_outer, radial_speed, solve_newtonian
from build_qumond_imig2025_3d import imig_stellar_density
from build_qumond_regularized_3d import solve_qumond
from cylindrical_solver import make_grid
from make_fig2_radial_extended import collect_radial_fit_constraints
from reproduce_fig1_fit import vertical_force_from_phi
from run_comparisons import G, bulge_density, gas_density, parse_tex_tables, stellar_density


ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent if ROOT.name == "article" else ROOT
OUT = ROOT / "outputs"
DATA = PROJECT_ROOT / "data" / "external"


def read_table(path: Path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def load_mcgaugh_surface_densities():
    table = np.loadtxt(DATA / "MW2018modelWSD.dat", comments="#")
    return table[:, 0], table[:, 7], table[:, 8], table[:, 9]


def inner_weight(radius):
    radius = np.asarray(radius, dtype=float)
    weight = np.ones_like(radius)
    weight[radius >= 45.0] = 0.0
    middle = (radius > 25.0) & (radius < 45.0)
    t = (radius[middle] - 25.0) / 20.0
    weight[middle] = 1.0 - (3.0 * t * t - 2.0 * t * t * t)
    return weight


def surface_density(shape, z):
    return np.trapezoid(shape, z, axis=1)


def normalized_column_density(shape, target_sigma_pc2, z):
    current = surface_density(shape, z)
    target = np.asarray(target_sigma_pc2, dtype=float) * 1.0e6
    scale = np.divide(target, current, out=np.zeros_like(target), where=current > 0.0)
    return shape * scale[:, None]


def build_density(grid):
    RR, ZZ = np.meshgrid(grid.R, grid.z, indexing="ij")
    stellar, _stellar_mass, _population_count = imig_stellar_density(grid, tapered=True)
    gas = gas_density(RR, ZZ, True) + gas_density(RR, ZZ, False)
    bulge = bulge_density(RR, ZZ)

    r_mc, sigma_bulge_mc, sigma_stellar_mc, sigma_gas_mc = load_mcgaugh_surface_densities()
    weight = inner_weight(grid.R)

    def blended_sigma(shape, mcgaugh_sigma):
        baseline = surface_density(shape, grid.z) / 1.0e6
        inner = np.interp(grid.R, r_mc, mcgaugh_sigma, left=mcgaugh_sigma[0], right=mcgaugh_sigma[-1])
        return weight * inner + (1.0 - weight) * baseline

    sigma_bulge = blended_sigma(bulge, sigma_bulge_mc)
    sigma_stellar = blended_sigma(stellar, sigma_stellar_mc)
    sigma_gas = blended_sigma(gas, sigma_gas_mc)
    rho = (
        normalized_column_density(bulge, sigma_bulge, grid.z)
        + normalized_column_density(stellar, sigma_stellar, grid.z)
        + normalized_column_density(gas, sigma_gas, grid.z)
    )
    return rho, sigma_bulge, sigma_stellar, sigma_gas, weight


def main():
    OUT.mkdir(exist_ok=True)
    target = read_table(OUT / "fig2_hybrid_baryonic_vn.csv")
    r_line = target["R_kpc"]
    target_v = target["vN_kms"]
    grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
    rho, sigma_bulge, sigma_stellar, sigma_gas, weight = build_density(grid)
    mass, phi_n = solve_newtonian(grid, rho)

    vn_inner = radial_speed(grid, phi_n, np.minimum(r_line, 60.0))
    vn_outer = np.sqrt(G * mass / np.maximum(r_line, 1.0e-30))
    vn = blend_outer(r_line, vn_inner, vn_outer)
    fit_mask = (r_line >= 1.0) & (r_line <= 60.0)
    rms = float(np.sqrt(np.mean((vn[fit_mask] - target_v[fit_mask]) ** 2)))
    print(f"McGaugh-informed Imig-closure 3D density: mass={mass:.7g} rms_vN={rms:.4f}")

    rot, vert = parse_tex_tables()
    rv = np.array([row["R_kpc"] for row in vert])
    zv = np.array([row["z_kpc"] for row in vert])
    radial_obs, _ = collect_radial_fit_constraints(rot)
    rr, vv, ss = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    phi_obs = np.array([row["Phi_kms2"] for row in vert])
    sig_phi = np.array([row["sigma_Phi_kms2"] for row in vert])
    sig_z = np.array([row["sigma_z_kpc"] for row in vert])

    radial = {"R_kpc": r_line, "Newtonian_mcgaugh_3d": vn}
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
        total = chi_r + chi_z
        summary.append((kind, len(rr), len(phi_obs), chi_r, chi_z, total, total / (len(rr) + len(phi_obs))))
        print(f"QUMOND {kind}: chi2_r={chi_r:.4g} chi2_z={chi_z:.4g} chi2_nu={summary[-1][-1]:.4g}")

    with (OUT / "qumond_mcgaugh_imig_3d_surface_density.csv").open("w", encoding="utf-8") as f:
        f.write("R_kpc,inner_weight,Sigma_bulge_Msun_pc2,Sigma_stellar_Msun_pc2,Sigma_gas_Msun_pc2\n")
        for row in zip(grid.R, weight, sigma_bulge, sigma_stellar, sigma_gas):
            f.write(",".join(f"{float(value):.8g}" for value in row) + "\n")
    with (OUT / "qumond_mcgaugh_imig_3d_metadata.csv").open("w", encoding="utf-8") as f:
        f.write("quantity,value\n")
        f.write(f"baryonic_mass_Msun,{mass:.8g}\n")
        f.write(f"rms_vN_vs_fig3_hybrid_1_60_kms,{rms:.8g}\n")
        f.write("inner_source,McGaugh_MW2018modelWSD_literal\n")
        f.write("outer_source,Wang_Lian_3D_baseline\n")
        f.write("blend_kpc,25_to_45_Hermite\n")
        f.write("vertical_closure,Imig2025_stellar_shape_Wang_Lian_gas_bulge_column_normalized\n")
    with (OUT / "qumond_mcgaugh_imig_3d_radial.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(radial) + "\n")
        for row in zip(*radial.values()):
            f.write(",".join(f"{float(value):.8g}" for value in row) + "\n")
    with (OUT / "qumond_mcgaugh_imig_3d_vertical.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(vertical) + "\n")
        for row in zip(*vertical.values()):
            f.write(",".join(f"{float(value):.8g}" for value in row) + "\n")
    with (OUT / "qumond_mcgaugh_imig_3d_summary.csv").open("w", encoding="utf-8") as f:
        f.write("branch,N_radial,N_vertical,chi2_radial,chi2_vertical,chi2_total,chi2_nu_diagnostic\n")
        for row in summary:
            f.write(",".join([row[0]] + [f"{value:.8g}" for value in row[1:]]) + "\n")


if __name__ == "__main__":
    main()


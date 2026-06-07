"""Check vertical-grid convergence for the thin McMillan gas discs.

The cylindrical Poisson solver uses a uniform z grid.  The H I and H2 scale
heights are 0.085 and 0.045 kpc, so the historical dz=0.125 kpc grid does not
resolve them adequately.  This internal audit quantifies the resulting change
in integrated gas mass and vertical potential at the Wang et al. (2026)
locations.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from build_qumond_calibrated_3d import solve_newtonian
from cylindrical_solver import interp2, make_grid
from run_comparisons import gas_density, parse_tex_tables


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
NZ_VALUES = (321, 641, 1281)


def analytic_gas_mass(rmax=70.0):
    radius = np.linspace(1e-5, rmax, 200000)
    sigma = np.zeros_like(radius)
    for sigma0, rd, rm in ((53.1e6, 7.0, 4.0), (2180.0e6, 1.5, 12.0)):
        sigma += sigma0 * np.exp(-rm / radius - radius / rd)
    return float(np.trapezoid(2.0 * math.pi * radius * sigma, radius))


def main():
    OUT.mkdir(exist_ok=True)
    _rot, vert = parse_tex_tables()
    rv = np.array([row["R_kpc"] for row in vert])
    zv = np.array([row["z_kpc"] for row in vert])
    reference_mass = analytic_gas_mass()
    predictions = {"R_kpc": rv, "z_kpc": zv}
    summary = []
    previous = None
    for nz in NZ_VALUES:
        grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=nz)
        RR, ZZ = np.meshgrid(grid.R, grid.z, indexing="ij")
        rho = gas_density(RR, ZZ, True) + gas_density(RR, ZZ, False)
        mass, phi = solve_newtonian(grid, rho)
        phi_z = interp2(grid, phi, rv, zv) - interp2(grid, phi, rv, np.zeros_like(zv))
        predictions[f"Phi_z_gas_nz{nz}_kms2"] = phi_z
        max_delta = math.nan if previous is None else float(np.max(np.abs(phi_z - previous)))
        rms_delta = math.nan if previous is None else float(np.sqrt(np.mean((phi_z - previous) ** 2)))
        summary.append((nz, grid.dz, mass, reference_mass, mass / reference_mass - 1.0, max_delta, rms_delta))
        previous = phi_z
        print(
            f"nz={nz} dz={grid.dz:.6g} mass={mass:.7g} "
            f"mass_bias={mass / reference_mass - 1.0:.6g} "
            f"max_delta_previous={max_delta:.6g}"
        )

    with (OUT / "baryonic_3d_gas_resolution_summary.csv").open("w", encoding="utf-8") as f:
        f.write("nz,dz_kpc,grid_gas_mass_Msun,analytic_gas_mass_Msun,fractional_mass_bias,max_abs_delta_Phi_z_vs_previous_kms2,rms_delta_Phi_z_vs_previous_kms2\n")
        for row in summary:
            f.write(",".join(f"{value:.8g}" for value in row) + "\n")
    with (OUT / "baryonic_3d_gas_resolution_vertical.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(predictions) + "\n")
        for row in zip(*predictions.values()):
            f.write(",".join(f"{float(value):.8g}" for value in row) + "\n")


if __name__ == "__main__":
    main()

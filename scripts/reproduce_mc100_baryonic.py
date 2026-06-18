"""Script 1 of 4 — MC100 baryonic realizations.

Reads the 100 qcopula per-draw CSVs, extracts the Baryonic_3D column,
interpolates to the canonical grids, and writes two output CSVs.

Outputs:
  outputs/mc100_baryonic_radial.csv
      Columns : R_kpc, b1..b100
      Rows    : ~420 (log-regular 1-800 kpc + 152 obs radii, sorted)
      Last row: chi2_radial per draw (k=0, baryonic Newtonian reference)

  outputs/mc100_baryonic_vertical.csv
      Columns : R_kpc, z_kpc, b1..b100
      Rows    : 44 (Wang+2026 obs points, sorted by R then z)
      Last row: chi2_vertical per draw (k=0)

Source files: outputs/fig2c_weighted_hybrid_mc100_fig2b_NN_{radial,vertical}.csv
"""

from __future__ import annotations
import csv, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import reproduce_utils as RU

OUT = ROOT / "outputs"
N_DRAWS = 100


def _read_col(path: Path, col: str) -> tuple[np.ndarray, ...]:
    """Read a single column plus R_kpc (and z_kpc if present) from a CSV."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    R = np.array([float(r["R_kpc"]) for r in rows])
    vals = np.array([float(r[col]) for r in rows])
    if "z_kpc" in rows[0]:
        z = np.array([float(r["z_kpc"]) for r in rows])
        return R, z, vals
    return R, vals


def main() -> None:
    print("Script 1 — MC100 baryonic realizations")
    print("Loading observations and building grids...")
    RU.load_observations()
    r_grid = RU.make_radial_grid()
    rz_grid = RU.make_vertical_grid()
    print(f"  Radial grid : {len(r_grid)} points  "
          f"[{r_grid[0]:.3f}, {r_grid[-1]:.1f}] kpc")
    print(f"  Vertical grid: {len(rz_grid)} (R,z) obs points")
    print(f"  N_PRIMARY = {RU.N_PRIMARY}  (N_rad={RU.N_OBS_RAD}, N_vert={RU.N_OBS_VERT})")

    rad_curves: list[np.ndarray] = []
    vert_curves: list[np.ndarray] = []
    chi2_r_list: list[float] = []
    chi2_z_list: list[float] = []

    for draw_id in range(1, N_DRAWS + 1):
        tag = f"fig2b_{draw_id:02d}"
        rad_path  = OUT / f"fig2c_weighted_hybrid_mc100_{tag}_radial.csv"
        vert_path = OUT / f"fig2c_weighted_hybrid_mc100_{tag}_vertical.csv"

        # Radial baryonic
        r_src, vc_src = _read_col(rad_path, "Baryonic_3D")
        vc_interp = np.interp(r_grid, r_src, vc_src)
        rad_curves.append(vc_interp)
        chi2_r_list.append(RU.chi2_radial_val(vc_src, r_src))

        # Vertical baryonic — reorder to match sorted rz_grid
        rv_src, zv_src, phi_src = _read_col(vert_path, "Baryonic_3D")
        # Build lookup dict (R,z) -> phi
        phi_map = {(rv_src[i], zv_src[i]): phi_src[i] for i in range(len(phi_src))}
        phi_out = np.array([phi_map[(R, z)] for R, z in rz_grid])
        vert_curves.append(phi_out)
        chi2_z_list.append(RU.chi2_vertical_val(phi_src, rv_src, zv_src))

        if draw_id % 20 == 0:
            print(f"  {draw_id}/{N_DRAWS} draws processed")

    out_rad  = OUT / "mc100_baryonic_radial.csv"
    out_vert = OUT / "mc100_baryonic_vertical.csv"
    RU.write_radial_csv(out_rad,  r_grid,  rad_curves,  chi2_r_list)
    RU.write_vertical_csv(out_vert, rz_grid, vert_curves, chi2_z_list)

    chi2_tot = [chi2_r_list[i] + chi2_z_list[i] for i in range(N_DRAWS)]
    print(f"\nWritten: {out_rad.name}   ({len(r_grid)+1} rows incl. chi2)")
    print(f"Written: {out_vert.name} ({len(rz_grid)+1} rows incl. chi2)")
    print(f"chi2_total (k=0): p16={np.percentile(chi2_tot,16):.1f}  "
          f"p50={np.percentile(chi2_tot,50):.1f}  "
          f"p84={np.percentile(chi2_tot,84):.1f}")
    print(f"chi2_nu   (k=0): p50={np.percentile(chi2_tot,50)/RU.N_PRIMARY:.3f}")


if __name__ == "__main__":
    main()

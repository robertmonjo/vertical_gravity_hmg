"""Step 1 — Build MC100 baryonic realizations for one individual config.

Uses the cylindrical Poisson solver (Imig+2025 calibration basis) for all
configs, matching the approach in release_4fam_kernel/scripts/step1_build_baryonic_mc100.py.

Usage
-----
  python scripts/step1_build_baryonic_mc100.py --config lian_wang [--full]
  python scripts/step1_build_baryonic_mc100.py --config de_salas  [--full]
  python scripts/step1_build_baryonic_mc100.py --config mcmillan  [--full]
  python scripts/step1_build_baryonic_mc100.py --config mcgaugh_imig [--full]

Fast (default) — verify pre-computed CSVs in outputs/{config}/.
Full (--full)  — regenerate using Imig+2025 Poisson solver (~13 min setup + ~100 draws).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav.observations import load_observations, radial_fit_arrays, vertical_arrays
from vgrav.baryonic import (
    build_mc100_draws,
    make_radial_grid,
    imig_precompute,
    calibrate_imig_draw,
    RANDOM_SEED,
)
from vgrav.chi2 import chi2_radial, chi2_vertical, N_PRIMARY
from vgrav.solver import make_grid, phi_difference, radial_speed, blend_outer
from vgrav._constants import G

CONFIGS = ["mcgaugh_imig", "lian_wang", "de_salas", "mcmillan"]
CONFIG_BAND = {
    "mcgaugh_imig": "baryon_band_mcgaugh_imig.csv",
    "lian_wang":    "baryon_band_lian_wang.csv",
    "de_salas":     "baryon_band_de_salas.csv",
    "mcmillan":     "baryon_band_mcmillan.csv",
}


def _write_csv(
    path: Path,
    coords,
    header_coords: list[str],
    draws: list[np.ndarray],
    chi2_key: str,
    chi2_vals: list[float],
) -> None:
    labels = [f"b{i+1}" for i in range(len(draws))]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header_coords + labels)
        for i in range(len(coords)):
            if isinstance(coords[i], (list, np.ndarray)) and len(coords[i]) == 2:
                row_coords = [f"{coords[i][0]:.6g}", f"{coords[i][1]:.6g}"]
            else:
                row_coords = [f"{float(coords[i]):.6g}"]
            w.writerow(row_coords + [f"{draws[j][i]:.6g}" for j in range(len(draws))])
        extra = [""] if len(header_coords) == 2 else []
        w.writerow([chi2_key] + extra + [f"{v:.6g}" for v in chi2_vals])


def _verify_fast(out_dir: Path, config: str) -> None:
    print(f"Step 1 — Verifying pre-computed baryonic MC100 CSVs (fast mode) [{config}]")
    for fname in ("mc100_baryonic_radial.csv", "mc100_baryonic_vertical.csv"):
        p = out_dir / fname
        if not p.exists():
            print(f"  MISSING: {fname}")
            print("  Run with --full to regenerate.")
            return
        with open(p, newline="", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        header = rows[0]
        n_draws = sum(1 for h in header if h.startswith("b"))
        chi2_vals = [float(rows[-1][i]) for i, h in enumerate(header) if h.startswith("b")]
        print(f"  {fname}")
        print(f"    Draws       : {n_draws}")
        print(f"    chi2 p50    : {np.percentile(chi2_vals, 50):.1f}")
        print(f"    chi2_nu(k=0): {np.percentile(chi2_vals, 50) / N_PRIMARY:.3f}")
    print("\nVerification complete.  Run step2 --full to fit gravity models.")


def _run_full(config: str, out_dir: Path, band_path: Path, n_draws_limit: int | None = None) -> None:
    label = f"first {n_draws_limit}" if n_draws_limit else "all"
    print(f"Step 1 — Regenerating baryonic draws [{config}] ({label} draws, Poisson solver)")

    _rot, vert = load_observations()
    rr, vv, ss = radial_fit_arrays(
        chi2_catalog_path=ROOT / "data" / "fig2_observational_catalog.csv"
    )
    rv, zv, phi_obs, sig_phi, sig_z = vertical_arrays(vert=vert)
    print(f"  Observations: {len(rr)} radial + {len(rv)} vertical points")

    print(f"  Loading band: {band_path.name} ...")
    r_line, all_draws = build_mc100_draws(band_path=band_path)
    draws = all_draws[:n_draws_limit] if n_draws_limit else all_draws
    n_draws = len(draws)
    print(f"  Processing {n_draws} MC target curves  (seed={RANDOM_SEED})")

    r_grid = make_radial_grid(r_obs=rr)

    print("  Building cylindrical grid and computing Imig+2025 calibration basis "
          "(13 Poisson solves — one-time cost)...", flush=True)
    cyl_grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
    precomp = imig_precompute(cyl_grid)
    print("  Calibration basis ready.")

    rad_curves: list[np.ndarray] = []
    vert_curves: list[np.ndarray] = []
    chi2_r_list: list[float] = []
    chi2_z_list: list[float] = []

    print("  Calibration : Imig+2025 12-weight")

    for i, (lbl, vc_target, _u) in enumerate(draws):
        _rho_N, total_mass, phi_N, _weights = calibrate_imig_draw(precomp, vc_target, r_line)

        vc_N = radial_speed(cyl_grid, phi_N, r_grid)
        outer_vc = np.sqrt(G * total_mass / np.maximum(r_grid, 1e-9))
        vc_N = blend_outer(r_grid, vc_N, outer_vc)
        rad_curves.append(vc_N)
        chi2_r_list.append(chi2_radial(vc_N, r_grid, rr, vv, ss))

        phi_diff = phi_difference(cyl_grid, phi_N, rv, zv)
        vert_curves.append(phi_diff)
        chi2_z_list.append(
            chi2_vertical(phi_diff, rv, zv, rv, zv, phi_obs, sig_phi, sig_z)
        )

        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{n_draws}  "
                  f"chi2_rad={chi2_r_list[-1]:.1f}  chi2_vert={chi2_z_list[-1]:.1f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_rad  = out_dir / "mc100_baryonic_radial.csv"
    out_vert = out_dir / "mc100_baryonic_vertical.csv"

    rz_grid = np.column_stack([rv, zv])
    _write_csv(out_rad,  r_grid,  ["R_kpc"],         rad_curves,  "chi2_radial",   chi2_r_list)
    _write_csv(out_vert, rz_grid, ["R_kpc", "z_kpc"], vert_curves, "chi2_vertical", chi2_z_list)

    chi2_tot = [chi2_r_list[i] + chi2_z_list[i] for i in range(n_draws)]
    print(f"\nWritten: {out_rad.name}  ({len(r_grid)+1} rows incl. chi2)")
    print(f"Written: {out_vert.name}  ({len(rv)+1} rows incl. chi2)")
    print(f"chi2_total (k=0): p50 = {np.percentile(chi2_tot, 50):.1f}")
    print(f"chi2_nu   (k=0): p50 = {np.percentile(chi2_tot, 50) / N_PRIMARY:.3f}")
    print("Step 1 complete.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", choices=CONFIGS, required=True,
                        help="Baryonic configuration to generate")
    parser.add_argument("--full", action="store_true",
                        help="Regenerate from scratch using the Poisson solver (slow)")
    parser.add_argument("--n-draws", type=int, default=None, metavar="N",
                        help="Generate only the first N draws (quick validation)")
    args = parser.parse_args()

    out_dir   = ROOT / "outputs" / args.config
    band_path = ROOT / "data" / CONFIG_BAND[args.config]

    if not band_path.exists():
        print(f"ERROR: {band_path} not found. Run make_individual_baryon_bands.py first.")
        sys.exit(1)

    if args.full or args.n_draws:
        _run_full(args.config, out_dir, band_path, n_draws_limit=args.n_draws)
    else:
        _verify_fast(out_dir, args.config)


if __name__ == "__main__":
    main()

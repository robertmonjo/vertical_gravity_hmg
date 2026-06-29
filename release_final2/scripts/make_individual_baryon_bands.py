"""Create per-family baryon_band CSVs for release_final2.

release_final2 uses four INDIVIDUAL baryonic mass models instead of kernel
ensembles. Each config needs its own baryon_band_{config}.csv where:
  - hybrid_* columns = that family's rotation curve + spread
  - center_* columns = all family centers (for dotted-line comparison in Fig. 2)

Configs and their family IDs
-----------------------------
  mcgaugh_imig  → baryon_band_nfam1.csv   (already individual; direct copy)
  lian_wang     → center_Wang2026_Lian2022
  de_salas      → center_deSalas2019_B2
  mcmillan      → center_McMillan2017

For lian_wang/de_salas/mcmillan: the center is taken from baryon_band_nfam4.csv
(which has all four center_* columns).  The spread is estimated by scaling the
McGaugh/Imig fractional uncertainty from baryon_band_nfam1.csv.

Note: The approximate spread is acceptable for visual figures; the proper spread
requires running rebuild_baryon_band.py with each individual family.

Usage
-----
  python scripts/make_individual_baryon_bands.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# config → family ID in baryon_band_nfam4.csv center_* columns
CONFIG_FAM = {
    "lian_wang": "Wang2026_Lian2022",
    "de_salas":  "deSalas2019_B2",
    "mcmillan":  "McMillan2017",
}


def _read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        fieldnames = reader.fieldnames or []
    return list(fieldnames), rows


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"  Written: {path.name}  ({len(rows)} rows)")


def main() -> None:
    # ── Step 1: mcgaugh_imig = copy of nfam1 (already individual) ─────────────
    src_nfam1 = DATA / "baryon_band_nfam1.csv"
    dst_mi = DATA / "baryon_band_mcgaugh_imig.csv"
    if src_nfam1.exists() and not dst_mi.exists():
        import shutil
        shutil.copy(src_nfam1, dst_mi)
        print(f"  Copied: {dst_mi.name}  (mcgaugh_imig = nfam1 band)")
    elif dst_mi.exists():
        print(f"  Exists: {dst_mi.name}  (mcgaugh_imig)")

    # ── Load reference data ────────────────────────────────────────────────────
    if not src_nfam1.exists():
        print("ERROR: baryon_band_nfam1.csv not found in data/.")
        sys.exit(1)
    fn1, rows_nfam1 = _read_csv(src_nfam1)

    src_nfam4 = DATA / "baryon_band_nfam4.csv"
    if not src_nfam4.exists():
        print("ERROR: baryon_band_nfam4.csv not found in data/.")
        sys.exit(1)
    fn4, rows_nfam4 = _read_csv(src_nfam4)

    R_vals = np.array([float(r["R_kpc"]) for r in rows_nfam1])
    n = len(R_vals)

    # Fractional half-spread from McGaugh/Imig (nfam1 is individual, so this is
    # a good proxy for single-family density uncertainty)
    center_mg = np.array([float(r["hybrid_center"]) for r in rows_nfam1])
    p16_mg    = np.array([float(r["hybrid_p16"])    for r in rows_nfam1])
    p84_mg    = np.array([float(r["hybrid_p84"])    for r in rows_nfam1])
    frac_half = np.clip((p84_mg - p16_mg) / (2.0 * np.maximum(center_mg, 1.0)), 0.0, 0.5)

    # ── Step 2: lian_wang / de_salas / mcmillan ───────────────────────────────
    for config, fam_id in CONFIG_FAM.items():
        dst = DATA / f"baryon_band_{config}.csv"
        if dst.exists():
            print(f"  Exists: {dst.name}  ({config})")
            continue

        center_col = f"center_{fam_id}"
        if center_col not in rows_nfam4[0]:
            print(f"  MISSING column {center_col} in baryon_band_nfam4.csv — skip {config}.")
            continue

        center_fam = np.array([float(r[center_col]) for r in rows_nfam4])

        # Apply same fractional spread as McGaugh/Imig (scaled to family center)
        spread = frac_half * center_fam
        p5_fam  = center_fam * (1.0 - 1.65 * frac_half)   # ~p5 ≈ p50 - 1.65σ
        p16_fam = center_fam - spread
        p84_fam = center_fam + spread
        p95_fam = center_fam * (1.0 + 1.65 * frac_half)

        # Build output rows with all center_* columns from nfam4
        out_rows = []
        for i in range(n):
            row = {
                "R_kpc":          f"{R_vals[i]:.7g}",
                "hybrid_p5":      f"{max(p5_fam[i], 0.0):.6f}",
                "hybrid_p16":     f"{max(p16_fam[i], 0.0):.6f}",
                "hybrid_center":  f"{center_fam[i]:.6f}",
                "hybrid_p84":     f"{p84_fam[i]:.6f}",
                "hybrid_p95":     f"{p95_fam[i]:.6f}",
            }
            # Copy all weight_* and center_* columns from nfam4
            for k in fn4:
                if k.startswith(("weight_", "center_")) and k != "R_kpc":
                    row[k] = rows_nfam4[i][k]
            out_rows.append(row)

        all_keys = (["R_kpc", "hybrid_p5", "hybrid_p16", "hybrid_center",
                     "hybrid_p84", "hybrid_p95"] +
                    [k for k in fn4 if k.startswith(("weight_", "center_"))])
        _write_csv(dst, all_keys, out_rows)
        print(f"  Created: {dst.name}  ({config} = approx. {fam_id} band)")

    print("\nDone.  Run rebuild_baryon_band.py for exact per-family bands.")


if __name__ == "__main__":
    main()

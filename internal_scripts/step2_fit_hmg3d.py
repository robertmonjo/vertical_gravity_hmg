"""Compare HMG k=1 (midplane g_r) vs HMG k=1 3D (local g_r from 2D potential).

Runs both variants over the full MC100 baryonic band and writes per-draw
and summary chi2_nu statistics for direct comparison.

Requires step1 outputs (mc100_baryonic_radial.csv, mc100_baryonic_vertical.csv).

Usage
-----
    python step2_fit_hmg3d.py [--n-draws N]
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent        # internal_scripts/
ROOT = HERE.parent / "release"               # release/ — provides vgrav package
sys.path.insert(0, str(HERE))               # for local hmg3d import
sys.path.insert(0, str(ROOT))               # for vgrav.*

from vgrav.observations import load_observations, radial_fit_arrays, vertical_arrays
from vgrav.chi2 import chi2_radial, chi2_vertical, N_PRIMARY
from vgrav.models import predict_hmg_common_s
from hmg3d import predict_hmg_common_s_3D   # local copy in internal_scripts/
from vgrav.baryonic import (
    build_mc100_draws,
    imig_precompute,
    imig_calibrate_weights,
    reconstruct_phi_from_weights,
)
from vgrav.solver import make_grid

OUT = HERE / "outputs"

MODEL_K = {
    "hmg_k1":    1,
    "hmg_k1_3d": 1,
}

PERCENTILES = [5, 16, 50, 84, 95]


def _read_baryonic_draws(rad_path: Path, vert_path: Path):
    with open(rad_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    hdr = rows[0]
    draw_idx = [i for i, h in enumerate(hdr) if h.startswith("b")]
    r_idx = hdr.index("R_kpc")
    data_rows = rows[1:-1]
    r_grid = np.array([float(r[r_idx]) for r in data_rows])
    rad_curves = [np.array([float(r[i]) for r in data_rows]) for i in draw_idx]

    with open(vert_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    hdr = rows[0]
    draw_idx = [i for i, h in enumerate(hdr) if h.startswith("b")]
    R_col, z_col = hdr.index("R_kpc"), hdr.index("z_kpc")
    data_rows = rows[1:-1]
    rv = np.array([float(r[R_col]) for r in data_rows])
    zv = np.array([float(r[z_col]) for r in data_rows])
    vert_curves = [np.array([float(r[i]) for r in data_rows]) for i in draw_idx]

    return r_grid, rv, zv, rad_curves, vert_curves


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-draws", type=int, default=None,
                        help="Limit to first N draws (default: all)")
    args = parser.parse_args()

    _rot, vert = load_observations()
    rr, vv, ss = radial_fit_arrays(
        chi2_catalog_path=ROOT / "data" / "fig2_observational_catalog.csv"
    )
    rv_obs, zv_obs, phi_obs, sig_phi, sig_z = vertical_arrays(vert=vert)

    rad_p = OUT / "mc100_baryonic_radial.csv"
    vert_p = OUT / "mc100_baryonic_vertical.csv"
    if not rad_p.exists() or not vert_p.exists():
        print("ERROR: run step1 --full first to produce baryonic MC100 CSVs.")
        sys.exit(1)

    r_grid, rv, zv, rad_bary, vert_bary = _read_baryonic_draws(rad_p, vert_p)
    n_draws = min(len(rad_bary), args.n_draws) if args.n_draws else len(rad_bary)
    print(f"Loaded {len(rad_bary)} baryonic draws; processing {n_draws}.")

    # Imig+2025 precompute — same grid as step2 (r_min=0.0).
    print("Computing Imig+2025 calibration basis (r_min=0.0)...", flush=True)
    cyl_grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
    precomp = imig_precompute(cyl_grid)
    print("Imig+2025 basis ready.", flush=True)

    r_line, band_draws = build_mc100_draws()
    weights_per_draw = [
        imig_calibrate_weights(precomp, vc_tgt, r_line)
        for _, vc_tgt, _ in band_draws[:n_draws]
    ]
    target_v_per_draw = [vc_tgt for _, vc_tgt, _ in band_draws[:n_draws]]
    print(f"Imig weights ready ({n_draws} draws).", flush=True)

    records: list[dict] = []

    for i in range(n_draws):
        vc_n = rad_bary[i]
        phi_n = vert_bary[i]
        weights_i = weights_per_draw[i]

        # 2D Newtonian potential on the full grid — needed by 3D variant.
        phi_n_2d = reconstruct_phi_from_weights(weights_i, precomp)

        v2_n_rad  = target_v_per_draw[i] ** 2          # smooth band target on r_line
        v2_n_vert = np.interp(rv_obs, r_grid, vc_n) ** 2  # midplane Poisson at obs R

        row: dict = {"draw": i + 1}

        # ── HMG k1 (existing midplane approximation) ──────────────────────────
        vc_rline, phi_m, s_fit = predict_hmg_common_s(
            r_line, v2_n_rad, v2_n_vert, phi_n,
            rv_obs, zv_obs, rr, vv, ss, phi_obs, sig_phi, sig_z,
        )
        vc_m = np.interp(r_grid, r_line, vc_rline)
        cr = chi2_radial(vc_m, r_grid, rr, vv, ss)
        cz = chi2_vertical(phi_m, rv_obs, zv_obs, rv_obs, zv_obs, phi_obs, sig_phi, sig_z)
        dof = max(N_PRIMARY - MODEL_K["hmg_k1"], 1)
        row.update({
            "hmg_k1_chi2_radial":   cr,
            "hmg_k1_chi2_vertical": cz,
            "hmg_k1_chi2_total":    cr + cz,
            "hmg_k1_chi2_nu":       (cr + cz) / dof,
            "hmg_k1_s_fit":         s_fit,
        })

        # ── HMG k1 3D (accurate local field) ─────────────────────────────────
        vc_rline_3d, phi_m_3d, s_fit_3d = predict_hmg_common_s_3D(
            r_line, v2_n_rad, phi_n,
            rv_obs, zv_obs, rr, vv, ss, phi_obs, sig_phi, sig_z,
            cyl_grid, phi_n_2d,
        )
        vc_m_3d = np.interp(r_grid, r_line, vc_rline_3d)
        cr3 = chi2_radial(vc_m_3d, r_grid, rr, vv, ss)
        cz3 = chi2_vertical(phi_m_3d, rv_obs, zv_obs, rv_obs, zv_obs, phi_obs, sig_phi, sig_z)
        dof3 = max(N_PRIMARY - MODEL_K["hmg_k1_3d"], 1)
        row.update({
            "hmg_k1_3d_chi2_radial":   cr3,
            "hmg_k1_3d_chi2_vertical": cz3,
            "hmg_k1_3d_chi2_total":    cr3 + cz3,
            "hmg_k1_3d_chi2_nu":       (cr3 + cz3) / dof3,
            "hmg_k1_3d_s_fit":         s_fit_3d,
        })

        records.append(row)
        print(
            f"  draw {i+1:3d}/{n_draws}  "
            f"hmg_k1 chi2nu={row['hmg_k1_chi2_nu']:.3f} (s={s_fit:.2f})  "
            f"hmg_k1_3d chi2nu={row['hmg_k1_3d_chi2_nu']:.3f} (s={s_fit_3d:.2f})",
            flush=True,
        )

    # ── Write per-draw CSV ────────────────────────────────────────────────────
    OUT.mkdir(exist_ok=True)
    per_draw_path = OUT / "mc100_hmg3d_per_draw.csv"
    fieldnames = list(records[0].keys())
    with open(per_draw_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(records)
    print(f"\nPer-draw CSV: {per_draw_path}")

    # ── Write summary statistics CSV ──────────────────────────────────────────
    metrics = [
        "hmg_k1_chi2_radial",   "hmg_k1_chi2_vertical",
        "hmg_k1_chi2_total",    "hmg_k1_chi2_nu",
        "hmg_k1_3d_chi2_radial", "hmg_k1_3d_chi2_vertical",
        "hmg_k1_3d_chi2_total", "hmg_k1_3d_chi2_nu",
    ]
    pct_labels = [f"p{p}" for p in PERCENTILES]
    summary_path = OUT / "mc100_hmg3d_stats.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as fh:
        w2 = csv.writer(fh)
        w2.writerow(["metric"] + pct_labels)
        for m in metrics:
            vals = np.array([rec[m] for rec in records])
            pcts = np.percentile(vals, PERCENTILES)
            w2.writerow([m] + [f"{v:.6g}" for v in pcts])
    print(f"Summary CSV  : {summary_path}\n")

    # ── Print quick comparison ────────────────────────────────────────────────
    print("=" * 62)
    print(f"{'Metric':<35} {'HMG k1':>10} {'HMG k1 3D':>10}")
    print("-" * 62)
    for key, label in [
        ("hmg_k1_chi2_nu",    "hmg_k1_3d_chi2_nu"),
    ]:
        v1 = np.array([r[key] for r in records])
        v2 = np.array([r[label] for r in records])
        for plab, pval in zip(pct_labels, PERCENTILES):
            print(
                f"  chi2_nu {plab:<26} "
                f"{np.percentile(v1, pval):>10.3f} "
                f"{np.percentile(v2, pval):>10.3f}"
            )
    print("=" * 62)


if __name__ == "__main__":
    main()

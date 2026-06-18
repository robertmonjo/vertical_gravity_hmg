"""Draw-by-draw chi2 comparison: CDM Einasto vs HMG k=1 on the qcopula MC100 ensemble.

Both models are evaluated on the same 100 baryonic draws
(fig2c_weighted_hybrid_mc100_fig2b_NN_*).

CDM Einasto chi2 is computed from predictions already stored in the per-draw CSVs
(no re-fitting needed).  HMG k=1 chi2 comes from fig2c_hmg_common_s_mc100_detail.csv.

Outputs:
  outputs/qcopula_mc100_einasto_vs_hmg_detail.csv
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from make_fig2_radial_extended import collect_radial_fit_constraints
from reproduce_fig1_fit import vertical_force_from_phi
from run_comparisons import parse_tex_tables

OUT = ROOT / "outputs"
N_DRAWS = 100
PREFIX_DRAW = "fig2c_weighted_hybrid_mc100"
K_EINASTO = 3
K_HMG = 1
N_PRIMARY = 196   # 152 radial + 44 vertical


def read_csv(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append({k: float(v) for k, v in row.items()})
    return rows


def main():
    # --- observational data ---
    rot, vert = parse_tex_tables()
    radial_obs, _ = collect_radial_fit_constraints(rot)
    rr, vv, ss = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    rv = np.array([r["R_kpc"] for r in vert])
    zv = np.array([r["z_kpc"] for r in vert])
    phi_obs = np.array([r["Phi_kms2"] for r in vert])
    sig_phi = np.array([r["sigma_Phi_kms2"] for r in vert])
    sig_z  = np.array([r["sigma_z_kpc"]    for r in vert])

    # --- HMG k=1 results ---
    hmg = {}
    hmg_path = OUT / "fig2c_hmg_common_s_mc100_detail.csv"
    with open(hmg_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            hmg[row["scenario"]] = {
                "s": float(row["s"]),
                "chi2_nu": float(row["chi2_nu"]),
                "chi2_total": float(row["chi2_total"]),
            }

    rows_out = []

    for draw_id in range(1, N_DRAWS + 1):
        scenario = f"fig2b_{draw_id:02d}"
        radial_path = OUT / f"{PREFIX_DRAW}_{scenario}_radial.csv"
        vertical_path = OUT / f"{PREFIX_DRAW}_{scenario}_vertical.csv"

        radial_rows = read_csv(radial_path)
        vertical_rows = read_csv(vertical_path)

        r_line = np.array([r["R_kpc"] for r in radial_rows])
        vc_ein_line = np.array([r["CDM Einasto"] for r in radial_rows])

        phi_ein = np.array([r["CDM Einasto"] for r in vertical_rows])
        rv_file = np.array([r["R_kpc"] for r in vertical_rows])
        zv_file = np.array([r["z_kpc"] for r in vertical_rows])

        # radial chi2
        vc_ein_at_obs = np.interp(rr, r_line, vc_ein_line)
        chi2_r = float(np.sum(((vc_ein_at_obs - vv) / ss) ** 2))

        # vertical chi2 — need kz from the stored phi predictions
        kz = vertical_force_from_phi(phi_ein, rv_file, zv_file)
        sig_eff = np.sqrt(sig_phi ** 2 + (kz * sig_z) ** 2)
        chi2_z = float(np.sum(((phi_ein - phi_obs) / sig_eff) ** 2))

        chi2_total_ein = chi2_r + chi2_z
        chi2_nu_ein = chi2_total_ein / (N_PRIMARY - K_EINASTO)  # /193

        hmg_row = hmg.get(scenario, {})
        chi2_nu_hmg = hmg_row.get("chi2_nu", float("nan"))
        chi2_total_hmg = hmg_row.get("chi2_total", float("nan"))
        s_hmg = hmg_row.get("s", float("nan"))

        winner = "HMG" if chi2_nu_hmg < chi2_nu_ein else "Einasto"

        rows_out.append({
            "scenario": scenario,
            "draw_id": draw_id,
            "s_hmg": s_hmg,
            "chi2_nu_einasto": chi2_nu_ein,
            "chi2_r_einasto": chi2_r,
            "chi2_z_einasto": chi2_z,
            "chi2_total_einasto": chi2_total_ein,
            "chi2_nu_hmg_k1": chi2_nu_hmg,
            "chi2_total_hmg_k1": chi2_total_hmg,
            "delta_chi2_nu": chi2_nu_hmg - chi2_nu_ein,  # >0 means Einasto wins
            "winner": winner,
        })

        print(
            f"[{draw_id:03d}] Einasto chi2nu={chi2_nu_ein:.3f}"
            f"  HMG chi2nu={chi2_nu_hmg:.3f}"
            f"  delta={chi2_nu_hmg - chi2_nu_ein:+.3f}"
            f"  -> {winner}",
            flush=True,
        )

    # --- write detail CSV ---
    out_path = OUT / "qcopula_mc100_einasto_vs_hmg_detail.csv"
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)

    # --- summary stats ---
    ein_vals = np.array([r["chi2_nu_einasto"] for r in rows_out])
    hmg_vals = np.array([r["chi2_nu_hmg_k1"]  for r in rows_out])
    delta     = np.array([r["delta_chi2_nu"]    for r in rows_out])
    n_hmg_wins = int(np.sum(delta < 0))
    n_ein_wins = int(np.sum(delta > 0))

    print("\n=== Summary (same 100 qcopula draws, draw-by-draw) ===")
    print(f"  CDM Einasto chi2_nu: min={ein_vals.min():.3f}  "
          f"p16={np.percentile(ein_vals,16):.3f}  "
          f"p50={np.percentile(ein_vals,50):.3f}  "
          f"p84={np.percentile(ein_vals,84):.3f}  "
          f"max={ein_vals.max():.3f}")
    print(f"  HMG k=1    chi2_nu: min={hmg_vals.min():.3f}  "
          f"p16={np.percentile(hmg_vals,16):.3f}  "
          f"p50={np.percentile(hmg_vals,50):.3f}  "
          f"p84={np.percentile(hmg_vals,84):.3f}  "
          f"max={hmg_vals.max():.3f}")
    print(f"  HMG wins (draw-by-draw): {n_hmg_wins}/100")
    print(f"  Einasto wins:            {n_ein_wins}/100")
    print(f"  delta chi2_nu (HMG-Einasto): "
          f"p16={np.percentile(delta,16):+.3f}  "
          f"p50={np.percentile(delta,50):+.3f}  "
          f"p84={np.percentile(delta,84):+.3f}")
    print(f"\n  Detail saved to: {out_path}")


if __name__ == "__main__":
    main()

"""
Patch fig3c_stochastic_mc100 HMG column with single-parameter (s_R=s_Z=s) fit.

The existing per-draw CSVs contain HMG curves fitted with two independent
parameters (s_R, s_Z). This script replaces the 'HMG anis. s>1' column in
all 100 radial and vertical per-draw CSVs with curves from the common-s fit,
then rebuilds the percentile and stats-summary files used by
make_fig2b_consolidated.py.
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from build_fig3b_baryonic_envelope_models import hmg_radial, read_table
from compare_hmg_vertical_eq27_eq37 import hmg_eq27_vertical
from make_fig2_radial_extended import collect_radial_fit_constraints
from reproduce_fig1_fit import vertical_force_from_phi
from run_comparisons import parse_tex_tables

OUT     = ROOT / "outputs"
PREFIX  = "fig3c_stochastic_mc100"
N_DRAWS = 100
N_OBS   = 196  # 152 radial + 44 vertical
HMG_COL = "HMG anis. s>1"
PERCENTILES = [5, 16, 50, 84, 95]


def _pct_key(col, p):
    return f"{col}_p{p}"


def main():
    # ── observational data (same across all draws) ──────────────────────────
    rot, vert = parse_tex_tables()
    radial_obs, _ = collect_radial_fit_constraints(rot)
    rr = radial_obs[:, 0]   # R_kpc  (152,)
    vv = radial_obs[:, 1]   # vc_obs (152,)
    ss = radial_obs[:, 2]   # sigma_v (152,)

    rv      = np.array([row["R_kpc"]       for row in vert])
    zv      = np.array([row["z_kpc"]       for row in vert])
    phi_obs = np.array([row["Phi_kms2"]    for row in vert])
    sig_phi = np.array([row["sigma_Phi_kms2"] for row in vert])
    sig_z   = np.array([row["sigma_z_kpc"] for row in vert])

    # ── get R grid from first draw ───────────────────────────────────────────
    rad0   = read_table(OUT / f"{PREFIX}_{PREFIX[:5]}_001_radial.csv")
    r_line = rad0["R_kpc"]  # (1038,)

    # ── loop over draws ──────────────────────────────────────────────────────
    radial_hmg_all  = []  # (N_DRAWS, 1038)
    vert_hmg_all    = []  # (N_DRAWS, 44)
    chi2_rows       = []

    for i in range(1, N_DRAWS + 1):
        rad_path  = OUT / f"{PREFIX}_{PREFIX[:5]}_{i:03d}_radial.csv"
        vert_path = OUT / f"{PREFIX}_{PREFIX[:5]}_{i:03d}_vertical.csv"

        rad_tbl  = read_table(rad_path)
        vert_tbl = read_table(vert_path)

        v_n_3d   = rad_tbl["Baryonic_3D"]          # v_N(R) [km/s]
        phi_n    = vert_tbl["Baryonic_3D"]          # Φ_N at 44 data points [km²/s²]
        v2_n_vert = np.interp(rv, r_line, v_n_3d ** 2)

        def model(log_s):
            s  = math.exp(float(log_s))
            vc = hmg_radial(v_n_3d ** 2, r_line, s)
            phi_hmg, _, _ = hmg_eq27_vertical(rv, zv, v2_n_vert, phi_n, s)
            return vc, phi_hmg

        def chi2_fn(log_s):
            vc_line, phi_hmg = model(log_s)
            vc    = np.interp(rr, r_line, vc_line)
            kz    = vertical_force_from_phi(phi_hmg, rv, zv)
            sig_e = np.sqrt(sig_phi ** 2 + (kz * sig_z) ** 2)
            c_r   = float(np.sum(((vc - vv) / ss) ** 2))
            c_z   = float(np.sum(((phi_hmg - phi_obs) / sig_e) ** 2))
            return c_r, c_z, c_r + c_z

        fit = minimize_scalar(
            lambda x: chi2_fn(x)[2],
            bounds=(0.0, math.log(300.0)),
            method="bounded",
            options={"xatol": 1e-9, "maxiter": 500},
        )
        s         = math.exp(float(fit.x))
        c_r, c_z, c_tot = chi2_fn(fit.x)
        chi2_nu   = c_tot / (N_OBS - 1)

        vc_line, phi_hmg = model(fit.x)
        radial_hmg_all.append(vc_line)
        vert_hmg_all.append(phi_hmg)

        chi2_rows.append({
            "draw": i,
            "s": s,
            "chi2_radial": c_r,
            "chi2_vertical": c_z,
            "chi2_total": c_tot,
            "chi2_nu": chi2_nu,
        })
        print(f"[{i:03d}/{N_DRAWS}] s={s:.4f}  chi2_nu={chi2_nu:.4f}")

        # ── patch radial per-draw CSV ────────────────────────────────────────
        rows_r = list(csv.DictReader(rad_path.open(encoding="utf-8", newline="")))
        for j, row in enumerate(rows_r):
            row[HMG_COL] = f"{vc_line[j]:.8g}"
        with rad_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows_r[0].keys()))
            writer.writeheader()
            writer.writerows(rows_r)

        # ── patch vertical per-draw CSV ──────────────────────────────────────
        rows_v = list(csv.DictReader(vert_path.open(encoding="utf-8", newline="")))
        for j, row in enumerate(rows_v):
            row[HMG_COL] = f"{phi_hmg[j]:.8g}"
        with vert_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows_v[0].keys()))
            writer.writeheader()
            writer.writerows(rows_v)

    radial_hmg_all = np.asarray(radial_hmg_all)   # (100, 1038)
    vert_hmg_all   = np.asarray(vert_hmg_all)      # (100, 44)

    # ── rebuild radial percentiles file ─────────────────────────────────────
    rad_perc_path = OUT / f"{PREFIX}_radial_percentiles.csv"
    rad_perc_rows = list(csv.DictReader(rad_perc_path.open(encoding="utf-8", newline="")))
    hmg_col_base  = "HMG_anis_s1"
    for j, row in enumerate(rad_perc_rows):
        vals = radial_hmg_all[:, j]
        for p in PERCENTILES:
            row[f"{hmg_col_base}_p{p}"] = f"{float(np.percentile(vals, p)):.8g}"
        row[f"{hmg_col_base}_min"] = f"{float(vals.min()):.8g}"
        row[f"{hmg_col_base}_max"] = f"{float(vals.max()):.8g}"
    with rad_perc_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rad_perc_rows[0].keys()))
        writer.writeheader()
        writer.writerows(rad_perc_rows)

    # ── rebuild vertical percentiles file ────────────────────────────────────
    vert_perc_path = OUT / f"{PREFIX}_vertical_percentiles.csv"
    vert_perc_rows = list(csv.DictReader(vert_perc_path.open(encoding="utf-8", newline="")))
    for j, row in enumerate(vert_perc_rows):
        vals = vert_hmg_all[:, j]
        for p in PERCENTILES:
            row[f"{hmg_col_base}_p{p}"] = f"{float(np.percentile(vals, p)):.8g}"
        row[f"{hmg_col_base}_min"] = f"{float(vals.min()):.8g}"
        row[f"{hmg_col_base}_max"] = f"{float(vals.max()):.8g}"
    with vert_perc_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(vert_perc_rows[0].keys()))
        writer.writeheader()
        writer.writerows(vert_perc_rows)

    # ── rebuild stats summary ────────────────────────────────────────────────
    stats_path  = OUT / f"{PREFIX}_stats_summary.csv"
    stats_rows  = list(csv.DictReader(stats_path.open(encoding="utf-8", newline="")))
    # Remove old HMG rows
    stats_rows  = [r for r in stats_rows if r.get("model", "").strip() != HMG_COL]

    quants = ["chi2_radial", "chi2_vertical", "chi2_total", "chi2_nu"]
    fields = ["model", "quantity"] + [f"p{p}" for p in PERCENTILES]
    for qty in quants:
        vals = np.array([r[qty] for r in chi2_rows], dtype=float)
        stats_rows.append({
            "model":    HMG_COL,
            "quantity": qty,
            **{f"p{p}": f"{float(np.percentile(vals, p)):.9g}" for p in PERCENTILES},
        })

    with stats_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(stats_rows)

    # summary
    chi2_nu_vals = np.array([r["chi2_nu"] for r in chi2_rows], dtype=float)
    print(f"\nDone. HMG single-s chi2_nu: "
          f"p16={np.percentile(chi2_nu_vals,16):.3f}  "
          f"p50={np.percentile(chi2_nu_vals,50):.3f}  "
          f"p84={np.percentile(chi2_nu_vals,84):.3f}")


if __name__ == "__main__":
    main()

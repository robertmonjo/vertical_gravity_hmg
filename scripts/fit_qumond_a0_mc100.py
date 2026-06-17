"""1-parameter QUMOND fit (free a0) on the MC100 ensemble.

Three interpolating functions are tested: simple, standard, rar.
k=1: only a0 is free. The baryonic model is fixed (per-draw MC100 baryon draw).

QUMOND local approximation (no Poisson re-solve):
  radial:   vc(r, a0)  = sqrt( nu(g_N(r)/a0) ) * v_N(r)
  vertical: Phi(R,z,a0) = nu(g_N(R)/a0) * Phi_N(R,z)
where g_N(R) = v_N(R)^2 / R  (midplane Newtonian centripetal acceleration).

This approximation is identical to what run_comparisons.py uses for the
existing MOND-kind-free-a0 columns and is sufficient to quantify whether
freeing a0 improves chi2 significantly.

Outputs (per interpolating function, e.g. for kind='simple'):
  outputs/fig2_consolidated_qumond_simple_a0_mc100_detail.csv
  outputs/fig2_consolidated_qumond_simple_a0_mc100_summary.csv
And a combined comparison CSV:
  outputs/fig2_consolidated_qumond_a0_mc100_comparison.csv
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

from build_fig2_consolidated_baryonic_models import read_table
from build_fig2_consolidated_mc100 import N_DRAWS, PREFIX as BUILD_PREFIX, generate_targets
from make_fig2_radial_extended import collect_radial_fit_constraints
from reproduce_fig1_fit import vertical_force_from_phi
from run_comparisons import A0_KMS2_PER_KPC, parse_tex_tables

OUT = ROOT / "outputs"
N_PRIMARY = 196      # 152 radial + 44 vertical
N_DOF_K0 = N_PRIMARY     # k=0: no free parameters
N_DOF_K1 = N_PRIMARY - 1  # k=1: a0 free

KINDS = ("simple", "standard", "rar")


# ---------------------------------------------------------------------------
# nu interpolating functions (local approximation)
# ---------------------------------------------------------------------------

def nu_mond(x, kind):
    x = np.maximum(np.asarray(x, dtype=float), 1e-12)
    if kind == "simple":
        return 0.5 + np.sqrt(0.25 + 1.0 / x)
    if kind == "standard":
        return np.sqrt(0.5 + np.sqrt(0.25 + 1.0 / (x * x)))
    if kind == "rar":
        return 1.0 / (1.0 - np.exp(-np.sqrt(x)))
    raise ValueError(kind)


def qumond_radial(v_n, r_line, a0, kind):
    """Local QUMOND rotation curve."""
    g_n = v_n * v_n / np.maximum(r_line, 1e-12)
    nu = nu_mond(g_n / a0, kind)
    return np.sqrt(np.maximum(nu * v_n * v_n, 0.0))


def qumond_vertical(phi_n, v_n_at_rv, rv, a0, kind):
    """Local QUMOND vertical potential difference (Phi_QUMOND ~ nu * Phi_N)."""
    g_n = v_n_at_rv * v_n_at_rv / np.maximum(rv, 1e-12)
    nu = nu_mond(g_n / a0, kind)
    return nu * phi_n


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    band = read_table(OUT / "fig2c_weighted_hybrid_baryon_band.csv")
    r_line = band["R_kpc"]
    targets, _low, _high = generate_targets(band, r_line)

    rot, vert = parse_tex_tables()
    radial_obs, _ = collect_radial_fit_constraints(rot)
    rr, vv, ss = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    rv = np.array([row["R_kpc"] for row in vert])
    zv = np.array([row["z_kpc"] for row in vert])
    phi_obs = np.array([row["Phi_kms2"] for row in vert])
    sig_phi = np.array([row["sigma_Phi_kms2"] for row in vert])
    sig_z = np.array([row["sigma_z_kpc"] for row in vert])

    # a0 scan grid: 50 points from 0.1 to 5 x A0_standard
    A0_GRID = np.geomspace(0.1 * A0_KMS2_PER_KPC, 5.0 * A0_KMS2_PER_KPC, 50)

    # per-kind results: list of row dicts
    results_by_kind = {k: [] for k in KINDS}

    for draw_id, (_label, _target_v, _u) in enumerate(targets, start=1):
        scenario = f"{draw_id:03d}"
        radial_tbl = read_table(OUT / f"{BUILD_PREFIX}_{scenario}_radial.csv")
        vertical_tbl = read_table(OUT / f"{BUILD_PREFIX}_{scenario}_vertical.csv")

        v_n = radial_tbl["Baryonic_3D"]           # Newtonian rotation curve on r_line
        phi_n = vertical_tbl["Baryonic_3D"]        # Newtonian Phi(R,z)-Phi(R,0) at vert points

        # v_N interpolated at vertical R positions
        v_n_at_rv = np.interp(rv, r_line, v_n)

        def chi2_given_a0(a0, kind):
            vc_line = qumond_radial(v_n, r_line, a0, kind)
            phi = qumond_vertical(phi_n, v_n_at_rv, rv, a0, kind)
            vc = np.interp(rr, r_line, vc_line)
            kz = vertical_force_from_phi(phi, rv, zv)
            sig_eff = np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)
            chi_r = float(np.sum(((vc - vv) / ss) ** 2))
            chi_z = float(np.sum(((phi - phi_obs) / sig_eff) ** 2))
            return chi_r + chi_z, chi_r, chi_z

        for kind in KINDS:
            # k=0 baseline (a0 fixed at standard value)
            chi2_k0, chi_r0, chi_z0 = chi2_given_a0(A0_KMS2_PER_KPC, kind)
            chi2_nu_k0 = chi2_k0 / N_DOF_K0

            # Grid scan
            best_chi2 = float("inf")
            best_a0 = A0_KMS2_PER_KPC
            for a0_trial in A0_GRID:
                val, _, _ = chi2_given_a0(a0_trial, kind)
                if val < best_chi2:
                    best_chi2 = val
                    best_a0 = a0_trial

            # Refine with minimize_scalar around best grid point
            log_a0_lo = math.log(0.05 * A0_KMS2_PER_KPC)
            log_a0_hi = math.log(10.0 * A0_KMS2_PER_KPC)
            res = minimize_scalar(
                lambda log_a: chi2_given_a0(math.exp(log_a), kind)[0],
                bounds=(log_a0_lo, log_a0_hi),
                method="bounded",
                options={"xatol": 1e-8, "maxiter": 500},
            )
            a0_opt = math.exp(float(res.x))
            chi2_opt, chi_r1, chi_z1 = chi2_given_a0(a0_opt, kind)
            chi2_nu_k1 = chi2_opt / N_DOF_K1
            a0_scale = a0_opt / A0_KMS2_PER_KPC

            results_by_kind[kind].append({
                "scenario": scenario,
                "a0_scale": a0_scale,
                "a0_kms2_per_kpc": a0_opt,
                "chi2_radial_k0": chi_r0,
                "chi2_vertical_k0": chi_z0,
                "chi2_total_k0": chi2_k0,
                "chi2_nu_k0": chi2_nu_k0,
                "chi2_radial_k1": chi_r1,
                "chi2_vertical_k1": chi_z1,
                "chi2_total_k1": chi2_opt,
                "chi2_nu_k1": chi2_nu_k1,
                "delta_chi2_nu": chi2_nu_k1 - chi2_nu_k0,
            })

        # One progress line per draw (ASCII only)
        r = {k: results_by_kind[k][-1] for k in KINDS}
        print(
            f"[{draw_id:03d}/{N_DRAWS}]"
            f"  simple:  a0={r['simple']['a0_scale']:.3f}x  chi2nu={r['simple']['chi2_nu_k1']:.3f}"
            f"  standard: a0={r['standard']['a0_scale']:.3f}x  chi2nu={r['standard']['chi2_nu_k1']:.3f}"
            f"  rar:  a0={r['rar']['a0_scale']:.3f}x  chi2nu={r['rar']['chi2_nu_k1']:.3f}",
            flush=True,
        )

    # Write per-kind detail + summary CSVs
    percentiles = [5, 16, 50, 84, 95]
    comparison_rows = []

    for kind in KINDS:
        rows = results_by_kind[kind]
        detail_path = OUT / f"fig2_consolidated_qumond_{kind}_a0_mc100_detail.csv"
        with detail_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        summary_path = OUT / f"fig2_consolidated_qumond_{kind}_a0_mc100_summary.csv"
        with summary_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["quantity", *[f"p{p}" for p in percentiles]])
            for key in ("a0_scale", "chi2_total_k0", "chi2_nu_k0",
                        "chi2_total_k1", "chi2_nu_k1", "delta_chi2_nu"):
                vals = np.array([row[key] for row in rows], dtype=float)
                writer.writerow([key, *[f"{x:.9g}" for x in np.percentile(vals, percentiles)]])

        # Collect median values for comparison table
        nu_k0 = np.array([row["chi2_nu_k0"] for row in rows])
        nu_k1 = np.array([row["chi2_nu_k1"] for row in rows])
        a0_s  = np.array([row["a0_scale"] for row in rows])
        comparison_rows.append({
            "kind": kind,
            "chi2_nu_k0_p50": float(np.percentile(nu_k0, 50)),
            "chi2_nu_k1_p50": float(np.percentile(nu_k1, 50)),
            "delta_chi2_nu_p50": float(np.percentile(nu_k1 - nu_k0, 50)),
            "a0_scale_p16": float(np.percentile(a0_s, 16)),
            "a0_scale_p50": float(np.percentile(a0_s, 50)),
            "a0_scale_p84": float(np.percentile(a0_s, 84)),
        })

    comp_path = OUT / "fig2_consolidated_qumond_a0_mc100_comparison.csv"
    with comp_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(comparison_rows[0]))
        writer.writeheader()
        writer.writerows(comparison_rows)

    # ASCII summary
    print("\n=== QUMOND free-a0 summary (local approx., k=1 vs k=0) ===")
    print(f"  {'kind':<10}  {'chi2nu_k0':>10}  {'chi2nu_k1':>10}  {'delta':>8}  {'a0_scale p50':>12}")
    for row in comparison_rows:
        print(
            f"  {row['kind']:<10}  {row['chi2_nu_k0_p50']:>10.3f}"
            f"  {row['chi2_nu_k1_p50']:>10.3f}"
            f"  {row['delta_chi2_nu_p50']:>8.3f}"
            f"  {row['a0_scale_p50']:>12.3f}x",
        )
    print(f"\nComparison written to: {comp_path}")


if __name__ == "__main__":
    main()

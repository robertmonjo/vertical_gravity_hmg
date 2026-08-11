"""Verify HMG s and chi2_nu for all four baryonic reconstructions.

Each nbar is fitted using its own baryon_band_nbar{N}.csv for the smooth
radial target, and its own mc100_baryonic_*.csv for the Poisson vertical
component.  This produces four internally consistent (s, chi2_nu) pairs.

Output: outputs/verify_s_chi2_all_nbars.csv
Columns: draw_id, s_nbar1, chi2r_nbar1, chi2z_nbar1, chi2nu_nbar1,
         s_nbar2, chi2r_nbar2, chi2z_nbar2, chi2nu_nbar2,
         s_nbar3, chi2r_nbar3, chi2z_nbar3, chi2nu_nbar3,
         s_nbar4, chi2r_nbar4, chi2z_nbar4, chi2nu_nbar4
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vgrav.baryonic import build_mc100_draws
from vgrav.chi2 import N_PRIMARY, vertical_force_from_phi
from vgrav.models import predict_hmg_common_s
from vgrav.observations import radial_fit_arrays, vertical_arrays

CATALOG_PATH = ROOT / "data" / "fig2_observational_catalog.csv"
N_DRAWS = 100
K = 1          # free parameters for HMG scalar-s
DOF = N_PRIMARY - K  # 195


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except (ValueError, TypeError):
        return False


def load_baryonic_wide(nbar: int):
    out_dir = ROOT / "outputs" / f"nbar{nbar}"
    draw_cols = [f"b{i}" for i in range(1, N_DRAWS + 1)]

    with open(out_dir / "mc100_baryonic_radial.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if _is_float(r.get("R_kpc", ""))]
    r_grid = np.array([float(r["R_kpc"]) for r in rows])
    vc_n_mat = np.array([[float(r[c]) for c in draw_cols] for r in rows])

    with open(out_dir / "mc100_baryonic_vertical.csv", newline="") as f:
        vrows = [r for r in csv.DictReader(f) if _is_float(r.get("R_kpc", ""))]
    rv_vert = np.array([float(r["R_kpc"]) for r in vrows])
    phi_n_mat = np.array([[float(r[c]) for c in draw_cols] for r in vrows])

    return r_grid, vc_n_mat, rv_vert, phi_n_mat


def fit_nbar(nbar: int, rr, vv, ss, rv_obs, zv_obs, phi_obs, sig_phi, sig_z):
    band_path = ROOT / "outputs" / f"nbar{nbar}" / f"baryon_band_nbar{nbar}.csv"
    print(f"  nbar{nbar}: band={band_path.name}", flush=True)

    r_line, band_draws = build_mc100_draws(band_path=band_path)
    r_grid, vc_n_mat, rv_vert, phi_n_mat = load_baryonic_wide(nbar)

    results = {}
    for i, (label, target_v, _) in enumerate(band_draws[:N_DRAWS]):
        v2_n_rad = target_v ** 2
        vc_n_col = vc_n_mat[:, i]
        v2_n_vert = np.interp(rv_obs, r_grid, vc_n_col) ** 2
        phi_n = phi_n_mat[:, i]

        vc_out, phi_out, s_fit = predict_hmg_common_s(
            r_line, v2_n_rad, v2_n_vert, phi_n,
            rv_obs, zv_obs,
            rr, vv, ss,
            phi_obs, sig_phi, sig_z,
        )

        vc_at = np.interp(rr, r_line, vc_out)
        chi_r = float(np.sum(((vc_at - vv) / ss) ** 2))

        kz = vertical_force_from_phi(phi_out, rv_obs, zv_obs)
        sig_eff = np.sqrt(sig_phi ** 2 + (kz * sig_z) ** 2)
        chi_z = float(np.sum(((phi_out - phi_obs) / sig_eff) ** 2))

        chi2_nu = (chi_r + chi_z) / DOF
        results[i + 1] = {"s": s_fit, "chi2r": chi_r, "chi2z": chi_z, "chi2nu": chi2_nu}

        if (i + 1) % 25 == 0:
            print(f"    [{nbar}] draw {i+1}/{N_DRAWS}: s={s_fit:.4f}  chi2nu={chi2_nu:.4f}", flush=True)

    return results


def pct(vals, p):
    return float(np.percentile(vals, p))


def summary(res, key):
    v = np.array([res[i][key] for i in range(1, N_DRAWS + 1)])
    return pct(v, 16), pct(v, 50), pct(v, 84)


def main():
    out_csv = ROOT / "outputs" / "verify_s_chi2_all_nbars.csv"

    rr, vv, ss = radial_fit_arrays(chi2_catalog_path=CATALOG_PATH)
    rv_obs, zv_obs, phi_obs, sig_phi, sig_z = vertical_arrays()
    print(f"Radial obs: {len(rr)}  |  Vertical obs: {len(rv_obs)}", flush=True)
    print(f"N_PRIMARY={N_PRIMARY}, k={K}, DOF={DOF}", flush=True)

    all_res = {}
    for nbar in [1, 2, 3, 4]:
        all_res[nbar] = fit_nbar(nbar, rr, vv, ss, rv_obs, zv_obs, phi_obs, sig_phi, sig_z)

    fieldnames = ["draw_id"]
    for n in [1, 2, 3, 4]:
        for col in ["s", "chi2r", "chi2z", "chi2nu"]:
            fieldnames.append(f"{col}_nbar{n}")

    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(1, N_DRAWS + 1):
            row = {"draw_id": i}
            for n in [1, 2, 3, 4]:
                r = all_res[n][i]
                row[f"s_nbar{n}"] = f"{r['s']:.6f}"
                row[f"chi2r_nbar{n}"] = f"{r['chi2r']:.4f}"
                row[f"chi2z_nbar{n}"] = f"{r['chi2z']:.4f}"
                row[f"chi2nu_nbar{n}"] = f"{r['chi2nu']:.6f}"
            writer.writerow(row)

    print(f"\nEscrit: {out_csv}", flush=True)

    print("\n=== Resum (p16 / p50 / p84) ===")
    print(f"{'nbar':<8} {'s':>22} {'chi2_r':>22} {'chi2_z':>22} {'chi2_nu':>22}")
    for n in [1, 2, 3, 4]:
        sp = summary(all_res[n], "s")
        rp = summary(all_res[n], "chi2r")
        zp = summary(all_res[n], "chi2z")
        np_ = summary(all_res[n], "chi2nu")
        def fmt(t): return f"{t[1]:.3f} (+{t[2]-t[1]:.3f}/-{t[1]-t[0]:.3f})"
        print(f"nbar{n:<4} s={fmt(sp)}  chi2r={fmt(rp)}  chi2z={fmt(zp)}  chi2nu={fmt(np_)}")


if __name__ == "__main__":
    main()

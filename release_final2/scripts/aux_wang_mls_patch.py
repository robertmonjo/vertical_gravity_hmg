"""Patch qumond_mls (kind='rar') results for all 4 families.
Reads existing wang78_all_models_scenD.csv, replaces NaN rows for qumond_mls,
then saves updated CSV.
"""
from __future__ import annotations
import csv, sys, warnings
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

warnings.filterwarnings("ignore", category=RuntimeWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav.observations import load_observations, vertical_arrays
from vgrav.baryonic import build_mc100_draws, stellar_density, gas_density
from vgrav._constants import R_SUN
from vgrav.models import predict_mond_proxy
from vgrav.chi2 import chi2_radial, chi2_vertical

DRAW_IDX    = 49
DISC_BOUNDS = (0.70, 1.30)
DATA_DIR    = ROOT / "data"
OUT_DIR     = ROOT / "outputs"
CONFIGS     = ["mcgaugh_imig", "lian_wang", "de_salas", "mcmillan"]
CONFIG_BAND = {
    "mcgaugh_imig": "baryon_band_mcgaugh_imig.csv",
    "lian_wang":    "baryon_band_lian_wang.csv",
    "de_salas":     "baryon_band_de_salas.csv",
    "mcmillan":     "baryon_band_mcmillan.csv",
}


def disc_fractions(r_arr):
    R  = np.asarray(r_arr, dtype=float); z0 = np.zeros_like(R)
    hz_thin  = 0.39 * np.exp(0.027 * (R - R_SUN))
    hz_thick = 0.85 * np.exp(0.057 * (R - R_SUN))
    st  = stellar_density(R, z0, thin=True)  * 2.0 * hz_thin
    sk  = stellar_density(R, z0, thin=False) * 2.0 * hz_thick
    shi = gas_density(R, z0, hi=True)  * 4.0 * 0.085
    sh2 = gas_density(R, z0, hi=False) * 4.0 * 0.045
    tot = np.maximum(st + sk + shi + sh2, 1e-30)
    return st / tot, sk / tot


def _sc(fT, fK, zt, zk):
    return zt * fT + zk * fK + (1.0 - fT - fK)


def _multistart(obj, starts, bounds):
    best = None
    for x0 in starts:
        try:
            r = minimize(obj, x0, method="L-BFGS-B", bounds=bounds,
                         options={"maxiter": 800, "ftol": 1e-12})
            if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
                best = r
        except Exception:
            pass
    return best


def load_wang_radial():
    rr, vv, ss = [], [], []
    with open(DATA_DIR / "wang2026_rotation_curve.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rr.append(float(row["R_kpc"])); vv.append(float(row["vc_kms"])); ss.append(float(row["sigma_total_kms"]))
    return np.array(rr), np.array(vv), np.array(ss)


def fit_qumond_rar(r_grid, vc_n_b50, phi_n, rv, zv, rr, vv, ss,
                   phi_obs, sig_phi, sig_z):
    fT_g, fK_g = disc_fractions(r_grid)
    fT_v, fK_v = disc_fractions(rv)

    def _sc_rad(zt, zk): return _sc(fT_g, fK_g, zt, zk)
    def _sc_vert(zt, zk): return _sc(fT_v, fK_v, zt, zk)

    def obj(p):
        zt, zk = float(p[0]), float(p[1])
        vc_sc  = np.sqrt(np.maximum(_sc_rad(zt, zk),  0.0)) * vc_n_b50
        phi_sc = _sc_vert(zt, zk) * phi_n
        try:
            vc_m, phi_m = predict_mond_proxy(r_grid, vc_sc, phi_sc, rv, "rar")
            c  = chi2_radial(vc_m, r_grid, rr, vv, ss)
            c += chi2_vertical(phi_m, rv, zv, rv, zv, phi_obs, sig_phi, sig_z)
            return float(c) if np.isfinite(c) else 1e10
        except Exception:
            return 1e10

    starts = [[1.0,1.0],[0.9,1.0],[1.0,0.9],[1.1,1.0],[1.0,1.1],
              [0.8,1.2],[1.2,0.8],[0.7,1.0],[1.0,0.7],[0.9,0.9]]
    best = _multistart(obj, starts, [DISC_BOUNDS, DISC_BOUNDS])
    if best is None:
        return float("nan"), float("nan"), float("nan")
    zt = float(np.clip(best.x[0], *DISC_BOUNDS))
    zk = float(np.clip(best.x[1], *DISC_BOUNDS))
    return best.fun, zt, zk


def main():
    rr_w, vv_w, ss_w = load_wang_radial()
    _, vert = load_observations()
    rv, zv, phi_obs, sig_phi, sig_z = vertical_arrays(vert=vert)
    N = len(rr_w) + len(rv)

    patch = {}
    for config in CONFIGS:
        print(f"[{config}] qumond_mls (rar)...", end="  ", flush=True)
        rows_r = list(csv.reader(open(OUT_DIR / config / "mc100_baryonic_radial.csv")))
        hdr  = rows_r[0]; dc = [i for i,h in enumerate(hdr) if h.startswith("b")]; rc = hdr.index("R_kpc")
        r_grid    = np.array([float(r[rc]) for r in rows_r[1:-1]])
        vc_n_b50  = np.array([float(r[dc[DRAW_IDX]]) for r in rows_r[1:-1]])

        rows_v = list(csv.reader(open(OUT_DIR / config / "mc100_baryonic_vertical.csv")))
        dc2  = [i for i,h in enumerate(rows_v[0]) if h.startswith("b")]
        phi_n = np.array([float(r[dc2[DRAW_IDX]]) for r in rows_v[1:-1]])

        chi2, zt, zk = fit_qumond_rar(r_grid, vc_n_b50, phi_n, rv, zv,
                                       rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z)
        dof  = N - 2
        nu   = chi2 / dof if np.isfinite(chi2) else float("nan")
        print(f"chi2_nu={nu:.4f}  zt={zt:.4f}  zk={zk:.4f}")
        patch[config] = {"chi2": f"{chi2:.4f}", "chi2_nu": f"{nu:.4f}",
                          "zt": f"{zt:.4f}", "zk": f"{zk:.4f}", "dof": str(dof)}

    # Read existing CSV and patch qumond_mls rows
    csv_path = OUT_DIR / "wang78_all_models_scenD.csv"
    if not csv_path.exists():
        print("ERROR: wang78_all_models_scenD.csv not found — run full script first")
        return
    rows = list(csv.DictReader(open(csv_path)))
    for row in rows:
        if row["model"] == "qumond_mls" and row["config"] in patch:
            p = patch[row["config"]]
            row["chi2"] = p["chi2"]; row["chi2_nu"] = p["chi2_nu"]
            row["zt"]   = p["zt"];   row["zk"]      = p["zk"]
            row["dof"]  = p["dof"];  row["n_D"]     = "2"

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print(f"\nPatched {csv_path}")

    # Quick summary
    print("\nqumond_mls (rar) results:")
    for config, p in patch.items():
        print(f"  {config:<16} chi2_nu={p['chi2_nu']}")


if __name__ == "__main__":
    main()

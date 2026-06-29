"""Wang 78-pt scenario D (zt+zk free) + comparison with 196-pt scenario D.

Reads:
  outputs/wang_single_zeta_results.csv   (scenarios A and B, already computed)
  outputs/196pts_all_scenarios_results.csv (all scenarios, already computed)

Computes fresh:
  scenario D (zt+zk free) for Wang 78-pt, all 4 families × HMG + CDM

Output: comparison table D(78-pt) vs D(196-pt)
"""
from __future__ import annotations

import csv
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav.observations import load_observations, vertical_arrays
from vgrav.baryonic import build_mc100_draws, stellar_density, gas_density
from vgrav._constants import R_SUN
from vgrav.models import (
    predict_hmg_common_s, _cdm_score,
    einasto_density_from_local, einasto_mass,
)
from vgrav.chi2 import chi2_radial, chi2_vertical

DRAW_IDX    = 49
CONFIGS     = ["mcgaugh_imig", "lian_wang", "de_salas", "mcmillan"]
CONFIG_BAND = {
    "mcgaugh_imig": "baryon_band_mcgaugh_imig.csv",
    "lian_wang":    "baryon_band_lian_wang.csv",
    "de_salas":     "baryon_band_de_salas.csv",
    "mcmillan":     "baryon_band_mcmillan.csv",
}
DISC_BOUNDS = (0.70, 1.30)
DATA_DIR    = ROOT / "data"
OUT_DIR     = ROOT / "outputs"


# ── Disc fractions ────────────────────────────────────────────────────────────

def disc_fractions(r_arr):
    R  = np.asarray(r_arr, dtype=float)
    z0 = np.zeros_like(R)
    hz_thin  = 0.39 * np.exp(0.027 * (R - R_SUN))
    hz_thick = 0.85 * np.exp(0.057 * (R - R_SUN))
    sig_thin  = stellar_density(R, z0, thin=True)  * 2.0 * hz_thin
    sig_thick = stellar_density(R, z0, thin=False) * 2.0 * hz_thick
    sig_hi = gas_density(R, z0, hi=True)  * 4.0 * 0.085
    sig_h2 = gas_density(R, z0, hi=False) * 4.0 * 0.045
    sig_tot = np.maximum(sig_thin + sig_thick + sig_hi + sig_h2, 1e-30)
    return sig_thin / sig_tot, sig_thick / sig_tot


def _sc(fT, fK, zt, zk):
    return zt * fT + zk * fK + (1.0 - fT - fK)


def _safe(v):
    return float(v) if np.isfinite(v) else 1e10


def _multistart(obj, starts, bounds):
    best = None
    for x0 in starts:
        try:
            r = minimize(obj, x0, method="L-BFGS-B", bounds=bounds,
                         options={"maxiter": 600, "ftol": 1e-12})
            if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
                best = r
        except Exception:
            pass
    return best


# ── Data loading ──────────────────────────────────────────────────────────────

def load_wang_radial():
    p = DATA_DIR / "wang2026_rotation_curve.csv"
    rr, vv, ss = [], [], []
    with open(p, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rr.append(float(row["R_kpc"]))
            vv.append(float(row["vc_kms"]))
            ss.append(float(row["sigma_total_kms"]))
    return np.array(rr), np.array(vv), np.array(ss)


def load_family_basis(config: str):
    band_path = DATA_DIR / CONFIG_BAND[config]
    r_line, band_draws = build_mc100_draws(band_path=band_path)
    _, vc_tgt, _ = band_draws[DRAW_IDX]

    vert_path = OUT_DIR / config / "mc100_baryonic_vertical.csv"
    with open(vert_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    hdr = rows[0]
    draw_cols = [i for i, h in enumerate(hdr) if h.startswith("b")]
    phi_n = np.array([float(r[draw_cols[DRAW_IDX]]) for r in rows[1:-1]])

    rad_path = OUT_DIR / config / "mc100_baryonic_radial.csv"
    with open(rad_path, newline="", encoding="utf-8") as fh:
        rows_r = list(csv.reader(fh))
    hdr_r = rows_r[0]
    draw_cols_r = [i for i, h in enumerate(hdr_r) if h.startswith("b")]
    r_col = hdr_r.index("R_kpc")
    data_r = rows_r[1:-1]
    r_grid_mc = np.array([float(r[r_col]) for r in data_r])
    vc_n_b50  = np.array([float(r[draw_cols_r[DRAW_IDX]]) for r in data_r])

    return r_line, vc_tgt, phi_n, r_grid_mc, vc_n_b50


# ── HMG scenario D ────────────────────────────────────────────────────────────

def fit_hmg_scenD(r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                  rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z):
    fT_line, fK_line = disc_fractions(r_line)
    fT_rv,   fK_rv   = disc_fractions(rv)
    vc_n_at_rv = np.interp(rv, r_grid_mc, vc_n_b50)

    def _call(zt, zk):
        sc_r = _sc(fT_line, fK_line, zt, zk)
        sc_v = _sc(fT_rv,   fK_rv,   zt, zk)
        vc_m, phi_m, s = predict_hmg_common_s(
            r_line, sc_r * vc_tgt**2, sc_v * vc_n_at_rv**2, sc_v * phi_n,
            rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
        )
        cr = chi2_radial(vc_m, r_line, rr, vv, ss)
        cz = chi2_vertical(phi_m, rv, zv, rv, zv, phi_obs, sig_phi, sig_z)
        return cr + cz, s

    def obj(p):
        try:
            return _safe(_call(float(p[0]), float(p[1]))[0])
        except Exception:
            return 1e10

    starts = [
        [1.0, 1.0], [0.9, 1.0], [1.0, 0.9], [1.1, 1.0], [1.0, 1.1],
        [0.8, 1.2], [1.2, 0.8], [0.9, 0.9], [1.1, 1.1], [0.85, 1.15],
        [1.15, 0.85], [0.7, 1.3], [1.3, 0.7], [1.0, 1.3], [1.3, 1.0],
    ]
    best = _multistart(obj, starts, [DISC_BOUNDS, DISC_BOUNDS])
    if best is None:
        return float("nan"), float("nan"), float("nan")
    zt = float(np.clip(best.x[0], *DISC_BOUNDS))
    zk = float(np.clip(best.x[1], *DISC_BOUNDS))
    chi2, _ = _call(zt, zk)
    return chi2, zt, zk


# ── CDM scenario D ────────────────────────────────────────────────────────────

def fit_cdm_scenD(r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                  rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z):
    fT_grid, fK_grid = disc_fractions(r_grid_mc)
    fT_rv,   fK_rv   = disc_fractions(rv)

    def _vc_n(zt, zk):
        return np.sqrt(np.maximum(_sc(fT_grid, fK_grid, zt, zk), 0.0)) * vc_n_b50

    def _phi(zt, zk):
        return _sc(fT_rv, fK_rv, zt, zk) * phi_n

    def _obj3(p, zt, zk):
        lr, ls, al = p
        try:
            rho_s, rs, al_ = einasto_density_from_local(lr, ls, al)
            if not (np.isfinite(rho_s) and 0 < rho_s < 1e20):
                return 1e10
            chi2, _, _ = _cdm_score(
                r_grid_mc, _vc_n(zt, zk), _phi(zt, zk),
                rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                lambda r: einasto_mass(r, rho_s, rs, al_),
            )
            return _safe(chi2)
        except Exception:
            return 1e10

    # Pre-warm θ at (1,1)
    starts3 = [[-0.27, 0.99, 0.97], [-0.14, 0.92, 2.0],
                [-0.30, 1.20, 1.5],  [-0.06, 0.94, 2.0], [-0.50, 1.50, 0.8]]
    bounds3 = [(-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)]
    best3 = _multistart(lambda p: _obj3(p, 1.0, 1.0), starts3, bounds3)
    lr0, ls0, al0 = (best3.x if best3 is not None else np.array([-0.27, 0.99, 0.97]))

    def obj5(p):
        return _obj3([p[2], p[3], p[4]], float(p[0]), float(p[1]))

    bounds5 = [DISC_BOUNDS, DISC_BOUNDS, (-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)]
    starts5 = [
        [1.0, 1.0, lr0, ls0, al0], [0.9, 1.0, lr0, ls0, al0],
        [1.0, 0.9, lr0, ls0, al0], [1.1, 1.0, lr0, ls0, al0],
        [1.0, 1.1, lr0, ls0, al0], [0.9, 0.9, lr0, ls0, al0],
        [1.1, 1.1, lr0, ls0, al0], [0.8, 1.2, lr0, ls0, al0],
        [1.2, 0.8, lr0, ls0, al0], [0.7, 1.3, lr0, ls0, al0],
        [1.3, 0.7, lr0, ls0, al0], [1.0, 0.7, lr0, ls0, al0],
        [1.0, 1.3, lr0, ls0, al0], [1.0, 1.0, -0.14, 0.92, 2.0],
    ]
    res5 = _multistart(obj5, starts5, bounds5)
    if res5 is None:
        return float("nan"), float("nan"), float("nan")
    zt = float(np.clip(res5.x[0], *DISC_BOUNDS))
    zk = float(np.clip(res5.x[1], *DISC_BOUNDS))
    chi2 = _obj3(res5.x[2:], zt, zk)
    return chi2, zt, zk


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    rr_w, vv_w, ss_w = load_wang_radial()
    _rot, vert = load_observations()
    rv, zv, phi_obs, sig_phi, sig_z = vertical_arrays(vert=vert)

    n_wang = len(rr_w) + len(rv)
    k_D = {"HMG": 3, "CDM_Einasto": 5}

    print(f"Wang 78-pt scenario D (zt+zk free)  — {len(rr_w)} radial + {len(rv)} vertical = {n_wang} pts")
    print(f"DISC_BOUNDS = {DISC_BOUNDS}\n")

    # Read 78-pt A and B from existing CSV
    csv_ab = OUT_DIR / "wang_single_zeta_results.csv"
    res_ab = {}
    with open(csv_ab, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            res_ab[(row["config"], row["model"], row["scenario"])] = float(row["chi2_nu"])

    # Read 196-pt D from existing CSV
    csv_196 = OUT_DIR / "196pts_all_scenarios_results.csv"
    res196 = {}
    with open(csv_196, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = (row["config"], row["model"], row["scenario"])
            res196[key] = {"chi2_nu": float(row["chi2_nu"]),
                           "zt": float(row["zt"]), "zk": float(row["zk"])}

    # Compute scenario D for Wang 78-pt
    rows_D = []
    for config in CONFIGS:
        print(f"[{config}]", flush=True)
        r_line, vc_tgt, phi_n, r_grid_mc, vc_n_b50 = load_family_basis(config)

        for model in ["HMG", "CDM_Einasto"]:
            k = k_D[model]
            dof = n_wang - k
            print(f"  {model} D ...", end="  ", flush=True)
            if model == "HMG":
                chi2, zt, zk = fit_hmg_scenD(
                    r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                    rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z)
            else:
                chi2, zt, zk = fit_cdm_scenD(
                    r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                    rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z)
            nu = chi2 / dof
            print(f"chi2_nu={nu:.4f}  zt={zt:.4f}  zk={zk:.4f}")
            rows_D.append({"config": config, "model": model,
                            "chi2_nu_D": nu, "zt": zt, "zk": zk})

    # ── Comparison table ──────────────────────────────────────────────────────
    print("\n\n" + "=" * 116)
    print("SCENARIO D (zt+zk free): Wang 78-pt  vs  196-pt")
    print("(Also showing A and B for Wang 78-pt context)")
    print("=" * 116)
    print(f"{'Family':<18}  {'--- HMG ---':^57}   {'--- CDM_Einasto ---':^57}")
    hdr2 = f"{'':18}  {'B(zeta=1)':>9} {'A(zf)':>7} {'D 78pt':>8} {'zt':>6} {'zk':>6}  D 196pt  zt  zk"
    print(hdr2)
    print("-" * 116)

    for config in CONFIGS:
        row = f"  {config:<16}"
        for model in ["HMG", "CDM_Einasto"]:
            nu_B  = res_ab.get((config, model, "zeta=1"),   float("nan"))
            nu_A  = res_ab.get((config, model, "zeta_free"), float("nan"))
            d_row = next((r for r in rows_D if r["config"]==config and r["model"]==model), None)
            nu_D78 = d_row["chi2_nu_D"] if d_row else float("nan")
            zt_78  = d_row["zt"] if d_row else float("nan")
            zk_78  = d_row["zk"] if d_row else float("nan")
            r196   = res196.get((config, model, "ztzk_free"), {})
            nu_D196= r196.get("chi2_nu", float("nan"))
            zt_196 = r196.get("zt", float("nan"))
            zk_196 = r196.get("zk", float("nan"))
            row += (f"  {nu_B:9.4f} {nu_A:7.4f} {nu_D78:8.4f} {zt_78:6.3f} {zk_78:6.3f}"
                    f"  {nu_D196:7.4f} {zt_196:5.3f} {zk_196:5.3f}")
        print(row)
    print("=" * 116)

    # ── Best model per dataset ────────────────────────────────────────────────
    print("\nBest model in scenario D per family:")
    print(f"  {'Family':<18}  {'Wang 78-pt':^22}  {'196-pt':^22}")
    print(f"  {'':18}  {'HMG χ²ν':>10} {'CDM χ²ν':>10}  {'HMG χ²ν':>10} {'CDM χ²ν':>10}")
    print("  " + "-" * 66)
    for config in CONFIGS:
        hmg_w = next((r["chi2_nu_D"] for r in rows_D
                      if r["config"]==config and r["model"]=="HMG"), float("nan"))
        cdm_w = next((r["chi2_nu_D"] for r in rows_D
                      if r["config"]==config and r["model"]=="CDM_Einasto"), float("nan"))
        hmg_196 = res196.get((config, "HMG", "ztzk_free"), {}).get("chi2_nu", float("nan"))
        cdm_196 = res196.get((config, "CDM_Einasto", "ztzk_free"), {}).get("chi2_nu", float("nan"))
        # Mark best with *
        w_h = f"{hmg_w:.4f}*" if hmg_w < cdm_w else f"{hmg_w:.4f} "
        w_c = f"{cdm_w:.4f}*" if cdm_w <= hmg_w else f"{cdm_w:.4f} "
        h6  = f"{hmg_196:.4f}*" if hmg_196 < cdm_196 else f"{hmg_196:.4f} "
        c6  = f"{cdm_196:.4f}*" if cdm_196 <= hmg_196 else f"{cdm_196:.4f} "
        print(f"  {config:<18}  {w_h:>10} {w_c:>10}  {h6:>10} {c6:>10}")

    # ── Save Wang D results ───────────────────────────────────────────────────
    out_csv = OUT_DIR / "wang78_scenD_results.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["config", "model", "chi2_nu_D", "zt", "zk"])
        w.writeheader()
        w.writerows(rows_D)
    print(f"\nSaved -> {out_csv}")


if __name__ == "__main__":
    main()

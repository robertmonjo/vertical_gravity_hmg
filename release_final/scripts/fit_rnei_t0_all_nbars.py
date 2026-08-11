"""fit_rnei_t0_all_nbars.py — HMG r_nei and T₀ exploration, BC approach, nbar 1–4.

BC convention (same as Table 3 / step2_bc.py):
  - Radial HMG term: band draw v_N[j](R) from baryon_band_nbar{N}.csv
  - Vertical phi_N:  Poisson from outputs/nbar{N}/mc100_baryonic_vertical.csv
  - Vertical vc_N:   Poisson from outputs/nbar{N}/mc100_baryonic_radial.csv (for g_r_N)

Five models (k = number of free parameters):
  scalar-s   k=1  s free; r_nei→∞; T₀ = T0_REF (13.8 Gyr)
  E2D-1p     k=1  s free; r_nei = r_eq(M_bar) fixed; T₀ = T0_REF
  2p-rnei    k=2  s + r_nei free; T₀ = T0_REF
  2p-T0      k=2  s + T₀ free; r_nei→∞
  3p         k=3  s + r_nei + T₀ free

Results: p16/p50/p84 over the 100 MC draws, printed and saved as CSV.

Usage (on Granizo):
  cd /tank/home_hielo/robert/overleaf/vertical-gravity-hmg/release_final
  python scripts/fit_rnei_t0_all_nbars.py [--nbar 1] [--ndraws 100] [--approx]
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.optimize import minimize, minimize_scalar

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vgrav._constants import C_KMS, T0_KPC_PER_KMS, YR_S, KPC_KM
from vgrav.models import hmg_angular_q_from_x, integrate_delta_force
from vgrav.chi2 import vertical_force_from_phi
from vgrav.observations import radial_fit_arrays, vertical_arrays
from vgrav.baryonic import build_mc100_draws

# ── Physical constants ────────────────────────────────────────────────────────
T0_REF = T0_KPC_PER_KMS               # reference T₀ in kpc/(km/s) ≈ 14.11
GYR_TO_KPC_PER_KMS = 1e9 * YR_S / KPC_KM   # 1 Gyr → kpc/(km/s)
T0_MIN_KPC = 10.0 * GYR_TO_KPC_PER_KMS      # ≈ 9.77 (lower bound ~10 Gyr)
T0_MAX_KPC = 20.0 * GYR_TO_KPC_PER_KMS      # ≈ 19.54 (upper bound ~20 Gyr)

BAND_FILES = {
    1: ROOT / "data" / "baryon_band.csv",
    2: ROOT / "data" / "baryon_band_nbar2.csv",
    3: ROOT / "data" / "baryon_band_nbar3.csv",
    4: ROOT / "data" / "baryon_band_nbar4.csv",
}

# Starting points for the optimiser
S_STARTS = [math.log(s) for s in (0.2, 0.4, 0.8, 1.5, 2.5, 4.0)]
RN_STARTS = [math.log(r) for r in (5.0, 15.0, 30.0, 100.0, 1000.0, 1e5)]
T0_STARTS = [math.log(t) for t in (T0_REF * 0.85, T0_REF, T0_REF * 1.10)]

N_MODELS = {"scalar-s": 1, "E2D-1p": 1, "2p-rnei": 2, "2p-T0": 2, "3p": 3}


# ── Baryonic loader ───────────────────────────────────────────────────────────

def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def load_nbar_baryonic(nbar: int) -> tuple:
    """Load Poisson mc100 radial and vertical outputs for the given nbar.

    Returns (r_grid, vc_n_mat, phi_n_mat) where matrices are (n_r, 100).
    """
    out_dir = ROOT / "outputs" / f"nbar{nbar}"
    draw_cols = [f"b{i}" for i in range(1, 101)]

    with open(out_dir / "mc100_baryonic_radial.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if _is_float(r.get("R_kpc", ""))]
    r_grid = np.array([float(r["R_kpc"]) for r in rows])
    vc_n_mat = np.array([[float(r[c]) for c in draw_cols] for r in rows])

    with open(out_dir / "mc100_baryonic_vertical.csv", newline="") as f:
        vrows = [r for r in csv.DictReader(f) if _is_float(r.get("R_kpc", ""))]
    phi_n_mat = np.array([[float(r[c]) for c in draw_cols] for r in vrows])

    return r_grid, vc_n_mat, phi_n_mat


# ── r_eq from M_bar at last radial data point ─────────────────────────────────

def compute_r_eq(r_band: np.ndarray, v_band: np.ndarray, rr: np.ndarray,
                 t0_kpc: float) -> float:
    """r_eq = (G·M_bar·t₀²)^(1/3) using M_bar at R_max of the radial catalog.

    v_bar(R) = v_N(R) from band center → M_bar(R) = v_bar²·R/G [Msun].
    """
    from vgrav._constants import G
    r_max = float(rr.max())
    v_max = float(np.interp(r_max, r_band, v_band))
    m_bar = v_max ** 2 * r_max / G          # Msun
    r_eq_3 = G * m_bar * (t0_kpc ** 2)      # kpc^3  (G in kpc (km/s)^2 Msun^-1)
    return float(r_eq_3 ** (1.0 / 3.0))


# ── Core HMG prediction (radial + vertical) ───────────────────────────────────

def _u2(v2n: np.ndarray, r: np.ndarray, t0_kpc: float) -> np.ndarray:
    """u²(r) = 2·v²_N(r) / (r/T₀)²."""
    vH = np.asarray(r, float) / t0_kpc
    return 2.0 * np.asarray(v2n, float) / np.maximum(vH ** 2, 1e-30)


def _predict_radial(v2_n: np.ndarray, r_grid: np.ndarray,
                    inv_s3: float, t0_kpc: float,
                    r_nei: Optional[float] = None,
                    r_nei_ref: Optional[tuple] = None) -> np.ndarray:
    v2_n = np.asarray(v2_n, float); r_grid = np.asarray(r_grid, float)
    g_n = np.maximum(v2_n / np.maximum(r_grid, 1e-12), 1e-12)
    u2 = _u2(v2_n, r_grid, t0_kpc)
    if r_nei is not None and r_nei_ref is not None:
        rg, v2g = r_nei_ref
        u2_rnei = float(_u2(np.atleast_1d(np.interp(r_nei, rg, v2g)),
                            np.atleast_1d(r_nei), t0_kpc)[0])
        u2_clip = np.where(r_grid <= r_nei, u2, u2_rnei)
    else:
        u2_clip = u2
    eps2 = inv_s3 * u2_clip + 1.0 / 6.0
    eps = np.sqrt(np.maximum(eps2, 1e-12))
    x = np.sqrt(np.maximum(u2, 1e-12)) / eps
    q = hmg_angular_q_from_x(x)
    extra = 2.0 * C_KMS / t0_kpc * q
    factor = np.sqrt(np.maximum(1.0 + extra / g_n, 0.0))
    return np.sqrt(np.maximum(factor * v2_n, 0.0))


def _predict_vertical(rv: np.ndarray, zv: np.ndarray,
                      v2_n_vert: np.ndarray, phi_n: np.ndarray,
                      inv_s3: float, t0_kpc: float,
                      r_grid: np.ndarray, v2_n_rad: np.ndarray,
                      r_nei: Optional[float] = None) -> np.ndarray:
    rv = np.asarray(rv, float); zv = np.asarray(zv, float)
    r_sp = np.sqrt(rv ** 2 + zv ** 2)
    k_z_n = vertical_force_from_phi(phi_n, rv, zv)
    g_r_n = np.maximum(v2_n_vert / np.maximum(rv, 1e-9), 1e-12)
    g_n = np.sqrt(g_r_n ** 2 + k_z_n ** 2)
    v2_sp = np.maximum(r_sp * g_n, 1e-12)
    u2_sp = _u2(v2_sp, r_sp, t0_kpc)
    if r_nei is not None:
        u2_rnei = float(_u2(np.atleast_1d(np.interp(r_nei, r_grid, v2_n_rad)),
                            np.atleast_1d(r_nei), t0_kpc)[0])
        u2_clip = np.where(r_sp <= r_nei, u2_sp, u2_rnei)
    else:
        u2_clip = u2_sp
    eps2 = inv_s3 * u2_clip + 1.0 / 6.0
    eps_z = np.sqrt(np.maximum(eps2, 1e-12))
    x_z = np.sqrt(np.maximum(u2_sp, 1e-12)) / eps_z
    q_z = hmg_angular_q_from_x(x_z)
    extra_sp = C_KMS / t0_kpc * q_z
    delta_k = extra_sp * zv / np.maximum(r_sp, 1e-12)
    return phi_n + integrate_delta_force(delta_k, rv, zv)


def _score(v2_n_rad, r_line, v2_n_vert, phi_n_col,
           rv_obs, zv_obs, rr, vv, ss, phi_obs, sig_phi, sig_z,
           inv_s3, t0_kpc, r_nei=None):
    vc = _predict_radial(v2_n_rad, r_line, inv_s3, t0_kpc, r_nei,
                         r_nei_ref=(r_line, v2_n_rad) if r_nei else None)
    phi = _predict_vertical(rv_obs, zv_obs, v2_n_vert, phi_n_col,
                            inv_s3, t0_kpc, r_line, v2_n_rad, r_nei)
    vc_at = np.interp(rr, r_line, vc)
    kz = vertical_force_from_phi(phi, rv_obs, zv_obs)
    sig_eff = np.sqrt(sig_phi ** 2 + (kz * sig_z) ** 2)
    chi_r = float(np.sum(((vc_at - vv) / ss) ** 2))
    chi_z = float(np.sum(((phi - phi_obs) / sig_eff) ** 2))
    return chi_r + chi_z


# ── Per-draw fit: all 5 models ────────────────────────────────────────────────

def fit_draw(r_line, v2_n_rad, v2_n_vert, phi_n_col,
             rv_obs, zv_obs, rr, vv, ss, phi_obs, sig_phi, sig_z,
             r_eq: float):
    """Fit all 5 models to one draw. Returns dict of raw chi² values + params."""
    base = dict(r_line=r_line, v2_n_rad=v2_n_rad, v2_n_vert=v2_n_vert,
                phi_n_col=phi_n_col, rv_obs=rv_obs, zv_obs=zv_obs,
                rr=rr, vv=vv, ss=ss, phi_obs=phi_obs, sig_phi=sig_phi, sig_z=sig_z)

    def sc(inv_s3, t0, r_nei=None):
        return _score(v2_n_rad, r_line, v2_n_vert, phi_n_col,
                      rv_obs, zv_obs, rr, vv, ss, phi_obs, sig_phi, sig_z,
                      inv_s3, t0, r_nei)

    def best_nelder(f_params, x0_list, bounds=None):
        best = None
        for x0 in x0_list:
            try:
                kw = {"method": "Nelder-Mead",
                      "options": {"xatol": 1e-6, "fatol": 1e-6, "maxiter": 5000}}
                res = minimize(f_params, x0, **kw)
                if best is None or res.fun < best.fun:
                    best = res
            except Exception:
                pass
        return best

    # 1. scalar-s (k=1, r_nei→∞, T₀=T0_REF)
    res_s = minimize_scalar(
        lambda ls: sc(math.exp(-3 * float(ls)), T0_REF),
        bounds=(math.log(0.1), math.log(300.0)), method="bounded")
    s_sc = math.exp(float(res_s.x)); chi2_sc = res_s.fun

    # 2. E2D-1p (k=1, r_nei=r_eq fixed, T₀=T0_REF)
    res_e1 = minimize_scalar(
        lambda ls: sc(math.exp(-3 * float(ls)), T0_REF, r_eq),
        bounds=(math.log(0.1), math.log(300.0)), method="bounded")
    s_e1 = math.exp(float(res_e1.x)); chi2_e1 = res_e1.fun

    # 3. 2p-rnei (k=2, s+r_nei free, T₀=T0_REF)
    x0_2rnei = [[ls, lrn] for ls in S_STARTS for lrn in RN_STARTS]
    res_2rn = best_nelder(
        lambda p: sc(math.exp(-3 * p[0]), T0_REF, math.exp(p[1])),
        x0_2rnei)
    s_2rn = math.exp(float(res_2rn.x[0]))
    r_2rn = math.exp(float(res_2rn.x[1])); chi2_2rn = res_2rn.fun

    # 4. 2p-T0 (k=2, s+T₀ free, r_nei→∞)
    x0_2t0 = [[ls, lt] for ls in S_STARTS for lt in T0_STARTS]
    res_2t0 = best_nelder(
        lambda p: sc(math.exp(-3 * p[0]), math.exp(p[1])),
        x0_2t0)
    s_2t0 = math.exp(float(res_2t0.x[0]))
    t0_2t0 = math.exp(float(res_2t0.x[1])); chi2_2t0 = res_2t0.fun

    # 5. 3p (k=3, s+r_nei+T₀ free)
    x0_3p = [[ls, lrn, lt] for ls in S_STARTS[::2]
                             for lrn in RN_STARTS[::2]
                             for lt in T0_STARTS]
    res_3p = best_nelder(
        lambda p: sc(math.exp(-3 * p[0]), math.exp(p[2]), math.exp(p[1])),
        x0_3p)
    s_3p = math.exp(float(res_3p.x[0]))
    r_3p = math.exp(float(res_3p.x[1]))
    t0_3p = math.exp(float(res_3p.x[2])); chi2_3p = res_3p.fun

    return {
        "chi2_sc": chi2_sc, "s_sc": s_sc,
        "chi2_e1": chi2_e1, "s_e1": s_e1,
        "chi2_2rn": chi2_2rn, "s_2rn": s_2rn, "rnei_2rn": r_2rn,
        "chi2_2t0": chi2_2t0, "s_2t0": s_2t0, "t0_2t0": t0_2t0,
        "chi2_3p": chi2_3p, "s_3p": s_3p, "rnei_3p": r_3p, "t0_3p": t0_3p,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nbar", type=int, default=0,
                    help="Single nbar to run (0 = all 1–4)")
    ap.add_argument("--ndraws", type=int, default=100)
    args = ap.parse_args()

    nbars = [args.nbar] if args.nbar else [1, 2, 3, 4]

    cat = ROOT / "data" / "fig2_observational_catalog.csv"
    rr, vv, ss = radial_fit_arrays(chi2_catalog_path=cat if cat.exists() else None)
    rv_obs, zv_obs, phi_obs, sig_phi, sig_z = vertical_arrays()
    N = len(rr) + len(rv_obs)
    print(f"N={N} ({len(rr)} radial + {len(rv_obs)} vertical)", flush=True)

    all_rows = []

    for nbar in nbars:
        print(f"\n=== nbar={nbar} ===", flush=True)
        r_grid_full, vc_n_mat, phi_n_mat = load_nbar_baryonic(nbar)
        r_line, band_draws = build_mc100_draws(band_path=BAND_FILES[nbar])

        # Center curve for r_eq (use p50 = center column of band)
        from vgrav.baryonic import load_baryon_band
        band = load_baryon_band(BAND_FILES[nbar])
        v_center = np.interp(r_line, band["R_kpc"], band["hybrid_center"])
        r_eq = compute_r_eq(r_line, v_center, rr, T0_REF)
        print(f"  r_eq = {r_eq:.1f} kpc  (T₀={T0_REF:.3f} kpc/(km/s) = "
              f"{T0_REF/GYR_TO_KPC_PER_KMS:.2f} Gyr)", flush=True)

        dofs = {m: N - k for m, k in N_MODELS.items()}

        results = []
        for i, (label, target_v, _) in enumerate(band_draws[:args.ndraws]):
            v2_n_rad = target_v ** 2
            vc_n_col = vc_n_mat[:, i]
            phi_n_col = phi_n_mat[:, i]
            v2_n_vert = np.interp(rv_obs, r_grid_full, vc_n_col) ** 2

            res = fit_draw(r_line, v2_n_rad, v2_n_vert, phi_n_col,
                           rv_obs, zv_obs, rr, vv, ss, phi_obs, sig_phi, sig_z,
                           r_eq=r_eq)
            results.append(res)

            if (i + 1) % 10 == 0:
                sc_nu = res["chi2_sc"] / dofs["scalar-s"]
                e1_nu = res["chi2_e1"] / dofs["E2D-1p"]
                rn_nu = res["chi2_2rn"] / dofs["2p-rnei"]
                t0_nu = res["chi2_2t0"] / dofs["2p-T0"]
                p3_nu = res["chi2_3p"] / dofs["3p"]
                print(f"  draw {i+1:3d}: "
                      f"sc={sc_nu:.3f}(s={res['s_sc']:.2f}) | "
                      f"E1={e1_nu:.3f}(s={res['s_e1']:.2f}) | "
                      f"2rn={rn_nu:.3f}(s={res['s_2rn']:.2f},r={res['rnei_2rn']:.0f}) | "
                      f"2t0={t0_nu:.3f}(s={res['s_2t0']:.2f},"
                      f"T0={res['t0_2t0']/GYR_TO_KPC_PER_KMS:.2f}Gyr) | "
                      f"3p={p3_nu:.3f}(s={res['s_3p']:.2f},"
                      f"r={res['rnei_3p']:.0f},"
                      f"T0={res['t0_3p']/GYR_TO_KPC_PER_KMS:.2f}Gyr)",
                      flush=True)

        # Statistics
        def pct(key, dof=1):
            vals = np.array([r[key] / dof for r in results])
            return tuple(np.percentile(vals, [16, 50, 84]))

        print(f"\n  === RESULTS nbar={nbar} (p16 / p50 / p84, {len(results)} draws) ===")
        for model, k in N_MODELS.items():
            dof = N - k
            ckey = f"chi2_{'sc' if model=='scalar-s' else 'e1' if model=='E2D-1p' else '2rn' if model=='2p-rnei' else '2t0' if model=='2p-T0' else '3p'}"
            p16, p50, p84 = pct(ckey, dof)
            print(f"  {model:10s} (k={k}): χ²ν = {p50:.3f} (+{p84-p50:.3f}/-{p50-p16:.3f})")
            all_rows.append({"nbar": nbar, "model": model, "k": k,
                             "chi2nu_p16": p16, "chi2nu_p50": p50, "chi2nu_p84": p84})

            # Extra params
            if model == "2p-rnei":
                r16, r50, r84 = pct("rnei_2rn")
                print(f"  {'':10s}          r_nei = {r50:.0f} (+{r84-r50:.0f}/-{r50-r16:.0f}) kpc")
            elif model == "2p-T0":
                t16, t50, t84 = pct("t0_2t0")
                t16g = t16/GYR_TO_KPC_PER_KMS; t50g = t50/GYR_TO_KPC_PER_KMS
                t84g = t84/GYR_TO_KPC_PER_KMS
                print(f"  {'':10s}          T₀ = {t50g:.3f} (+{t84g-t50g:.3f}/-{t50g-t16g:.3f}) Gyr")
            elif model == "3p":
                r16, r50, r84 = pct("rnei_3p")
                t16, t50, t84 = pct("t0_3p")
                t16g = t16/GYR_TO_KPC_PER_KMS; t50g = t50/GYR_TO_KPC_PER_KMS
                t84g = t84/GYR_TO_KPC_PER_KMS
                print(f"  {'':10s}          r_nei = {r50:.0f} (+{r84-r50:.0f}/-{r50-r16:.0f}) kpc")
                print(f"  {'':10s}          T₀ = {t50g:.3f} (+{t84g-t50g:.3f}/-{t50g-t16g:.3f}) Gyr")

    # Save summary CSV
    out = ROOT / "outputs" / "fit_rnei_t0_all_nbars.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)
    print(f"\nSaved: {out}", flush=True)


if __name__ == "__main__":
    main()

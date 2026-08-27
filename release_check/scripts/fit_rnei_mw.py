"""Fit HMG r_nei model to MW nbar4 data.

Three models vs the paper pipeline:
  1. scalar-s  (control): eps2 = 1/6 + u2(R)/s^3, 1 par s
  2. r_nei e0=1          : eps2 = 1/6 + u2(min(R,r_nei)), 1 par r_nei
  3. r_nei + e0 free     : eps2 = 1/6 + u2(min(R,r_nei))/s^3, 2 par (s, r_nei)

u2(R) = 2*vN^2(R)/vH^2(R), vH=R/T0.
All use the same q(x), g_s, chi2 as the paper.
"""
from __future__ import annotations
import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar, minimize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vgrav._constants import C_KMS, T0_KPC_PER_KMS
from vgrav.models import hmg_angular_q_from_x, integrate_delta_force
from vgrav.chi2 import vertical_force_from_phi
from vgrav.observations import radial_fit_arrays, vertical_arrays
from vgrav.baryonic import build_mc100_draws

CATALOG_PATH = ROOT / "data" / "fig2_observational_catalog.csv"
N_DRAWS = 100
NBAR = 4


# ─── baryonic loader (same as compute_s_all_nbars.py) ───────────────────────

def load_baryonic_wide(nbar):
    out_dir = ROOT / "outputs" / f"nbar{nbar}"
    draw_cols = [f"b{i}" for i in range(1, N_DRAWS + 1)]

    def _is_float(s):
        try: float(s); return True
        except: return False

    with open(out_dir / "mc100_baryonic_radial.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if _is_float(r.get("R_kpc", ""))]
    r_grid = np.array([float(r["R_kpc"]) for r in rows])
    vc_n_mat = np.array([[float(r[c]) for c in draw_cols] for r in rows])

    with open(out_dir / "mc100_baryonic_vertical.csv", newline="") as f:
        vrows = [r for r in csv.DictReader(f) if _is_float(r.get("R_kpc", ""))]
    rv_vert = np.array([float(r["R_kpc"]) for r in vrows])
    phi_n_mat = np.array([[float(r[c]) for c in draw_cols] for r in vrows])

    return r_grid, vc_n_mat, rv_vert, phi_n_mat


# ─── r_nei core functions ─────────────────────────────────────────────────────

def _u2(v2n, r):
    """u²(r) = 2vN²(r)/vH²(r) = rho_enc/rho_vac."""
    return 2.0 * np.asarray(v2n, float) / (np.asarray(r, float) / T0_KPC_PER_KMS) ** 2


def _hmg_score(r_grid, v2_n_radial, v2_n_vert, phi_n,
               rv_obs, zv_obs, rr, vv, ss, phi_obs, sig_phi, sig_z,
               vc_pred, phi_pred):
    vc_at = np.interp(rr, r_grid, vc_pred)
    kz = vertical_force_from_phi(phi_pred, rv_obs, zv_obs)
    sig_eff = np.sqrt(sig_phi ** 2 + (kz * sig_z) ** 2)
    chi_r = float(np.sum(((vc_at - vv) / ss) ** 2))
    chi_z = float(np.sum(((phi_pred - phi_obs) / sig_eff) ** 2))
    return chi_r + chi_z


def _predict_radial(v2_n, r_grid, inv_s3, r_nei=None, r_nei_ref=None):
    """HMG radial vc with optional r_nei clip.

    inv_s3   : 1/s^3 amplitude (1.0 for e0=1 model, 1/s^3 for general)
    r_nei    : clip radius [kpc]; None = no clip (scalar-s)
    r_nei_ref: (r_grid, v2_n_grid) for interpolating u2 at r_nei
    """
    v2_n = np.asarray(v2_n, float)
    r_grid = np.asarray(r_grid, float)
    g_n = np.maximum(v2_n / np.maximum(r_grid, 1e-12), 1e-12)
    u2 = _u2(v2_n, r_grid)
    if r_nei is not None and r_nei_ref is not None:
        rg, v2g = r_nei_ref
        v2_at_rnei = float(np.interp(r_nei, rg, v2g))
        u2_rnei = float(_u2(v2_at_rnei, r_nei))
        u2_clip = np.where(r_grid <= r_nei, u2, u2_rnei)
    else:
        u2_clip = u2
    eps2 = inv_s3 * u2_clip + 1.0 / 6.0
    eps = np.sqrt(np.maximum(eps2, 1e-12))
    x = np.sqrt(np.maximum(u2, 1e-12)) / eps
    q = hmg_angular_q_from_x(x)
    extra = 2.0 * C_KMS / T0_KPC_PER_KMS * q
    factor = np.sqrt(np.maximum(1.0 + extra / g_n, 0.0))
    return np.sqrt(np.maximum(factor * v2_n, 0.0))


def _predict_vertical(rv, zv, v2_n_vert, phi_n, inv_s3, r_grid, v2_n_radial,
                      r_nei=None):
    """HMG vertical phi with optional r_nei clip."""
    rv = np.asarray(rv, float); zv = np.asarray(zv, float)
    r_space = np.sqrt(rv ** 2 + zv ** 2)
    k_z_n = vertical_force_from_phi(phi_n, rv, zv)
    g_r_n = np.maximum(v2_n_vert / np.maximum(rv, 1e-9), 1e-12)
    g_n = np.sqrt(g_r_n ** 2 + k_z_n ** 2)
    v2_space = np.maximum(r_space * g_n, 1e-12)
    u2_space = _u2(v2_space, r_space)
    if r_nei is not None:
        v2_at_rnei = float(np.interp(r_nei, r_grid, v2_n_radial))
        u2_rnei = float(_u2(v2_at_rnei, r_nei))
        u2_clip = np.where(r_space <= r_nei, u2_space, u2_rnei)
    else:
        u2_clip = u2_space
    eps2 = inv_s3 * u2_clip + 1.0 / 6.0
    eps_z = np.sqrt(np.maximum(eps2, 1e-12))
    x_z = np.sqrt(np.maximum(u2_space, 1e-12)) / eps_z
    q_z = hmg_angular_q_from_x(x_z)
    extra_space = C_KMS / T0_KPC_PER_KMS * q_z
    delta_k = extra_space * zv / np.maximum(r_space, 1e-12)
    return phi_n + integrate_delta_force(delta_k, rv, zv)


# ─── per-draw fit ─────────────────────────────────────────────────────────────

def fit_draw(r_line, v2_n_rad, vc_n_col, phi_n_col,
             rv_obs, zv_obs, r_grid_full,
             rr, vv, ss, phi_obs, sig_phi, sig_z):
    """Fit three models for one baryonic draw. Returns dict."""
    v2_n_vert = np.interp(rv_obs, r_grid_full, vc_n_col) ** 2

    def score_s(log_s):
        s = math.exp(float(log_s))
        vc = _predict_radial(v2_n_rad, r_line, 1.0 / s ** 3)
        phi = _predict_vertical(rv_obs, zv_obs, v2_n_vert, phi_n_col,
                                 1.0 / s ** 3, r_line, v2_n_rad)
        return _hmg_score(r_line, v2_n_rad, v2_n_vert, phi_n_col,
                          rv_obs, zv_obs, rr, vv, ss, phi_obs, sig_phi, sig_z,
                          vc, phi)

    def score_rnei(log_rnei):
        r_nei = math.exp(float(log_rnei))
        vc = _predict_radial(v2_n_rad, r_line, 1.0, r_nei,
                              r_nei_ref=(r_line, v2_n_rad))
        phi = _predict_vertical(rv_obs, zv_obs, v2_n_vert, phi_n_col,
                                 1.0, r_line, v2_n_rad, r_nei)
        return _hmg_score(r_line, v2_n_rad, v2_n_vert, phi_n_col,
                          rv_obs, zv_obs, rr, vv, ss, phi_obs, sig_phi, sig_z,
                          vc, phi)

    def score_general(params):
        log_s, log_rnei = params
        s = math.exp(float(log_s))
        r_nei = math.exp(float(log_rnei))
        inv_s3 = 1.0 / s ** 3
        vc = _predict_radial(v2_n_rad, r_line, inv_s3, r_nei,
                              r_nei_ref=(r_line, v2_n_rad))
        phi = _predict_vertical(rv_obs, zv_obs, v2_n_vert, phi_n_col,
                                 inv_s3, r_line, v2_n_rad, r_nei)
        return _hmg_score(r_line, v2_n_rad, v2_n_vert, phi_n_col,
                          rv_obs, zv_obs, rr, vv, ss, phi_obs, sig_phi, sig_z,
                          vc, phi)

    # 1. scalar-s
    res_s = minimize_scalar(score_s, bounds=(0.0, math.log(300.0)),
                            method="bounded", options={"xatol": 1e-9})
    s_fit = math.exp(float(res_s.x))
    chi2_s = res_s.fun

    # 2. r_nei e0=1 — search range: 1 kpc to 1e5 kpc (1e5 = effectively no clip)
    res_rnei = minimize_scalar(score_rnei, bounds=(math.log(1.0), math.log(1e5)),
                               method="bounded", options={"xatol": 1e-6})
    r_nei_fit = math.exp(float(res_rnei.x))
    chi2_rnei = res_rnei.fun

    # 3. general: try multiple starts
    best_gen = None
    for ls0 in [math.log(2.0), math.log(1.0), math.log(4.0)]:
        for lrn0 in [math.log(r_nei_fit), math.log(15.0), math.log(50.0)]:
            try:
                res = minimize(score_general, [ls0, lrn0], method="Nelder-Mead",
                               options={"xatol": 1e-5, "fatol": 1e-5, "maxiter": 3000})
                if best_gen is None or res.fun < best_gen.fun:
                    best_gen = res
            except Exception:
                pass
    s_gen = math.exp(float(best_gen.x[0]))
    r_nei_gen = math.exp(float(best_gen.x[1]))
    chi2_gen = best_gen.fun

    return {
        "s_scalar": s_fit, "chi2_scalar": chi2_s,
        "r_nei_e1": r_nei_fit, "chi2_rnei_e1": chi2_rnei,
        "s_gen": s_gen, "r_nei_gen": r_nei_gen, "chi2_gen": chi2_gen,
    }


# ─── main ─────────────────────────────────────────────────────────────────────

def main():
    cat = CATALOG_PATH if CATALOG_PATH.exists() else None
    rr, vv, ss = radial_fit_arrays(chi2_catalog_path=cat)
    rv_obs, zv_obs, phi_obs, sig_phi, sig_z = vertical_arrays()
    print(f"Radial: {len(rr)}  Vertical: {len(rv_obs)}", flush=True)

    r_grid_full, vc_n_mat, rv_vert, phi_n_mat = load_baryonic_wide(NBAR)
    # Use nbar1 default band (same as step2 canonical pipeline) for smooth v2_n_rad.
    r_line, band_draws = build_mc100_draws(band_path=None)
    print(f"r_line range: {r_line[0]:.1f}–{r_line[-1]:.1f} kpc  ({len(r_line)} pts)", flush=True)

    N = len(rr) + len(rv_obs)  # 152 + 44 = 196
    k_s = 1; k_rnei = 1; k_gen = 2
    dof_s = N - k_s; dof_rnei = N - k_rnei; dof_gen = N - k_gen

    results = []
    for i, (label, target_v, _) in enumerate(band_draws[:N_DRAWS]):
        vc_n_col = vc_n_mat[:, i]
        phi_n_col = phi_n_mat[:, i]
        res = fit_draw(r_line, target_v ** 2, vc_n_col, phi_n_col,
                       rv_obs, zv_obs, r_grid_full,
                       rr, vv, ss, phi_obs, sig_phi, sig_z)
        results.append(res)
        if (i + 1) % 10 == 0:
            print(f"  draw {i+1}/{N_DRAWS}: s={res['s_scalar']:.3f} "
                  f"chi2nu_s={res['chi2_scalar']/dof_s:.3f}  "
                  f"r_nei={res['r_nei_e1']:.0f}kpc chi2nu_rnei={res['chi2_rnei_e1']/dof_rnei:.3f}  "
                  f"s_gen={res['s_gen']:.3f} r_nei_gen={res['r_nei_gen']:.0f}kpc "
                  f"chi2nu_gen={res['chi2_gen']/dof_gen:.3f}", flush=True)

    # Statistics
    def pct(key, dof=1):
        vals = np.array([r[key] / dof for r in results])
        return np.percentile(vals, 16), np.percentile(vals, 50), np.percentile(vals, 84)

    print("\n=== RESULTS (p16 / p50 / p84) ===")
    p16, p50, p84 = pct("chi2_scalar", dof_s)
    s16, s50, s84 = pct("s_scalar")
    print(f"  scalar-s    (k=1): chi2nu = {p50:.3f} (+{p84-p50:.3f}/-{p50-p16:.3f})  "
          f"s = {s50:.3f} (+{s84-s50:.3f}/-{s50-s16:.3f})")

    p16, p50, p84 = pct("chi2_rnei_e1", dof_rnei)
    rn16, rn50, rn84 = pct("r_nei_e1")
    r_nei_vals = np.array([r["r_nei_e1"] for r in results])
    r_max_data = float(r_line[-1])
    frac_outside = float(np.mean(r_nei_vals > r_max_data))
    print(f"  r_nei e0=1  (k=1): chi2nu = {p50:.3f} (+{p84-p50:.3f}/-{p50-p16:.3f})  "
          f"r_nei = {rn50:.0f} (+{rn84-rn50:.0f}/-{rn50-rn16:.0f}) kpc  "
          f"[{frac_outside*100:.0f}% draws outside r_data={r_max_data:.0f} kpc]")

    p16, p50, p84 = pct("chi2_gen", dof_gen)
    sg16, sg50, sg84 = pct("s_gen")
    rng16, rng50, rng84 = pct("r_nei_gen")
    print(f"  r_nei+e0    (k=2): chi2nu = {p50:.3f} (+{p84-p50:.3f}/-{p50-p16:.3f})  "
          f"s = {sg50:.3f} (+{sg84-sg50:.3f}/-{sg50-sg16:.3f})  "
          f"r_nei = {rng50:.0f} (+{rng84-rng50:.0f}/-{rng50-rng16:.0f}) kpc")

    r_max = float(np.max(r_line))
    print(f"\n  Radial data range: {r_line[0]:.1f}–{r_max:.1f} kpc")
    print(f"  Vertical obs R range: {rv_obs.min():.1f}–{rv_obs.max():.1f} kpc")
    print(f"  N={N}, dof_s={dof_s}, dof_rnei={dof_rnei}, dof_gen={dof_gen}")

    # Save CSV
    out_path = ROOT / "outputs" / "rnei_mw_nbar4.csv"
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader(); w.writerows(results)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()

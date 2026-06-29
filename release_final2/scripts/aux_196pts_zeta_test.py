"""196-point dataset: HMG and CDM_Einasto with/without baryonic ζ scaling.

For each of the 4 baryonic families (mcgaugh_imig, lian_wang, de_salas,
mcmillan), uses the median draw (b50, index 49) from the pre-computed
mc100_baryonic_radial.csv and mc100_baryonic_vertical.csv to fit:

  - HMG  (k=1 if ζ=1; k=2 if ζ free: scalar neighbourhood scale s)
  - CDM_Einasto (k=3 if ζ=1; k=4 if ζ free: log_rho, log_rs, α)

Two ζ scenarios per model:
  Scenario A — ζ free ∈ [0.70, 1.30]:
    phi_N(ζ)  = ζ * phi_N_b50
    vc_N(ζ)²  = ζ * vc_N_b50²          (single global scale, baryonic approx.)
    k += 1

  Scenario B — ζ = 1 fixed (canonical pipeline, no extra free param)

Note: Imig+2025 pipeline fuses thin+thick+gas+bulge into one calibrated
total φ_N; the ζ scale is applied to the full baryonic potential as an
approximation.  Gas+bulge contributions (~20-30%) are not separately fixed.

N_PRIMARY = 196  (152 radial + 44 vertical)
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.meta_path = [f for f in sys.meta_path if getattr(f, '__name__', '') != '_EditableFinder']

from vgrav.observations import radial_fit_arrays, vertical_arrays
from vgrav.chi2 import chi2_radial, chi2_vertical, N_PRIMARY, vertical_force_from_phi
from vgrav.models import (
    predict_hmg_common_s,
    predict_cdm_einasto_per_draw,
    einasto_density_from_local,
    einasto_mass,
    _cdm_score,
)

# ── Constants ─────────────────────────────────────────────────────────────────
DRAW_IDX  = 49        # b50 = median draw (0-indexed)
CONFIGS   = ["mcgaugh_imig", "lian_wang", "de_salas", "mcmillan"]
ZETA_BOUNDS = (0.70, 1.30)

K = {
    "hmg_fixed":  1,
    "hmg_free":   2,
    "cdm_fixed":  3,
    "cdm_free":   4,
}

DATA_DIR    = ROOT / "data"
CATALOG_CSV = DATA_DIR / "fig2_observational_catalog.csv"
OUT_DIR     = ROOT / "outputs"


# ── Load observations ─────────────────────────────────────────────────────────

def load_obs():
    rr, vv, ss = radial_fit_arrays(chi2_catalog_path=CATALOG_CSV)
    rv, zv, phi_obs, sig_phi, sig_z = vertical_arrays()
    print(f"Observations: {len(rr)} radial + {len(rv)} vertical = {len(rr)+len(rv)} pts  "
          f"(N_PRIMARY={N_PRIMARY})")
    return rr, vv, ss, rv, zv, phi_obs, sig_phi, sig_z


# ── Read median draw from MC100 CSV ──────────────────────────────────────────

def load_median_draw(config: str):
    rad_path  = OUT_DIR / config / "mc100_baryonic_radial.csv"
    vert_path = OUT_DIR / config / "mc100_baryonic_vertical.csv"

    with open(rad_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    hdr = rows[0]
    draw_cols = [i for i, h in enumerate(hdr) if h.startswith("b")]
    r_col     = hdr.index("R_kpc")
    data      = rows[1:-1]
    r_grid    = np.array([float(r[r_col]) for r in data])
    vc_N      = np.array([float(r[draw_cols[DRAW_IDX]]) for r in data])  # km/s

    with open(vert_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    hdr = rows[0]
    draw_cols = [i for i, h in enumerate(hdr) if h.startswith("b")]
    R_col, z_col = hdr.index("R_kpc"), hdr.index("z_kpc")
    data  = rows[1:-1]
    rv_g  = np.array([float(r[R_col]) for r in data])
    zv_g  = np.array([float(r[z_col]) for r in data])
    phi_N = np.array([float(r[draw_cols[DRAW_IDX]]) for r in data])  # (km/s)²

    return r_grid, rv_g, zv_g, vc_N, phi_N


# ── chi2 from model outputs ───────────────────────────────────────────────────

def _chi2_from_model(vc_m, r_grid, phi_m, rv_g, zv_g, rr, vv, ss, phi_obs, sig_phi, sig_z):
    cr = chi2_radial(vc_m, r_grid, rr, vv, ss)
    cz = chi2_vertical(phi_m, rv_g, zv_g, rv_g, zv_g, phi_obs, sig_phi, sig_z)
    return cr + cz


# ── HMG fitters ──────────────────────────────────────────────────────────────

def fit_hmg_fixed(r_grid, vc_N, rv_g, zv_g, rr, vv, ss, phi_obs, sig_phi, sig_z, phi_N):
    v2_radial = vc_N ** 2
    v2_vert   = np.interp(rv_g, r_grid, v2_radial)
    vc_out, phi_out, s_fit = predict_hmg_common_s(
        r_grid, v2_radial, v2_vert, phi_N,
        rv_g, zv_g, rr, vv, ss, phi_obs, sig_phi, sig_z,
    )
    chi2 = _chi2_from_model(vc_out, r_grid, phi_out, rv_g, zv_g, rr, vv, ss, phi_obs, sig_phi, sig_z)
    return chi2, s_fit, 1.0


def fit_hmg_free(r_grid, vc_N, rv_g, zv_g, rr, vv, ss, phi_obs, sig_phi, sig_z, phi_N):
    v2_N = vc_N ** 2

    def obj(zeta):
        v2r = zeta * v2_N
        v2v = zeta * np.interp(rv_g, r_grid, v2_N)
        phi = zeta * phi_N
        try:
            vc_out, phi_out, _ = predict_hmg_common_s(
                r_grid, v2r, v2v, phi, rv_g, zv_g, rr, vv, ss, phi_obs, sig_phi, sig_z,
            )
            c = _chi2_from_model(vc_out, r_grid, phi_out, rv_g, zv_g, rr, vv, ss, phi_obs, sig_phi, sig_z)
            return c if np.isfinite(c) else 1e10
        except Exception:
            return 1e10

    res = minimize_scalar(obj, bounds=ZETA_BOUNDS, method="bounded",
                          options={"xatol": 1e-5, "maxiter": 200})
    zeta_opt = float(np.clip(res.x, *ZETA_BOUNDS))

    v2r = zeta_opt * v2_N
    v2v = zeta_opt * np.interp(rv_g, r_grid, v2_N)
    phi = zeta_opt * phi_N
    vc_out, phi_out, s_fit = predict_hmg_common_s(
        r_grid, v2r, v2v, phi, rv_g, zv_g, rr, vv, ss, phi_obs, sig_phi, sig_z,
    )
    chi2 = _chi2_from_model(vc_out, r_grid, phi_out, rv_g, zv_g, rr, vv, ss, phi_obs, sig_phi, sig_z)
    return chi2, s_fit, zeta_opt


# ── CDM_Einasto fitters ───────────────────────────────────────────────────────

def fit_cdm_fixed(r_grid, vc_N, rv_g, zv_g, rr, vv, ss, phi_obs, sig_phi, sig_z, phi_N):
    vc_out, phi_out, theta = predict_cdm_einasto_per_draw(
        r_grid, vc_N, phi_N, rv_g, zv_g, rr, vv, ss, phi_obs, sig_phi, sig_z,
    )
    chi2 = _chi2_from_model(vc_out, r_grid, phi_out, rv_g, zv_g, rr, vv, ss, phi_obs, sig_phi, sig_z)
    return chi2, theta, 1.0


def _safe(v):
    return float(v) if np.isfinite(v) else 1e10


def fit_cdm_free(r_grid, vc_N, rv_g, zv_g, rr, vv, ss, phi_obs, sig_phi, sig_z, phi_N):
    v2_N = vc_N ** 2

    # Stage 1: fix ζ=1, get good DM starting point
    _, phi0_norm, theta0 = predict_cdm_einasto_per_draw(
        r_grid, vc_N, phi_N, rv_g, zv_g, rr, vv, ss, phi_obs, sig_phi, sig_z,
    )
    lr0, ls0, al0 = theta0

    # Stage 2: 4D joint optimization (ζ, log_rho, log_rs, alpha)
    def obj4(p):
        zt, lr, ls, al = p
        if zt <= 0:
            return 1e10
        vc_eff  = np.sqrt(np.maximum(zt * v2_N, 0.0))
        phi_eff = zt * phi_N
        try:
            rho_s, rs, al_ = einasto_density_from_local(lr, ls, al)
            if not (np.isfinite(rho_s) and 0 < rho_s < 1e20):
                return 1e10
            chi2, _, _ = _cdm_score(
                r_grid, vc_eff, phi_eff, rv_g, zv_g, rr, vv, ss, phi_obs, sig_phi, sig_z,
                lambda r: einasto_mass(r, rho_s, rs, al_),
            )
            return _safe(chi2)
        except Exception:
            return 1e10

    bounds4 = [ZETA_BOUNDS, (-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)]
    starts4 = [
        [1.00, lr0, ls0, al0],        # warm at ζ=1
        [0.90, lr0, ls0, al0],        # vary ζ down
        [1.10, lr0, ls0, al0],        # vary ζ up
        [0.85, lr0, ls0, al0],
        [1.15, lr0, ls0, al0],
        [0.80, lr0, ls0, max(al0, 2.0)],
        [1.20, lr0, ls0, min(al0, 1.5)],
        [0.70, lr0-0.2, ls0+0.1, 5.0],
        [1.30, lr0+0.2, ls0-0.1, 1.5],
        [1.00, -0.27, 0.99, 0.97],   # canonical CDM cold start
        [0.90, -0.10, 0.90, 3.0],
        [1.10, -0.15, 1.10, 8.0],
    ]

    best = None
    for x0 in starts4:
        try:
            r = minimize(obj4, x0, method="L-BFGS-B", bounds=bounds4,
                         options={"maxiter": 600, "ftol": 1e-12})
            if r.fun < 1e9 and (best is None or r.fun < best.fun):
                best = r
        except Exception:
            pass

    if best is None:
        # fallback: ζ=1
        chi2, theta, _ = fit_cdm_fixed(r_grid, vc_N, rv_g, zv_g, rr, vv, ss, phi_obs, sig_phi, sig_z, phi_N)
        return chi2, theta, 1.0

    zt_opt, lr_opt, ls_opt, al_opt = best.x
    zt_opt = float(np.clip(zt_opt, *ZETA_BOUNDS))
    vc_eff  = np.sqrt(np.maximum(zt_opt * v2_N, 0.0))
    phi_eff = zt_opt * phi_N

    rho_s, rs, al_ = einasto_density_from_local(lr_opt, ls_opt, al_opt)
    chi2, _, _ = _cdm_score(
        r_grid, vc_eff, phi_eff, rv_g, zv_g, rr, vv, ss, phi_obs, sig_phi, sig_z,
        lambda r: einasto_mass(r, rho_s, rs, al_),
    )
    return _safe(chi2), (lr_opt, ls_opt, al_opt), zt_opt


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    rr, vv, ss, rv_obs, zv_obs, phi_obs, sig_phi, sig_z = load_obs()

    print("\n" + "=" * 78)
    print(f"{'Config':<18} {'Model':<14} {'Scenario':<12} "
          f"{'chi2':>8} {'chi2_nu':>8} {'dof':>5}  {'zeta':>6}  params")
    print("=" * 78)

    rows_out = []

    for config in CONFIGS:
        print(f"\n  [{config}]", flush=True)
        r_grid, rv_g, zv_g, vc_N, phi_N = load_median_draw(config)

        for model, fitter_fixed, fitter_free in [
            ("HMG",         fit_hmg_fixed, fit_hmg_free),
            ("CDM_Einasto", fit_cdm_fixed, fit_cdm_free),
        ]:
            for scenario, fitter, k_key in [
                ("zeta=1",  fitter_fixed, f"{model.lower().replace('-','')}_fixed"
                            .replace("hmg_fixed", "hmg_fixed").replace("cdm_einasto_fixed", "cdm_fixed")),
                ("zeta_free", fitter_free, f"{model.lower().replace('-','')}_free"
                            .replace("hmg_free", "hmg_free").replace("cdm_einasto_free", "cdm_free")),
            ]:
                tag = ("hmg_fixed" if model == "HMG" and scenario == "zeta=1" else
                       "hmg_free"  if model == "HMG" and scenario == "zeta_free" else
                       "cdm_fixed" if model == "CDM_Einasto" and scenario == "zeta=1" else
                       "cdm_free")
                k   = K[tag]
                dof = N_PRIMARY - k

                print(f"    {model} {scenario} ...", end="  ", flush=True)
                chi2, extra, zeta = fitter(
                    r_grid, vc_N, rv_g, zv_g, rr, vv, ss, phi_obs, sig_phi, sig_z, phi_N
                )
                chi2_nu = chi2 / dof
                if model == "HMG":
                    params_str = f"s={extra:.4f}"
                else:
                    lr, ls, al = extra
                    params_str = f"lr={lr:.3f} ls={ls:.3f} al={al:.3f}"
                print(f"chi2_nu={chi2_nu:.4f}")

                print(f"  {config:<18} {model:<14} {scenario:<12} "
                      f"{chi2:>8.2f} {chi2_nu:>8.4f} {dof:>5}  {zeta:>6.4f}  {params_str}")

                rows_out.append({
                    "config":  config,
                    "model":   model,
                    "scenario": scenario,
                    "k":       k,
                    "dof":     dof,
                    "chi2":    round(chi2, 4),
                    "chi2_nu": round(chi2_nu, 6),
                    "zeta":    round(zeta, 6),
                    "params":  params_str,
                })

    # ── Summary table ─────────────────────────────────────────────────────────
    print("\n\n" + "=" * 78)
    print("SUMMARY: chi2_nu by config × model × scenario")
    print("=" * 78)
    print(f"{'Config':<18} {'zeta=1 HMG':>12} {'zeta=1 CDM':>12} "
          f"{'free HMG':>12} {'free CDM':>12}  Winner(free)")
    print("-" * 78)
    for config in CONFIGS:
        vals = {}
        for r in rows_out:
            if r["config"] == config:
                vals[(r["model"], r["scenario"])] = r["chi2_nu"]
        hb = vals.get(("HMG",         "zeta=1"),    float("nan"))
        cb = vals.get(("CDM_Einasto", "zeta=1"),    float("nan"))
        hf = vals.get(("HMG",         "zeta_free"), float("nan"))
        cf = vals.get(("CDM_Einasto", "zeta_free"), float("nan"))
        winner = "HMG" if hf < cf else "CDM"
        print(f"  {config:<16} {hb:>12.4f} {cb:>12.4f} {hf:>12.4f} {cf:>12.4f}  {winner}")
    print("=" * 78)

    # ── Save CSV ──────────────────────────────────────────────────────────────
    out_csv = OUT_DIR / "zeta_test_196pts_results.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["config", "model", "scenario", "k", "dof", "chi2", "chi2_nu", "zeta", "params"]
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_out)
    print(f"\nSaved -> {out_csv}")


if __name__ == "__main__":
    main()

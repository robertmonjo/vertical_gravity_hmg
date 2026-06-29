"""Wang+2026 (78 pts): HMG and CDM_Einasto with a SINGLE baryonic zeta scale.

For each of the 4 baryonic families (mcgaugh_imig, lian_wang, de_salas,
mcmillan), uses the median draw (b50, index 49) from each family's precomputed
data:
  - baryon_band target vc_tgt (r_line): canonical author rotation curve
  - mc100_baryonic_vertical.csv b50: baryonic phi_N at Wang vertical obs pts

Two scenarios per model per family
------------------------------------
A  (zeta free, zt=zk=zeta):
   phi_N(z) = z*phi_thin + z*phi_thick + phi_fixed  (single scale)
   HMG:         k=2  (zeta, s)              dof = 76
   CDM_Einasto: k=4  (zeta, lr, ls, alpha)  dof = 74

B  (zeta=1 fixed):
   HMG:         k=1  (s)                    dof = 77
   CDM_Einasto: k=3  (lr, ls, alpha)        dof = 75

Baryonic basis:
  Radial HMG   : baryon_band target vc_tgt * sqrt(zeta)  on r_line
  v2_n_vert    : interp(baryon_band vc_tgt)**2 * zeta    at rv_obs
  Vertical phi : mc100 phi_n_b50 * zeta                  at Wang 44 vert pts
  CDM radial   : baryon_band vc_tgt * sqrt(zeta)         on r_line
  CDM vertical : mc100 phi_n_b50 * zeta

N_wang = 34 + 44 = 78; chi2_nu denominator = 78 - k.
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

from vgrav.observations import load_observations, vertical_arrays
from vgrav.baryonic import build_mc100_draws
from vgrav.models import (
    predict_hmg_common_s,
    _cdm_score,
    einasto_density_from_local, einasto_mass,
)
from vgrav.chi2 import chi2_radial, chi2_vertical

# ── Constants ─────────────────────────────────────────────────────────────────
DRAW_IDX = 49    # b50 = median draw (0-indexed)
CONFIGS  = ["mcgaugh_imig", "lian_wang", "de_salas", "mcmillan"]
CONFIG_BAND = {
    "mcgaugh_imig": "baryon_band_mcgaugh_imig.csv",
    "lian_wang":    "baryon_band_lian_wang.csv",
    "de_salas":     "baryon_band_de_salas.csv",
    "mcmillan":     "baryon_band_mcmillan.csv",
}
ZETA_BOUNDS = (0.70, 1.30)
DATA_DIR = ROOT / "data"
OUT_DIR  = ROOT / "outputs"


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


# ── Load Wang radial obs ──────────────────────────────────────────────────────

def load_wang_radial():
    p = DATA_DIR / "wang2026_rotation_curve.csv"
    rr, vv, ss = [], [], []
    with open(p, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rr.append(float(row["R_kpc"]))
            vv.append(float(row["vc_kms"]))
            ss.append(float(row["sigma_total_kms"]))
    return np.array(rr), np.array(vv), np.array(ss)


# ── Load baryonic basis for a family ─────────────────────────────────────────

def load_family_basis(config: str):
    """Return (r_line, vc_tgt_b50, phi_n_b50) for the median draw.

    r_line   : radial grid from baryon_band [kpc]
    vc_tgt   : baryon_band median target rotation speed [km/s] on r_line
    phi_n_b50: mc100 baryonic vertical potential at Wang 44 obs pts [(km/s)^2]
    """
    # Baryon-band target velocity for draw b50
    band_path = DATA_DIR / CONFIG_BAND[config]
    r_line, band_draws = build_mc100_draws(band_path=band_path)
    _, vc_tgt, _ = band_draws[DRAW_IDX]   # (lo, center, hi) per draw

    # mc100 vertical phi_N for draw b50
    vert_path = OUT_DIR / config / "mc100_baryonic_vertical.csv"
    with open(vert_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    hdr = rows[0]
    draw_cols = [i for i, h in enumerate(hdr) if h.startswith("b")]
    data = rows[1:-1]
    phi_n = np.array([float(r[draw_cols[DRAW_IDX]]) for r in data])

    return r_line, vc_tgt, phi_n


# ── Fit routines ──────────────────────────────────────────────────────────────

def fit_hmg(r_line, vc_tgt, phi_n, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
            zeta_fixed=None):
    """Fit HMG with one free zeta (if zeta_fixed is None) or zt=1."""

    def _score(zeta, log_s):
        z = float(zeta)
        v2_rad  = z * vc_tgt ** 2
        v2_vert = z * np.interp(rv, r_line, vc_tgt) ** 2
        phi     = z * phi_n
        try:
            vc_m, phi_m, _ = predict_hmg_common_s(
                r_line, v2_rad, v2_vert, phi,
                rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
            )
            cr = chi2_radial(vc_m, r_line, rr, vv, ss)
            cz = chi2_vertical(phi_m, rv, zv, rv, zv, phi_obs, sig_phi, sig_z)
            return cr + cz, vc_m, phi_m
        except Exception:
            return 1e10, None, None

    if zeta_fixed is not None:
        # ζ=1 fixed: just call predict_hmg_common_s directly
        z = float(zeta_fixed)
        v2_rad  = z * vc_tgt ** 2
        v2_vert = z * np.interp(rv, r_line, vc_tgt) ** 2
        phi     = z * phi_n
        vc_m, phi_m, s_fit = predict_hmg_common_s(
            r_line, v2_rad, v2_vert, phi,
            rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
        )
        cr = chi2_radial(vc_m, r_line, rr, vv, ss)
        cz = chi2_vertical(phi_m, rv, zv, rv, zv, phi_obs, sig_phi, sig_z)
        return cr + cz, s_fit, float(zeta_fixed), vc_m, phi_m

    # ζ free: 1D golden-section over zeta, inner s optimised by predict_hmg_common_s
    def obj_zeta(zeta):
        c, _, _ = _score(zeta, None)
        return _safe(c)

    res = minimize_scalar(obj_zeta, bounds=ZETA_BOUNDS, method="bounded",
                          options={"xatol": 1e-5, "maxiter": 200})
    z_opt = float(np.clip(res.x, *ZETA_BOUNDS))
    v2_rad  = z_opt * vc_tgt ** 2
    v2_vert = z_opt * np.interp(rv, r_line, vc_tgt) ** 2
    phi     = z_opt * phi_n
    vc_m, phi_m, s_fit = predict_hmg_common_s(
        r_line, v2_rad, v2_vert, phi,
        rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
    )
    cr = chi2_radial(vc_m, r_line, rr, vv, ss)
    cz = chi2_vertical(phi_m, rv, zv, rv, zv, phi_obs, sig_phi, sig_z)
    return cr + cz, s_fit, z_opt, vc_m, phi_m


def fit_cdm(r_line, vc_tgt, phi_n, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
            zeta_fixed=None):
    """Fit CDM_Einasto with single free zeta or zt=1."""

    def _obj3(p, zeta):
        lr, ls, al = p
        vc_n = np.sqrt(np.maximum(zeta * vc_tgt ** 2, 0.0))
        phi  = zeta * phi_n
        try:
            rho_s, rs, al_ = einasto_density_from_local(lr, ls, al)
            if not (np.isfinite(rho_s) and 0 < rho_s < 1e20):
                return 1e10
            chi2, _, _ = _cdm_score(
                r_line, vc_n, phi, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                lambda r: einasto_mass(r, rho_s, rs, al_),
            )
            return _safe(chi2)
        except Exception:
            return 1e10

    starts3 = [[-0.27, 0.99, 0.97], [-0.14, 0.92, 2.0],
                [-0.30, 1.20, 1.5],  [-0.06, 0.94, 2.0],
                [-0.50, 1.50, 0.8]]
    bounds3 = [(-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)]

    def _best3(zeta):
        best = _multistart(lambda p: _obj3(p, zeta), starts3, bounds3)
        if best is None:
            return 1e10, None
        return best.fun, best.x

    if zeta_fixed is not None:
        z = float(zeta_fixed)
        chi2_v, theta = _best3(z)
        if theta is None:
            return 1e10, None, z, None, None
        lr, ls, al = theta
        vc_n = np.sqrt(np.maximum(z * vc_tgt ** 2, 0.0))
        phi  = z * phi_n
        rho_s, rs, al_ = einasto_density_from_local(lr, ls, al)
        chi2, vc_m, phi_m = _cdm_score(
            r_line, vc_n, phi, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
            lambda r: einasto_mass(r, rho_s, rs, al_),
        )
        return chi2, theta, z, vc_m, phi_m

    # ζ free: 4D joint optimization
    def obj4(p):
        zeta, lr, ls, al = p
        return _obj3([lr, ls, al], zeta)

    # Stage 1: fix zeta=1, get good DM start
    _, theta0 = _best3(1.0)
    if theta0 is None:
        theta0 = np.array([-0.27, 0.99, 0.97])
    lr0, ls0, al0 = theta0

    bounds4 = [ZETA_BOUNDS, (-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)]
    starts4 = [
        [1.0,   lr0, ls0, al0],
        [0.9,   lr0, ls0, al0],
        [1.1,   lr0, ls0, al0],
        [0.85,  lr0, ls0, al0],
        [1.15,  lr0, ls0, al0],
        [0.8,   lr0, ls0, max(al0, 2.0)],
        [1.2,   lr0, ls0, min(al0, 1.5)],
        [0.7,   lr0, ls0, al0],
        [1.0,  -0.27, 0.99, 0.97],
        [0.9,  -0.14, 0.92, 2.0],
    ]
    res4 = _multistart(obj4, starts4, bounds4)
    if res4 is None:
        return fit_cdm(r_line, vc_tgt, phi_n, rv, zv, rr, vv, ss,
                       phi_obs, sig_phi, sig_z, zeta_fixed=1.0)

    z_opt, lr_o, ls_o, al_o = res4.x
    z_opt = float(np.clip(z_opt, *ZETA_BOUNDS))
    vc_n = np.sqrt(np.maximum(z_opt * vc_tgt ** 2, 0.0))
    phi  = z_opt * phi_n
    rho_s, rs, al_ = einasto_density_from_local(lr_o, ls_o, al_o)
    chi2, vc_m, phi_m = _cdm_score(
        r_line, vc_n, phi, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
        lambda r: einasto_mass(r, rho_s, rs, al_),
    )
    return chi2, (lr_o, ls_o, al_o), z_opt, vc_m, phi_m


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    rr_w, vv_w, ss_w = load_wang_radial()
    _rot, vert = load_observations()
    rv, zv, phi_obs, sig_phi, sig_z = vertical_arrays(vert=vert)
    n_wang = len(rr_w) + len(rv)

    print("=== Wang+2026 (78 pts): single-zeta test for 4 baryonic families ===")
    print(f"Data: {len(rr_w)} radial + {len(rv)} vertical = {n_wang} pts")
    print(f"Zeta bounds: {ZETA_BOUNDS}  draw: b{DRAW_IDX+1} (median)\n")

    K = {"hmg_free": 2, "hmg_fixed": 1, "cdm_free": 4, "cdm_fixed": 3}

    rows_out = []

    for config in CONFIGS:
        print(f"  [{config}]", flush=True)
        r_line, vc_tgt, phi_n = load_family_basis(config)

        for model, fitter, scenario_key in [
            ("HMG",         fit_hmg,  ("hmg_free", "hmg_fixed")),
            ("CDM_Einasto", fit_cdm,  ("cdm_free", "cdm_fixed")),
        ]:
            for scen_tag, zfixed in zip(scenario_key, [None, 1.0]):
                label = "zeta_free" if zfixed is None else "zeta=1"
                k   = K[scen_tag]
                dof = n_wang - k
                print(f"    {model} {label} ...", end="  ", flush=True)

                chi2, extra, zeta, vc_m, phi_m = fitter(
                    r_line, vc_tgt, phi_n, rv, zv,
                    rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
                    zeta_fixed=zfixed,
                )
                chi2_nu = chi2 / dof
                print(f"chi2_nu={chi2_nu:.4f}  zeta={zeta:.4f}")

                if model == "HMG":
                    params_str = f"s={extra:.4f}"
                else:
                    lr, ls, al = extra if extra is not None else (float("nan"),)*3
                    params_str = f"lr={lr:.3f} ls={ls:.3f} al={al:.3f}"

                rows_out.append({
                    "config": config, "model": model, "scenario": label,
                    "k": k, "dof": dof,
                    "chi2": round(chi2, 4), "chi2_nu": round(chi2_nu, 6),
                    "zeta": round(zeta, 6), "params": params_str,
                })

    # ── Summary table ─────────────────────────────────────────────────────────
    print("\n\n" + "=" * 80)
    print("SUMMARY — chi2_nu per family × model × scenario")
    print("=" * 80)
    print(f"{'Family':<18} {'HMG z=1':>10} {'HMG free':>10} "
          f"{'CDM z=1':>10} {'CDM free':>10}  Winner(free)")
    print("-" * 80)
    for config in CONFIGS:
        vals = {(r["model"], r["scenario"]): r["chi2_nu"] for r in rows_out
                if r["config"] == config}
        hb = vals.get(("HMG",         "zeta=1"),    float("nan"))
        hf = vals.get(("HMG",         "zeta_free"), float("nan"))
        cb = vals.get(("CDM_Einasto", "zeta=1"),    float("nan"))
        cf = vals.get(("CDM_Einasto", "zeta_free"), float("nan"))
        win = "HMG" if hf < cf else "CDM"
        print(f"  {config:<16} {hb:>10.4f} {hf:>10.4f} {cb:>10.4f} {cf:>10.4f}  {win}")
    print("=" * 80)

    # ── Also show ζ optimum values ────────────────────────────────────────────
    print("\nOptimal zeta values (free scenario):")
    print(f"{'Family':<18} {'HMG zeta':>10} {'CDM zeta':>10}")
    print("-" * 40)
    for config in CONFIGS:
        zh = next((r["zeta"] for r in rows_out
                   if r["config"]==config and r["model"]=="HMG"
                      and r["scenario"]=="zeta_free"), float("nan"))
        zc = next((r["zeta"] for r in rows_out
                   if r["config"]==config and r["model"]=="CDM_Einasto"
                      and r["scenario"]=="zeta_free"), float("nan"))
        print(f"  {config:<16} {zh:>10.4f} {zc:>10.4f}")
    print()

    # ── Save CSV ──────────────────────────────────────────────────────────────
    out_csv = OUT_DIR / "wang_single_zeta_results.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["config", "model", "scenario",
                                            "k", "dof", "chi2", "chi2_nu",
                                            "zeta", "params"])
        w.writeheader()
        w.writerows(rows_out)
    print(f"Saved -> {out_csv}")


if __name__ == "__main__":
    main()

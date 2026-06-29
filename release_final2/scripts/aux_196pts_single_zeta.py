"""196-point dataset: 4 disc-scaling scenarios for 4 baryonic families.

Baryonic inputs (consistent with step2 canonical pipeline):
  HMG radial:   baryon_band b50 center vc_tgt   [on r_line]
  HMG v2_vert:  mc100_baryonic_radial b50        [at rv_obs]
  CDM baryonic: mc100_baryonic_radial b50        [on r_grid_mc]
  Vertical phi: mc100_baryonic_vertical b50      [at 44 obs pts]

Scenarios per family × model
--------------------------------
  A  zeta_free : zt = zk = zeta free     (k=2 HMG / k=4 CDM)  dof=194/192
  B  zeta=1    : zt = zk = 1 fixed       (k=1 HMG / k=3 CDM)  dof=195/193
  C  zt1_free  : zt=1 fixed, zk free     (k=2 HMG / k=4 CDM)  dof=194/192
  D  ztzk_free : zt free, zk free        (k=3 HMG / k=5 CDM)  dof=193/191

Scenarios A and B scale the total baryonic vc uniformly (no disc decomposition).
Scenarios C and D use McMillan analytic thin/thick surface-density fractions
to modulate the disc split: vc_N^2(zt,zk,R) = [zt*fT(R)+zk*fK(R)+fF(R)] * vc_b50^2.
At zt=zk=1 this reduces exactly to the single-zeta result (vc_b50^2).

N_total = 152 radial + 44 vertical = 196 pts.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.meta_path = [f for f in sys.meta_path if getattr(f, '__name__', '') != '_EditableFinder']

from vgrav.observations import load_observations, vertical_arrays, radial_fit_arrays
from vgrav.baryonic import build_mc100_draws, stellar_density, gas_density
from vgrav._constants import R_SUN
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
DISC_BOUNDS = (0.70, 1.30)
DATA_DIR = ROOT / "data"
OUT_DIR  = ROOT / "outputs"


# ── Disc fraction computation ──────────────────────────────────────────────────

def disc_fractions(r_arr):
    """McMillan thin/thick disc surface-density fractions at each R.

    Uses analytic McMillan stellar_density and gas_density to compute
    Sigma_thin, Sigma_thick, Sigma_gas at each R.  Returns (fT, fK) where:
      fT = Sigma_thin  / Sigma_total
      fK = Sigma_thick / Sigma_total
      fF = 1 - fT - fK  (gas + fixed components)

    At zt=zk=1: zt*fT + zk*fK + fF = 1 exactly (normalised). ✓
    Exact for the 'mcmillan' family; approximate proxy for the other 3.
    """
    R = np.asarray(r_arr, dtype=float)
    z0 = np.zeros_like(R)

    # Thin/thick scale heights (flared)
    hz_thin  = 0.39 * np.exp(0.027 * (R - R_SUN))
    hz_thick = 0.85 * np.exp(0.057 * (R - R_SUN))

    # Surface density = rho(R,0) * 2*hz for exp-sech profile
    sig_thin  = stellar_density(R, z0, thin=True)  * 2.0 * hz_thin
    sig_thick = stellar_density(R, z0, thin=False) * 2.0 * hz_thick

    # Gas surface density = gas_density(R,0) * 4*zd (sech2 profile)
    sig_hi = gas_density(R, z0, hi=True)  * 4.0 * 0.085   # HI  zd=0.085 kpc
    sig_h2 = gas_density(R, z0, hi=False) * 4.0 * 0.045   # H2  zd=0.045 kpc

    sig_tot = np.maximum(sig_thin + sig_thick + sig_hi + sig_h2, 1e-30)
    fT = sig_thin  / sig_tot
    fK = sig_thick / sig_tot
    return fT, fK


def _sc(fT, fK, zt, zk):
    """Combined scale factor: zt*fT + zk*fK + (1-fT-fK)."""
    return zt * fT + zk * fK + (1.0 - fT - fK)


# ── Utilities ──────────────────────────────────────────────────────────────────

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


# ── Load baryonic basis for a family ─────────────────────────────────────────

def load_family_basis(config: str):
    """Return (r_line, vc_tgt, phi_n, r_grid_mc, vc_n_b50) for the median draw."""
    band_path = DATA_DIR / CONFIG_BAND[config]
    r_line, band_draws = build_mc100_draws(band_path=band_path)
    _, vc_tgt, _ = band_draws[DRAW_IDX]

    vert_path = OUT_DIR / config / "mc100_baryonic_vertical.csv"
    with open(vert_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    hdr = rows[0]
    draw_cols = [i for i, h in enumerate(hdr) if h.startswith("b")]
    data_v = rows[1:-1]
    phi_n = np.array([float(r[draw_cols[DRAW_IDX]]) for r in data_v])

    rad_path = OUT_DIR / config / "mc100_baryonic_radial.csv"
    with open(rad_path, newline="", encoding="utf-8") as fh:
        rows_r = list(csv.reader(fh))
    hdr_r = rows_r[0]
    draw_cols_r = [i for i, h in enumerate(hdr_r) if h.startswith("b")]
    r_col_idx = hdr_r.index("R_kpc")
    data_r = rows_r[1:-1]
    r_grid_mc = np.array([float(r[r_col_idx]) for r in data_r])
    vc_n_b50  = np.array([float(r[draw_cols_r[DRAW_IDX]]) for r in data_r])

    return r_line, vc_tgt, phi_n, r_grid_mc, vc_n_b50


# ── Fit HMG: scenarios A/B (single zeta, no disc decomposition) ──────────────

def fit_hmg(r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
            rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
            zeta_fixed=None):
    vc_n_at_rv = np.interp(rv, r_grid_mc, vc_n_b50)

    def _call(z):
        vc_m, phi_m, s_fit = predict_hmg_common_s(
            r_line, z * vc_tgt**2, z * vc_n_at_rv**2, z * phi_n,
            rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
        )
        cr = chi2_radial(vc_m, r_line, rr, vv, ss)
        cz = chi2_vertical(phi_m, rv, zv, rv, zv, phi_obs, sig_phi, sig_z)
        return cr + cz, vc_m, phi_m, s_fit

    if zeta_fixed is not None:
        chi2, vc_m, phi_m, s_fit = _call(float(zeta_fixed))
        return chi2, s_fit, float(zeta_fixed), float(zeta_fixed), vc_m, phi_m

    def obj(z):
        try:
            return _safe(_call(z)[0])
        except Exception:
            return 1e10

    res = minimize_scalar(obj, bounds=ZETA_BOUNDS, method="bounded",
                          options={"xatol": 1e-5, "maxiter": 200})
    z = float(np.clip(res.x, *ZETA_BOUNDS))
    chi2, vc_m, phi_m, s_fit = _call(z)
    return chi2, s_fit, z, z, vc_m, phi_m   # zt=zk=z


# ── Fit HMG: scenarios C/D (zt, zk independent via McMillan fractions) ───────

def fit_hmg_ztzk(r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                 rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                 zt_fixed=None, zk_fixed=None):
    fT_line, fK_line = disc_fractions(r_line)
    fT_rv,   fK_rv   = disc_fractions(rv)
    vc_n_at_rv = np.interp(rv, r_grid_mc, vc_n_b50)

    def _call(zt, zk):
        sc_rad  = _sc(fT_line, fK_line, zt, zk)
        sc_vert = _sc(fT_rv,   fK_rv,   zt, zk)
        vc_m, phi_m, s_fit = predict_hmg_common_s(
            r_line,
            sc_rad  * vc_tgt**2,
            sc_vert * vc_n_at_rv**2,
            sc_vert * phi_n,
            rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
        )
        cr = chi2_radial(vc_m, r_line, rr, vv, ss)
        cz = chi2_vertical(phi_m, rv, zv, rv, zv, phi_obs, sig_phi, sig_z)
        return cr + cz, vc_m, phi_m, s_fit

    # Scenario C: zt=1 fixed, zk free
    if zt_fixed is not None and zk_fixed is None:
        zt = float(zt_fixed)
        def obj_zk(zk):
            try:
                return _safe(_call(zt, zk)[0])
            except Exception:
                return 1e10
        res = minimize_scalar(obj_zk, bounds=DISC_BOUNDS, method="bounded",
                              options={"xatol": 1e-5, "maxiter": 200})
        zk = float(np.clip(res.x, *DISC_BOUNDS))
        chi2, vc_m, phi_m, s_fit = _call(zt, zk)
        return chi2, s_fit, zt, zk, vc_m, phi_m

    # Scenario D: both zt and zk free
    def obj2(p):
        try:
            return _safe(_call(float(p[0]), float(p[1]))[0])
        except Exception:
            return 1e10

    starts2 = [
        [1.0, 1.0], [0.9, 1.0], [1.0, 0.9], [1.1, 1.0], [1.0, 1.1],
        [0.8, 1.2], [1.2, 0.8], [0.9, 0.9], [1.1, 1.1], [0.85, 1.15],
    ]
    best = _multistart(obj2, starts2, [DISC_BOUNDS, DISC_BOUNDS])
    if best is None:
        return fit_hmg_ztzk(r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                            rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                            zt_fixed=1.0)
    zt_opt = float(np.clip(best.x[0], *DISC_BOUNDS))
    zk_opt = float(np.clip(best.x[1], *DISC_BOUNDS))
    chi2, vc_m, phi_m, s_fit = _call(zt_opt, zk_opt)
    return chi2, s_fit, zt_opt, zk_opt, vc_m, phi_m


# ── Fit CDM: scenarios A/B (single zeta) ─────────────────────────────────────

def fit_cdm(r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
            rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
            zeta_fixed=None):

    def _obj3(p, zeta):
        lr, ls, al = p
        vc_n = np.sqrt(np.maximum(zeta, 0.0)) * vc_n_b50
        phi  = zeta * phi_n
        try:
            rho_s, rs, al_ = einasto_density_from_local(lr, ls, al)
            if not (np.isfinite(rho_s) and 0 < rho_s < 1e20):
                return 1e10
            chi2, _, _ = _cdm_score(
                r_grid_mc, vc_n, phi, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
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
        return (1e10, None) if best is None else (best.fun, best.x)

    def _eval(zeta, theta):
        lr, ls, al = theta
        vc_n = np.sqrt(np.maximum(zeta, 0.0)) * vc_n_b50
        phi  = zeta * phi_n
        rho_s, rs, al_ = einasto_density_from_local(lr, ls, al)
        chi2, vc_m, phi_m = _cdm_score(
            r_grid_mc, vc_n, phi, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
            lambda r: einasto_mass(r, rho_s, rs, al_),
        )
        return chi2, theta, vc_m, phi_m

    if zeta_fixed is not None:
        z = float(zeta_fixed)
        _, theta = _best3(z)
        if theta is None:
            return 1e10, None, z, z, None, None
        chi2, theta, vc_m, phi_m = _eval(z, theta)
        return chi2, theta, z, z, vc_m, phi_m

    # Zeta free: 4D joint optimization
    _, theta0 = _best3(1.0)
    if theta0 is None:
        theta0 = np.array([-0.27, 0.99, 0.97])
    lr0, ls0, al0 = theta0

    def obj4(p):
        zeta, lr, ls, al = p
        return _obj3([lr, ls, al], zeta)

    bounds4 = [ZETA_BOUNDS, (-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)]
    starts4 = [
        [1.0,  lr0, ls0, al0], [0.9, lr0, ls0, al0], [1.1, lr0, ls0, al0],
        [0.85, lr0, ls0, al0], [1.15, lr0, ls0, al0],
        [0.8,  lr0, ls0, max(al0, 2.0)], [1.2, lr0, ls0, min(al0, 1.5)],
        [0.7,  lr0, ls0, al0], [1.0, -0.27, 0.99, 0.97],
        [0.9,  -0.14, 0.92, 2.0],
    ]
    res4 = _multistart(obj4, starts4, bounds4)
    if res4 is None:
        return fit_cdm(r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                       rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                       zeta_fixed=1.0)
    z = float(np.clip(res4.x[0], *ZETA_BOUNDS))
    theta = res4.x[1:]
    chi2, theta, vc_m, phi_m = _eval(z, theta)
    return chi2, theta, z, z, vc_m, phi_m


# ── Fit CDM: scenarios C/D (zt, zk independent) ───────────────────────────────

def fit_cdm_ztzk(r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                 rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                 zt_fixed=None, zk_fixed=None):
    fT_grid, fK_grid = disc_fractions(r_grid_mc)
    fT_rv,   fK_rv   = disc_fractions(rv)

    def _vc_n(zt, zk):
        sc = _sc(fT_grid, fK_grid, zt, zk)
        return np.sqrt(np.maximum(sc, 0.0)) * vc_n_b50

    def _phi(zt, zk):
        return _sc(fT_rv, fK_rv, zt, zk) * phi_n

    def _obj3(p, zt, zk):
        lr, ls, al = p
        vc_n = _vc_n(zt, zk)
        phi  = _phi(zt, zk)
        try:
            rho_s, rs, al_ = einasto_density_from_local(lr, ls, al)
            if not (np.isfinite(rho_s) and 0 < rho_s < 1e20):
                return 1e10
            chi2, _, _ = _cdm_score(
                r_grid_mc, vc_n, phi, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                lambda r: einasto_mass(r, rho_s, rs, al_),
            )
            return _safe(chi2)
        except Exception:
            return 1e10

    starts3 = [[-0.27, 0.99, 0.97], [-0.14, 0.92, 2.0],
                [-0.30, 1.20, 1.5],  [-0.06, 0.94, 2.0],
                [-0.50, 1.50, 0.8]]
    bounds3 = [(-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)]

    def _best3(zt, zk):
        best = _multistart(lambda p: _obj3(p, zt, zk), starts3, bounds3)
        return (1e10, None) if best is None else (best.fun, best.x)

    def _eval(zt, zk, theta):
        lr, ls, al = theta
        vc_n = _vc_n(zt, zk)
        phi  = _phi(zt, zk)
        rho_s, rs, al_ = einasto_density_from_local(lr, ls, al)
        chi2, vc_m, phi_m = _cdm_score(
            r_grid_mc, vc_n, phi, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
            lambda r: einasto_mass(r, rho_s, rs, al_),
        )
        return chi2, theta, vc_m, phi_m

    # Scenario C: zt=1 fixed, zk free → 4D joint (zk, lr, ls, al)
    if zt_fixed is not None and zk_fixed is None:
        zt = float(zt_fixed)
        _, theta0 = _best3(zt, 1.0)
        if theta0 is None:
            theta0 = np.array([-0.27, 0.99, 0.97])
        lr0, ls0, al0 = theta0

        def obj4_c(p):
            zk, lr, ls, al = p
            return _obj3([lr, ls, al], zt, float(zk))

        bounds4_c = [DISC_BOUNDS, (-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)]
        starts4_c = [
            [1.0, lr0, ls0, al0], [0.9, lr0, ls0, al0], [1.1, lr0, ls0, al0],
            [0.85, lr0, ls0, al0], [1.15, lr0, ls0, al0], [0.7, lr0, ls0, al0],
            [1.3, lr0, ls0, al0], [1.0, -0.27, 0.99, 0.97],
        ]
        res = _multistart(obj4_c, starts4_c, bounds4_c)
        if res is None:
            _, theta_fb = _best3(zt, 1.0)
            if theta_fb is None:
                return 1e10, None, zt, 1.0, None, None
            chi2, theta_fb, vc_m, phi_m = _eval(zt, 1.0, theta_fb)
            return chi2, theta_fb, zt, 1.0, vc_m, phi_m
        zk_opt = float(np.clip(res.x[0], *DISC_BOUNDS))
        chi2, theta, vc_m, phi_m = _eval(zt, zk_opt, res.x[1:])
        return chi2, theta, zt, zk_opt, vc_m, phi_m

    # Scenario D: both zt and zk free → 5D joint (zt, zk, lr, ls, al)
    _, theta0 = _best3(1.0, 1.0)
    if theta0 is None:
        theta0 = np.array([-0.27, 0.99, 0.97])
    lr0, ls0, al0 = theta0

    def obj5(p):
        zt, zk, lr, ls, al = p
        return _obj3([lr, ls, al], float(zt), float(zk))

    bounds5 = [DISC_BOUNDS, DISC_BOUNDS, (-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)]
    starts5 = [
        [1.0, 1.0, lr0, ls0, al0], [0.9, 1.0, lr0, ls0, al0],
        [1.0, 0.9, lr0, ls0, al0], [1.1, 1.0, lr0, ls0, al0],
        [1.0, 1.1, lr0, ls0, al0], [0.9, 0.9, lr0, ls0, al0],
        [1.1, 1.1, lr0, ls0, al0], [0.85, 1.15, lr0, ls0, al0],
        [1.0, 1.0, -0.14, 0.92, 2.0], [0.9, 1.0, -0.27, 0.99, 0.97],
    ]
    res5 = _multistart(obj5, starts5, bounds5)
    if res5 is None:
        return fit_cdm_ztzk(r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                            rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                            zt_fixed=1.0)
    zt_opt = float(np.clip(res5.x[0], *DISC_BOUNDS))
    zk_opt = float(np.clip(res5.x[1], *DISC_BOUNDS))
    chi2, theta, vc_m, phi_m = _eval(zt_opt, zk_opt, res5.x[2:])
    return chi2, theta, zt_opt, zk_opt, vc_m, phi_m


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    rr, vv, ss = radial_fit_arrays(
        chi2_catalog_path=DATA_DIR / "fig2_observational_catalog.csv"
    )
    _rot, vert = load_observations()
    rv, zv, phi_obs, sig_phi, sig_z = vertical_arrays(vert=vert)
    n_total = len(rr) + len(rv)

    print("=== 196-point dataset: 4 disc-scaling scenarios for 4 baryonic families ===")
    print(f"Data: {len(rr)} radial + {len(rv)} vertical = {n_total} pts")
    print(f"Zeta/disc bounds: {ZETA_BOUNDS}  draw: b{DRAW_IDX+1} (median)")
    print("Scenarios: A=zeta_free  B=zeta=1  C=zt=1/zk_free  D=zt+zk_free")
    print("(C and D use McMillan disc fractions as proxy for thin/thick split)\n")

    # k values per scenario per model
    K = {
        "HMG":         {"A": 2, "B": 1, "C": 2, "D": 3},
        "CDM_Einasto": {"A": 4, "B": 3, "C": 4, "D": 5},
    }

    rows_out = []

    for config in CONFIGS:
        print(f"  [{config}]", flush=True)
        r_line, vc_tgt, phi_n, r_grid_mc, vc_n_b50 = load_family_basis(config)

        for model in ["HMG", "CDM_Einasto"]:
            for scen in ["A", "B", "C", "D"]:
                k = K[model][scen]
                dof = n_total - k

                # Choose fitter and kwargs
                if scen == "A":
                    label = "zeta_free"
                    if model == "HMG":
                        chi2, extra, zt, zk, vc_m, phi_m = fit_hmg(
                            r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                            rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                            zeta_fixed=None)
                    else:
                        chi2, extra, zt, zk, vc_m, phi_m = fit_cdm(
                            r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                            rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                            zeta_fixed=None)
                elif scen == "B":
                    label = "zeta=1"
                    if model == "HMG":
                        chi2, extra, zt, zk, vc_m, phi_m = fit_hmg(
                            r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                            rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                            zeta_fixed=1.0)
                    else:
                        chi2, extra, zt, zk, vc_m, phi_m = fit_cdm(
                            r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                            rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                            zeta_fixed=1.0)
                elif scen == "C":
                    label = "zt=1_zk_free"
                    if model == "HMG":
                        chi2, extra, zt, zk, vc_m, phi_m = fit_hmg_ztzk(
                            r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                            rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                            zt_fixed=1.0)
                    else:
                        chi2, extra, zt, zk, vc_m, phi_m = fit_cdm_ztzk(
                            r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                            rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                            zt_fixed=1.0)
                else:  # D
                    label = "ztzk_free"
                    if model == "HMG":
                        chi2, extra, zt, zk, vc_m, phi_m = fit_hmg_ztzk(
                            r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                            rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z)
                    else:
                        chi2, extra, zt, zk, vc_m, phi_m = fit_cdm_ztzk(
                            r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                            rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z)

                chi2_nu = chi2 / dof
                print(f"    {model} scen-{scen} ({label:14s}) ...", end="  ", flush=True)
                print(f"chi2_nu={chi2_nu:.4f}  zt={zt:.4f} zk={zk:.4f}")

                if model == "HMG":
                    params_str = f"s={extra:.4f}"
                else:
                    lr, ls, al = extra if extra is not None else (float("nan"),)*3
                    params_str = f"lr={lr:.3f} ls={ls:.3f} al={al:.3f}"

                rows_out.append({
                    "config": config, "model": model, "scenario": label,
                    "k": k, "dof": dof,
                    "chi2": round(chi2, 4), "chi2_nu": round(chi2_nu, 6),
                    "zt": round(zt, 6), "zk": round(zk, 6), "params": params_str,
                })

    # ── Summary table ─────────────────────────────────────────────────────────
    print("\n\n" + "=" * 96)
    print("SUMMARY -- chi2_nu per family x model x scenario")
    print("=" * 96)
    scens = ["zeta=1", "zeta_free", "zt=1_zk_free", "ztzk_free"]
    print(f"{'Family':<18}", end="")
    for model in ["HMG", "CDM_Einasto"]:
        for s in scens:
            print(f"  {model[:3]}-{s[:6]:>6}", end="")
    print()
    print("-" * 96)
    for config in CONFIGS:
        print(f"  {config:<16}", end="")
        for model in ["HMG", "CDM_Einasto"]:
            for s in scens:
                v = next((r["chi2_nu"] for r in rows_out
                          if r["config"]==config and r["model"]==model
                             and r["scenario"]==s), float("nan"))
                print(f"  {v:10.4f}", end="")
        print()
    print("=" * 96)

    print("\nOptimal (zt, zk) per scenario C and D:")
    print(f"{'Family':<18} {'HMG-C zt':>9} {'HMG-C zk':>9} {'HMG-D zt':>9} "
          f"{'HMG-D zk':>9} {'CDM-C zt':>9} {'CDM-C zk':>9} "
          f"{'CDM-D zt':>9} {'CDM-D zk':>9}")
    print("-" * 96)
    for config in CONFIGS:
        print(f"  {config:<16}", end="")
        for model in ["HMG", "CDM_Einasto"]:
            for s in ["zt=1_zk_free", "ztzk_free"]:
                row = next((r for r in rows_out if r["config"]==config
                            and r["model"]==model and r["scenario"]==s), None)
                zt = row["zt"] if row else float("nan")
                zk = row["zk"] if row else float("nan")
                print(f"  {zt:9.4f} {zk:9.4f}", end="")
        print()
    print()

    # ── Save CSV ──────────────────────────────────────────────────────────────
    out_csv = OUT_DIR / "196pts_all_scenarios_results.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["config", "model", "scenario",
                                            "k", "dof", "chi2", "chi2_nu",
                                            "zt", "zk", "params"])
        w.writeheader()
        w.writerows(rows_out)
    print(f"Saved -> {out_csv}")


if __name__ == "__main__":
    main()

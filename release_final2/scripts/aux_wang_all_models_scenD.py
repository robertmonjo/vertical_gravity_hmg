"""Wang 78-pt, ALL gravity models, Scenario D (zt+zk both free).

Models (same as Table 2 / tab:extendedmodels):
  baryonic        n=0 → n_D=2
  qumond_simple   n=0 → n_D=2   (algebraic proxy)
  qumond_standard n=0 → n_D=2
  qumond_mls      n=0 → n_D=2
  veg_fixed       n=0 → n_D=2
  veg_free        n=1 → n_D=3
  fr_screened     n=2 → n_D=4
  refracted       n=2 → n_D=4
  cdm_nfw         n=2 → n_D=4
  cdm_einasto     n=3 → n_D=5
  hmg             n=1 → n_D=3
  stvg            n=2 → "--"  (needs full 3-D baryonic reconstruction)

For nu-proxy models (QUMOND/VEG/f(R)/ReG):
  vc_n_sc  = sqrt(sc_rad(zt,zk))  * vc_n_b50    on r_grid
  phi_n_sc = sc_vert(zt,zk)       * phi_n        at obs pts
Then apply the nu-function to the scaled baryonic field.
This correctly propagates the disc scaling through the interpolation function.

Outputs:
  outputs/wang78_all_models_scenD.csv
"""
from __future__ import annotations

import csv
import math
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav.observations import load_observations, vertical_arrays
from vgrav.baryonic import build_mc100_draws, stellar_density, gas_density
from vgrav._constants import R_SUN, A0_KMS2_PER_KPC, A_EG_FIXED
from vgrav.models import (
    predict_hmg_common_s, _cdm_score,
    einasto_density_from_local, einasto_mass,
    nfw_density_from_local, nfw_mass, spherical_vc_and_phi,
    nu_mond, nu_fr, nu_rg, nu_eg,
    predict_mond_proxy, predict_nu_proxy,
)
from vgrav.chi2 import chi2_radial, chi2_vertical

# ── Constants ──────────────────────────────────────────────────────────────────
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

# Model: (display_name, n_gravity, n_D)
MODELS = [
    ("baryonic",   0, 2),
    ("qumond_simple",   0, 2),
    ("qumond_standard", 0, 2),
    ("qumond_mls",      0, 2),
    ("veg_fixed",  0, 2),
    ("veg_free",   1, 3),
    ("fr_screened",    2, 4),
    ("refracted_gravity", 2, 4),
    ("cdm_nfw",    2, 4),
    ("cdm_einasto", 3, 5),
    ("hmg",        1, 3),
    ("stvg",       2, None),   # None = skip (needs 3D recon)
]


# ── Disc fractions ─────────────────────────────────────────────────────────────

def disc_fractions(r_arr):
    R  = np.asarray(r_arr, dtype=float)
    z0 = np.zeros_like(R)
    hz_thin  = 0.39 * np.exp(0.027 * (R - R_SUN))
    hz_thick = 0.85 * np.exp(0.057 * (R - R_SUN))
    st = stellar_density(R, z0, thin=True)  * 2.0 * hz_thin
    sk = stellar_density(R, z0, thin=False) * 2.0 * hz_thick
    shi = gas_density(R, z0, hi=True)  * 4.0 * 0.085
    sh2 = gas_density(R, z0, hi=False) * 4.0 * 0.045
    tot = np.maximum(st + sk + shi + sh2, 1e-30)
    return st / tot, sk / tot


def _sc(fT, fK, zt, zk):
    return zt * fT + zk * fK + (1.0 - fT - fK)


def _safe(v):
    return float(v) if np.isfinite(v) else 1e10


def _multistart(obj, starts, bounds, method="L-BFGS-B"):
    best = None
    for x0 in starts:
        try:
            r = minimize(obj, x0, method=method, bounds=bounds,
                         options={"maxiter": 800, "ftol": 1e-12})
            if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
                best = r
        except Exception:
            pass
    return best


# ── Data loading ───────────────────────────────────────────────────────────────

def load_wang_radial():
    rr, vv, ss = [], [], []
    with open(DATA_DIR / "wang2026_rotation_curve.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rr.append(float(row["R_kpc"]))
            vv.append(float(row["vc_kms"]))
            ss.append(float(row["sigma_total_kms"]))
    return np.array(rr), np.array(vv), np.array(ss)


def load_family_basis(config: str):
    r_line, draws = build_mc100_draws(band_path=DATA_DIR / CONFIG_BAND[config])
    _, vc_tgt, _ = draws[DRAW_IDX]

    p_vert = OUT_DIR / config / "mc100_baryonic_vertical.csv"
    with open(p_vert, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    dc = [i for i, h in enumerate(rows[0]) if h.startswith("b")]
    phi_n = np.array([float(r[dc[DRAW_IDX]]) for r in rows[1:-1]])

    p_rad = OUT_DIR / config / "mc100_baryonic_radial.csv"
    with open(p_rad, newline="", encoding="utf-8") as fh:
        rows_r = list(csv.reader(fh))
    hdr_r = rows_r[0]
    dc_r  = [i for i, h in enumerate(hdr_r) if h.startswith("b")]
    rc    = hdr_r.index("R_kpc")
    r_grid_mc = np.array([float(r[rc]) for r in rows_r[1:-1]])
    vc_n_b50  = np.array([float(r[dc_r[DRAW_IDX]]) for r in rows_r[1:-1]])

    return r_line, vc_tgt, phi_n, r_grid_mc, vc_n_b50


# ── Scaled baryonic inputs ──────────────────────────────────────────────────────

def scaled_inputs(r_grid, vc_n_b50, phi_n, rv, zt, zk):
    fT_g, fK_g = disc_fractions(r_grid)
    fT_v, fK_v = disc_fractions(rv)
    sc_r = _sc(fT_g, fK_g, zt, zk)
    sc_v = _sc(fT_v, fK_v, zt, zk)
    return np.sqrt(np.maximum(sc_r, 0.0)) * vc_n_b50, sc_v * phi_n


# ── Fit functions per model ────────────────────────────────────────────────────

def _chi2_full(vc_m, phi_m, r_grid, rr, vv, ss, rv, zv, phi_obs, sig_phi, sig_z):
    return (chi2_radial(vc_m, r_grid, rr, vv, ss)
            + chi2_vertical(phi_m, rv, zv, rv, zv, phi_obs, sig_phi, sig_z))


def fit_baryonic(r_grid, vc_n_b50, phi_n, rv, zv, rr, vv, ss,
                 phi_obs, sig_phi, sig_z):
    fT_g, fK_g = disc_fractions(r_grid)
    fT_v, fK_v = disc_fractions(rv)

    def obj(p):
        zt, zk = float(p[0]), float(p[1])
        sc_r = _sc(fT_g, fK_g, zt, zk)
        sc_v = _sc(fT_v, fK_v, zt, zk)
        vc_m  = np.sqrt(np.maximum(sc_r, 0.0)) * vc_n_b50
        phi_m = sc_v * phi_n
        return _safe(_chi2_full(vc_m, phi_m, r_grid, rr, vv, ss,
                                 rv, zv, phi_obs, sig_phi, sig_z))

    starts = [[1.0, 1.0], [0.9, 1.0], [1.0, 0.9], [1.1, 1.0],
              [1.0, 1.1], [0.8, 1.2], [1.2, 0.8], [0.9, 0.9]]
    best = _multistart(obj, starts, [DISC_BOUNDS, DISC_BOUNDS])
    if best is None:
        return float("nan"), float("nan"), float("nan")
    zt, zk = float(np.clip(best.x[0], *DISC_BOUNDS)), float(np.clip(best.x[1], *DISC_BOUNDS))
    return best.fun, zt, zk


def fit_qumond(r_grid, vc_n_b50, phi_n, rv, zv, rr, vv, ss,
               phi_obs, sig_phi, sig_z, kind: str):
    fT_g, fK_g = disc_fractions(r_grid)
    fT_v, fK_v = disc_fractions(rv)

    def obj(p):
        zt, zk = float(p[0]), float(p[1])
        vc_sc, phi_sc = scaled_inputs(r_grid, vc_n_b50, phi_n, rv, zt, zk)
        vc_m, phi_m = predict_mond_proxy(r_grid, vc_sc, phi_sc, rv, kind)
        return _safe(_chi2_full(vc_m, phi_m, r_grid, rr, vv, ss,
                                 rv, zv, phi_obs, sig_phi, sig_z))

    starts = [[1.0, 1.0], [0.9, 1.0], [1.0, 0.9], [1.1, 1.0], [1.0, 1.1],
              [0.8, 1.2], [1.2, 0.8], [0.9, 0.9], [0.7, 1.0], [1.0, 0.7]]
    best = _multistart(obj, starts, [DISC_BOUNDS, DISC_BOUNDS])
    if best is None:
        return float("nan"), float("nan"), float("nan")
    zt, zk = float(np.clip(best.x[0], *DISC_BOUNDS)), float(np.clip(best.x[1], *DISC_BOUNDS))
    return best.fun, zt, zk


def fit_veg_fixed(r_grid, vc_n_b50, phi_n, rv, zv, rr, vv, ss,
                  phi_obs, sig_phi, sig_z):
    def obj(p):
        vc_sc, phi_sc = scaled_inputs(r_grid, vc_n_b50, phi_n, rv, float(p[0]), float(p[1]))
        g_n = vc_sc ** 2 / np.maximum(r_grid, 1e-8)
        nu = nu_eg(g_n, A_EG_FIXED)
        vc_m = np.sqrt(np.maximum(nu * vc_sc ** 2, 0.0))
        nu_obs = np.interp(rv, r_grid, nu, left=nu[0], right=nu[-1])
        phi_m = nu_obs * phi_sc
        return _safe(_chi2_full(vc_m, phi_m, r_grid, rr, vv, ss,
                                 rv, zv, phi_obs, sig_phi, sig_z))

    starts = [[1.0, 1.0], [0.9, 1.0], [1.0, 0.9], [1.1, 1.0], [1.0, 1.1],
              [0.8, 1.2], [1.2, 0.8], [0.7, 1.0], [1.0, 0.7]]
    best = _multistart(obj, starts, [DISC_BOUNDS, DISC_BOUNDS])
    if best is None:
        return float("nan"), float("nan"), float("nan")
    zt, zk = float(np.clip(best.x[0], *DISC_BOUNDS)), float(np.clip(best.x[1], *DISC_BOUNDS))
    return best.fun, zt, zk


def fit_veg_free(r_grid, vc_n_b50, phi_n, rv, zv, rr, vv, ss,
                 phi_obs, sig_phi, sig_z):
    # Parameters: (log_a_EG, zt, zk)
    def obj(p):
        a_eg = math.exp(float(p[0]))
        vc_sc, phi_sc = scaled_inputs(r_grid, vc_n_b50, phi_n, rv, float(p[1]), float(p[2]))
        g_n = vc_sc ** 2 / np.maximum(r_grid, 1e-8)
        nu = nu_eg(g_n, a_eg)
        vc_m = np.sqrt(np.maximum(nu * vc_sc ** 2, 0.0))
        nu_obs = np.interp(rv, r_grid, nu, left=nu[0], right=nu[-1])
        phi_m = nu_obs * phi_sc
        return _safe(_chi2_full(vc_m, phi_m, r_grid, rr, vv, ss,
                                 rv, zv, phi_obs, sig_phi, sig_z))

    log_a0 = math.log(A_EG_FIXED)
    bounds3 = [(math.log(10.0), math.log(50000.0)), DISC_BOUNDS, DISC_BOUNDS]
    starts = [[log_a0, 1.0, 1.0], [log_a0, 0.9, 1.0], [log_a0, 1.0, 0.9],
              [log_a0+1, 1.0, 1.0], [log_a0-1, 1.0, 1.0],
              [log_a0, 1.1, 1.0], [log_a0, 1.0, 1.1]]
    best = _multistart(obj, starts, bounds3)
    if best is None:
        return float("nan"), float("nan"), float("nan")
    zt = float(np.clip(best.x[1], *DISC_BOUNDS))
    zk = float(np.clip(best.x[2], *DISC_BOUNDS))
    return best.fun, zt, zk


def fit_fr_screened(r_grid, vc_n_b50, phi_n, rv, zv, rr, vv, ss,
                    phi_obs, sig_phi, sig_z):
    # Parameters: (delta_sc, xc, zt, zk) — n=4
    def obj(p):
        d, xc, zt, zk = float(p[0]), float(p[1]), float(p[2]), float(p[3])
        if d <= 0 or xc <= 1e-3:
            return 1e10
        vc_sc, phi_sc = scaled_inputs(r_grid, vc_n_b50, phi_n, rv, zt, zk)
        g_n = vc_sc ** 2 / np.maximum(r_grid, 1e-8)
        x_n = g_n / A0_KMS2_PER_KPC
        nu = nu_fr(x_n, d, xc)
        vc_m = np.sqrt(np.maximum(nu * vc_sc ** 2, 0.0))
        nu_obs = np.interp(rv, r_grid, nu, left=nu[0], right=nu[-1])
        phi_m = nu_obs * phi_sc
        return _safe(_chi2_full(vc_m, phi_m, r_grid, rr, vv, ss,
                                 rv, zv, phi_obs, sig_phi, sig_z))

    bounds4 = [(1e-3, 20.0), (1e-3, 50.0), DISC_BOUNDS, DISC_BOUNDS]
    starts = [[0.33, 1.0, 1.0, 1.0], [0.5, 2.0, 1.0, 1.0],
              [0.2, 0.5, 1.0, 1.0],  [1.0, 3.0, 1.0, 1.0],
              [0.33, 1.0, 0.9, 1.0], [0.33, 1.0, 1.0, 0.9],
              [0.33, 1.0, 1.1, 1.0], [0.5, 2.0, 0.9, 0.9]]
    best = _multistart(obj, starts, bounds4)
    if best is None:
        return float("nan"), float("nan"), float("nan")
    zt = float(np.clip(best.x[2], *DISC_BOUNDS))
    zk = float(np.clip(best.x[3], *DISC_BOUNDS))
    return best.fun, zt, zk


def fit_refracted(r_grid, vc_n_b50, phi_n, rv, zv, rr, vv, ss,
                  phi_obs, sig_phi, sig_z):
    # Parameters: (epsilon_inf, xc, zt, zk) — n=4
    def obj(p):
        ei, xc, zt, zk = float(p[0]), float(p[1]), float(p[2]), float(p[3])
        if ei <= 0 or ei >= 1 or xc <= 1e-3:
            return 1e10
        vc_sc, phi_sc = scaled_inputs(r_grid, vc_n_b50, phi_n, rv, zt, zk)
        g_n = vc_sc ** 2 / np.maximum(r_grid, 1e-8)
        x_n = g_n / A0_KMS2_PER_KPC
        nu = nu_rg(x_n, ei, xc)
        vc_m = np.sqrt(np.maximum(nu * vc_sc ** 2, 0.0))
        nu_obs = np.interp(rv, r_grid, nu, left=nu[0], right=nu[-1])
        phi_m = nu_obs * phi_sc
        return _safe(_chi2_full(vc_m, phi_m, r_grid, rr, vv, ss,
                                 rv, zv, phi_obs, sig_phi, sig_z))

    bounds4 = [(1e-4, 1.0-1e-4), (1e-3, 50.0), DISC_BOUNDS, DISC_BOUNDS]
    starts = [[0.18, 0.7, 1.0, 1.0], [0.3, 1.0, 1.0, 1.0],
              [0.1, 0.5, 1.0, 1.0],  [0.5, 2.0, 1.0, 1.0],
              [0.18, 0.7, 0.9, 1.0], [0.18, 0.7, 1.0, 0.9],
              [0.3, 1.0, 0.9, 0.9],  [0.3, 1.0, 1.1, 1.1]]
    best = _multistart(obj, starts, bounds4)
    if best is None:
        return float("nan"), float("nan"), float("nan")
    zt = float(np.clip(best.x[2], *DISC_BOUNDS))
    zk = float(np.clip(best.x[3], *DISC_BOUNDS))
    return best.fun, zt, zk


def fit_cdm_nfw(r_grid, vc_n_b50, phi_n, rv, zv, rr, vv, ss,
                phi_obs, sig_phi, sig_z):
    # Parameters: (log10_rho, log10_rs, zt, zk) — n=4
    def obj(p):
        lr, ls, zt, zk = float(p[0]), float(p[1]), float(p[2]), float(p[3])
        vc_sc, phi_sc = scaled_inputs(r_grid, vc_n_b50, phi_n, rv, zt, zk)
        try:
            rho_s, rs = nfw_density_from_local(lr, ls)
            if not (np.isfinite(rho_s) and 0 < rho_s < 1e20):
                return 1e10
            chi2, _, _ = _cdm_score(
                r_grid, vc_sc, phi_sc, rv, zv, rr, vv, ss,
                phi_obs, sig_phi, sig_z,
                lambda r: nfw_mass(r, rho_s, rs),
            )
            return _safe(chi2)
        except Exception:
            return 1e10

    starts3 = [[-0.46, 1.24], [-0.50, 1.0], [-0.30, 1.5], [-0.60, 0.8]]
    bounds4  = [(-3.0, 1.0), (0.0, 2.3), DISC_BOUNDS, DISC_BOUNDS]

    # Pre-warm theta at (1,1)
    best3 = _multistart(lambda p: obj([p[0], p[1], 1.0, 1.0]),
                        starts3, [(-3.0, 1.0), (0.0, 2.3)])
    t0 = best3.x if best3 is not None else np.array([-0.46, 1.24])

    starts = [[t0[0], t0[1], 1.0, 1.0], [t0[0], t0[1], 0.9, 1.0],
              [t0[0], t0[1], 1.0, 0.9], [t0[0], t0[1], 1.1, 1.0],
              [t0[0], t0[1], 1.0, 1.1], [t0[0], t0[1], 0.8, 1.2],
              [t0[0], t0[1], 1.2, 0.8], [t0[0], t0[1], 0.7, 1.3]]
    best = _multistart(obj, starts, bounds4)
    if best is None:
        return float("nan"), float("nan"), float("nan")
    zt = float(np.clip(best.x[2], *DISC_BOUNDS))
    zk = float(np.clip(best.x[3], *DISC_BOUNDS))
    return best.fun, zt, zk


def fit_cdm_einasto(r_line, vc_tgt, r_grid, vc_n_b50, phi_n, rv, zv, rr, vv, ss,
                    phi_obs, sig_phi, sig_z):
    """CDM-Einasto Scenario D (zt+zk free), same as aux_wang_scenD.py."""
    fT_g, fK_g = disc_fractions(r_grid)
    fT_v, fK_v = disc_fractions(rv)

    def _vc_n(zt, zk):
        return np.sqrt(np.maximum(_sc(fT_g, fK_g, zt, zk), 0.0)) * vc_n_b50

    def _phi(zt, zk):
        return _sc(fT_v, fK_v, zt, zk) * phi_n

    def _obj3(p, zt, zk):
        lr, ls, al = p
        try:
            rho_s, rs, al_ = einasto_density_from_local(lr, ls, al)
            if not (np.isfinite(rho_s) and 0 < rho_s < 1e20):
                return 1e10
            chi2, _, _ = _cdm_score(
                r_grid, _vc_n(zt, zk), _phi(zt, zk),
                rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                lambda r: einasto_mass(r, rho_s, rs, al_),
            )
            return _safe(chi2)
        except Exception:
            return 1e10

    starts3 = [[-0.27, 0.99, 0.97], [-0.14, 0.92, 2.0],
                [-0.30, 1.20, 1.5],  [-0.06, 0.94, 2.0], [-0.50, 1.50, 0.8]]
    b3 = [(-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)]
    best3 = _multistart(lambda p: _obj3(p, 1.0, 1.0), starts3, b3)
    lr0, ls0, al0 = (best3.x if best3 is not None else np.array([-0.27, 0.99, 0.97]))

    def obj5(p):
        return _obj3([p[2], p[3], p[4]], float(p[0]), float(p[1]))

    b5 = [DISC_BOUNDS, DISC_BOUNDS, (-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)]
    starts5 = [
        [1.0, 1.0, lr0, ls0, al0], [0.9, 1.0, lr0, ls0, al0],
        [1.0, 0.9, lr0, ls0, al0], [1.1, 1.0, lr0, ls0, al0],
        [1.0, 1.1, lr0, ls0, al0], [0.9, 0.9, lr0, ls0, al0],
        [0.8, 1.2, lr0, ls0, al0], [1.2, 0.8, lr0, ls0, al0],
        [0.7, 1.3, lr0, ls0, al0], [1.0, 0.7, lr0, ls0, al0],
        [1.3, 1.0, lr0, ls0, al0], [1.0, 1.3, lr0, ls0, al0],
        [1.0, 1.0, -0.14, 0.92, 2.0],
    ]
    best5 = _multistart(obj5, starts5, b5)
    if best5 is None:
        return float("nan"), float("nan"), float("nan")
    zt = float(np.clip(best5.x[0], *DISC_BOUNDS))
    zk = float(np.clip(best5.x[1], *DISC_BOUNDS))
    return best5.fun, zt, zk


def fit_hmg(r_line, vc_tgt, r_grid, vc_n_b50, phi_n, rv, zv, rr, vv, ss,
            phi_obs, sig_phi, sig_z):
    """HMG Scenario D (zt+zk free)."""
    fT_line, fK_line = disc_fractions(r_line)
    fT_rv,   fK_rv   = disc_fractions(rv)
    vc_n_at_rv = np.interp(rv, r_grid, vc_n_b50)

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
        [0.8, 1.2], [1.2, 0.8], [0.9, 0.9], [1.1, 1.1], [0.7, 1.3],
        [1.3, 0.7], [1.3, 1.0], [1.0, 1.3], [0.7, 1.0], [1.0, 0.7],
    ]
    best = _multistart(obj, starts, [DISC_BOUNDS, DISC_BOUNDS])
    if best is None:
        return float("nan"), float("nan"), float("nan")
    zt = float(np.clip(best.x[0], *DISC_BOUNDS))
    zk = float(np.clip(best.x[1], *DISC_BOUNDS))
    chi2, _ = _call(zt, zk)
    return chi2, zt, zk


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    rr_w, vv_w, ss_w = load_wang_radial()
    _rot, vert = load_observations()
    rv, zv, phi_obs, sig_phi, sig_z = vertical_arrays(vert=vert)
    N = len(rr_w) + len(rv)

    print(f"Wang all-models Scenario D: {len(rr_w)} radial + {len(rv)} vertical = {N} pts")
    print(f"DISC_BOUNDS = {DISC_BOUNDS}   b50 draw\n")

    rows = []
    for config in CONFIGS:
        print(f"\n[{config}]", flush=True)
        r_line, vc_tgt, phi_n, r_grid, vc_n_b50 = load_family_basis(config)

        for model_key, n_grav, n_D in MODELS:
            if n_D is None:
                print(f"  {model_key:<22} -- (skip, needs 3D recon)")
                rows.append({"config": config, "model": model_key,
                              "n_D": "-", "chi2": "nan", "chi2_nu": "nan",
                              "zt": "nan", "zk": "nan"})
                continue

            dof = N - n_D
            print(f"  {model_key:<22} n_D={n_D} dof={dof} ...", end="  ", flush=True)

            if model_key == "baryonic":
                chi2, zt, zk = fit_baryonic(
                    r_grid, vc_n_b50, phi_n, rv, zv,
                    rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z)

            elif model_key == "qumond_simple":
                chi2, zt, zk = fit_qumond(
                    r_grid, vc_n_b50, phi_n, rv, zv,
                    rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z, kind="simple")

            elif model_key == "qumond_standard":
                chi2, zt, zk = fit_qumond(
                    r_grid, vc_n_b50, phi_n, rv, zv,
                    rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z, kind="standard")

            elif model_key == "qumond_mls":
                chi2, zt, zk = fit_qumond(
                    r_grid, vc_n_b50, phi_n, rv, zv,
                    rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z, kind="rar")

            elif model_key == "veg_fixed":
                chi2, zt, zk = fit_veg_fixed(
                    r_grid, vc_n_b50, phi_n, rv, zv,
                    rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z)

            elif model_key == "veg_free":
                chi2, zt, zk = fit_veg_free(
                    r_grid, vc_n_b50, phi_n, rv, zv,
                    rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z)

            elif model_key == "fr_screened":
                chi2, zt, zk = fit_fr_screened(
                    r_grid, vc_n_b50, phi_n, rv, zv,
                    rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z)

            elif model_key == "refracted_gravity":
                chi2, zt, zk = fit_refracted(
                    r_grid, vc_n_b50, phi_n, rv, zv,
                    rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z)

            elif model_key == "cdm_nfw":
                chi2, zt, zk = fit_cdm_nfw(
                    r_grid, vc_n_b50, phi_n, rv, zv,
                    rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z)

            elif model_key == "cdm_einasto":
                chi2, zt, zk = fit_cdm_einasto(
                    r_line, vc_tgt, r_grid, vc_n_b50, phi_n, rv, zv,
                    rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z)

            elif model_key == "hmg":
                chi2, zt, zk = fit_hmg(
                    r_line, vc_tgt, r_grid, vc_n_b50, phi_n, rv, zv,
                    rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z)

            else:
                chi2, zt, zk = float("nan"), float("nan"), float("nan")

            nu = chi2 / dof if np.isfinite(chi2) else float("nan")
            print(f"chi2_nu={nu:.4f}  zt={zt:.4f}  zk={zk:.4f}")
            rows.append({"config": config, "model": model_key, "n_D": n_D,
                          "dof": dof, "chi2": f"{chi2:.4f}",
                          "chi2_nu": f"{nu:.4f}", "zt": f"{zt:.4f}", "zk": f"{zk:.4f}"})

    # ── Summary table ──────────────────────────────────────────────────────────
    print("\n\n" + "=" * 100)
    print("SUMMARY: chi2_nu  Wang 78-pt, Scenario D (zt+zk free), b50")
    print("=" * 100)
    model_names = [m for m, _, _ in MODELS]
    hdr = f"{'Model':<22} {'n_D':>4}  {'MI':>8} {'LW':>8} {'B2':>8} {'MM':>8}"
    print(hdr)
    print("-" * 60)
    for model_key, n_grav, n_D in MODELS:
        nd_str = str(n_D) if n_D is not None else "--"
        vals = []
        for cfg in CONFIGS:
            row = next((r for r in rows if r["config"] == cfg and r["model"] == model_key), None)
            vals.append(row["chi2_nu"] if row else "nan")
        print(f"  {model_key:<20} {nd_str:>4}  {vals[0]:>8} {vals[1]:>8} {vals[2]:>8} {vals[3]:>8}")
    print("=" * 100)

    # ── Save CSV ───────────────────────────────────────────────────────────────
    out_csv = OUT_DIR / "wang78_all_models_scenD.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["config", "model", "n_D", "dof",
                                            "chi2", "chi2_nu", "zt", "zk"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved -> {out_csv}")


if __name__ == "__main__":
    main()

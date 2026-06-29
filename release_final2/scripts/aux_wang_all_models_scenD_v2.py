"""Wang 78-pt — ALL gravity models — Scenario D — PURE baryonic curves.

KEY DIFFERENCES vs v1 (aux_wang_all_models_scenD.py):
  - Baryonic input: center_* column of baryon_band CSV (pure nominal curve),
    NOT a stochastic MC draw.  phi_n is computed via one Imig Poisson solve.
  - QUMOND: 3D Poisson solver (predict_qumond_solver), NOT the algebraic proxy.
    (zt, zk) scanned on a 5x5 grid; chi2_nu minimised over grid.
  - STVG: included.  comp_grid re-built at each (zt,zk) grid point using
    R-dependent disc-fraction scaling of rho_disc.

FAMILY -> PURE CENTER COLUMN:
  mcgaugh_imig -> center_McGaugh2018_Imig2025
  lian_wang    -> center_Wang2026_Lian2022
  de_salas     -> center_deSalas2019_B2
  mcmillan     -> center_McMillan2017

Timing estimate (on this machine):
  Setup (cyl_grid + imig_precompute):              ~42s
  calibrate_imig_draw x 4 families:               ~12s
  QUMOND solver (3 kinds x 4 fam x 25 grid pts): ~50-100 min
  STVG (4 fam x 25 grid pts x fit):              ~15-30 min
  Other models (baryonic, nu-proxy, CDM, HMG):   ~10-20 min
  TOTAL: ~75-155 min

Outputs:
  outputs/wang78_all_models_scenD_v2.csv
"""
from __future__ import annotations

import csv, math, sys, time, warnings
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav.observations import load_observations, vertical_arrays
from vgrav.baryonic import (
    build_mc100_draws,
    stellar_density, gas_density,
    imig_precompute, calibrate_imig_draw,
    disc_rho_from_weights,
    reconstruct_rho_from_weights, reconstruct_phi_from_weights,
    build_component_grid_from_rho_cyl,
)
from vgrav.solver import (
    make_grid, phi_difference, radial_speed, blend_outer, monopole_boundary
)
from vgrav._constants import R_SUN, A0_KMS2_PER_KPC, A_EG_FIXED, G
from vgrav.models import (
    predict_hmg_common_s, _cdm_score,
    einasto_density_from_local, einasto_mass,
    nfw_density_from_local, nfw_mass,
    nu_fr, nu_rg, nu_eg,
    predict_qumond_solver,
    predict_stvg,
)
from vgrav.chi2 import chi2_radial, chi2_vertical

# ── Constants ──────────────────────────────────────────────────────────────────
DISC_BOUNDS  = (0.70, 1.30)
DATA_DIR     = ROOT / "data"
OUT_DIR      = ROOT / "outputs"
CONFIGS      = ["mcgaugh_imig", "lian_wang", "de_salas", "mcmillan"]
CONFIG_BAND  = {
    "mcgaugh_imig": "baryon_band_mcgaugh_imig.csv",
    "lian_wang":    "baryon_band_lian_wang.csv",
    "de_salas":     "baryon_band_de_salas.csv",
    "mcmillan":     "baryon_band_mcmillan.csv",
}
CONFIG_CENTER = {
    "mcgaugh_imig": "center_McGaugh2018_Imig2025",
    "lian_wang":    "center_Wang2026_Lian2022",
    "de_salas":     "center_deSalas2019_B2",
    "mcmillan":     "center_McMillan2017",
}

# QUMOND (zt, zk) grid: full 5x5 scan
_ZT_VALS = np.linspace(0.70, 1.30, 5)   # 0.70, 0.85, 1.00, 1.15, 1.30
_ZK_VALS = np.linspace(0.70, 1.30, 5)

# CYL GRID PARAMETERS
CYL_NR, CYL_NZ = 281, 641

MODELS = [
    ("baryonic",          0, 2),
    ("qumond_simple",     0, 2),
    ("qumond_standard",   0, 2),
    ("qumond_mls",        0, 2),
    ("veg_fixed",         0, 2),
    ("veg_free",          1, 3),
    ("fr_screened",       2, 4),
    ("refracted_gravity", 2, 4),
    ("cdm_nfw",           2, 4),
    ("cdm_einasto",       3, 5),
    ("hmg",               1, 3),
    ("stvg",              2, 4),
]
QUMOND_KIND = {
    "qumond_simple":   "simple",
    "qumond_standard": "standard",
    "qumond_mls":      "rar",
}


# ── Disc fractions ─────────────────────────────────────────────────────────────

def disc_fractions(r_arr):
    R  = np.asarray(r_arr, dtype=float)
    z0 = np.zeros_like(R)
    hz_t = 0.39 * np.exp(0.027 * (R - R_SUN))
    hz_k = 0.85 * np.exp(0.057 * (R - R_SUN))
    st  = stellar_density(R, z0, thin=True)  * 2.0 * hz_t
    sk  = stellar_density(R, z0, thin=False) * 2.0 * hz_k
    shi = gas_density(R, z0, hi=True)  * 4.0 * 0.085
    sh2 = gas_density(R, z0, hi=False) * 4.0 * 0.045
    tot = np.maximum(st + sk + shi + sh2, 1e-30)
    return st / tot, sk / tot


def _sc(fT, fK, zt, zk):
    return zt * fT + zk * fK + (1.0 - fT - fK)


def _safe(v):
    f = float(v)
    return f if np.isfinite(f) else 1e10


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


# ── Wang 78-pt radial data ─────────────────────────────────────────────────────

def load_wang_radial():
    rr, vv, ss = [], [], []
    with open(DATA_DIR / "wang2026_rotation_curve.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rr.append(float(row["R_kpc"]))
            vv.append(float(row["vc_kms"]))
            ss.append(float(row["sigma_total_kms"]))
    return np.array(rr), np.array(vv), np.array(ss)


# ── Setup: cyl_grid + imig_precompute ─────────────────────────────────────────

def build_solver_basis():
    t0 = time.time()
    print("Building cyl_grid + imig_precompute ...", flush=True)
    cyl_grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=CYL_NR, nz=CYL_NZ)
    precomp  = imig_precompute(cyl_grid)
    print(f"  Done in {time.time()-t0:.1f}s", flush=True)
    return cyl_grid, precomp


# ── Per-family pure baryonic basis ────────────────────────────────────────────

def build_pure_basis(config, cyl_grid, precomp, rv, zv):
    """Pure (nominal) baryonic inputs for one family.

    vc_n and all derived quantities live on r_line (the natural calibration
    grid from build_mc100_draws).  chi2_radial interpolates from r_line to
    Wang obs points (rr_w) internally.

    Returns dict:
      r_line, vc_n, phi_n, rho_3d, mass_n, boundary_n, rho_disc, weights
    """
    band_path  = DATA_DIR / CONFIG_BAND[config]
    center_col = CONFIG_CENTER[config]

    rows    = list(csv.DictReader(open(band_path)))
    r_band  = np.array([float(r["R_kpc"])    for r in rows])
    vc_band = np.array([float(r[center_col]) for r in rows])

    r_line, _ = build_mc100_draws(band_path=band_path)
    vc_pure   = np.interp(r_line, r_band, vc_band)

    t1 = time.time()
    print(f"  calibrate_imig_draw [{config}]...", end=" ", flush=True)
    rho_N, total_mass, phi_N, weights = calibrate_imig_draw(precomp, vc_pure, r_line)
    print(f"{time.time()-t1:.1f}s", flush=True)

    vc_n     = radial_speed(cyl_grid, phi_N, r_line)
    outer_vc = np.sqrt(G * total_mass / np.maximum(r_line, 1e-9))
    vc_n     = blend_outer(r_line, vc_n, outer_vc)
    phi_n    = phi_difference(cyl_grid, phi_N, rv, zv)

    rho_3d     = reconstruct_rho_from_weights(weights, precomp.stellar, precomp.fixed, cyl_grid)
    rho_disc   = disc_rho_from_weights(weights, precomp)
    mass_n     = float(np.sum(rho_3d * 2.0 * math.pi
                               * cyl_grid.R[:, None] * cyl_grid.dR * cyl_grid.dz))
    boundary_n = monopole_boundary(cyl_grid, mass_n)

    return dict(r_line=r_line, vc_n=vc_n, phi_n=phi_n,
                rho_3d=rho_3d, mass_n=mass_n, boundary_n=boundary_n,
                rho_disc=rho_disc, weights=weights)


# ── Scaled baryonic inputs ─────────────────────────────────────────────────────

def scaled_vc_phi(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk):
    sc_r = _sc(fT_r,  fK_r,  zt, zk)
    sc_v = _sc(fT_rv, fK_rv, zt, zk)
    return (np.sqrt(np.maximum(sc_r, 0.0)) * basis["vc_n"],
            sc_v * basis["phi_n"])


# ── chi2 helper for nu-proxy models ───────────────────────────────────────────

def _nu_chi2(basis, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
              fT_r, fK_r, fT_rv, fK_rv, zt, zk, nu_func):
    r_line = basis["r_line"]
    vc_sc, phi_sc = scaled_vc_phi(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk)
    g_n   = vc_sc**2 / np.maximum(r_line, 1e-8)
    nu    = nu_func(g_n)
    vc_m  = np.sqrt(np.maximum(nu * vc_sc**2, 0.0))
    nu_v  = np.interp(rv, r_line, nu, left=nu[0], right=nu[-1])
    phi_m = nu_v * phi_sc
    return (chi2_radial(vc_m, r_line, rr, vv, ss) +
            chi2_vertical(phi_m, rv, zv, rv, zv, phi_obs, sig_phi, sig_z))


# ── Model fits ────────────────────────────────────────────────────────────────

def fit_baryonic(basis, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                 fT_r, fK_r, fT_rv, fK_rv):
    r_line = basis["r_line"]
    N = len(rr) + len(rv)

    def obj(p):
        vc_sc, phi_sc = scaled_vc_phi(basis, fT_r, fK_r, fT_rv, fK_rv, p[0], p[1])
        return _safe(chi2_radial(vc_sc, r_line, rr, vv, ss) +
                     chi2_vertical(phi_sc, rv, zv, rv, zv, phi_obs, sig_phi, sig_z))

    starts = [[1.0,1.0],[0.9,1.0],[1.0,0.9],[1.1,1.0],[1.0,1.1],[0.8,1.2],
              [1.2,0.8],[0.9,0.9],[1.3,1.0],[1.0,1.3],[0.7,1.0],[1.0,0.7]]
    best = _multistart(obj, starts, [DISC_BOUNDS, DISC_BOUNDS])
    if best is None:
        return float("nan"), float("nan"), float("nan")
    zt = float(np.clip(best.x[0], *DISC_BOUNDS))
    zk = float(np.clip(best.x[1], *DISC_BOUNDS))
    return best.fun / (N - 2), zt, zk


def fit_nu_proxy(basis, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                 fT_r, fK_r, fT_rv, fK_rv, n_D, nu_func):
    N = len(rr) + len(rv)

    def obj(p):
        return _safe(_nu_chi2(basis, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                               fT_r, fK_r, fT_rv, fK_rv, float(p[0]), float(p[1]), nu_func))

    starts = [[1.0,1.0],[0.9,1.0],[1.0,0.9],[1.1,1.0],[1.0,1.1],
              [0.8,1.2],[1.2,0.8],[0.9,0.9],[0.7,1.0],[1.0,0.7]]
    best = _multistart(obj, starts, [DISC_BOUNDS, DISC_BOUNDS])
    if best is None:
        return float("nan"), float("nan"), float("nan")
    zt = float(np.clip(best.x[0], *DISC_BOUNDS))
    zk = float(np.clip(best.x[1], *DISC_BOUNDS))
    return best.fun / (N - n_D), zt, zk


def fit_veg_free(basis, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                 fT_r, fK_r, fT_rv, fK_rv):
    N      = len(rr) + len(rv)
    log_a0 = math.log(A_EG_FIXED)

    def obj(p):
        a_eg = math.exp(float(p[0]))
        zt, zk = float(p[1]), float(p[2])
        return _safe(_nu_chi2(basis, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                               fT_r, fK_r, fT_rv, fK_rv, zt, zk,
                               lambda g: nu_eg(g, a_eg)))

    b3 = [(math.log(10.0), math.log(50000.0)), DISC_BOUNDS, DISC_BOUNDS]
    starts = [[log_a0,1.0,1.0],[log_a0,0.9,1.0],[log_a0,1.0,0.9],
              [log_a0+1,1.0,1.0],[log_a0-1,1.0,1.0],
              [log_a0,1.1,1.0],[log_a0,1.0,1.1],[log_a0,0.8,1.2]]
    best = _multistart(obj, starts, b3)
    if best is None:
        return float("nan"), float("nan"), float("nan")
    zt = float(np.clip(best.x[1], *DISC_BOUNDS))
    zk = float(np.clip(best.x[2], *DISC_BOUNDS))
    return best.fun / (N - 3), zt, zk


def fit_fr(basis, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
           fT_r, fK_r, fT_rv, fK_rv):
    N = len(rr) + len(rv)

    def obj(p):
        d, xc, zt, zk = float(p[0]), float(p[1]), float(p[2]), float(p[3])
        if d <= 0 or xc <= 1e-3:
            return 1e10
        return _safe(_nu_chi2(basis, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                               fT_r, fK_r, fT_rv, fK_rv, zt, zk,
                               lambda g: nu_fr(g / A0_KMS2_PER_KPC, d, xc)))

    b4 = [(1e-3,20.0),(1e-3,50.0),DISC_BOUNDS,DISC_BOUNDS]
    starts = [[0.33,1.0,1.0,1.0],[0.5,2.0,1.0,1.0],[0.2,0.5,1.0,1.0],[1.0,3.0,1.0,1.0],
              [0.33,1.0,0.9,1.0],[0.33,1.0,1.0,0.9],[0.5,2.0,0.9,0.9]]
    best = _multistart(obj, starts, b4)
    if best is None:
        return float("nan"), float("nan"), float("nan")
    zt = float(np.clip(best.x[2], *DISC_BOUNDS))
    zk = float(np.clip(best.x[3], *DISC_BOUNDS))
    return best.fun / (N - 4), zt, zk


def fit_rg(basis, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
           fT_r, fK_r, fT_rv, fK_rv):
    N = len(rr) + len(rv)

    def obj(p):
        ei, xc, zt, zk = float(p[0]), float(p[1]), float(p[2]), float(p[3])
        if not (0 < ei < 1) or xc <= 1e-3:
            return 1e10
        return _safe(_nu_chi2(basis, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                               fT_r, fK_r, fT_rv, fK_rv, zt, zk,
                               lambda g: nu_rg(g / A0_KMS2_PER_KPC, ei, xc)))

    b4 = [(1e-4,1.0-1e-4),(1e-3,50.0),DISC_BOUNDS,DISC_BOUNDS]
    starts = [[0.18,0.7,1.0,1.0],[0.3,1.0,1.0,1.0],[0.1,0.5,1.0,1.0],[0.5,2.0,1.0,1.0],
              [0.18,0.7,0.9,1.0],[0.18,0.7,1.0,0.9],[0.3,1.0,0.9,0.9]]
    best = _multistart(obj, starts, b4)
    if best is None:
        return float("nan"), float("nan"), float("nan")
    zt = float(np.clip(best.x[2], *DISC_BOUNDS))
    zk = float(np.clip(best.x[3], *DISC_BOUNDS))
    return best.fun / (N - 4), zt, zk


def fit_cdm_nfw(basis, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                fT_r, fK_r, fT_rv, fK_rv):
    r_line = basis["r_line"]
    N = len(rr) + len(rv)

    def obj(p):
        lr, ls, zt, zk = float(p[0]), float(p[1]), float(p[2]), float(p[3])
        vc_sc, phi_sc = scaled_vc_phi(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk)
        try:
            rho_s, rs = nfw_density_from_local(lr, ls)
            if not (np.isfinite(rho_s) and 0 < rho_s < 1e20):
                return 1e10
            chi2, _, _ = _cdm_score(r_line, vc_sc, phi_sc, rv, zv,
                                     rr, vv, ss, phi_obs, sig_phi, sig_z,
                                     lambda r: nfw_mass(r, rho_s, rs))
            return _safe(chi2)
        except Exception:
            return 1e10

    b2 = [(-3.0,1.0),(0.0,2.3)]
    best2 = _multistart(lambda p: obj([p[0],p[1],1.0,1.0]),
                        [[-0.46,1.24],[-0.50,1.0],[-0.30,1.5],[-0.60,0.8]], b2)
    t0 = best2.x if best2 is not None else np.array([-0.46, 1.24])
    b4 = [(-3.0,1.0),(0.0,2.3),DISC_BOUNDS,DISC_BOUNDS]
    starts = [[t0[0],t0[1],z,k] for z in [1.0,0.9,1.1,0.8,1.2]
                                 for k in [1.0,0.9,1.1]]
    best = _multistart(obj, starts, b4)
    if best is None:
        return float("nan"), float("nan"), float("nan")
    zt = float(np.clip(best.x[2], *DISC_BOUNDS))
    zk = float(np.clip(best.x[3], *DISC_BOUNDS))
    return best.fun / (N - 4), zt, zk


def fit_cdm_einasto(basis, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                    fT_r, fK_r, fT_rv, fK_rv):
    r_line = basis["r_line"]
    N = len(rr) + len(rv)

    def obj5(p):
        zt, zk, lr, ls, al = (float(p[0]), float(p[1]),
                               float(p[2]), float(p[3]), float(p[4]))
        vc_sc, phi_sc = scaled_vc_phi(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk)
        try:
            rho_s, rs, al_ = einasto_density_from_local(lr, ls, al)
            if not (np.isfinite(rho_s) and 0 < rho_s < 1e20):
                return 1e10
            chi2, _, _ = _cdm_score(r_line, vc_sc, phi_sc, rv, zv,
                                     rr, vv, ss, phi_obs, sig_phi, sig_z,
                                     lambda r: einasto_mass(r, rho_s, rs, al_))
            return _safe(chi2)
        except Exception:
            return 1e10

    b3 = [(-3.0,1.0),(0.0,2.3),(0.1,15.0)]
    best3 = _multistart(lambda p: obj5([1.0,1.0]+list(p)),
                        [[-0.27,0.99,0.97],[-0.14,0.92,2.0],
                         [-0.30,1.20,1.5],[-0.06,0.94,2.0],[-0.50,1.50,0.8]], b3)
    lr0, ls0, al0 = (best3.x if best3 is not None else np.array([-0.27,0.99,0.97]))
    b5 = [DISC_BOUNDS, DISC_BOUNDS, (-3.0,1.0),(0.0,2.3),(0.1,15.0)]
    starts5 = [[z,k,lr0,ls0,al0] for z in [1.0,0.9,1.1,0.8,1.2,0.7,1.3]
                                  for k in [1.0,0.9,1.1]]
    best = _multistart(obj5, starts5, b5)
    if best is None:
        return float("nan"), float("nan"), float("nan")
    zt = float(np.clip(best.x[0], *DISC_BOUNDS))
    zk = float(np.clip(best.x[1], *DISC_BOUNDS))
    return best.fun / (N - 5), zt, zk


def fit_hmg(basis, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
            fT_r, fK_r, fT_rv, fK_rv):
    r_line   = basis["r_line"]
    vc_n     = basis["vc_n"]
    phi_n    = basis["phi_n"]
    N        = len(rr) + len(rv)
    fT_rv2, fK_rv2 = disc_fractions(rv)
    vc_n_rv  = np.interp(rv, r_line, vc_n)

    def _call(zt, zk):
        sc_r = _sc(fT_r,   fK_r,   zt, zk)
        sc_v = _sc(fT_rv2, fK_rv2, zt, zk)
        vc_m, phi_m, _ = predict_hmg_common_s(
            r_line,
            sc_r * vc_n**2,
            sc_v * vc_n_rv**2,
            sc_v * phi_n,
            rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z)
        return (chi2_radial(vc_m, r_line, rr, vv, ss) +
                chi2_vertical(phi_m, rv, zv, rv, zv, phi_obs, sig_phi, sig_z))

    def obj(p):
        try:
            return _safe(_call(float(p[0]), float(p[1])))
        except Exception:
            return 1e10

    starts = [[1.0,1.0],[0.9,1.0],[1.0,0.9],[1.1,1.0],[1.0,1.1],[0.8,1.2],[1.2,0.8],
              [0.9,0.9],[1.1,1.1],[0.7,1.3],[1.3,0.7],[1.3,1.0],[1.0,1.3],[0.7,1.0],[1.0,0.7]]
    best = _multistart(obj, starts, [DISC_BOUNDS, DISC_BOUNDS])
    if best is None:
        return float("nan"), float("nan"), float("nan")
    zt = float(np.clip(best.x[0], *DISC_BOUNDS))
    zk = float(np.clip(best.x[1], *DISC_BOUNDS))
    return _call(zt, zk) / (N - 3), zt, zk


def fit_qumond_solver(config, model_key, basis, cyl_grid,
                      rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                      fT_cyl, fK_cyl):
    """QUMOND 3D Poisson solver: 5x5 grid search over (zt, zk)."""
    kind   = QUMOND_KIND[model_key]
    r_line = basis["r_line"]
    N      = len(rr) + len(rv)
    dof    = N - 2
    best_chi2nu = float("inf")
    best_zt = best_zk = float("nan")
    n_pts   = len(_ZT_VALS) * len(_ZK_VALS)
    print(f"    QUMOND({kind}): {n_pts} grid pts ...", flush=True)
    t0 = time.time()

    for zt in _ZT_VALS:
        for zk in _ZK_VALS:
            sc_cyl  = _sc(fT_cyl, fK_cyl, zt, zk)
            rho_sc  = sc_cyl[:, None] * basis["rho_3d"]
            mass_sc = float(np.sum(rho_sc * 2.0 * math.pi
                                    * cyl_grid.R[:, None] * cyl_grid.dR * cyl_grid.dz))
            bnd_sc  = monopole_boundary(cyl_grid, mass_sc)

            try:
                vc_m, phi_m = predict_qumond_solver(
                    cyl_grid, rho_sc, bnd_sc, r_line, rv, zv, kind)
                c = (chi2_radial(vc_m, r_line, rr, vv, ss) +
                     chi2_vertical(phi_m, rv, zv, rv, zv, phi_obs, sig_phi, sig_z))
                c_nu = c / dof
            except Exception as e:
                print(f"      solver error zt={zt:.2f} zk={zk:.2f}: {e}", flush=True)
                c_nu = float("inf")

            if c_nu < best_chi2nu:
                best_chi2nu = c_nu
                best_zt, best_zk = float(zt), float(zk)

    elapsed = time.time() - t0
    print(f"    Done {elapsed:.1f}s  chi2_nu={best_chi2nu:.4f}"
          f"  zt={best_zt:.2f} zk={best_zk:.2f}", flush=True)
    return best_chi2nu, best_zt, best_zk


def fit_stvg(config, basis, cyl_grid,
             rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
             fT_cyl, fK_cyl, fT_r, fK_r, fT_rv, fK_rv):
    """STVG Scenario D: linear scaling of rho_disc, 5x5 (zt,zk) grid,
    inner optimisation over (log_alpha, log_mu)."""
    r_line = basis["r_line"]
    N      = len(rr) + len(rv)
    dof    = N - 4
    best_chi2nu = float("inf")
    best_zt = best_zk = float("nan")
    n_pts   = len(_ZT_VALS) * len(_ZK_VALS)
    print(f"    STVG: {n_pts} grid pts ...", flush=True)
    t0 = time.time()

    for zt in _ZT_VALS:
        for zk in _ZK_VALS:
            sc_cyl      = _sc(fT_cyl, fK_cyl, zt, zk)
            rho_disc_sc = sc_cyl[:, None] * basis["rho_disc"]
            try:
                comp_grid = build_component_grid_from_rho_cyl(
                    rho_disc_sc, cyl_grid, nr=50, nz=25, nphi=36)
            except Exception as e:
                print(f"      comp_grid error zt={zt:.2f} zk={zk:.2f}: {e}", flush=True)
                continue

            vc_sc, phi_sc = scaled_vc_phi(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk)

            def obj_stvg(p, _vc=vc_sc, _phi=phi_sc, _cg=comp_grid):
                la, lm = float(p[0]), float(p[1])
                alpha = math.exp(la); mu = math.exp(lm)
                try:
                    vc_m, phi_m = predict_stvg(r_line, _vc, _phi, rv, zv,
                                                _cg, alpha, mu)
                    c = (chi2_radial(vc_m, r_line, rr, vv, ss) +
                         chi2_vertical(phi_m, rv, zv, rv, zv, phi_obs, sig_phi, sig_z))
                    return _safe(c)
                except Exception:
                    return 1e10

            bstvg   = [(math.log(0.001), math.log(1000.0)),
                       (math.log(0.001), math.log(100.0))]
            starts_s = [[math.log(8.0), math.log(0.04)],
                        [math.log(1.0), math.log(0.1)],
                        [math.log(15.0), math.log(0.02)],
                        [math.log(5.0), math.log(0.05)]]
            best_s = _multistart(obj_stvg, starts_s, bstvg)
            if best_s is None:
                continue
            c_nu = best_s.fun / dof
            if c_nu < best_chi2nu:
                best_chi2nu = c_nu
                best_zt, best_zk = float(zt), float(zk)

    elapsed = time.time() - t0
    print(f"    STVG done {elapsed:.1f}s  chi2_nu={best_chi2nu:.4f}"
          f"  zt={best_zt:.2f} zk={best_zk:.2f}", flush=True)
    return best_chi2nu, best_zt, best_zk


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    t_total = time.time()

    rr_w, vv_w, ss_w = load_wang_radial()
    _rot, vert = load_observations()
    rv, zv, phi_obs, sig_phi, sig_z = vertical_arrays(vert=vert)
    N = len(rr_w) + len(rv)
    print(f"Wang all-models Scenario D v2: {len(rr_w)} radial + {len(rv)} vertical = {N} pts")
    print(f"PURE baryonic curves (center_* columns); QUMOND 3D Poisson solver\n", flush=True)

    cyl_grid, precomp = build_solver_basis()
    fT_cyl, fK_cyl   = disc_fractions(cyl_grid.R)

    rows = []
    for config in CONFIGS:
        print(f"\n{'='*60}\n[{config}]", flush=True)

        basis  = build_pure_basis(config, cyl_grid, precomp, rv, zv)
        r_line = basis["r_line"]
        fT_r,  fK_r  = disc_fractions(r_line)
        fT_rv, fK_rv = disc_fractions(rv)

        for model_key, n_grav, n_D in MODELS:
            dof = N - n_D
            t_mod = time.time()

            if model_key in ("qumond_simple", "qumond_standard", "qumond_mls", "stvg"):
                print(f"  {model_key:<22} n_D={n_D} dof={dof}", flush=True)
            else:
                print(f"  {model_key:<22} n_D={n_D} dof={dof} ...", end="  ", flush=True)

            if model_key == "baryonic":
                chi2_nu, zt, zk = fit_baryonic(
                    basis, rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
                    fT_r, fK_r, fT_rv, fK_rv)

            elif model_key in ("qumond_simple", "qumond_standard", "qumond_mls"):
                chi2_nu, zt, zk = fit_qumond_solver(
                    config, model_key, basis, cyl_grid,
                    rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
                    fT_cyl, fK_cyl)

            elif model_key == "veg_fixed":
                chi2_nu, zt, zk = fit_nu_proxy(
                    basis, rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
                    fT_r, fK_r, fT_rv, fK_rv, n_D=2,
                    nu_func=lambda g: nu_eg(g, A_EG_FIXED))

            elif model_key == "veg_free":
                chi2_nu, zt, zk = fit_veg_free(
                    basis, rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
                    fT_r, fK_r, fT_rv, fK_rv)

            elif model_key == "fr_screened":
                chi2_nu, zt, zk = fit_fr(
                    basis, rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
                    fT_r, fK_r, fT_rv, fK_rv)

            elif model_key == "refracted_gravity":
                chi2_nu, zt, zk = fit_rg(
                    basis, rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
                    fT_r, fK_r, fT_rv, fK_rv)

            elif model_key == "cdm_nfw":
                chi2_nu, zt, zk = fit_cdm_nfw(
                    basis, rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
                    fT_r, fK_r, fT_rv, fK_rv)

            elif model_key == "cdm_einasto":
                chi2_nu, zt, zk = fit_cdm_einasto(
                    basis, rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
                    fT_r, fK_r, fT_rv, fK_rv)

            elif model_key == "hmg":
                chi2_nu, zt, zk = fit_hmg(
                    basis, rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
                    fT_r, fK_r, fT_rv, fK_rv)

            elif model_key == "stvg":
                chi2_nu, zt, zk = fit_stvg(
                    config, basis, cyl_grid,
                    rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
                    fT_cyl, fK_cyl, fT_r, fK_r, fT_rv, fK_rv)

            else:
                chi2_nu, zt, zk = float("nan"), float("nan"), float("nan")

            if model_key not in ("qumond_simple","qumond_standard","qumond_mls","stvg"):
                print(f"chi2_nu={chi2_nu:.4f}  zt={zt:.4f}  zk={zk:.4f}"
                      f"  ({time.time()-t_mod:.1f}s)", flush=True)

            rows.append({"config": config, "model": model_key,
                          "n_D": str(n_D), "dof": str(dof),
                          "chi2_nu": f"{chi2_nu:.4f}",
                          "zt": f"{zt:.4f}", "zk": f"{zk:.4f}"})

    # ── Summary ────────────────────────────────────────────────────────────────
    print("\n\n" + "=" * 100)
    print("SUMMARY: chi2_nu  Wang 78-pt v2, Scenario D, PURE baryonic curves")
    print("=" * 100)
    print(f"{'Model':<22} {'n_D':>4}  {'MI':>8} {'LW':>8} {'B2':>8} {'MM':>8}")
    print("-" * 60)
    for model_key, _, n_D in MODELS:
        vals = [next((r["chi2_nu"] for r in rows
                       if r["config"] == cfg and r["model"] == model_key), "nan")
                for cfg in CONFIGS]
        print(f"  {model_key:<20} {str(n_D):>4}  "
              f"{vals[0]:>8} {vals[1]:>8} {vals[2]:>8} {vals[3]:>8}")
    print("=" * 100)
    print(f"\nTotal time: {(time.time()-t_total)/60:.1f} min")

    out_csv = OUT_DIR / "wang78_all_models_scenD_v2.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["config","model","n_D","dof","chi2_nu","zt","zk"])
        w.writeheader()
        w.writerows(rows)
    print(f"Saved -> {out_csv}")


if __name__ == "__main__":
    main()

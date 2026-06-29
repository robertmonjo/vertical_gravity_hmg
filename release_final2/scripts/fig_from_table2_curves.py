"""fig_from_table2_curves.py â€” Internal analysis figure following fig2 style.

Shows model curves (vc radial + Phi_z vertical) vs Wang 78-pt observational
data at the best-fit (zt, zk) from wang78_all_models_scenD_v3.csv.

Config: mcgaugh_imig only (pure baryonic center curve).
Models: baryonic, f(R), ReG, CDM-NFW, CDM-Einasto, HMG, [STVG, QUMOND optional].

Run time estimate:
  Setup (cyl_grid + imig): ~90s
  Baryonic basis:           ~30s
  Fast models (6):          ~30s
  QUMOND-standard:          ~280s  (set INCLUDE_QUMOND = True)
  STVG:                     ~1020s (set INCLUDE_STVG   = True)

Output: release_final2/outputs/fig_from_table2_curves.png
"""
from __future__ import annotations

import csv, math, sys, time, warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize

warnings.filterwarnings("ignore", category=RuntimeWarning)

# â”€â”€ Flags â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
INCLUDE_QUMOND = True   # ~280s  for one predict_qumond_solver call
INCLUDE_STVG   = True   # ~1020s for comp_grid + predict_stvg at optimal point

# â”€â”€ Paths â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
ROOT    = Path(r"C:\Users\rober\OneDrive\Documents\Codex_Portatil\vertical_gravity_hmg\release_final2")
sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"
OUT_PNG  = ROOT / "figs" / "fig_from_table2_curves_mi.png"
V3_CSV   = ROOT / "outputs" / "wang78_all_models_scenD_v3.csv"

# â”€â”€ vgrav imports â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
from vgrav.observations import load_observations, vertical_arrays, load_rotation_curve
from vgrav.baryonic import (
    build_mc100_draws, stellar_density, gas_density,
    imig_precompute, calibrate_imig_draw,
    disc_rho_from_weights, reconstruct_rho_from_weights,
    build_component_grid_from_rho_cyl,
)
from vgrav.solver import (
    make_grid, phi_difference, radial_speed, blend_outer, monopole_boundary,
)
from vgrav._constants import R_SUN, A0_KMS2_PER_KPC, G
from vgrav.models import (
    predict_hmg_common_s, _cdm_score,
    einasto_density_from_local, einasto_mass,
    nfw_density_from_local, nfw_mass,
    nu_fr, nu_rg,
    predict_qumond_solver,
    predict_stvg,
)
from vgrav.chi2 import chi2_radial, chi2_vertical

# â”€â”€ Model display styles  (key â†’ (label, color, linestyle, linewidth)) â”€â”€â”€â”€â”€â”€â”€â”€
CONFIG     = "mcgaugh_imig"
BAND_FILE  = "baryon_band_mcgaugh_imig.csv"
CENTER_COL = "center_McGaugh2018_Imig2025"

MODEL_STYLES = {
    "baryonic":          ("Baryonic (Newtonian)", "#6baed6", "--", 1.8),
    "fr_screened":       ("f(R) screened",         "#e0288b", "-",  2.2),
    "refracted_gravity": ("ReG",                   "#c928e0", "-",  1.9),
    "cdm_nfw":           ("CDM NFW",               "#e09c28", "-",  2.0),
    "cdm_einasto":       ("CDM Einasto",            "#b8e028", "-",  2.0),
    "hmg":               ("HMG (This Work)",        "#4de028", "-",  2.2),
    "qumond_standard":   ("QUMOND standard",        "#28cae0", "-",  1.8),
    "stvg":              ("STVG",                   "#e03028", "-",  2.0),
}


# â”€â”€ Helpers (from v3 script) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def disc_fractions(r_arr):
    R   = np.asarray(r_arr, dtype=float)
    z0  = np.zeros_like(R)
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


def load_v3_row(model_key):
    with open(V3_CSV, newline="") as f:
        for row in csv.DictReader(f):
            if row["config"] == CONFIG and row["model"] == model_key:
                return float(row["zt"]), float(row["zk"])
    return 1.0, 1.0


# â”€â”€ Baryonic basis â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def build_pure_basis(cyl_grid, precomp, rv, zv):
    band_path = DATA_DIR / BAND_FILE
    rows    = list(csv.DictReader(open(band_path)))
    r_band  = np.array([float(r["R_kpc"]) for r in rows])
    vc_band = np.array([float(r[CENTER_COL]) for r in rows])
    r_line, _ = build_mc100_draws(band_path=band_path)
    vc_pure   = np.interp(r_line, r_band, vc_band)

    t1 = time.time()
    print("  calibrate_imig_draw ...", end=" ", flush=True)
    rho_N, total_mass, phi_N, weights = calibrate_imig_draw(precomp, vc_pure, r_line)
    print(f"{time.time()-t1:.1f}s", flush=True)

    vc_n     = radial_speed(cyl_grid, phi_N, r_line)
    outer_vc = np.sqrt(G * total_mass / np.maximum(r_line, 1e-9))
    vc_n     = blend_outer(r_line, vc_n, outer_vc)
    phi_n    = phi_difference(cyl_grid, phi_N, rv, zv)
    rho_3d   = reconstruct_rho_from_weights(weights, precomp.stellar, precomp.fixed, cyl_grid)
    rho_disc = disc_rho_from_weights(weights, precomp)
    mass_n   = float(np.sum(rho_3d * 2.0 * math.pi
                             * cyl_grid.R[:, None] * cyl_grid.dR * cyl_grid.dz))
    boundary = monopole_boundary(cyl_grid, mass_n)
    return dict(r_line=r_line, vc_n=vc_n, phi_n=phi_n,
                rho_3d=rho_3d, mass_n=mass_n, boundary_n=boundary,
                rho_disc=rho_disc)


def scaled_vc_phi(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk):
    sc_r = _sc(fT_r,  fK_r,  zt, zk)
    sc_v = _sc(fT_rv, fK_rv, zt, zk)
    return (np.sqrt(np.maximum(sc_r, 0.0)) * basis["vc_n"],
            sc_v * basis["phi_n"])


# â”€â”€ Prediction functions (at fixed zt, zk) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def pred_baryonic(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk):
    return scaled_vc_phi(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk)


def pred_nu(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk,
            rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
            nu_func, starts, bounds):
    r_line = basis["r_line"]
    vc_sc, phi_sc = scaled_vc_phi(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk)
    g_n = vc_sc ** 2 / np.maximum(r_line, 1e-8)

    def obj(p):
        try:
            nu = nu_func(g_n, p)
            vc_m  = np.sqrt(np.maximum(nu * vc_sc ** 2, 0.0))
            nu_v  = np.interp(rv, r_line, nu, left=nu[0], right=nu[-1])
            phi_m = nu_v * phi_sc
            return _safe(chi2_radial(vc_m, r_line, rr_w, vv_w, ss_w)
                         + chi2_vertical(phi_m, rv, zv, rv, zv, phi_obs, sig_phi, sig_z))
        except Exception:
            return 1e10

    best = _multistart(obj, starts, bounds)
    if best is None:
        return vc_sc, phi_sc
    nu   = nu_func(g_n, best.x)
    vc_m = np.sqrt(np.maximum(nu * vc_sc ** 2, 0.0))
    nu_v = np.interp(rv, r_line, nu, left=nu[0], right=nu[-1])
    return vc_m, nu_v * phi_sc


def pred_fr(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk,
            rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z):
    def nu_func(g, p):
        return nu_fr(g / A0_KMS2_PER_KPC, float(p[0]), float(p[1]))
    starts = [[0.33, 1.0], [0.5, 2.0], [0.2, 0.5], [1.0, 3.0],
              [0.33, 0.5], [0.2, 1.5]]
    bounds = [(1e-3, 20.0), (1e-3, 50.0)]
    return pred_nu(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk,
                   rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
                   nu_func, starts, bounds)


def pred_rg(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk,
            rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z):
    def nu_func(g, p):
        return nu_rg(g / A0_KMS2_PER_KPC, float(p[0]), float(p[1]))
    starts = [[0.18, 0.7], [0.3, 1.0], [0.1, 0.5], [0.5, 2.0],
              [0.15, 0.5], [0.25, 1.5]]
    bounds = [(1e-4, 1.0 - 1e-4), (1e-3, 50.0)]
    return pred_nu(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk,
                   rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
                   nu_func, starts, bounds)


def pred_cdm_nfw(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk,
                 rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z):
    r_line = basis["r_line"]
    vc_sc, phi_sc = scaled_vc_phi(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk)

    def obj(p):
        try:
            rho_s, rs = nfw_density_from_local(float(p[0]), float(p[1]))
            if not (np.isfinite(rho_s) and 0 < rho_s < 1e20): return 1e10
            c, _, _ = _cdm_score(r_line, vc_sc, phi_sc, rv, zv,
                                  rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
                                  lambda r: nfw_mass(r, rho_s, rs))
            return _safe(c)
        except Exception: return 1e10

    starts = [[-0.46, 1.24], [-0.50, 1.0], [-0.30, 1.5], [-0.60, 0.8]]
    best = _multistart(obj, starts, [(-3.0, 1.0), (0.0, 2.3)])
    if best is None: return vc_sc, phi_sc
    rho_s, rs = nfw_density_from_local(float(best.x[0]), float(best.x[1]))
    _, vc_m, phi_m = _cdm_score(r_line, vc_sc, phi_sc, rv, zv,
                                  rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
                                  lambda r: nfw_mass(r, rho_s, rs))
    return vc_m, phi_m


def pred_cdm_einasto(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk,
                     rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z):
    r_line = basis["r_line"]
    vc_sc, phi_sc = scaled_vc_phi(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk)

    def obj(p):
        try:
            rho_s, rs, al_ = einasto_density_from_local(
                float(p[0]), float(p[1]), float(p[2]))
            if not (np.isfinite(rho_s) and 0 < rho_s < 1e20): return 1e10
            c, _, _ = _cdm_score(r_line, vc_sc, phi_sc, rv, zv,
                                  rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
                                  lambda r: einasto_mass(r, rho_s, rs, al_))
            return _safe(c)
        except Exception: return 1e10

    starts = [[-0.27, 0.99, 0.97], [-0.14, 0.92, 2.0], [-0.30, 1.20, 1.5],
              [-0.06, 0.94, 2.0], [-0.50, 1.50, 0.8]]
    best = _multistart(obj, starts, [(-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)])
    if best is None: return vc_sc, phi_sc
    rho_s, rs, al_ = einasto_density_from_local(
        float(best.x[0]), float(best.x[1]), float(best.x[2]))
    _, vc_m, phi_m = _cdm_score(r_line, vc_sc, phi_sc, rv, zv,
                                  rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
                                  lambda r: einasto_mass(r, rho_s, rs, al_))
    return vc_m, phi_m


def pred_hmg(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk,
             rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z):
    r_line = basis["r_line"]
    vc_n   = basis["vc_n"]
    phi_n  = basis["phi_n"]
    fT_rv2, fK_rv2 = disc_fractions(rv)
    vc_n_rv = np.interp(rv, r_line, vc_n)
    sc_r = _sc(fT_r,   fK_r,   zt, zk)
    sc_v = _sc(fT_rv2, fK_rv2, zt, zk)
    vc_m, phi_m, _ = predict_hmg_common_s(
        r_line, sc_r * vc_n ** 2, sc_v * vc_n_rv ** 2, sc_v * phi_n,
        rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z)
    return vc_m, phi_m


def pred_qumond(basis, cyl_grid, fT_cyl, fK_cyl, zt, zk, rv, zv, kind="standard"):
    r_line = basis["r_line"]
    sc_cyl = _sc(fT_cyl, fK_cyl, zt, zk)
    rho_sc = sc_cyl[:, None] * basis["rho_3d"]
    mass_sc = float(np.sum(rho_sc * 2.0 * math.pi
                            * cyl_grid.R[:, None] * cyl_grid.dR * cyl_grid.dz))
    bnd_sc = monopole_boundary(cyl_grid, mass_sc)
    vc_m, phi_m = predict_qumond_solver(cyl_grid, rho_sc, bnd_sc, r_line, rv, zv, kind)
    return vc_m, phi_m


def pred_stvg(basis, cyl_grid, fT_cyl, fK_cyl, fT_r, fK_r, fT_rv, fK_rv,
              zt, zk, rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z):
    r_line = basis["r_line"]
    sc_cyl = _sc(fT_cyl, fK_cyl, zt, zk)
    rho_disc_sc = sc_cyl[:, None] * basis["rho_disc"]
    print("    build_component_grid ...", end=" ", flush=True)
    t0 = time.time()
    comp_grid = build_component_grid_from_rho_cyl(
        rho_disc_sc, cyl_grid, nr=50, nz=25, nphi=36)
    print(f"{time.time()-t0:.1f}s", flush=True)

    vc_sc, phi_sc = scaled_vc_phi(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk)

    def obj_s(p):
        la, lm = float(p[0]), float(p[1])
        try:
            vc_m, phi_m = predict_stvg(r_line, vc_sc, phi_sc, rv, zv,
                                        comp_grid, math.exp(la), math.exp(lm))
            c = (chi2_radial(vc_m, r_line, rr_w, vv_w, ss_w) +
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
    print("    optimize (alpha, mu) ...", end=" ", flush=True)
    t1 = time.time()
    best_s = _multistart(obj_s, starts_s, bstvg)
    print(f"{time.time()-t1:.1f}s", flush=True)
    if best_s is None:
        return vc_sc, phi_sc
    la_opt, lm_opt = float(best_s.x[0]), float(best_s.x[1])
    vc_m, phi_m = predict_stvg(r_line, vc_sc, phi_sc, rv, zv,
                                comp_grid, math.exp(la_opt), math.exp(lm_opt))
    return vc_m, phi_m


# â”€â”€ Plotting â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _interp_vert(z_obs, phi_pred, z_dense):
    """Interpolate phi_pred over z_obs to z_dense grid (anchored at z=0)."""
    z_sorted = np.sort(z_obs)
    phi_sorted = phi_pred[np.argsort(z_obs)]
    zall = np.r_[0.0, z_sorted]
    pall = np.r_[0.0, phi_sorted]
    if len(zall) < 2:
        return None
    return PchipInterpolator(zall, pall, extrapolate=True)(z_dense)


def make_figure(predictions, chi2_dict, r_line, rv, zv, phi_obs, sig_phi, sig_z,
                rr_w, vv_w, ss_w):
    """Build the fig2-style figure from computed predictions.

    predictions: dict  model_key -> (vc_m [len(r_line)], phi_m [len(rv)])
    chi2_dict:   dict  model_key -> chi2_nu (float)
    """
    # Find unique R bins in Wang vertical data
    r_unique = sorted(set(np.round(rv, 2)))

    plt.rcParams.update({
        "font.size": 11.0, "axes.labelsize": 12.0,
        "xtick.labelsize": 10.0, "ytick.labelsize": 10.0,
        "legend.fontsize": 8.5,
    })

    n_panels = min(len(r_unique), 9)
    radii_9  = r_unique[:n_panels]

    fig = plt.figure(figsize=(12.8, 12.1))
    gs  = fig.add_gridspec(
        3, 1, height_ratios=[1.26, 0.10, 1.0],
        hspace=0.035, left=0.07, right=0.985, bottom=0.055, top=0.87,
    )
    gs_vert = gs[2].subgridspec(3, 3, hspace=0.32, wspace=0.12)
    ax_top  = fig.add_subplot(gs[0])

    # â”€â”€ Radial panel â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    model_handles = []
    from scipy.ndimage import gaussian_filter1d
    sm = lambda v: gaussian_filter1d(v, sigma=4)

    for key, (label, color, ls, lw) in MODEL_STYLES.items():
        if key not in predictions:
            continue
        vc_m, _ = predictions[key]
        chi2_nu = chi2_dict.get(key, float("nan"))
        h, = ax_top.plot(
            r_line, sm(vc_m), color=color, ls=ls, lw=lw,
            label=rf"{label}  ($\chi^2_{{\nu}}={chi2_nu:.2f}$)",
            zorder=3, alpha=0.88,
        )
        if key != "baryonic":
            model_handles.append(h)

    # Wang radial data
    ax_top.errorbar(rr_w, vv_w, yerr=ss_w, fmt="o", ms=5.0,
                    color="black", ecolor="black", lw=0.8,
                    label="Wang et al. 2026 RC", zorder=8)

    ax_top.set_xscale("log")
    ax_top.set_xlim(2.0, 70.0)
    ax_top.set_ylim(0.0, 300.0)
    ax_top.set_xlabel(r"$R$ [kpc]")
    ax_top.set_ylabel(r"$v_c$ [km s$^{-1}$]")
    ax_top.set_xticks([2, 5, 10, 20, 50])
    ax_top.set_xticklabels(["2", "5", "10", "20", "50"])
    ax_top.grid(True, which="major", color="0.88", lw=0.8)

    _leg_kw = dict(frameon=False, fontsize=9.0, title_fontsize=10.8,
                   handlelength=1.8, handletextpad=0.4, columnspacing=0.6,
                   labelspacing=0.10)
    fig.legend(handles=model_handles, loc="upper right",
               bbox_to_anchor=(0.985, 0.995), ncol=2,
               title="Gravity models (MI, pure baryonic)", **_leg_kw)

    # Wang scatter handle for legend
    h_wang = ax_top.errorbar([], [], fmt="o", color="black",
                              label="Wang et al. 2026 RC", ms=5.0, lw=0.8)
    fig.legend(handles=[h_wang], loc="upper left",
               bbox_to_anchor=(0.07, 0.995), ncol=1, **_leg_kw)

    fig.add_subplot(gs[1]).axis("off")

    # â”€â”€ Vertical panels â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    z_dense = np.linspace(0.0, 1.12, 120)

    for idx_p, R in enumerate(radii_9):
        axp  = fig.add_subplot(gs_vert[idx_p // 3, idx_p % 3])
        mask = np.abs(rv - R) < 0.05
        if not mask.any():
            continue

        zobs  = zv[mask]
        phio  = phi_obs[mask]
        sigo  = sig_phi[mask]
        order = np.argsort(zobs)

        axp.fill_between(zobs[order], (phio - sigo)[order], (phio + sigo)[order],
                         color="#ff9999", alpha=0.28, lw=0)
        axp.errorbar(zobs, phio, yerr=sigo, fmt="o", ms=3.0,
                     color="black", ecolor="black",
                     elinewidth=0.9, capsize=2.4, capthick=0.9, zorder=8)

        for key, (label, color, ls, lw) in MODEL_STYLES.items():
            if key not in predictions:
                continue
            phi_m = predictions[key][1]
            phi_at_R = phi_m[mask]
            z_at_R   = zv[mask]
            if len(z_at_R) < 2:
                continue
            phi_curve = _interp_vert(z_at_R, phi_at_R, z_dense)
            if phi_curve is not None:
                axp.plot(z_dense, phi_curve, color=color, ls=ls, lw=lw,
                         alpha=0.88)

        axp.set_title(rf"$R={R:.2f}$ kpc", pad=2, fontsize=11.5)
        axp.set_xlim(0, 1.12)
        axp.set_ylim(0, 1450)
        if idx_p % 3 == 0:
            axp.set_ylabel(r"$\Phi_z$ [km$^2$s$^{-2}$]")
        else:
            axp.tick_params(labelleft=False)
        if idx_p // 3 == 2:
            axp.set_xlabel(r"$z$ [kpc]")
        else:
            axp.tick_params(labelbottom=False)
        axp.grid(alpha=0.14)

    fig.suptitle(
        r"Fig. from Table 2 â€” MI config, pure baryonic, $z_t$/$z_k$ free, $N=78$",
        fontsize=11, y=0.99,
    )
    return fig


_N_D = {"baryonic": 2, "fr_screened": 4, "refracted_gravity": 4,
        "cdm_nfw": 4, "cdm_einasto": 5, "hmg": 3,
        "qumond_standard": 2, "stvg": 4}


def main():
    global zv_global

    t_start = time.time()

    # â”€â”€ Load Wang data â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    rr_w, vv_w, ss_w = [], [], []
    with open(DATA_DIR / "wang2026_rotation_curve.csv", newline="") as f:
        for row in csv.DictReader(f):
            rr_w.append(float(row["R_kpc"]))
            vv_w.append(float(row["vc_kms"]))
            ss_w.append(float(row["sigma_total_kms"]))
    rr_w, vv_w, ss_w = np.array(rr_w), np.array(vv_w), np.array(ss_w)

    _rot, vert = load_observations()
    rv, zv, phi_obs, sig_phi, sig_z = vertical_arrays(vert=vert)
    zv_global = zv
    N = len(rr_w) + len(rv)
    print(f"Wang data: {len(rr_w)} radial + {len(rv)} vertical = {N} pts")
    print(f"Unique R bins in vertical: {sorted(set(np.round(rv, 2)))}")

    # â”€â”€ Grid setup â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print("\nBuilding cyl_grid + imig_precompute ...", flush=True)
    t0 = time.time()
    cyl_grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
    precomp  = imig_precompute(cyl_grid)
    print(f"  Done {time.time()-t0:.1f}s", flush=True)

    fT_cyl, fK_cyl = disc_fractions(cyl_grid.R)

    # â”€â”€ Baryonic basis â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print(f"\nBuilding pure baryonic basis [{CONFIG}] ...", flush=True)
    t0 = time.time()
    basis  = build_pure_basis(cyl_grid, precomp, rv, zv)
    r_line = basis["r_line"]
    fT_r,  fK_r  = disc_fractions(r_line)
    fT_rv, fK_rv = disc_fractions(rv)
    print(f"  Basis done {time.time()-t0:.1f}s", flush=True)

    # â”€â”€ Compute predictions for each model â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    predictions = {}
    chi2_dict   = {}
    MODELS_TO_RUN = [
        "baryonic", "fr_screened", "refracted_gravity",
        "cdm_nfw", "cdm_einasto", "hmg",
    ]
    if INCLUDE_QUMOND:
        MODELS_TO_RUN.append("qumond_standard")
    if INCLUDE_STVG:
        MODELS_TO_RUN.append("stvg")

    for mkey in MODELS_TO_RUN:
        zt, zk = load_v3_row(mkey)
        print(f"\n  {mkey:<22} zt={zt:.4f} zk={zk:.4f} ...", end="  ", flush=True)
        t0 = time.time()
        try:
            if mkey == "baryonic":
                vc_m, phi_m = pred_baryonic(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk)
            elif mkey == "fr_screened":
                vc_m, phi_m = pred_fr(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk,
                                       rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z)
            elif mkey == "refracted_gravity":
                vc_m, phi_m = pred_rg(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk,
                                       rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z)
            elif mkey == "cdm_nfw":
                vc_m, phi_m = pred_cdm_nfw(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk,
                                             rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z)
            elif mkey == "cdm_einasto":
                vc_m, phi_m = pred_cdm_einasto(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk,
                                                rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z)
            elif mkey == "hmg":
                vc_m, phi_m = pred_hmg(basis, fT_r, fK_r, fT_rv, fK_rv, zt, zk,
                                        rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z)
            elif mkey == "qumond_standard":
                print("\n    (QUMOND Poisson solve ~300s) ...", flush=True)
                vc_m, phi_m = pred_qumond(basis, cyl_grid, fT_cyl, fK_cyl,
                                           zt, zk, rv, zv, kind="standard")
            elif mkey == "stvg":
                print("\n    (STVG comp_grid ~1020s) ...", flush=True)
                vc_m, phi_m = pred_stvg(basis, cyl_grid, fT_cyl, fK_cyl,
                                         fT_r, fK_r, fT_rv, fK_rv,
                                         zt, zk, rv, zv,
                                         rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z)
            else:
                continue

            predictions[mkey] = (vc_m, phi_m)
            dt = time.time() - t0
            n_D  = _N_D.get(mkey, 2)
            chi2 = (chi2_radial(vc_m, r_line, rr_w, vv_w, ss_w) +
                    chi2_vertical(phi_m, rv, zv, rv, zv, phi_obs, sig_phi, sig_z))
            chi2_nu = chi2 / (N - n_D)
            chi2_dict[mkey] = chi2_nu
            print(f"chi2_nu={chi2_nu:.4f}  ({dt:.1f}s)", flush=True)

        except Exception as e:
            print(f"  ERROR: {e}", flush=True)
            import traceback; traceback.print_exc()

    # â”€â”€ Plot â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print("\nPlotting ...", flush=True)
    fig = make_figure(predictions, chi2_dict, r_line, rv, zv, phi_obs, sig_phi, sig_z,
                      rr_w, vv_w, ss_w)
    fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight")
    print(f"\nSaved: {OUT_PNG}")
    print(f"Total elapsed: {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()


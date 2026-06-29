"""Compare best scenario D (zt+zk free) between Wang 78-pt and 196-pt datasets.

For 78 pts: runs all 4 scenarios (A/B/C/D) fresh using Wang radial data.
For 196 pts: reads from 196pts_all_scenarios_results.csv (already computed).

Output: side-by-side table of chi2_nu and (zt, zk) for HMG and CDM per family.

Disc decomposition (scenarios C/D): McMillan thin/thick surface-density fractions
as proxy for all 4 families.  At zt=zk=1 this reduces exactly to the calibrated
mc100 b50 result.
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
ZETA_BOUNDS = (0.70, 1.30)
DISC_BOUNDS = (0.70, 1.30)
DATA_DIR    = ROOT / "data"
OUT_DIR     = ROOT / "outputs"


# ── Disc fractions (McMillan analytic) ────────────────────────────────────────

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


# ── HMG fits ──────────────────────────────────────────────────────────────────

def fit_hmg_single(r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                   rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                   zeta_fixed=None):
    """Scenarios A (zeta_free) and B (zeta=1): uniform scale."""
    vc_n_at_rv = np.interp(rv, r_grid_mc, vc_n_b50)

    def _call(z):
        vc_m, phi_m, s = predict_hmg_common_s(
            r_line, z * vc_tgt**2, z * vc_n_at_rv**2, z * phi_n,
            rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
        )
        cr = chi2_radial(vc_m, r_line, rr, vv, ss)
        cz = chi2_vertical(phi_m, rv, zv, rv, zv, phi_obs, sig_phi, sig_z)
        return cr + cz, s

    if zeta_fixed is not None:
        chi2, s = _call(float(zeta_fixed))
        return chi2, s, float(zeta_fixed), float(zeta_fixed)

    res = minimize_scalar(lambda z: _safe(_call(z)[0]), bounds=ZETA_BOUNDS,
                          method="bounded", options={"xatol": 1e-5, "maxiter": 200})
    z = float(np.clip(res.x, *ZETA_BOUNDS))
    chi2, s = _call(z)
    return chi2, s, z, z


def fit_hmg_ztzk(r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                 rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                 zt_fixed=None):
    """Scenarios C (zt=1 fixed, zk free) and D (both free): McMillan fractions."""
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

    # Scenario C: zt=1, zk free
    if zt_fixed is not None:
        zt = float(zt_fixed)
        res = minimize_scalar(
            lambda zk: _safe(_call(zt, zk)[0]),
            bounds=DISC_BOUNDS, method="bounded",
            options={"xatol": 1e-5, "maxiter": 200},
        )
        zk = float(np.clip(res.x, *DISC_BOUNDS))
        chi2, s = _call(zt, zk)
        return chi2, s, zt, zk

    # Scenario D: both free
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
    chi2, s = _call(zt_opt, zk_opt)
    return chi2, s, zt_opt, zk_opt


# ── CDM fits ──────────────────────────────────────────────────────────────────

def fit_cdm_single(r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                   rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                   zeta_fixed=None):
    """Scenarios A (zeta_free) and B (zeta=1): uniform scale."""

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
                [-0.30, 1.20, 1.5],  [-0.06, 0.94, 2.0], [-0.50, 1.50, 0.8]]
    bounds3 = [(-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)]

    def _best3(zeta):
        best = _multistart(lambda p: _obj3(p, zeta), starts3, bounds3)
        return (1e10, None) if best is None else (best.fun, best.x)

    def _eval(zeta, theta):
        lr, ls, al = theta
        vc_n = np.sqrt(np.maximum(zeta, 0.0)) * vc_n_b50
        phi  = zeta * phi_n
        rho_s, rs, al_ = einasto_density_from_local(lr, ls, al)
        chi2, _, _ = _cdm_score(
            r_grid_mc, vc_n, phi, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
            lambda r: einasto_mass(r, rho_s, rs, al_),
        )
        return chi2, theta

    if zeta_fixed is not None:
        z = float(zeta_fixed)
        _, theta = _best3(z)
        if theta is None:
            return 1e10, None, z, z
        chi2, theta = _eval(z, theta)
        return chi2, theta, z, z

    _, theta0 = _best3(1.0)
    if theta0 is None:
        theta0 = np.array([-0.27, 0.99, 0.97])
    lr0, ls0, al0 = theta0

    def obj4(p):
        return _obj3([p[1], p[2], p[3]], p[0])

    bounds4 = [ZETA_BOUNDS, (-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)]
    starts4 = [
        [1.0, lr0, ls0, al0], [0.9, lr0, ls0, al0], [1.1, lr0, ls0, al0],
        [0.85, lr0, ls0, al0], [1.15, lr0, ls0, al0],
        [0.7, lr0, ls0, al0], [1.3, lr0, ls0, al0],
        [1.0, -0.27, 0.99, 0.97], [0.9, -0.14, 0.92, 2.0],
    ]
    res4 = _multistart(obj4, starts4, bounds4)
    if res4 is None:
        return fit_cdm_single(r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                              rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                              zeta_fixed=1.0)
    z = float(np.clip(res4.x[0], *ZETA_BOUNDS))
    chi2, theta = _eval(z, res4.x[1:])
    return chi2, theta, z, z


def fit_cdm_ztzk(r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                 rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                 zt_fixed=None):
    """Scenarios C (zt=1, zk free) and D (both free): McMillan fractions."""
    fT_grid, fK_grid = disc_fractions(r_grid_mc)
    fT_rv,   fK_rv   = disc_fractions(rv)

    def _vc_n(zt, zk):
        return np.sqrt(np.maximum(_sc(fT_grid, fK_grid, zt, zk), 0.0)) * vc_n_b50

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
                [-0.30, 1.20, 1.5],  [-0.06, 0.94, 2.0], [-0.50, 1.50, 0.8]]
    bounds3 = [(-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)]

    def _best3(zt, zk):
        best = _multistart(lambda p: _obj3(p, zt, zk), starts3, bounds3)
        return (1e10, None) if best is None else (best.fun, best.x)

    def _eval(zt, zk, theta):
        lr, ls, al = theta
        rho_s, rs, al_ = einasto_density_from_local(lr, ls, al)
        chi2, _, _ = _cdm_score(
            r_grid_mc, _vc_n(zt, zk), _phi(zt, zk),
            rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
            lambda r: einasto_mass(r, rho_s, rs, al_),
        )
        return chi2, theta

    # Scenario C: zt=1, zk free (4D: zk + lr + ls + al)
    if zt_fixed is not None:
        zt = float(zt_fixed)
        _, theta0 = _best3(zt, 1.0)
        if theta0 is None:
            theta0 = np.array([-0.27, 0.99, 0.97])
        lr0, ls0, al0 = theta0

        def obj4_c(p):
            return _obj3([p[1], p[2], p[3]], zt, float(p[0]))

        bounds4_c = [DISC_BOUNDS, (-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)]
        starts4_c = [
            [1.0, lr0, ls0, al0], [0.9, lr0, ls0, al0], [1.1, lr0, ls0, al0],
            [0.7, lr0, ls0, al0], [1.3, lr0, ls0, al0], [1.0, -0.27, 0.99, 0.97],
        ]
        res = _multistart(obj4_c, starts4_c, bounds4_c)
        if res is None:
            _, th = _best3(zt, 1.0)
            chi2, th = _eval(zt, 1.0, th or theta0)
            return chi2, th, zt, 1.0
        zk_opt = float(np.clip(res.x[0], *DISC_BOUNDS))
        chi2, theta = _eval(zt, zk_opt, res.x[1:])
        return chi2, theta, zt, zk_opt

    # Scenario D: both free (5D)
    _, theta0 = _best3(1.0, 1.0)
    if theta0 is None:
        theta0 = np.array([-0.27, 0.99, 0.97])
    lr0, ls0, al0 = theta0

    def obj5(p):
        return _obj3([p[2], p[3], p[4]], float(p[0]), float(p[1]))

    bounds5 = [DISC_BOUNDS, DISC_BOUNDS, (-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)]
    starts5 = [
        [1.0, 1.0, lr0, ls0, al0], [0.9, 1.0, lr0, ls0, al0],
        [1.0, 0.9, lr0, ls0, al0], [1.1, 1.0, lr0, ls0, al0],
        [1.0, 1.1, lr0, ls0, al0], [0.9, 0.9, lr0, ls0, al0],
        [1.1, 1.1, lr0, ls0, al0], [0.8, 1.2, lr0, ls0, al0],
        [1.0, 1.0, -0.14, 0.92, 2.0], [0.9, 1.0, -0.27, 0.99, 0.97],
    ]
    res5 = _multistart(obj5, starts5, bounds5)
    if res5 is None:
        return fit_cdm_ztzk(r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                            rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                            zt_fixed=1.0)
    zt_opt = float(np.clip(res5.x[0], *DISC_BOUNDS))
    zk_opt = float(np.clip(res5.x[1], *DISC_BOUNDS))
    chi2, theta = _eval(zt_opt, zk_opt, res5.x[2:])
    return chi2, theta, zt_opt, zk_opt


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Wang 78-pt observations
    rr_w, vv_w, ss_w = load_wang_radial()
    _rot, vert = load_observations()
    rv, zv, phi_obs, sig_phi, sig_z = vertical_arrays(vert=vert)
    n_wang = len(rr_w) + len(rv)

    # k values per scenario per model (Wang)
    K_wang = {
        "HMG":         {"A": 2, "B": 1, "C": 2, "D": 3},
        "CDM_Einasto": {"A": 4, "B": 3, "C": 4, "D": 5},
    }
    # k values per scenario per model (196-pt)
    K_196 = {
        "HMG":         {"A": 2, "B": 1, "C": 2, "D": 3},
        "CDM_Einasto": {"A": 4, "B": 3, "C": 4, "D": 5},
    }
    N_196 = 196

    print(f"=== Comparison Wang 78-pt vs 196-pt: all 4 disc scenarios ===")
    print(f"Wang: {len(rr_w)} radial + {len(rv)} vertical = {n_wang} pts")
    print(f"196-pt: 152 radial + {len(rv)} vertical = 196 pts  (read from CSV)")
    print(f"Scenarios: A=zeta_free  B=zeta=1  C=zt=1/zk_free  D=zt+zk_free\n")

    # Load 196-pt results from CSV
    csv_196 = OUT_DIR / "196pts_all_scenarios_results.csv"
    res196 = {}
    with open(csv_196, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = (row["config"], row["model"], row["scenario"])
            res196[key] = {"chi2_nu": float(row["chi2_nu"]),
                           "zt": float(row["zt"]), "zk": float(row["zk"]),
                           "k": int(row["k"])}

    # Scenario labels mapping: CSV label -> our scenario letter
    scen_map = {
        "zeta_free": "A", "zeta=1": "B",
        "zt=1_zk_free": "C", "ztzk_free": "D",
    }

    rows_wang = []

    for config in CONFIGS:
        print(f"  [{config}]", flush=True)
        r_line, vc_tgt, phi_n, r_grid_mc, vc_n_b50 = load_family_basis(config)

        for model in ["HMG", "CDM_Einasto"]:
            for scen in ["A", "B", "C", "D"]:
                k = K_wang[model][scen]
                dof = n_wang - k
                label = {"A": "zeta_free", "B": "zeta=1",
                         "C": "zt=1_zk_free", "D": "ztzk_free"}[scen]

                print(f"    {model} scen-{scen} ...", end="  ", flush=True)

                if scen in ("A", "B"):
                    zf = None if scen == "A" else 1.0
                    if model == "HMG":
                        chi2, s, zt, zk = fit_hmg_single(
                            r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                            rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
                            zeta_fixed=zf)
                    else:
                        chi2, theta, zt, zk = fit_cdm_single(
                            r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                            rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
                            zeta_fixed=zf)
                elif scen == "C":
                    if model == "HMG":
                        chi2, s, zt, zk = fit_hmg_ztzk(
                            r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                            rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
                            zt_fixed=1.0)
                    else:
                        chi2, theta, zt, zk = fit_cdm_ztzk(
                            r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                            rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z,
                            zt_fixed=1.0)
                else:  # D
                    if model == "HMG":
                        chi2, s, zt, zk = fit_hmg_ztzk(
                            r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                            rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z)
                    else:
                        chi2, theta, zt, zk = fit_cdm_ztzk(
                            r_line, vc_tgt, r_grid_mc, vc_n_b50, phi_n,
                            rv, zv, rr_w, vv_w, ss_w, phi_obs, sig_phi, sig_z)

                chi2_nu = chi2 / dof
                print(f"chi2_nu={chi2_nu:.4f}  zt={zt:.4f} zk={zk:.4f}")
                rows_wang.append({"config": config, "model": model,
                                  "scenario": label, "k": k, "dof": dof,
                                  "chi2_nu": chi2_nu, "zt": zt, "zk": zk})

    # ── Comparison summary ─────────────────────────────────────────────────────
    print("\n\n" + "=" * 110)
    print("COMPARISON: chi2_nu  (Wang 78-pt  vs  196-pt)  — scenario D (zt+zk free)")
    print("=" * 110)
    print(f"{'Family':<18}  {'--- HMG ---':^35}   {'--- CDM_Einasto ---':^35}")
    print(f"{'':18}  {'Wang(78)':>10} {'196-pt':>10} {'zt_W':>6} {'zk_W':>6} "
          f"  {'Wang(78)':>10} {'196-pt':>10} {'zt_W':>6} {'zk_W':>6}")
    print("-" * 110)
    for config in CONFIGS:
        print(f"  {config:<16}", end="")
        for model in ["HMG", "CDM_Einasto"]:
            row_w = next((r for r in rows_wang if r["config"]==config
                          and r["model"]==model and r["scenario"]=="ztzk_free"), None)
            row_196 = res196.get((config, model, "ztzk_free"))
            nu_w  = row_w["chi2_nu"]  if row_w  else float("nan")
            nu_196= row_196["chi2_nu"]if row_196 else float("nan")
            zt_w  = row_w["zt"]       if row_w  else float("nan")
            zk_w  = row_w["zk"]       if row_w  else float("nan")
            print(f"  {nu_w:10.4f} {nu_196:10.4f} {zt_w:6.3f} {zk_w:6.3f}", end="")
        print()
    print("=" * 110)

    print("\n\nFULL TABLE: chi2_nu for all scenarios (Wang 78-pt only)")
    print("=" * 96)
    print(f"{'Family':<18}  HMG-B  HMG-A  HMG-C  HMG-D   CDM-B  CDM-A  CDM-C  CDM-D")
    print("-" * 96)
    scen_labels = ["zeta=1", "zeta_free", "zt=1_zk_free", "ztzk_free"]
    for config in CONFIGS:
        print(f"  {config:<16}", end="")
        for model in ["HMG", "CDM_Einasto"]:
            for sl in scen_labels:
                row = next((r for r in rows_wang if r["config"]==config
                            and r["model"]==model and r["scenario"]==sl), None)
                v = row["chi2_nu"] if row else float("nan")
                print(f"  {v:6.4f}", end="")
        print()
    print("=" * 96)

    # ── Also show scenario B (zeta=1) for context ─────────────────────────────
    print("\nHMG winner per dataset (scenario D):")
    for config in CONFIGS:
        row_w = next((r for r in rows_wang if r["config"]==config
                      and r["model"]=="HMG" and r["scenario"]=="ztzk_free"), None)
        row_196 = res196.get((config, "HMG", "ztzk_free"))
        if row_w and row_196:
            better_w = "HMG" if row_w["chi2_nu"] < next(
                (r["chi2_nu"] for r in rows_wang if r["config"]==config
                 and r["model"]=="CDM_Einasto" and r["scenario"]=="ztzk_free"),
                float("inf")) else "CDM"
            better_196 = "HMG" if row_196["chi2_nu"] < (
                res196.get((config, "CDM_Einasto", "ztzk_free"), {}).get("chi2_nu", float("inf"))
            ) else "CDM"
            print(f"  {config:<18}: Wang={better_w} (nu={row_w['chi2_nu']:.3f}) "
                  f"  196pt={better_196} (nu={row_196['chi2_nu']:.3f})")

    # ── Save CSV ──────────────────────────────────────────────────────────────
    out_csv = OUT_DIR / "wang78_all_scenarios_results.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["config", "model", "scenario",
                                            "k", "dof", "chi2_nu", "zt", "zk"])
        w.writeheader()
        w.writerows(rows_wang)
    print(f"\nSaved Wang results -> {out_csv}")


if __name__ == "__main__":
    main()

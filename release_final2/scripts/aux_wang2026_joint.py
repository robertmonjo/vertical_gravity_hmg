"""Reproduce Wang+2026 Table 1 with JOINT disc + model optimisation.

Wang+2026 (arXiv:2605.10857) fits rho_sun_thin and rho_sun_thick JOINTLY
with the gravity-model parameters for every row of Table 1.  Free params:
  CDM_Einasto  : 5  (zeta_thin, zeta_thick, log10_rho, log10_rs, alpha)
  CDM_NFW      : 4  (zeta_thin, zeta_thick, log10_rho, log10_rs)
  MOND variants: 2  (zeta_thin, zeta_thick  — a0 fixed)
  HMG_k1       : 3  (zeta_thin, zeta_thick, log_s_HMG)
  STVG         : 4  (zeta_thin, zeta_thick, alpha_STVG, log_mu)

zeta_thin  = rho_sun_thin  / 0.045   (fiducial = 1)
zeta_thick = rho_sun_thick / 0.00525 (fiducial = 1)
Bounds: (0.7, 1.2) for both, generalised across all models.
CDM_Einasto alpha bound: (0.1, 15.0).

Two-stage strategy for CDM models
----------------------------------
Stage 1: fix disc at Wang Table S4 values, optimise DM params only (3-D or
         2-D).  This avoids the local-minimum problem in the 5-D space by
         finding a good DM solution first.
Stage 2: use that DM solution as a warm start for the full 5-D (or 4-D)
         joint optimisation together with a diverse set of cold starts.

NaN guards in every objective (einasto_density_from_local overflows when
alpha >= 10 and rs ~ 1 kpc).

3-basis Poisson superposition (no extra solve per optimizer step):
  phi_N = zeta_thin * phi_thin + zeta_thick * phi_thick + phi_fixed
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.meta_path = [f for f in sys.meta_path if getattr(f, '__name__', '') != '_EditableFinder']

from vgrav.observations import load_observations, vertical_arrays
from vgrav.baryonic import (
    stellar_density, gas_density, bulge_density,
    make_radial_grid, build_component_grid_from_rho_cyl,
)
from vgrav.solver import (
    make_grid, solve_newtonian, phi_difference,
    radial_speed, blend_outer,
)
from vgrav.models import (
    predict_mond_proxy,
    _cdm_score,
    nfw_density_from_local, nfw_mass,
    einasto_density_from_local, einasto_mass,
    hmg_radial, hmg_eq27_vertical,
    predict_stvg,
)
from vgrav.chi2 import chi2_radial, chi2_vertical
from vgrav._constants import G

# ── Disc normalisation scales ────────────────────────────────────────────────
ZETA_THIN_INIT  = 0.0462  / 0.045    # 1.0267  (Wang Table S4, Einasto)
ZETA_THICK_INIT = 0.00511 / 0.00525  # 0.9733  (Wang Table S4, Einasto)

ZETA_THIN_BOUNDS  = (0.7, 1.2)   # generalised for all models
ZETA_THICK_BOUNDS = (0.7, 1.2)

MODEL_K = {
    "cdm_einasto": 5, "cdm_nfw": 4,
    "qumond_simple": 2, "qumond_standard": 2, "qumond_mls": 2,
    "hmg_k1": 3,
    "stvg": 4,
}
WANG_TABLE1 = {
    "cdm_einasto": 1.22, "cdm_nfw": 1.27, "stvg": 1.58,
    "qumond_simple": 3.94, "qumond_standard": 4.21, "qumond_mls": 3.90,
}


def load_wang_radial(root: Path):
    p = root / "data" / "wang2026_rotation_curve.csv"
    rr, vv, ss = [], [], []
    with open(p, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rr.append(float(row["R_kpc"]))
            vv.append(float(row["vc_kms"]))
            ss.append(float(row["sigma_total_kms"]))
    return np.array(rr), np.array(vv), np.array(ss)


def _safe(val: float, fallback: float = 1e10) -> float:
    """Return val if finite, else fallback."""
    return val if np.isfinite(val) else fallback


def main() -> None:
    rr_w, vv_w, ss_w = load_wang_radial(ROOT)
    _rot, vert = load_observations()
    rv, zv, phi_obs, sig_phi, sig_z = vertical_arrays(vert=vert)
    n_wang = len(rr_w) + len(rv)

    print("=== Wang+2026 Table 1 — joint disc + model optimisation (v3) ===")
    print(f"Data: {len(rr_w)} radial + {len(rv)} vertical = {n_wang} pts")
    print(f"Bounds: zeta_thin={ZETA_THIN_BOUNDS}  zeta_thick={ZETA_THICK_BOUNDS}")
    print()

    print("Building grid + Poisson basis (3 solves)...", flush=True)
    cyl_grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
    RR, ZZ = np.meshgrid(cyl_grid.R, cyl_grid.z, indexing="ij")

    rho_thin  = stellar_density(RR, ZZ, True,  scale=1.0)
    rho_thick = stellar_density(RR, ZZ, False, scale=1.0)
    rho_gas   = gas_density(RR, ZZ, True) + gas_density(RR, ZZ, False)
    rho_bulge = bulge_density(RR, ZZ)
    rho_fixed = rho_gas + rho_bulge

    mass_thin,  phi_thin  = solve_newtonian(cyl_grid, rho_thin)
    mass_thick, phi_thick = solve_newtonian(cyl_grid, rho_thick)
    mass_fixed, phi_fixed = solve_newtonian(cyl_grid, rho_fixed)
    print("Basis ready.\n", flush=True)

    r_grid = make_radial_grid(r_obs=rr_w)

    def baryonic(zt: float, zk: float):
        phi_N  = zt * phi_thin + zk * phi_thick + phi_fixed
        mass_N = zt * mass_thin + zk * mass_thick + mass_fixed
        vc_N   = radial_speed(cyl_grid, phi_N, r_grid)
        vc_N   = blend_outer(r_grid, vc_N,
                             np.sqrt(G * mass_N / np.maximum(r_grid, 1e-9)))
        phi_n  = phi_difference(cyl_grid, phi_N, rv, zv)
        v2vert = np.interp(rv, r_grid, vc_N ** 2)
        return vc_N, phi_n, v2vert

    def chi2_total(vc_m, phi_m):
        cr = chi2_radial(vc_m, r_grid, rr_w, vv_w, ss_w)
        cz = chi2_vertical(phi_m, rv, zv, rv, zv, phi_obs, sig_phi, sig_z)
        return cr + cz

    def multistart(obj, x0_list, bounds):
        best = None
        for x0 in x0_list:
            try:
                r = minimize(obj, x0, method="L-BFGS-B", bounds=bounds,
                             options={"maxiter": 800, "ftol": 1e-13})
                if not np.isfinite(r.fun):
                    continue
                if best is None or r.fun < best.fun:
                    best = r
            except Exception:
                pass
        return best

    results    = {}
    final_vc   = {}
    final_phi  = {}

    # ── CDM_Einasto: two-stage optimisation ─────────────────────────────────
    print("Fitting CDM_Einasto (5 params) — two-stage ...", flush=True)

    ZT, ZK = ZETA_THIN_INIT, ZETA_THICK_INIT
    BOUNDS_DM_E = [(-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)]

    # Stage 1: fix disc at Wang values, optimise 3 DM params
    vc_N0, phi_n0, _ = baryonic(ZT, ZK)

    def obj_dm_e(p_dm):
        lr, ls, al = p_dm
        try:
            rho_s, rs, al_ = einasto_density_from_local(lr, ls, al)
            if not (np.isfinite(rho_s) and 0 < rho_s < 1e20):
                return 1e10
            chi2, _, _ = _cdm_score(r_grid, vc_N0, phi_n0, rv, zv, rr_w, vv_w, ss_w,
                                     phi_obs, sig_phi, sig_z,
                                     lambda r: einasto_mass(r, rho_s, rs, al_))
            return _safe(chi2)
        except Exception:
            return 1e10

    starts_dm_e = [
        [-0.06, 0.94,  2.0],
        [-0.06, 0.94,  6.0],
        [-0.06, 0.94,  8.0],
        [-0.06, 0.94, 10.0],
        [-0.06, 0.94, 12.0],
        [-0.27, 0.99, 0.97],
        [-0.14, 0.92, 2.0],
        [-0.30, 1.20, 1.5],
        [-0.50, 1.50, 0.8],
    ]
    res_dm_e = multistart(obj_dm_e, starts_dm_e, BOUNDS_DM_E)
    lr_w, ls_w, al_w = res_dm_e.x
    print(f"  Stage-1 DM: log_rho={lr_w:.3f} log_rs={ls_w:.3f} alpha={al_w:.3f}"
          f"  chi2={res_dm_e.fun:.1f}  chi2_nu={res_dm_e.fun/(n_wang-3):.4f}",
          flush=True)

    # Stage 2: warm start + diverse cold starts over full 5-D space
    BOUNDS_E5 = [ZETA_THIN_BOUNDS, ZETA_THICK_BOUNDS,
                 (-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)]

    def obj_cdm_e(p):
        zt, zk, lr, ls, al = p
        try:
            vc_N, phi_n, _ = baryonic(zt, zk)
            rho_s, rs, al_ = einasto_density_from_local(lr, ls, al)
            if not (np.isfinite(rho_s) and 0 < rho_s < 1e20):
                return 1e10
            chi2, _, _ = _cdm_score(r_grid, vc_N, phi_n, rv, zv, rr_w, vv_w, ss_w,
                                     phi_obs, sig_phi, sig_z,
                                     lambda r: einasto_mass(r, rho_s, rs, al_))
            return _safe(chi2)
        except Exception:
            return 1e10

    starts_e = [
        # Warm starts from Stage-1 best DM, vary disc
        [ZT,  ZK,  lr_w, ls_w, al_w],
        [0.95, 0.95, lr_w, ls_w, al_w],
        [1.05, 1.05, lr_w, ls_w, al_w],
        [0.90, 0.90, lr_w, ls_w, al_w],
        [1.10, 1.10, lr_w, ls_w, al_w],
        [0.95, 1.00, lr_w, ls_w, al_w],
        [1.05, 0.95, lr_w, ls_w, al_w],
        # Cold starts with high alpha
        [ZT, ZK, -0.06, 0.94,  8.0],
        [ZT, ZK, -0.06, 0.94, 10.0],
        [ZT, ZK, -0.06, 0.94, 12.0],
        [1.0, 0.97, -0.05, 0.95, 8.0],
        # Low alpha cold starts
        [ZT, ZK, -0.27, 0.99, 0.97],
        [1.0, 1.0, -0.30, 1.20, 1.5],
        [0.9, 0.9, -0.50, 1.50, 0.8],
    ]

    res_e = multistart(obj_cdm_e, starts_e, BOUNDS_E5)
    zt_e, zk_e, lr_e, ls_e, al_e = res_e.x
    vc_N, phi_n, _ = baryonic(zt_e, zk_e)
    rho_s, rs, al_ = einasto_density_from_local(lr_e, ls_e, al_e)
    _, vc_e, phi_e = _cdm_score(r_grid, vc_N, phi_n, rv, zv, rr_w, vv_w, ss_w,
                                phi_obs, sig_phi, sig_z,
                                lambda r: einasto_mass(r, rho_s, rs, al_))
    chi2_e = chi2_total(vc_e, phi_e)
    dof_e  = n_wang - MODEL_K["cdm_einasto"]
    cr_e   = chi2_radial(vc_e, r_grid, rr_w, vv_w, ss_w)
    results["cdm_einasto"]   = (chi2_e, res_e.x)
    final_vc["cdm_einasto"]  = vc_e
    final_phi["cdm_einasto"] = phi_e
    print(f"  Stage-2: zt={zt_e:.3f} zk={zk_e:.3f}  "
          f"log_rho={lr_e:.3f} log_rs={ls_e:.3f} alpha={al_e:.3f}")
    print(f"  chi2={chi2_e:.2f}  chi2_nu={chi2_e/dof_e:.4f}  "
          f"[rad={cr_e:.1f}  vert={chi2_e-cr_e:.1f}]  Wang: 1.22", flush=True)

    # ── CDM_NFW: two-stage ──────────────────────────────────────────────────
    print("\nFitting CDM_NFW (4 params) — two-stage ...", flush=True)

    BOUNDS_DM_N = [(-3.0, 1.0), (0.0, 2.3)]

    def obj_dm_n(p_dm):
        lr, ls = p_dm
        try:
            rho_s, rs = nfw_density_from_local(lr, ls)
            chi2, _, _ = _cdm_score(r_grid, vc_N0, phi_n0, rv, zv, rr_w, vv_w, ss_w,
                                     phi_obs, sig_phi, sig_z,
                                     lambda r: nfw_mass(r, rho_s, rs))
            return _safe(chi2)
        except Exception:
            return 1e10

    starts_dm_n = [[-0.46, 1.27], [-0.30, 1.50], [-0.60, 1.00],
                   [-0.20, 1.80], [-0.70, 0.80]]
    res_dm_n = multistart(obj_dm_n, starts_dm_n, BOUNDS_DM_N)
    lr_wn, ls_wn = res_dm_n.x
    print(f"  Stage-1 DM: log_rho={lr_wn:.3f} log_rs={ls_wn:.3f}"
          f"  chi2={res_dm_n.fun:.1f}  chi2_nu={res_dm_n.fun/(n_wang-2):.4f}",
          flush=True)

    BOUNDS_N4 = [ZETA_THIN_BOUNDS, ZETA_THICK_BOUNDS, (-3.0, 1.0), (0.0, 2.3)]

    def obj_cdm_n(p):
        zt, zk, lr, ls = p
        try:
            vc_N, phi_n, _ = baryonic(zt, zk)
            rho_s, rs = nfw_density_from_local(lr, ls)
            chi2, _, _ = _cdm_score(r_grid, vc_N, phi_n, rv, zv, rr_w, vv_w, ss_w,
                                     phi_obs, sig_phi, sig_z,
                                     lambda r: nfw_mass(r, rho_s, rs))
            return _safe(chi2)
        except Exception:
            return 1e10

    starts_n = [
        [ZT,  ZK,  lr_wn, ls_wn],
        [0.95, 0.95, lr_wn, ls_wn],
        [1.05, 1.05, lr_wn, ls_wn],
        [0.90, 0.90, lr_wn, ls_wn],
        [1.10, 1.10, lr_wn, ls_wn],
        [ZT, ZK, -0.46, 1.27],
        [1.0, 1.0, -0.30, 1.50],
        [0.9, 0.9, -0.60, 1.00],
        [1.1, 1.1, -0.20, 1.80],
    ]
    res_n = multistart(obj_cdm_n, starts_n, BOUNDS_N4)
    zt_n, zk_n, lr_n, ls_n = res_n.x
    vc_N, phi_n, _ = baryonic(zt_n, zk_n)
    rho_s, rs = nfw_density_from_local(lr_n, ls_n)
    _, vc_nfw, phi_nfw = _cdm_score(r_grid, vc_N, phi_n, rv, zv, rr_w, vv_w, ss_w,
                                    phi_obs, sig_phi, sig_z,
                                    lambda r: nfw_mass(r, rho_s, rs))
    chi2_n = chi2_total(vc_nfw, phi_nfw)
    dof_n  = n_wang - MODEL_K["cdm_nfw"]
    cr_n   = chi2_radial(vc_nfw, r_grid, rr_w, vv_w, ss_w)
    results["cdm_nfw"]   = (chi2_n, res_n.x)
    final_vc["cdm_nfw"]  = vc_nfw
    final_phi["cdm_nfw"] = phi_nfw
    print(f"  Stage-2: zt={zt_n:.3f} zk={zk_n:.3f}  "
          f"log_rho={lr_n:.3f} log_rs={ls_n:.3f}")
    print(f"  chi2={chi2_n:.2f}  chi2_nu={chi2_n/dof_n:.4f}  "
          f"[rad={cr_n:.1f}  vert={chi2_n-cr_n:.1f}]  Wang: 1.27", flush=True)

    # ── QUMOND variants (2 params each) ─────────────────────────────────────
    qumond_kinds = {"qumond_simple": "simple", "qumond_standard": "standard",
                    "qumond_mls": "rar"}
    for tag, kind in qumond_kinds.items():
        print(f"\nFitting {tag} (2 params) ...", flush=True)

        def obj_mond(p, kind=kind):
            zt, zk = p
            try:
                vc_N, phi_n, _ = baryonic(zt, zk)
                vc_m, phi_m = predict_mond_proxy(r_grid, vc_N, phi_n, rv, kind=kind)
                return _safe(chi2_total(vc_m, phi_m))
            except Exception:
                return 1e10

        starts_m = [
            [ZT,  ZK],
            [1.0, 1.0],
            [0.8, 1.0],
            [1.2, 1.0],
            [1.0, 0.7],
            [1.0, 1.2],
            [0.9, 1.2],
            [0.7, 0.7],
            [0.7, 1.0],
        ]
        bounds_m = [ZETA_THIN_BOUNDS, ZETA_THICK_BOUNDS]
        res_m = multistart(obj_mond, starts_m, bounds_m)
        zt_m, zk_m = res_m.x
        vc_N, phi_n, _ = baryonic(zt_m, zk_m)
        vc_mq, phi_mq = predict_mond_proxy(r_grid, vc_N, phi_n, rv, kind=kind)
        chi2_m = chi2_total(vc_mq, phi_mq)
        dof_m  = n_wang - MODEL_K[tag]
        cr_m   = chi2_radial(vc_mq, r_grid, rr_w, vv_w, ss_w)
        results[tag]   = (chi2_m, res_m.x)
        final_vc[tag]  = vc_mq
        final_phi[tag] = phi_mq
        wang = WANG_TABLE1.get(tag, "—")
        print(f"  zt={zt_m:.3f} zk={zk_m:.3f}  "
              f"chi2={chi2_m:.2f}  chi2_nu={chi2_m/dof_m:.4f}  "
              f"[rad={cr_m:.1f}  vert={chi2_m-cr_m:.1f}]  Wang: {wang}")

    # ── HMG_k1 (3 params) ───────────────────────────────────────────────────
    print("\nFitting HMG_k1 (3 params) ...", flush=True)

    def obj_hmg(p):
        zt, zk, log_s = p
        try:
            vc_N, phi_n, v2vert = baryonic(zt, zk)
            s_hmg = math.exp(float(log_s))
            vc_m  = hmg_radial(vc_N ** 2, r_grid, s_hmg)
            phi_m = hmg_eq27_vertical(rv, zv, v2vert, phi_n, s_hmg)
            return _safe(chi2_total(vc_m, phi_m))
        except Exception:
            return 1e10

    starts_h = [
        [ZT,  ZK,  math.log(1.0)],
        [1.0, 1.0, math.log(2.0)],
        [0.9, 0.9, math.log(5.0)],
        [1.1, 1.1, math.log(0.5)],
        [0.8, 0.8, math.log(3.0)],
        [1.2, 1.2, math.log(1.5)],
        [0.7, 0.7, math.log(1.0)],
        [0.7, 1.0, math.log(2.0)],
        [1.0, 0.7, math.log(1.5)],
    ]
    bounds_h = [ZETA_THIN_BOUNDS, ZETA_THICK_BOUNDS, (0.0, math.log(300.0))]
    res_h = multistart(obj_hmg, starts_h, bounds_h)
    zt_h, zk_h, log_s_h = res_h.x
    vc_N, phi_n, v2vert = baryonic(zt_h, zk_h)
    s_h = math.exp(float(log_s_h))
    vc_hmg  = hmg_radial(vc_N ** 2, r_grid, s_h)
    phi_hmg = hmg_eq27_vertical(rv, zv, v2vert, phi_n, s_h)
    chi2_h = chi2_total(vc_hmg, phi_hmg)
    dof_h  = n_wang - MODEL_K["hmg_k1"]
    cr_h   = chi2_radial(vc_hmg, r_grid, rr_w, vv_w, ss_w)
    results["hmg_k1"]   = (chi2_h, res_h.x)
    final_vc["hmg_k1"]  = vc_hmg
    final_phi["hmg_k1"] = phi_hmg
    print(f"  zt={zt_h:.3f} zk={zk_h:.3f} s_HMG={s_h:.3f}  "
          f"chi2={chi2_h:.2f}  chi2_nu={chi2_h/dof_h:.4f}  "
          f"[rad={cr_h:.1f}  vert={chi2_h-cr_h:.1f}]", flush=True)

    # ── STVG (4 params) ──────────────────────────────────────────────────────
    print("\nFitting STVG (4 params, slow — rebuilds disc grid per step) ...",
          flush=True)

    def obj_stvg(p):
        zt, zk, alp, log_mu = p
        try:
            mu = math.exp(float(log_mu))
            vc_N, phi_n, _ = baryonic(zt, zk)
            rho_disc = zt * rho_thin + zk * rho_thick + rho_gas
            cg = build_component_grid_from_rho_cyl(rho_disc, cyl_grid)
            vc_m, phi_m = predict_stvg(r_grid, vc_N, phi_n, rv, zv, cg,
                                       alpha=float(alp), mu=float(mu))
            return _safe(chi2_total(vc_m, phi_m))
        except Exception:
            return 1e10

    starts_s = [
        [ZT,  ZK,  10.68, math.log(0.07)],
        [1.0, 1.0,  5.0,  math.log(0.10)],
        [1.0, 1.0, 20.0,  math.log(0.05)],
        [0.9, 0.9, 10.0,  math.log(0.07)],
        [1.1, 1.1, 15.0,  math.log(0.08)],
        [0.8, 0.8, 10.68, math.log(0.07)],
    ]
    bounds_s = [ZETA_THIN_BOUNDS, ZETA_THICK_BOUNDS,
                (0.5, 200.0), (math.log(0.001), math.log(5.0))]
    res_s = multistart(obj_stvg, starts_s, bounds_s)
    zt_s, zk_s, alp_s, lmu_s = res_s.x
    vc_N, phi_n, _ = baryonic(zt_s, zk_s)
    mu_s = math.exp(float(lmu_s))
    rho_disc_s = zt_s * rho_thin + zk_s * rho_thick + rho_gas
    cg_s = build_component_grid_from_rho_cyl(rho_disc_s, cyl_grid)
    vc_stvg, phi_stvg = predict_stvg(r_grid, vc_N, phi_n, rv, zv, cg_s,
                                     alpha=float(alp_s), mu=float(mu_s))
    chi2_s = chi2_total(vc_stvg, phi_stvg)
    dof_s  = n_wang - MODEL_K["stvg"]
    cr_s   = chi2_radial(vc_stvg, r_grid, rr_w, vv_w, ss_w)
    results["stvg"]   = (chi2_s, res_s.x)
    final_vc["stvg"]  = vc_stvg
    final_phi["stvg"] = phi_stvg
    print(f"  zt={zt_s:.3f} zk={zk_s:.3f} alpha={alp_s:.3f} mu={mu_s:.4f}  "
          f"chi2={chi2_s:.2f}  chi2_nu={chi2_s/dof_s:.4f}  "
          f"[rad={cr_s:.1f}  vert={chi2_s-cr_s:.1f}]  Wang: 1.58", flush=True)

    # ── Summary ───────────────────────────────────────────────────────────────
    print()
    print("=" * 78)
    print(f"{'Model':<20} {'k':>3} {'dof':>4} {'chi2_nu':>9} {'Wang':>6}  "
          f"{'chi2_nu_rad':>11}  {'chi2_nu_vert':>12}")
    print("=" * 78)
    for model, (chi2_tot, _) in results.items():
        k   = MODEL_K[model]
        dof = n_wang - k
        nu  = chi2_tot / dof
        pub = WANG_TABLE1.get(model, "—")
        pub_s = f"{pub:.2f}" if isinstance(pub, float) else pub
        vc_m, phi_m = final_vc[model], final_phi[model]
        cr = chi2_radial(vc_m, r_grid, rr_w, vv_w, ss_w)
        cz = chi2_vertical(phi_m, rv, zv, rv, zv, phi_obs, sig_phi, sig_z)
        print(f"  {model:<18} {k:>3} {dof:>4} {nu:>9.3f} {pub_s:>6}  "
              f"{cr/dof:>11.3f}  {cz/dof:>12.3f}")
    print("=" * 78)

    # ── Save CSV ──────────────────────────────────────────────────────────────
    out = ROOT / "outputs" / "wang2026_joint_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "k", "dof", "chi2", "chi2_nu", "wang_table1", "params"])
        for model, (chi2_tot, params) in results.items():
            k = MODEL_K[model]; dof = n_wang - k
            w.writerow([model, k, dof, f"{chi2_tot:.4f}", f"{chi2_tot/dof:.6f}",
                        WANG_TABLE1.get(model, ""),
                        ",".join(f"{v:.6f}" for v in params)])
    print(f"\nSaved → {out}", flush=True)


if __name__ == "__main__":
    main()

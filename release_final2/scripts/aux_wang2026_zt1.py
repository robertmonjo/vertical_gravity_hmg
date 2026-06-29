"""Wang+2026 joint fit with zeta_thin FIXED = 1.0 for all models.

Tests the impact of fixing the thin disc normalization vs letting it float.
Only zeta_thick is free (bounds 0.7–1.2); model params as usual.

k counts:
  CDM_Einasto : 4  (zeta_thick, log_rho, log_rs, alpha)
  CDM_NFW     : 3  (zeta_thick, log_rho, log_rs)
  HMG_k1      : 2  (zeta_thick, log_s)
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
from vgrav.baryonic import stellar_density, gas_density, bulge_density, make_radial_grid
from vgrav.solver import make_grid, solve_newtonian, phi_difference, radial_speed, blend_outer
from vgrav.models import (
    _cdm_score, nfw_density_from_local, nfw_mass,
    einasto_density_from_local, einasto_mass,
    hmg_radial, hmg_eq27_vertical,
)
from vgrav.chi2 import chi2_radial, chi2_vertical
from vgrav._constants import G

ZETA_THIN_FIXED  = 1.0              # fixed for all models
ZETA_THICK_INIT  = 0.00511 / 0.00525   # 0.9733
ZETA_THICK_BOUNDS = (0.7, 1.2)

WANG_TABLE1 = {"cdm_einasto": 1.22, "cdm_nfw": 1.27}
MODEL_K     = {"cdm_einasto": 4, "cdm_nfw": 3, "hmg_k1": 2}


def load_wang_radial(root: Path):
    p = root / "data" / "wang2026_rotation_curve.csv"
    rr, vv, ss = [], [], []
    with open(p, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rr.append(float(row["R_kpc"]))
            vv.append(float(row["vc_kms"]))
            ss.append(float(row["sigma_total_kms"]))
    return np.array(rr), np.array(vv), np.array(ss)


def _safe(v: float) -> float:
    return v if np.isfinite(v) else 1e10


def main() -> None:
    rr_w, vv_w, ss_w = load_wang_radial(ROOT)
    _rot, vert = load_observations()
    rv, zv, phi_obs, sig_phi, sig_z = vertical_arrays(vert=vert)
    n_wang = len(rr_w) + len(rv)

    print("=== Wang+2026 — zeta_thin FIXED = 1.0 ===")
    print(f"Data: {len(rr_w)} radial + {len(rv)} vertical = {n_wang} pts")
    print(f"zeta_thick bounds: {ZETA_THICK_BOUNDS}")
    print()

    print("Building grid + Poisson basis ...", flush=True)
    cyl_grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
    RR, ZZ = np.meshgrid(cyl_grid.R, cyl_grid.z, indexing="ij")

    rho_thin  = stellar_density(RR, ZZ, True,  scale=1.0)
    rho_thick = stellar_density(RR, ZZ, False, scale=1.0)
    rho_fixed = gas_density(RR, ZZ, True) + gas_density(RR, ZZ, False) + bulge_density(RR, ZZ)

    mass_thin,  phi_thin  = solve_newtonian(cyl_grid, rho_thin)
    mass_thick, phi_thick = solve_newtonian(cyl_grid, rho_thick)
    mass_fixed, phi_fixed = solve_newtonian(cyl_grid, rho_fixed)

    # Thin disc contribution is fixed at zt=1 — precompute once
    phi_thin1  = phi_thin   # already at scale=1
    mass_thin1 = mass_thin
    print("Basis ready.\n", flush=True)

    r_grid = make_radial_grid(r_obs=rr_w)

    def baryonic(zk: float):
        """Baryonic curves with zt=1.0 fixed, only zk free."""
        phi_N  = phi_thin1 + zk * phi_thick + phi_fixed
        mass_N = mass_thin1 + zk * mass_thick + mass_fixed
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

    results = {}

    # ── CDM_Einasto (4 params: zk, lr, ls, al) ──────────────────────────────
    print("Fitting CDM_Einasto  [zt=1 fixed, 4 params] ...", flush=True)

    # Stage 1: fix zk=ZETA_THICK_INIT, find best DM (3D)
    vc_N0, phi_n0, _ = baryonic(ZETA_THICK_INIT)
    BOUNDS_DM_E = [(-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)]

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

    res_dm_e = multistart(obj_dm_e, [
        [-0.06, 0.94, 8.0], [-0.06, 0.94, 10.0], [-0.06, 0.94, 12.0],
        [-0.27, 0.99, 0.97], [-0.14, 0.92, 2.0], [-0.30, 1.20, 1.5],
    ], BOUNDS_DM_E)
    lr_w, ls_w, al_w = res_dm_e.x
    print(f"  Stage-1: log_rho={lr_w:.3f} log_rs={ls_w:.3f} alpha={al_w:.3f}"
          f"  chi2_nu={res_dm_e.fun/(n_wang-3):.4f}", flush=True)

    # Stage 2: free zk + DM params (4D)
    def obj_cdm_e(p):
        zk, lr, ls, al = p
        try:
            vc_N, phi_n, _ = baryonic(zk)
            rho_s, rs, al_ = einasto_density_from_local(lr, ls, al)
            if not (np.isfinite(rho_s) and 0 < rho_s < 1e20):
                return 1e10
            chi2, _, _ = _cdm_score(r_grid, vc_N, phi_n, rv, zv, rr_w, vv_w, ss_w,
                                     phi_obs, sig_phi, sig_z,
                                     lambda r: einasto_mass(r, rho_s, rs, al_))
            return _safe(chi2)
        except Exception:
            return 1e10

    bounds_e4 = [ZETA_THICK_BOUNDS, (-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)]
    starts_e = [
        [ZETA_THICK_INIT, lr_w, ls_w, al_w],
        [0.90, lr_w, ls_w, al_w],
        [1.00, lr_w, ls_w, al_w],
        [1.10, lr_w, ls_w, al_w],
        [0.80, lr_w, ls_w, al_w],
        [ZETA_THICK_INIT, -0.06, 0.94, 8.0],
        [ZETA_THICK_INIT, -0.06, 0.94, 10.0],
        [0.90, -0.06, 0.94, 10.0],
        [1.10, -0.27, 0.99, 0.97],
    ]
    res_e = multistart(obj_cdm_e, starts_e, bounds_e4)
    zk_e, lr_e, ls_e, al_e = res_e.x
    vc_N, phi_n, _ = baryonic(zk_e)
    rho_s, rs, al_ = einasto_density_from_local(lr_e, ls_e, al_e)
    _, vc_e, phi_e = _cdm_score(r_grid, vc_N, phi_n, rv, zv, rr_w, vv_w, ss_w,
                                phi_obs, sig_phi, sig_z,
                                lambda r: einasto_mass(r, rho_s, rs, al_))
    chi2_e = chi2_total(vc_e, phi_e)
    dof_e  = n_wang - MODEL_K["cdm_einasto"]
    cr_e   = chi2_radial(vc_e, r_grid, rr_w, vv_w, ss_w)
    results["cdm_einasto"] = (chi2_e, [1.0, zk_e, lr_e, ls_e, al_e])
    print(f"  zt=1.000 zk={zk_e:.3f}  log_rho={lr_e:.3f} log_rs={ls_e:.3f} alpha={al_e:.3f}")
    print(f"  chi2={chi2_e:.2f}  chi2_nu={chi2_e/dof_e:.4f}  "
          f"[rad={cr_e:.1f}  vert={chi2_e-cr_e:.1f}]  Wang: 1.22", flush=True)

    # ── CDM_NFW (3 params: zk, lr, ls) ──────────────────────────────────────
    print("\nFitting CDM_NFW  [zt=1 fixed, 3 params] ...", flush=True)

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

    res_dm_n = multistart(obj_dm_n, [
        [-0.46, 1.27], [-0.30, 1.50], [-0.60, 1.00], [-0.20, 1.80],
    ], [(-3.0, 1.0), (0.0, 2.3)])
    lr_wn, ls_wn = res_dm_n.x

    def obj_cdm_n(p):
        zk, lr, ls = p
        try:
            vc_N, phi_n, _ = baryonic(zk)
            rho_s, rs = nfw_density_from_local(lr, ls)
            chi2, _, _ = _cdm_score(r_grid, vc_N, phi_n, rv, zv, rr_w, vv_w, ss_w,
                                     phi_obs, sig_phi, sig_z,
                                     lambda r: nfw_mass(r, rho_s, rs))
            return _safe(chi2)
        except Exception:
            return 1e10

    bounds_n3 = [ZETA_THICK_BOUNDS, (-3.0, 1.0), (0.0, 2.3)]
    starts_n = [
        [ZETA_THICK_INIT, lr_wn, ls_wn],
        [0.90, lr_wn, ls_wn], [1.00, lr_wn, ls_wn], [1.10, lr_wn, ls_wn],
        [0.80, lr_wn, ls_wn], [ZETA_THICK_INIT, -0.46, 1.27],
        [0.90, -0.30, 1.50],  [1.10, -0.60, 1.00],
    ]
    res_n = multistart(obj_cdm_n, starts_n, bounds_n3)
    zk_n, lr_n, ls_n = res_n.x
    vc_N, phi_n, _ = baryonic(zk_n)
    rho_s, rs = nfw_density_from_local(lr_n, ls_n)
    _, vc_nfw, phi_nfw = _cdm_score(r_grid, vc_N, phi_n, rv, zv, rr_w, vv_w, ss_w,
                                    phi_obs, sig_phi, sig_z,
                                    lambda r: nfw_mass(r, rho_s, rs))
    chi2_n = chi2_total(vc_nfw, phi_nfw)
    dof_n  = n_wang - MODEL_K["cdm_nfw"]
    cr_n   = chi2_radial(vc_nfw, r_grid, rr_w, vv_w, ss_w)
    results["cdm_nfw"] = (chi2_n, [1.0, zk_n, lr_n, ls_n])
    print(f"  zt=1.000 zk={zk_n:.3f}  log_rho={lr_n:.3f} log_rs={ls_n:.3f}")
    print(f"  chi2={chi2_n:.2f}  chi2_nu={chi2_n/dof_n:.4f}  "
          f"[rad={cr_n:.1f}  vert={chi2_n-cr_n:.1f}]  Wang: 1.27", flush=True)

    # ── HMG_k1 (2 params: zk, log_s) ────────────────────────────────────────
    print("\nFitting HMG_k1  [zt=1 fixed, 2 params] ...", flush=True)

    def obj_hmg(p):
        zk, log_s = p
        try:
            vc_N, phi_n, v2vert = baryonic(zk)
            s = math.exp(float(log_s))
            vc_m  = hmg_radial(vc_N ** 2, r_grid, s)
            phi_m = hmg_eq27_vertical(rv, zv, v2vert, phi_n, s)
            return _safe(chi2_total(vc_m, phi_m))
        except Exception:
            return 1e10

    starts_h = [
        [ZETA_THICK_INIT, math.log(1.0)],
        [1.0,  math.log(2.0)],
        [0.9,  math.log(5.0)],
        [1.1,  math.log(0.5)],
        [0.8,  math.log(3.0)],
        [1.2,  math.log(1.5)],
        [0.7,  math.log(1.0)],
        [0.7,  math.log(2.0)],
        [1.0,  math.log(1.3)],
    ]
    bounds_h2 = [ZETA_THICK_BOUNDS, (0.0, math.log(300.0))]
    res_h = multistart(obj_hmg, starts_h, bounds_h2)
    zk_h, log_s_h = res_h.x
    vc_N, phi_n, v2vert = baryonic(zk_h)
    s_h = math.exp(float(log_s_h))
    vc_hmg  = hmg_radial(vc_N ** 2, r_grid, s_h)
    phi_hmg = hmg_eq27_vertical(rv, zv, v2vert, phi_n, s_h)
    chi2_h = chi2_total(vc_hmg, phi_hmg)
    dof_h  = n_wang - MODEL_K["hmg_k1"]
    cr_h   = chi2_radial(vc_hmg, r_grid, rr_w, vv_w, ss_w)
    results["hmg_k1"] = (chi2_h, [1.0, zk_h, s_h])
    print(f"  zt=1.000 zk={zk_h:.3f}  s_HMG={s_h:.3f}")
    print(f"  chi2={chi2_h:.2f}  chi2_nu={chi2_h/dof_h:.4f}  "
          f"[rad={cr_h:.1f}  vert={chi2_h-cr_h:.1f}]", flush=True)

    # ── Summary ───────────────────────────────────────────────────────────────
    print()
    print("=" * 70)
    print(f"  {'Model':<16} {'k':>2} {'dof':>4} {'chi2_nu':>8}  "
          f"{'Wang':>6}  {'zk':>6}  note")
    print("=" * 70)
    rows = [
        ("cdm_einasto", chi2_e, dof_e, zk_e, "1.22"),
        ("cdm_nfw",     chi2_n, dof_n, zk_n, "1.27"),
        ("hmg_k1",      chi2_h, dof_h, zk_h, "—"),
    ]
    for model, chi2, dof, zk, wang in rows:
        k = MODEL_K[model]
        nu = chi2 / dof
        bound = " ← bound" if abs(zk - 0.7) < 0.001 or abs(zk - 1.2) < 0.001 else ""
        print(f"  {model:<16} {k:>2} {dof:>4} {nu:>8.4f}  {wang:>6}  {zk:>6.3f}{bound}")
    print("=" * 70)

    # ── Save CSV ──────────────────────────────────────────────────────────────
    out = ROOT / "outputs" / "wang2026_zt1_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "k", "dof", "chi2", "chi2_nu", "wang_table1", "params"])
        for model, (chi2, params) in results.items():
            k = MODEL_K[model]; dof = n_wang - k
            w.writerow([model, k, dof, f"{chi2:.4f}", f"{chi2/dof:.6f}",
                        WANG_TABLE1.get(model, ""),
                        ",".join(f"{v:.6f}" for v in params)])
    print(f"\nSaved → {out}", flush=True)


if __name__ == "__main__":
    main()

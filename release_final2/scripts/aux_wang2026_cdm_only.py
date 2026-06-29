"""Wang+2026 Table 1 reproduction — CDM_Einasto and CDM_NFW only.

Fixes vs aux_wang2026_joint.py:
  - zeta_thin  in [0.90, 1.10]  (tight, symmetric around fiducial)
  - zeta_thick in [0.90, 1.00]  (user-specified; scan shows min at ~0.97)
  - alpha_Einasto upper bound extended: (0.1, 15.0)
  - Starting points include alpha > 6 region to avoid local minimum

Target: CDM_Einasto ~ 1.22, CDM_NFW ~ 1.27  (Wang Table 1)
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
from vgrav.models import _cdm_score, nfw_density_from_local, nfw_mass
from vgrav.models import einasto_density_from_local, einasto_mass
from vgrav.chi2 import chi2_radial, chi2_vertical
from vgrav._constants import G

# ── Disc bounds (tight, physically motivated) ────────────────────────────────
ZETA_THIN_INIT   = 0.0462  / 0.045     # 1.0267  (Wang Table S4, Einasto)
ZETA_THICK_INIT  = 0.00511 / 0.00525   # 0.9733  (Wang Table S4, Einasto)

ZETA_THIN_BOUNDS  = (0.90, 1.10)   # ±10 % around fiducial
ZETA_THICK_BOUNDS = (0.90, 1.00)   # user-specified; diagnostic scan min ~0.97

# ── Einasto alpha: extended upper bound (diagnostic showed alpha hitting 6.0) ─
ALPHA_BOUNDS = (0.1, 15.0)

MODEL_K = {"cdm_einasto": 5, "cdm_nfw": 4}
WANG_TABLE1 = {"cdm_einasto": 1.22, "cdm_nfw": 1.27}


def load_wang_radial(root: Path):
    p = root / "data" / "wang2026_rotation_curve.csv"
    rr, vv, ss = [], [], []
    with open(p, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rr.append(float(row["R_kpc"]))
            vv.append(float(row["vc_kms"]))
            ss.append(float(row["sigma_total_kms"]))
    return np.array(rr), np.array(vv), np.array(ss)


def main() -> None:
    rr_w, vv_w, ss_w = load_wang_radial(ROOT)
    _rot, vert = load_observations()
    rv, zv, phi_obs, sig_phi, sig_z = vertical_arrays(vert=vert)
    n_wang = len(rr_w) + len(rv)

    print("=== Wang+2026 Table 1 — CDM_Einasto + CDM_NFW (tight disc bounds) ===")
    print(f"Data: {len(rr_w)} radial + {len(rv)} vertical = {n_wang} pts")
    print(f"Bounds: zeta_thin={ZETA_THIN_BOUNDS}  zeta_thick={ZETA_THICK_BOUNDS}")
    print(f"        alpha_Einasto={ALPHA_BOUNDS}")
    print()

    print("Building grid + Poisson basis (3 solves)...", flush=True)
    cyl_grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
    RR, ZZ = np.meshgrid(cyl_grid.R, cyl_grid.z, indexing="ij")

    rho_thin  = stellar_density(RR, ZZ, True,  scale=1.0)
    rho_thick = stellar_density(RR, ZZ, False, scale=1.0)
    rho_fixed = (gas_density(RR, ZZ, True) + gas_density(RR, ZZ, False)
                 + bulge_density(RR, ZZ))

    mass_thin,  phi_thin  = solve_newtonian(cyl_grid, rho_thin)
    mass_thick, phi_thick = solve_newtonian(cyl_grid, rho_thick)
    mass_fixed, phi_fixed = solve_newtonian(cyl_grid, rho_fixed)
    print("Basis ready.\n", flush=True)

    r_grid = make_radial_grid(r_obs=rr_w)

    def baryonic(zt, zk):
        phi_N  = zt * phi_thin + zk * phi_thick + phi_fixed
        mass_N = zt * mass_thin + zk * mass_thick + mass_fixed
        vc_N   = radial_speed(cyl_grid, phi_N, r_grid)
        vc_N   = blend_outer(r_grid, vc_N,
                             np.sqrt(G * mass_N / np.maximum(r_grid, 1e-9)))
        phi_n  = phi_difference(cyl_grid, phi_N, rv, zv)
        return vc_N, phi_n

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
                if best is None or r.fun < best.fun:
                    best = r
            except Exception:
                pass
        return best

    results = {}

    # ── CDM_Einasto (5 params) ───────────────────────────────────────────────
    print("Fitting CDM_Einasto (5 params) ...", flush=True)

    def obj_cdm_e(p):
        zt, zk, lr, ls, al = p
        vc_N, phi_n = baryonic(zt, zk)
        rho_s, rs, al_ = einasto_density_from_local(lr, ls, al)
        chi2, _, _ = _cdm_score(r_grid, vc_N, phi_n, rv, zv, rr_w, vv_w, ss_w,
                                 phi_obs, sig_phi, sig_z,
                                 lambda r: einasto_mass(r, rho_s, rs, al_))
        return chi2

    ZT, ZK = ZETA_THIN_INIT, ZETA_THICK_INIT
    starts_e = [
        # Wang S4 starting point, alpha low → mid → high
        [ZT, ZK, -0.06, 0.94,  2.0],
        [ZT, ZK, -0.06, 0.94,  6.0],
        [ZT, ZK, -0.06, 0.94,  8.0],
        [ZT, ZK, -0.06, 0.94, 10.0],
        [ZT, ZK, -0.06, 0.94, 12.0],
        # zt/zk at bounds extremes, high alpha
        [0.90, 0.90, -0.10, 0.90, 10.0],
        [1.00, 0.97, -0.05, 0.95,  8.0],
        [1.05, 0.95, -0.15, 1.00,  6.0],
        [1.10, 1.00, -0.20, 1.10,  4.0],
        # low alpha coverage
        [ZT, ZK, -0.27, 0.99, 0.97],
        [ZT, ZK, -0.30, 1.20, 1.50],
        [ZT, ZK, -0.50, 1.50, 0.80],
    ]
    bounds_e = [ZETA_THIN_BOUNDS, ZETA_THICK_BOUNDS,
                (-3.0, 1.0), (0.0, 2.3), ALPHA_BOUNDS]

    res_e = multistart(obj_cdm_e, starts_e, bounds_e)
    zt_e, zk_e, lr_e, ls_e, al_e = res_e.x
    vc_N, phi_n = baryonic(zt_e, zk_e)
    rho_s, rs, al_ = einasto_density_from_local(lr_e, ls_e, al_e)
    _, vc_e, phi_e = _cdm_score(r_grid, vc_N, phi_n, rv, zv, rr_w, vv_w, ss_w,
                                 phi_obs, sig_phi, sig_z,
                                 lambda r: einasto_mass(r, rho_s, rs, al_))
    chi2_e = chi2_total(vc_e, phi_e)
    dof_e  = n_wang - MODEL_K["cdm_einasto"]
    cr_e   = chi2_radial(vc_e, r_grid, rr_w, vv_w, ss_w)
    results["cdm_einasto"] = (chi2_e, res_e.x)
    print(f"  zeta_thin={zt_e:.4f} zeta_thick={zk_e:.4f}  "
          f"log_rho={lr_e:.3f} log_rs={ls_e:.3f} alpha={al_e:.3f}")
    print(f"  chi2={chi2_e:.2f}  chi2_nu={chi2_e/dof_e:.4f}  "
          f"[rad={cr_e:.1f}  vert={chi2_e-cr_e:.1f}]  Wang: 1.22")

    # ── CDM_NFW (4 params) ───────────────────────────────────────────────────
    print("\nFitting CDM_NFW (4 params) ...", flush=True)

    def obj_cdm_n(p):
        zt, zk, lr, ls = p
        vc_N, phi_n = baryonic(zt, zk)
        rho_s, rs = nfw_density_from_local(lr, ls)
        chi2, _, _ = _cdm_score(r_grid, vc_N, phi_n, rv, zv, rr_w, vv_w, ss_w,
                                 phi_obs, sig_phi, sig_z,
                                 lambda r: nfw_mass(r, rho_s, rs))
        return chi2

    starts_n = [
        [ZT, ZK, -0.46, 1.27],
        [ZT, ZK, -0.30, 1.50],
        [ZT, ZK, -0.60, 1.00],
        [0.90, 0.90, -0.40, 1.20],
        [1.00, 0.97, -0.45, 1.30],
        [1.05, 0.95, -0.50, 1.10],
        [1.10, 1.00, -0.35, 1.40],
        [ZT, ZK, -0.20, 1.80],
    ]
    bounds_n = [ZETA_THIN_BOUNDS, ZETA_THICK_BOUNDS, (-3.0, 1.0), (0.0, 2.3)]

    res_n = multistart(obj_cdm_n, starts_n, bounds_n)
    zt_n, zk_n, lr_n, ls_n = res_n.x
    vc_N, phi_n = baryonic(zt_n, zk_n)
    rho_s, rs = nfw_density_from_local(lr_n, ls_n)
    _, vc_nfw, phi_nfw = _cdm_score(r_grid, vc_N, phi_n, rv, zv, rr_w, vv_w, ss_w,
                                     phi_obs, sig_phi, sig_z,
                                     lambda r: nfw_mass(r, rho_s, rs))
    chi2_n = chi2_total(vc_nfw, phi_nfw)
    dof_n  = n_wang - MODEL_K["cdm_nfw"]
    cr_n   = chi2_radial(vc_nfw, r_grid, rr_w, vv_w, ss_w)
    results["cdm_nfw"] = (chi2_n, res_n.x)
    print(f"  zeta_thin={zt_n:.4f} zeta_thick={zk_n:.4f}  "
          f"log_rho={lr_n:.3f} log_rs={ls_n:.3f}")
    print(f"  chi2={chi2_n:.2f}  chi2_nu={chi2_n/dof_n:.4f}  "
          f"[rad={cr_n:.1f}  vert={chi2_n-cr_n:.1f}]  Wang: 1.27")

    # ── Summary ───────────────────────────────────────────────────────────────
    print()
    print("=" * 65)
    print(f"{'Model':<16} {'chi2':>7} {'chi2_nu':>8} {'Wang':>6}  params")
    print("=" * 65)
    for model, (chi2_tot, params) in results.items():
        k   = MODEL_K[model]
        dof = n_wang - k
        nu  = chi2_tot / dof
        pub = WANG_TABLE1[model]
        p_str = "  ".join(f"{v:.4f}" for v in params)
        print(f"  {model:<14} {chi2_tot:>7.2f} {nu:>8.4f} {pub:>6.2f}  [{p_str}]")
    print("=" * 65)

    # ── Save CSV ──────────────────────────────────────────────────────────────
    out = ROOT / "outputs" / "wang2026_cdm_only_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "k", "dof", "chi2", "chi2_nu", "wang_table1", "params"])
        for model, (chi2_tot, params) in results.items():
            k = MODEL_K[model]; dof = n_wang - k
            w.writerow([model, k, dof, f"{chi2_tot:.4f}", f"{chi2_tot/dof:.6f}",
                        WANG_TABLE1[model],
                        ",".join(f"{v:.6f}" for v in params)])
    print(f"\nSaved -> {out}", flush=True)


if __name__ == "__main__":
    main()

"""Diagnostic: chi2 landscape over zeta_thin / zeta_thick for CDM_Einasto.

Two questions:
  1. What is chi2 at Wang's Table S4 disc values (zeta_thin=1.027, zeta_thick=0.973)
     optimising only the DM params?  If chi2 ~ Wang's 89.1 → optimizer problem.
     If chi2 >> 89.1 → baryonic model mismatch.

  2. 1-D scan of chi2 vs zeta_thick (fixing zeta_thin=1.027, best DM params at each step)
     to visualise where the true minimum lies.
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
from vgrav.models import _cdm_score, einasto_density_from_local, einasto_mass
from vgrav.chi2 import chi2_radial, chi2_vertical
from vgrav._constants import G

# ── Wang disc normalisations (Table S4, Einasto scenario) ──────────────────
ZETA_THIN_WANG  = 0.0462  / 0.045    # 1.0267
ZETA_THICK_WANG = 0.00511 / 0.00525  # 0.9733
# Our optimizer's best for CDM_Einasto
ZETA_THIN_OPT   = 1.040
ZETA_THICK_OPT  = 0.500

# ── Load Wang observational data ───────────────────────────────────────────
print("Loading data...", flush=True)
_rot, vert = load_observations()
rv, zv, phi_obs, sig_phi, sig_z = vertical_arrays(vert=vert)

wang_rc_path = ROOT / "data" / "wang2026_rotation_curve.csv"
rr_w, vv_w, ss_w = [], [], []
with open(wang_rc_path, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        rr_w.append(float(row["R_kpc"]))
        vv_w.append(float(row["vc_kms"]))
        ss_w.append(float(row["sigma_total_kms"]))
rr_w, vv_w, ss_w = np.array(rr_w), np.array(vv_w), np.array(ss_w)
n_wang = len(rr_w) + len(rv)

# ── Grid and basis Poisson solves ──────────────────────────────────────────
print("Building grid and solving Poisson basis (3 solves)...", flush=True)
cyl_grid = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
RR, ZZ = np.meshgrid(cyl_grid.R, cyl_grid.z, indexing="ij")

rho_thin  = stellar_density(RR, ZZ, True,  scale=1.0)
rho_thick = stellar_density(RR, ZZ, False, scale=1.0)
rho_fixed = gas_density(RR, ZZ, True) + gas_density(RR, ZZ, False) + bulge_density(RR, ZZ)

mass_thin,  phi_thin  = solve_newtonian(cyl_grid, rho_thin)
mass_thick, phi_thick = solve_newtonian(cyl_grid, rho_thick)
mass_fixed, phi_fixed = solve_newtonian(cyl_grid, rho_fixed)
print("Basis ready.\n", flush=True)

r_grid = make_radial_grid(r_obs=rr_w)


def baryonic(zt, zk):
    phi_N  = zt * phi_thin + zk * phi_thick + phi_fixed
    mass_N = zt * mass_thin + zk * mass_thick + mass_fixed
    vc_N   = radial_speed(cyl_grid, phi_N, r_grid)
    vc_N   = blend_outer(r_grid, vc_N, np.sqrt(G * mass_N / np.maximum(r_grid, 1e-9)))
    phi_n  = phi_difference(cyl_grid, phi_N, rv, zv)
    return vc_N, phi_n


def chi2_total(vc_m, phi_m):
    cr = chi2_radial(vc_m, r_grid, rr_w, vv_w, ss_w)
    cz = chi2_vertical(phi_m, rv, zv, rv, zv, phi_obs, sig_phi, sig_z)
    return cr + cz


def best_einasto_chi2(zt, zk, label=""):
    """Fix disc scales, optimise only the 3 DM params (log10_rho, log10_rs, alpha)."""
    vc_N, phi_n = baryonic(zt, zk)
    bounds_dm = [(-3.0, 1.0), (0.0, 2.3), (0.1, 6.0)]
    starts = [
        [-0.14, 0.92, 2.0],
        [-0.27, 0.99, 0.97],
        [-0.3,  1.2,  1.5],
        [-0.5,  1.5,  0.8],
        [-0.1,  0.8,  3.0],
        [-0.4,  1.3,  2.5],
    ]
    best = None
    for x0 in starts:
        def obj(p):
            lr, ls, al = p
            rho_s, rs, al_ = einasto_density_from_local(lr, ls, al)
            chi2, _, _ = _cdm_score(r_grid, vc_N, phi_n, rv, zv, rr_w, vv_w, ss_w,
                                    phi_obs, sig_phi, sig_z,
                                    lambda r: einasto_mass(r, rho_s, rs, al_))
            return chi2
        try:
            res = minimize(obj, x0, method="L-BFGS-B", bounds=bounds_dm,
                           options={"maxiter": 600, "ftol": 1e-12})
            if best is None or res.fun < best.fun:
                best = res
        except Exception:
            pass
    lr, ls, al = best.x
    rho_s, rs, al_ = einasto_density_from_local(lr, ls, al)
    _, vc_m, phi_m = _cdm_score(r_grid, vc_N, phi_n, rv, zv, rr_w, vv_w, ss_w,
                                 phi_obs, sig_phi, sig_z,
                                 lambda r: einasto_mass(r, rho_s, rs, al_))
    chi2 = chi2_total(vc_m, phi_m)
    dof  = n_wang - 5  # 5 free params total (2 disc + 3 DM)
    cr   = chi2_radial(vc_m, r_grid, rr_w, vv_w, ss_w)
    cz   = chi2 - cr
    tag  = f" [{label}]" if label else ""
    print(f"  zt={zt:.3f} zk={zk:.3f}  chi2={chi2:.1f}  chi2_nu={chi2/dof:.3f}"
          f"  [rad={cr:.1f} vert={cz:.1f}]"
          f"  DM: log_rho={lr:.3f} log_rs={ls:.3f} alpha={al:.3f}{tag}", flush=True)
    return chi2, lr, ls, al


# ── Test 1: Wang's Table S4 disc values ───────────────────────────────────
print("=" * 70)
print("TEST 1 — fixed disc at Wang Table S4 values, optimise DM only")
print(f"  Expected Wang chi2_nu ~ 1.22  (chi2 ~ {1.22*(n_wang-5):.0f})")
print("=" * 70)
chi2_wang, *_ = best_einasto_chi2(ZETA_THIN_WANG, ZETA_THICK_WANG, "Wang S4")

# ── Test 2: Our optimizer's solution ──────────────────────────────────────
print()
print("TEST 2 — our optimizer's best (zeta_thick at lower bound), optimise DM only")
chi2_opt, *_ = best_einasto_chi2(ZETA_THIN_OPT, ZETA_THICK_OPT, "our opt")

# ── Test 3: 1-D scan over zeta_thick (fixed zeta_thin=Wang value) ─────────
print()
print("=" * 70)
print("TEST 3 — 1-D scan: zeta_thick from 0.5 to 2.0 (zeta_thin fixed at Wang value)")
print("=" * 70)
scan_zk = [0.50, 0.60, 0.70, 0.80, 0.90, 0.97, 1.05, 1.20, 1.40, 1.60, 2.00]
scan_results = []
for zk in scan_zk:
    chi2_s, *_ = best_einasto_chi2(ZETA_THIN_WANG, zk)
    scan_results.append((zk, chi2_s))

# ── Summary ───────────────────────────────────────────────────────────────
print()
print("=" * 70)
print("SUMMARY")
print(f"  Wang Table S4 disc → chi2_nu = {chi2_wang/(n_wang-5):.3f}  (Wang reports 1.22)")
print(f"  Our optimiser disc → chi2_nu = {chi2_opt/(n_wang-5):.3f}")
print()
print("  Scan zeta_thick (zeta_thin fixed):")
for zk, chi2_s in scan_results:
    marker = " ←" if zk == min(scan_results, key=lambda x: x[1])[0] else ""
    print(f"    zeta_thick={zk:.2f}  chi2_nu={chi2_s/(n_wang-5):.3f}{marker}")

# ── Save diagnostic CSV ───────────────────────────────────────────────────
out = ROOT / "outputs" / "wang2026_diag_zk_scan.csv"
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["zeta_thick", "chi2", "chi2_nu"])
    for zk, chi2_s in scan_results:
        w.writerow([zk, f"{chi2_s:.4f}", f"{chi2_s/(n_wang-5):.6f}"])
print(f"\nScan saved → {out}")

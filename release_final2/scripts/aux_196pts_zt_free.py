"""196-point dataset: HMG and CDM_Einasto with free vs fixed disc normalisations.

Adapts aux_wang2026_joint.py to OUR observational dataset (N=196):
  - 152 radial:  fig2_observational_catalog.csv  (direct_rotation / used_in_fit)
  - 44  vertical: wang2026_vertical_potential.csv

Baryonic basis: McMillan parametric (same 3-basis Poisson superposition as in the
Wang joint script):
  phi_N(zt, zk) = zt * phi_thin + zk * phi_thick + phi_fixed

Two scenarios per model
------------------------
A (zt+zk free): optimise zt, zk JOINTLY with gravity-model params.
  HMG        k=3  (zt, zk, log_s)          dof = 193
  CDM_Einasto k=5  (zt, zk, lr, ls, alpha)  dof = 191

B (zt=1 fixed): only zk is free, zt=1 always.
  HMG        k=2  (zk, log_s)              dof = 194
  CDM_Einasto k=4  (zk, lr, ls, alpha)     dof = 192

Two-stage strategy for CDM_Einasto (same as Wang joint to avoid local minima):
  Stage 1: fix disc at Wang Table S4 values, optimise 3-D DM space.
  Stage 2: warm-start the full 5-D (or 4-D) joint optimisation.

Canonical comparison: our pipeline chi2_nu(HMG) = 1.159  (zt=zk=1 fixed, Imig).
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

from vgrav.observations import radial_fit_arrays, vertical_arrays
from vgrav.baryonic import stellar_density, gas_density, bulge_density, make_radial_grid
from vgrav.solver import make_grid, solve_newtonian, phi_difference, radial_speed, blend_outer
from vgrav.models import (
    _cdm_score,
    einasto_density_from_local, einasto_mass,
    hmg_radial, hmg_eq27_vertical,
)
from vgrav.chi2 import chi2_radial, chi2_vertical, N_PRIMARY
from vgrav._constants import G

# ── Disc bounds ───────────────────────────────────────────────────────────────
ZETA_THIN_BOUNDS  = (0.7, 1.2)
ZETA_THICK_BOUNDS = (0.7, 1.2)
ZT_INIT, ZK_INIT  = 1.0267, 0.9733   # Wang Table S4 Einasto fiducial

CATALOG_CSV = ROOT / "data" / "fig2_observational_catalog.csv"

N_TOTAL = N_PRIMARY  # 196


def _safe(val):
    return float(val) if np.isfinite(val) else 1e10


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


def main():
    # ── Observations (196 pts) ─────────────────────────────────────────────────
    rr, vv, ss = radial_fit_arrays(chi2_catalog_path=CATALOG_CSV)
    rv, zv, phi_obs, sig_phi, sig_z = vertical_arrays()
    n_rad, n_vert = len(rr), len(rv)
    assert n_rad + n_vert == N_TOTAL, f"{n_rad}+{n_vert} != {N_TOTAL}"

    print("=== 196-point dataset: HMG + CDM_Einasto with free/fixed disc ===")
    print(f"Data: {n_rad} radial + {n_vert} vertical = {N_TOTAL} pts")
    print(f"Disc bounds: zt={ZETA_THIN_BOUNDS}  zk={ZETA_THICK_BOUNDS}")
    print()

    # ── Poisson basis (3 solves) ───────────────────────────────────────────────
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

    r_grid = make_radial_grid(r_obs=rr)   # grid covering our 152 obs radii

    def baryonic(zt, zk):
        phi_N  = zt * phi_thin  + zk * phi_thick  + phi_fixed
        mass_N = zt * mass_thin + zk * mass_thick + mass_fixed
        vc_N   = radial_speed(cyl_grid, phi_N, r_grid)
        vc_N   = blend_outer(r_grid, vc_N,
                             np.sqrt(G * mass_N / np.maximum(r_grid, 1e-9)))
        phi_n  = phi_difference(cyl_grid, phi_N, rv, zv)
        v2vert = np.interp(rv, r_grid, vc_N ** 2)
        return vc_N, phi_n, v2vert

    def chi2_total(vc_m, phi_m):
        cr = chi2_radial(vc_m, r_grid, rr, vv, ss)
        cz = chi2_vertical(phi_m, rv, zv, rv, zv, phi_obs, sig_phi, sig_z)
        return cr + cz

    results = {}

    # ══════════════════════════════════════════════════════════════════════════
    # HMG_k1
    # ══════════════════════════════════════════════════════════════════════════

    def _hmg_chi2(zt, zk, log_s):
        vc_N, phi_n, v2vert = baryonic(zt, zk)
        s = math.exp(float(log_s))
        vc_m  = hmg_radial(vc_N ** 2, r_grid, s)
        phi_m = hmg_eq27_vertical(rv, zv, v2vert, phi_n, s)
        return chi2_total(vc_m, phi_m), vc_m, phi_m

    # -- Scenario A: zt + zk free (k=3) ---------------------------------------
    print("Fitting HMG — Scenario A (zt+zk free, k=3) ...", flush=True)

    def obj_hmg_a(p):
        zt, zk, log_s = p
        try:
            c, _, _ = _hmg_chi2(zt, zk, log_s)
            return _safe(c)
        except Exception:
            return 1e10

    bounds_h_a = [ZETA_THIN_BOUNDS, ZETA_THICK_BOUNDS, (0.0, math.log(300.0))]
    starts_h_a = [
        [ZT_INIT, ZK_INIT, math.log(1.0)],
        [1.0,     1.0,     math.log(2.0)],
        [0.9,     0.9,     math.log(5.0)],
        [1.1,     1.1,     math.log(0.5)],
        [0.8,     0.8,     math.log(3.0)],
        [1.2,     1.2,     math.log(1.5)],
        [0.7,     0.7,     math.log(1.0)],
        [0.7,     1.0,     math.log(2.0)],
        [1.0,     0.7,     math.log(1.5)],
        [0.85,    1.1,     math.log(1.0)],
        [1.15,    0.85,    math.log(3.0)],
    ]
    res_ha = multistart(obj_hmg_a, starts_h_a, bounds_h_a)
    zt_ha, zk_ha, log_s_ha = res_ha.x
    c_ha, vc_ha, phi_ha = _hmg_chi2(zt_ha, zk_ha, log_s_ha)
    s_ha = math.exp(float(log_s_ha))
    k_ha, dof_ha = 3, N_TOTAL - 3
    cr_ha = chi2_radial(vc_ha, r_grid, rr, vv, ss)
    results["hmg_a"] = dict(
        scenario="A (zt+zk free)", k=k_ha, dof=dof_ha,
        chi2=c_ha, chi2_nu=c_ha / dof_ha,
        zt=zt_ha, zk=zk_ha, s=s_ha,
        chi2_rad=cr_ha, chi2_vert=c_ha - cr_ha,
    )
    print(f"  zt={zt_ha:.4f}  zk={zk_ha:.4f}  s={s_ha:.4f}")
    print(f"  chi2={c_ha:.2f}  chi2_nu={c_ha/dof_ha:.4f}  "
          f"[rad={cr_ha:.1f}  vert={c_ha-cr_ha:.1f}]")

    # -- Scenario B: zt=1 fixed (k=2) -----------------------------------------
    print("\nFitting HMG — Scenario B (zt=1, zk free, k=2) ...", flush=True)

    def obj_hmg_b(p):
        zk, log_s = p
        try:
            c, _, _ = _hmg_chi2(1.0, zk, log_s)
            return _safe(c)
        except Exception:
            return 1e10

    bounds_h_b = [ZETA_THICK_BOUNDS, (0.0, math.log(300.0))]
    starts_h_b = [
        [ZK_INIT, math.log(1.0)],
        [1.0,     math.log(2.0)],
        [0.9,     math.log(5.0)],
        [1.1,     math.log(0.5)],
        [0.8,     math.log(3.0)],
        [1.2,     math.log(1.5)],
        [0.7,     math.log(1.0)],
    ]
    res_hb = multistart(obj_hmg_b, starts_h_b, bounds_h_b)
    zk_hb, log_s_hb = res_hb.x
    c_hb, vc_hb, phi_hb = _hmg_chi2(1.0, zk_hb, log_s_hb)
    s_hb = math.exp(float(log_s_hb))
    k_hb, dof_hb = 2, N_TOTAL - 2
    cr_hb = chi2_radial(vc_hb, r_grid, rr, vv, ss)
    results["hmg_b"] = dict(
        scenario="B (zt=1 fixed)", k=k_hb, dof=dof_hb,
        chi2=c_hb, chi2_nu=c_hb / dof_hb,
        zt=1.0, zk=zk_hb, s=s_hb,
        chi2_rad=cr_hb, chi2_vert=c_hb - cr_hb,
    )
    print(f"  zk={zk_hb:.4f}  s={s_hb:.4f}")
    print(f"  chi2={c_hb:.2f}  chi2_nu={c_hb/dof_hb:.4f}  "
          f"[rad={cr_hb:.1f}  vert={c_hb-cr_hb:.1f}]")

    # ══════════════════════════════════════════════════════════════════════════
    # CDM_Einasto — two-stage to avoid local minima
    # ══════════════════════════════════════════════════════════════════════════
    print("\nFitting CDM_Einasto — two stages ...", flush=True)

    vc_N0, phi_n0, _ = baryonic(ZT_INIT, ZK_INIT)   # Stage-1 disc fixed

    def obj_dm_e(p_dm):
        lr, ls, al = p_dm
        try:
            rho_s, rs, al_ = einasto_density_from_local(lr, ls, al)
            if not (np.isfinite(rho_s) and 0 < rho_s < 1e20):
                return 1e10
            chi2, _, _ = _cdm_score(
                r_grid, vc_N0, phi_n0, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                lambda r: einasto_mass(r, rho_s, rs, al_),
            )
            return _safe(chi2)
        except Exception:
            return 1e10

    starts_dm = [
        [-0.06, 0.94,  2.0], [-0.06, 0.94,  6.0], [-0.06, 0.94,  8.0],
        [-0.06, 0.94, 10.0], [-0.06, 0.94, 12.0], [-0.27, 0.99,  0.97],
        [-0.14, 0.92,  2.0], [-0.30, 1.20,  1.5], [-0.50, 1.50,  0.8],
    ]
    res_dm = multistart(obj_dm_e, starts_dm, [(-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)])
    lr_w, ls_w, al_w = res_dm.x
    print(f"  Stage-1: lr={lr_w:.3f} ls={ls_w:.3f} al={al_w:.3f}  "
          f"chi2_nu={res_dm.fun/(N_TOTAL-3):.4f}")

    def _cdm_fit(zt, zk):
        vc_N, phi_n, _ = baryonic(zt, zk)

        def obj(t):
            lr, ls, al = t
            try:
                rho_s, rs, al_ = einasto_density_from_local(lr, ls, al)
                if not (np.isfinite(rho_s) and 0 < rho_s < 1e20):
                    return 1e10
                chi2, _, _ = _cdm_score(
                    r_grid, vc_N, phi_n, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                    lambda r: einasto_mass(r, rho_s, rs, al_),
                )
                return _safe(chi2)
            except Exception:
                return 1e10

        r = multistart(obj, [
            [lr_w, ls_w, al_w],
            [-0.27, 0.99, 0.97],
            [-0.14, 0.92, 2.0],
            [-0.30, 1.20, 1.5],
        ], [(-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)])
        lr_o, ls_o, al_o = r.x
        rho_s, rs, al_ = einasto_density_from_local(lr_o, ls_o, al_o)
        chi2, _, (vc_out, phi_out) = _cdm_score(
            r_grid, vc_N, phi_n, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
            lambda r: einasto_mass(r, rho_s, rs, al_),
        )
        return chi2, vc_out, phi_out, (lr_o, ls_o, al_o)

    # -- Scenario A: zt + zk free (k=5) ---------------------------------------
    print("\nFitting CDM_Einasto — Scenario A (zt+zk free, k=5) ...", flush=True)

    def obj_cdm_a(p):
        zt, zk, lr, ls, al = p
        try:
            vc_N, phi_n, _ = baryonic(zt, zk)
            rho_s, rs, al_ = einasto_density_from_local(lr, ls, al)
            if not (np.isfinite(rho_s) and 0 < rho_s < 1e20):
                return 1e10
            chi2, _, _ = _cdm_score(
                r_grid, vc_N, phi_n, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                lambda r: einasto_mass(r, rho_s, rs, al_),
            )
            return _safe(chi2)
        except Exception:
            return 1e10

    bounds_ca = [ZETA_THIN_BOUNDS, ZETA_THICK_BOUNDS,
                 (-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)]
    starts_ca = [
        [ZT_INIT, ZK_INIT, lr_w, ls_w, al_w],
        [1.0,     1.0,     lr_w, ls_w, al_w],
        [0.9,     0.9,     lr_w, ls_w, al_w],
        [1.1,     1.1,     lr_w, ls_w, al_w],
        [0.85,    1.1,     lr_w, ls_w, al_w],
        [1.15,    0.85,    lr_w, ls_w, al_w],
        [0.8,     0.8,     lr_w, ls_w, max(al_w, 3.0)],
        [1.2,     1.2,     lr_w, ls_w, min(al_w, 1.5)],
        [ZT_INIT, ZK_INIT, -0.27, 0.99, 0.97],
        [1.0,     1.0,     -0.14, 0.92, 2.0],
        [0.7,     1.2,     lr_w, ls_w, al_w],
        [1.2,     0.7,     lr_w, ls_w, al_w],
    ]
    res_ca = multistart(obj_cdm_a, starts_ca, bounds_ca)
    zt_ca, zk_ca, lr_ca, ls_ca, al_ca = res_ca.x
    vc_N, phi_n, _ = baryonic(zt_ca, zk_ca)
    rho_s, rs, al_ = einasto_density_from_local(lr_ca, ls_ca, al_ca)
    c_ca, vc_ca, phi_ca = _cdm_score(
        r_grid, vc_N, phi_n, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
        lambda r: einasto_mass(r, rho_s, rs, al_),
    )[:1][0], None, None
    c_ca = res_ca.fun   # use optimiser value (already verified finite)
    k_ca, dof_ca = 5, N_TOTAL - 5
    cr_ca = chi2_radial(vc_N + 0.0, r_grid, rr, vv, ss)   # placeholder; recompute below
    # --- recompute vc_ca, phi_ca properly ---
    chi2_true, vc_ca, phi_ca = _cdm_score(
        r_grid, vc_N, phi_n, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
        lambda r: einasto_mass(r, rho_s, rs, al_),
    )
    c_ca = chi2_true
    cr_ca = chi2_radial(vc_ca, r_grid, rr, vv, ss)
    results["cdm_a"] = dict(
        scenario="A (zt+zk free)", k=k_ca, dof=dof_ca,
        chi2=c_ca, chi2_nu=c_ca / dof_ca,
        zt=zt_ca, zk=zk_ca, lr=lr_ca, ls=ls_ca, al=al_ca,
        chi2_rad=cr_ca, chi2_vert=c_ca - cr_ca,
    )
    print(f"  zt={zt_ca:.4f}  zk={zk_ca:.4f}  "
          f"lr={lr_ca:.3f}  ls={ls_ca:.3f}  al={al_ca:.3f}")
    print(f"  chi2={c_ca:.2f}  chi2_nu={c_ca/dof_ca:.4f}  "
          f"[rad={cr_ca:.1f}  vert={c_ca-cr_ca:.1f}]")

    # -- Scenario B: zt=1 fixed (k=4) -----------------------------------------
    print("\nFitting CDM_Einasto — Scenario B (zt=1, zk free, k=4) ...", flush=True)

    def obj_cdm_b(p):
        zk, lr, ls, al = p
        try:
            vc_N, phi_n, _ = baryonic(1.0, zk)
            rho_s, rs, al_ = einasto_density_from_local(lr, ls, al)
            if not (np.isfinite(rho_s) and 0 < rho_s < 1e20):
                return 1e10
            chi2, _, _ = _cdm_score(
                r_grid, vc_N, phi_n, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
                lambda r: einasto_mass(r, rho_s, rs, al_),
            )
            return _safe(chi2)
        except Exception:
            return 1e10

    bounds_cb = [ZETA_THICK_BOUNDS, (-3.0, 1.0), (0.0, 2.3), (0.1, 15.0)]
    starts_cb = [
        [ZK_INIT, lr_w, ls_w, al_w],
        [1.0,     lr_w, ls_w, al_w],
        [0.9,     lr_w, ls_w, al_w],
        [1.1,     lr_w, ls_w, al_w],
        [0.8,     lr_w, ls_w, max(al_w, 3.0)],
        [1.2,     lr_w, ls_w, min(al_w, 1.5)],
        [ZK_INIT, -0.27, 0.99, 0.97],
        [1.0,     -0.14, 0.92, 2.0],
    ]
    res_cb = multistart(obj_cdm_b, starts_cb, bounds_cb)
    zk_cb, lr_cb, ls_cb, al_cb = res_cb.x
    vc_N, phi_n, _ = baryonic(1.0, zk_cb)
    rho_s, rs, al_ = einasto_density_from_local(lr_cb, ls_cb, al_cb)
    chi2_true, vc_cb, phi_cb = _cdm_score(
        r_grid, vc_N, phi_n, rv, zv, rr, vv, ss, phi_obs, sig_phi, sig_z,
        lambda r: einasto_mass(r, rho_s, rs, al_),
    )
    c_cb = chi2_true
    k_cb, dof_cb = 4, N_TOTAL - 4
    cr_cb = chi2_radial(vc_cb, r_grid, rr, vv, ss)
    results["cdm_b"] = dict(
        scenario="B (zt=1 fixed)", k=k_cb, dof=dof_cb,
        chi2=c_cb, chi2_nu=c_cb / dof_cb,
        zt=1.0, zk=zk_cb, lr=lr_cb, ls=ls_cb, al=al_cb,
        chi2_rad=cr_cb, chi2_vert=c_cb - cr_cb,
    )
    print(f"  zk={zk_cb:.4f}  lr={lr_cb:.3f}  ls={ls_cb:.3f}  al={al_cb:.3f}")
    print(f"  chi2={c_cb:.2f}  chi2_nu={c_cb/dof_cb:.4f}  "
          f"[rad={cr_cb:.1f}  vert={c_cb-cr_cb:.1f}]")

    # ══════════════════════════════════════════════════════════════════════════
    # Summary
    # ══════════════════════════════════════════════════════════════════════════
    print("\n\n" + "=" * 72)
    print(f"{'Model':<16} {'Scenario':<20} {'chi2':>8} {'chi2_nu':>8} "
          f"{'dof':>5}  {'zt':>7}  {'zk':>7}  other params")
    print("=" * 72)
    for key, r in results.items():
        model = "HMG" if key.startswith("hmg") else "CDM_Einasto"
        other = (f"s={r['s']:.4f}" if key.startswith("hmg")
                 else f"lr={r['lr']:.3f} ls={r['ls']:.3f} al={r['al']:.3f}")
        print(f"  {model:<14} {r['scenario']:<20} "
              f"{r['chi2']:>8.2f} {r['chi2_nu']:>8.4f} {r['dof']:>5}  "
              f"{r['zt']:>7.4f}  {r['zk']:>7.4f}  {other}")
    print("=" * 72)

    # Winner comparison
    chi2_hmg_a  = results["hmg_a"]["chi2_nu"]
    chi2_cdm_a  = results["cdm_a"]["chi2_nu"]
    chi2_hmg_b  = results["hmg_b"]["chi2_nu"]
    chi2_cdm_b  = results["cdm_b"]["chi2_nu"]
    print(f"\n  Scenario A winner: {'HMG' if chi2_hmg_a < chi2_cdm_a else 'CDM_Einasto'}"
          f"  (HMG={chi2_hmg_a:.4f}  CDM={chi2_cdm_a:.4f})")
    print(f"  Scenario B winner: {'HMG' if chi2_hmg_b < chi2_cdm_b else 'CDM_Einasto'}"
          f"  (HMG={chi2_hmg_b:.4f}  CDM={chi2_cdm_b:.4f})")

    # ── Save ──────────────────────────────────────────────────────────────────
    out_csv = ROOT / "outputs" / "196pts_zt_free_results.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["model", "scenario", "k", "dof", "chi2", "chi2_nu",
              "chi2_rad", "chi2_vert", "zt", "zk", "extra_params"]
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for key, r in results.items():
            model = "HMG" if key.startswith("hmg") else "CDM_Einasto"
            extra = (f"s={r['s']:.6f}" if key.startswith("hmg")
                     else f"lr={r['lr']:.6f},ls={r['ls']:.6f},al={r['al']:.6f}")
            w.writerow({
                "model": model, "scenario": r["scenario"],
                "k": r["k"], "dof": r["dof"],
                "chi2": round(r["chi2"], 4), "chi2_nu": round(r["chi2_nu"], 6),
                "chi2_rad": round(r["chi2_rad"], 2), "chi2_vert": round(r["chi2_vert"], 2),
                "zt": round(r["zt"], 6), "zk": round(r["zk"], 6),
                "extra_params": extra,
            })
    print(f"\nSaved -> {out_csv}")


if __name__ == "__main__":
    main()

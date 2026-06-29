"""Step 2 — Fit all gravity models for one individual baryonic mass configuration.

Two execution modes:

  Fast (default) — verify pre-computed model CSVs for the selected config.
    Checks that all 24 model CSVs (12 models × 2 grids) exist and prints
    a chi2_nu summary.  Takes < 10 seconds.

  Full (--full) — regenerate all model predictions from baryonic MC100 draws.
    Applies each gravity model to the 100 baryonic draws from
    outputs/{config}/mc100_baryonic_radial.csv and _vertical.csv.

    Model runtimes (approximate, 100 draws):
      Algebraic (f(R), ReG, VEG, HMG, baryonic):  < 10 min each
      CDM (NFW, Einasto per-draw fits):            < 10 min each
      QUMOND 3D Poisson solver:                    ~ 2 h per variant (x3 = ~6 h)
      STVG direct Yukawa summation:                ~ 2–4 h

    Flags for faster reproduction:
      --approx       Use algebraic proxy for QUMOND instead of 3D Poisson.
      --no-stvg      Skip STVG.
      --models M1,M2 Run only the listed model keys.

Configs
-------
  mcgaugh_imig  — outputs pre-copied from release_final/outputs/nfam1/
                  (only STVG + QUMOND still missing while release_final runs)
  lian_wang     — needs full step1 + step2
  de_salas      — needs full step1 + step2
  mcmillan      — needs full step1 + step2

Model keys (12 total)
---------------------
  baryonic, qumond_simple, qumond_standard, qumond_mls,
  veg_fixed, veg_free, stvg, cdm_nfw, cdm_einasto,
  hmg_k1, fr_screened, refracted_gravity
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The editable vgrav install (pip install -e release/) intercepts imports and
# redirects to release/vgrav, which is missing predict_hmg_common_s and the
# per-draw CDM/STVG functions.  Remove it for this process so Python falls
# back to sys.path and loads from ROOT/vgrav/__pycache__/*.pyc (release_final API).
sys.meta_path = [f for f in sys.meta_path if getattr(f, '__name__', '') != '_EditableFinder']

from vgrav.observations import load_observations, radial_fit_arrays, vertical_arrays
from vgrav.chi2 import chi2_radial, chi2_vertical, N_PRIMARY
from vgrav._constants import A0_KMS2_PER_KPC, A_EG_FIXED
from vgrav.models import (
    nu_fr, nu_rg, nu_eg,
    predict_mond_proxy,
    predict_qumond_solver,
    predict_stvg,
    predict_hmg_common_s,
    predict_cdm_nfw_per_draw, predict_cdm_einasto_per_draw,
)
from vgrav.baryonic import (
    build_mc100_draws,
    imig_precompute,
    imig_calibrate_weights,
    disc_rho_from_weights,
    reconstruct_rho_from_weights,
    reconstruct_phi_from_weights,
    build_component_grid_from_rho_cyl,
)
from vgrav.solver import make_grid, monopole_boundary

CONFIGS = ["mcgaugh_imig", "lian_wang", "de_salas", "mcmillan"]
CONFIG_BAND = {
    "mcgaugh_imig": "baryon_band_mcgaugh_imig.csv",
    "lian_wang":    "baryon_band_lian_wang.csv",
    "de_salas":     "baryon_band_de_salas.csv",
    "mcmillan":     "baryon_band_mcmillan.csv",
}

MODEL_K = {
    "baryonic": 0,
    "qumond_simple": 0, "qumond_standard": 0, "qumond_mls": 0,
    "veg_fixed": 0, "veg_free": 1,
    "stvg": 2,
    "cdm_nfw": 2, "cdm_einasto": 3,
    "hmg_k1": 1,
    "fr_screened": 2, "refracted_gravity": 2,
}


# ── Fast mode ─────────────────────────────────────────────────────────────────

def _verify_fast(out_dir: Path) -> None:
    print(f"Step 2 — Verifying pre-computed model CSVs (fast mode)")
    print(f"  Directory: {out_dir}")
    found, missing = [], []
    for key in MODEL_K:
        for suffix in ("radial", "vertical"):
            p = out_dir / f"model_{key}_{suffix}.csv"
            (found if p.exists() else missing).append(p.name)

    n_total = len(MODEL_K) * 2
    print(f"  Found  : {len(found)} / {n_total} files")
    if missing:
        print(f"  Missing: {len(missing)} — {', '.join(missing[:6])}{'...' if len(missing)>6 else ''}")
        print("  Run with --full to regenerate.")
    else:
        print("  All model CSVs present.")

    chi2_csv = out_dir / "mc100_chi2_all_models.csv"
    if chi2_csv.exists():
        from collections import defaultdict
        model_chi2: dict[str, list] = defaultdict(list)
        with open(chi2_csv, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                model_chi2[row["model_key"]].append(float(row["chi2_nu"]))
        print(f"\n  chi2_nu (p50) from {chi2_csv.name}:")
        for key in MODEL_K:
            if key in model_chi2:
                print(f"    {key:<26} {np.median(model_chi2[key]):.3f}")
    print("\nRun step3 to generate Table 2 and Fig. 2.")


# ── CSV helpers ───────────────────────────────────────────────────────────────

def _read_baryonic_draws(
    rad_path: Path,
    vert_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    with open(rad_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    hdr = rows[0]
    draw_idx = [i for i, h in enumerate(hdr) if h.startswith("b")]
    r_idx = hdr.index("R_kpc")
    data_rows = rows[1:-1]
    r_grid = np.array([float(r[r_idx]) for r in data_rows])
    rad_curves = [np.array([float(r[i]) for r in data_rows]) for i in draw_idx]

    with open(vert_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    hdr = rows[0]
    draw_idx = [i for i, h in enumerate(hdr) if h.startswith("b")]
    R_col, z_col = hdr.index("R_kpc"), hdr.index("z_kpc")
    data_rows = rows[1:-1]
    rv = np.array([float(r[R_col]) for r in data_rows])
    zv = np.array([float(r[z_col]) for r in data_rows])
    rz_grid = np.column_stack([rv, zv])
    vert_curves = [np.array([float(r[i]) for r in data_rows]) for i in draw_idx]

    return r_grid, rz_grid, rv, zv, rad_curves, vert_curves


def _write_model_csvs(
    key: str,
    out_dir: Path,
    r_grid: np.ndarray,
    rz_grid: np.ndarray,
    rad_curves: list[np.ndarray],
    vert_curves: list[np.ndarray],
    chi2_r_list: list[float],
    chi2_z_list: list[float],
) -> None:
    n = len(rad_curves)
    labels = [f"b{i+1}" for i in range(n)]

    rad_path = out_dir / f"model_{key}_radial.csv"
    with open(rad_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["R_kpc"] + labels)
        for i, R in enumerate(r_grid):
            w.writerow([f"{R:.6g}"] + [f"{rad_curves[j][i]:.6g}" for j in range(n)])
        w.writerow(["chi2_radial"] + [f"{chi2_r_list[j]:.6g}" for j in range(n)])

    vert_path = out_dir / f"model_{key}_vertical.csv"
    with open(vert_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["R_kpc", "z_kpc"] + labels)
        for i, (R, z) in enumerate(rz_grid):
            w.writerow([f"{R:.6g}", f"{z:.6g}"] + [f"{vert_curves[j][i]:.6g}" for j in range(n)])
        w.writerow(["chi2_vertical", ""] + [f"{chi2_z_list[j]:.6g}" for j in range(n)])


# ── Per-draw fitters ──────────────────────────────────────────────────────────

def _fit_fr(r_grid, vc_n, phi_n, rv_obs, zv_obs, rr, vv, ss, phi_obs, sig_phi, sig_z):
    g_n = vc_n ** 2 / np.maximum(r_grid, 1e-8)
    x_n = g_n / A0_KMS2_PER_KPC

    def obj(t):
        d, xc = t
        if d <= 0 or xc <= 1e-3:
            return 1e30
        nu = nu_fr(x_n, d, xc)
        vc_m = np.sqrt(np.maximum(nu * vc_n ** 2, 0.0))
        nu_obs = np.interp(rv_obs, r_grid, nu, left=nu[0], right=nu[-1])
        phi_m = nu_obs * phi_n
        return (chi2_radial(vc_m, r_grid, rr, vv, ss)
                + chi2_vertical(phi_m, rv_obs, zv_obs, rv_obs, zv_obs, phi_obs, sig_phi, sig_z))

    best = None
    for x0 in [(0.33, 1.0), (0.5, 2.0), (0.2, 0.5), (1.0, 3.0), (0.7, 1.5)]:
        try:
            r = minimize(obj, x0, method="Nelder-Mead",
                         options={"maxiter": 4000, "xatol": 1e-5, "fatol": 1e-5})
            if best is None or r.fun < best.fun:
                best = r
        except Exception:
            pass
    d_opt, xc_opt = best.x if best is not None else (0.33, 1.0)
    nu = nu_fr(x_n, d_opt, xc_opt)
    vc_out = np.sqrt(np.maximum(nu * vc_n ** 2, 0.0))
    nu_obs = np.interp(rv_obs, r_grid, nu, left=nu[0], right=nu[-1])
    return vc_out, nu_obs * phi_n


def _fit_rg(r_grid, vc_n, phi_n, rv_obs, zv_obs, rr, vv, ss, phi_obs, sig_phi, sig_z):
    g_n = vc_n ** 2 / np.maximum(r_grid, 1e-8)
    x_n = g_n / A0_KMS2_PER_KPC

    def obj(t):
        ei, xc = t
        if ei <= 0 or ei >= 1 or xc <= 1e-3:
            return 1e30
        nu = nu_rg(x_n, ei, xc)
        vc_m = np.sqrt(np.maximum(nu * vc_n ** 2, 0.0))
        nu_obs = np.interp(rv_obs, r_grid, nu, left=nu[0], right=nu[-1])
        phi_m = nu_obs * phi_n
        return (chi2_radial(vc_m, r_grid, rr, vv, ss)
                + chi2_vertical(phi_m, rv_obs, zv_obs, rv_obs, zv_obs, phi_obs, sig_phi, sig_z))

    best = None
    for x0 in [(0.18, 0.7), (0.3, 1.0), (0.1, 0.5), (0.5, 2.0)]:
        try:
            r = minimize(obj, x0, method="Nelder-Mead",
                         options={"maxiter": 4000, "xatol": 1e-5, "fatol": 1e-5})
            if best is None or r.fun < best.fun:
                best = r
        except Exception:
            pass
    ei_opt, xc_opt = best.x if best is not None else (0.18, 0.7)
    nu = nu_rg(x_n, ei_opt, xc_opt)
    vc_out = np.sqrt(np.maximum(nu * vc_n ** 2, 0.0))
    nu_obs = np.interp(rv_obs, r_grid, nu, left=nu[0], right=nu[-1])
    return vc_out, nu_obs * phi_n


def _fit_veg(r_grid, vc_n, phi_n, rv_obs, zv_obs, rr, vv, ss, phi_obs, sig_phi, sig_z):
    g_n = vc_n ** 2 / np.maximum(r_grid, 1e-8)

    def score(log_a):
        a = np.exp(log_a)
        nu = nu_eg(g_n, a)
        vc_m = np.sqrt(np.maximum(nu * vc_n ** 2, 0.0))
        nu_at_obs = np.interp(rv_obs, r_grid, nu, left=nu[0], right=nu[-1])
        phi_m = nu_at_obs * phi_n
        return (chi2_radial(vc_m, r_grid, rr, vv, ss)
                + chi2_vertical(phi_m, rv_obs, zv_obs, rv_obs, zv_obs, phi_obs, sig_phi, sig_z))

    res = minimize_scalar(score, bounds=(math.log(10.0), math.log(50000.0)),
                          method="bounded", options={"xatol": 1e-6})
    a_opt = math.exp(res.x)
    nu = nu_eg(g_n, a_opt)
    vc_out = np.sqrt(np.maximum(nu * vc_n ** 2, 0.0))
    nu_at_obs = np.interp(rv_obs, r_grid, nu, left=nu[0], right=nu[-1])
    return vc_out, nu_at_obs * phi_n


def _fit_stvg(r_grid, vc_n, phi_n, rv_obs, zv_obs, comp_grid,
               rr, vv, ss, phi_obs, sig_phi, sig_z, mu0: float = 0.0678):
    def score(t):
        log_alpha, log_mu = t
        alpha = math.exp(log_alpha)
        mu = math.exp(log_mu)
        try:
            vc_m, phi_m = predict_stvg(r_grid, vc_n, phi_n, rv_obs, zv_obs, comp_grid, alpha, mu)
        except Exception:
            return 1e30
        return (chi2_radial(vc_m, r_grid, rr, vv, ss)
                + chi2_vertical(phi_m, rv_obs, zv_obs, rv_obs, zv_obs, phi_obs, sig_phi, sig_z))

    starts = [
        (math.log(10.68), math.log(mu0)),
        (math.log(5.0),   math.log(0.05)),
        (math.log(20.0),  math.log(0.10)),
    ]
    best = None
    for x0 in starts:
        try:
            r = minimize(score, x0, method="Nelder-Mead",
                         options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-4})
            if best is None or r.fun < best.fun:
                best = r
        except Exception:
            pass
    alpha_opt = math.exp(best.x[0]) if best is not None else math.exp(starts[0][0])
    mu_opt    = math.exp(best.x[1]) if best is not None else mu0
    return predict_stvg(r_grid, vc_n, phi_n, rv_obs, zv_obs, comp_grid, alpha_opt, mu_opt)


# ── Full mode ─────────────────────────────────────────────────────────────────

_QUMOND_KIND = {
    "mond_simple":   "simple",
    "mond_standard": "standard",
    "mond_rar":      "rar",
}


def _run_full(
    config: str,
    out_dir: Path,
    band_csv: Path,
    n_draws_limit: int | None = None,
    models_filter: list | None = None,
    approx: bool = False,
    no_stvg: bool = False,
) -> None:
    qumond_mode = "algebraic proxy (--approx)" if approx else "3D Poisson solver"
    label = f"first {n_draws_limit}" if n_draws_limit else "all"
    print(f"Step 2 — Fitting gravity models [{config}] ({label} draws)")
    print(f"  QUMOND mode : {qumond_mode}")
    print(f"  STVG        : {'SKIPPED (--no-stvg)' if no_stvg else 'included (~2–4 h)'}")
    print(f"  Band CSV    : {band_csv.name}")

    _rot, vert = load_observations()
    rr, vv, ss = radial_fit_arrays(
        chi2_catalog_path=ROOT / "data" / "fig2_observational_catalog.csv"
    )
    rv_obs, zv_obs, phi_obs, sig_phi, sig_z = vertical_arrays(vert=vert)

    rad_p  = out_dir / "mc100_baryonic_radial.csv"
    vert_p = out_dir / "mc100_baryonic_vertical.csv"
    if not rad_p.exists() or not vert_p.exists():
        print(f"  ERROR: run step1 --config {config} first to produce baryonic MC100 CSVs.")
        return

    r_grid, rz_grid, rv, zv, rad_bary, vert_bary = _read_baryonic_draws(rad_p, vert_p)
    n_draws = min(len(rad_bary), n_draws_limit) if n_draws_limit else len(rad_bary)
    print(f"  Loaded {len(rad_bary)} baryonic draws; processing {n_draws}.")

    # Imig+2025 calibration — one-time cost, needed for STVG and QUMOND full solver.
    needs_imig = (not approx) or (not no_stvg)
    needs_imig = needs_imig and (
        models_filter is None or
        any(m in (models_filter or []) for m in
            ["stvg", "qumond_simple", "qumond_standard", "qumond_mls"])
    )

    cyl_grid_c = precomp_c = None
    weights_per_draw: list = []
    target_v_per_draw: list = []

    if needs_imig:
        print("  Computing Imig+2025 calibration basis (r_min=0.0)...", flush=True)
        cyl_grid_c = make_grid(r_min=0.0, r_max=70.0, z_max=20.0, nR=281, nz=641)
        precomp_c = imig_precompute(cyl_grid_c)
        print("  Imig+2025 basis ready.", flush=True)

        print("  Calibrating Imig weights for all draws...", flush=True)
        r_line, band_draws = build_mc100_draws(band_path=band_csv)
        weights_per_draw = [
            imig_calibrate_weights(precomp_c, vc_tgt, r_line)
            for _, vc_tgt, _ in band_draws[:n_draws]
        ]
        target_v_per_draw = [vc_tgt for _, vc_tgt, _ in band_draws[:n_draws]]
        print(f"  Imig weights: done ({n_draws} draws).", flush=True)
    else:
        # Algebraic models only — just need band targets for HMG radial
        r_line, band_draws = build_mc100_draws(band_path=band_csv)
        target_v_per_draw = [vc_tgt for _, vc_tgt, _ in band_draws[:n_draws]]

    needs_qumond_solver = (not approx) and (
        models_filter is None or
        any(m in (models_filter or []) for m in
            ["qumond_simple", "qumond_standard", "qumond_mls"])
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    # Ordered fastest → slowest
    model_specs = [
        ("baryonic",          0, "bary"),
        ("veg_fixed",         0, "veg_fixed"),
        ("veg_free",          1, "veg_free"),
        ("hmg_k1",            1, "hmg"),
        ("fr_screened",       2, "fr"),
        ("refracted_gravity", 2, "rg"),
        ("cdm_nfw",           2, "cdm_nfw"),
        ("cdm_einasto",       3, "cdm_einasto"),
        ("stvg",              2, "stvg"),
        ("qumond_simple",     0, "mond_simple"),
        ("qumond_standard",   0, "mond_standard"),
        ("qumond_mls",        0, "mond_rar"),
    ]

    if no_stvg:
        model_specs = [(k, kv, t) for k, kv, t in model_specs if k != "stvg"]
    if models_filter:
        model_specs = [(k, kv, t) for k, kv, t in model_specs if k in models_filter]

    for key, k_val, tag in model_specs:
        # Skip if all output CSVs already present (avoid recomputing)
        rad_out_p  = out_dir / f"model_{key}_radial.csv"
        vert_out_p = out_dir / f"model_{key}_vertical.csv"
        if rad_out_p.exists() and vert_out_p.exists():
            print(f"\n  --- {key} (k={k_val}) — already exists, skipping ---", flush=True)
            continue

        print(f"\n  --- {key} (k={k_val}) ---", flush=True)
        rad_out:    list[np.ndarray] = []
        vert_out:   list[np.ndarray] = []
        chi2_r_list: list[float] = []
        chi2_z_list: list[float] = []

        for i in range(n_draws):
            vc_n  = rad_bary[i]
            phi_n = vert_bary[i]
            g_n   = vc_n ** 2 / np.maximum(r_grid, 1e-8)

            if tag == "bary":
                vc_m, phi_m = vc_n.copy(), phi_n.copy()

            elif tag in _QUMOND_KIND:
                kind = _QUMOND_KIND[tag]
                if approx or not needs_qumond_solver:
                    vc_m, phi_m = predict_mond_proxy(r_grid, vc_n, phi_n, rv_obs, kind)
                else:
                    weights_q_i = weights_per_draw[i]
                    rho_3d = reconstruct_rho_from_weights(
                        weights_q_i, precomp_c.stellar, precomp_c.fixed, cyl_grid_c
                    )
                    phi_n_full = reconstruct_phi_from_weights(weights_q_i, precomp_c)
                    mass_n = float(np.sum(
                        rho_3d * 2.0 * math.pi * cyl_grid_c.R[:, None]
                        * cyl_grid_c.dR * cyl_grid_c.dz
                    ))
                    boundary_n = monopole_boundary(cyl_grid_c, mass_n)
                    vc_m, phi_m = predict_qumond_solver(
                        cyl_grid_c, rho_3d, boundary_n,
                        r_grid, rv_obs, zv_obs, kind,
                        phi_n_precomputed=phi_n_full,
                    )

            elif tag == "veg_fixed":
                nu = nu_eg(g_n, A_EG_FIXED)
                vc_m = np.sqrt(np.maximum(nu * vc_n ** 2, 0.0))
                nu_at_obs = np.interp(rv_obs, r_grid, nu, left=nu[0], right=nu[-1])
                phi_m = nu_at_obs * phi_n

            elif tag == "veg_free":
                vc_m, phi_m = _fit_veg(
                    r_grid, vc_n, phi_n, rv_obs, zv_obs,
                    rr, vv, ss, phi_obs, sig_phi, sig_z,
                )

            elif tag == "stvg":
                weights_i = weights_per_draw[i]
                rho_disc_i = disc_rho_from_weights(weights_i, precomp_c)
                comp_grid = build_component_grid_from_rho_cyl(rho_disc_i, cyl_grid_c, nr=50, nz=25, nphi=36)
                vc_m, phi_m = _fit_stvg(
                    r_grid, vc_n, phi_n, rv_obs, zv_obs, comp_grid,
                    rr, vv, ss, phi_obs, sig_phi, sig_z,
                )

            elif tag == "cdm_nfw":
                vc_m, phi_m, _ = predict_cdm_nfw_per_draw(
                    r_grid, vc_n, phi_n, rv_obs, zv_obs,
                    rr, vv, ss, phi_obs, sig_phi, sig_z,
                )

            elif tag == "cdm_einasto":
                vc_m, phi_m, _ = predict_cdm_einasto_per_draw(
                    r_grid, vc_n, phi_n, rv_obs, zv_obs,
                    rr, vv, ss, phi_obs, sig_phi, sig_z,
                )

            elif tag == "hmg":
                # Use band target on r_line for radial (avoids grid-interpolation noise)
                v2_n_rad  = target_v_per_draw[i] ** 2
                v2_n_vert = np.interp(rv_obs, r_grid, vc_n) ** 2
                vc_m_rline, phi_m, _ = predict_hmg_common_s(
                    r_line, v2_n_rad, v2_n_vert, phi_n,
                    rv_obs, zv_obs, rr, vv, ss, phi_obs, sig_phi, sig_z,
                )
                vc_m = np.interp(r_grid, r_line, vc_m_rline)

            elif tag == "fr":
                vc_m, phi_m = _fit_fr(
                    r_grid, vc_n, phi_n, rv_obs, zv_obs,
                    rr, vv, ss, phi_obs, sig_phi, sig_z,
                )

            elif tag == "rg":
                vc_m, phi_m = _fit_rg(
                    r_grid, vc_n, phi_n, rv_obs, zv_obs,
                    rr, vv, ss, phi_obs, sig_phi, sig_z,
                )

            else:
                vc_m, phi_m = vc_n.copy(), phi_n.copy()

            rad_out.append(vc_m)
            vert_out.append(phi_m)
            cr = chi2_radial(vc_m, r_grid, rr, vv, ss)
            cz = chi2_vertical(phi_m, rv_obs, zv_obs, rv_obs, zv_obs, phi_obs, sig_phi, sig_z)
            chi2_r_list.append(cr)
            chi2_z_list.append(cz)

            if (i + 1) % 10 == 0 or i == n_draws - 1:
                nu_now = (cr + cz) / max(N_PRIMARY - k_val, 1)
                print(f"    draw {i+1:3d}/{n_draws}  chi2_nu={nu_now:.2f}", flush=True)

        chi2_med = np.median([chi2_r_list[j] + chi2_z_list[j] for j in range(n_draws)])
        print(f"    >>> {key} done: chi2_nu p50={chi2_med / max(N_PRIMARY - k_val, 1):.3f}",
              flush=True)
        _write_model_csvs(key, out_dir, r_grid, rz_grid, rad_out, vert_out,
                          chi2_r_list, chi2_z_list)
        print(f"    Written: model_{key}_radial.csv + _vertical.csv", flush=True)

    print(f"\nStep 2 complete ({n_draws} draws, {len(model_specs)} models)  [{config}].",
          flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", choices=CONFIGS, default="mcgaugh_imig",
                        help="Baryonic mass configuration to use (default: mcgaugh_imig)")
    parser.add_argument("--outdir", type=Path, default=None,
                        help="Output directory (default: outputs/{config})")
    parser.add_argument("--baryon-band", type=Path, default=None, dest="baryon_band",
                        help="Path to baryon_band CSV (default: data/baryon_band_{config}.csv)")
    parser.add_argument("--full", action="store_true",
                        help="Regenerate model predictions (slow)")
    parser.add_argument("--n-draws", type=int, default=None, metavar="N",
                        help="Process only the first N draws (quick validation)")
    parser.add_argument("--models", type=str, default=None, metavar="M1,M2",
                        help="Comma-separated model key subset (e.g. veg_fixed,hmg_k1)")
    parser.add_argument("--approx", action="store_true",
                        help="QUMOND: algebraic proxy instead of 3D Poisson solver")
    parser.add_argument("--no-stvg", action="store_true",
                        help="Skip STVG (~2–4 h savings)")
    args = parser.parse_args()

    out_dir   = args.outdir    or ROOT / "outputs" / args.config
    band_csv  = args.baryon_band or ROOT / "data" / CONFIG_BAND[args.config]

    if not band_csv.exists():
        print(f"ERROR: Band CSV not found: {band_csv}")
        print("  Run make_individual_baryon_bands.py first.")
        sys.exit(1)

    models_filter = [m.strip() for m in args.models.split(",")] if args.models else None

    if args.full or args.n_draws or models_filter:
        _run_full(
            config=args.config,
            out_dir=out_dir,
            band_csv=band_csv,
            n_draws_limit=args.n_draws,
            models_filter=models_filter,
            approx=args.approx,
            no_stvg=args.no_stvg,
        )
    else:
        _verify_fast(out_dir)


if __name__ == "__main__":
    main()

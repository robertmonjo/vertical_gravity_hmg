"""Render fig2b_consolidated: fig2_consolidated + f(R), Refracted Gravity, Emergent Gravity.

Identical style and data to make_fig3c_common_baryon_radial_vertical.py (fig2_consolidated),
but adds three new algebraic nu-proxy gravity models fitted to the same fig3c MC100 draws.
Cache: outputs/fig2b_new_models_fig3c_cache.npz
Output: figures/fig2b_consolidated.png
"""

from __future__ import annotations

import colorsys
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize, minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from make_fig2_radial_extended import collect_radial_fit_constraints
from reproduce_fig1_fit import vertical_force_from_phi
from run_comparisons import A0_KMS2_PER_KPC, parse_tex_tables
import make_fig3_alternative_qumond as base
from old_scripts.make_fig3b_alternative_common_mcgaugh_imig import MODELS

OUT  = ROOT / "outputs"
PNG  = ROOT / "figures" / "fig2_consolidated.png"

# Same data prefix as fig2_consolidated (make_fig2_consolidated.py)
PREFIX   = "fig2_consolidated_mc100"
N_DRAWS  = 100
CACHE    = OUT / "fig2b_new_models_fig3c_cache.npz"

CSV_COLUMN = {
    "Baryonic reconstructed": "Baryonic_reconstructed",
    "QUMOND standard 3D":     "QUMOND_standard_3D",
    "QUMOND simple 3D":       "QUMOND_simple_3D",
    "STVG":                   "STVG",
    "CDM NFW":                "CDM_NFW",
    "CDM Einasto":            "CDM_Einasto",
    "HMG anis. s>1":          "HMG_anis_s1",
}

# a_EG = c * H0 / 6  [km^2/s^2/kpc]; H0=70 km/s/Mpc = 0.07 km/s/kpc → 0.944 a0
A_EG = 299_792.458 * (70.0 / 1000.0) / 6.0

# ─── rainbow palette: blue (H=0.60) → violet (H=0.77) via full spectrum ──────
# 9 models, hue decreasing from 0.60 wrapping through green/yellow/red to 0.77
_N_MOD   = 9
_H_START = 0.60   # blue  (H=216°)
_H_END   = 0.77   # violet(H=277°)
_span    = -((1.0 - _H_END) + _H_START)   # = -0.83, going backward (full rainbow)
_hues    = [(_H_START + _span * i / (_N_MOD - 1)) % 1.0 for i in range(_N_MOD)]
_PALETTE = [colorsys.hsv_to_rgb(h, 0.82, 0.88) for h in _hues]
_LWS     = list(np.linspace(1.0, 3.3, _N_MOD))

# Ordered model list for fig2b (user-specified order; STVG after f(R))
MODELS_FIG2B = [
    "QUMOND standard 3D",
    "QUMOND simple 3D",
    "VEG (free a_EG)",      # Verlinde EG with free a_EG; replaces fixed Verlinde in figure
    "Refracted Gravity",
    "f(R) screened",
    "STVG",
    "CDM NFW",
    "CDM Einasto",
    "HMG anis. s>1",
]
# Displayed models that need per-draw fitting (not in per-draw CSVs)
NEW_MODELS_DISP = ("VEG (free a_EG)", "Refracted Gravity", "f(R) screened")
# Fixed Verlinde: computed for Table 1 reporting but NOT shown in the figure
EXTRA_MODELS    = ("Emergent Gravity",)
ALL_FIT_MODELS  = EXTRA_MODELS + NEW_MODELS_DISP   # 4 total in cache

# Original models read directly from per-draw CSVs (everything else)
ORIG_MODELS_FIG2B = [m for m in MODELS_FIG2B
                     if m in set(MODELS)
                     and m not in set(NEW_MODELS_DISP)]

# All-solid styles with rainbow colors and progressive linewidths
FIG2B_STYLES = {
    m: (_PALETTE[i], "-", _LWS[i], 0.90)
    for i, m in enumerate(MODELS_FIG2B)
}

NEW_MODELS = NEW_MODELS_DISP   # alias used throughout figure-plotting code
NEW_KMAP   = {
    "Emergent Gravity":  0,
    "VEG (free a_EG)":   1,
    "Refracted Gravity": 2,
    "f(R) screened":     2,
}
CSV_COL_NEW = {
    "f(R) screened":    "fR_screened",
    "Refracted Gravity":"Refracted_Gravity",
    "Emergent Gravity": "Emergent_Gravity",
    "VEG (free a_EG)":  "VEG_free_aEG",
}
NEW_STYLES = {m: FIG2B_STYLES[m] for m in NEW_MODELS}


# ─── nu functions ─────────────────────────────────────────────────────────────

def nu_fr(x, delta, xc):
    return 1.0 + delta * np.exp(-np.asarray(x, dtype=float) / xc)


def nu_rg(x, eps_inf, xc, n=2.0):
    u  = np.asarray(x, dtype=float) / xc
    un = np.power(np.maximum(u, 0.0), n)
    eps = eps_inf + (1.0 - eps_inf) * un / (un + 1.0)
    return 1.0 / np.maximum(eps, 1e-6)


# ─── per-draw fitting ─────────────────────────────────────────────────────────

def fit_one_draw(r_line, v_n, phi_n, rr, vv, ss, rv, zv, phi_obs, sig_phi, sig_z):
    v2_n = v_n ** 2
    g_n  = v2_n / np.maximum(r_line, 1e-12)
    x_n  = g_n / A0_KMS2_PER_KPC

    def apply_nu(nu_rl):
        vc  = np.sqrt(np.maximum(nu_rl * v2_n, 0.0))
        phi = np.interp(rv, r_line, nu_rl) * phi_n
        return vc, phi

    def score(vc_line, phi):
        vc      = np.interp(rr, r_line, vc_line)
        kz      = vertical_force_from_phi(phi, rv, zv)
        sig_eff = np.sqrt(sig_phi ** 2 + (kz * sig_z) ** 2)
        chi_r   = float(np.sum(((vc - vv) / ss) ** 2))
        chi_z   = float(np.sum(((phi - phi_obs) / sig_eff) ** 2))
        return chi_r, chi_z, chi_r + chi_z

    res = {}

    # f(R) screened
    def obj_fr(t):
        d, xc = t
        if d <= 0 or xc <= 1e-3:
            return 1e30
        return score(*apply_nu(nu_fr(x_n, d, xc)))[2]
    best = None
    for x0 in [(0.33,1.0),(0.5,2.0),(0.2,0.5),(1.0,3.0),(5.0,0.3),(0.7,1.5),(2.0,0.5)]:
        try:
            r = minimize(obj_fr, x0, method="Nelder-Mead",
                         options={"maxiter":4000,"xatol":1e-5,"fatol":1e-5})
            if best is None or r.fun < best.fun:
                best = r
        except Exception:
            pass
    vc_fr, phi_fr = apply_nu(nu_fr(x_n, *best.x))
    cr, cz, ct = score(vc_fr, phi_fr)
    res["f(R) screened"] = dict(vc=vc_fr, phi=phi_fr, chi_r=cr, chi_z=cz, chi_tot=ct,
                                delta=float(best.x[0]), x_c_fr=float(best.x[1]))

    # Refracted Gravity
    def obj_rg(t):
        ei, xc = t
        if ei <= 0 or ei >= 1 or xc <= 1e-3:
            return 1e30
        return score(*apply_nu(nu_rg(x_n, ei, xc)))[2]
    best = None
    for x0 in [(0.18,0.7),(0.3,1.0),(0.1,0.5),(0.5,2.0),(0.25,1.5),(0.4,0.8)]:
        try:
            r = minimize(obj_rg, x0, method="Nelder-Mead",
                         options={"maxiter":4000,"xatol":1e-5,"fatol":1e-5})
            if best is None or r.fun < best.fun:
                best = r
        except Exception:
            pass
    vc_rg, phi_rg = apply_nu(nu_rg(x_n, *best.x))
    cr, cz, ct = score(vc_rg, phi_rg)
    res["Refracted Gravity"] = dict(vc=vc_rg, phi=phi_rg, chi_r=cr, chi_z=cz, chi_tot=ct,
                                    eps_inf=float(best.x[0]), x_c_rg=float(best.x[1]))

    # Emergent Gravity — fixed Verlinde a_EG = cH0/6 (k=0, for table reporting only)
    nu_eg         = 1.0 + np.sqrt(np.maximum(A_EG / g_n, 0.0))
    vc_eg, phi_eg = apply_nu(nu_eg)
    cr, cz, ct    = score(vc_eg, phi_eg)
    res["Emergent Gravity"] = dict(vc=vc_eg, phi=phi_eg, chi_r=cr, chi_z=cz, chi_tot=ct)

    # VEG with free a_EG (k=1) — optimise on log scale for numerical stability
    def obj_veg_free(loga):
        a = np.exp(loga)
        return score(*apply_nu(1.0 + np.sqrt(np.maximum(a / g_n, 0.0))))[2]
    rv_res = minimize_scalar(obj_veg_free,
                             bounds=(np.log(30.0), np.log(30000.0)),
                             method="bounded")
    a_opt          = np.exp(rv_res.x)
    nu_vf          = 1.0 + np.sqrt(np.maximum(a_opt / g_n, 0.0))
    vc_vf, phi_vf  = apply_nu(nu_vf)
    cr, cz, ct     = score(vc_vf, phi_vf)
    res["VEG (free a_EG)"] = dict(vc=vc_vf, phi=phi_vf, chi_r=cr, chi_z=cz, chi_tot=ct,
                                  a_eg=a_opt)

    return res


# ─── cache I/O ────────────────────────────────────────────────────────────────

def read_csv(path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def compute_or_load(rr, vv, ss, rv, zv, phi_obs, sig_phi, sig_z):
    if CACHE.exists():
        d = np.load(CACHE, allow_pickle=False)
        # Validate that cache has all expected keys (including new VEG free)
        expected = ([f"rad_{CSV_COL_NEW[m]}" for m in ALL_FIT_MODELS]
                    + ["s_fR_screened_delta", "s_Refracted_Gravity_eps_inf"])
        if all(k in d for k in expected):
            r_line = d["r_line"]
            rad   = {m: d[f"rad_{CSV_COL_NEW[m]}"]  for m in ALL_FIT_MODELS}
            vert  = {m: d[f"vert_{CSV_COL_NEW[m]}"] for m in ALL_FIT_MODELS}
            stats = {m: {k: d[f"s_{CSV_COL_NEW[m]}_{k}"] for k in ("chi_r","chi_z","chi_tot")}
                     for m in ALL_FIT_MODELS}
            if f"s_{CSV_COL_NEW['VEG (free a_EG)']}_a_eg" in d:
                stats["VEG (free a_EG)"]["a_eg"] = d[f"s_{CSV_COL_NEW['VEG (free a_EG)']}_a_eg"]
            if "s_fR_screened_delta" in d:
                stats["f(R) screened"]["delta"]       = d["s_fR_screened_delta"]
                stats["f(R) screened"]["x_c_fr"]      = d["s_fR_screened_x_c_fr"]
                stats["Refracted Gravity"]["eps_inf"] = d["s_Refracted_Gravity_eps_inf"]
                stats["Refracted Gravity"]["x_c_rg"]  = d["s_Refracted_Gravity_x_c_rg"]
            print(f"Loaded cache from {CACHE}")
            return r_line, rad, vert, stats

    rad   = {m: [] for m in ALL_FIT_MODELS}
    vert  = {m: [] for m in ALL_FIT_MODELS}
    stats = {m: {"chi_r":[],"chi_z":[],"chi_tot":[]} for m in ALL_FIT_MODELS}
    stats["VEG (free a_EG)"]["a_eg"]      = []
    stats["f(R) screened"]["delta"]        = []
    stats["f(R) screened"]["x_c_fr"]       = []
    stats["Refracted Gravity"]["eps_inf"]  = []
    stats["Refracted Gravity"]["x_c_rg"]   = []
    r_line = None

    for i in range(1, N_DRAWS + 1):
        tag   = f"{i:03d}"
        rpath = OUT / f"{PREFIX}_{tag}_radial.csv"
        vpath = OUT / f"{PREFIX}_{tag}_vertical.csv"
        rc = read_csv(rpath)
        vc = read_csv(vpath)
        if r_line is None:
            r_line = rc["R_kpc"].astype(float)
        v_n   = rc["Baryonic_3D"].astype(float)
        phi_n = vc["Baryonic_3D"].astype(float)
        d = fit_one_draw(r_line, v_n, phi_n, rr, vv, ss, rv, zv, phi_obs, sig_phi, sig_z)
        for m in ALL_FIT_MODELS:
            rad[m].append(d[m]["vc"])
            vert[m].append(d[m]["phi"])
            stats[m]["chi_r"].append(d[m]["chi_r"])
            stats[m]["chi_z"].append(d[m]["chi_z"])
            stats[m]["chi_tot"].append(d[m]["chi_tot"])
        stats["VEG (free a_EG)"]["a_eg"].append(d["VEG (free a_EG)"]["a_eg"])
        stats["f(R) screened"]["delta"].append(d["f(R) screened"]["delta"])
        stats["f(R) screened"]["x_c_fr"].append(d["f(R) screened"]["x_c_fr"])
        stats["Refracted Gravity"]["eps_inf"].append(d["Refracted Gravity"]["eps_inf"])
        stats["Refracted Gravity"]["x_c_rg"].append(d["Refracted Gravity"]["x_c_rg"])
        print(f"[{i:3d}/{N_DRAWS}]"
              f"  f(R)={d['f(R) screened']['chi_tot']:.0f}"
              f"  RG={d['Refracted Gravity']['chi_tot']:.0f}"
              f"  EG_fix={d['Emergent Gravity']['chi_tot']:.0f}"
              f"  VEGfree={d['VEG (free a_EG)']['chi_tot']:.0f}", flush=True)

    for m in ALL_FIT_MODELS:
        rad[m]  = np.array(rad[m])
        vert[m] = np.array(vert[m])
        for k in stats[m]:
            stats[m][k] = np.array(stats[m][k])

    kw = {"r_line": r_line}
    for m in ALL_FIT_MODELS:
        kw[f"rad_{CSV_COL_NEW[m]}"]  = rad[m]
        kw[f"vert_{CSV_COL_NEW[m]}"] = vert[m]
        for k in ("chi_r","chi_z","chi_tot"):
            kw[f"s_{CSV_COL_NEW[m]}_{k}"] = stats[m][k]
    kw[f"s_{CSV_COL_NEW['VEG (free a_EG)']}_a_eg"] = stats["VEG (free a_EG)"]["a_eg"]
    kw["s_fR_screened_delta"]         = np.array(stats["f(R) screened"]["delta"])
    kw["s_fR_screened_x_c_fr"]        = np.array(stats["f(R) screened"]["x_c_fr"])
    kw["s_Refracted_Gravity_eps_inf"]  = np.array(stats["Refracted Gravity"]["eps_inf"])
    kw["s_Refracted_Gravity_x_c_rg"]   = np.array(stats["Refracted Gravity"]["x_c_rg"])
    np.savez_compressed(CACHE, **kw)
    print(f"Saved cache to {CACHE}")
    return r_line, rad, vert, stats


# ─── percentile helper ────────────────────────────────────────────────────────

def pct(arr, ps=(5,16,50,84,95)):
    return {f"p{p}": np.percentile(arr, p, axis=0) for p in ps}


# ─── figure ───────────────────────────────────────────────────────────────────

def dense_curve(z, phi):
    zbase  = np.r_[0.0, z]
    pbase  = np.r_[0.0, phi]
    zdense = np.linspace(0.0, 1.1, 100)
    return zdense, PchipInterpolator(zbase, pbase, extrapolate=True)(zdense)


def stats_chi(stats_csv):
    return {str(row["model"]): float(row["p50"])
            for row in stats_csv if str(row["quantity"]) == "chi2_nu"}


def main():
    # Observational constraints (identical to build_fig3c_stochastic_mc100.py)
    rot, vert_rows = parse_tex_tables()
    radial_obs, _  = collect_radial_fit_constraints(rot)
    rr, vv, ss = radial_obs[:,0], radial_obs[:,1], radial_obs[:,2]
    rv      = np.array([r["R_kpc"]          for r in vert_rows])
    zv      = np.array([r["z_kpc"]          for r in vert_rows])
    phi_obs = np.array([r["Phi_kms2"]        for r in vert_rows])
    sig_phi = np.array([r["sigma_Phi_kms2"]  for r in vert_rows])
    sig_z   = np.array([r["sigma_z_kpc"]     for r in vert_rows])
    N = len(rr) + len(phi_obs)

    # New-model fits (cached)
    r_new, rad_d, vert_d, stat_d = compute_or_load(
        rr, vv, ss, rv, zv, phi_obs, sig_phi, sig_z)

    new_rad_pct  = {m: pct(rad_d[m])  for m in NEW_MODELS}
    new_vert_pct = {m: pct(vert_d[m]) for m in NEW_MODELS}
    chi_new = {}
    for m in ALL_FIT_MODELS:          # includes Emergent Gravity (fixed) for table
        k = NEW_KMAP[m]
        chi_nu = stat_d[m]["chi_tot"] / max(N - k, 1)
        chi_new[m] = float(np.median(chi_nu))

    # Write new-model percentile CSVs
    _write_percentile_csvs(r_new, rv, zv, rad_d, vert_d, stat_d, N)

    # Original fig3c percentile tables
    radial   = read_csv(OUT / f"{PREFIX}_radial_percentiles.csv")
    vertical = read_csv(OUT / f"{PREFIX}_vertical_percentiles.csv")
    target   = read_csv(OUT / f"{PREFIX}_target_percentiles.csv")
    stats    = read_csv(OUT / f"{PREFIX}_stats_summary.csv")
    chi_orig = stats_chi(stats)
    chi_all  = {**chi_orig, **chi_new}
    rline    = radial["R_kpc"]

    # radial_curves: p50 for all models
    radial_curves = {m: (rline, radial[f"{CSV_COLUMN[m]}_p50"]) for m in MODELS}
    radial_curves.update({m: (r_new, new_rad_pct[m]["p50"]) for m in NEW_MODELS})

    # ── Figure (identical layout to make_fig3c_common_baryon_radial_vertical) ─
    plt.rcParams.update({
        "font.size":12.0, "axes.labelsize":13.0,
        "xtick.labelsize":11.0, "ytick.labelsize":11.0,
        "legend.fontsize":9.2,
    })
    fig = plt.figure(figsize=(12.8, 12.1))
    gs  = fig.add_gridspec(
        3, 1, height_ratios=[1.26, 0.15, 1.0],
        hspace=0.035, left=0.068, right=0.985, bottom=0.058, top=0.86,
    )
    gs_vert = gs[2].subgridspec(3, 3, hspace=0.30, wspace=0.12)
    ax = fig.add_subplot(gs[0])

    # Baryonic target band (with Gaussian smoothing, like make_fig3c)
    _sm = lambda v: gaussian_filter1d(np.interp(rline, target["R_kpc"], v), sigma=6)
    ax.fill_between(rline, _sm(target["Baryonic_target_p5"]),  _sm(target["Baryonic_target_p95"]),
                    color="#6baed6", alpha=0.075, lw=0, zorder=0)
    ax.fill_between(rline, _sm(target["Baryonic_target_p16"]), _sm(target["Baryonic_target_p84"]),
                    color="#6baed6", alpha=0.18,  lw=0, zorder=0.05)

    # Baryonic author family curves
    BAND_CSV = OUT / "fig2c_weighted_hybrid_baryon_band.csv"
    _FAMILIES = ["McGaugh2018_Imig2025","Wang2026_Lian2022","McMillan2017","deSalas2019_B2","Barros2016_MI"]
    _COLORS   = {
        "McGaugh2018_Imig2025": "#d62728",   # red
        "Wang2026_Lian2022":    "#ff7f0e",   # orange
        "McMillan2017":         "#2ca02c",   # green
        "deSalas2019_B2":       "#1f77b4",   # blue
        "Barros2016_MI":        "#9467bd",   # purple
    }
    if BAND_CSV.exists():
        band = read_csv(BAND_CSV)
        for fam in _FAMILIES:
            ax.plot(band["R_kpc"], band[f"center_{fam}"],
                    color=_COLORS[fam], lw=1.4, linestyle=":", alpha=0.65, zorder=0.08)

    # Model bands: original (STVG excluded), use rainbow styles
    for model in ORIG_MODELS_FIG2B:
        color, *_ = FIG2B_STYLES[model]
        col = CSV_COLUMN[model]
        alpha_b = 0.12 if model == "HMG anis. s>1" else 0.08
        ax.fill_between(rline, radial[f"{col}_p16"], radial[f"{col}_p84"],
                        color=color, alpha=alpha_b, lw=0, zorder=0.1)

    # Model bands: 3 new
    for model in NEW_MODELS:
        color, *_ = FIG2B_STYLES[model]
        p = new_rad_pct[model]
        ax.fill_between(r_new, p["p16"], p["p84"], color=color, alpha=0.08, lw=0, zorder=0.1)

    # Median curves + data + legends (via base.plot_radial_panel)
    old_state = (
        base.BARYON_CURVE_PATH, base.BARYON_SHOW_BASELINE_LEGEND,
        base.BARYON_STAT_LOW_PATH, base.BARYON_STAT_HIGH_PATH,
        base.BARYON_SYSTEMATIC_PATH, base.EXTRA_DEPENDENT_HANDLES,
        base.LEGEND_INDEP_NCOL, base.LEGEND_INDEP_ANCHOR, base.LEGEND_INDEP_LOC,
        base.LEGEND_DEP_NCOL,  base.LEGEND_DEP_ANCHOR,  base.LEGEND_DEP_LOC,
        base.LEGEND_MODEL_TITLE, base.LEGEND_MODEL_NCOL,
        base.LEGEND_MODEL_IN_FIG, base.LEGEND_MODEL_ANCHOR, base.LEGEND_MODEL_LOC,
        base.XSCALE, base.LEGEND_MODEL_LABELSPACING,
    )
    base.PLOTTED_MODELS              = MODELS_FIG2B
    base.STYLES.update(FIG2B_STYLES)
    base.BARYON_CURVE_PATH        = OUT / "does_not_exist_fig2b_cons.csv"
    base.BARYON_SHOW_BASELINE_LEGEND = False
    base.BARYON_STAT_LOW_PATH     = None
    base.BARYON_STAT_HIGH_PATH    = None
    base.BARYON_SYSTEMATIC_PATH   = None
    base.EXTRA_DEPENDENT_HANDLES  = []
    base.LEGEND_INDEP_NCOL        = 1
    base.LEGEND_INDEP_ANCHOR      = (0.015, 0.995)
    base.LEGEND_INDEP_LOC         = "upper left"
    base.LEGEND_DEP_NCOL          = 1
    base.LEGEND_DEP_ANCHOR        = (0.285, 0.995)
    base.LEGEND_DEP_LOC           = "upper left"
    base.LEGEND_MODEL_TITLE       = "Gravity models"
    base.LEGEND_MODEL_NCOL        = 1
    base.LEGEND_MODEL_IN_FIG          = True
    base.LEGEND_MODEL_ANCHOR          = (0.073, 0.462)
    base.LEGEND_MODEL_LOC             = "lower left"
    base.XSCALE                       = "asinh"
    base.LEGEND_MODEL_LABELSPACING    = 0.08
    base.plot_radial_panel(ax, rot, radial_curves, chi_all)
    (
        base.BARYON_CURVE_PATH, base.BARYON_SHOW_BASELINE_LEGEND,
        base.BARYON_STAT_LOW_PATH, base.BARYON_STAT_HIGH_PATH,
        base.BARYON_SYSTEMATIC_PATH, base.EXTRA_DEPENDENT_HANDLES,
        base.LEGEND_INDEP_NCOL, base.LEGEND_INDEP_ANCHOR, base.LEGEND_INDEP_LOC,
        base.LEGEND_DEP_NCOL,  base.LEGEND_DEP_ANCHOR,  base.LEGEND_DEP_LOC,
        base.LEGEND_MODEL_TITLE, base.LEGEND_MODEL_NCOL,
        base.LEGEND_MODEL_IN_FIG, base.LEGEND_MODEL_ANCHOR, base.LEGEND_MODEL_LOC,
        base.XSCALE, base.LEGEND_MODEL_LABELSPACING,
    ) = old_state

    # Baryonic estimates legend (same as make_fig3c)
    _bary_handles = [
        Patch(facecolor="#6baed6", alpha=0.18,
              label=r"mass-constrained MC $p_{16}$--$p_{84}$"),
        Patch(facecolor="#6baed6", alpha=0.075,
              label=r"mass-constrained MC $p_5$--$p_{95}$"),
        Line2D([],[],color="#d62728",lw=1.4,linestyle=":",alpha=0.65,label="McGaugh/Imig"),
        Line2D([],[],color="#ff7f0e",lw=1.4,linestyle=":",alpha=0.65,label="Wang/Lian"),
        Line2D([],[],color="#2ca02c",lw=1.4,linestyle=":",alpha=0.65,label="McMillan 2017"),
        Line2D([],[],color="#1f77b4",lw=1.4,linestyle=":",alpha=0.65,label="de Salas 2019 B2"),
        Line2D([],[],color="#9467bd",lw=1.4,linestyle=":",alpha=0.65,label="Barros 2016 MI"),
    ]
    ax.figure.legend(
        handles=_bary_handles, loc="upper left",
        bbox_to_anchor=(0.545, 0.995), ncol=1, frameon=False,
        title=r"Baryonic estimates ($v_N$)", fontsize=9.4, title_fontsize=11.2,
        handlelength=1.35, handletextpad=0.35, columnspacing=0.72, labelspacing=0.10,
    )

    # Vertical panels (same as make_fig3c + new models)
    fig.add_subplot(gs[1]).axis("off")
    rv_v = vertical["R_kpc"]
    zv_v = vertical["z_kpc"]
    bary_col = CSV_COLUMN["Baryonic reconstructed"]

    for i, radius in enumerate(sorted(set(rv_v))):
        axp = fig.add_subplot(gs_vert[i // 3, i % 3])

        # Observational data
        obs  = [v for v in vert_rows if abs(v["R_kpc"] - radius) < 1e-8]
        zobs = np.array([v["z_kpc"]          for v in obs])
        phio = np.array([v["Phi_kms2"]        for v in obs])
        sigo = np.array([v["sigma_Phi_kms2"]  for v in obs])
        order_obs = np.argsort(zobs)
        axp.fill_between(zobs[order_obs],
                         phio[order_obs]-sigo[order_obs],
                         phio[order_obs]+sigo[order_obs],
                         color="#ff9999", alpha=0.24, lw=0)
        axp.errorbar(zobs, phio, yerr=sigo,
                     xerr=np.array([v["sigma_z_kpc"] for v in obs]),
                     fmt="o", ms=3.2, color="black", ecolor="black",
                     elinewidth=0.95, capsize=2.6, capthick=0.95, zorder=8)

        # Baryonic band
        idx   = np.where(np.abs(rv_v - radius) < 1e-8)[0]
        order = idx[np.argsort(zv_v[idx])]
        zdense, b16 = dense_curve(zv_v[order], vertical[f"{bary_col}_p16"][order])
        _,      b50 = dense_curve(zv_v[order], vertical[f"{bary_col}_p50"][order])
        _,      b84 = dense_curve(zv_v[order], vertical[f"{bary_col}_p84"][order])
        axp.fill_between(zdense, b16, b84, color="#6baed6", alpha=0.14, lw=0)
        axp.plot(zdense, b50, color="#6baed6", lw=3.1, alpha=0.30)

        # Original models (STVG excluded), rainbow styles
        for model in ORIG_MODELS_FIG2B:
            color, ls, lw, alpha = FIG2B_STYLES[model]
            col = CSV_COLUMN[model]
            zdense, p16 = dense_curve(zv_v[order], vertical[f"{col}_p16"][order])
            _,      p50 = dense_curve(zv_v[order], vertical[f"{col}_p50"][order])
            _,      p84 = dense_curve(zv_v[order], vertical[f"{col}_p84"][order])
            ab = 0.12 if model == "HMG anis. s>1" else 0.08
            axp.fill_between(zdense, np.minimum(p16,p84), np.maximum(p16,p84),
                             color=color, alpha=ab, lw=0)
            axp.plot(zdense, p50, color=color, linestyle=ls,
                     lw=lw, alpha=max(alpha, 0.86))

        # New 3 models, rainbow styles
        idx_n  = np.where(np.abs(rv - radius) < 1e-8)[0]
        if len(idx_n) == 0:
            idx_n = np.where(np.abs(rv - radius) < 1.0)[0]
        order_n = idx_n[np.argsort(zv[idx_n])]
        for model in NEW_MODELS:
            color, ls, lw, alpha = FIG2B_STYLES[model]
            p = new_vert_pct[model]
            zdense, p16 = dense_curve(zv[order_n], p["p16"][order_n])
            _,      p50 = dense_curve(zv[order_n], p["p50"][order_n])
            _,      p84 = dense_curve(zv[order_n], p["p84"][order_n])
            axp.fill_between(zdense, np.minimum(p16,p84), np.maximum(p16,p84),
                             color=color, alpha=0.08, lw=0)
            axp.plot(zdense, p50, color=color, linestyle=ls, lw=lw, alpha=alpha)

        axp.set_title(rf"$R={radius:.2f}$", pad=2, fontsize=12.5)
        axp.set_xlim(0, 1.12)
        axp.set_ylim(0, 1500)
        if i % 3 == 0:
            axp.set_ylabel(r"$\Phi_z$ [km$^2$ s$^{-2}$]")
        else:
            axp.tick_params(labelleft=False)
        if i // 3 == 2:
            axp.set_xlabel(r"$z$ [kpc]")
        else:
            axp.tick_params(labelbottom=False)
        axp.grid(alpha=0.14)

    fig.savefig(PNG, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(PNG)

    print("\n--- chi2_nu (median across 100 draws) ---")
    for m in MODELS_FIG2B:
        print(f"  {m}: {chi_all.get(m, float('nan')):.3f}")
    print(f"  Emergent Gravity (Verlinde fixed, k=0): {chi_new.get('Emergent Gravity', float('nan')):.3f}")


# ─── percentile CSV output ────────────────────────────────────────────────────

def _write_percentile_csvs(r_line, rv, zv, rad, vert, stats, N):
    ps = (5, 16, 50, 84, 95)

    # Radial percentiles for displayed new models only
    rad_path = OUT / "fig2b_new_models_fig2_consolidated_radial_percentiles.csv"
    fields = ["R_kpc"] + [f"{CSV_COL_NEW[m]}_p{p}" for m in NEW_MODELS for p in ps]
    with rad_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh); w.writerow(fields)
        for i, r in enumerate(r_line):
            row = [f"{float(r):.9g}"]
            for m in NEW_MODELS:
                q = pct(rad[m])
                row += [f"{float(q[f'p{p}'][i]):.9g}" for p in ps]
            w.writerow(row)

    vert_path = OUT / "fig2b_new_models_fig2_consolidated_vertical_percentiles.csv"
    fields = ["R_kpc","z_kpc"] + [f"{CSV_COL_NEW[m]}_p{p}" for m in NEW_MODELS for p in ps]
    with vert_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh); w.writerow(fields)
        for i in range(len(rv)):
            row = [f"{float(rv[i]):.9g}", f"{float(zv[i]):.9g}"]
            for m in NEW_MODELS:
                q = pct(vert[m])
                row += [f"{float(q[f'p{p}'][i]):.9g}" for p in ps]
            w.writerow(row)

    # Stats summary for ALL fitted models (includes fixed VEG for table)
    stat_path = OUT / "fig2b_new_models_fig2_consolidated_stats_summary.csv"
    with stat_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh); w.writerow(["model","quantity","p5","p16","p50","p84","p95"])
        for m in ALL_FIT_MODELS:
            k = NEW_KMAP[m]
            chi_nu = stats[m]["chi_tot"] / max(N - k, 1)
            for qty, arr in [("chi2_radial",stats[m]["chi_r"]),
                              ("chi2_vertical",stats[m]["chi_z"]),
                              ("chi2_total",stats[m]["chi_tot"]),
                              ("chi2_nu",chi_nu)]:
                pv = np.percentile(arr, [5,16,50,84,95])
                w.writerow([m, qty, *[f"{x:.9g}" for x in pv]])
        # Also write best-fit a_EG distribution for VEG free
        if "a_eg" in stats.get("VEG (free a_EG)", {}):
            pv = np.percentile(stats["VEG (free a_EG)"]["a_eg"], [5,16,50,84,95])
            w.writerow(["VEG (free a_EG)", "a_eg_km2s2kpc", *[f"{x:.9g}" for x in pv]])
        # f(R) screened best-fit parameters
        if "delta" in stats.get("f(R) screened", {}):
            for qty, key in [("delta_sc", "delta"), ("x_c_fr_norm", "x_c_fr")]:
                pv = np.percentile(stats["f(R) screened"][key], [5,16,50,84,95])
                w.writerow(["f(R) screened", qty, *[f"{x:.9g}" for x in pv]])
        # Refracted Gravity best-fit parameters
        if "eps_inf" in stats.get("Refracted Gravity", {}):
            for qty, key in [("eps_inf", "eps_inf"), ("x_c_rg_norm", "x_c_rg")]:
                pv = np.percentile(stats["Refracted Gravity"][key], [5,16,50,84,95])
                w.writerow(["Refracted Gravity", qty, *[f"{x:.9g}" for x in pv]])


if __name__ == "__main__":
    main()

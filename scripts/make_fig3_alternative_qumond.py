import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize, minimize_scalar

from make_fig2_radial_extended import collect_radial_fit_constraints, extend_mcgaugh2018_model_line, wang2020_deduplicated_compilation
from compare_hmg_vertical_eq27_eq37 import hmg_eq27_vertical
from fit_hmg_sR_sZ import build_inputs as build_hmg_s_inputs
from reproduce_fig1_fit import (
    GAS_SCALE,
    PAPER_TOTAL_PARAMS,
    cached_arrays,
    component_grid,
    component_predictions,
    halo_v2_phi,
    stvg_effective_grid,
    vertical_force_from_phi,
)
from run_comparisons import A0_KMS2_PER_KPC, FIG_DIR, G, R_SUN, bulge_accel_components, bulge_potential, nu_mond, parse_tex_tables


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
BARYON_CURVE_PATH = OUT / "fig2_hybrid_baryonic_vn.csv"
BARYON_RADIUS_COLUMN = "R_kpc"
BARYON_SPEED_COLUMN = "vN_kms"
BARYON_STAT_LOW_PATH = None
BARYON_STAT_HIGH_PATH = None
BARYON_SYSTEMATIC_PATH = None
BARYON_SYSTEMATIC_SPEED_COLUMN = "vN_kms"
BARYON_SYSTEMATIC_SHOW_EDGE = False
BARYON_SHOW_BASELINE_LEGEND = True
EXTRA_DEPENDENT_HANDLES = []

# Legend layout overrides (set in caller scripts)
LEGEND_INDEP_NCOL    = 2
LEGEND_INDEP_ANCHOR  = (0.015, 0.995)
LEGEND_INDEP_LOC     = "upper left"
LEGEND_DEP_NCOL      = 2
LEGEND_DEP_ANCHOR    = (0.995, 0.995)
LEGEND_DEP_LOC       = "upper right"
LEGEND_MODEL_TITLE        = "Models"
LEGEND_MODEL_NCOL         = 1
LEGEND_MODEL_IN_FIG       = False   # True → figure.legend at top; False → ax.legend lower-left
LEGEND_MODEL_ANCHOR       = (0.01, 0.03)
LEGEND_MODEL_LOC          = "lower left"
LEGEND_MODEL_LABELSPACING = 0.18

# X-axis scale ("log" or "asinh")
XSCALE             = "log"
XSCALE_ASINH_SCALE = 8.0


def _asinh_forward(x):
    return np.arcsinh(np.asarray(x, dtype=float) / XSCALE_ASINH_SCALE)


def _asinh_inverse(y):
    return XSCALE_ASINH_SCALE * np.sinh(np.asarray(y, dtype=float))

MODELS = [
    "Simple MOND",
    "Standard MOND",
    "RAR MOND",
    "STVG",
    "CDM NFW",
    "CDM Einasto",
    "McGaugh 2018 MOND",
    "HMG anis. s>1",
    "QUMOND simple 3D",
]

PLOTTED_MODELS = [
    "QUMOND simple 3D",
    "Standard MOND",
    "STVG",
    "CDM NFW",
    "CDM Einasto",
    "HMG anis. s>1",
]

STYLES = {
    "Simple MOND": ("#32cd32", "-.", 1.8, 0.68),
    "Standard MOND": ("#00bfff", "-.", 1.8, 0.68),
    "RAR MOND": ("#4169e1", "-.", 1.8, 0.68),
    "STVG": ("#9a32cd", ":", 2.0, 0.74),
    "CDM NFW": ("#ff8c00", "--", 2.0, 0.74),
    "CDM Einasto": ("#e41a1c", "--", 2.0, 0.74),
    "McGaugh 2018 MOND": ("#74c476", "-", 1.9, 0.78),
    "HMG anis. s>1": ("#b784d7", "-", 4.0, 0.74),
    "QUMOND simple 3D": ("#74c476", "-", 1.9, 0.78),
}


def read_table(path):
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    return data


def sigma_to_kz(sigma_msun_pc2):
    return 2.0 * math.pi * G * sigma_msun_pc2 * 1.0e6


def lc25_points():
    return [
        ("LC25_Rsun", R_SUN, 1.05, 39.0, 18.0),
        ("LC25_R10", 10.0, 1.05, 28.7, 9.6),
        ("LC25_R13", 13.0, 1.05, 23.0, 5.7),
        ("LC25_R16", 16.0, 1.05, 16.9, 5.8),
        ("LC25_R19", 19.0, 1.05, 11.4, 6.6),
    ]


def build_newtonian_phi(rot, vert):
    thin_g = component_grid("thin")
    thick_g = component_grid("thick")
    gas_g = component_grid("gas")
    thin = cached_arrays("component_thin_obs", lambda: component_predictions(rot, vert, thin_g))
    thick = cached_arrays("component_thick_obs", lambda: component_predictions(rot, vert, thick_g))
    gas = cached_arrays("component_gas_obs", lambda: component_predictions(rot, vert, gas_g))
    rrot = np.array([r["R_kpc"] for r in rot])
    rv = np.array([r["R_kpc"] for r in vert])
    zv = np.array([r["z_kpc"] for r in vert])
    bR, _ = bulge_accel_components(rrot, np.zeros_like(rrot))
    v2_b = np.maximum(rrot * np.abs(bR), 0.0)
    ph_b = bulge_potential(np.sqrt(rv * rv + zv * zv)) - bulge_potential(rv)
    return thin[0] + thick[0] + GAS_SCALE * gas[0] + v2_b, thin[1] + thick[1] + GAS_SCALE * gas[1] + ph_b


def mcgaugh_vertical(rot, vert):
    v2_n, phi_n = build_newtonian_phi(rot, vert)
    rrot = np.array([r["R_kpc"] for r in rot])
    rv = np.array([r["R_kpc"] for r in vert])
    mc = extend_mcgaugh2018_model_line(800.0)
    vc_mc = np.interp(rrot, mc[:, 0], mc[:, 1], left=mc[0, 1], right=mc[-1, 1])
    factor = vc_mc * vc_mc / np.maximum(v2_n, 1e-12)
    return np.interp(rv, rrot, factor, left=factor[0], right=factor[-1]) * phi_n


def fit_mond_joint_branches(rot, vert, r_line):
    """Refit the Fig. 1 MOND proxies on the enlarged radial--vertical vector."""
    thin_g = component_grid("thin")
    thick_g = component_grid("thick")
    gas_g = component_grid("gas")
    thin_obs = cached_arrays("component_thin_obs", lambda: component_predictions(rot, vert, thin_g))
    thick_obs = cached_arrays("component_thick_obs", lambda: component_predictions(rot, vert, thick_g))
    gas_obs = cached_arrays("component_gas_obs", lambda: component_predictions(rot, vert, gas_g))

    base_r = np.geomspace(1.0, 800.0, 280)
    rot_line = [{"R_kpc": float(r)} for r in base_r]
    vert_dummy = [{"R_kpc": 8.178, "z_kpc": 0.0}]
    thin_line = cached_arrays("fig2_component_thin_radial_1_800", lambda: component_predictions(rot_line, vert_dummy, thin_g))
    thick_line = cached_arrays("fig2_component_thick_radial_1_800", lambda: component_predictions(rot_line, vert_dummy, thick_g))
    bary = read_table(OUT / "fig2_hybrid_baryonic_vn.csv")
    common_v2 = PchipInterpolator(bary["R_kpc"], bary["vN_kms"] ** 2, extrapolate=True)(r_line)
    thin_r = PchipInterpolator(base_r, thin_line[0], extrapolate=True)(r_line)
    thick_r = PchipInterpolator(base_r, thick_line[0], extrapolate=True)(r_line)

    rv = np.array([v["R_kpc"] for v in vert])
    zv = np.array([v["z_kpc"] for v in vert])
    ph_obs = np.array([v["Phi_kms2"] for v in vert])
    sig_phi = np.array([v["sigma_Phi_kms2"] for v in vert])
    sig_z = np.array([v["sigma_z_kpc"] for v in vert])
    ph_b = bulge_potential(np.sqrt(rv * rv + zv * zv)) - bulge_potential(rv)
    phi_fixed = GAS_SCALE * gas_obs[1] + ph_b

    radial_obs, _ = collect_radial_fit_constraints(rot)
    rr, vc_obs, sig_v = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]

    def evaluate(kind, theta):
        thin_s, thick_s = theta
        v2_n = common_v2 + (thin_s - 1.0) * thin_r + (thick_s - 1.0) * thick_r
        nu = nu_mond(np.maximum(v2_n / r_line, 1e-30) / A0_KMS2_PER_KPC, kind)
        vc = np.sqrt(np.maximum(nu * v2_n, 0.0))
        phi_n = thin_s * thin_obs[1] + thick_s * thick_obs[1] + phi_fixed
        phi = np.interp(rv, r_line, nu, left=nu[0], right=nu[-1]) * phi_n
        return vc, phi

    rows = []
    radial_curves = {}
    vertical_curves = {}
    for model, kind in [("Simple MOND", "simple"), ("Standard MOND", "standard"), ("RAR MOND", "rar")]:
        def objective(theta):
            vc, phi = evaluate(kind, theta)
            pred = np.interp(rr, r_line, vc, left=vc[0], right=vc[-1])
            kz = vertical_force_from_phi(phi, rv, zv)
            sig_eff = np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)
            return float(np.sum(((pred - vc_obs) / sig_v) ** 2) + np.sum(((phi - ph_obs) / sig_eff) ** 2))

        result = minimize(objective, np.array([1.0, 1.0]), method="L-BFGS-B", bounds=[(0.3, 2.5), (0.3, 2.5)])
        vc, phi = evaluate(kind, result.x)
        radial_curves[model] = (r_line, vc)
        vertical_curves[model] = phi
        rows.append((model, float(result.x[0]), float(result.x[1]), float(result.fun)))

    with (OUT / "fig3_mond_joint_fit_summary.csv").open("w", encoding="utf-8") as f:
        f.write("model,thin_scale,thick_scale,chi2_total\n")
        for model, thin_s, thick_s, chi2 in rows:
            f.write(f"{model},{thin_s:.8g},{thick_s:.8g},{chi2:.8g}\n")
    return radial_curves, vertical_curves


def fit_stvg_cdm_joint_branches(rot, vert, r_line, fig2):
    """Fit STVG and CDM to one common enlarged radial--vertical objective."""
    bary = read_table(OUT / "fig2_hybrid_baryonic_vn.csv")
    common_v2 = PchipInterpolator(bary["R_kpc"], bary["vN_kms"] ** 2, extrapolate=True)(r_line)
    _v2_n_obs, phi_n = build_newtonian_phi(rot, vert)
    radial_obs, _ = collect_radial_fit_constraints(rot)
    rr, vc_obs, sig_v = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    rv = np.array([v["R_kpc"] for v in vert])
    zv = np.array([v["z_kpc"] for v in vert])
    phi_obs = np.array([v["Phi_kms2"] for v in vert])
    sig_phi = np.array([v["sigma_Phi_kms2"] for v in vert])
    sig_z = np.array([v["sigma_z_kpc"] for v in vert])

    def joint_chi2(vc_line, phi):
        vc = np.interp(rr, r_line, vc_line, left=vc_line[0], right=vc_line[-1])
        kz = vertical_force_from_phi(phi, rv, zv)
        sig_eff = np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)
        return float(np.sum(((vc - vc_obs) / sig_v) ** 2) + np.sum(((phi - phi_obs) / sig_eff) ** 2))

    # STVG: retain the verified finite-grid Yukawa correction and use one
    # alpha for both projections. mu remains fixed to the Fig. 1 calibration.
    stvg_alpha0 = PAPER_TOTAL_PARAMS["STVG"]["alpha"]
    stvg_mu = PAPER_TOTAL_PARAMS["STVG"]["mu"]
    fig2_refits = read_table(OUT / "fig2_radial_reference_refits.csv")
    stvg_row = next(row for row in fig2_refits if row["model"] == "STVG")
    stvg_alpha_radial = float(str(stvg_row["parameters"]).split("alpha=")[1].split(";")[0])
    stvg_radial = np.asarray(fig2["STVG"], dtype=float)
    delta_stvg_v2 = np.maximum((stvg_radial * stvg_radial - common_v2) / stvg_alpha_radial, 0.0)
    thin_g, thick_g, gas_g, bulge_g = (component_grid(name) for name in ("thin", "thick", "gas", "bulge"))
    grids = (thin_g, thick_g, gas_g, bulge_g)
    scales = (PAPER_TOTAL_PARAMS["STVG"]["thin"], PAPER_TOTAL_PARAMS["STVG"]["thick"], GAS_SCALE, 1.0)
    stvg_obs = cached_arrays(
        "stvg_obs",
        lambda: stvg_effective_grid(rot, vert, grids, scales, stvg_alpha0, stvg_mu),
    )
    stvg_obs_newtonian = cached_arrays(
        "fig3_stvg_obs_newtonian",
        lambda: stvg_effective_grid(rot, vert, grids, scales, 0.0, stvg_mu),
    )
    delta_stvg_phi = (stvg_obs[1] - stvg_obs_newtonian[1]) / stvg_alpha0

    def evaluate_stvg(alpha):
        return np.sqrt(np.maximum(common_v2 + alpha * delta_stvg_v2, 0.0)), phi_n + alpha * delta_stvg_phi

    stvg_res = minimize_scalar(
        lambda alpha: joint_chi2(*evaluate_stvg(float(alpha))),
        bounds=(0.05, 40.0),
        method="bounded",
    )

    def evaluate_cdm(model, theta):
        v2_h_line, _ = halo_v2_phi(
            [{"R_kpc": float(r)} for r in r_line],
            [{"R_kpc": float(rv[0]), "z_kpc": 0.0}],
            model,
            theta,
        )
        _v2_h_obs, phi_h = halo_v2_phi(rot, vert, model, theta)
        return np.sqrt(np.maximum(common_v2 + v2_h_line, 0.0)), phi_n + phi_h

    nfw_res = minimize(
        lambda theta: joint_chi2(*evaluate_cdm("nfw", theta)),
        np.array([-0.51, 1.27]),
        method="L-BFGS-B",
        bounds=[(-3.0, 1.0), (0.0, 2.3)],
    )
    ein_res = minimize(
        lambda theta: joint_chi2(*evaluate_cdm("einasto", theta)),
        np.array([-0.48, 1.15, 0.41]),
        method="L-BFGS-B",
        bounds=[(-3.0, 1.0), (0.0, 2.3), (0.05, 1.0)],
    )
    stvg_vc, stvg_phi = evaluate_stvg(float(stvg_res.x))
    nfw_vc, nfw_phi = evaluate_cdm("nfw", nfw_res.x)
    ein_vc, ein_phi = evaluate_cdm("einasto", ein_res.x)
    with (OUT / "fig3_stvg_cdm_joint_fit_summary.csv").open("w", encoding="utf-8") as f:
        f.write("model,chi2_total,parameters\n")
        f.write(f"STVG,{stvg_res.fun:.8g},alpha={float(stvg_res.x):.8g};mu_fixed={stvg_mu:.8g}\n")
        f.write(f"CDM NFW,{nfw_res.fun:.8g},logrho={nfw_res.x[0]:.8g};logrs={nfw_res.x[1]:.8g}\n")
        f.write(f"CDM Einasto,{ein_res.fun:.8g},logrho={ein_res.x[0]:.8g};logrs={ein_res.x[1]:.8g};alpha={ein_res.x[2]:.8g}\n")
    return (
        {"STVG": (r_line, stvg_vc), "CDM NFW": (r_line, nfw_vc), "CDM Einasto": (r_line, ein_vc)},
        {"STVG": stvg_phi, "CDM NFW": nfw_phi, "CDM Einasto": ein_phi},
    )


def chi2_summary(rot, vert, radial_curves, vertical_curves):
    radial_obs, _ = collect_radial_fit_constraints(rot)
    radial_sensitivity, _ = collect_radial_fit_constraints(rot, include_model_dependent=True)
    r_obs, vc_obs, sig_v = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    r_sens, vc_sens, sig_v_sens = radial_sensitivity[:, 0], radial_sensitivity[:, 1], radial_sensitivity[:, 2]
    rv = np.array([v["R_kpc"] for v in vert])
    zv = np.array([v["z_kpc"] for v in vert])
    phi_obs = np.array([v["Phi_kms2"] for v in vert])
    sig_phi = np.array([v["sigma_Phi_kms2"] for v in vert])
    sig_z = np.array([v["sigma_z_kpc"] for v in vert])
    n = len(r_obs) + len(vert)
    k_map = {"STVG": 1, "CDM NFW": 2, "CDM Einasto": 3, "McGaugh 2018 MOND": 0, "QUMOND simple 3D": 0}
    rows = []
    for model in MODELS:
        rr, vv = radial_curves[model]
        vc = np.interp(r_obs, rr, vv, left=vv[0], right=vv[-1])
        chi_r = float(np.sum(((vc - vc_obs) / sig_v) ** 2))
        vc_sensitivity = np.interp(r_sens, rr, vv, left=vv[0], right=vv[-1])
        chi_r_sensitivity = float(np.sum(((vc_sensitivity - vc_sens) / sig_v_sens) ** 2))
        phi = vertical_curves[model]
        kz = vertical_force_from_phi(phi, rv, zv)
        sig_eff = np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)
        chi_phi = float(np.sum(((phi - phi_obs) / sig_eff) ** 2))
        k = k_map.get(model, 2)
        n_tot = n
        chi_lc = 0.0
        chi_z = chi_phi
        n_sensitivity = len(r_sens) + len(vert)
        rows.append(
            (
                model, k, n_tot, chi_r, chi_phi, chi_lc, chi_z,
                chi_r + chi_z, (chi_r + chi_z) / max(n_tot - k, 1),
                n_sensitivity, chi_r_sensitivity, chi_r_sensitivity + chi_z,
                (chi_r_sensitivity + chi_z) / max(n_sensitivity - k, 1),
            )
        )
    return rows


def fit_parameter(kind):
    data = read_table(OUT / "fig2_hmg_radial_all_observed_fit_summary.csv")
    for row in data:
        if row["kind"] == kind:
            return float(row["best_parameter"])
    raise KeyError(kind)


def fit_hmg_vertical_branch(s_r, z_bounds, Rrot, Rv, zv, v2_n, v2_n_vert, phi_n, vert):
    phi_obs = np.array([v["Phi_kms2"] for v in vert])
    sig_phi = np.array([v["sigma_Phi_kms2"] for v in vert])
    sig_z = np.array([v["sigma_z_kpc"] for v in vert])

    lo, hi = np.log(z_bounds[0]), np.log(z_bounds[1])

    def objective(log_s_z):
        s_z = float(np.exp(log_s_z))
        phi, _x_z, _f_z = hmg_eq27_vertical(Rv, zv, v2_n_vert, phi_n, s_z)
        kz = vertical_force_from_phi(phi, Rv, zv)
        sig_eff = np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)
        return float(np.sum(((phi - phi_obs) / sig_eff) ** 2))

    res = minimize_scalar(objective, bounds=(lo, hi), method="bounded", options={"xatol": 1e-6})
    s_z = float(np.exp(res.x))
    phi, x_z, f_z = hmg_eq27_vertical(Rv, zv, v2_n_vert, phi_n, s_z)
    return s_z, phi, float(res.fun), float(np.median(x_z)), float(np.median(f_z))


def plot_radial_panel(ax, rot, radial_curves, chi):
    def as_float(values):
        out = []
        for value in values:
            text = str(value).strip()
            out.append(float(text) if text and text.lower() != "nan" else np.nan)
        return np.asarray(out, dtype=float)

    if XSCALE == "asinh":
        ax.set_xscale("function", functions=(_asinh_forward, _asinh_inverse))
    else:
        ax.set_xscale("log")
    ax.set_xlim(1.0, 400.0)
    ax.set_ylim(0.0, 300.0)

    independent_handles = []
    dependent_handles = []
    baryon_path = BARYON_CURVE_PATH
    if baryon_path.exists():
        bary = read_table(baryon_path)
        bary_r = bary[BARYON_RADIUS_COLUMN]
        bary_v = bary[BARYON_SPEED_COLUMN]
        if BARYON_SYSTEMATIC_PATH is not None and BARYON_SYSTEMATIC_PATH.exists():
            systematic = read_table(BARYON_SYSTEMATIC_PATH)
            systematic_v = np.interp(bary_r, systematic["R_kpc"], systematic[BARYON_SYSTEMATIC_SPEED_COLUMN])
            low = np.minimum(bary_v, systematic_v)
            high = np.maximum(bary_v, systematic_v)
            if BARYON_STAT_LOW_PATH is not None and BARYON_STAT_LOW_PATH.exists():
                stat_low = read_table(BARYON_STAT_LOW_PATH)
                low = np.minimum(low, np.interp(bary_r, stat_low["R_kpc"], stat_low[BARYON_SPEED_COLUMN]))
            if BARYON_STAT_HIGH_PATH is not None and BARYON_STAT_HIGH_PATH.exists():
                stat_high = read_table(BARYON_STAT_HIGH_PATH)
                high = np.maximum(high, np.interp(bary_r, stat_high["R_kpc"], stat_high[BARYON_SPEED_COLUMN]))
            envelope = ax.fill_between(bary_r, low, high, color="#6baed6", alpha=0.11, lw=0, label="Baryonic-model systematic envelope")
            dependent_handles.append(envelope)
            if BARYON_SYSTEMATIC_SHOW_EDGE:
                ax.plot(bary_r, systematic_v, color="#3182bd", linestyle="--", lw=1.35, alpha=0.48)
        if (
            BARYON_STAT_LOW_PATH is not None
            and BARYON_STAT_HIGH_PATH is not None
            and BARYON_STAT_LOW_PATH.exists()
            and BARYON_STAT_HIGH_PATH.exists()
        ):
            stat_low = read_table(BARYON_STAT_LOW_PATH)
            stat_high = read_table(BARYON_STAT_HIGH_PATH)
            low = np.interp(bary_r, stat_low["R_kpc"], stat_low[BARYON_SPEED_COLUMN])
            high = np.interp(bary_r, stat_high["R_kpc"], stat_high[BARYON_SPEED_COLUMN])
            stat_band = ax.fill_between(bary_r, low, high, color="#3182bd", alpha=0.18, lw=0, label=r"Baryonic baseline $68\%$ interval")
            dependent_handles.append(stat_band)
        line, = ax.plot(bary[BARYON_RADIUS_COLUMN], bary[BARYON_SPEED_COLUMN], color="#6baed6", lw=4.6, alpha=0.20, label=r"Adopted baryonic baseline ($v_N$)")
        if BARYON_SHOW_BASELINE_LEGEND:
            dependent_handles.append(line)

    r_obs = np.array([row["R_kpc"] for row in rot])
    vc_obs = np.array([row["vc_kms"] for row in rot])
    sig_obs = np.array([row["sigma_obs_kms"] for row in rot])
    sig_total = np.array([row["sigma_total_kms"] for row in rot])
    order = np.argsort(r_obs)
    band = ax.fill_between(
        r_obs[order],
        vc_obs[order] - sig_obs[order],
        vc_obs[order] + sig_obs[order],
        color="#ff9999",
        alpha=0.32,
        lw=0,
        label="Wang et al. 2026 (Obs. Err.)",
    )
    independent_handles.append(band)
    independent_handles.append(ax.errorbar(r_obs, vc_obs, yerr=sig_total, fmt="o", ms=3.3, color="#1a3a9c", ecolor="#1a3a9c", lw=0.8, label="Wang et al. 2026 RC", zorder=8))

    cat_path = OUT / "fig2_observational_catalog.csv"
    if cat_path.exists():
        cat = read_table(cat_path)
        group_style = [
            ("Feng2026", "dataset", "h", "#f781bf", "Feng et al. 2026 Cepheids", "independent", False),
            ("McClureDickey2016", "dataset", "o", "#009e73", "McClure-Dickey 2016 Q1 H I binned", "independent", False),
            ("McClureDickey2007", "dataset", "o", "#b54f12", "McClure-Dickey 2007 Q4 H I binned", "independent", False),
            ("Eilers2019_McGaugh2019_adjusted", "dataset", "s", "#1b9e9a", "Eilers/McGaugh 2019 Gaia points", "independent", False),
            ("Watkins2019", "dataset", "v", "#888888", r"Watkins et al. 2019 TME $M(<39.5\,{\rm kpc})$", "dependent", True),
            ("Deason2021", "dataset", "*", "#888888", r"Deason et al. 2021 DF $M(<100\,{\rm kpc})$", "dependent", True),
            ("Wang2020_Deason2012_", "dataset", "^", "#888888", r"Deason et al. 2012 DF $M(<R)$", "dependent", True),
            ("Wang2020_", "dataset", "x", "#888888", "Wang et al. 2020 compilation", "dependent", False),
            ("Bird2022_digitized_KG_Jeans", "dataset", "o", "#888888", "Bird et al. 2022 KG Jeans", "dependent", False),
            ("Bird2022_digitized_KG_TME", "dataset", "o", "#888888", "Bird et al. 2022 KG TME", "dependent", True),
            ("Bird2022_digitized_BHB_Jeans", "dataset", "s", "#888888", "Bird et al. 2022 BHB Jeans", "dependent", False),
            ("Bird2022_digitized_BHB_TME", "dataset", "s", "#888888", "Bird et al. 2022 BHB TME", "dependent", True),
        ]
        wang_mask = np.array([str(value).startswith("Wang2020_") for value in cat["dataset"]])
        wang_kept = {row[0] for row in wang2020_deduplicated_compilation()}
        for key, column, marker, color, label, legend_group, filled in group_style:
            mask = np.array([(key in str(x)) for x in cat[column]])
            if key == "Wang2020_":
                mask &= np.array([("Deason2012" not in str(x)) for x in cat["dataset"]])
            if key.startswith("Wang2020_"):
                mask &= np.array([(not str(dataset).startswith("Wang2020_")) or dataset in wang_kept for dataset in cat["dataset"]])
            if not np.any(mask):
                continue
            rr = as_float(cat["R_kpc"][mask])
            vv = as_float(cat["vc_kms"][mask])
            ss = as_float(cat["sigma_v_kms"][mask])
            finite = np.isfinite(rr) & np.isfinite(vv)
            if not np.any(finite):
                continue
            h = ax.errorbar(
                rr[finite],
                vv[finite],
                yerr=ss[finite] if np.any(np.isfinite(ss[finite])) else None,
                fmt=marker,
                ms=4.0 if marker != "*" else 7.0,
                mfc=color if filled else "white",
                mec=color,
                ecolor=color,
                alpha=0.72,
                lw=0.7,
                label=label,
                zorder=8,
            )
            (independent_handles if legend_group == "independent" else dependent_handles).append(h)

    model_handles = []
    for model in PLOTTED_MODELS:
        color, ls, lw, alpha = STYLES[model]
        rr, vv = radial_curves[model]
        display_model = {
            "Standard MOND": "Standard MOND",
            "McGaugh 2018 MOND": "McGaugh 2018 MOND [published radial line]",
            "HMG anis. s>1": r"HMG $s_R,s_z>1$ (This Work)",
            "QUMOND simple 3D": "QUMOND simple 3D",
        }.get(model, model)
        label = rf"{display_model} ($\chi_\nu^2={chi[model]:.2f}$)"
        line, = ax.plot(rr, vv, color=color, linestyle=ls, lw=lw, alpha=alpha, label=label, zorder=4)
        model_handles.append(line)

    ax.set_xlabel(r"$R$ [kpc]", labelpad=7)
    ax.set_ylabel(r"$v_c$ [km s$^{-1}$]")
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 400])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100", "200", "400"])
    ax.grid(True, which="major", color="0.88", lw=0.8)
    ax.figure.legend(handles=independent_handles, loc=LEGEND_INDEP_LOC, bbox_to_anchor=LEGEND_INDEP_ANCHOR, ncol=LEGEND_INDEP_NCOL, frameon=False, title="Model-independent observations", fontsize=9.4, title_fontsize=11.2, handlelength=1.35, handletextpad=0.35, columnspacing=0.72, labelspacing=0.10)
    dependent_handles = list(EXTRA_DEPENDENT_HANDLES) + dependent_handles
    ax.figure.legend(handles=dependent_handles, loc=LEGEND_DEP_LOC, bbox_to_anchor=LEGEND_DEP_ANCHOR, ncol=LEGEND_DEP_NCOL, frameon=False, title="Model-dependent observations", fontsize=9.4, title_fontsize=11.2, handlelength=1.35, handletextpad=0.35, columnspacing=0.72, labelspacing=0.10)
    _model_kw = dict(handles=model_handles, ncol=LEGEND_MODEL_NCOL, frameon=False, title=LEGEND_MODEL_TITLE, fontsize=9.4, title_fontsize=11.4, handlelength=2.35, handletextpad=0.38, labelspacing=LEGEND_MODEL_LABELSPACING)
    if LEGEND_MODEL_IN_FIG:
        ax.figure.legend(loc=LEGEND_MODEL_LOC, bbox_to_anchor=LEGEND_MODEL_ANCHOR, **_model_kw)
    else:
        ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.03), **_model_kw)


def main():
    rot, vert = parse_tex_tables()
    _radial_sensitivity, radial_sensitivity_rows = collect_radial_fit_constraints(rot, include_model_dependent=True)
    with (OUT / "fig3_internal_sensitivity_radial_constraints.csv").open("w", encoding="utf-8") as f:
        f.write("R_kpc,vc_kms,sigma_kms,label\n")
        for radius, vc, sigma, label in radial_sensitivity_rows:
            if 1.0 <= radius <= 800.0:
                f.write(f"{radius:.8g},{vc:.8g},{max(sigma, 3.0):.8g},{label}\n")
    fig2 = read_table(OUT / "fig2_extended_radial_curves.csv")
    fig1v = read_table(OUT / "reproduced_fig1_vertical_curves.csv")
    r2 = fig2["R_kpc"]
    radial_curves, stvg_cdm_vertical = fit_stvg_cdm_joint_branches(rot, vert, r2, fig2)
    s_ge1_curve = read_table(OUT / "fig2_hmg_s_ge1_radial_curve.csv")
    radial_curves["HMG anis. s>1"] = (s_ge1_curve["R_kpc"], s_ge1_curve["vc_HMG_s_ge1_kms"])
    mc = extend_mcgaugh2018_model_line(800.0)
    radial_curves["McGaugh 2018 MOND"] = (mc[:, 0], mc[:, 1])

    s_r = fit_parameter("s_R")
    s_r_ge1 = fit_parameter("s_R_ge_1")
    s_inputs = build_hmg_s_inputs()
    _rot_s, _vert_s, Rrot_s, Rv_s, zv_s, v2_n_s, v2_n_vert_s, phi_n_s, *_ = s_inputs
    s_z, phi_s, chi_z_hmg, med_xz, med_fz = fit_hmg_vertical_branch(
        s_r, (0.01, 300.0), Rrot_s, Rv_s, zv_s, v2_n_s, v2_n_vert_s, phi_n_s, vert
    )
    s_z_ge1, phi_s_ge1, chi_z_hmg_ge1, med_xz_ge1, med_fz_ge1 = fit_hmg_vertical_branch(
        s_r_ge1, (1.0, 300.0), Rrot_s, Rv_s, zv_s, v2_n_s, v2_n_vert_s, phi_n_s, vert
    )
    with (OUT / "fig3_hmg_s_ge1_vertical_summary.csv").open("w", encoding="utf-8") as f:
        f.write("case,radial_acceleration,vertical_acceleration,s_R,s_z,chi2_vertical,median_xz,median_fz\n")
        f.write(f"s_lt_1_diagnostic,total_effective,spatial_projected,{s_r:.8g},{s_z:.8g},{chi_z_hmg:.8g},{med_xz:.8g},{med_fz:.8g}\n")
        f.write(
            f"physical_s_gt_1,total_effective,spatial_projected,{s_r_ge1:.8g},{s_z_ge1:.8g},"
            f"{chi_z_hmg_ge1:.8g},{med_xz_ge1:.8g},{med_fz_ge1:.8g}\n"
        )

    mond_radial, mond_vertical = fit_mond_joint_branches(rot, vert, r2)
    radial_curves.update(mond_radial)
    vertical_curves = {
        **mond_vertical,
        **stvg_cdm_vertical,
        "HMG anis. s>1": phi_s_ge1,
    }
    vertical_curves["McGaugh 2018 MOND"] = mcgaugh_vertical(rot, vert)
    qumond = read_table(OUT / "qumond_mcgaugh_imig_3d_radial.csv")
    qumond_vertical = read_table(OUT / "qumond_mcgaugh_imig_3d_vertical.csv")
    radial_curves["QUMOND simple 3D"] = (qumond["R_kpc"], qumond["QUMOND_simple"])
    vertical_curves["QUMOND simple 3D"] = qumond_vertical["QUMOND_simple"]
    rows = chi2_summary(rot, vert, radial_curves, vertical_curves)
    OUT.mkdir(exist_ok=True)
    with (OUT / "fig3_alternative_qumond_mcgaugh_imig_summary.csv").open("w", encoding="utf-8") as f:
        f.write("model,k,N_primary,chi2_radial_primary,chi2_vertical_wang_phi,chi2_vertical_lc25_kz,chi2_vertical,chi2_total_primary,chi2_nu_primary,N_sensitivity,chi2_radial_sensitivity,chi2_total_sensitivity,chi2_nu_sensitivity\n")
        for row in rows:
            f.write(",".join([row[0], str(row[1]), str(row[2])] + [f"{x:.8g}" for x in row[3:]]) + "\n")
    with (OUT / "fig3_lopez_corredoira_2025_kz.csv").open("w", encoding="utf-8") as f:
        f.write("label,R_kpc,z_kpc,Sigma_Msun_pc2,sigma_Sigma_Msun_pc2,Kz_kms2_kpc,sigma_Kz_kms2_kpc\n")
        for label, r, z, sigma, dsigma in lc25_points():
            f.write(f"{label},{r:.8g},{z:.8g},{sigma:.8g},{dsigma:.8g},{sigma_to_kz(sigma):.8g},{sigma_to_kz(dsigma):.8g}\n")

    chi = {r[0]: r[8] for r in rows}
    plt.rcParams.update({"font.size": 12.0, "axes.labelsize": 13.0, "xtick.labelsize": 11.0, "ytick.labelsize": 11.0, "legend.fontsize": 9.0})
    fig = plt.figure(figsize=(12.8, 12.1))
    gs = fig.add_gridspec(
        3,
        1,
        height_ratios=[1.26, 0.15, 1.0],
        hspace=0.035,
        left=0.068,
        right=0.985,
        bottom=0.058,
        top=0.892,
    )
    gs_vert = gs[2].subgridspec(3, 3, hspace=0.30, wspace=0.12)
    ax = fig.add_subplot(gs[0])
    plot_radial_panel(ax, rot, radial_curves, chi)
    ax_stats = fig.add_subplot(gs[1])
    ax_stats.axis("off")

    rv = fig1v["R_kpc"]
    zv = fig1v["z_kpc"]
    radii = sorted(set(rv))
    for i, radius in enumerate(radii):
        axp = fig.add_subplot(gs_vert[i // 3, i % 3])
        obs = [v for v in vert if abs(v["R_kpc"] - radius) < 1e-8]
        zobs = np.array([v["z_kpc"] for v in obs])
        phiobs = np.array([v["Phi_kms2"] for v in obs])
        sig = np.array([v["sigma_Phi_kms2"] for v in obs])
        obs_order = np.argsort(zobs)
        axp.fill_between(zobs[obs_order], phiobs[obs_order] - sig[obs_order], phiobs[obs_order] + sig[obs_order], color="#ff9999", alpha=0.24, lw=0)
        axp.errorbar(zobs, phiobs, yerr=sig, xerr=np.array([v["sigma_z_kpc"] for v in obs]), fmt="o", ms=3.2, color="black", ecolor="black", elinewidth=0.95, lw=0.95, capsize=2.6, capthick=0.95)
        idx = np.where(np.abs(rv - radius) < 1e-8)[0]
        order = idx[np.argsort(zv[idx])]
        for model in PLOTTED_MODELS:
            color, ls, lw, alpha = STYLES[model]
            zbase = np.r_[0.0, zv[order]]
            pbase = np.r_[0.0, vertical_curves[model][order]]
            zdense = np.linspace(0.0, 1.1, 100)
            pdense = PchipInterpolator(zbase, pbase, extrapolate=True)(zdense)
            axp.plot(zdense, pdense, color=color, linestyle=ls, lw=lw, alpha=alpha)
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

    path = FIG_DIR / "fig3_alternative_qumond_mcgaugh_imig.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")
    for row in rows:
        print(
            f"{row[0]}: chi2_r={row[3]:.3g}, chi2_phi={row[4]:.3g}, "
            f"chi2_lc={row[5]:.3g}, chi2_nu={row[8]:.3g}, "
            f"chi2_nu_sensitivity={row[12]:.3g}"
        )


if __name__ == "__main__":
    main()


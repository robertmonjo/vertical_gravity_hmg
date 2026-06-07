import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.optimize import minimize

from make_fig2_radial_extended import (
    collect_radial_fit_constraints,
    extend_mcgaugh2018_model_line,
    hmg_epsilon_radial_curve,
    load_mcgaugh2019_portail_inner,
    load_mcgaugh2019_gaia_adjusted,
    load_two_column,
    bin_terminal_velocities,
    mass_to_vcirc,
)
from reproduce_fig1_fit import (
    C_KMS,
    GAS_SCALE,
    MOND_FIT_PARAMS,
    PAPER_TOTAL_PARAMS,
    PREFIT_CDM_BY_GAS,
    T0_KPC_PER_KMS,
    cached_arrays,
    component_grid,
    component_predictions,
    halo_v2_phi,
    hmg_angular_q_from_x,
    model_arrays_cdm,
    model_arrays_mond_proxy,
    stvg_effective_grid,
    vertical_force_from_phi,
)
from run_comparisons import (
    A0_KMS2_PER_KPC,
    FIG_DIR,
    G,
    R_SUN,
    bulge_accel_components,
    bulge_potential,
    nu_mond,
    parse_tex_tables,
)


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
EXT = ROOT / "data" / "external"

MODEL_ORDER = [
    "Simple MOND",
    "Standard MOND",
    "RAR MOND",
    "STVG",
    "CDM NFW",
    "CDM Einasto",
    "McGaugh 2018 MOND",
    "HMG epsilon (This Work)",
]

STYLES = {
    "Simple MOND": ("#32cd32", "-.", 1.9, 0.70),
    "Standard MOND": ("#00bfff", "-.", 1.9, 0.70),
    "RAR MOND": ("#4169e1", "-.", 1.9, 0.70),
    "STVG": ("#9a32cd", ":", 2.0, 0.76),
    "CDM NFW": ("#ff8c00", "--", 2.1, 0.76),
    "CDM Einasto": ("#e41a1c", "--", 2.1, 0.76),
    "McGaugh 2018 MOND": ("0.25", "-", 1.7, 0.62),
    "HMG epsilon (This Work)": ("#238b45", "-", 2.5, 0.95),
}


def lopez_corredoira_2025_sigma_points():
    """Surface-density measurements quoted in Lopez-Corredoira (2025).

    The paper reports Newtonian dynamical surface densities at z=1.05 kpc.
    Sigma is converted to Kz through Kz = 2 pi G Sigma.  The R=R_sun value is
    from the Galactic-pole statement in the abstract/discussion; the outer
    values are the anticenter sequence quoted for R=10,13,16,19 kpc.
    """
    return [
        ("LC25_Rsun", R_SUN, 1.05, 39.0, 18.0),
        ("LC25_R10", 10.0, 1.05, 28.7, 9.6),
        ("LC25_R13", 13.0, 1.05, 23.0, 5.7),
        ("LC25_R16", 16.0, 1.05, 16.9, 5.8),
        ("LC25_R19", 19.0, 1.05, 11.4, 6.6),
    ]


def sigma_to_kz(sigma_msun_pc2):
    return 2.0 * math.pi * G * sigma_msun_pc2 * 1.0e6


def make_lc_eval_grid(points):
    rows = []
    for _, radius, z, *_ in points:
        for zz in (0.0, 0.85 * z, z, 1.15 * z):
            rows.append(
                {
                    "R_kpc": float(radius),
                    "z_kpc": float(zz),
                    "Phi_kms2": 0.0,
                    "sigma_Phi_kms2": 1.0,
                    "sigma_z_kpc": 0.0,
                }
            )
    return rows


def lc_kz_from_phi(phi, lc_grid):
    rv = np.array([r["R_kpc"] for r in lc_grid])
    zv = np.array([r["z_kpc"] for r in lc_grid])
    kz_all = vertical_force_from_phi(phi, rv, zv)
    out = []
    for i in range(0, len(lc_grid), 4):
        out.append(kz_all[i + 2])
    return np.asarray(out)


def build_components(rot_fit, vert_wang, lc_grid, r_line, vert_line):
    print("building/loading component grids")
    thin_g = component_grid("thin")
    thick_g = component_grid("thick")
    gas_g = component_grid("gas")
    bulge_g = component_grid("bulge")

    vert_fit = vert_wang + lc_grid

    print("loading component predictions")
    fit_cache_tag = f"r{len(rot_fit)}_z{len(vert_fit)}"
    thin = cached_arrays(f"fig3_thin_joint_fit_{fit_cache_tag}", lambda: component_predictions(rot_fit, vert_fit, thin_g))
    thick = cached_arrays(f"fig3_thick_joint_fit_{fit_cache_tag}", lambda: component_predictions(rot_fit, vert_fit, thick_g))
    gas = cached_arrays(f"fig3_gas_joint_fit_{fit_cache_tag}", lambda: component_predictions(rot_fit, vert_fit, gas_g))

    r_fit = np.array([r["R_kpc"] for r in rot_fit])
    rv_fit = np.array([r["R_kpc"] for r in vert_fit])
    zv_fit = np.array([r["z_kpc"] for r in vert_fit])
    bR, _ = bulge_accel_components(r_fit, np.zeros_like(r_fit))
    v2_b = np.maximum(r_fit * np.abs(bR), 0.0)
    ph_b = bulge_potential(np.sqrt(rv_fit * rv_fit + zv_fit * zv_fit)) - bulge_potential(rv_fit)
    gas_bulge = (GAS_SCALE * gas[0] + v2_b, GAS_SCALE * gas[1] + ph_b)

    line_cache_tag = f"r{len(r_line)}_z{len(vert_line)}"
    thin_line = cached_arrays(f"fig3_thin_line_lite_{line_cache_tag}", lambda: component_predictions(r_line, vert_line, thin_g))
    thick_line = cached_arrays(f"fig3_thick_line_lite_{line_cache_tag}", lambda: component_predictions(r_line, vert_line, thick_g))
    gas_line = cached_arrays(f"fig3_gas_line_lite_{line_cache_tag}", lambda: component_predictions(r_line, vert_line, gas_g))
    r_plot = np.array([r["R_kpc"] for r in r_line])
    rv_line = np.array([r["R_kpc"] for r in vert_line])
    zv_line = np.array([r["z_kpc"] for r in vert_line])
    bR_line, _ = bulge_accel_components(r_plot, np.zeros_like(r_plot))
    v2_b_line = np.maximum(r_plot * np.abs(bR_line), 0.0)
    ph_b_line = bulge_potential(np.sqrt(rv_line * rv_line + zv_line * zv_line)) - bulge_potential(rv_line)
    gas_bulge_line = (GAS_SCALE * gas_line[0] + v2_b_line, GAS_SCALE * gas_line[1] + ph_b_line)

    return {
        "grids": (thin_g, thick_g, gas_g, bulge_g),
        "fit": (thin, thick, gas_bulge),
        "line": (thin_line, thick_line, gas_bulge_line),
        "vert_fit": vert_fit,
    }


def hmg_epsilon_model(rot, vert, thin, thick, gas_bulge, eps_r, eps_z):
    v2_n = thin[0] + thick[0] + gas_bulge[0]
    ph_n = thin[1] + thick[1] + gas_bulge[1]
    rrot = np.array([r["R_kpc"] for r in rot])
    rv = np.array([r["R_kpc"] for r in vert])
    zv = np.array([r["z_kpc"] for r in vert])
    vn = np.sqrt(np.maximum(v2_n, 1e-12))
    vh = rrot / T0_KPC_PER_KMS
    x_r = np.sqrt(2.0) * vn / (np.maximum(eps_r, 1e-12) * vh)
    q_r = hmg_angular_q_from_x(x_r)
    extra_r = 2.0 * C_KMS / T0_KPC_PER_KMS * q_r
    g_n = np.maximum(v2_n / rrot, 1e-12)
    vc = np.sqrt(np.maximum((1.0 + extra_r / g_n) * v2_n, 0.0))

    vh_z = rv / T0_KPC_PER_KMS
    v2_vert = np.interp(rv, rrot, v2_n, left=v2_n[0], right=v2_n[-1])
    x_z = np.sqrt(2.0) * np.sqrt(np.maximum(v2_vert, 1e-12)) / (np.maximum(eps_z, 1e-12) * vh_z)
    q_z = hmg_angular_q_from_x(x_z)
    k_n = vertical_force_from_phi(ph_n, rv, zv)
    extra_z = 2.0 * C_KMS / T0_KPC_PER_KMS * q_z
    k_hmg = np.sqrt(k_n * k_n + extra_z * k_n)
    dphi = np.zeros_like(ph_n)
    for radius in sorted(set(rv)):
        idx = np.where(np.abs(rv - radius) < 1e-8)[0]
        order = idx[np.argsort(zv[idx])]
        z = zv[order]
        dk = (k_hmg - k_n)[order]
        cum = np.zeros_like(z)
        for i in range(1, len(z)):
            cum[i] = cum[i - 1] + 0.5 * (dk[i] + dk[i - 1]) * (z[i] - z[i - 1])
        dphi[order] = cum
    return vc, ph_n + dphi


def mcgaugh_fixed_model(rot, vert, thin, thick, gas_bulge):
    rrot = np.array([r["R_kpc"] for r in rot])
    v2_n = thin[0] + thick[0] + gas_bulge[0]
    ph_n = thin[1] + thick[1] + gas_bulge[1]
    mc = extend_mcgaugh2018_model_line(800.0)
    vc = np.interp(rrot, mc[:, 0], mc[:, 1], left=mc[0, 1], right=mc[-1, 1])
    factor = np.maximum(vc * vc / np.maximum(v2_n, 1e-12), 1e-6)
    rv = np.array([r["R_kpc"] for r in vert])
    fz = np.interp(rv, rrot, factor, left=factor[0], right=factor[-1])
    return vc, fz * ph_n


def chi2_parts(model, rot_fit, vert_wang, lc_grid, lc_points, vert_fit):
    vc, phi = model
    n_wang = len(vert_wang)
    vc_obs = np.array([r["vc_kms"] for r in rot_fit])
    sig_v = np.array([r["sigma_total_kms"] for r in rot_fit])
    chi_r = float(np.sum(((vc - vc_obs) / sig_v) ** 2))

    phi_w = phi[:n_wang]
    obs_phi = np.array([r["Phi_kms2"] for r in vert_wang])
    sig_phi = np.array([r["sigma_Phi_kms2"] for r in vert_wang])
    sig_z = np.array([r["sigma_z_kpc"] for r in vert_wang])
    rv = np.array([r["R_kpc"] for r in vert_wang])
    zv = np.array([r["z_kpc"] for r in vert_wang])
    kz_w = vertical_force_from_phi(phi_w, rv, zv)
    sig_eff = np.sqrt(sig_phi * sig_phi + (kz_w * sig_z) ** 2)
    chi_phi = float(np.sum(((phi_w - obs_phi) / sig_eff) ** 2))

    phi_lc = phi[n_wang:]
    kz_lc = lc_kz_from_phi(phi_lc, lc_grid)
    kz_obs = np.array([sigma_to_kz(p[3]) for p in lc_points])
    sig_kz = np.array([sigma_to_kz(p[4]) for p in lc_points])
    chi_lc = float(np.sum(((kz_lc - kz_obs) / sig_kz) ** 2))
    return chi_r, chi_phi, chi_lc


def fit_models(rot_fit, vert_wang, lc_grid, lc_points, comps):
    thin, thick, gas_bulge = comps["fit"]
    vert_fit = comps["vert_fit"]
    results = {}

    def score(name, model, k, params):
        chi_r, chi_phi, chi_lc = chi2_parts(model, rot_fit, vert_wang, lc_grid, lc_points, vert_fit)
        n = len(rot_fit) + len(vert_wang) + len(lc_points)
        results[name] = {
            "params": params,
            "model": model,
            "k": k,
            "chi_radial": chi_r,
            "chi_vertical_phi": chi_phi,
            "chi_vertical_lc_kz": chi_lc,
            "chi_vertical": chi_phi + chi_lc,
            "chi_total": chi_r + chi_phi + chi_lc,
            "chi2_nu": (chi_r + chi_phi + chi_lc) / max(n - k, 1),
            "n": n,
        }

    for name, kind in [("Simple MOND", "simple"), ("Standard MOND", "standard"), ("RAR MOND", "rar")]:
        def objective(x, kind=kind):
            model = model_arrays_mond_proxy(rot_fit, vert_fit, thin, thick, gas_bulge, kind, x[0], x[1])
            return sum(chi2_parts(model, rot_fit, vert_wang, lc_grid, lc_points, vert_fit))

        x0 = np.array([MOND_FIT_PARAMS[name]["thin"], MOND_FIT_PARAMS[name]["thick"]])
        res = minimize(objective, x0, method="Nelder-Mead", options={"maxiter": 400})
        x = np.clip(res.x, 0.2, 2.5)
        score(name, model_arrays_mond_proxy(rot_fit, vert_fit, thin, thick, gas_bulge, kind, x[0], x[1]), 2, f"thin={x[0]:.4g}; thick={x[1]:.4g}")

    stvg_theta = PAPER_TOTAL_PARAMS["STVG"]
    stvg_model = cached_arrays(
        "fig3_stvg_fixed_alpha_mu_fit",
        lambda: stvg_effective_grid(
            rot_fit,
            vert_fit,
            comps["grids"],
            (stvg_theta["thin"], stvg_theta["thick"], GAS_SCALE, 1.0),
            stvg_theta["alpha"],
            stvg_theta["mu"],
        ),
    )
    score("STVG", stvg_model, 2, f"alpha={stvg_theta['alpha']:.4g}; mu={stvg_theta['mu']:.4g} fixed")

    for name, model_name, theta0 in [
        ("CDM NFW", "nfw", PREFIT_CDM_BY_GAS[GAS_SCALE]["nfw"]),
        ("CDM Einasto", "einasto", PREFIT_CDM_BY_GAS[GAS_SCALE]["einasto"]),
    ]:
        halo = halo_v2_phi(rot_fit, vert_fit, model_name, theta0[2:])

        def cdm_fixed_halo_model(x):
            v2 = x[0] * thin[0] + x[1] * thick[0] + gas_bulge[0] + halo[0]
            phi = x[0] * thin[1] + x[1] * thick[1] + gas_bulge[1] + halo[1]
            return np.sqrt(np.maximum(v2, 0.0)), phi

        def objective(x):
            if np.any(np.asarray(x) <= 0):
                return 1e30
            return sum(chi2_parts(cdm_fixed_halo_model(x), rot_fit, vert_wang, lc_grid, lc_points, vert_fit))

        bounds = [(0.4, 1.8), (0.4, 2.5)]
        res = minimize(objective, theta0[:2], method="L-BFGS-B", bounds=bounds, options={"maxiter": 150})
        theta = np.r_[res.x, theta0[2:]]
        k = 4 if model_name == "nfw" else 5
        score(name, cdm_fixed_halo_model(res.x), k, "; ".join(f"{v:.4g}" for v in theta) + "; halo shape fixed")

    score("McGaugh 2018 MOND", mcgaugh_fixed_model(rot_fit, vert_fit, thin, thick, gas_bulge), 0, "fixed bibliographic radial curve")

    def hmg_objective(x):
        model = hmg_epsilon_model(rot_fit, vert_fit, thin, thick, gas_bulge, x[0], x[1])
        return sum(chi2_parts(model, rot_fit, vert_wang, lc_grid, lc_points, vert_fit))

    eps_grid = np.geomspace(math.sqrt(1.0 / 6.0), 1000.0, 42)
    best = min(((hmg_objective((er, ez)), er, ez) for er in eps_grid for ez in eps_grid), key=lambda item: item[0])
    bounds = [(math.sqrt(1.0 / 6.0), 1000.0), (math.sqrt(1.0 / 6.0), 1000.0)]
    res = minimize(hmg_objective, np.array([best[1], best[2]]), method="Nelder-Mead", options={"maxiter": 220})
    eps = np.clip(res.x, bounds[0][0], bounds[0][1])
    score("HMG epsilon (This Work)", hmg_epsilon_model(rot_fit, vert_fit, thin, thick, gas_bulge, eps[0], eps[1]), 2, f"epsilon_R={eps[0]:.4g}; epsilon_Z={eps[1]:.4g}")
    return results


def predict_line_models(results, r_line, vert_line, comps):
    thin, thick, gas_bulge = comps["line"]
    out = {}
    for name, info in results.items():
        if name in ("Simple MOND", "Standard MOND", "RAR MOND"):
            vals = dict(item.split("=") for item in info["params"].split("; "))
            kind = {"Simple MOND": "simple", "Standard MOND": "standard", "RAR MOND": "rar"}[name]
            out[name] = model_arrays_mond_proxy(r_line, vert_line, thin, thick, gas_bulge, kind, float(vals["thin"]), float(vals["thick"]))
        elif name == "STVG":
            p = PAPER_TOTAL_PARAMS["STVG"]
            out[name] = cached_arrays(
                "fig3_stvg_fixed_alpha_mu_line",
                lambda: stvg_effective_grid(r_line, vert_line, comps["grids"], (p["thin"], p["thick"], GAS_SCALE, 1.0), p["alpha"], p["mu"]),
            )
        elif name == "CDM NFW":
            theta = np.array([float(v) for v in info["params"].split("; ")[:4]])
            out[name] = model_arrays_cdm(r_line, vert_line, thin, thick, gas_bulge, "nfw", theta)
        elif name == "CDM Einasto":
            theta = np.array([float(v) for v in info["params"].split("; ")[:5]])
            out[name] = model_arrays_cdm(r_line, vert_line, thin, thick, gas_bulge, "einasto", theta)
        elif name == "McGaugh 2018 MOND":
            out[name] = mcgaugh_fixed_model(r_line, vert_line, thin, thick, gas_bulge)
        elif name == "HMG epsilon (This Work)":
            vals = dict(item.split("=") for item in info["params"].split("; "))
            out[name] = hmg_epsilon_model(r_line, vert_line, thin, thick, gas_bulge, float(vals["epsilon_R"]), float(vals["epsilon_Z"]))
    return out


def write_outputs(results, r_line, line_models, vert_line, lc_points):
    OUT.mkdir(exist_ok=True)
    with (OUT / "fig3_joint_fit_summary.csv").open("w", encoding="utf-8") as f:
        f.write("model,k,N,chi2_radial,chi2_vertical_phi,chi2_vertical_lc_kz,chi2_vertical,chi2_total,chi2_nu,params\n")
        for name in MODEL_ORDER:
            r = results[name]
            f.write(
                f"{name},{r['k']},{r['n']},{r['chi_radial']:.8g},{r['chi_vertical_phi']:.8g},"
                f"{r['chi_vertical_lc_kz']:.8g},{r['chi_vertical']:.8g},{r['chi_total']:.8g},"
                f"{r['chi2_nu']:.8g},{r['params']}\n"
            )
    with (OUT / "fig3_joint_radial_curves.csv").open("w", encoding="utf-8") as f:
        f.write("R_kpc," + ",".join(MODEL_ORDER) + "\n")
        for i, row in enumerate(r_line):
            f.write(f"{row['R_kpc']:.8g}," + ",".join(f"{line_models[n][0][i]:.8g}" for n in MODEL_ORDER) + "\n")
    with (OUT / "fig3_joint_vertical_curves.csv").open("w", encoding="utf-8") as f:
        f.write("R_kpc,z_kpc," + ",".join(MODEL_ORDER) + "\n")
        for i, row in enumerate(vert_line):
            f.write(f"{row['R_kpc']:.8g},{row['z_kpc']:.8g}," + ",".join(f"{line_models[n][1][i]:.8g}" for n in MODEL_ORDER) + "\n")
    with (OUT / "fig3_lopez_corredoira_2025_kz.csv").open("w", encoding="utf-8") as f:
        f.write("label,R_kpc,z_kpc,Sigma_Msun_pc2,sigma_Sigma_Msun_pc2,Kz_kms2_kpc,sigma_Kz_kms2_kpc\n")
        for label, r, z, sigma, dsigma in lc_points:
            f.write(f"{label},{r:.8g},{z:.8g},{sigma:.8g},{dsigma:.8g},{sigma_to_kz(sigma):.8g},{sigma_to_kz(dsigma):.8g}\n")


def plot_radial_observations(ax, rot_fit):
    r = np.array([x["R_kpc"] for x in rot_fit])
    v = np.array([x["vc_kms"] for x in rot_fit])
    s = np.array([x["sigma_total_kms"] for x in rot_fit])
    ax.errorbar(r, v, yerr=s, fmt=".", ms=3.2, color="black", ecolor="0.72", lw=0.55, alpha=0.72, label="Observed radial data")
    gaia = load_mcgaugh2019_gaia_adjusted()
    if gaia is not None:
        ax.errorbar(gaia[:, 0], gaia[:, 2], yerr=gaia[:, 3], fmt="s", ms=3.5, color="#1b9e77", ecolor="#1b9e77", alpha=0.75)
    portail = load_mcgaugh2019_portail_inner()
    if portail is not None:
        ax.plot(portail[:, 0], portail[:, 1], color="#7b3294", lw=1.5, alpha=0.75)
    for path, color in [(EXT / "mcgaugh2018_RCQ1.dat", "#4d4d4d"), (EXT / "mcgaugh2018_RCQ4.dat", "#737373")]:
        arr = load_two_column(path)
        if arr is not None:
            b = bin_terminal_velocities(arr)
            ax.errorbar(b[:, 0], b[:, 1], yerr=b[:, 2], fmt="o", ms=2.3, color=color, ecolor=color, alpha=0.45)


def plot_fig3(rot_fit, vert_wang, lc_points, r_line, vert_line, line_models, results):
    plt.rcParams.update({"font.size": 9.5, "axes.labelsize": 10.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.4})
    fig = plt.figure(figsize=(13.8, 12.0))
    gs = fig.add_gridspec(4, 5, height_ratios=[1.25, 1.25, 1.0, 1.0], hspace=0.34, wspace=0.24)
    ax = fig.add_subplot(gs[0:2, :])
    ax.set_xscale("function", functions=(np.log1p, np.expm1))
    ax.set_xlim(1.0, 800.0)
    ax.set_ylim(0.0, 300.0)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 400, 800])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100", "200", "400", "800"])
    ax.set_ylabel(r"$v_c$ [km s$^{-1}$]")
    ax.set_xlabel(r"$R$ [kpc]")
    plot_radial_observations(ax, rot_fit)
    r = np.array([x["R_kpc"] for x in r_line])
    for name in MODEL_ORDER:
        color, ls, lw, alpha = STYLES[name]
        label = rf"{name} ($\chi_\nu^2={results[name]['chi2_nu']:.2f}$)"
        ax.plot(r, line_models[name][0], color=color, linestyle=ls, lw=lw, alpha=alpha, label=label)
    ax.legend(ncol=4, loc="upper center", frameon=False)
    ax.grid(alpha=0.18)

    radii = sorted(set(v["R_kpc"] for v in vert_wang))
    rv_line = np.array([v["R_kpc"] for v in vert_line])
    zv_line = np.array([v["z_kpc"] for v in vert_line])
    for i, radius in enumerate(radii):
        row = 2 + i // 5
        col = i % 5
        axp = fig.add_subplot(gs[row, col])
        obs = [v for v in vert_wang if abs(v["R_kpc"] - radius) < 1e-6]
        zobs = np.array([v["z_kpc"] for v in obs])
        phiobs = np.array([v["Phi_kms2"] for v in obs])
        sig = np.array([v["sigma_Phi_kms2"] for v in obs])
        axp.errorbar(zobs, phiobs, yerr=sig, xerr=np.array([v["sigma_z_kpc"] for v in obs]), fmt="o", ms=2.7, color="black", ecolor="0.68", lw=0.6)
        idx = np.where(np.abs(rv_line - radius) < 1e-6)[0]
        order = idx[np.argsort(zv_line[idx])]
        for name in MODEL_ORDER:
            color, ls, lw, alpha = STYLES[name]
            axp.plot(zv_line[order], line_models[name][1][order], color=color, linestyle=ls, lw=1.15 if name != "HMG epsilon (This Work)" else 1.6, alpha=alpha)
        axp.set_title(rf"$R={radius:.2f}$", pad=2)
        axp.set_xlim(0, 1.12)
        axp.set_ylim(0, 1450)
        if col == 0:
            axp.set_ylabel(r"$\Phi_z$")
        if row == 3:
            axp.set_xlabel(r"$z$ [kpc]")
        axp.grid(alpha=0.14)

    axk = fig.add_subplot(gs[3, 4])
    rlc = np.array([p[1] for p in lc_points])
    kz = np.array([sigma_to_kz(p[3]) for p in lc_points])
    dkz = np.array([sigma_to_kz(p[4]) for p in lc_points])
    axk.errorbar(rlc, kz, yerr=dkz, fmt="D", ms=3.6, color="#54278f", ecolor="#9e9ac8", lw=0.75, label="LC25")
    lc_grid = make_lc_eval_grid(lc_points)
    lc_line = [{"R_kpc": float(R), "z_kpc": float(z), "Phi_kms2": 0.0, "sigma_Phi_kms2": 1.0, "sigma_z_kpc": 0.0} for R in np.linspace(8.0, 20.0, 80) for z in (0.0, 0.8925, 1.05, 1.2075)]
    axk.set_title(r"LC25 $z=1.05$", pad=2)
    axk.set_xlabel(r"$R$ [kpc]")
    axk.set_ylabel(r"$K_z$ [(km s$^{-1}$)$^2$ kpc$^{-1}$]")
    axk.set_xlim(7.5, 20.5)
    axk.set_ylim(0, max(kz + dkz) * 1.28)
    axk.grid(alpha=0.14)

    path = FIG_DIR / "fig3_joint_radial_vertical_hmg.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    rot_wang, vert_wang = parse_tex_tables()
    lc_points = lopez_corredoira_2025_sigma_points()
    lc_grid = make_lc_eval_grid(lc_points)
    radial_obs, radial_labels = collect_radial_fit_constraints(rot_wang)
    rot_fit = [
        {"R_kpc": float(r), "vc_kms": float(v), "sigma_total_kms": float(s), "sigma_obs_kms": float(s), "label": label}
        for (r, v, s), label in zip(radial_obs, radial_labels)
    ]
    r_dense = np.unique(np.r_[np.geomspace(1.0, 10.0, 90), np.geomspace(10.0, 800.0, 110)])
    r_line = [{"R_kpc": float(r), "vc_kms": 0.0, "sigma_total_kms": 1.0, "sigma_obs_kms": 1.0} for r in r_dense]
    vertical_radii = sorted(set(v["R_kpc"] for v in vert_wang))
    vert_line = [{"R_kpc": float(R), "z_kpc": float(z), "Phi_kms2": 0.0, "sigma_Phi_kms2": 1.0, "sigma_z_kpc": 0.0} for R in vertical_radii for z in np.linspace(0.0, 1.1, 32)]
    comps = build_components(rot_fit, vert_wang, lc_grid, r_line, vert_line)
    print("fitting joint radial+vertical models")
    results = fit_models(rot_fit, vert_wang, lc_grid, lc_points, comps)
    print("predicting figure curves")
    line_models = predict_line_models(results, r_line, vert_line, comps)
    write_outputs(results, r_line, line_models, vert_line, lc_points)
    path = plot_fig3(rot_fit, vert_wang, lc_points, r_line, vert_line, line_models, results)
    for name in MODEL_ORDER:
        r = results[name]
        print(f"{name}: chi2_r={r['chi_radial']:.3g}, chi2_z={r['chi_vertical']:.3g}, chi2_nu={r['chi2_nu']:.3g}, {r['params']}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar

from make_fig2_radial_extended import collect_radial_fit_constraints, extend_mcgaugh2018_model_line
from fit_hmg_sR_sZ import build_inputs as build_hmg_s_inputs, curves as hmg_s_curves
from reproduce_fig1_fit import GAS_SCALE, cached_arrays, component_grid, component_predictions, vertical_force_from_phi
from run_comparisons import A0_KMS2_PER_KPC, FIG_DIR, G, R_SUN, bulge_accel_components, bulge_potential, nu_mond, parse_tex_tables


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"

MODELS = [
    "Simple MOND",
    "Standard MOND",
    "RAR MOND",
    "STVG",
    "CDM NFW",
    "CDM Einasto",
    "McGaugh 2018 MOND",
    "HMG anis. s",
    "HMG anis. s>1",
]

STYLES = {
    "Simple MOND": ("#32cd32", "-.", 1.8, 0.68),
    "Standard MOND": ("#00bfff", "-.", 1.8, 0.68),
    "RAR MOND": ("#4169e1", "-.", 1.8, 0.68),
    "STVG": ("#9a32cd", ":", 2.0, 0.74),
    "CDM NFW": ("#ff8c00", "--", 2.0, 0.74),
    "CDM Einasto": ("#e41a1c", "--", 2.0, 0.74),
    "McGaugh 2018 MOND": ("#238b45", "-", 1.8, 0.62),
    "HMG anis. s": ("0.64", (0, (7, 2.5)), 3.0, 0.55),
    "HMG anis. s>1": ("0.42", (0, (1.4, 2.2)), 2.3, 0.50),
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


def fit_simple_mond_joint(rot, vert, r_line):
    bary = read_table(OUT / "fig2_hybrid_baryonic_vn.csv")
    v2_n = np.interp(r_line, bary["R_kpc"], bary["vN_kms"]) ** 2
    radial_obs, _ = collect_radial_fit_constraints(rot)
    r_obs, vc_obs, sig_v = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    rv = np.array([v["R_kpc"] for v in vert])
    zv = np.array([v["z_kpc"] for v in vert])
    phi_obs = np.array([v["Phi_kms2"] for v in vert])
    sig_phi = np.array([v["sigma_Phi_kms2"] for v in vert])
    sig_z = np.array([v["sigma_z_kpc"] for v in vert])
    _, phi_n = build_newtonian_phi(rot, vert)

    def curves(log_eta):
        eta = math.exp(log_eta)
        g_n = np.maximum(eta * v2_n / r_line, 1e-12)
        nu = nu_mond(g_n / A0_KMS2_PER_KPC, "simple")
        vc = np.sqrt(np.maximum(nu * eta * v2_n, 0.0))
        phi = np.interp(rv, r_line, nu, left=nu[0], right=nu[-1]) * eta * phi_n
        return eta, vc, phi

    def score(log_eta):
        _, vc, phi = curves(log_eta)
        vc_fit = np.interp(r_obs, r_line, vc)
        chi_r = float(np.sum(((vc_fit - vc_obs) / sig_v) ** 2))
        kz = vertical_force_from_phi(phi, rv, zv)
        sig_eff = np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)
        chi_z = float(np.sum(((phi - phi_obs) / sig_eff) ** 2))
        return chi_r + chi_z

    res = minimize_scalar(score, bounds=(math.log(0.1), math.log(3.0)), method="bounded")
    eta, vc, phi = curves(res.x)
    return eta, vc, phi


def chi2_summary(rot, vert, radial_curves, vertical_curves):
    radial_obs, _ = collect_radial_fit_constraints(rot)
    r_obs, vc_obs, sig_v = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    rv = np.array([v["R_kpc"] for v in vert])
    zv = np.array([v["z_kpc"] for v in vert])
    phi_obs = np.array([v["Phi_kms2"] for v in vert])
    sig_phi = np.array([v["sigma_Phi_kms2"] for v in vert])
    sig_z = np.array([v["sigma_z_kpc"] for v in vert])
    n = len(r_obs) + len(vert)
    k_map = {"Simple MOND": 1, "CDM NFW": 4, "CDM Einasto": 5, "McGaugh 2018 MOND": 0}
    rows = []
    for model in MODELS:
        rr, vv = radial_curves[model]
        vc = np.interp(r_obs, rr, vv, left=vv[0], right=vv[-1])
        chi_r = float(np.sum(((vc - vc_obs) / sig_v) ** 2))
        phi = vertical_curves[model]
        kz = vertical_force_from_phi(phi, rv, zv)
        sig_eff = np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)
        chi_phi = float(np.sum(((phi - phi_obs) / sig_eff) ** 2))
        k = k_map.get(model, 2)
        n_tot = n
        chi_lc = 0.0
        chi_z = chi_phi
        rows.append((model, k, n_tot, chi_r, chi_phi, chi_lc, chi_z, chi_r + chi_z, (chi_r + chi_z) / max(n_tot - k, 1)))
    return rows


def fit_parameter(kind):
    data = read_table(OUT / "fig2_hmg_radial_all_observed_fit_summary.csv")
    for row in data:
        if row["kind"] == kind:
            return float(row["best_parameter"])
    raise KeyError(kind)


def plot_radial_panel(ax, rot, radial_curves, chi):
    def as_float(values):
        out = []
        for value in values:
            text = str(value).strip()
            out.append(float(text) if text and text.lower() != "nan" else np.nan)
        return np.asarray(out, dtype=float)

    ax.set_xscale("function", functions=(np.log1p, np.expm1))
    ax.set_xlim(1.0, 850.0)
    ax.set_ylim(0.0, 300.0)
    ax.axvspan(650.0, 800.0, color="0.85", alpha=0.35, lw=0, zorder=0)
    ax.text(770.0, 70.0, "M31 / Local Group\nnot MW-only", ha="right", va="bottom", fontsize=8.3, color="0.25")

    obs_handles = []
    baryon_path = OUT / "fig2_hybrid_baryonic_vn.csv"
    if baryon_path.exists():
        bary = read_table(baryon_path)
        line, = ax.plot(bary["R_kpc"], bary["vN_kms"], color="#3182bd", lw=2.8, alpha=0.22, label=r"Observed baryonic mass ($v_N$)")
        obs_handles.append(line)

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
    obs_handles.append(band)
    obs_handles.append(ax.errorbar(r_obs, vc_obs, yerr=sig_total, fmt="o", ms=3.3, color="black", ecolor="black", lw=0.8, label="Wang et al. 2026 RC"))

    cat_path = OUT / "fig2_observational_catalog.csv"
    if cat_path.exists():
        cat = read_table(cat_path)
        group_style = [
            ("Feng2026", "dataset", "h", "#f781bf", "Feng et al. 2026 Cepheids"),
            ("McClureDickey2016", "dataset", "o", "#009e73", "McClure-Dickey 2016 Q1 H I binned"),
            ("McClureDickey2007", "dataset", "o", "#b54f12", "McClure-Dickey 2007 Q4 H I binned"),
            ("Eilers2019_McGaugh2019_adjusted", "dataset", "s", "#1b9e9a", "Eilers/McGaugh 2019 Gaia points"),
            ("Watkins2019", "dataset", "v", "#7b3fb2", r"Watkins et al. 2019 $M(<39.5\,{\rm kpc})$"),
            ("Deason2021", "dataset", "s", "black", r"Deason et al. 2021 $M(<100\,{\rm kpc})$"),
            ("Wang2020_Deason2012_", "dataset", "^", "#006d2c", "Deason et al. 2012 via Wang 2020"),
            ("Wang2020_", "dataset", "o", "#08306b", "Wang et al. 2020 compiled masses"),
            ("Bird2022_digitized_KG_Jeans", "dataset", "o", "#d8a72e", "Bird et al. 2022 KG Jeans"),
            ("Bird2022_digitized_KG_TME", "dataset", "o", "#d8a72e", "Bird et al. 2022 KG TME"),
            ("Bird2022_digitized_BHB_Jeans", "dataset", "s", "#2ca25f", "Bird et al. 2022 BHB Jeans"),
            ("Bird2022_digitized_BHB_TME", "dataset", "s", "#2ca25f", "Bird et al. 2022 BHB TME"),
        ]
        for key, column, marker, color, label in group_style:
            mask = np.array([(key in str(x)) for x in cat[column]])
            if key == "Wang2020_":
                mask &= np.array([("Deason2012" not in str(x)) for x in cat["dataset"]])
            if not np.any(mask):
                continue
            rr = as_float(cat["R_kpc"][mask])
            vv = as_float(cat["vc_kms"][mask])
            ss = as_float(cat["sigma_v_kms"][mask])
            finite = np.isfinite(rr) & np.isfinite(vv)
            if not np.any(finite):
                continue
            filled = "TME" in label or "compiled" in label or "Deason et al. 2012" in label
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
            )
            obs_handles.append(h)

    model_handles = []
    for model in MODELS:
        if model == "RAR MOND":
            continue
        color, ls, lw, alpha = STYLES[model]
        rr, vv = radial_curves[model]
        display_model = "McGaugh 2018 MOND [radial fixed]" if model == "McGaugh 2018 MOND" else model
        label = rf"{display_model} ($\chi_\nu^2={chi[model]:.2f}$)"
        line, = ax.plot(rr, vv, color=color, linestyle=ls, lw=lw, alpha=alpha, label=label)
        model_handles.append(line)

    ax.set_xlabel(r"$R$ [kpc]", labelpad=7)
    ax.set_ylabel(r"$v_c$ [km s$^{-1}$]")
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 400, 800])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100", "200", "400", "800"])
    ax.grid(True, which="major", color="0.88", lw=0.8)
    obs_leg = ax.legend(handles=obs_handles, loc="upper left", bbox_to_anchor=(-0.01, 1.37), ncol=3, frameon=False, title="Observed data", fontsize=9.0, title_fontsize=11.2, handlelength=1.35, handletextpad=0.35, columnspacing=0.82, labelspacing=0.18)
    ax.add_artist(obs_leg)
    ax.legend(handles=model_handles, loc="upper right", bbox_to_anchor=(1.00, 1.37), ncol=1, frameon=False, title="Fitted models", fontsize=9.0, title_fontsize=11.2, handlelength=2.15, handletextpad=0.38, labelspacing=0.18)


def main():
    rot, vert = parse_tex_tables()
    fig2 = read_table(OUT / "fig2_extended_radial_curves.csv")
    fig1v = read_table(OUT / "reproduced_fig1_vertical_curves.csv")
    r2 = fig2["R_kpc"]
    radial_curves = {
        "Simple MOND": (r2, fig2["Simple_MOND"]),
        "Standard MOND": (r2, fig2["Standard_MOND"]),
        "RAR MOND": (r2, fig2["RAR_MOND"]),
        "STVG": (r2, fig2["STVG"]),
        "CDM NFW": (r2, fig2["CDM_NFW"]),
        "CDM Einasto": (r2, fig2["CDM_Einasto"]),
        "HMG anis. s": (r2, fig2["HMG_anis_s"]),
    }
    s_ge1_curve = read_table(OUT / "fig2_hmg_s_ge1_radial_curve.csv")
    radial_curves["HMG anis. s>1"] = (s_ge1_curve["R_kpc"], s_ge1_curve["vc_HMG_s_ge1_kms"])
    mc = extend_mcgaugh2018_model_line(800.0)
    radial_curves["McGaugh 2018 MOND"] = (mc[:, 0], mc[:, 1])

    s_r = fit_parameter("s_R")
    s_r_ge1 = fit_parameter("s_R_ge_1")
    s_inputs = build_hmg_s_inputs()
    _rot_s, _vert_s, Rrot_s, Rv_s, zv_s, v2_n_s, v2_n_vert_s, phi_n_s, *_ = s_inputs
    _vc_s, phi_s, *_ = hmg_s_curves(Rrot_s, Rv_s, zv_s, v2_n_s, v2_n_vert_s, phi_n_s, s_r, 0.01)
    phi_obs_tmp = np.array([v["Phi_kms2"] for v in vert])
    sig_phi_tmp = np.array([v["sigma_Phi_kms2"] for v in vert])
    sig_z_tmp = np.array([v["sigma_z_kpc"] for v in vert])

    def vertical_chi_for_sz(log_sz):
        sz = math.exp(log_sz)
        _vc_tmp, phi_tmp, *_ = hmg_s_curves(Rrot_s, Rv_s, zv_s, v2_n_s, v2_n_vert_s, phi_n_s, s_r_ge1, sz)
        kz_tmp = vertical_force_from_phi(phi_tmp, Rv_s, zv_s)
        sig_eff_tmp = np.sqrt(sig_phi_tmp * sig_phi_tmp + (kz_tmp * sig_z_tmp) ** 2)
        return float(np.sum(((phi_tmp - phi_obs_tmp) / sig_eff_tmp) ** 2))

    sz_ge1_res = minimize_scalar(vertical_chi_for_sz, bounds=(math.log(1.0), math.log(300.0)), method="bounded", options={"xatol": 1e-5})
    s_z_ge1 = math.exp(sz_ge1_res.x)
    _vc_s_ge1, phi_s_ge1, *_ = hmg_s_curves(Rrot_s, Rv_s, zv_s, v2_n_s, v2_n_vert_s, phi_n_s, s_r_ge1, s_z_ge1)
    with (OUT / "fig3_hmg_s_ge1_vertical_summary.csv").open("w", encoding="utf-8") as f:
        f.write("s_R_ge1,s_Z_ge1,chi2_vertical\n")
        f.write(f"{s_r_ge1:.8g},{s_z_ge1:.8g},{sz_ge1_res.fun:.8g}\n")

    vertical_curves = {
        "Simple MOND": fig1v["Simple_MOND"],
        "Standard MOND": fig1v["Standard_MOND"],
        "RAR MOND": fig1v["RAR_MOND"],
        "STVG": fig1v["STVG"],
        "CDM NFW": fig1v["CDM_NFW"],
        "CDM Einasto": fig1v["CDM_Einasto"],
        "HMG anis. s": phi_s,
        "HMG anis. s>1": phi_s_ge1,
    }
    vertical_curves["McGaugh 2018 MOND"] = mcgaugh_vertical(rot, vert)
    simple_eta, simple_vc, simple_phi = fit_simple_mond_joint(rot, vert, r2)
    radial_curves["Simple MOND"] = (r2, simple_vc)
    vertical_curves["Simple MOND"] = simple_phi
    with (OUT / "fig3_simple_mond_joint_fit_summary.csv").open("w", encoding="utf-8") as f:
        f.write("eta_bar\n")
        f.write(f"{simple_eta:.8g}\n")

    rows = chi2_summary(rot, vert, radial_curves, vertical_curves)
    OUT.mkdir(exist_ok=True)
    with (OUT / "fig3_cached_joint_chi2_summary.csv").open("w", encoding="utf-8") as f:
        f.write("model,k,N,chi2_radial,chi2_vertical_wang_phi,chi2_vertical_lc25_kz,chi2_vertical,chi2_total,chi2_nu\n")
        for row in rows:
            f.write(",".join([row[0], str(row[1]), str(row[2])] + [f"{x:.8g}" for x in row[3:]]) + "\n")
    with (OUT / "fig3_lopez_corredoira_2025_kz.csv").open("w", encoding="utf-8") as f:
        f.write("label,R_kpc,z_kpc,Sigma_Msun_pc2,sigma_Sigma_Msun_pc2,Kz_kms2_kpc,sigma_Kz_kms2_kpc\n")
        for label, r, z, sigma, dsigma in lc25_points():
            f.write(f"{label},{r:.8g},{z:.8g},{sigma:.8g},{dsigma:.8g},{sigma_to_kz(sigma):.8g},{sigma_to_kz(dsigma):.8g}\n")

    chi = {r[0]: r[-1] for r in rows}
    plt.rcParams.update({"font.size": 12.0, "axes.labelsize": 13.0, "xtick.labelsize": 11.0, "ytick.labelsize": 11.0, "legend.fontsize": 9.0})
    fig = plt.figure(figsize=(12.8, 12.1))
    gs = fig.add_gridspec(
        3,
        1,
        height_ratios=[1.26, 0.16, 1.0],
        hspace=0.035,
        left=0.068,
        right=0.985,
        bottom=0.058,
        top=0.94,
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
        for model in MODELS:
            color, ls, lw, alpha = STYLES[model]
            zbase = np.r_[0.0, zv[order]]
            pbase = np.r_[0.0, vertical_curves[model][order]]
            zdense = np.linspace(0.0, 1.1, 100)
            pdense = PchipInterpolator(zbase, pbase, extrapolate=True)(zdense)
            axp.plot(zdense, pdense, color=color, linestyle=ls, lw=1.35 if not model.startswith("HMG") else 1.75, alpha=alpha)
        axp.set_title(rf"$R={radius:.2f}$", pad=2, fontsize=12.5)
        axp.set_xlim(0, 1.12)
        axp.set_ylim(0, 1500)
        if i % 3 == 0:
            axp.set_ylabel(r"$\Phi_z$")
        else:
            axp.tick_params(labelleft=False)
        if i // 3 == 2:
            axp.set_xlabel(r"$z$ [kpc]")
        else:
            axp.tick_params(labelbottom=False)
        axp.grid(alpha=0.14)

    path = FIG_DIR / "fig3_joint_radial_vertical_hmg.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")
    for row in rows:
        print(f"{row[0]}: chi2_r={row[3]:.3g}, chi2_phi={row[4]:.3g}, chi2_lc={row[5]:.3g}, chi2_nu={row[8]:.3g}")


if __name__ == "__main__":
    main()

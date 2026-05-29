import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from make_fig2_radial_extended import collect_radial_fit_constraints, extend_mcgaugh2018_model_line
from reproduce_fig1_fit import GAS_SCALE, cached_arrays, component_grid, component_predictions, vertical_force_from_phi
from run_comparisons import FIG_DIR, G, R_SUN, bulge_accel_components, bulge_potential, parse_tex_tables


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
    "HMG anisotropic",
]

STYLES = {
    "Simple MOND": ("#32cd32", "-.", 1.8, 0.68),
    "Standard MOND": ("#00bfff", "-.", 1.8, 0.68),
    "RAR MOND": ("#4169e1", "-.", 1.8, 0.68),
    "STVG": ("#9a32cd", ":", 2.0, 0.74),
    "CDM NFW": ("#ff8c00", "--", 2.0, 0.74),
    "CDM Einasto": ("#e41a1c", "--", 2.0, 0.74),
    "McGaugh 2018 MOND": ("0.25", "-", 1.7, 0.62),
    "HMG anisotropic": ("#238b45", "-", 2.45, 0.95),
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


def chi2_summary(rot, vert, radial_curves, vertical_curves):
    radial_obs, _ = collect_radial_fit_constraints(rot)
    r_obs, vc_obs, sig_v = radial_obs[:, 0], radial_obs[:, 1], radial_obs[:, 2]
    rv = np.array([v["R_kpc"] for v in vert])
    zv = np.array([v["z_kpc"] for v in vert])
    phi_obs = np.array([v["Phi_kms2"] for v in vert])
    sig_phi = np.array([v["sigma_Phi_kms2"] for v in vert])
    sig_z = np.array([v["sigma_z_kpc"] for v in vert])
    n = len(r_obs) + len(vert)
    k_map = {"CDM NFW": 4, "CDM Einasto": 5, "McGaugh 2018 MOND": 0}
    lc = lc25_points()
    lc_r = np.array([p[1] for p in lc])
    lc_k = np.array([sigma_to_kz(p[3]) for p in lc])
    lc_s = np.array([sigma_to_kz(p[4]) for p in lc])
    rows = []
    for model in MODELS:
        rr, vv = radial_curves[model]
        vc = np.interp(r_obs, rr, vv, left=vv[0], right=vv[-1])
        chi_r = float(np.sum(((vc - vc_obs) / sig_v) ** 2))
        phi = vertical_curves[model]
        kz = vertical_force_from_phi(phi, rv, zv)
        sig_eff = np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)
        chi_phi = float(np.sum(((phi - phi_obs) / sig_eff) ** 2))
        kz_model = vertical_force_from_phi(phi, rv, zv)
        kz_r = []
        kz_v = []
        for radius in sorted(set(rv)):
            idx = np.where(np.abs(rv - radius) < 1e-8)[0]
            order = idx[np.argsort(zv[idx])]
            kz_r.append(radius)
            kz_v.append(np.interp(1.05, zv[order], kz_model[order], left=kz_model[order][0], right=kz_model[order][-1]))
        kz_lc_model = np.interp(lc_r, np.array(kz_r), np.array(kz_v), left=kz_v[0], right=kz_v[-1])
        chi_lc = float(np.sum(((kz_lc_model - lc_k) / lc_s) ** 2))
        k = k_map.get(model, 2)
        n_tot = n + len(lc)
        chi_z = chi_phi + chi_lc
        rows.append((model, k, n_tot, chi_r, chi_phi, chi_lc, chi_z, chi_r + chi_z, (chi_r + chi_z) / max(n_tot - k, 1)))
    return rows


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
        "HMG anisotropic": (r2, fig2["HMG_anisotropic"]),
    }
    mc = extend_mcgaugh2018_model_line(800.0)
    radial_curves["McGaugh 2018 MOND"] = (mc[:, 0], mc[:, 1])

    vertical_curves = {
        "Simple MOND": fig1v["Simple_MOND"],
        "Standard MOND": fig1v["Standard_MOND"],
        "RAR MOND": fig1v["RAR_MOND"],
        "STVG": fig1v["STVG"],
        "CDM NFW": fig1v["CDM_NFW"],
        "CDM Einasto": fig1v["CDM_Einasto"],
        "HMG anisotropic": fig1v["HMG_anisotropic_This_Work"],
    }
    vertical_curves["McGaugh 2018 MOND"] = mcgaugh_vertical(rot, vert)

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
    plt.rcParams.update({"font.size": 9.5, "axes.labelsize": 10.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.0})
    fig = plt.figure(figsize=(13.8, 12.0))
    gs = fig.add_gridspec(4, 5, height_ratios=[1.25, 1.25, 1.0, 1.0], hspace=0.36, wspace=0.24)
    ax = fig.add_subplot(gs[0:2, :])
    ax.set_xscale("function", functions=(np.log1p, np.expm1))
    ax.set_xlim(1, 800)
    ax.set_ylim(0, 300)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 400, 800])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100", "200", "400", "800"])
    radial_obs, _ = collect_radial_fit_constraints(rot)
    ax.errorbar(radial_obs[:, 0], radial_obs[:, 1], yerr=radial_obs[:, 2], fmt=".", ms=3.2, color="black", ecolor="0.72", lw=0.55, alpha=0.72)
    for model in MODELS:
        color, ls, lw, alpha = STYLES[model]
        rr, vv = radial_curves[model]
        ax.plot(rr, vv, color=color, linestyle=ls, lw=lw, alpha=alpha, label=rf"{model} ($\chi_\nu^2={chi[model]:.2f}$)")
    ax.set_xlabel(r"$R$ [kpc]")
    ax.set_ylabel(r"$v_c$ [km s$^{-1}$]")
    ax.legend(ncol=4, loc="upper center", frameon=False)
    ax.grid(alpha=0.18)

    rv = fig1v["R_kpc"]
    zv = fig1v["z_kpc"]
    radii = sorted(set(rv))
    for i, radius in enumerate(radii):
        axp = fig.add_subplot(gs[2 + i // 5, i % 5])
        obs = [v for v in vert if abs(v["R_kpc"] - radius) < 1e-8]
        zobs = np.array([v["z_kpc"] for v in obs])
        phiobs = np.array([v["Phi_kms2"] for v in obs])
        sig = np.array([v["sigma_Phi_kms2"] for v in obs])
        axp.errorbar(zobs, phiobs, yerr=sig, xerr=np.array([v["sigma_z_kpc"] for v in obs]), fmt="o", ms=2.7, color="black", ecolor="0.68", lw=0.6)
        idx = np.where(np.abs(rv - radius) < 1e-8)[0]
        order = idx[np.argsort(zv[idx])]
        for model in MODELS:
            color, ls, lw, alpha = STYLES[model]
            axp.plot(zv[order], vertical_curves[model][order], color=color, linestyle=ls, lw=1.15 if model != "HMG anisotropic" else 1.55, alpha=alpha)
        near_lc = [p for p in lc25_points() if abs(p[1] - radius) < 0.35]
        for _, _, z, sigma, dsigma in near_lc:
            proxy = sigma_to_kz(sigma) * z
            dproxy = sigma_to_kz(dsigma) * z
            axp.errorbar([z], [proxy], yerr=[dproxy], fmt="D", ms=3.4, color="#54278f", ecolor="#9e9ac8", lw=0.75)
        axp.set_title(rf"$R={radius:.2f}$", pad=2)
        axp.set_xlim(0, 1.12)
        axp.set_ylim(0, 1500)
        if i % 5 == 0:
            axp.set_ylabel(r"$\Phi_z$")
        if i // 5 == 1:
            axp.set_xlabel(r"$z$ [kpc]")
        axp.grid(alpha=0.14)

    axlc = fig.add_subplot(gs[3, 4])
    pts = lc25_points()
    rlc = np.array([p[1] for p in pts])
    kz = np.array([sigma_to_kz(p[3]) for p in pts])
    dkz = np.array([sigma_to_kz(p[4]) for p in pts])
    axlc.errorbar(rlc, kz, yerr=dkz, fmt="D", ms=3.8, color="#54278f", ecolor="#9e9ac8", lw=0.75)
    axlc.set_title(r"LC25 $K_z(1.05)$", pad=2)
    axlc.set_xlabel(r"$R$ [kpc]")
    axlc.set_ylabel(r"$K_z$")
    axlc.set_xlim(7.5, 20.2)
    axlc.set_ylim(0, max(kz + dkz) * 1.25)
    axlc.grid(alpha=0.14)

    path = FIG_DIR / "fig3_joint_radial_vertical_hmg.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")
    for row in rows:
        print(f"{row[0]}: chi2_r={row[3]:.3g}, chi2_phi={row[4]:.3g}, chi2_lc={row[5]:.3g}, chi2_nu={row[8]:.3g}")


if __name__ == "__main__":
    main()

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar

from fit_hmg_sR_sZ import (
    build_inputs,
    epsilon_from_s,
    integrate_delta_force,
    vertical_force_from_phi,
    vertical_sigma_eff,
)
from reproduce_fig1_fit import hmg_angular_q_from_x
from run_comparisons import C_KMS, T0_KPC_PER_KMS


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG_DIR = ROOT / "figures"


def read_table(path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def fit_parameter(kind):
    data = read_table(OUT / "fig2_hmg_radial_all_observed_fit_summary.csv")
    for row in data:
        if row["kind"] == kind:
            return float(row["best_parameter"])
    raise KeyError(kind)


def radial_chi(model):
    data = read_table(OUT / "fig3_cached_joint_chi2_summary.csv")
    for row in data:
        if row["model"] == model:
            return float(row["chi2_radial"])
    raise KeyError(model)


def hmg_eq37_vertical(Rv, zv, v2_n_vert, phi_n, s_z):
    v_h = Rv / T0_KPC_PER_KMS
    v_n = np.sqrt(np.maximum(v2_n_vert, 1e-12))
    eps_z = epsilon_from_s(v2_n_vert, Rv, s_z)
    x_z = np.sqrt(2.0) * v_n / (eps_z * v_h)
    q_z = hmg_angular_q_from_x(x_z)
    k_z_n = vertical_force_from_phi(phi_n, Rv, zv)
    extra_z = 2.0 * C_KMS / T0_KPC_PER_KMS * q_z
    k_z_hmg = np.sqrt(k_z_n * k_z_n + extra_z * k_z_n)
    phi = phi_n + integrate_delta_force(k_z_hmg - k_z_n, Rv, zv)
    f_z = k_z_hmg / np.maximum(k_z_n, 1e-12)
    return phi, x_z, f_z


def hmg_eq27_vertical(Rv, zv, v2_n_vert, phi_n, s_z):
    r = np.sqrt(Rv * Rv + zv * zv)
    k_z_n = vertical_force_from_phi(phi_n, Rv, zv)
    g_r_n = np.maximum(v2_n_vert / np.maximum(Rv, 1e-9), 1e-12)
    g_n = np.sqrt(g_r_n * g_r_n + k_z_n * k_z_n)
    v2_space = np.maximum(r * g_n, 1e-12)
    v_h = r / T0_KPC_PER_KMS
    eps_z = epsilon_from_s(v2_space, r, s_z)
    x_z = np.sqrt(2.0 * v2_space) / (eps_z * v_h)
    q_z = hmg_angular_q_from_x(x_z)

    # Monjo (2023) Eq. 27 has a spatial anomaly c/(gamma_0 t), not the
    # 2c/(gamma_0 t) centripetal term entering the Eq. 37 circular-speed law.
    extra_space = C_KMS / T0_KPC_PER_KMS * q_z
    delta_k = extra_space * zv / np.maximum(r, 1e-12)
    phi = phi_n + integrate_delta_force(delta_k, Rv, zv)
    f_z = (k_z_n + delta_k) / np.maximum(k_z_n, 1e-12)
    return phi, x_z, f_z


def vertical_chi(phi, Rv, zv, phi_obs, sig_phi, sig_z):
    sig_eff = vertical_sigma_eff(phi, Rv, zv, sig_phi, sig_z)
    return float(np.sum(((phi - phi_obs) / sig_eff) ** 2))


def fit_vertical(label, branch, s_r, bounds, arrays):
    Rv, zv, v2_n_vert, phi_n, phi_obs, sig_phi, sig_z = arrays
    lo, hi = np.log(bounds[0]), np.log(bounds[1])

    def model(s_z):
        if branch == "spatial_projected":
            return hmg_eq27_vertical(Rv, zv, v2_n_vert, phi_n, s_z)
        if branch == "total_effective_vertical_proxy":
            return hmg_eq37_vertical(Rv, zv, v2_n_vert, phi_n, s_z)
        raise ValueError(branch)

    def objective(log_s_z):
        phi, _x_z, _f_z = model(float(np.exp(log_s_z)))
        return vertical_chi(phi, Rv, zv, phi_obs, sig_phi, sig_z)

    res = minimize_scalar(objective, bounds=(lo, hi), method="bounded", options={"xatol": 1e-7})
    s_z = float(np.exp(res.x))
    phi, x_z, f_z = model(s_z)
    chi_z = vertical_chi(phi, Rv, zv, phi_obs, sig_phi, sig_z)
    return {
        "case": label,
        "branch": branch,
        "s_R": s_r,
        "s_z": s_z,
        "chi2_vertical": chi_z,
        "median_xz": float(np.median(x_z)),
        "median_fz": float(np.median(f_z)),
        "min_fz": float(np.min(f_z)),
        "max_fz": float(np.max(f_z)),
    }


def main():
    _rot, vert, _Rrot, Rv, zv, _v2_n, v2_n_vert, phi_n, *_rest = build_inputs()
    phi_obs = np.array([r["Phi_kms2"] for r in vert])
    sig_phi = np.array([r["sigma_Phi_kms2"] for r in vert])
    sig_z = np.array([r["sigma_z_kpc"] for r in vert])
    arrays = (Rv, zv, v2_n_vert, phi_n, phi_obs, sig_phi, sig_z)

    cases = [
        ("free_sz", "HMG anis. s", fit_parameter("s_R"), (0.01, 300.0)),
        ("sR_sz_ge1", "HMG anis. s>1", fit_parameter("s_R_ge_1"), (1.0, 300.0)),
    ]
    branches = ["spatial_projected", "total_effective_vertical_proxy"]
    rows = []
    for case, radial_model, s_r, bounds in cases:
        chi_r = radial_chi(radial_model)
        for branch in branches:
            row = fit_vertical(case, branch, s_r, bounds, arrays)
            row["chi2_radial"] = chi_r
            row["chi2_total_N206"] = chi_r + row["chi2_vertical"]
            row["chi2_nu_N206_k2"] = (chi_r + row["chi2_vertical"]) / (206 - 2)
            rows.append(row)

    path = OUT / "hmg_vertical_spatial_total_comparison.csv"
    with path.open("w", encoding="utf-8") as f:
        names = [
            "case",
            "branch",
            "s_R",
            "s_z",
            "chi2_radial",
            "chi2_vertical",
            "chi2_total_N206",
            "chi2_nu_N206_k2",
            "median_xz",
            "median_fz",
            "min_fz",
            "max_fz",
        ]
        f.write(",".join(names) + "\n")
        for row in rows:
            f.write(",".join(str(row[name]) if isinstance(row[name], str) else f"{row[name]:.8g}" for name in names) + "\n")
    print(f"wrote {path}")
    for row in rows:
        print(
            f"{row['case']} {row['branch']}: sz={row['s_z']:.6g}, "
            f"chiZ={row['chi2_vertical']:.3f}, chi2_nu={row['chi2_nu_N206_k2']:.3f}, "
            f"median_fz={row['median_fz']:.3f}"
        )

    plot_diagnostic(rows, arrays, vert)


def curve_for_row(row, arrays):
    Rv, zv, v2_n_vert, phi_n, _phi_obs, _sig_phi, _sig_z = arrays
    if row["branch"] == "spatial_projected":
        phi, _x_z, _f_z = hmg_eq27_vertical(Rv, zv, v2_n_vert, phi_n, row["s_z"])
    elif row["branch"] == "total_effective_vertical_proxy":
        phi, _x_z, _f_z = hmg_eq37_vertical(Rv, zv, v2_n_vert, phi_n, row["s_z"])
    else:
        raise ValueError(row["branch"])
    return phi


def plot_diagnostic(rows, arrays, vert):
    Rv, zv, _v2_n_vert, phi_n, phi_obs, sig_phi, sig_z = arrays
    free_rows = [r for r in rows if r["case"] == "free_sz"]
    phi_by_branch = {r["branch"]: curve_for_row(r, arrays) for r in free_rows}
    radii = sorted(set(float(r["R_kpc"]) for r in vert))[:9]
    fig, axes = plt.subplots(3, 3, figsize=(11.0, 7.8), sharex=True, sharey=True)
    for ax, radius in zip(axes.flat, radii):
        idx = np.where(np.abs(Rv - radius) < 1e-6)[0]
        order = idx[np.argsort(zv[idx])]
        z = zv[order]
        ax.errorbar(
            z,
            phi_obs[order],
            xerr=sig_z[order],
            yerr=sig_phi[order],
            fmt="o",
            ms=3.2,
            color="black",
            ecolor="black",
            elinewidth=0.8,
            capsize=2.5,
        )
        zd = np.linspace(0.0, 1.1, 140)
        zbase = np.r_[0.0, z]
        for branch, color, ls, label in [
            ("spatial_projected", "#2b8cbe", "-", "Spatial acceleration"),
            ("total_effective_vertical_proxy", "#636363", "--", "Total-effective proxy"),
        ]:
            pbase = np.r_[0.0, phi_by_branch[branch][order]]
            pd = PchipInterpolator(zbase, pbase, extrapolate=True)(zd)
            ax.plot(zd, pd, color=color, linestyle=ls, lw=1.8, alpha=0.85, label=label)
        pnewt = np.r_[0.0, phi_n[order]]
        ax.plot(zd, PchipInterpolator(zbase, pnewt, extrapolate=True)(zd), color="#bdbdbd", lw=1.1, alpha=0.8, label="Newtonian")
        ax.set_title(rf"$R={radius:.2f}$", fontsize=10.5, pad=2)
        ax.set_xlim(0, 1.12)
        ax.set_ylim(0, 1500)
        ax.grid(alpha=0.16)
    axes[1, 0].set_ylabel(r"$\Phi_z\ [({\rm km\,s^{-1}})^2]$")
    for ax in axes[-1, :]:
        ax.set_xlabel(r"$z\ [{\rm kpc}]$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=10.5)
    fig.suptitle("HMG vertical branches: Monjo 2023 Eq. 27 vs Eq. 37", y=0.995, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / "hmg_vertical_spatial_total_comparison.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()


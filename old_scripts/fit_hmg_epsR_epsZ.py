import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import fit_hmg_sR_sZ as base
from reproduce_fig1_fit import hmg_angular_q_from_x
from run_comparisons import C_KMS, T0_KPC_PER_KMS


OUT = Path(__file__).resolve().parent / "outputs"


def build_curves():
    inputs = base.build_inputs()
    _rot, _vert, Rrot, Rv, zv, v2_n, v2_n_vert, phi_n, vc_obs, sig_v, phi_obs, sig_phi, sig_z = inputs
    v_n = np.sqrt(np.maximum(v2_n, 1e-12))
    v_h = Rrot / T0_KPC_PER_KMS
    g_n = np.maximum(v2_n / Rrot, 1e-12)
    v_n_z = np.sqrt(np.maximum(v2_n_vert, 1e-12))
    v_h_z = Rv / T0_KPC_PER_KMS

    k_z_n = np.zeros_like(phi_n)
    for radius in sorted(set(Rv)):
        idx = np.where(np.abs(Rv - radius) < 1e-8)[0]
        order = idx[np.argsort(zv[idx])]
        z = zv[order]
        phi = phi_n[order]
        if len(z) < 2:
            k_z_n[order] = np.maximum(phi / np.maximum(z, 1e-6), 1e-12)
            continue
        if len(z) and z[0] <= 1e-12:
            z0 = z
            phi0 = phi
        else:
            z0 = np.r_[0.0, z]
            phi0 = np.r_[0.0, phi]
        k0 = np.gradient(phi0, z0, edge_order=1)
        k_z_n[order] = np.maximum(k0 if len(z) and z[0] <= 1e-12 else k0[1:], 1e-12)

    def integrate_delta_k(delta_k):
        out = np.zeros_like(delta_k)
        for radius in sorted(set(Rv)):
            idx = np.where(np.abs(Rv - radius) < 1e-8)[0]
            order = idx[np.argsort(zv[idx])]
            z = zv[order]
            dk = delta_k[order]
            if len(z) and z[0] <= 1e-12:
                z0 = z
                dk0 = dk
            else:
                z0 = np.r_[0.0, z]
                dk0 = np.r_[dk[0], dk]
            cumulative = np.zeros_like(z0)
            for i in range(1, len(z0)):
                cumulative[i] = cumulative[i - 1] + 0.5 * (dk0[i] + dk0[i - 1]) * (z0[i] - z0[i - 1])
            out[order] = cumulative if len(z) and z[0] <= 1e-12 else cumulative[1:]
        return out

    def curves(eps_r, eps_z):
        x_r = np.sqrt(2.0) * v_n / (eps_r * v_h)
        q_r = hmg_angular_q_from_x(x_r)
        extra_r = 2.0 * C_KMS / T0_KPC_PER_KMS * q_r
        f_r = np.sqrt(1.0 + extra_r / g_n)
        vc = np.sqrt(np.maximum(f_r * v2_n, 0.0))

        x_z = np.sqrt(2.0) * v_n_z / (eps_z * v_h_z)
        q_z = hmg_angular_q_from_x(x_z)
        extra_z = 2.0 * C_KMS / T0_KPC_PER_KMS * q_z
        f_z = np.sqrt(1.0 + extra_z / k_z_n)
        phi = phi_n + integrate_delta_k((f_z - 1.0) * k_z_n)
        return vc, phi, x_r, x_z, f_z

    def score(eps_r, eps_z):
        vc, phi, *_ = curves(eps_r, eps_z)
        return base.score(vc, phi, Rv, zv, vc_obs, sig_v, phi_obs, sig_phi, sig_z)

    return curves, score


def fit_case(label, bounds_r, bounds_z):
    curves, score = build_curves()

    def objective(theta):
        eps_r, eps_z = np.exp(theta)
        if not (bounds_r[0] <= eps_r <= bounds_r[1] and bounds_z[0] <= eps_z <= bounds_z[1]):
            return 1e40
        return score(eps_r, eps_z)[2]

    starts = []
    for eps_r in [1.0, 10.0, 50.0, 100.0, 300.0, 1000.0, 5000.0]:
        for eps_z in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]:
            starts.append((eps_r, eps_z))

    best = None
    for eps_r0, eps_z0 in starts:
        eps_r0 = min(max(eps_r0, bounds_r[0] * 1.001), bounds_r[1] / 1.001)
        eps_z0 = min(max(eps_z0, bounds_z[0] * 1.001), bounds_z[1] / 1.001)
        res = minimize(
            objective,
            np.log([eps_r0, eps_z0]),
            method="Nelder-Mead",
            options={"maxiter": 900, "xatol": 1e-8, "fatol": 1e-5},
        )
        if best is None or res.fun < best.fun:
            best = res

    eps_r, eps_z = np.exp(best.x)
    chi_r, chi_z, chi_t = score(eps_r, eps_z)
    _vc, _phi, x_r, x_z, f_z = curves(eps_r, eps_z)
    return {
        "case": label,
        "epsilon_H_R": eps_r,
        "epsilon_H_Z": eps_z,
        "chi2_radial": chi_r,
        "chi2_vertical": chi_z,
        "chi2_total": chi_t,
        "chi2_nu": chi_t / 76.0,
        "median_xR": float(np.median(x_r)),
        "median_xZ": float(np.median(x_z)),
        "median_fZ": float(np.median(f_z)),
    }


def main():
    rows = [
        fit_case("wide", (0.01, 1e5), (0.01, 1e5)),
        fit_case("epsilon_Z_lt_1", (0.01, 1e5), (0.01, 1.0)),
        fit_case("epsilon_Z_ge_1", (0.01, 1e5), (1.0, 1e5)),
        fit_case("moderate", (0.1, 1e3), (0.1, 1e3)),
    ]

    OUT.mkdir(exist_ok=True)
    path = OUT / "hmg_epsR_epsZ_fit_summary.csv"
    with path.open("w", encoding="utf-8") as f:
        f.write("case,epsilon_H_R,epsilon_H_Z,chi2_radial,chi2_vertical,chi2_total,chi2_nu,median_xR,median_xZ,median_fZ\n")
        for row in rows:
            f.write(
                f"{row['case']},{row['epsilon_H_R']:.10g},{row['epsilon_H_Z']:.10g},"
                f"{row['chi2_radial']:.10g},{row['chi2_vertical']:.10g},"
                f"{row['chi2_total']:.10g},{row['chi2_nu']:.10g},"
                f"{row['median_xR']:.10g},{row['median_xZ']:.10g},{row['median_fZ']:.10g}\n"
            )
            print(
                f"{row['case']}: epsR={row['epsilon_H_R']:.6g} epsZ={row['epsilon_H_Z']:.6g} "
                f"chi2_nu={row['chi2_nu']:.4f} "
                f"chi2=({row['chi2_radial']:.2f}+{row['chi2_vertical']:.2f})"
            )
    print(path)


if __name__ == "__main__":
    main()

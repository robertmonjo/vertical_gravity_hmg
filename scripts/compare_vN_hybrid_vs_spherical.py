"""
Compare HMG vertical chi2_nu between:
  A) Hybrid:          v2_space = r * |g_N(R,z)|  (current code)
  B) Pure spherical:  v2_sph   = interp(v_N^2, R_rot -> r=sqrt(R^2+z^2))

Single free parameter s (common for radial and vertical), using the
McGaugh/Imig baryonic realization from build_inputs().
"""

import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from compare_hmg_vertical_eq27_eq37 import (
    hmg_eq27_vertical,
    vertical_chi,
)
from fit_hmg_sR_sZ import (
    build_inputs,
    epsilon_from_s,
    integrate_delta_force,
    vertical_force_from_phi,
    vertical_sigma_eff,
)
from reproduce_fig1_fit import hmg_angular_q_from_x
from run_comparisons import C_KMS, T0_KPC_PER_KMS
from build_fig2_consolidated_baryonic_models import hmg_radial

ROOT = Path(__file__).resolve().parents[1]
OUT  = ROOT / "outputs"

N_ROT  = 152
N_VERT = 44
N_TOTAL = N_ROT + N_VERT  # 196
N_PARAMS = 1


def hmg_eq27_spherical_vN(Rv, zv, v2_n_vert_Rz0, phi_n, s, Rrot, v2_n_rot):
    """
    Same as hmg_eq27_vertical but uses v_N(r) from the rotation curve
    interpolated at the spherical radius r = sqrt(R^2+z^2).
    """
    r = np.sqrt(Rv * Rv + zv * zv)
    # Interpolate rotation curve at spherical radius r
    v2_n_sph = np.interp(r, Rrot, v2_n_rot)

    k_z_n = vertical_force_from_phi(phi_n, Rv, zv)
    v_h   = r / T0_KPC_PER_KMS
    eps   = epsilon_from_s(v2_n_sph, r, s)
    x_z   = np.sqrt(2.0 * v2_n_sph) / (eps * v_h)
    q_z   = hmg_angular_q_from_x(x_z)

    extra_space = C_KMS / T0_KPC_PER_KMS * q_z
    delta_k     = extra_space * zv / np.maximum(r, 1e-12)
    phi         = phi_n + integrate_delta_force(delta_k, Rv, zv)
    f_z         = (k_z_n + delta_k) / np.maximum(k_z_n, 1e-12)
    return phi, x_z, f_z


def fit_common_s(label, vertical_fn, Rrot, v2_n_rot, Rv, zv,
                 v2_n_vert, phi_n, phi_obs, sig_phi, sig_z,
                 vc_obs, sig_v, s_bounds=(1.0, 10.0)):

    def chi2_total(s):
        # Radial branch
        vc_hmg = hmg_radial(v2_n_rot, Rrot, s)
        chi2_r = float(np.sum(((vc_hmg - vc_obs) / sig_v) ** 2))
        # Vertical branch
        phi_hmg, _, _ = vertical_fn(Rv, zv, v2_n_vert, phi_n, s)
        chi2_v = vertical_chi(phi_hmg, Rv, zv, phi_obs, sig_phi, sig_z)
        return chi2_r + chi2_v

    lo, hi = math.log(s_bounds[0]), math.log(s_bounds[1])
    res = minimize_scalar(lambda ls: chi2_total(math.exp(ls)),
                          bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-7})
    s_best = math.exp(res.x)
    c2 = res.fun
    nu = (N_TOTAL - N_PARAMS)
    print(f"\n{label}")
    print(f"  s_best       = {s_best:.4f}")
    print(f"  chi2_total   = {c2:.2f}")
    print(f"  chi2_nu      = {c2/nu:.4f}  (N={N_TOTAL}, k={N_PARAMS})")
    return s_best, c2, c2 / nu


def main():
    (rot, vert, Rrot, Rv, zv,
     v2_n_rot, v2_n_vert,
     phi_n, vc_obs, sig_v,
     phi_obs, sig_phi, sig_z) = build_inputs()

    print(f"Vertical data points: {len(Rv)}")
    r_sph = np.sqrt(Rv**2 + zv**2)
    print(f"z/R range: {(zv/Rv).min():.3f} – {(zv/Rv).max():.3f}")
    print(f"r/R range: {(r_sph/Rv).min():.4f} – {(r_sph/Rv).max():.4f}")

    # --- A: Hybrid (current code) ---
    def hybrid_fn(Rv, zv, v2_n_vert, phi_n, s):
        return hmg_eq27_vertical(Rv, zv, v2_n_vert, phi_n, s)

    sA, c2A, nuA = fit_common_s(
        "A) Hybrid: v2_space = r*|g_N(R,z)|",
        hybrid_fn, Rrot, v2_n_rot, Rv, zv,
        v2_n_vert, phi_n, phi_obs, sig_phi, sig_z,
        vc_obs, sig_v)

    # --- B: Pure spherical v_N(r) ---
    def spherical_fn(Rv, zv, v2_n_vert, phi_n, s):
        return hmg_eq27_spherical_vN(
            Rv, zv, v2_n_vert, phi_n, s, Rrot, v2_n_rot)

    sB, c2B, nuB = fit_common_s(
        "B) Pure spherical: v_N(r=sqrt(R2+z2))",
        spherical_fn, Rrot, v2_n_rot, Rv, zv,
        v2_n_vert, phi_n, phi_obs, sig_phi, sig_z,
        vc_obs, sig_v)

    print(f"\n--- Delta ---")
    print(f"  Delta(chi2_nu) = {nuB - nuA:+.4f}  ({(nuB/nuA - 1)*100:+.2f}%)")
    print(f"  Delta(s)       = {sB - sA:+.4f}")

    # Save
    out = OUT / "compare_vN_hybrid_vs_spherical.csv"
    with open(out, "w") as f:
        f.write("variant,s,chi2_total,chi2_nu\n")
        f.write(f"hybrid,{sA:.6f},{c2A:.4f},{nuA:.6f}\n")
        f.write(f"spherical_vN,{sB:.6f},{c2B:.4f},{nuB:.6f}\n")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()

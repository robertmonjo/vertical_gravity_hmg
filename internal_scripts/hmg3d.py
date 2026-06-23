"""HMG vertical force using the full 2D Newtonian potential at (R, z).

This module provides drop-in replacements for ``hmg_eq27_vertical`` and
``predict_hmg_common_s`` that compute the local gravitational field at each
observation point (R, z) by interpolating the gradient of the 2D Poisson
solution, instead of approximating g_r ≈ v_c²(R)/R from the midplane.

The midplane approximation can be off by 20–40 % at |z| ~ 2 kpc in the
inner disc (R < 6 kpc) because g_r(R, z) ≠ g_r(R, 0) off the plane.

Usage
-----
    from vgrav.hmg3d import predict_hmg_common_s_3D

    vc, phi, s_fit = predict_hmg_common_s_3D(
        r_grid, v2_n_radial, phi_n_1d,
        rv_obs, zv_obs, rr, vv, ss, phi_obs, sig_phi, sig_z,
        cyl_grid, phi_n_2d,
    )
"""
from __future__ import annotations

import math

import numpy as np

from vgrav._constants import C_KMS, T0_KPC_PER_KMS
from vgrav.models import (
    epsilon_from_s,
    hmg_angular_q_from_x,
    hmg_radial,
    integrate_delta_force,
)


def hmg_eq27_vertical_3D(
    rv: np.ndarray,
    zv: np.ndarray,
    phi_n_1d: np.ndarray,
    cyl_grid,
    phi_n_2d: np.ndarray,
    s: float,
) -> np.ndarray:
    """HMG vertical potential using the full local Newtonian field at (R, z).

    Parameters
    ----------
    rv, zv    : observation coordinates [kpc]
    phi_n_1d  : Φ_N(R,z)−Φ_N(R,0) at obs points [(km/s)²]; used as base for output
    cyl_grid  : CylGrid from ``solver.make_grid``
    phi_n_2d  : 2-D Newtonian potential on cyl_grid [(km/s)²]
    s         : HMG neighbourhood scale

    Returns
    -------
    phi_hmg : HMG Φ(R,z)−Φ(R,0) [(km/s)²]
    """
    from vgrav.solver import gradients, interp2

    rv = np.asarray(rv, dtype=float)
    zv = np.asarray(zv, dtype=float)
    r = np.sqrt(rv * rv + zv * zv)

    # Compute actual local Newtonian field at each observation point (R, z).
    # This replaces g_r ≈ v_c²/R (midplane) with ∂φ_N/∂R(R, z) from the
    # 2-D Poisson solution, and uses ∂φ_N/∂z(R, z) for the vertical component.
    dphi_dR, dphi_dz = gradients(cyl_grid, phi_n_2d)
    g_r_n = np.maximum(np.abs(interp2(cyl_grid, dphi_dR, rv, zv)), 1e-12)
    k_z_n = np.abs(interp2(cyl_grid, dphi_dz, rv, zv))

    g_n = np.sqrt(g_r_n * g_r_n + k_z_n * k_z_n)
    v2_space = np.maximum(r * g_n, 1e-12)
    v_h = r / T0_KPC_PER_KMS
    eps_z = epsilon_from_s(v2_space, r, s)
    x_z = np.sqrt(2.0 * v2_space) / (eps_z * v_h)
    q_z = hmg_angular_q_from_x(x_z)
    extra_space = C_KMS / T0_KPC_PER_KMS * q_z
    delta_k = extra_space * zv / np.maximum(r, 1e-12)
    return phi_n_1d + integrate_delta_force(delta_k, rv, zv)


def predict_hmg_common_s_3D(
    r_grid: np.ndarray,
    v2_n_radial: np.ndarray,
    phi_n_1d: np.ndarray,
    rv_obs: np.ndarray,
    zv_obs: np.ndarray,
    rr: np.ndarray,
    vv: np.ndarray,
    ss: np.ndarray,
    phi_obs: np.ndarray,
    sig_phi: np.ndarray,
    sig_z: np.ndarray,
    cyl_grid,
    phi_n_2d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit HMG with a single common s using the full 3D Newtonian field.

    Identical to ``predict_hmg_common_s`` except that the vertical part
    (Eq. 27) uses the actual gradient ∂φ_N/∂R(R,z) from the 2-D Poisson
    solution instead of the midplane approximation g_r = v²_N(R)/R.

    Note: ``v2_n_vert`` is NOT a parameter here — it is computed internally
    from ``phi_n_2d`` at each (R, z) observation point.

    Parameters
    ----------
    r_grid       : radii for vc evaluation [kpc]
    v2_n_radial  : Newtonian v²_N on r_grid [(km/s)²] — for the radial score
    phi_n_1d     : Φ_N(R,z)−Φ_N(R,0) at obs points [(km/s)²]
    rv_obs, zv_obs : obs (R, z) [kpc]
    rr, vv, ss   : radial fit arrays (radii, velocities, uncertainties)
    phi_obs, sig_phi, sig_z : vertical fit arrays
    cyl_grid     : CylGrid from ``solver.make_grid``
    phi_n_2d     : 2-D Newtonian potential on cyl_grid [(km/s)²]

    Returns
    -------
    vc    : [km/s] on r_grid
    phi   : [(km/s)²] at obs points
    s_fit : fitted neighbourhood scale
    """
    from vgrav.chi2 import vertical_force_from_phi
    from scipy.optimize import minimize_scalar

    def score(log_s: float) -> float:
        s = math.exp(float(log_s))
        vc_line = hmg_radial(v2_n_radial, r_grid, s)
        phi = hmg_eq27_vertical_3D(rv_obs, zv_obs, phi_n_1d, cyl_grid, phi_n_2d, s)
        vc_at = np.interp(rr, r_grid, vc_line)
        kz = vertical_force_from_phi(phi, rv_obs, zv_obs)
        sig_eff = np.sqrt(sig_phi ** 2 + (kz * sig_z) ** 2)
        chi_r = float(np.sum(((vc_at - vv) / ss) ** 2))
        chi_z = float(np.sum(((phi - phi_obs) / sig_eff) ** 2))
        return chi_r + chi_z

    res = minimize_scalar(
        score,
        bounds=(0.0, math.log(300.0)),
        method="bounded",
        options={"xatol": 1e-9, "maxiter": 500},
    )
    s_fit = math.exp(float(res.x))
    vc_out = hmg_radial(v2_n_radial, r_grid, s_fit)
    phi_out = hmg_eq27_vertical_3D(rv_obs, zv_obs, phi_n_1d, cyl_grid, phi_n_2d, s_fit)
    return vc_out, phi_out, s_fit

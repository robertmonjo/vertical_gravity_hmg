"""Shared utilities for the 4 reproducibility scripts.

Provides:
  - load_observations()        -> (rr,vv,ss), (rv,zv,phi_obs,sig_phi,sig_z)
  - make_radial_grid()         -> ~420-point R array (log-regular + obs merged)
  - make_vertical_grid()       -> 44-row (R,z) array (obs points, sorted)
  - chi2_radial(vc, r, ...)    -> scalar
  - chi2_vertical(phi, rv, zv) -> scalar
  - chi2_nu(chi2_total, k)     -> scalar
  - write_radial_csv(...)
  - write_vertical_csv(...)

N_PRIMARY = N_OBS_RAD + 44  (set on first call to load_observations)
"""

from __future__ import annotations
import csv, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from make_fig2_radial_extended import collect_radial_fit_constraints
from reproduce_fig1_fit import vertical_force_from_phi
from run_comparisons import parse_tex_tables

N_OBS_VERT = 44
N_OBS_RAD: int = 0
N_PRIMARY: int = 0

_OBS_CACHE: tuple | None = None


def load_observations() -> tuple:
    """Return ((rr,vv,ss), (rv,zv,phi_obs,sig_phi,sig_z)).

    rr, vv, ss : radial R_kpc, vc_kms, sigma_kms  (N_OBS_RAD points)
    rv, zv     : vertical R_kpc, z_kpc             (44 points)
    """
    global _OBS_CACHE, N_OBS_RAD, N_PRIMARY
    if _OBS_CACHE is not None:
        return _OBS_CACHE

    rot, vert = parse_tex_tables()
    radial_arr, _ = collect_radial_fit_constraints(rot)
    rr = radial_arr[:, 0]
    vv = radial_arr[:, 1]
    ss = radial_arr[:, 2]

    N_OBS_RAD = len(rr)
    N_PRIMARY = N_OBS_RAD + N_OBS_VERT

    rv      = np.array([r["R_kpc"]         for r in vert])
    zv      = np.array([r["z_kpc"]         for r in vert])
    phi_obs = np.array([r["Phi_kms2"]       for r in vert])
    sig_phi = np.array([r["sigma_Phi_kms2"] for r in vert])
    sig_z   = np.array([r["sigma_z_kpc"]    for r in vert])

    _OBS_CACHE = (rr, vv, ss), (rv, zv, phi_obs, sig_phi, sig_z)
    return _OBS_CACHE


def make_radial_grid(n_log: int = 300, r_min: float = 1.0, r_max: float = 800.0) -> np.ndarray:
    """~420-point R grid: log-regular merged with radial obs radii."""
    (rr, _, _), _ = load_observations()
    r_log = np.logspace(np.log10(r_min), np.log10(r_max), n_log)
    return np.unique(np.concatenate([r_log, rr]))


def make_vertical_grid() -> np.ndarray:
    """44-row (R,z) grid at the Wang+2026 observation points (sorted by R, then z).

    A denser vertical grid requires re-running the 3D Poisson solver.
    """
    _, (rv, zv, _, _, _) = load_observations()
    idx = np.lexsort((zv, rv))
    return np.column_stack([rv[idx], zv[idx]])


def chi2_radial_val(vc_model: np.ndarray, r_model: np.ndarray) -> float:
    """Radial chi-squared: sum((vc_interp - vc_obs) / sigma)^2."""
    (rr, vv, ss), _ = load_observations()
    vc_at_obs = np.interp(rr, r_model, vc_model)
    return float(np.sum(((vc_at_obs - vv) / ss) ** 2))


def chi2_vertical_val(
    phi_model: np.ndarray,
    rv_model: np.ndarray,
    zv_model: np.ndarray,
) -> float:
    """Vertical chi-squared with Kz correction to sigma_eff."""
    _, (rv_obs, zv_obs, phi_obs, sig_phi, sig_z) = load_observations()
    kz = vertical_force_from_phi(phi_model, rv_model, zv_model)
    sig_eff = np.sqrt(sig_phi ** 2 + (kz * sig_z) ** 2)
    return float(np.sum(((phi_model - phi_obs) / sig_eff) ** 2))


def chi2_nu(chi2_total: float, k: int) -> float:
    """Reduced chi-squared: chi2_total / (N_PRIMARY - k)."""
    if N_PRIMARY == 0:
        load_observations()
    return chi2_total / (N_PRIMARY - k)


def write_radial_csv(
    path: Path,
    r_grid: np.ndarray,
    draw_curves: list[np.ndarray],
    chi2_radial_per_draw: list[float] | None = None,
) -> None:
    """Write [R_kpc, b1..b100] CSV, with chi2_radial as last row if provided.

    draw_curves : list of N_DRAWS arrays, each of length len(r_grid)
    """
    n = len(draw_curves)
    labels = [f"b{i+1}" for i in range(n)]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["R_kpc"] + labels)
        for i, R in enumerate(r_grid):
            w.writerow([f"{R:.6g}"] + [f"{draw_curves[j][i]:.6g}" for j in range(n)])
        if chi2_radial_per_draw is not None:
            w.writerow(["chi2_radial"] + [f"{chi2_radial_per_draw[j]:.6g}" for j in range(n)])


def write_vertical_csv(
    path: Path,
    rz_grid: np.ndarray,
    draw_curves: list[np.ndarray],
    chi2_vertical_per_draw: list[float] | None = None,
) -> None:
    """Write [R_kpc, z_kpc, b1..b100] CSV, with chi2_vertical as last row.

    rz_grid    : shape (N_rz, 2)
    draw_curves: list of N_DRAWS arrays, each of length N_rz
    """
    n = len(draw_curves)
    labels = [f"b{i+1}" for i in range(n)]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["R_kpc", "z_kpc"] + labels)
        for i, (R, z) in enumerate(rz_grid):
            w.writerow([f"{R:.6g}", f"{z:.6g}"] + [f"{draw_curves[j][i]:.6g}" for j in range(n)])
        if chi2_vertical_per_draw is not None:
            w.writerow(["chi2_vertical", ""] + [f"{chi2_vertical_per_draw[j]:.6g}" for j in range(n)])

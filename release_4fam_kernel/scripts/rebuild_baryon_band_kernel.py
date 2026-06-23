"""Rebuild baryon_band.csv with local kernel weights in log(R).

Weights: w_i(R) proportional to 1/chi2_local_i(R), varying with radius.
  chi2_local_i(R) = sum_j K(R_j,R)*r_j^2 / sum_j K(R_j,R)
  K(R_j,R) = exp(-0.5 * (log(R_j/R) / sigma_log)^2)
  r_j = (v_i(R_j) - v_obs_j) / sigma_obs_j
  sigma_log = 0.35  (neighbourhood ~factor 1.4 in R)

4 families: Barros2016_MI excluded (pre-Gaia).
Stratification: ±1sigma (same as release_old/).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

BARYON_BAND = DATA / "baryon_band.csv"
OBS_FILE    = DATA / "fig2_observational_catalog.csv"
BARYONIC_PY = ROOT / "vgrav" / "baryonic.py"

FAMILIES = [
    "McGaugh2018_Imig2025",
    "Wang2026_Lian2022",
    "McMillan2017",
    "deSalas2019_B2",
]

FAMILY_SIGMA_INNER_OUTER = {
    "McGaugh2018_Imig2025": (0.025, 0.18),
    "Wang2026_Lian2022":    (0.035, 0.22),
    "McMillan2017":         (0.040, 0.24),
    "deSalas2019_B2":       (0.050, 0.28),
}

SIGMA_LOG    = 0.35   # log(R) kernel width
SIGMA_V_FLOOR = 3.0   # km/s


def smoothstep(x):
    y = np.clip(x, 0.0, 1.0)
    return y * y * (3.0 - 2.0 * y)


def fractional_sigma(family: str, radius):
    inner, outer = FAMILY_SIGMA_INNER_OUTER[family]
    x = smoothstep((np.asarray(radius) - 15.0) / 85.0)
    return inner + (outer - inner) * x


def load_band():
    data = np.genfromtxt(BARYON_BAND, delimiter=",", names=True, dtype=None, encoding="utf-8")
    r = data["R_kpc"].astype(float)
    centers = {f: data[f"center_{f}"].astype(float) for f in FAMILIES}
    return r, centers


def load_observations():
    import pandas as pd
    df   = pd.read_csv(OBS_FILE)
    mask = (df["kind"] == "direct_rotation") & (df["used_in_fit"] == True)  # noqa: E712
    sub  = df[mask]
    r_obs     = sub["R_kpc"].to_numpy(dtype=float)
    v_obs     = sub["vc_kms"].to_numpy(dtype=float)
    sigma_obs = np.maximum(sub["sigma_v_kms"].to_numpy(dtype=float), SIGMA_V_FLOOR)
    return r_obs, v_obs, sigma_obs


def compute_kernel_weights(r_band, centers, r_obs, v_obs, sigma_obs):
    """Return radius-dependent weights w_i(R) for each grid point R in r_band."""
    # Precompute per-family, per-obs residuals squared
    res2 = {}   # (N_obs,) arrays
    for f in FAMILIES:
        v_model = PchipInterpolator(r_band, centers[f])(r_obs)
        res2[f] = ((v_model - v_obs) / sigma_obs) ** 2

    log_r_obs  = np.log(r_obs)           # (N_obs,)
    log_r_band = np.log(r_band)           # (N_grid,)

    N_grid = len(r_band)
    weights = {f: np.empty(N_grid) for f in FAMILIES}
    chi2_loc = {f: np.empty(N_grid) for f in FAMILIES}

    for i, logR in enumerate(log_r_band):
        # Kernel for this grid point
        K = np.exp(-0.5 * ((log_r_obs - logR) / SIGMA_LOG) ** 2)   # (N_obs,)
        K_sum = K.sum()
        if K_sum < 1e-15:
            K_sum = 1.0   # fallback: uniform

        for f in FAMILIES:
            cl = float(np.dot(K, res2[f]) / K_sum)
            cl = max(cl, 1e-6)   # avoid division by zero
            chi2_loc[f][i] = cl

        # Weights from 1/chi2_local
        inv = {f: 1.0 / chi2_loc[f][i] for f in FAMILIES}
        total = sum(inv.values())
        for f in FAMILIES:
            weights[f][i] = inv[f] / total

    return weights, chi2_loc


def build_hybrid(r, centers, weights):
    stack  = np.vstack([centers[f] for f in FAMILIES])         # (4, N)
    wstack = np.vstack([weights[f] for f in FAMILIES])         # (4, N)
    center_mean = np.sum(wstack * stack, axis=0)

    within_var = np.zeros(len(r))
    between_var = np.zeros(len(r))
    family_p5  = []
    family_p95 = []
    for f in FAMILIES:
        w       = weights[f]
        sigma_f = fractional_sigma(f, r) * centers[f]
        within_var  += w * sigma_f ** 2
        between_var += w * (centers[f] - center_mean) ** 2
        family_p5.append(np.maximum(centers[f] - 1.645 * sigma_f, 0.0))
        family_p95.append(centers[f] + 1.645 * sigma_f)

    sigma_total = np.sqrt(within_var + between_var)
    p16 = np.maximum(center_mean - sigma_total, 0.0)
    p84 = center_mean + sigma_total
    p5  = np.min(np.vstack(family_p5),  axis=0)
    p95 = np.max(np.vstack(family_p95), axis=0)
    return center_mean, p5, p16, p84, p95


def save_band(r, centers, center_mean, p5, p16, p84, p95, weights):
    fields = (
        ["R_kpc", "hybrid_p5", "hybrid_p16", "hybrid_center", "hybrid_p84", "hybrid_p95"]
        + [f"weight_{f}" for f in FAMILIES]
        + [f"center_{f}" for f in FAMILIES]
    )
    with BARYON_BAND.open("w", encoding="utf-8") as fh:
        fh.write(",".join(fields) + "\n")
        for i in range(len(r)):
            row = (
                [r[i], p5[i], p16[i], center_mean[i], p84[i], p95[i]]
                + [float(weights[f][i]) for f in FAMILIES]
                + [centers[f][i] for f in FAMILIES]
            )
            fh.write(",".join(f"{float(x):.9g}" for x in row) + "\n")


def patch_stratification():
    text  = BARYONIC_PY.read_text(encoding="utf-8")
    old15 = "u_global = _norm.cdf(np.linspace(-1.5, 1.5, n_draws))"
    new10 = "u_global = _norm.cdf(np.linspace(-1.0, 1.0, n_draws))"
    if new10 in text:
        print("  baryonic.py: stratification already ±1sigma.")
    elif old15 in text:
        BARYONIC_PY.write_text(text.replace(old15, new10, 1), encoding="utf-8")
        print("  baryonic.py: changed stratification to ±1sigma.")
    else:
        print("  WARNING: linspace pattern not found in baryonic.py!")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print("=" * 68)
    print("rebuild_baryon_band_kernel.py  [kernel log(R) weights, 4 families]")
    print(f"  sigma_log = {SIGMA_LOG}")
    print("=" * 68)

    r, centers = load_band()
    r_obs, v_obs, sigma_obs = load_observations()
    print(f"  Band: {len(r)} grid pts, R in [{r.min():.1f}, {r.max():.1f}] kpc")
    print(f"  Obs:  {len(r_obs)} radial pts used in fit")
    print("  Computing local kernel chi2 for each family...")

    weights, chi2_loc = compute_kernel_weights(r, centers, r_obs, v_obs, sigma_obs)

    # Print weights at key radii
    key_r = [3.0, 5.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0]
    short = {
        "McGaugh2018_Imig2025": "McGaugh",
        "Wang2026_Lian2022":    "Wang",
        "McMillan2017":         "McMillan",
        "deSalas2019_B2":       "deSalas",
    }
    print(f"\n  {'R':>5}  " + "  ".join(f"{short[f]:>9}" for f in FAMILIES))
    print("  " + "-" * 50)
    for R_check in key_r:
        idx  = np.argmin(np.abs(r - R_check))
        vals = "  ".join(f"{weights[f][idx]:>9.4f}" for f in FAMILIES)
        print(f"  {r[idx]:>5.1f}  {vals}")

    center_mean, p5, p16, p84, p95 = build_hybrid(r, centers, weights)
    save_band(r, centers, center_mean, p5, p16, p84, p95, weights)
    print(f"\n  Saved: {BARYON_BAND}")

    patch_stratification()
    print("\nDone. Run step1 --full -> step2 --full -> step3.")
    print("=" * 68)


if __name__ == "__main__":
    main()

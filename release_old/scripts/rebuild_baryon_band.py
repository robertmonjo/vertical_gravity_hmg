"""Rebuild baryon_band.csv with radius-dependent data-driven family weights.

Weights: w_i(R) proportional to 1/chi2_local_i(R), where chi2_local_i(R) is
the kernel-weighted Newtonian chi2 of family i against the 152 radial obs,
using a Gaussian kernel in log(R) with SIGMA_LOG bandwidth.

Stratification: keeps baryonic.py at ±1σ (already set; no-op if already done).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

BARYON_BAND = DATA / "baryon_band.csv"
OBS_FILE = DATA / "fig2_observational_catalog.csv"
BARYONIC_PY = ROOT / "vgrav" / "baryonic.py"

FAMILIES = [
    "McGaugh2018_Imig2025",
    "Wang2026_Lian2022",
    "McMillan2017",
    "deSalas2019_B2",
    "Barros2016_MI",
]

FAMILY_SIGMA_INNER_OUTER = {
    "McGaugh2018_Imig2025": (0.025, 0.18),
    "Wang2026_Lian2022": (0.035, 0.22),
    "McMillan2017": (0.040, 0.24),
    "deSalas2019_B2": (0.050, 0.28),
    "Barros2016_MI": (0.040, 0.25),
}

SIGMA_V_FLOOR = 3.0   # km/s
SIGMA_LOG = 0.35      # Gaussian kernel bandwidth in log(R); ~factor 2.2 in radius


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
    df = pd.read_csv(OBS_FILE)
    mask = (df["kind"] == "direct_rotation") & (df["used_in_fit"] == True)  # noqa: E712
    sub = df[mask]
    r_obs = sub["R_kpc"].to_numpy(dtype=float)
    v_obs = sub["vc_kms"].to_numpy(dtype=float)
    sigma_obs = np.maximum(sub["sigma_v_kms"].to_numpy(dtype=float), SIGMA_V_FLOOR)
    return r_obs, v_obs, sigma_obs


def compute_local_weights(r_band, centers, r_obs, v_obs, sigma_obs):
    """Return radius-dependent weights w[family][i] for each grid point i."""
    # Interpolate each family to obs radii
    v_model = {f: PchipInterpolator(r_band, centers[f])(r_obs) for f in FAMILIES}
    residuals2 = {f: ((v_model[f] - v_obs) / sigma_obs) ** 2 for f in FAMILIES}

    # For each band grid point, compute kernel-weighted chi2
    N = len(r_band)
    local_chi2 = {f: np.empty(N) for f in FAMILIES}
    for i, R in enumerate(r_band):
        log_dist = np.log(r_obs / R)
        K = np.exp(-0.5 * (log_dist / SIGMA_LOG) ** 2)
        K_sum = K.sum()
        if K_sum < 1e-12:
            K = np.ones(len(r_obs))
            K_sum = K.sum()
        for f in FAMILIES:
            local_chi2[f][i] = np.sum(K * residuals2[f]) / K_sum

    # Normalize: w_i(R) = (1/chi2_i(R)) / sum_k(1/chi2_k(R))
    inv = {f: 1.0 / local_chi2[f] for f in FAMILIES}
    total_inv = sum(inv.values())
    weights = {f: inv[f] / total_inv for f in FAMILIES}
    return weights, local_chi2


def build_hybrid(r, centers, weights):
    """Rebuild hybrid band. weights[family] may be scalar or array of len(r)."""
    stack = np.vstack([centers[f] for f in FAMILIES])   # (5, N)
    wstack = np.vstack([weights[f] * np.ones(len(r)) for f in FAMILIES])  # (5, N)
    center_mean = np.sum(wstack * stack, axis=0)

    within_var = np.zeros(len(r))
    between_var = np.zeros(len(r))
    family_p5 = []
    family_p95 = []
    for f in FAMILIES:
        w = weights[f] * np.ones(len(r))
        sigma_f = fractional_sigma(f, r) * centers[f]
        within_var += w * sigma_f ** 2
        between_var += w * (centers[f] - center_mean) ** 2
        family_p5.append(np.maximum(centers[f] - 1.645 * sigma_f, 0.0))
        family_p95.append(centers[f] + 1.645 * sigma_f)

    sigma_total = np.sqrt(within_var + between_var)
    p16 = np.maximum(center_mean - sigma_total, 0.0)
    p84 = center_mean + sigma_total
    p5 = np.min(np.vstack(family_p5), axis=0)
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
                + [float(weights[f]) if np.isscalar(weights[f]) else float(weights[f][i]) for f in FAMILIES]
                + [centers[f][i] for f in FAMILIES]
            )
            fh.write(",".join(f"{float(x):.9g}" for x in row) + "\n")


def patch_stratification(target="1sigma"):
    """Ensure baryonic.py uses ±1σ stratification."""
    text = BARYONIC_PY.read_text(encoding="utf-8")
    old15 = "u_global = _norm.cdf(np.linspace(-1.5, 1.5, n_draws))"
    new10 = "u_global = _norm.cdf(np.linspace(-1.0, 1.0, n_draws))"
    if new10 in text:
        print("  baryonic.py: stratification already ±1σ.")
    elif old15 in text:
        BARYONIC_PY.write_text(text.replace(old15, new10, 1), encoding="utf-8")
        print("  baryonic.py: changed stratification to ±1σ.")
    else:
        print("  WARNING: linspace pattern not found in baryonic.py!")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print("=" * 65)
    print("rebuild_baryon_band.py  [local kernel log(R) weights, sigma_log=0.35]")
    print("=" * 65)

    r, centers = load_band()
    r_obs, v_obs, sigma_obs = load_observations()
    print(f"  Band: {len(r)} grid pts, R in [{r.min():.1f}, {r.max():.1f}] kpc")
    print(f"  Obs:  {len(r_obs)} radial pts used in fit")
    print(f"  Kernel: Gaussian in log(R), sigma_log={SIGMA_LOG}")
    print("  Computing local chi2 for each family...")

    weights, local_chi2 = compute_local_weights(r, centers, r_obs, v_obs, sigma_obs)

    # Report weights at key radii
    key_r = [3.0, 5.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0]
    short = {"McGaugh2018_Imig2025": "McGaugh/Imig", "Wang2026_Lian2022": "Wang",
             "McMillan2017": "McMillan", "deSalas2019_B2": "deSalas", "Barros2016_MI": "Barros"}
    header = f"  {'R':>5}  " + "  ".join(f"{short[f]:>12}" for f in FAMILIES)
    print("\n" + header)
    print("  " + "-" * (len(header) - 2))
    for R_check in key_r:
        idx = np.argmin(np.abs(r - R_check))
        vals = "  ".join(f"{weights[f][idx]:>12.4f}" for f in FAMILIES)
        print(f"  {r[idx]:>5.1f}  {vals}")

    center_mean, p5, p16, p84, p95 = build_hybrid(r, centers, weights)
    save_band(r, centers, center_mean, p5, p16, p84, p95, weights)
    print(f"\n  Saved: {BARYON_BAND}")

    patch_stratification()
    print("\nDone. Run step1 --full -> step2 --full -> step3.")
    print("=" * 65)


if __name__ == "__main__":
    main()

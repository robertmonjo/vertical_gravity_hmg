"""Rebuild baryon_band.csv: 2-family kernel weights (McGaugh/Imig + Wang/Lian).

Only McGaugh2018_Imig2025 and Wang2026_Lian2022 contribute to the hybrid.
Weights: w_i(R) proportional to 1/chi2_local_i(R) via log(R) kernel.
  sigma_log = 0.35

Rationale: these are the two most recent independent baryonic disc models
(both post-2022, Gaia-based). Provides a minimal uncertainty estimate while
remaining internally consistent with the Imig solver.

Stratification: +-1sigma.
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

# Only these two contribute to the hybrid
FAMILIES = ["McGaugh2018_Imig2025", "Wang2026_Lian2022"]

# All families present in the CSV (for column compatibility)
FAMILIES_ALL = [
    "McGaugh2018_Imig2025",
    "Wang2026_Lian2022",
    "McMillan2017",
    "deSalas2019_B2",
    "Barros2016_MI",
]

FAMILY_SIGMA_INNER_OUTER = {
    "McGaugh2018_Imig2025": (0.025, 0.18),
    "Wang2026_Lian2022":    (0.035, 0.22),
}

SIGMA_LOG     = 0.35
SIGMA_V_FLOOR = 3.0


def smoothstep(x):
    y = np.clip(x, 0.0, 1.0)
    return y * y * (3.0 - 2.0 * y)


def fractional_sigma(family, radius):
    inner, outer = FAMILY_SIGMA_INNER_OUTER[family]
    x = smoothstep((np.asarray(radius) - 15.0) / 85.0)
    return inner + (outer - inner) * x


def load_band():
    data = np.genfromtxt(BARYON_BAND, delimiter=",", names=True, dtype=None, encoding="utf-8")
    r = data["R_kpc"].astype(float)
    centers     = {f: data[f"center_{f}"].astype(float) for f in FAMILIES}
    centers_all = {f: data[f"center_{f}"].astype(float) for f in FAMILIES_ALL}
    return r, centers, centers_all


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
    res2 = {}
    for f in FAMILIES:
        v_model = PchipInterpolator(r_band, centers[f])(r_obs)
        res2[f] = ((v_model - v_obs) / sigma_obs) ** 2

    log_r_obs  = np.log(r_obs)
    log_r_band = np.log(r_band)
    N_grid = len(r_band)
    weights = {f: np.empty(N_grid) for f in FAMILIES}

    for i, logR in enumerate(log_r_band):
        K = np.exp(-0.5 * ((log_r_obs - logR) / SIGMA_LOG) ** 2)
        K_sum = max(K.sum(), 1e-15)
        inv = {}
        for f in FAMILIES:
            cl = max(float(np.dot(K, res2[f]) / K_sum), 1e-6)
            inv[f] = 1.0 / cl
        total = sum(inv.values())
        for f in FAMILIES:
            weights[f][i] = inv[f] / total

    return weights


def build_hybrid(r, centers, weights):
    stack  = np.vstack([centers[f] for f in FAMILIES])
    wstack = np.vstack([weights[f] for f in FAMILIES])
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


def save_band(r, centers_all, center_mean, p5, p16, p84, p95, weights):
    # Write zero weight for families not in FAMILIES
    all_weights = {f: (weights[f] if f in FAMILIES else np.zeros(len(r))) for f in FAMILIES_ALL}
    fields = (
        ["R_kpc", "hybrid_p5", "hybrid_p16", "hybrid_center", "hybrid_p84", "hybrid_p95"]
        + [f"weight_{f}" for f in FAMILIES_ALL]
        + [f"center_{f}" for f in FAMILIES_ALL]
    )
    with BARYON_BAND.open("w", encoding="utf-8") as fh:
        fh.write(",".join(fields) + "\n")
        for i in range(len(r)):
            row = (
                [r[i], p5[i], p16[i], center_mean[i], p84[i], p95[i]]
                + [float(all_weights[f][i] if hasattr(all_weights[f], '__len__') else all_weights[f]) for f in FAMILIES_ALL]
                + [float(centers_all[f][i]) for f in FAMILIES_ALL]
            )
            fh.write(",".join(f"{float(x):.9g}" for x in row) + "\n")


def patch_stratification():
    text  = BARYONIC_PY.read_text(encoding="utf-8")
    old15 = "u_global = _norm.cdf(np.linspace(-1.5, 1.5, n_draws))"
    new10 = "u_global = _norm.cdf(np.linspace(-1.0, 1.0, n_draws))"
    if new10 in text:
        print("  baryonic.py: stratification already +-1sigma.")
    elif old15 in text:
        BARYONIC_PY.write_text(text.replace(old15, new10, 1), encoding="utf-8")
        print("  baryonic.py: changed to +-1sigma.")
    else:
        print("  WARNING: linspace pattern not found!")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print("=" * 68)
    print("rebuild_baryon_band_two_families_kernel.py  [McGaugh+Wang, kernel]")
    print(f"  sigma_log = {SIGMA_LOG}")
    print("=" * 68)

    r, centers, centers_all = load_band()
    r_obs, v_obs, sigma_obs = load_observations()
    print(f"  Band: {len(r)} grid pts, R in [{r.min():.1f}, {r.max():.1f}] kpc")
    print(f"  Obs:  {len(r_obs)} radial pts")
    print("  Computing kernel weights...")

    weights = compute_kernel_weights(r, centers, r_obs, v_obs, sigma_obs)

    key_r = [3.0, 5.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0]
    short = {"McGaugh2018_Imig2025": "McGaugh", "Wang2026_Lian2022": "Wang"}
    print(f"\n  {'R':>5}  {'McGaugh':>10}  {'Wang':>10}")
    print("  " + "-" * 30)
    for R_check in key_r:
        idx  = np.argmin(np.abs(r - R_check))
        vals = "  ".join(f"{weights[f][idx]:>10.4f}" for f in FAMILIES)
        print(f"  {r[idx]:>5.1f}  {vals}")

    center_mean, p5, p16, p84, p95 = build_hybrid(r, centers, weights)
    save_band(r, centers_all, center_mean, p5, p16, p84, p95, weights)
    print(f"\n  Saved: {BARYON_BAND}")

    patch_stratification()
    print("\nDone. Run step1 --full -> step2 --full -> step3.")
    print("=" * 68)


if __name__ == "__main__":
    main()

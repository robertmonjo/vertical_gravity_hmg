"""Set up release_old/ baryon_band.csv with original manual expert weights.

Restores the inner/mid/outer radial weight scheme from the original paper:
  inner (<8 kpc):  McGaugh=0.70, Wang=0.03, McMillan=0.10, deSalas=0.15, Barros=0.02
  mid  (8-25 kpc): McGaugh=0.35, Wang=0.25, McMillan=0.20, deSalas=0.15, Barros=0.05
  outer(>25 kpc):  McGaugh=0.25, Wang=0.25, McMillan=0.25, deSalas=0.15, Barros=0.10
Transitions via smoothstep.

Stratification: ±1σ (same as release/).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BARYON_BAND = DATA / "baryon_band.csv"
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

MANUAL_INNER  = {"McGaugh2018_Imig2025": 0.70, "Wang2026_Lian2022": 0.03,
                 "McMillan2017": 0.10, "deSalas2019_B2": 0.15, "Barros2016_MI": 0.02}
MANUAL_MID    = {"McGaugh2018_Imig2025": 0.35, "Wang2026_Lian2022": 0.25,
                 "McMillan2017": 0.20, "deSalas2019_B2": 0.15, "Barros2016_MI": 0.05}
MANUAL_OUTER  = {"McGaugh2018_Imig2025": 0.25, "Wang2026_Lian2022": 0.25,
                 "McMillan2017": 0.25, "deSalas2019_B2": 0.15, "Barros2016_MI": 0.10}


def smoothstep(x):
    y = np.clip(x, 0.0, 1.0)
    return y * y * (3.0 - 2.0 * y)


def fractional_sigma(family: str, radius):
    inner, outer = FAMILY_SIGMA_INNER_OUTER[family]
    x = smoothstep((np.asarray(radius) - 15.0) / 85.0)
    return inner + (outer - inner) * x


def manual_weights(r):
    """Radius-dependent manual expert weights (original paper scheme)."""
    r = np.asarray(r)
    t_im = smoothstep((r - 8.0) / (25.0 - 8.0))
    t_mo = smoothstep((r - 25.0) / (80.0 - 25.0))
    weights = {}
    for f in FAMILIES:
        w_im = (1.0 - t_im) * MANUAL_INNER[f] + t_im * MANUAL_MID[f]
        w = (1.0 - t_mo) * w_im + t_mo * MANUAL_OUTER[f]
        weights[f] = w
    total = sum(weights[f] for f in FAMILIES)
    return {f: weights[f] / total for f in FAMILIES}


def load_band():
    data = np.genfromtxt(BARYON_BAND, delimiter=",", names=True, dtype=None, encoding="utf-8")
    r = data["R_kpc"].astype(float)
    centers = {f: data[f"center_{f}"].astype(float) for f in FAMILIES}
    return r, centers


def build_hybrid(r, centers, weights):
    stack = np.vstack([centers[f] for f in FAMILIES])
    wstack = np.vstack([weights[f] * np.ones(len(r)) for f in FAMILIES])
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


def patch_stratification_1sigma():
    """Ensure ±1σ stratification in baryonic.py."""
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
    print("=" * 60)
    print("setup_manual_weights.py  [release_old/ — manual expert weights]")
    print("=" * 60)

    r, centers = load_band()
    print(f"  Band: {len(r)} grid pts, R in [{r.min():.1f}, {r.max():.1f}] kpc")

    weights = manual_weights(r)

    key_r = [3.0, 5.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0]
    short = {"McGaugh2018_Imig2025": "McGaugh", "Wang2026_Lian2022": "Wang",
             "McMillan2017": "McMillan", "deSalas2019_B2": "deSalas", "Barros2016_MI": "Barros"}
    print(f"\n  {'R':>5}  " + "  ".join(f"{short[f]:>9}" for f in FAMILIES))
    print("  " + "-" * 58)
    for R_check in key_r:
        idx = np.argmin(np.abs(r - R_check))
        vals = "  ".join(f"{weights[f][idx]:>9.4f}" for f in FAMILIES)
        print(f"  {r[idx]:>5.1f}  {vals}")

    center_mean, p5, p16, p84, p95 = build_hybrid(r, centers, weights)
    save_band(r, centers, center_mean, p5, p16, p84, p95, weights)
    print(f"\n  Saved: {BARYON_BAND}")

    patch_stratification_1sigma()
    print("\nDone. Run step1 --full -> step2 --full -> step3.")
    print("=" * 60)


if __name__ == "__main__":
    main()

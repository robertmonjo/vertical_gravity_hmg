"""Rebuild baryon_band.csv with McGaugh/Imig2025 pure (weight=1.0).

Reference baseline: only one family, self-consistent with the Imig solver.
Stratification: ±1sigma.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BARYON_BAND = DATA / "baryon_band.csv"
BARYONIC_PY = ROOT / "vgrav" / "baryonic.py"

FAMILIES_ALL = [
    "McGaugh2018_Imig2025",
    "Wang2026_Lian2022",
    "McMillan2017",
    "deSalas2019_B2",
]
FAMILY = "McGaugh2018_Imig2025"
SIGMA_INNER, SIGMA_OUTER = 0.025, 0.18


def smoothstep(x):
    y = np.clip(x, 0.0, 1.0)
    return y * y * (3.0 - 2.0 * y)


def fractional_sigma(radius):
    x = smoothstep((np.asarray(radius) - 15.0) / 85.0)
    return SIGMA_INNER + (SIGMA_OUTER - SIGMA_INNER) * x


def load_band():
    data = np.genfromtxt(BARYON_BAND, delimiter=",", names=True, dtype=None, encoding="utf-8")
    r = data["R_kpc"].astype(float)
    center = data[f"center_{FAMILY}"].astype(float)
    # Keep all center columns for compatibility
    centers_all = {f: data[f"center_{f}"].astype(float) for f in FAMILIES_ALL}
    return r, center, centers_all


def build_hybrid(r, center):
    sigma_f = fractional_sigma(r) * center
    p16 = np.maximum(center - sigma_f, 0.0)
    p84 = center + sigma_f
    p5  = np.maximum(center - 1.645 * sigma_f, 0.0)
    p95 = center + 1.645 * sigma_f
    return center, p5, p16, p84, p95


def save_band(r, centers_all, center_mean, p5, p16, p84, p95):
    # Keep same column structure as other versions (4 families)
    fields = (
        ["R_kpc", "hybrid_p5", "hybrid_p16", "hybrid_center", "hybrid_p84", "hybrid_p95"]
        + [f"weight_{f}" for f in FAMILIES_ALL]
        + [f"center_{f}" for f in FAMILIES_ALL]
    )
    weights = {f: (1.0 if f == FAMILY else 0.0) for f in FAMILIES_ALL}
    with BARYON_BAND.open("w", encoding="utf-8") as fh:
        fh.write(",".join(fields) + "\n")
        for i in range(len(r)):
            row = (
                [r[i], p5[i], p16[i], center_mean[i], p84[i], p95[i]]
                + [weights[f] for f in FAMILIES_ALL]
                + [centers_all[f][i] for f in FAMILIES_ALL]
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
        print("  baryonic.py: changed to ±1sigma.")
    else:
        print("  WARNING: linspace pattern not found!")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print("=" * 58)
    print("rebuild_baryon_band_imig_pure.py  [McGaugh/Imig, w=1.0]")
    print("=" * 58)

    r, center, centers_all = load_band()
    print(f"  Band: {len(r)} grid pts, R in [{r.min():.1f}, {r.max():.1f}] kpc")

    idx8  = np.argmin(np.abs(r - 8.0))
    idx20 = np.argmin(np.abs(r - 20.0))
    sig8  = fractional_sigma(r[idx8])
    sig20 = fractional_sigma(r[idx20])
    print(f"  McGaugh center @ R=8:   {center[idx8]:.1f} km/s  (±{sig8*100:.1f}%)")
    print(f"  McGaugh center @ R=20:  {center[idx20]:.1f} km/s  (±{sig20*100:.1f}%)")

    center_mean, p5, p16, p84, p95 = build_hybrid(r, center)
    save_band(r, centers_all, center_mean, p5, p16, p84, p95)
    print(f"\n  Saved: {BARYON_BAND}")

    patch_stratification()
    print("\nDone. Run step1 --full -> step2 --full -> step3.")
    print("=" * 58)


if __name__ == "__main__":
    main()

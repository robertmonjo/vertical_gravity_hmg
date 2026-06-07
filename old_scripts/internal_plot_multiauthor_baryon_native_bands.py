"""Internal native baryonic-band comparison for the five collected authors.

This diagnostic deliberately does not condition all authors to the
McGaugh/Imig branch.  Each family is centred on its own native baryonic
rotation curve, then assigned smooth correlated fractional perturbations using
the same radius-dependent family uncertainty prescription as the previous
multi-author audit.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
PNG = OUT / "internal_multiauthor_native_baryon_bands.png"
CENTRAL = OUT / "internal_mc50_multiauthor_central_curves.csv"

FAMILIES = [
    "McGaugh2018_Imig2025",
    "Wang2026_Lian2022",
    "McMillan2017",
    "deSalas2019_B2",
    "Barros2016_MI",
]

LABELS = {
    "McGaugh2018_Imig2025": "McGaugh/Imig",
    "Wang2026_Lian2022": "Wang/Lian",
    "McMillan2017": "McMillan 2017",
    "deSalas2019_B2": "de Salas 2019 B2",
    "Barros2016_MI": "Barros 2016 MI",
}

COLORS = {
    "McGaugh2018_Imig2025": "#2b8cbe",
    "Wang2026_Lian2022": "#d95f02",
    "McMillan2017": "#31a354",
    "deSalas2019_B2": "#756bb1",
    "Barros2016_MI": "#c51b7d",
}

FAMILY_SIGMA_INNER_OUTER = {
    "McGaugh2018_Imig2025": (0.025, 0.18),
    "Wang2026_Lian2022": (0.035, 0.22),
    "McMillan2017": (0.040, 0.24),
    "deSalas2019_B2": (0.050, 0.28),
    "Barros2016_MI": (0.040, 0.25),
}

KNOT_R = np.array([1.0, 1.6, 2.5, 4.0, 6.5, 10.0, 16.0, 25.0, 40.0, 65.0, 100.0, 160.0, 250.0, 400.0])
LOGR_CORRELATION_LENGTH = 0.72
N_DRAWS_PER_FAMILY = 400
SEED = 20260606
ASINH_SCALE = 8.0


def asinh_forward(x):
    return np.arcsinh(np.asarray(x) / ASINH_SCALE)


def asinh_inverse(y):
    return ASINH_SCALE * np.sinh(np.asarray(y))


def read_table(path: Path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def fractional_sigma(family: str, radius):
    inner, outer = FAMILY_SIGMA_INNER_OUTER[family]
    x = np.clip((np.asarray(radius) - 15.0) / 85.0, 0.0, 1.0)
    taper = x * x * (3.0 - 2.0 * x)
    return inner + (outer - inner) * taper


def correlated_quantile_field(rng, r_line):
    logr = np.log(KNOT_R)
    dist = logr[:, None] - logr[None, :]
    cov = np.exp(-0.5 * (dist / LOGR_CORRELATION_LENGTH) ** 2)
    cov += 1.0e-8 * np.eye(len(KNOT_R))
    z = rng.multivariate_normal(np.zeros(len(KNOT_R)), cov)
    z_line = PchipInterpolator(logr, z, extrapolate=True)(np.log(r_line))
    return np.clip(z_line, -2.25, 2.25)


def family_draws(family: str, r_line, center, rng):
    sigma = fractional_sigma(family, r_line)
    draws = []
    for _ in range(N_DRAWS_PER_FAMILY // 2):
        z = correlated_quantile_field(rng, r_line)
        delta = np.clip(sigma * z, -0.55, 0.55)
        draws.append(center * (1.0 - delta))
        draws.append(center * (1.0 + delta))
    return np.asarray(draws)


def main():
    table = read_table(CENTRAL)
    r_line = table["R_kpc"]
    rng = np.random.default_rng(SEED)

    fig, ax = plt.subplots(figsize=(10.8, 6.8))
    summary_rows = []
    for family in FAMILIES:
        center = table[f"{family}_native"]
        draws = family_draws(family, r_line, center, rng)
        p5, p16, p50, p84, p95 = np.percentile(draws, [5, 16, 50, 84, 95], axis=0)
        color = COLORS[family]
        ax.fill_between(r_line, p5, p95, color=color, alpha=0.075, lw=0)
        ax.fill_between(r_line, p16, p84, color=color, alpha=0.20, lw=0)
        ax.plot(r_line, center, color=color, lw=2.4, label=LABELS[family])
        for radius in (1.0, 5.0, 10.0, 50.0, 100.0, 200.0, 400.0):
            idx = int(np.argmin(np.abs(r_line - radius)))
            summary_rows.append(
                [
                    family,
                    r_line[idx],
                    p5[idx],
                    p16[idx],
                    center[idx],
                    p84[idx],
                    p95[idx],
                ]
            )

    ax.set_xscale("function", functions=(asinh_forward, asinh_inverse))
    ax.set_xlim(1, 400)
    ax.set_ylim(0, 300)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 400])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100", "200", "400"])
    ax.set_xlabel(r"$R$ [kpc]")
    ax.set_ylabel(r"$v_N$ [km s$^{-1}$]")
    ax.grid(alpha=0.18)
    ax.legend(
        loc="upper right",
        ncol=1,
        frameon=True,
        framealpha=0.86,
        title="Native baryonic branches",
    )
    fig.tight_layout()
    fig.savefig(PNG, dpi=220)
    plt.close(fig)

    summary_path = OUT / "internal_multiauthor_native_baryon_bands_summary.csv"
    with summary_path.open("w", encoding="utf-8") as handle:
        handle.write("family,R_kpc,p5,p16,center,p84,p95\n")
        for row in summary_rows:
            handle.write(",".join(f"{x:.9g}" if isinstance(x, float) else str(x) for x in row) + "\n")
    print(PNG)
    print(summary_path)


if __name__ == "__main__":
    main()

"""Internal weighted hybrid baryonic band.

The diagnostic combines the five native baryonic branches without forcing
them onto a common centre.  McGaugh/Imig is given dominant weight in the
inner disc, where detailed baryonic structure is most relevant for the local
vertical field, and the combination is gradually relaxed to a broader
multi-author mixture at larger radii.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
CENTRAL = OUT / "fig2c_multiauthor_central_curves.csv"
PNG = ROOT / "figures" / "fig2c_baryonic_weighting_diagnostic.png"
CSV_OUT = OUT / "fig2c_weighted_hybrid_baryon_band.csv"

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

ASINH_SCALE = 8.0


def asinh_forward(x):
    return np.arcsinh(np.asarray(x) / ASINH_SCALE)


def asinh_inverse(y):
    return ASINH_SCALE * np.sinh(np.asarray(y))


def read_table(path: Path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def smoothstep(x):
    y = np.clip(x, 0.0, 1.0)
    return y * y * (3.0 - 2.0 * y)


def fractional_sigma(family: str, radius):
    inner, outer = FAMILY_SIGMA_INNER_OUTER[family]
    x = smoothstep((np.asarray(radius) - 15.0) / 85.0)
    return inner + (outer - inner) * x


def radial_weights(r):
    r = np.asarray(r)
    inner = {
        "McGaugh2018_Imig2025": 0.70,
        "Wang2026_Lian2022": 0.03,
        "McMillan2017": 0.10,
        "deSalas2019_B2": 0.15,
        "Barros2016_MI": 0.02,
    }
    mid = {
        "McGaugh2018_Imig2025": 0.35,
        "Wang2026_Lian2022": 0.25,
        "McMillan2017": 0.20,
        "deSalas2019_B2": 0.15,
        "Barros2016_MI": 0.05,
    }
    outer = {
        "McGaugh2018_Imig2025": 0.25,
        "Wang2026_Lian2022": 0.25,
        "McMillan2017": 0.25,
        "deSalas2019_B2": 0.15,
        "Barros2016_MI": 0.10,
    }
    t_inner_mid = smoothstep((r - 8.0) / (25.0 - 8.0))
    t_mid_outer = smoothstep((r - 25.0) / (80.0 - 25.0))
    weights = {}
    for family in FAMILIES:
        w_im = (1.0 - t_inner_mid) * inner[family] + t_inner_mid * mid[family]
        w = (1.0 - t_mid_outer) * w_im + t_mid_outer * outer[family]
        weights[family] = w
    total = sum(weights.values())
    return {family: weights[family] / total for family in FAMILIES}


def main():
    table = read_table(CENTRAL)
    r = table["R_kpc"]
    centers = {family: table[f"{family}_native"] for family in FAMILIES}
    weights = radial_weights(r)

    stack = np.vstack([centers[f] for f in FAMILIES])
    wstack = np.vstack([weights[f] for f in FAMILIES])
    mean = np.sum(wstack * stack, axis=0)

    within_var = np.zeros_like(r)
    between_var = np.zeros_like(r)
    family_p5 = []
    family_p95 = []
    for family in FAMILIES:
        sigma = fractional_sigma(family, r) * centers[family]
        within_var += weights[family] * sigma * sigma
        between_var += weights[family] * (centers[family] - mean) ** 2
        family_p5.append(np.maximum(centers[family] - 1.645 * sigma, 0.0))
        family_p95.append(centers[family] + 1.645 * sigma)
    sigma_total = np.sqrt(within_var + between_var)

    p16 = np.maximum(mean - sigma_total, 0.0)
    p84 = mean + sigma_total
    # The outer interval is a systematic author envelope, not a Gaussian
    # percentile of the weighted centre.  This deliberately keeps low-weight
    # but vetted extreme baryonic reconstructions visible in the diagnostic.
    p5 = np.min(np.vstack(family_p5), axis=0)
    p95 = np.max(np.vstack(family_p95), axis=0)

    fig, ax = plt.subplots(figsize=(11.0, 6.9))
    for family in FAMILIES:
        ax.plot(
            r,
            centers[family],
            color=COLORS[family],
            lw=1.8,
            alpha=0.55,
            label=LABELS[family],
        )
    ax.fill_between(r, p5, p95, color="#636363", alpha=0.11, lw=0, label="vetted-author systematic envelope")
    ax.fill_between(r, p16, p84, color="#252525", alpha=0.19, lw=0, label=r"hybrid $p_{16}$--$p_{84}$")
    ax.plot(r, mean, color="black", lw=2.7, label="weighted hybrid centre")

    ax.set_xscale("function", functions=(asinh_forward, asinh_inverse))
    ax.set_xlim(1, 400)
    ax.set_ylim(0, 300)
    ax.set_xticks([1, 2, 5, 8, 10, 20, 50, 100, 200, 400])
    ax.set_xticklabels(["1", "2", "5", "8", "10", "20", "50", "100", "200", "400"])
    ax.set_xlabel(r"$R$ [kpc]")
    ax.set_ylabel(r"$v_N$ [km s$^{-1}$]")
    ax.grid(alpha=0.18)
    ax.legend(loc="upper right", ncol=1, frameon=True, framealpha=0.88)
    fig.tight_layout()
    fig.savefig(PNG, dpi=220)
    plt.close(fig)

    with CSV_OUT.open("w", encoding="utf-8") as handle:
        fields = [
            "R_kpc",
            "hybrid_p5",
            "hybrid_p16",
            "hybrid_center",
            "hybrid_p84",
            "hybrid_p95",
            *[f"weight_{family}" for family in FAMILIES],
            *[f"center_{family}" for family in FAMILIES],
        ]
        handle.write(",".join(fields) + "\n")
        for i in range(len(r)):
            row = [
                r[i],
                p5[i],
                p16[i],
                mean[i],
                p84[i],
                p95[i],
                *[weights[family][i] for family in FAMILIES],
                *[centers[family][i] for family in FAMILIES],
            ]
            handle.write(",".join(f"{float(x):.9g}" for x in row) + "\n")
    print(PNG)
    print(CSV_OUT)


if __name__ == "__main__":
    main()

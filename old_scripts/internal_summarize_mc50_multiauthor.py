"""Post-process the completed internal multi-author MC50 calculation."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
PREFIX = "internal_mc50_multiauthor"
FAMILIES = (
    "McGaugh2018_Imig2025",
    "Wang2026_Lian2022",
    "McMillan2017",
    "deSalas2019_B2",
    "Barros2016_MI",
)


def parse_parameters(text):
    result = {}
    for item in text.split(";"):
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        result[key] = float(value)
    return result


def main():
    with (OUT / f"{PREFIX}_summary.csv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))

    grouped = defaultdict(list)
    boundary = defaultdict(int)
    for row in rows:
        draw_id = int(row["scenario"].rsplit("_", 1)[1])
        family = FAMILIES[(draw_id - 1) // 10]
        grouped[(family, row["model"])].append(row)
        if row["model"] == "HMG anis. s>1":
            parameters = parse_parameters(row["parameters"])
            if parameters.get("s_z", 0.0) >= 299.999:
                boundary[family] += 1

    output = OUT / f"{PREFIX}_family_stats.csv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "family",
                "model",
                "quantity",
                "p16",
                "p50",
                "p84",
                "hmg_sz_upper_boundary_count",
            ]
        )
        for family in FAMILIES:
            models = sorted(
                model for fam, model in grouped if fam == family
            )
            for model in models:
                subset = grouped[(family, model)]
                for column in (
                    "chi2_radial",
                    "chi2_vertical",
                    "chi2_total",
                    "chi2_nu",
                ):
                    values = np.array([float(row[column]) for row in subset])
                    writer.writerow(
                        [
                            family,
                            model,
                            column,
                            *[f"{value:.9g}" for value in np.percentile(values, [16, 50, 84])],
                            boundary[family] if model == "HMG anis. s>1" else 0,
                        ]
                    )
                parameters = defaultdict(list)
                for row in subset:
                    for key, value in parse_parameters(row["parameters"]).items():
                        parameters[key].append(value)
                for key, values in sorted(parameters.items()):
                    writer.writerow(
                        [
                            family,
                            model,
                            key,
                            *[
                                f"{value:.9g}"
                                for value in np.percentile(values, [16, 50, 84])
                            ],
                            boundary[family] if model == "HMG anis. s>1" else 0,
                        ]
                    )

    new = np.genfromtxt(
        OUT / f"{PREFIX}_target_percentiles.csv",
        delimiter=",",
        names=True,
    )
    old = np.genfromtxt(
        OUT / "fig3b_mc32_stochastic_radial_percentiles.csv",
        delimiter=",",
        names=True,
    )
    radii = np.array([5.0, 8.0, 10.0, 20.0, 30.0, 35.0, 40.0, 50.0, 60.0, 100.0, 200.0, 400.0])
    comparison = OUT / f"{PREFIX}_versus_mc32_baryonic_band.csv"
    with comparison.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "R_kpc",
                "MC50_p16",
                "MC50_p50",
                "MC50_p84",
                "MC32_3D_p16",
                "MC32_3D_p50",
                "MC32_3D_p84",
                "delta_lower_MC50_minus_MC32_kms",
                "width_ratio_MC50_over_MC32",
            ]
        )
        for radius in radii:
            new_values = [
                np.interp(radius, new["R_kpc"], new[f"Baryonic_target_p{p}"])
                for p in (16, 50, 84)
            ]
            old_values = [
                np.interp(
                    radius,
                    old["R_kpc"],
                    old[f"Baryonic_reconstructed_p{p}"],
                )
                for p in (16, 50, 84)
            ]
            writer.writerow(
                [
                    radius,
                    *new_values,
                    *old_values,
                    new_values[0] - old_values[0],
                    (new_values[2] - new_values[0])
                    / (old_values[2] - old_values[0]),
                ]
            )

    centers = np.genfromtxt(
        OUT / f"{PREFIX}_central_curves.csv",
        delimiter=",",
        names=True,
    )
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 7.8), sharex=True)
    colors = {
        "McGaugh2018_Imig2025": "#6f4aa8",
        "Wang2026_Lian2022": "#264f86",
        "McMillan2017": "#3f8f68",
        "deSalas2019_B2": "#c46b35",
        "Barros2016_MI": "#9b3f4f",
    }
    for family in FAMILIES:
        axes[0].plot(
            centers["R_kpc"],
            centers[f"{family}_native"],
            color=colors[family],
            lw=1.0,
            alpha=0.30,
        )
        axes[0].plot(
            centers["R_kpc"],
            centers[f"{family}_conditioned"],
            color=colors[family],
            lw=2.0,
            label=family.replace("_", " "),
        )
    axes[0].set_ylabel(r"$v_N\ [{\rm km\,s^{-1}}]$")
    axes[0].set_ylim(0.0, 240.0)
    axes[0].legend(frameon=False, fontsize=8, ncol=2)

    axes[1].fill_between(
        old["R_kpc"],
        old["Baryonic_reconstructed_p16"],
        old["Baryonic_reconstructed_p84"],
        color="#6baed6",
        alpha=0.22,
        label="MC32 reconstructed p16-p84",
    )
    axes[1].plot(
        old["R_kpc"],
        old["Baryonic_reconstructed_p50"],
        color="#4292c6",
        lw=1.4,
    )
    axes[1].fill_between(
        new["R_kpc"],
        new["Baryonic_target_p16"],
        new["Baryonic_target_p84"],
        color="#8c6bb1",
        alpha=0.25,
        label="MC50 multi-author p16-p84",
    )
    axes[1].plot(
        new["R_kpc"],
        new["Baryonic_target_p50"],
        color="#6a51a3",
        lw=1.8,
    )
    axes[1].set_xscale("log")
    axes[1].set_xlim(1.0, 400.0)
    axes[1].set_ylim(0.0, 225.0)
    axes[1].set_xlabel(r"$R\ [{\rm kpc}]$")
    axes[1].set_ylabel(r"$v_N\ [{\rm km\,s^{-1}}]$")
    axes[1].legend(frameon=False, fontsize=9)
    for axis in axes:
        axis.grid(alpha=0.15)
    fig.tight_layout()
    figure_path = OUT / f"{PREFIX}_diagnostic.png"
    fig.savefig(figure_path, dpi=220)
    plt.close(fig)
    print(output)
    print(comparison)
    print(figure_path)


if __name__ == "__main__":
    main()

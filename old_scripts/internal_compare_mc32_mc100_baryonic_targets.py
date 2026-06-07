"""Internal MC32-vs-MC100 baryonic target convergence diagnostic.

This script does not refit gravity models and is not part of the publication
pipeline.  It compares the adopted MC32 radial baryonic target percentiles
with a 100-draw target ensemble generated from the same source-driven
quadrature envelope, seed, knots, and log-radius correlation model.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
OUT = ROOT / "outputs"
sys.path.insert(0, str(SCRIPTS))

import build_fig3b_mc32_stochastic_baryons as mc32  # noqa: E402


def write_rows(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    envelope = mc32.read_table(OUT / "fig3b_mc20_true3d_baryonic_mass_envelope.csv")
    radius = envelope["R_kpc"]
    low = envelope["Baryonic_quadrature_low_kms"]
    high = envelope["Baryonic_quadrature_high_kms"]

    original_n = mc32.N_DRAWS
    mc32.N_DRAWS = 100
    draws = mc32.generate_targets(radius, low, high)
    values = np.asarray([target for _label, target, _q in draws], dtype=float)
    percentiles = np.percentile(values, [5, 16, 50, 84, 95], axis=0)

    adopted = mc32.read_table(OUT / "fig3b_mc32_stochastic_target_percentiles.csv")
    rows = []
    for i, rr in enumerate(radius):
        rows.append(
            [
                f"{rr:.9g}",
                *[f"{value:.9g}" for value in percentiles[:, i]],
                f"{adopted['Baryonic_target_p5'][i]:.9g}",
                f"{adopted['Baryonic_target_p16'][i]:.9g}",
                f"{adopted['Baryonic_target_p50'][i]:.9g}",
                f"{adopted['Baryonic_target_p84'][i]:.9g}",
                f"{adopted['Baryonic_target_p95'][i]:.9g}",
                f"{percentiles[1, i] - adopted['Baryonic_target_p16'][i]:.9g}",
                f"{percentiles[2, i] - adopted['Baryonic_target_p50'][i]:.9g}",
                f"{percentiles[3, i] - adopted['Baryonic_target_p84'][i]:.9g}",
            ]
        )

    percentile_path = OUT / "internal_mc100_baryonic_target_percentiles.csv"
    write_rows(
        percentile_path,
        [
            "R_kpc",
            "MC100_p5",
            "MC100_p16",
            "MC100_p50",
            "MC100_p84",
            "MC100_p95",
            "MC32_p5",
            "MC32_p16",
            "MC32_p50",
            "MC32_p84",
            "MC32_p95",
            "delta_p16_MC100_minus_MC32",
            "delta_p50_MC100_minus_MC32",
            "delta_p84_MC100_minus_MC32",
        ],
        rows,
    )

    summary_rows: list[list[object]] = [
        ["n_draws_mc100", 100],
        ["n_draws_mc32", original_n],
        ["seed", mc32.SEED],
        ["logR_correlation_length", mc32.LOGR_CORRELATION_LENGTH],
    ]
    for label, diff in [
        ("delta_p16", percentiles[1] - adopted["Baryonic_target_p16"]),
        ("delta_p50", percentiles[2] - adopted["Baryonic_target_p50"]),
        ("delta_p84", percentiles[3] - adopted["Baryonic_target_p84"]),
    ]:
        abs_diff = np.abs(diff)
        idx = int(np.argmax(abs_diff))
        summary_rows.extend(
            [
                [f"{label}_median_abs_kms", f"{np.median(abs_diff):.9g}"],
                [f"{label}_p95_abs_kms", f"{np.percentile(abs_diff, 95):.9g}"],
                [f"{label}_max_abs_kms", f"{abs_diff[idx]:.9g}"],
                [f"{label}_max_abs_R_kpc", f"{radius[idx]:.9g}"],
            ]
        )

    summary_path = OUT / "internal_mc100_baryonic_target_summary.csv"
    write_rows(summary_path, ["quantity", "value"], summary_rows)
    print(f"wrote {percentile_path}")
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()

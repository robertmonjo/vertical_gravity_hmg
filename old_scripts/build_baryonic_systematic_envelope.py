"""Build the radial baryonic envelope used by the publication MC32 analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
MASS_SCALE_LOW = 0.70
MASS_SCALE_HIGH = 1.10
MASS_TAPER_INNER_KPC = 20.0
MASS_TAPER_OUTER_KPC = 100.0


def read_table(path: Path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def smoothstep(values):
    values = np.clip(np.asarray(values, dtype=float), 0.0, 1.0)
    return values * values * (3.0 - 2.0 * values)


def main():
    radial = read_table(OUT / "fig3b_mc20_true3d_radial_percentiles.csv")
    radius = radial["R_kpc"]
    center = radial["Baryonic_baseline_p50"]
    branch_low = radial["Baryonic_baseline_min"].copy()
    branch_high = radial["Baryonic_baseline_max"].copy()

    hybrid_path = OUT / "fig2_hybrid_baryonic_vn.csv"
    if hybrid_path.exists():
        hybrid = read_table(hybrid_path)
        hybrid_speed = np.interp(radius, hybrid["R_kpc"], hybrid["vN_kms"])
        branch_low = np.minimum(branch_low, hybrid_speed)
        branch_high = np.maximum(branch_high, hybrid_speed)

    author_sigma_low = np.maximum(center - branch_low, 0.0)
    author_sigma_high = np.maximum(branch_high - center, 0.0)
    taper = smoothstep(
        (radius - MASS_TAPER_INNER_KPC)
        / (MASS_TAPER_OUTER_KPC - MASS_TAPER_INNER_KPC)
    )
    mass_sigma_low = taper * center * (1.0 - np.sqrt(MASS_SCALE_LOW))
    mass_sigma_high = taper * center * (np.sqrt(MASS_SCALE_HIGH) - 1.0)
    low = center - np.sqrt(author_sigma_low**2 + mass_sigma_low**2)
    high = center + np.sqrt(author_sigma_high**2 + mass_sigma_high**2)

    output = OUT / "fig3b_mc20_true3d_baryonic_mass_envelope.csv"
    np.savetxt(
        output,
        np.column_stack(
            [
                radius,
                np.maximum(low, 0.0),
                high,
                branch_low,
                branch_high,
                taper,
            ]
        ),
        delimiter=",",
        header=(
            "R_kpc,Baryonic_quadrature_low_kms,"
            "Baryonic_quadrature_high_kms,Author_branch_low_kms,"
            "Author_branch_high_kms,Mass_uncertainty_taper"
        ),
        comments="",
    )

    metadata = OUT / "fig3b_mc20_true3d_mass_envelope_metadata.csv"
    with metadata.open("w", encoding="utf-8") as handle:
        handle.write("quantity,value\n")
        handle.write(f"mass_scale_low,{MASS_SCALE_LOW:.8g}\n")
        handle.write(f"mass_scale_high,{MASS_SCALE_HIGH:.8g}\n")
        handle.write(f"mass_taper_inner_kpc,{MASS_TAPER_INNER_KPC:.8g}\n")
        handle.write(f"mass_taper_outer_kpc,{MASS_TAPER_OUTER_KPC:.8g}\n")
        handle.write(
            "combination,quadrature_author_branch_spread_plus_"
            "radially_tapered_total_mass_uncertainty\n"
        )
        handle.write(
            "radial_velocity_scaling,"
            "sqrt(M_b/M_ref)_applied_as_uncertainty_component\n"
        )
    print(f"wrote {output}")
    print(f"wrote {metadata}")


if __name__ == "__main__":
    main()

import math
from pathlib import Path

import numpy as np

import reproduce_fig1_fit as rf
from run_comparisons import R_SUN, bulge_accel_components, bulge_potential, parse_tex_tables


OUT = Path(__file__).resolve().parent / "outputs"


def set_stellar_flare_factor(factor):
    def stellar_density(R, z, thin, scale=1.0):
        if thin:
            rho_sun_pc3, rb, houter, hz_sun, aflare = 0.045, 7.46, 2.08, 0.39, 0.027 * factor
        else:
            rho_sun_pc3, rb, houter, hz_sun, aflare = 0.00525, 7.31, 1.47, 0.85, 0.057 * factor
        rho_sun = scale * rho_sun_pc3 * 1e9
        hz = hz_sun * np.exp(aflare * (R - R_SUN))
        sigma_sun = 2.0 * hz_sun * rho_sun
        sigma_b = sigma_sun * math.exp((R_SUN - rb) / houter)
        sigma = np.where(R <= rb, sigma_b, sigma_b * np.exp(-(R - rb) / houter))
        return sigma / (2.0 * hz) * np.exp(-np.abs(z) / hz)

    rf.stellar_density = stellar_density


def fit_einasto_for_variant(rot, vert, flare_factor, gas_scale):
    set_stellar_flare_factor(flare_factor)
    thin_g = rf.component_grid("thin")
    thick_g = rf.component_grid("thick")
    gas_g = rf.component_grid("gas")
    thin = rf.component_predictions(rot, vert, thin_g)
    thick = rf.component_predictions(rot, vert, thick_g)
    gas = rf.component_predictions(rot, vert, gas_g)

    Rrot = np.array([r["R_kpc"] for r in rot])
    Rv = np.array([r["R_kpc"] for r in vert])
    zv = np.array([r["z_kpc"] for r in vert])
    bR, _ = bulge_accel_components(Rrot, np.zeros_like(Rrot))
    v2_b = np.maximum(Rrot * np.abs(bR), 0.0)
    ph_b = bulge_potential(np.sqrt(Rv * Rv + zv * zv)) - bulge_potential(Rv)
    gas_bulge = (gas_scale * gas[0] + v2_b, gas_scale * gas[1] + ph_b)

    res, _ = rf.fit_cdm_model("einasto", (rot, vert, thin, thick, gas_bulge))
    vc, ph = rf.model_arrays_cdm(rot, vert, thin, thick, gas_bulge, "einasto", res.x)
    chi_nu = rf.paper_style_chi2_nu(rot, vert, {"Einasto": (vc, ph)})["Einasto"]
    return chi_nu, res.fun, res.x


def main():
    rot, vert = parse_tex_tables()
    rows = []
    variants = (
        (1.0, 1.0),
        (1.0, 1.36),
        (1.0, 2.0),
        (0.0, 1.0),
        (0.0, 2.0),
        (-1.0, 2.0),
    )
    for flare_factor, gas_scale in variants:
            chi_nu, objective, theta = fit_einasto_for_variant(rot, vert, flare_factor, gas_scale)
            rows.append((flare_factor, gas_scale, chi_nu, objective, *theta))
            print(
                f"flare={flare_factor:+.2f} gas={gas_scale:.2f} "
                f"chi2_nu={chi_nu:.3f} theta={theta}"
            )

    OUT.mkdir(exist_ok=True)
    path = OUT / "cdm_gap_diagnostics.csv"
    with path.open("w", encoding="utf-8") as f:
        f.write("flare_factor,gas_scale,chi2_nu,objective,thin_scale,thick_scale,logrho,logrs,alpha\n")
        for row in rows:
            f.write(",".join(f"{x:.8g}" for x in row) + "\n")
    print(path)


if __name__ == "__main__":
    main()

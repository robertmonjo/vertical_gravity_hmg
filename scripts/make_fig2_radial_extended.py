import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from reproduce_fig1_fit import (
    C_KMS,
    GAS_SCALE,
    HMG_S_R_FIT,
    HMG_S_Z_FIT,
    MOND_FIT_PARAMS,
    PAPER_TOTAL_PARAMS,
    T0_KPC_PER_KMS,
    cached_arrays,
    component_grid,
    component_predictions,
    hmg_angular_q_from_x,
    model_arrays_cdm,
    model_arrays_hmg,
    model_arrays_mond_proxy,
    stvg_effective_grid,
)
from run_comparisons import FIG_DIR, G, bulge_accel_components, parse_tex_tables


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
EXT = ROOT / "data" / "external"

NFW_THETA = np.array([1.1850782, 1.0224564, -0.37468182, 0.78071171])
EINASTO_THETA = np.array([1.1738783, 1.0169669, -0.26358025, 0.84646772, 1.0])
HMG_EPSILON_R = 436.6754547678551
HMG_EPSILON_Z = math.sqrt(1.0 / 6.0)
STVG_THETA = np.array(
    [
        PAPER_TOTAL_PARAMS["STVG"]["thin"],
        PAPER_TOTAL_PARAMS["STVG"]["thick"],
        PAPER_TOTAL_PARAMS["STVG"]["alpha"],
        PAPER_TOTAL_PARAMS["STVG"]["mu"],
    ]
)


def btf_velocity(mbar_msun, a0_m_s2):
    g_si = 6.67430e-11
    msun_kg = 1.98847e30
    return (g_si * mbar_msun * msun_kg * a0_m_s2) ** 0.25 / 1000.0


def mass_to_vcirc(m_msun, r_kpc):
    return math.sqrt(G * m_msun / r_kpc)


def m200_to_r200(m200_msun, h0_km_s_mpc=70.0):
    h0 = h0_km_s_mpc / 1000.0
    rho_crit = 3.0 * h0 * h0 / (8.0 * math.pi * G)
    return (3.0 * m200_msun / (4.0 * math.pi * 200.0 * rho_crit)) ** (1.0 / 3.0)


def write_complementary_observations():
    OUT.mkdir(exist_ok=True)
    path = OUT / "fig2_complementary_observations.csv"
    rows = []

    q1 = load_two_column(EXT / "mcgaugh2018_RCQ1.dat")
    q4 = load_two_column(EXT / "mcgaugh2018_RCQ4.dat")
    for label, arr in [("McClureDickey2016_Q1_terminal", q1), ("McClureDickey2007_Q4_terminal", q4)]:
        if arr is not None:
            for r, vc, sig, n in bin_terminal_velocities(arr):
                rows.append((label + "_binned_dispersion", r, vc, sig, f"terminal_velocity_binned_n{int(n)}"))

    gaia = load_mcgaugh2019_gaia_adjusted()
    if gaia is not None:
        for r, vorig, vc, sig in gaia:
            rows.append(("Eilers2019_original_Gaia", r, vorig, sig, "direct_rotation_points"))
            rows.append(("Eilers2019_McGaugh2019_Gaia_adjusted", r, vc, sig, "direct_rotation_points"))

    mcgaugh_model = load_mcgaugh2018_model_line()
    if mcgaugh_model is not None:
        for r, vc in mcgaugh_model:
            rows.append(("McGaugh2018_precise_MW_model_line", r, vc, np.nan, "published_model_line"))

    portail = load_mcgaugh2019_portail_inner()
    if portail is not None:
        for r, vc in portail:
            rows.append(("Portail2017_inner_bulge_bar", r, vc, np.nan, "inner_bulge_bar_model"))

    rows.append(("Reid2019_solar", 8.15, 236.0, 7.0, "direct_rotation_summary"))
    rows.append(("Watkins2019_M39p5", 39.5, mass_to_vcirc(0.42e12, 39.5), 0.5 * mass_to_vcirc(0.42e12, 39.5) * 0.065e12 / 0.42e12, "enclosed_mass"))

    bird_enclosed = [
        ("Bird2022_KG_Jeans_M73", 73.0, 4.3e11, math.sqrt(0.95**2 + 0.6**2) * 1e11),
        ("Bird2022_BHB_Jeans_M52", 52.0, 4.1e11, math.sqrt(1.2**2 + 0.6**2) * 1e11),
        ("Bird2022_KG_TME_M73", 73.0, 4.3e11, math.sqrt(1.1**2 + 0.6**2) * 1e11),
        ("Bird2022_BHB_TME_M52", 52.0, 3.6e11, math.sqrt(1.6**2 + 0.5**2) * 1e11),
    ]
    for label, radius, mass, sigma_mass in bird_enclosed:
        vc = mass_to_vcirc(mass, radius)
        sigma = 0.5 * vc * sigma_mass / mass
        rows.append((label, radius, vc, sigma, "enclosed_mass"))

    for label, mass, sig_minus, sig_plus, rvir in [
        ("Bird2022_KG_Jeans_M200", 0.55e12, math.sqrt(0.11**2 + 0.083**2) * 1e12, math.sqrt(0.15**2 + 0.083**2) * 1e12, 173.0),
        ("Bird2022_BHB_Jeans_M200", 1.00e12, math.sqrt(0.33**2 + 0.15**2) * 1e12, math.sqrt(0.67**2 + 0.15**2) * 1e12, 211.0),
        ("Bird2022_KG_TME_M200", 0.46e12, 0.040e12, 0.043e12, 162.0),
        ("Bird2022_BHB_TME_M200", 0.67e12, 0.14e12, 0.21e12, 185.0),
    ]:
        vc = mass_to_vcirc(mass, rvir)
        sigma = 0.5 * vc * 0.5 * (sig_minus + sig_plus) / mass
        rows.append((label, rvir, vc, sigma, "virial_mass_m200"))

    with path.open("w", encoding="utf-8") as f:
        f.write("label,R_kpc,vc_kms,sigma_kms,kind\n")
        for row in rows:
            f.write(f"{row[0]},{row[1]:.8g},{row[2]:.8g},{row[3]:.8g},{row[4]}\n")
    return path


def load_two_column(path):
    if not path.exists():
        return None
    return np.loadtxt(path, comments="#", dtype=float)


def load_mcgaugh2019_section(marker, ncols):
    path = EXT / "mcgaugh2019_MW2019Fig3.dat"
    if not path.exists():
        return None
    rows = []
    active = False
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if marker in line:
                active = True
                continue
            if not active:
                continue
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                if rows:
                    break
                continue
            parts = stripped.split()
            if len(parts) >= ncols:
                rows.append([float(x) for x in parts[:ncols]])
    return np.array(rows, dtype=float) if rows else None


def load_mcgaugh2019_gaia_adjusted():
    return load_mcgaugh2019_section("Gaia data", 4)


def load_mcgaugh2018_model_line():
    return load_mcgaugh2019_section("model line", 2)


def load_mcgaugh2019_portail_inner():
    return load_mcgaugh2019_section("Inner 2.2 kpc box", 2)


def bin_terminal_velocities(arr, bin_width=0.15, min_count=3):
    if arr is None or len(arr) == 0:
        return np.empty((0, 4))
    r = arr[:, 0]
    v = arr[:, 1]
    edges = np.arange(np.floor(r.min() / bin_width) * bin_width, r.max() + 2 * bin_width, bin_width)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (r >= lo) & (r < hi)
        if int(mask.sum()) < min_count:
            continue
        rr = r[mask]
        vv = v[mask]
        sigma = float(np.std(vv, ddof=1)) if len(vv) > 1 else 0.0
        # The original compiled files do not provide per-point uncertainties.
        # Use intra-bin dispersion as an empirical terminal-velocity scatter
        # and impose a small floor to avoid pretending perfect precision.
        sigma = max(sigma, 3.0)
        rows.append((float(np.mean(rr)), float(np.mean(vv)), sigma, float(mask.sum())))
    return np.array(rows, dtype=float)


def hmg_epsilon_radial_curve(r_line, v2_n):
    v_n = np.sqrt(np.maximum(v2_n, 1e-12))
    g_n = np.maximum(v2_n / r_line, 1e-12)
    v_h = r_line / T0_KPC_PER_KMS
    x_r = np.sqrt(2.0) * v_n / (HMG_EPSILON_R * v_h)
    q_r = hmg_angular_q_from_x(x_r)
    extra = 2.0 * C_KMS / T0_KPC_PER_KMS * q_r
    f_r = np.sqrt(1.0 + extra / g_n)
    return np.sqrt(np.maximum(f_r * v2_n, 0.0))


def build_extended_models():
    rot, vert = parse_tex_tables()
    r_line = np.geomspace(1.0, 800.0, 280)
    rot_line = [
        {
            "R_kpc": float(r),
            "vc_kms": 0.0,
            "sigma_obs_kms": 1.0,
            "sigma_total_kms": 1.0,
        }
        for r in r_line
    ]
    vert_dummy = [{"R_kpc": 8.178, "z_kpc": 0.0, "Phi_kms2": 0.0, "sigma_Phi_kms2": 1.0, "sigma_z_kpc": 0.0}]

    print("building component grids")
    thin_g = component_grid("thin")
    thick_g = component_grid("thick")
    gas_g = component_grid("gas")
    bulge_g = component_grid("bulge")

    print("precomputing extended radial components")
    thin = cached_arrays("fig2_component_thin_radial_1_800", lambda: component_predictions(rot_line, vert_dummy, thin_g))
    thick = cached_arrays("fig2_component_thick_radial_1_800", lambda: component_predictions(rot_line, vert_dummy, thick_g))
    gas = cached_arrays("fig2_component_gas_radial_1_800", lambda: component_predictions(rot_line, vert_dummy, gas_g))

    bR, _ = bulge_accel_components(r_line, np.zeros_like(r_line))
    gas_bulge = (GAS_SCALE * gas[0] + np.maximum(r_line * np.abs(bR), 0.0), GAS_SCALE * gas[1])

    print("computing models without refit")
    stvg = cached_arrays(
        "fig2_stvg_radial_1_800_with_bulge",
        lambda: stvg_effective_grid(
            rot_line,
            vert_dummy,
            [thin_g, thick_g, gas_g, bulge_g],
            [
                STVG_THETA[0],
                STVG_THETA[1],
                GAS_SCALE,
                1.0,
            ],
            STVG_THETA[2],
            STVG_THETA[3],
        ),
    )

    models = {
        "Simple MOND": model_arrays_mond_proxy(
            rot_line,
            vert_dummy,
            thin,
            thick,
            gas_bulge,
            "simple",
            MOND_FIT_PARAMS["Simple MOND"]["thin"],
            MOND_FIT_PARAMS["Simple MOND"]["thick"],
        )[0],
        "Standard MOND": model_arrays_mond_proxy(
            rot_line,
            vert_dummy,
            thin,
            thick,
            gas_bulge,
            "standard",
            MOND_FIT_PARAMS["Standard MOND"]["thin"],
            MOND_FIT_PARAMS["Standard MOND"]["thick"],
        )[0],
        "RAR MOND": model_arrays_mond_proxy(
            rot_line,
            vert_dummy,
            thin,
            thick,
            gas_bulge,
            "rar",
            MOND_FIT_PARAMS["RAR MOND"]["thin"],
            MOND_FIT_PARAMS["RAR MOND"]["thick"],
        )[0],
        "STVG": stvg[0],
        "CDM NFW": model_arrays_cdm(rot_line, vert_dummy, thin, thick, gas_bulge, "nfw", NFW_THETA)[0],
        "CDM Einasto": model_arrays_cdm(rot_line, vert_dummy, thin, thick, gas_bulge, "einasto", EINASTO_THETA)[0],
        "HMG anisotropic": model_arrays_hmg(rot_line, vert_dummy, thin, thick, gas_bulge)[0],
        "HMG epsilon": hmg_epsilon_radial_curve(r_line, thin[0] + thick[0] + gas_bulge[0]),
    }
    return rot, r_line, models


def write_curves(r_line, models):
    OUT.mkdir(exist_ok=True)
    path = OUT / "fig2_extended_radial_curves.csv"
    with path.open("w", encoding="utf-8") as f:
        f.write("R_kpc," + ",".join(models) + "\n")
        for i, r in enumerate(r_line):
            f.write(f"{r:.8g}," + ",".join(f"{models[name][i]:.8g}" for name in models) + "\n")
    return path


def load_environment_hmg(r_line):
    path = OUT / "fig2_hmg_environment_curve.csv"
    if not path.exists():
        return None
    data = np.genfromtxt(path, delimiter=",", names=True)
    return np.interp(r_line, data["R_kpc"], data["vc_HMG_environment"])


def plot_fig2(rot, r_line, models):
    styles = {
        "Simple MOND": ("#32cd32", "-.", 2.2),
        "Standard MOND": ("#00bfff", "-.", 2.2),
        "RAR MOND": ("#4169e1", "-.", 2.2),
        "STVG": ("#9a32cd", ":", 2.45),
        "CDM NFW": ("#ff8c00", "--", 2.55),
        "CDM Einasto": ("#e41a1c", "--", 2.55),
        "HMG anisotropic": ("#238b45", "-", 3.0),
        "HMG epsilon": ("#005a32", (0, (6, 2, 1.5, 2)), 2.8),
    }
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 15,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 8.2,
        }
    )

    fig, ax = plt.subplots(figsize=(11.4, 7.9))
    ax.set_xscale("log")
    ax.set_xlim(1.0, 800.0)
    ax.set_ylim(55.0, 285.0)

    # Weak-lensing analogue for isolated galaxies with Milky-Way-like baryonic mass.
    v_wl_mid = btf_velocity(6.0e10, 1.63e-10)
    v_wl_low = btf_velocity(5.0e10, (1.63 - 0.23) * 1e-10)
    v_wl_high = btf_velocity(8.0e10, (1.63 + 0.23) * 1e-10)
    wl = ax.fill_between(
        [80.0, 800.0],
        [v_wl_low, v_wl_low],
        [v_wl_high, v_wl_high],
        color="#b2df8a",
        alpha=0.24,
        label="MW-mass weak-lensing analogue",
        zorder=0,
    )
    ax.axvspan(650.0, 800.0, color="0.85", alpha=0.35, lw=0, zorder=0)
    ax.text(770.0, 70.0, "M31 / Local Group\nnot MW-only", ha="right", va="bottom", fontsize=9.5, color="0.25")

    r_obs = np.array([row["R_kpc"] for row in rot])
    vc_obs = np.array([row["vc_kms"] for row in rot])
    sig_obs = np.array([row["sigma_total_kms"] for row in rot])
    ax.errorbar(r_obs, vc_obs, yerr=sig_obs, fmt="o", ms=4.0, color="black", ecolor="black", lw=1.0, label="Wang et al. 2026 RC")
    cepheid_path = ROOT / "data" / "feng2026_cepheid_rotation_curve.csv"
    if cepheid_path.exists():
        cep = np.genfromtxt(cepheid_path, delimiter=",", names=True, dtype=None, encoding="utf-8")
        ax.errorbar(
            cep["R_kpc"],
            cep["vc_kms"],
            yerr=cep["sigma_kms"],
            fmt="h",
            ms=5.0,
            mfc="#f781bf",
            mec="#7a0177",
            ecolor="#7a0177",
            alpha=0.88,
            lw=0.9,
            label="Feng et al. 2026 Cepheids",
        )

    # Additional original-source data identified from the Wikipedia/Commons
    # Milky-Way rotation-curve bibliography. These are not refit constraints.
    q1 = load_two_column(EXT / "mcgaugh2018_RCQ1.dat")
    q4 = load_two_column(EXT / "mcgaugh2018_RCQ4.dat")
    if q1 is not None:
        q1b = bin_terminal_velocities(q1)
        ax.errorbar(
            q1b[:, 0],
            q1b[:, 1],
            yerr=q1b[:, 2],
            fmt="o",
            ms=3.0,
            mfc="#1b9e77",
            mec="#006d2c",
            ecolor="#006d2c",
            alpha=0.82,
            lw=0.7,
            label="McClure-Dickey 2016 Q1 HI binned",
        )
    if q4 is not None:
        q4b = bin_terminal_velocities(q4)
        ax.errorbar(
            q4b[:, 0],
            q4b[:, 1],
            yerr=q4b[:, 2],
            fmt="o",
            ms=3.0,
            mfc="#d95f02",
            mec="#8c2d04",
            ecolor="#8c2d04",
            alpha=0.82,
            lw=0.7,
            label="McClure-Dickey 2007 Q4 HI binned",
        )

    gaia = load_mcgaugh2019_gaia_adjusted()
    if gaia is not None:
        ax.errorbar(
            gaia[:, 0],
            gaia[:, 1],
            yerr=gaia[:, 3],
            fmt="x",
            ms=3.4,
            color="0.35",
            ecolor="0.55",
            alpha=0.55,
            lw=0.6,
            label="Eilers et al. 2019 Gaia original",
        )
        ax.errorbar(
            gaia[:, 0],
            gaia[:, 2],
            yerr=gaia[:, 3],
            fmt="s",
            ms=3.6,
            mfc="#80cdc1",
            mec="#01665e",
            ecolor="#01665e",
            alpha=0.82,
            lw=0.7,
            label="Eilers/McGaugh 2019 Gaia points",
        )

    mcgaugh_model = load_mcgaugh2018_model_line()
    if mcgaugh_model is not None:
        ax.plot(
            mcgaugh_model[:, 0],
            mcgaugh_model[:, 1],
            color="0.25",
            lw=1.1,
            alpha=0.55,
            label="McGaugh 2018 MOND MW model",
        )

    portail = load_mcgaugh2019_portail_inner()
    if portail is not None:
        ax.plot(
            portail[:, 0],
            portail[:, 1],
            color="#984ea3",
            lw=1.8,
            alpha=0.82,
            label="Portail et al. 2017 inner bar",
        )
    ax.errorbar(
        [8.15],
        [236.0],
        yerr=[7.0],
        fmt="*",
        ms=9,
        mfc="#fee08b",
        mec="#8c510a",
        ecolor="#8c510a",
        lw=1.0,
        label=r"Reid et al. 2019 $R_0,\Theta_0$",
    )

    m100 = 6.07e11
    dm100 = math.sqrt(0.29**2 + 1.21**2) * 1e11
    v100 = mass_to_vcirc(m100, 100.0)
    dv100 = 0.5 * v100 * dm100 / m100
    ax.errorbar(
        [100.0],
        [v100],
        xerr=[[0.0], [0.0]],
        yerr=[[dv100], [dv100]],
        fmt="s",
        ms=6,
        mfc="white",
        mec="black",
        ecolor="black",
        lw=1.0,
        label=r"Deason et al. 2021 $M(<100\,{\rm kpc})$",
    )

    r200 = 220.0
    dr200 = 30.0
    m200 = 1.17e12
    dm200 = 0.18e12
    v200 = mass_to_vcirc(m200, r200)
    dv200 = 0.5 * v200 * math.sqrt((dm200 / m200) ** 2 + (dr200 / r200) ** 2)
    ax.errorbar(
        [r200],
        [v200],
        xerr=[[dr200], [dr200]],
        yerr=[[dv200], [dv200]],
        fmt="D",
        ms=6,
        mfc="white",
        mec="0.25",
        ecolor="0.25",
        lw=1.0,
        label=r"MW satellite/virial scale",
    )

    v39 = mass_to_vcirc(0.42e12, 39.5)
    dv39 = 0.5 * v39 * 0.065e12 / 0.42e12
    ax.errorbar(
        [39.5],
        [v39],
        yerr=[dv39],
        fmt="v",
        ms=6.5,
        mfc="white",
        mec="#542788",
        ecolor="#542788",
        lw=1.0,
        label=r"Watkins et al. 2019 $M(<39.5\,{\rm kpc})$",
    )

    for label, radius, mass, sigma_mass, color, marker in [
        (r"Bird 2022 KG Jeans $M(<73)$", 73.0, 4.3e11, math.sqrt(0.95**2 + 0.6**2) * 1e11, "#b2182b", "o"),
        (r"Bird 2022 BHB Jeans $M(<52)$", 52.0, 4.1e11, math.sqrt(1.2**2 + 0.6**2) * 1e11, "#2166ac", "s"),
        (r"Bird 2022 KG TME $M(<73)$", 73.0, 4.3e11, math.sqrt(1.1**2 + 0.6**2) * 1e11, "#ef8a62", "o"),
        (r"Bird 2022 BHB TME $M(<52)$", 52.0, 3.6e11, math.sqrt(1.6**2 + 0.5**2) * 1e11, "#67a9cf", "s"),
    ]:
        v = mass_to_vcirc(mass, radius)
        dv = 0.5 * v * sigma_mass / mass
        ax.errorbar(
            [radius],
            [v],
            yerr=[dv],
            fmt=marker,
            ms=5.6,
            mfc="white",
            mec=color,
            ecolor=color,
            lw=1.0,
            label=label,
        )

    for label, mass, sig_minus, sig_plus, rvir, drvir, color, marker in [
        (r"Bird 2022 KG Jeans $M_{200}$", 0.55e12, math.sqrt(0.11**2 + 0.083**2) * 1e12, math.sqrt(0.15**2 + 0.083**2) * 1e12, 173.0, 13.0, "#b2182b", "^"),
        (r"Bird 2022 BHB Jeans $M_{200}$", 1.00e12, math.sqrt(0.33**2 + 0.15**2) * 1e12, math.sqrt(0.67**2 + 0.15**2) * 1e12, 211.0, 38.0, "#2166ac", "^"),
        (r"Bird 2022 KG TME $M_{200}$", 0.46e12, 0.040e12, 0.043e12, 162.0, 5.0, "#ef8a62", "P"),
        (r"Bird 2022 BHB TME $M_{200}$", 0.67e12, 0.14e12, 0.21e12, 185.0, 17.0, "#67a9cf", "P"),
    ]:
        vvir = mass_to_vcirc(mass, rvir)
        dv = 0.5 * vvir * math.sqrt((0.5 * (sig_minus + sig_plus) / mass) ** 2 + (drvir / rvir) ** 2)
        ax.errorbar(
            [rvir],
            [vvir],
            xerr=[drvir],
            yerr=[dv],
            fmt=marker,
            ms=6.2,
            mfc="white",
            mec=color,
            ecolor=color,
            lw=1.0,
            label=label,
        )

    wang_m_min, wang_m_max = 0.5e12, 2.0e12
    wang_r_min, wang_r_max = m200_to_r200(wang_m_min), m200_to_r200(wang_m_max)
    wang_v_min = mass_to_vcirc(wang_m_min, wang_r_min)
    wang_v_max = mass_to_vcirc(wang_m_max, wang_r_max)
    ax.plot(
        [wang_r_min, wang_r_max],
        [wang_v_min, wang_v_max],
        color="#4d4d4d",
        lw=5.0,
        alpha=0.18,
        solid_capstyle="round",
        label=r"Wang et al. 2020 $M_{200}$ review range",
    )

    for name, y in models.items():
        color, ls, lw = styles[name]
        label = name
        if name == "HMG anisotropic":
            label = rf"HMG anisotropic ($s_R={HMG_S_R_FIT:.3f}$, $s_Z={HMG_S_Z_FIT:.2f}$)"
        elif name == "HMG epsilon":
            label = rf"HMG $\epsilon$ physical ($\epsilon_R={HMG_EPSILON_R:.0f}$, $\epsilon_Z=\sqrt{{1/6}}$)"
        ax.plot(r_line, y, color=color, linestyle=ls, lw=lw, label=label)

    ax.text(
        95,
        v_wl_high + 4,
        rf"weak-lensing BTFR analogue: $v_f\simeq{v_wl_mid:.0f}$ km s$^{{-1}}$",
        color="#33691e",
        fontsize=9.5,
    )
    ax.set_xlabel(r"$R$ [kpc]")
    ax.set_ylabel(r"$v_c$ [km s$^{-1}$]")
    ax.set_xticks([1, 3, 10, 30, 100, 300, 800])
    ax.set_xticklabels(["1", "3", "10", "30", "100", "300", "800"])
    ax.grid(True, which="major", color="0.88", lw=0.8)
    ax.grid(True, which="minor", color="0.93", lw=0.5)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.992),
        ncol=4,
        frameon=False,
        handlelength=2.6,
        columnspacing=0.9,
        labelspacing=0.45,
    )
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.105, top=0.805)
    path = FIG_DIR / "fig2_extended_radial_hmg.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def main():
    rot, r_line, models = build_extended_models()
    csv_path = write_curves(r_line, models)
    obs_path = write_complementary_observations()
    fig_path = plot_fig2(rot, r_line, models)
    print(f"wrote {csv_path}")
    print(f"wrote {obs_path}")
    print(f"wrote {fig_path}")


if __name__ == "__main__":
    main()

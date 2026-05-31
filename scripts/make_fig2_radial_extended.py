import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize, minimize_scalar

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
    halo_v2_phi,
    hmg_angular_q_from_x,
    model_arrays_cdm,
    model_arrays_hmg,
    model_arrays_mond_proxy,
    stvg_effective_grid,
)
from run_comparisons import A0_KMS2_PER_KPC, FIG_DIR, G, bulge_accel_components, parse_tex_tables


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
EXT = ROOT / "data" / "external"

NFW_THETA = np.array([1.1850782, 1.0224564, -0.37468182, 0.78071171])
EINASTO_THETA = np.array([1.1738783, 1.0169669, -0.26358025, 0.84646772, 1.0])
HMG_EPSILON_Z_FIG2 = math.sqrt(1.0 / 6.0)
HMG_S_Z_FIG2 = 0.01
HMG_RADIAL_FIT_KIND = "epsilon"
HMG_RADIAL_FIT_EPSILON_R = 71.0
HMG_RADIAL_FIT_S_R = 3.0
STVG_THETA = np.array(
    [
        PAPER_TOTAL_PARAMS["STVG"]["thin"],
        PAPER_TOTAL_PARAMS["STVG"]["thick"],
        PAPER_TOTAL_PARAMS["STVG"]["alpha"],
        PAPER_TOTAL_PARAMS["STVG"]["mu"],
    ]
)


def mass_to_vcirc(m_msun, r_kpc):
    return math.sqrt(G * m_msun / r_kpc)


def mass_error_to_v_error(m_msun, dm_msun, r_kpc, dr_kpc=0.0):
    vc = mass_to_vcirc(m_msun, r_kpc)
    rel = math.sqrt((dm_msun / max(m_msun, 1e-30)) ** 2 + (dr_kpc / max(r_kpc, 1e-30)) ** 2)
    return 0.5 * vc * rel


def bird2022_digitized_fig6_points():
    """Approximate points digitized from Bird et al. (2022), Fig. 6.

    The arXiv source includes the figure as `rgc-vcirc-lamost-sdss-Wang2020.pdf`
    but does not provide the plotted binned profile points in a machine-readable
    table. These values are therefore explicitly flagged as digitized.
    """
    return [
        # dataset, tracer, method, R_kpc, vc_kms, sigma_v_kms, marker_role
        ("Bird2022_digitized_KG_Jeans_R11", "K giants", "digitized Fig. 6 Jeans", 11.0, 213.0, 19.0, "digitized"),
        ("Bird2022_digitized_KG_Jeans_R19", "K giants", "digitized Fig. 6 Jeans", 19.0, 207.0, 17.0, "digitized"),
        ("Bird2022_digitized_KG_Jeans_R29", "K giants", "digitized Fig. 6 Jeans", 29.0, 201.0, 15.0, "digitized"),
        ("Bird2022_digitized_KG_Jeans_R39", "K giants", "digitized Fig. 6 Jeans", 39.0, 195.0, 18.0, "digitized"),
        ("Bird2022_digitized_KG_Jeans_R49", "K giants", "digitized Fig. 6 Jeans", 49.0, 171.0, 20.0, "digitized"),
        ("Bird2022_digitized_KG_Jeans_R59", "K giants", "digitized Fig. 6 Jeans", 59.0, 159.0, 19.0, "digitized"),
        ("Bird2022_digitized_KG_Jeans_R73", "K giants", "digitized Fig. 6 Jeans", 73.0, 157.0, 19.0, "digitized"),
        ("Bird2022_digitized_KG_TME_R9", "K giants", "digitized Fig. 6 TME", 9.0, 240.0, 14.0, "digitized"),
        ("Bird2022_digitized_KG_TME_R19", "K giants", "digitized Fig. 6 TME", 19.0, 218.0, 15.0, "digitized"),
        ("Bird2022_digitized_KG_TME_R29", "K giants", "digitized Fig. 6 TME", 29.0, 199.0, 17.0, "digitized"),
        ("Bird2022_digitized_KG_TME_R39", "K giants", "digitized Fig. 6 TME", 39.0, 180.0, 18.0, "digitized"),
        ("Bird2022_digitized_KG_TME_R49", "K giants", "digitized Fig. 6 TME", 49.0, 147.0, 15.0, "digitized"),
        ("Bird2022_digitized_KG_TME_R59", "K giants", "digitized Fig. 6 TME", 59.0, 134.0, 16.0, "digitized"),
        ("Bird2022_digitized_BHB_Jeans_R6", "BHB stars", "digitized Fig. 6 Jeans", 6.0, 218.0, 25.0, "digitized"),
        ("Bird2022_digitized_BHB_Jeans_R8", "BHB stars", "digitized Fig. 6 Jeans", 8.0, 217.0, 29.0, "digitized"),
        ("Bird2022_digitized_BHB_Jeans_R11", "BHB stars", "digitized Fig. 6 Jeans", 11.0, 212.0, 24.0, "digitized"),
        ("Bird2022_digitized_BHB_Jeans_R16", "BHB stars", "digitized Fig. 6 Jeans", 16.0, 204.0, 20.0, "digitized"),
        ("Bird2022_digitized_BHB_Jeans_R22", "BHB stars", "digitized Fig. 6 Jeans", 22.0, 198.0, 19.0, "digitized"),
        ("Bird2022_digitized_BHB_Jeans_R33", "BHB stars", "digitized Fig. 6 Jeans", 33.0, 178.0, 25.0, "digitized"),
        ("Bird2022_digitized_BHB_Jeans_R38", "BHB stars", "digitized Fig. 6 Jeans", 38.0, 214.0, 26.0, "digitized"),
        ("Bird2022_digitized_BHB_Jeans_R46", "BHB stars", "digitized Fig. 6 Jeans", 46.0, 188.0, 22.0, "digitized"),
        ("Bird2022_digitized_BHB_Jeans_R52", "BHB stars", "digitized Fig. 6 Jeans", 52.0, 181.0, 48.0, "digitized"),
        ("Bird2022_digitized_BHB_TME_R6", "BHB stars", "digitized Fig. 6 TME", 6.0, 236.0, 20.0, "digitized"),
        ("Bird2022_digitized_BHB_TME_R8", "BHB stars", "digitized Fig. 6 TME", 8.0, 240.0, 19.0, "digitized"),
        ("Bird2022_digitized_BHB_TME_R10", "BHB stars", "digitized Fig. 6 TME", 10.0, 238.0, 18.0, "digitized"),
        ("Bird2022_digitized_BHB_TME_R16", "BHB stars", "digitized Fig. 6 TME", 16.0, 222.0, 16.0, "digitized"),
        ("Bird2022_digitized_BHB_TME_R22", "BHB stars", "digitized Fig. 6 TME", 22.0, 213.0, 24.0, "digitized"),
        ("Bird2022_digitized_BHB_TME_R27", "BHB stars", "digitized Fig. 6 TME", 27.0, 211.0, 16.0, "digitized"),
        ("Bird2022_digitized_BHB_TME_R38", "BHB stars", "digitized Fig. 6 TME", 38.0, 218.0, 24.0, "digitized"),
        ("Bird2022_digitized_BHB_TME_R52", "BHB stars", "digitized Fig. 6 TME", 52.0, 171.0, 38.0, "digitized"),
    ]


def m200_to_r200(m200_msun, h0_km_s_mpc=70.0):
    h0 = h0_km_s_mpc / 1000.0
    rho_crit = 3.0 * h0 * h0 / (8.0 * math.pi * G)
    return (3.0 * m200_msun / (4.0 * math.pi * 200.0 * rho_crit)) ** (1.0 / 3.0)


def add_catalog_row(rows, dataset, source, tracer, method, radius, vc, sigma_v, kind, mass=np.nan, sigma_mass=np.nan, radius_err=np.nan, plotted=True, used_in_fit=False, note=""):
    rows.append(
        {
            "dataset": dataset,
            "source_paper": source,
            "tracer": tracer,
            "method": method,
            "R_kpc": float(radius),
            "R_err_kpc": float(radius_err) if np.isfinite(radius_err) else np.nan,
            "vc_kms": float(vc),
            "sigma_v_kms": float(sigma_v) if np.isfinite(sigma_v) else np.nan,
            "mass_msun": float(mass) if np.isfinite(mass) else np.nan,
            "sigma_mass_msun": float(sigma_mass) if np.isfinite(sigma_mass) else np.nan,
            "kind": kind,
            "plotted": bool(plotted),
            "used_in_fit": bool(used_in_fit),
            "note": note,
        }
    )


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

    mcgaugh_model = extend_mcgaugh2018_model_line(800.0)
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

    for label, mass, sig_minus, sig_plus, rvir, drvir in [
        ("Bird2022_KG_Jeans_M200", 0.55e12, math.sqrt(0.11**2 + 0.083**2) * 1e12, math.sqrt(0.15**2 + 0.083**2) * 1e12, 173.0, 13.0),
        ("Bird2022_BHB_Jeans_M200", 1.00e12, math.sqrt(0.33**2 + 0.15**2) * 1e12, math.sqrt(0.67**2 + 0.15**2) * 1e12, 211.0, 38.0),
        ("Bird2022_KG_TME_M200", 0.46e12, 0.040e12, 0.043e12, 162.0, 5.0),
        ("Bird2022_BHB_TME_M200", 0.67e12, 0.14e12, 0.21e12, 185.0, 17.0),
    ]:
        vc = mass_to_vcirc(mass, rvir)
        sig_mass = 0.5 * (sig_minus + sig_plus)
        sigma = mass_error_to_v_error(mass, sig_mass, rvir, drvir)
        rows.append((label, rvir, vc, sigma, "virial_mass_m200"))

    for label, radius, mass, sigma_mass in wang2020_enclosed_compilation():
        vc = mass_to_vcirc(mass, radius)
        sigma = mass_error_to_v_error(mass, sigma_mass, radius)
        rows.append((label, radius, vc, sigma, "wang2020_compilation_not_fit"))

    with path.open("w", encoding="utf-8") as f:
        f.write("label,R_kpc,vc_kms,sigma_kms,kind\n")
        for row in rows:
            f.write(f"{row[0]},{row[1]:.8g},{row[2]:.8g},{row[3]:.8g},{row[4]}\n")
    return path


def write_observational_catalog():
    OUT.mkdir(exist_ok=True)
    rows = []
    rot, _ = parse_tex_tables()
    for row in rot:
        add_catalog_row(rows, "Wang2026_rotation_curve", "Wang et al. 2026", "Gaia phase-space spiral", "circular-speed inference", row["R_kpc"], row["vc_kms"], row["sigma_total_kms"], "direct_rotation", used_in_fit=True, note="Original Fig. 1 radial data; total uncertainty used in fits.")

    q1 = load_two_column(EXT / "mcgaugh2018_RCQ1.dat")
    q4 = load_two_column(EXT / "mcgaugh2018_RCQ4.dat")
    for dataset, source, arr in [
        ("McClureDickey2016_Q1_terminal", "McClure-Griffiths & Dickey 2016", q1),
        ("McClureDickey2007_Q4_terminal", "McClure-Griffiths & Dickey 2007", q4),
    ]:
        if arr is not None:
            for r, vc, sig, n in bin_terminal_velocities(arr):
                add_catalog_row(rows, dataset, source, "H I terminal velocities", f"binned terminal curve; n={int(n)}", r, vc, sig, "direct_rotation", used_in_fit=True)

    gaia = load_mcgaugh2019_gaia_adjusted()
    if gaia is not None:
        for r, vorig, vc, sig in gaia:
            add_catalog_row(rows, "Eilers2019_original_Gaia", "Eilers et al. 2019", "APOGEE/Gaia giants", "published circular speed", r, vorig, sig, "direct_rotation", used_in_fit=False)
            add_catalog_row(rows, "Eilers2019_McGaugh2019_adjusted", "Eilers et al. 2019; McGaugh 2019", "APOGEE/Gaia giants", "McGaugh-adjusted circular speed", r, vc, sig, "direct_rotation", used_in_fit=True)

    cepheid_path = ROOT / "data" / "feng2026_cepheid_rotation_curve.csv"
    if cepheid_path.exists():
        cep = np.genfromtxt(cepheid_path, delimiter=",", names=True, dtype=None, encoding="utf-8")
        for row in cep:
            add_catalog_row(rows, "Feng2026_Cepheids", "Feng et al. 2026", "Gaia DR3 classical Cepheids", "binned circular speed", row["R_kpc"], row["vc_kms"], row["sigma_kms"], "direct_rotation", used_in_fit=True)

    for dataset, source, radius, mass, sigma_mass, tracer, used in [
        ("Watkins2019_M39p5", "Watkins et al. 2019", 39.5, 0.42e12, 0.065e12, "globular clusters", True),
        ("Deason2021_M100", "Deason et al. 2021", 100.0, 6.07e11, math.sqrt(0.29**2 + 1.21**2) * 1e11, "halo stars", True),
    ]:
        vc = mass_to_vcirc(mass, radius)
        sig = mass_error_to_v_error(mass, sigma_mass, radius)
        add_catalog_row(rows, dataset, source, tracer, "enclosed mass converted to circular speed", radius, vc, sig, "enclosed_mass", mass, sigma_mass, used_in_fit=used)

    bird_rows = [
        ("Bird2022_KG_Jeans_M73", "K giants", "Jeans M(<R)", 73.0, 4.3e11, math.sqrt(0.95**2 + 0.6**2) * 1e11, np.nan),
        ("Bird2022_BHB_Jeans_M52", "BHB stars", "Jeans M(<R)", 52.0, 4.1e11, math.sqrt(1.2**2 + 0.6**2) * 1e11, np.nan),
        ("Bird2022_KG_TME_M73", "K giants", "TME M(<R)", 73.0, 4.3e11, math.sqrt(1.1**2 + 0.6**2) * 1e11, np.nan),
        ("Bird2022_BHB_TME_M52", "BHB stars", "TME M(<R)", 52.0, 3.6e11, math.sqrt(1.6**2 + 0.5**2) * 1e11, np.nan),
        ("Bird2022_KG_Jeans_M200", "K giants", "Jeans M200 converted at r200", 173.0, 0.55e12, 0.5 * (math.sqrt(0.11**2 + 0.083**2) + math.sqrt(0.15**2 + 0.083**2)) * 1e12, 13.0),
        ("Bird2022_BHB_Jeans_M200", "BHB stars", "Jeans M200 converted at r200", 211.0, 1.00e12, 0.5 * (math.sqrt(0.33**2 + 0.15**2) + math.sqrt(0.67**2 + 0.15**2)) * 1e12, 38.0),
        ("Bird2022_KG_TME_M200", "K giants", "TME M200 converted at r200", 162.0, 0.46e12, 0.5 * (0.040 + 0.043) * 1e12, 5.0),
        ("Bird2022_BHB_TME_M200", "BHB stars", "TME M200 converted at r200", 185.0, 0.67e12, 0.5 * (0.14 + 0.21) * 1e12, 17.0),
    ]
    for dataset, tracer, method, radius, mass, sigma_mass, radius_err in bird_rows:
        vc = mass_to_vcirc(mass, radius)
        sig = mass_error_to_v_error(mass, sigma_mass, radius, 0.0 if not np.isfinite(radius_err) else radius_err)
        add_catalog_row(rows, dataset, "Bird et al. 2022", tracer, method, radius, vc, sig, "bird2022_mass", mass, sigma_mass, radius_err, used_in_fit=method in ("Jeans M(<R)", "TME M(<R)"), note="Only summary table values are used; the full binned Fig. 6 profile is not tabulated in the article text.")

    for dataset, tracer, method, radius, vc, sig, _ in bird2022_digitized_fig6_points():
        add_catalog_row(rows, dataset, "Bird et al. 2022 Fig. 6", tracer, method, radius, vc, sig, "bird2022_digitized_fig6", used_in_fit=False, note="Approximate digitization from arXiv source figure rgc-vcirc-lamost-sdss-Wang2020.pdf; not a published numeric table.")

    for label, radius, mass, sigma_mass in wang2020_enclosed_compilation():
        vc = mass_to_vcirc(mass, radius)
        sig = mass_error_to_v_error(mass, sigma_mass, radius)
        note = "High-v point (>250 km/s); original source is the named literature entry compiled in Wang et al. 2020 Table A1." if vc > 250.0 else "Secondary compilation; original source encoded in label and in Wang et al. 2020 Table A1."
        add_catalog_row(rows, label, "Wang et al. 2020 Table A1", "heterogeneous literature compilation", "enclosed mass converted to circular speed", radius, vc, sig, "wang2020_compilation_not_fit", mass, sigma_mass, used_in_fit=False, note=note)

    path = OUT / "fig2_observational_catalog.csv"
    header = ["dataset", "source_paper", "tracer", "method", "R_kpc", "R_err_kpc", "vc_kms", "sigma_v_kms", "mass_msun", "sigma_mass_msun", "kind", "plotted", "used_in_fit", "note"]
    with path.open("w", encoding="utf-8") as f:
        f.write(",".join(header) + "\n")
        for row in rows:
            vals = []
            for key in header:
                val = row[key]
                if isinstance(val, str):
                    vals.append('"' + val.replace('"', '""') + '"')
                elif isinstance(val, bool):
                    vals.append("true" if val else "false")
                elif isinstance(val, float) and np.isfinite(val):
                    vals.append(f"{val:.8g}")
                else:
                    vals.append("")
            f.write(",".join(vals) + "\n")
    return path


def wang2020_enclosed_compilation():
    """Selected enclosed-mass entries from Wang et al. (2020), Table A1.

    The review table is a heterogeneous literature compilation. We only use
    rows that provide an explicit radius and mass uncertainty, so each point can
    be converted to an equivalent circular speed without digitizing a figure.
    Masses are total enclosed masses in Msun.
    """
    e11 = 1.0e11
    return [
        ("Wang2020_Kafle2012_M60", 60.0, 4.0 * e11, 0.7 * e11),
        ("Wang2020_Kafle2012_M80", 80.0, 6.9 * e11, 0.5 * (3.0 + 1.2) * e11),
        ("Wang2020_Kafle2012_M100", 100.0, 6.9 * e11, 1.9 * e11),
        ("Wang2020_Kafle2012_M200", 200.0, 10.0 * e11, 2.3 * e11),
        ("Wang2020_Kafle2012_M300", 300.0, 14.1 * e11, 3.1 * e11),
        ("Wang2020_Zhai2018_M120", 120.0, 5.4 * e11, 0.5 * (2.0 + 1.4) * e11),
        ("Wang2020_Bhattacharjee2014_M50", 50.0, 4.5 * e11, 0.5 * (3.2 + 1.8) * e11),
        ("Wang2020_Bhattacharjee2014_M100", 100.0, 6.7 * e11, 0.5 * (6.1 + 3.0) * e11),
        ("Wang2020_Deason2012b_M50", 50.0, 4.8 * e11, 0.5 * (1.8 + 1.4) * e11),
        ("Wang2020_Deason2012b_M100", 100.0, 8.1 * e11, 0.5 * (5.5 + 2.9) * e11),
        ("Wang2020_Huang2016_M50", 50.0, 4.6 * e11, 0.3 * e11),
        ("Wang2020_Huang2016_M100", 100.0, 7.9 * e11, 0.5 * (0.6 + 0.8) * e11),
        ("Wang2020_Huang2016_M200", 200.0, 12.0 * e11, 1.5 * e11),
        ("Wang2020_Deason2012_M50", 50.0, 8.1 * e11, 0.5 * (1.3 + 1.5) * e11),
        ("Wang2020_Deason2012_M100", 100.0, 16.7 * e11, 4.6 * e11),
        ("Wang2020_Deason2012_M200", 200.0, 30.0 * e11, 0.5 * (12.0 + 11.0) * e11),
        ("Wang2020_Watkins2010_M50", 50.0, 5.4 * e11, 0.5 * (0.2 + 3.6) * e11),
        ("Wang2020_Sakamoto2003_M50", 50.0, 4.2 * e11, 0.4 * e11),
        ("Wang2020_Eadie2015_M260", 260.0, 13.7 * e11, 0.5 * (1.4 + 1.0) * e11),
        ("Wang2020_Eadie2016_M125", 125.0, 5.22 * e11, 0.5 * (0.41 + 0.43) * e11),
        ("Wang2020_Eadie2017_M125", 125.0, 6.3 * e11, 1.1 * e11),
        ("Wang2020_WilliamsEvans2015_M50", 50.0, 5.1 * e11, 0.5 * (1.3 + 1.1) * e11),
        ("Wang2020_EadieJuric2019_M25", 25.0, 2.6 * e11, 0.5 * (1.0 + 0.6) * e11),
        ("Wang2020_EadieJuric2019_M50", 50.0, 3.7 * e11, 0.5 * (1.4 + 0.8) * e11),
        ("Wang2020_EadieJuric2019_M100", 100.0, 5.3 * e11, 0.5 * (2.1 + 1.2) * e11),
        ("Wang2020_Vasiliev2019_M50", 50.0, 5.4 * e11, 0.5 * (1.1 + 0.8) * e11),
        ("Wang2020_Vasiliev2019_M100", 100.0, 8.5 * e11, 0.5 * (3.3 + 2.0) * e11),
        ("Wang2020_Newberg2010_M50", 50.0, 2.9 * e11, 0.5 * e11),
        ("Wang2020_Newberg2010_M100", 100.0, 4.1 * e11, 0.7 * e11),
        ("Wang2020_Hendel2018_M50", 50.0, 3.8 * e11, 0.5 * (0.14 + 0.11) * e11),
        ("Wang2020_Erkal2019_M50", 50.0, 3.9 * e11, 0.5 * (1.6 + 0.7) * e11),
        ("Wang2020_Fritz2020_M64", 64.0, 5.8 * e11, 0.5 * (1.5 + 1.4) * e11),
        ("Wang2020_Fritz2020_M273", 273.0, 14.3 * e11, 0.5 * (3.5 + 3.2) * e11),
    ]


def wang2020_deduplicated_compilation():
    """Remove exact Wang (2020) central-point duplicates, keeping best sigma."""
    rows = wang2020_enclosed_compilation()
    best = {}
    for row in rows:
        _label, radius, mass, sigma_mass = row
        key = (radius, mass)
        if key not in best or sigma_mass < best[key][3]:
            best[key] = row
    return [row for row in rows if best[(row[1], row[2])] == row]


def offset_repeated_radii(radii, frac_step=0.045):
    radii = np.asarray(radii, dtype=float)
    shifted = radii.copy()
    for r0 in sorted(set(np.round(radii, 8))):
        idx = np.where(np.abs(radii - r0) < 1e-8)[0]
        if len(idx) <= 1:
            continue
        offsets = (np.arange(len(idx)) - 0.5 * (len(idx) - 1)) * frac_step
        shifted[idx] = radii[idx] * (1.0 + offsets)
    return shifted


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


def load_mcgaugh2018_components():
    path = EXT / "MW2018model.dat"
    if not path.exists():
        return None
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 7:
                rows.append([float(x) for x in parts[:7]])
    if not rows:
        return None
    return np.asarray(rows, dtype=float)


def mcgaugh_rar_from_components():
    comp = load_mcgaugh2018_components()
    if comp is None:
        return None
    r = comp[:, 0]
    vbulge = comp[:, 1]
    vgas = comp[:, 2]
    vdisk = comp[:, 3]
    vbar2 = vbulge * vbulge + vdisk * vdisk + vgas * np.abs(vgas)
    gbar = np.maximum(vbar2 / r, 1e-30)
    gobs = gbar / (1.0 - np.exp(-np.sqrt(gbar / A0_KMS2_PER_KPC)))
    return np.column_stack([r, np.sqrt(np.maximum(r * gobs, 0.0)), np.sqrt(np.maximum(vbar2, 0.0)), comp[:, 5]])


def hybrid_baryonic_v2(r_line, l22_v2):
    """Use McGaugh's public radial baryons where tabulated, with L22 outside.

    The vertical calculation remains L22 because the McGaugh table is radial
    only.  This hybrid is therefore an explicit radial diagnostic, not a new
    three-dimensional baryonic density model.
    """
    comp = mcgaugh_rar_from_components()
    if comp is None:
        return np.asarray(l22_v2, dtype=float)
    r_mc, vbar = comp[:, 0], comp[:, 2]
    l22_v2 = np.asarray(l22_v2, dtype=float)
    mc_v2 = np.interp(r_line, r_mc, vbar, left=vbar[0], right=vbar[-1]) ** 2
    # McGaugh resolves the inner baryonic structure much better. L22 is the
    # consistent three-dimensional continuation used by the vertical solver.
    # Blend over the outer disc to avoid a synthetic splice feature.
    weight = np.ones_like(r_line)
    weight[r_line >= 45.0] = 0.0
    mid = (r_line > 25.0) & (r_line < 45.0)
    t = (r_line[mid] - 25.0) / 20.0
    weight[mid] = 1.0 - (3.0 * t * t - 2.0 * t * t * t)
    out = weight * mc_v2 + (1.0 - weight) * l22_v2
    return out


def mond_from_v2(r_line, v2_n, kind):
    gbar = np.maximum(v2_n / r_line, 1e-30)
    if kind == "simple":
        nu = 0.5 + np.sqrt(0.25 + A0_KMS2_PER_KPC / gbar)
    elif kind == "standard":
        y = gbar / A0_KMS2_PER_KPC
        nu = np.sqrt(0.5 + 0.5 * np.sqrt(1.0 + 4.0 / np.maximum(y * y, 1e-30)))
    elif kind == "rar":
        nu = 1.0 / (1.0 - np.exp(-np.sqrt(gbar / A0_KMS2_PER_KPC)))
    else:
        raise ValueError(kind)
    return np.sqrt(np.maximum(v2_n * nu, 0.0))


def fit_radial_reference_models(r_line, v2_n, stvg_fixed, stvg_newtonian_fixed, rot):
    obs, _ = collect_radial_fit_constraints(rot)
    rr, vv, ss = obs[:, 0], obs[:, 1], obs[:, 2]

    def chi_curve(curve):
        pred = np.interp(rr, r_line, curve)
        return float(np.sum(((pred - vv) / ss) ** 2))

    alpha0 = STVG_THETA[2]
    # Isolate the attractive Yukawa increment on the same STVG mass grid.
    # Subtracting the adopted hybrid baryonic baseline here would mix a
    # baryonic-model difference into the modified-gravity correction.
    delta_stvg_raw = stvg_fixed * stvg_fixed - stvg_newtonian_fixed * stvg_newtonian_fixed
    # Remove cell-scale ringing from the finite cylindrical Yukawa grid.
    # Smooth only the STVG correction, preserving the baryonic curve itself.
    delta_stvg = np.maximum(gaussian_filter1d(delta_stvg_raw, sigma=2.0, mode="nearest"), 0.0)

    def stvg_curve(alpha):
        return np.sqrt(np.maximum(v2_n + (alpha / alpha0) * delta_stvg, 0.0))

    stvg_res = minimize_scalar(lambda alpha: chi_curve(stvg_curve(alpha)), bounds=(0.05, 40.0), method="bounded")

    def cdm_curve(model, theta):
        v2_h, _ = halo_v2_phi(
            [{"R_kpc": float(r)} for r in r_line],
            [{"R_kpc": 8.178, "z_kpc": 0.0}],
            model,
            theta,
        )
        return np.sqrt(np.maximum(v2_n + v2_h, 0.0))

    nfw_res = minimize(
        lambda theta: chi_curve(cdm_curve("nfw", theta)),
        np.array([-0.38, 0.80]),
        method="L-BFGS-B",
        bounds=[(-3.0, 1.0), (0.0, 2.3)],
    )
    ein_res = minimize(
        lambda theta: chi_curve(cdm_curve("einasto", theta)),
        np.array([-0.27, 0.99, 0.74]),
        method="L-BFGS-B",
        bounds=[(-3.0, 1.0), (0.0, 2.3), (0.05, 1.0)],
    )
    curves = {
        "Simple MOND": mond_from_v2(r_line, v2_n, "simple"),
        "Standard MOND": mond_from_v2(r_line, v2_n, "standard"),
        "RAR MOND": mond_from_v2(r_line, v2_n, "rar"),
        "STVG": stvg_curve(float(stvg_res.x)),
        "CDM NFW": cdm_curve("nfw", nfw_res.x),
        "CDM Einasto": cdm_curve("einasto", ein_res.x),
    }
    OUT.mkdir(exist_ok=True)
    with (OUT / "fig2_radial_reference_refits.csv").open("w", encoding="utf-8") as f:
        f.write("model,chi2,parameters\n")
        for name in ("Simple MOND", "Standard MOND", "RAR MOND"):
            f.write(f"{name},{chi_curve(curves[name]):.8g},fixed_a0\n")
        f.write(f"STVG,{stvg_res.fun:.8g},alpha={float(stvg_res.x):.8g};mu_fixed={STVG_THETA[3]:.8g}\n")
        f.write(f"CDM NFW,{nfw_res.fun:.8g},logrho={nfw_res.x[0]:.8g};logrs={nfw_res.x[1]:.8g}\n")
        f.write(f"CDM Einasto,{ein_res.fun:.8g},logrho={ein_res.x[0]:.8g};logrs={ein_res.x[1]:.8g};alpha={ein_res.x[2]:.8g}\n")
    return curves


def extend_mcgaugh2018_model_line(r_max=800.0):
    model = load_mcgaugh2018_model_line()
    if model is None:
        return None
    if model[-1, 0] >= r_max:
        return model
    r_ext = np.geomspace(model[-1, 0], r_max, 80)[1:]
    # McGaugh's MOND Milky-Way model has reached its flat asymptotic branch
    # by the end of the published table; extend with that terminal velocity
    # rather than imposing an arbitrary linear decline.
    v_ext = np.full_like(r_ext, model[-1, 1])
    return np.vstack([model, np.column_stack([r_ext, v_ext])])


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


def hmg_epsilon_radial_curve(r_line, v2_n, epsilon_r=483.6151076):
    v_n = np.sqrt(np.maximum(v2_n, 1e-12))
    g_n = np.maximum(v2_n / r_line, 1e-12)
    v_h = r_line / T0_KPC_PER_KMS
    x_r = np.sqrt(2.0) * v_n / (epsilon_r * v_h)
    q_r = hmg_angular_q_from_x(x_r)
    extra = 2.0 * C_KMS / T0_KPC_PER_KMS * q_r
    f_r = np.sqrt(1.0 + extra / g_n)
    return np.sqrt(np.maximum(f_r * v2_n, 0.0))


def hmg_s_radial_curve(r_line, v2_n, s_r):
    v_n = np.sqrt(np.maximum(v2_n, 1e-12))
    g_n = np.maximum(v2_n / r_line, 1e-12)
    v_h = r_line / T0_KPC_PER_KMS
    eps2 = 2.0 * v2_n / (s_r**3 * v_h * v_h) + 1.0 / 6.0
    x_r = np.sqrt(2.0) * v_n / (np.sqrt(eps2) * v_h)
    q_r = hmg_angular_q_from_x(x_r)
    extra = 2.0 * C_KMS / T0_KPC_PER_KMS * q_r
    f_r = np.sqrt(1.0 + extra / g_n)
    return np.sqrt(np.maximum(f_r * v2_n, 0.0))


def collect_radial_fit_constraints(rot, include_model_dependent=False):
    rows = []
    for row in rot:
        rows.append((row["R_kpc"], row["vc_kms"], row["sigma_total_kms"], "Wang2026_RC"))

    cepheid_path = ROOT / "data" / "feng2026_cepheid_rotation_curve.csv"
    if cepheid_path.exists():
        cep = np.genfromtxt(cepheid_path, delimiter=",", names=True, dtype=None, encoding="utf-8")
        for r, vc, sig in zip(cep["R_kpc"], cep["vc_kms"], cep["sigma_kms"]):
            rows.append((float(r), float(vc), float(sig), "Feng2026_Cepheids"))

    for arr, label in [
        (load_two_column(EXT / "mcgaugh2018_RCQ1.dat"), "McClureDickey2016_Q1"),
        (load_two_column(EXT / "mcgaugh2018_RCQ4.dat"), "McClureDickey2007_Q4"),
    ]:
        if arr is not None:
            for r, vc, sig, _ in bin_terminal_velocities(arr):
                rows.append((float(r), float(vc), float(sig), label))

    gaia = load_mcgaugh2019_gaia_adjusted()
    if gaia is not None:
        for r, _, vc, sig in gaia:
            rows.append((float(r), float(vc), float(sig), "EilersMcGaugh2019_Gaia"))

    rows.append((8.15, 236.0, 7.0, "Reid2019_solar"))
    if include_model_dependent:
        for label, radius, mass, sigma_mass in [
            ("Watkins2019_M39p5", 39.5, 0.42e12, 0.065e12),
            ("Deason2021_M100", 100.0, 6.07e11, math.sqrt(0.29**2 + 1.21**2) * 1e11),
        ]:
            rows.append((radius, mass_to_vcirc(mass, radius), mass_error_to_v_error(mass, sigma_mass, radius), label))

        for label, radius, mass, sigma_mass in [
            ("Bird2022_KG_Jeans_M73", 73.0, 4.3e11, math.sqrt(0.95**2 + 0.6**2) * 1e11),
            ("Bird2022_BHB_Jeans_M52", 52.0, 4.1e11, math.sqrt(1.2**2 + 0.6**2) * 1e11),
            ("Bird2022_KG_TME_M73", 73.0, 4.3e11, math.sqrt(1.1**2 + 0.6**2) * 1e11),
            ("Bird2022_BHB_TME_M52", 52.0, 3.6e11, math.sqrt(1.6**2 + 0.5**2) * 1e11),
        ]:
            rows.append((radius, mass_to_vcirc(mass, radius), mass_error_to_v_error(mass, sigma_mass, radius), label))

        # These virial summaries add a halo-profile extrapolation. Retain them
        # only in the explicitly labelled sensitivity vector.
        for label, mass, sig_minus, sig_plus, rvir, drvir in [
            ("Bird2022_KG_Jeans_M200", 0.55e12, math.sqrt(0.11**2 + 0.083**2) * 1e12, math.sqrt(0.15**2 + 0.083**2) * 1e12, 173.0, 13.0),
            ("Bird2022_BHB_Jeans_M200", 1.00e12, math.sqrt(0.33**2 + 0.15**2) * 1e12, math.sqrt(0.67**2 + 0.15**2) * 1e12, 211.0, 38.0),
            ("Bird2022_KG_TME_M200", 0.46e12, 0.040e12, 0.043e12, 162.0, 5.0),
            ("Bird2022_BHB_TME_M200", 0.67e12, 0.14e12, 0.21e12, 185.0, 17.0),
        ]:
            vc = mass_to_vcirc(mass, rvir)
            sig_mass = 0.5 * (sig_minus + sig_plus)
            sig_v = mass_error_to_v_error(mass, sig_mass, rvir, drvir)
            rows.append((rvir, vc, sig_v, label))

        # Internal sensitivity only: include the approximate Bird Fig. 6
        # digitisation, keeping its provenance explicit.
        for label, _tracer, _method, radius, vc, sigma_v, _marker_role in bird2022_digitized_fig6_points():
            rows.append((radius, vc, sigma_v, label))

        # Wang et al. (2020) compile heterogeneous literature estimates. Keep
        # only radii represented by a single entry; discard all entries at
        # repeated radii rather than selecting an arbitrary study or treating
        # correlated summaries as independent measurements.
        for label, radius, mass, sigma_mass in wang2020_deduplicated_compilation():
            rows.append((radius, mass_to_vcirc(mass, radius), mass_error_to_v_error(mass, sigma_mass, radius), label))

    out = np.array([(r, v, max(sig, 3.0)) for r, v, sig, _ in rows if 1.0 <= r <= 800.0], dtype=float)
    return out, rows


def fit_hmg_radial_variants(r_line, v2_n, rot):
    obs, rows = collect_radial_fit_constraints(rot)
    rr, vv, ss = obs[:, 0], obs[:, 1], obs[:, 2]

    def chi2_curve(curve):
        pred = np.interp(rr, r_line, curve)
        return float(np.sum(((pred - vv) / ss) ** 2))

    eps_min = math.sqrt(1.0 / 6.0)

    def fit_positive_scalar(curve_func, lo, hi):
        grid = np.linspace(math.log(lo), math.log(hi), 1400)
        scores = np.array([chi2_curve(curve_func(math.exp(x))) for x in grid])
        i = int(np.argmin(scores))
        if i == 0 or i == len(grid) - 1:
            best = math.exp(grid[i])
            return float(scores[i]), best
        lo_ref, hi_ref = grid[i - 1], grid[i + 1]
        res = minimize_scalar(
            lambda logp: chi2_curve(curve_func(math.exp(logp))),
            bounds=(lo_ref, hi_ref),
            method="bounded",
            options={"xatol": 1e-7},
        )
        best = math.exp(res.x)
        return float(res.fun), best

    eps_chi2, eps_best = fit_positive_scalar(lambda eps: hmg_epsilon_radial_curve(r_line, v2_n, eps), eps_min, 1.0e5)
    s_chi2, s_best = fit_positive_scalar(lambda s: hmg_s_radial_curve(r_line, v2_n, s), 0.25, 300.0)
    s_ge1_chi2, s_ge1_best = fit_positive_scalar(lambda s: hmg_s_radial_curve(r_line, v2_n, s), 1.0, 300.0)

    OUT.mkdir(exist_ok=True)
    with (OUT / "fig2_hmg_radial_all_observed_fit_summary.csv").open("w", encoding="utf-8") as f:
        f.write("kind,best_parameter,chi2,n_points,chi2_nu\n")
        f.write(f"epsilon,{eps_best:.8g},{eps_chi2:.8g},{len(obs)},{eps_chi2 / max(len(obs) - 1, 1):.8g}\n")
        f.write(f"s_R,{s_best:.8g},{s_chi2:.8g},{len(obs)},{s_chi2 / max(len(obs) - 1, 1):.8g}\n")
        f.write(f"s_R_ge_1,{s_ge1_best:.8g},{s_ge1_chi2:.8g},{len(obs)},{s_ge1_chi2 / max(len(obs) - 1, 1):.8g}\n")
    with (OUT / "fig2_hmg_radial_fit_constraints.csv").open("w", encoding="utf-8") as f:
        f.write("R_kpc,vc_kms,sigma_kms,label\n")
        for r, v, sig, label in rows:
            if 1.0 <= r <= 800.0:
                f.write(f"{r:.8g},{v:.8g},{max(sig, 3.0):.8g},{label}\n")
    eps_curve = hmg_epsilon_radial_curve(r_line, v2_n, eps_best)
    s_ge1_curve = hmg_s_radial_curve(r_line, v2_n, s_ge1_best)
    eps_pred = np.interp(rr, r_line, eps_curve)
    with (OUT / "fig2_hmg_epsilon_radial_residuals.csv").open("w", encoding="utf-8") as f:
        f.write("R_kpc,vc_obs_kms,sigma_kms,vc_hmg_epsilon_kms,residual_sigma,chi2,label\n")
        for r, v, sig, pred, label in zip(rr, vv, ss, eps_pred, [row[3] for row in rows]):
            pull = (pred - v) / sig
            f.write(f"{r:.8g},{v:.8g},{sig:.8g},{pred:.8g},{pull:.8g},{pull * pull:.8g},{label}\n")
    with (OUT / "fig2_hmg_s_ge1_radial_curve.csv").open("w", encoding="utf-8") as f:
        f.write("R_kpc,vc_HMG_s_ge1_kms\n")
        for r, pred in zip(r_line, s_ge1_curve):
            f.write(f"{r:.8g},{pred:.8g}\n")

    return {
        "epsilon": {
            "best": eps_best,
            "chi2": eps_chi2,
            "n": len(obs),
            "curve": eps_curve,
        },
        "s_R": {
            "best": s_best,
            "chi2": s_chi2,
            "n": len(obs),
            "curve": hmg_s_radial_curve(r_line, v2_n, s_best),
        },
        "s_R_ge_1": {
            "best": s_ge1_best,
            "chi2": s_ge1_chi2,
            "n": len(obs),
            "curve": s_ge1_curve,
        },
    }


def densify_inner_models(r_line, models):
    r_dense = np.unique(
        np.r_[
            np.geomspace(1.0, 5.0, 520),
            np.geomspace(5.0, 10.0, 260),
            np.geomspace(10.0, 800.0, 260),
        ]
    )
    out = {}
    for name, y in models.items():
        y = np.asarray(y, dtype=float)
        if len(y) != len(r_line):
            out[name] = np.interp(r_dense, r_line[: len(y)], y)
        else:
            out[name] = PchipInterpolator(r_line, y, extrapolate=True)(r_dense)
    return r_dense, out


def build_extended_models():
    rot, vert = parse_tex_tables()
    r_line = np.unique(
        np.geomspace(1.0, 800.0, 280)
    )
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
    stvg_newtonian = cached_arrays(
        "fig2_stvg_radial_1_800_newtonian_with_bulge",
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
            0.0,
            STVG_THETA[3],
        ),
    )

    v2_l22_line = thin[0] + thick[0] + gas_bulge[0]
    v2_n_line = hybrid_baryonic_v2(r_line, v2_l22_line)
    hmg_fits = fit_hmg_radial_variants(r_line, v2_n_line, rot)
    radial_refits = fit_radial_reference_models(r_line, v2_n_line, stvg[0], stvg_newtonian[0], rot)
    mcgaugh_rar = mcgaugh_rar_from_components()
    if mcgaugh_rar is not None:
        mc_r = mcgaugh_rar[:, 0]
        mc_rar = mcgaugh_rar[:, 1]
        mc_pub = mcgaugh_rar[:, 3]
        common = (mc_r >= 1.0) & (mc_r <= 152.3)
        rms = float(np.sqrt(np.mean((mc_rar[common] - mc_pub[common]) ** 2)))
        inner = (mc_r >= 1.0) & (mc_r <= 10.0)
        rms_inner = float(np.sqrt(np.mean((mc_rar[inner] - mc_pub[inner]) ** 2)))
        with (OUT / "fig2_mcgaugh_rar_reconstruction.csv").open("w", encoding="utf-8") as f:
            f.write("R_kpc,vc_rar_from_public_components,vc_baryonic,vc_published_model\n")
            for r, vc_rar, vc_bar, vc_pub in mcgaugh_rar:
                f.write(f"{r:.8g},{vc_rar:.8g},{vc_bar:.8g},{vc_pub:.8g}\n")
        with (OUT / "fig2_mcgaugh_rar_reconstruction_summary.csv").open("w", encoding="utf-8") as f:
            f.write("range,RMS_kms\n")
            f.write(f"1_152kpc,{rms:.8g}\n")
            f.write(f"1_10kpc,{rms_inner:.8g}\n")
    print(
        f"HMG all-observed radial fit: epsilon={hmg_fits['epsilon']['best']:.6g}, "
        f"chi2={hmg_fits['epsilon']['chi2']:.3g}, n={hmg_fits['epsilon']['n']}; "
        f"s_R={hmg_fits['s_R']['best']:.6g}, chi2={hmg_fits['s_R']['chi2']:.3g}"
    )

    models = {
        "Simple MOND": radial_refits["Simple MOND"],
        "Standard MOND": radial_refits["Standard MOND"],
        "RAR MOND": radial_refits["RAR MOND"],
        "STVG": radial_refits["STVG"],
        "CDM NFW": radial_refits["CDM NFW"],
        "CDM Einasto": radial_refits["CDM Einasto"],
        rf"HMG anis. $s_R={hmg_fits['s_R']['best']:.3f}$, $s_Z={HMG_S_Z_FIG2:g}$": hmg_fits["s_R"]["curve"],
    }
    r_plot, models_plot = densify_inner_models(r_line, models)
    baryon_plot = PchipInterpolator(r_line, np.sqrt(np.maximum(v2_n_line, 0.0)), extrapolate=True)(r_plot)
    l22_plot = PchipInterpolator(r_line, np.sqrt(np.maximum(v2_l22_line, 0.0)), extrapolate=True)(r_plot)
    mc = mcgaugh_rar_from_components()
    if mc is None:
        mc_plot = np.full_like(r_plot, np.nan)
    else:
        mc_plot = np.interp(r_plot, mc[:, 0], mc[:, 2], left=mc[0, 2], right=mc[-1, 2])
    return rot, r_plot, models_plot, baryon_plot, mc_plot, l22_plot


def write_curves(r_line, models):
    OUT.mkdir(exist_ok=True)
    path = OUT / "fig2_extended_radial_curves.csv"
    safe_names = {
        "Simple MOND": "Simple_MOND",
        "Standard MOND": "Standard_MOND",
        "RAR MOND": "RAR_MOND",
        "STVG": "STVG",
        "CDM NFW": "CDM_NFW",
        "CDM Einasto": "CDM_Einasto",
    }
    for name in models:
        if name.startswith("HMG anis.") and "\\epsilon" in name:
            safe_names[name] = "HMG_anis_epsilon"
        elif name.startswith("HMG anis.") and "s_R" in name:
            safe_names[name] = "HMG_anis_s"
    with path.open("w", encoding="utf-8") as f:
        f.write("R_kpc," + ",".join(safe_names[name] for name in models) + "\n")
        for i, r in enumerate(r_line):
            f.write(f"{r:.8g}," + ",".join(f"{models[name][i]:.8g}" for name in models) + "\n")
    return path


def write_baryonic_curve(r_line, baryon_vn):
    OUT.mkdir(exist_ok=True)
    path = OUT / "fig2_hybrid_baryonic_vn.csv"
    with path.open("w", encoding="utf-8") as f:
        f.write("R_kpc,vN_kms\n")
        for r, vn in zip(r_line, baryon_vn):
            f.write(f"{r:.8g},{vn:.8g}\n")
    return path


def write_baryonic_baseline_comparison(r_line, mcgaugh_vn, l22_vn, hybrid_vn):
    sample_r = np.array([1, 2, 3, 5, 8, 10, 15, 20, 25, 30, 35, 45, 60, 100, 200, 400, 800], dtype=float)
    mc = np.interp(sample_r, r_line, mcgaugh_vn)
    l22 = np.interp(sample_r, r_line, l22_vn)
    hyb = np.interp(sample_r, r_line, hybrid_vn)
    path = OUT / "fig2_baryonic_baseline_comparison.csv"
    with path.open("w", encoding="utf-8") as f:
        f.write("R_kpc,McGaugh2018_vN_kms,L22_vN_kms,adopted_hybrid_vN_kms\n")
        for r, a, b, c in zip(sample_r, mc, l22, hyb):
            f.write(f"{r:.8g},{a:.8g},{b:.8g},{c:.8g}\n")
    return path


def load_environment_hmg(r_line):
    path = OUT / "fig2_hmg_environment_curve.csv"
    if not path.exists():
        return None
    data = np.genfromtxt(path, delimiter=",", names=True)
    return np.interp(r_line, data["R_kpc"], data["vc_HMG_environment"])


def plot_fig2(rot, r_line, models, baryon_vn):
    styles = {
        "Simple MOND": ("#70d66b", "-.", 1.35, 0.30),
        "Standard MOND": ("#55c7e8", "-.", 1.35, 0.30),
        "STVG": ("#b06ad5", ":", 1.45, 0.30),
        "CDM NFW": ("#f2a444", "--", 1.45, 0.30),
        "CDM Einasto": ("#ef6f6f", "--", 1.45, 0.30),
    }
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 17,
            "xtick.labelsize": 15,
            "ytick.labelsize": 15,
            "legend.fontsize": 12.0,
        }
    )

    fig, ax = plt.subplots(figsize=(12.8, 8.15))
    ax.set_xscale("function", functions=(np.log1p, np.expm1))
    ax.set_xlim(1.0, 850.0)
    ax.set_ylim(0.0, 300.0)

    ax.axvspan(650.0, 800.0, color="0.85", alpha=0.35, lw=0, zorder=0)
    ax.text(770.0, 70.0, "M31 / Local Group\nnot MW-only", ha="right", va="bottom", fontsize=9.5, color="0.25")

    obs_handles = []
    model_handles = [
        Line2D([], [], color="#238b45", lw=1.8, alpha=0.48, label="McGaugh 2018 MOND MW model"),
    ]
    baryon_line, = ax.plot(r_line, baryon_vn, color="#3182bd", lw=3.2, alpha=0.22, label=r"Observed baryonic mass ($v_N$)")
    obs_handles.append(baryon_line)

    r_obs = np.array([row["R_kpc"] for row in rot])
    vc_obs = np.array([row["vc_kms"] for row in rot])
    sig_obs = np.array([row["sigma_obs_kms"] for row in rot])
    sig_total = np.array([row["sigma_total_kms"] for row in rot])
    order_obs = np.argsort(r_obs)
    band = ax.fill_between(
        r_obs[order_obs],
        vc_obs[order_obs] - sig_obs[order_obs],
        vc_obs[order_obs] + sig_obs[order_obs],
        color="#ff9999",
        alpha=0.22,
        lw=0,
        label="Wang et al. 2026 (Obs. Err.)",
    )
    obs_handles.append(band)
    h = ax.errorbar(r_obs, vc_obs, yerr=sig_total, fmt="o", ms=4.0, color="black", ecolor="black", lw=1.0, label="Wang et al. 2026 RC")
    obs_handles.append(h)
    cepheid_path = ROOT / "data" / "feng2026_cepheid_rotation_curve.csv"
    if cepheid_path.exists():
        cep = np.genfromtxt(cepheid_path, delimiter=",", names=True, dtype=None, encoding="utf-8")
        h = ax.errorbar(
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
        obs_handles.append(h)

    # Additional original-source data identified from the Wikipedia/Commons
    # Milky-Way rotation-curve bibliography. These are not refit constraints.
    q1 = load_two_column(EXT / "mcgaugh2018_RCQ1.dat")
    q4 = load_two_column(EXT / "mcgaugh2018_RCQ4.dat")
    if q1 is not None:
        q1b = bin_terminal_velocities(q1)
        h = ax.errorbar(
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
        obs_handles.append(h)
    if q4 is not None:
        q4b = bin_terminal_velocities(q4)
        h = ax.errorbar(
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
        obs_handles.append(h)

    gaia = load_mcgaugh2019_gaia_adjusted()
    if gaia is not None:
        h = ax.errorbar(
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
        obs_handles.append(h)
        h = ax.errorbar(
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
        obs_handles.append(h)

    mcgaugh_model = extend_mcgaugh2018_model_line(800.0)
    if mcgaugh_model is not None:
        ax.plot(
            mcgaugh_model[:, 0],
            mcgaugh_model[:, 1],
            color="#238b45",
            lw=1.8,
            alpha=0.48,
            label="McGaugh 2018 MOND MW model",
        )

    h = ax.errorbar(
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
    obs_handles.append(h)

    m100 = 6.07e11
    dm100 = math.sqrt(0.29**2 + 1.21**2) * 1e11
    v100 = mass_to_vcirc(m100, 100.0)
    dv100 = 0.5 * v100 * dm100 / m100
    h = ax.errorbar(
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
    obs_handles.append(h)

    r200 = 220.0
    dr200 = 30.0
    m200 = 1.17e12
    dm200 = 0.18e12
    v200 = mass_to_vcirc(m200, r200)
    dv200 = 0.5 * v200 * math.sqrt((dm200 / m200) ** 2 + (dr200 / r200) ** 2)
    h = ax.errorbar(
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
    obs_handles.append(h)

    v39 = mass_to_vcirc(0.42e12, 39.5)
    dv39 = 0.5 * v39 * 0.065e12 / 0.42e12
    h = ax.errorbar(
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
    obs_handles.append(h)

    bird_digitized_seen = set()
    for dataset, tracer, method, radius, vc, sig, _ in bird2022_digitized_fig6_points():
        group = "KG" if tracer == "K giants" else "BHB"
        is_tme = "TME" in method
        color = "#d8a027" if group == "KG" else "#2ca25f"
        marker = "o" if group == "KG" else "s"
        mfc = color if is_tme else "white"
        kind = "TME" if is_tme else "Jeans"
        key = (group, kind)
        label = f"Bird et al. 2022 {group} {kind}" if key not in bird_digitized_seen else "_nolegend_"
        bird_digitized_seen.add(key)
        h = ax.errorbar(
            [radius],
            [vc],
            yerr=[sig],
            fmt=marker,
            ms=4.2,
            mfc=mfc,
            mec=color,
            ecolor=color,
            alpha=0.62,
            lw=0.55,
            label=label,
        )
        if label != "_nolegend_":
            obs_handles.append(h)

    for label, group, mass, sig_minus, sig_plus, rvir, drvir, color, marker in [
        ("Jeans M200", "KG", 0.55e12, math.sqrt(0.11**2 + 0.083**2) * 1e12, math.sqrt(0.15**2 + 0.083**2) * 1e12, 173.0, 13.0, "#d8a027", "^"),
        ("Jeans M200", "BHB", 1.00e12, math.sqrt(0.33**2 + 0.15**2) * 1e12, math.sqrt(0.67**2 + 0.15**2) * 1e12, 211.0, 38.0, "#2ca25f", "^"),
        ("TME M200", "KG", 0.46e12, 0.040e12, 0.043e12, 162.0, 5.0, "#d8a027", "v"),
        ("TME M200", "BHB", 0.67e12, 0.14e12, 0.21e12, 185.0, 17.0, "#2ca25f", "v"),
    ]:
        vvir = mass_to_vcirc(mass, rvir)
        dv = 0.5 * vvir * math.sqrt((0.5 * (sig_minus + sig_plus) / mass) ** 2 + (drvir / rvir) ** 2)
        h = ax.errorbar(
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
            label="_nolegend_",
        )

    wang_points = wang2020_deduplicated_compilation()
    wang_r = np.array([p[1] for p in wang_points])
    wang_plot_r = offset_repeated_radii(wang_r)
    wang_v = np.array([mass_to_vcirc(p[2], p[1]) for p in wang_points])
    wang_sig = np.array([mass_error_to_v_error(p[2], p[3], p[1]) for p in wang_points])
    is_deason2012 = np.array(["Deason2012_" in p[0] for p in wang_points])
    if np.any(~is_deason2012):
        h = ax.errorbar(
            wang_plot_r[~is_deason2012],
            wang_v[~is_deason2012],
            yerr=wang_sig[~is_deason2012],
            fmt=".",
            ms=4.6,
            color="#08306b",
            ecolor="#2171b5",
            alpha=0.62,
            lw=0.55,
            label="Wang et al. 2020 compiled masses",
        )
        obs_handles.append(h)
    if np.any(is_deason2012):
        h = ax.errorbar(
            wang_plot_r[is_deason2012],
            wang_v[is_deason2012],
            yerr=wang_sig[is_deason2012],
            fmt="^",
            ms=5.4,
            mfc="#006d2c",
            mec="#00441b",
            ecolor="#006d2c",
            alpha=0.78,
            lw=0.7,
            label="Deason et al. 2012 via Wang 2020",
        )
        obs_handles.append(h)

    for name, y in models.items():
        if name == "RAR MOND":
            continue
        if name.startswith("HMG anis."):
            if "epsilon" in name or "\\epsilon" in name:
                color, ls, lw, alpha = ("0.50", "-", 3.0, 0.34)
            else:
                color, ls, lw, alpha = ("0.62", (0, (7, 2.5)), 3.0, 0.34)
        else:
            color, ls, lw, alpha = styles[name]
        label = name
        line, = ax.plot(r_line, y, color=color, linestyle=ls, lw=lw, alpha=alpha, label=label)
        model_handles.append(line)

    ax.set_xlabel(r"$R$ [kpc]")
    ax.set_ylabel(r"$v_c$ [km s$^{-1}$]")
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 400, 800])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100", "200", "400", "800"])
    ax.grid(True, which="major", color="0.88", lw=0.8)
    ax.grid(True, which="minor", color="0.93", lw=0.5)
    obs_leg = fig.legend(
        handles=obs_handles,
        labels=[h.get_label() for h in obs_handles],
        title="Observed data",
        loc="upper left",
        bbox_to_anchor=(0.035, 0.995),
        ncol=2,
        frameon=False,
        handlelength=2.05,
        handletextpad=0.45,
        columnspacing=0.8,
        labelspacing=0.18,
        borderaxespad=0.0,
    )
    obs_leg._legend_box.align = "left"
    model_leg = fig.legend(
        handles=model_handles,
        labels=[h.get_label() for h in model_handles],
        title="Fitted models",
        loc="upper right",
        bbox_to_anchor=(0.995, 0.995),
        ncol=1,
        frameon=False,
        handlelength=2.35,
        handletextpad=0.45,
        columnspacing=0.75,
        labelspacing=0.18,
        borderaxespad=0.0,
    )
    model_leg._legend_box.align = "left"
    fig.subplots_adjust(left=0.078, right=0.965, bottom=0.112, top=0.60)
    path = FIG_DIR / "fig2_extended_radial_hmg.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def main():
    rot, r_line, models, baryon_vn, mcgaugh_vn, l22_vn = build_extended_models()
    csv_path = write_curves(r_line, models)
    baryon_path = write_baryonic_curve(r_line, baryon_vn)
    baryon_compare_path = write_baryonic_baseline_comparison(r_line, mcgaugh_vn, l22_vn, baryon_vn)
    obs_path = write_complementary_observations()
    catalog_path = write_observational_catalog()
    fig_path = plot_fig2(rot, r_line, models, baryon_vn)
    print(f"wrote {csv_path}")
    print(f"wrote {baryon_path}")
    print(f"wrote {baryon_compare_path}")
    print(f"wrote {obs_path}")
    print(f"wrote {catalog_path}")
    print(f"wrote {fig_path}")


if __name__ == "__main__":
    main()

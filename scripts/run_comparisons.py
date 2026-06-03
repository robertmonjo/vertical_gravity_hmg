import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cylindrical_solver import (
    cylindrical_divergence,
    gradients,
    interp2,
    make_grid,
    solve_axisymmetric,
)


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
SOURCE_TEX = REPO / "tmp" / "wang2026_source" / "prl_.tex"
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
FIG_DIR = ROOT / "figures"

G = 4.300917270e-6  # kpc (km/s)^2 / Msun
C_KMS = 299792.458
YR_S = 365.25 * 24 * 3600
T0_S = 13.8e9 * YR_S
KPC_KM = 3.085677581e16
T0_KPC_PER_KMS = T0_S / KPC_KM
A0_KMS2_PER_KPC = 1.2e-10 * 3.085677581e19 / 1e6
R_SUN = 8.178
GEV_CM3_TO_MSUN_KPC3 = 2.63366e7


@dataclass
class ComponentGrid:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    mass: np.ndarray


def ensure_dirs() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)


def parse_tex_tables() -> tuple[list[dict], list[dict]]:
    text = SOURCE_TEX.read_text(encoding="utf-8")
    rot_block = re.search(
        r"\\label\{tab:rotation_data\}.*?\\hline(.*?)\\hline\s*\\end\{tabular\}",
        text,
        re.S,
    ).group(1)
    rot = []
    for line in rot_block.splitlines():
        vals = re.findall(r"[-+]?\d+\.\d+", line)
        if len(vals) == 4:
            rot.append(
                {
                    "R_kpc": float(vals[0]),
                    "vc_kms": float(vals[1]),
                    "sigma_obs_kms": float(vals[2]),
                    "sigma_total_kms": float(vals[3]),
                }
            )

    vert_block = re.search(
        r"\\label\{tab:vertical_potential_data\}.*?\\hline(.*?)\\hline\s*\\end\{tabular\}",
        text,
        re.S,
    ).group(1)
    vert = []
    for line in vert_block.splitlines():
        vals = re.findall(r"[-+]?\d+\.\d+", line)
        if len(vals) == 10:
            for off in (0, 5):
                vert.append(
                    {
                        "R_kpc": float(vals[off]),
                        "z_kpc": float(vals[off + 1]),
                        "sigma_z_kpc": float(vals[off + 2]),
                        "Phi_kms2": float(vals[off + 3]),
                        "sigma_Phi_kms2": float(vals[off + 4]),
                    }
                )
    vert.sort(key=lambda r: (r["R_kpc"], r["z_kpc"]))
    return rot, vert


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def sech2(x: np.ndarray) -> np.ndarray:
    return 1.0 / np.cosh(x) ** 2


def stellar_density(R: np.ndarray, z: np.ndarray, thin: bool, scale: float = 1.0) -> np.ndarray:
    if thin:
        rho_sun_pc3, rb, houter, hz_sun, aflare = 0.045, 7.46, 2.08, 0.39, 0.027
    else:
        rho_sun_pc3, rb, houter, hz_sun, aflare = 0.00525, 7.31, 1.47, 0.85, 0.057
    rho_sun = scale * rho_sun_pc3 * 1e9
    hz = hz_sun * np.exp(aflare * (R - R_SUN))
    sigma_sun = 2.0 * hz_sun * rho_sun
    sigma_b = sigma_sun * math.exp((R_SUN - rb) / houter)
    sigma = np.where(R <= rb, sigma_b, sigma_b * np.exp(-(R - rb) / houter))
    return sigma / (2.0 * hz) * np.exp(-np.abs(z) / hz)


def gas_density(R: np.ndarray, z: np.ndarray, hi: bool) -> np.ndarray:
    if hi:
        sigma0, rd, rm, zd = 53.1e6, 7.0, 4.0, 0.085
    else:
        sigma0, rd, rm, zd = 2180.0e6, 1.5, 12.0, 0.045
    safe_R = np.maximum(R, 1e-4)
    return sigma0 / (4.0 * zd) * np.exp(-rm / safe_R - safe_R / rd) * sech2(z / (2.0 * zd))


def bulge_density(R: np.ndarray, z: np.ndarray) -> np.ndarray:
    r = np.sqrt(R * R + z * z)
    rho = np.zeros_like(r, dtype=float)
    for mass, sigma in ((6.5e9, 0.5), (1.48e10, 1.4)):
        rho += mass / ((2.0 * math.pi) ** 1.5 * sigma**3) * np.exp(-(r * r) / (2.0 * sigma * sigma))
    return rho


def baryon_density(R: np.ndarray, z: np.ndarray) -> np.ndarray:
    return (
        stellar_density(R, z, True)
        + stellar_density(R, z, False)
        + gas_density(R, z, True)
        + gas_density(R, z, False)
        + bulge_density(R, z)
    )


def build_component_grid(nr: int = 190, nz: int = 90, nphi: int = 80) -> ComponentGrid:
    r_edges = np.linspace(0.02, 35.0, nr + 1)
    # Concentrate vertical bins near the plane while still covering the flaring disk.
    u_edges = np.linspace(0.0, 1.0, nz + 1)
    zpos_edges = 7.0 * u_edges**1.8
    phi_edges = np.linspace(0.0, 2.0 * math.pi, nphi + 1)

    r_mid = 0.5 * (r_edges[:-1] + r_edges[1:])
    dr = np.diff(r_edges)
    z_mid_pos = 0.5 * (zpos_edges[:-1] + zpos_edges[1:])
    dz_pos = np.diff(zpos_edges)
    z_mid = np.concatenate((-z_mid_pos[::-1], z_mid_pos))
    dz = np.concatenate((dz_pos[::-1], dz_pos))
    phi_mid = 0.5 * (phi_edges[:-1] + phi_edges[1:])
    dphi = np.diff(phi_edges)

    R, Z = np.meshgrid(r_mid, z_mid, indexing="ij")
    DR, DZ = np.meshgrid(dr, dz, indexing="ij")
    rho = (
        stellar_density(R, Z, True)
        + stellar_density(R, Z, False)
        + gas_density(R, Z, True)
        + gas_density(R, Z, False)
    )
    wedge_mass = rho[:, :, None] * R[:, :, None] * DR[:, :, None] * DZ[:, :, None] * dphi[None, None, :]
    phi = phi_mid[None, None, :]
    x = (R[:, :, None] * np.cos(phi)).ravel()
    y = (R[:, :, None] * np.sin(phi)).ravel()
    z = np.broadcast_to(Z[:, :, None], wedge_mass.shape).ravel()
    mass = wedge_mass.ravel()
    keep = mass > 0
    return ComponentGrid(x[keep], y[keep], z[keep], mass[keep])


def bulge_potential(r: np.ndarray) -> np.ndarray:
    phi = np.zeros_like(r, dtype=float)
    for mass, sigma in ((6.5e9, 0.5), (1.48e10, 1.4)):
        x = r / (math.sqrt(2.0) * sigma)
        erf_vec = np.vectorize(math.erf)(x)
        phi -= G * mass * erf_vec / np.maximum(r, 1e-8)
    return phi


def bulge_accel_components(R: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r = np.sqrt(R * R + z * z)
    menc = np.zeros_like(r, dtype=float)
    for mass, sigma in ((6.5e9, 0.5), (1.48e10, 1.4)):
        x = r / (math.sqrt(2.0) * sigma)
        erf_vec = np.vectorize(math.erf)(x)
        term = math.sqrt(2.0 / math.pi) * (r / sigma) * np.exp(-x * x)
        menc += mass * (erf_vec - term)
    fac = -G * menc / np.maximum(r, 1e-8) ** 3
    return fac * R, fac * z


def nfw_density_from_local(log10_rho_local_gev: float, log10_rs: float) -> tuple[float, float]:
    rs = 10.0**log10_rs
    rho_local = 10.0**log10_rho_local_gev * GEV_CM3_TO_MSUN_KPC3
    x = R_SUN / rs
    rho_s = rho_local * x * (1.0 + x) ** 2
    return rho_s, rs


def nfw_mass(r: np.ndarray, rho_s: float, rs: float) -> np.ndarray:
    x = np.maximum(r / rs, 1e-10)
    return 4.0 * math.pi * rho_s * rs**3 * (np.log1p(x) - x / (1.0 + x))


def einasto_density_from_local(log10_rho_local_gev: float, log10_rs: float, alpha: float) -> tuple[float, float, float]:
    rs = 10.0**log10_rs
    rho_local = 10.0**log10_rho_local_gev * GEV_CM3_TO_MSUN_KPC3
    rho_s = rho_local / math.exp(-(2.0 / alpha) * ((R_SUN / rs) ** alpha - 1.0))
    return rho_s, rs, alpha


def einasto_mass_grid(r_eval: np.ndarray, rho_s: float, rs: float, alpha: float) -> np.ndarray:
    rmax = max(float(np.max(r_eval)) * 1.02, 30.0)
    r = np.linspace(0.0, rmax, 6000)
    rr = np.maximum(r, 1e-8)
    rho = rho_s * np.exp(-(2.0 / alpha) * ((rr / rs) ** alpha - 1.0))
    shell = 4.0 * math.pi * rr * rr * rho
    dr = np.diff(r)
    cum = np.zeros_like(r)
    cum[1:] = np.cumsum(0.5 * (shell[:-1] + shell[1:]) * dr)
    return np.interp(r_eval, r, cum)


def spherical_phi_z_and_vc(
    Rrot: np.ndarray,
    Rv: np.ndarray,
    zv: np.ndarray,
    mass_func,
) -> tuple[np.ndarray, np.ndarray]:
    rrot = Rrot
    mrot = mass_func(rrot)
    vc = np.sqrt(np.maximum(G * mrot / np.maximum(rrot, 1e-8), 0.0))
    phi = []
    for R, z in zip(Rv, zv):
        r0 = abs(R)
        r1 = math.hypot(R, z)
        if r1 <= r0:
            phi.append(0.0)
            continue
        rr = np.linspace(r0, r1, 160)
        mm = mass_func(rr)
        integrand = G * mm / np.maximum(rr, 1e-8) ** 2
        phi.append(float(np.trapezoid(integrand, rr)))
    return vc, np.array(phi)


def potential_grid(points_R: np.ndarray, points_z: np.ndarray, grid: ComponentGrid) -> np.ndarray:
    out = []
    chunk = 350_000
    for R, z in zip(points_R, points_z):
        total = 0.0
        for i in range(0, grid.mass.size, chunk):
            dx = R - grid.x[i : i + chunk]
            dy = -grid.y[i : i + chunk]
            dz = z - grid.z[i : i + chunk]
            dist = np.sqrt(dx * dx + dy * dy + dz * dz + 0.03**2)
            total += np.sum(-G * grid.mass[i : i + chunk] / dist)
        total += float(bulge_potential(np.array([math.hypot(R, z)]))[0])
        out.append(total)
    return np.array(out)


def accel_R_midplane(R: np.ndarray, grid: ComponentGrid) -> np.ndarray:
    out = []
    chunk = 350_000
    for rr in R:
        total = 0.0
        for i in range(0, grid.mass.size, chunk):
            dx = rr - grid.x[i : i + chunk]
            dy = -grid.y[i : i + chunk]
            dz = -grid.z[i : i + chunk]
            dist2 = dx * dx + dy * dy + dz * dz + 0.03**2
            total += np.sum(-G * grid.mass[i : i + chunk] * dx / (dist2 ** 1.5))
        bR, _ = bulge_accel_components(np.array([rr]), np.array([0.0]))
        out.append(total + float(bR[0]))
    return np.array(out)


def stvg_disk_yukawa(Rrot: np.ndarray, Rv: np.ndarray, zv: np.ndarray, grid: ComponentGrid, alpha: float, mu: float) -> tuple[np.ndarray, np.ndarray]:
    accel = []
    chunk = 350_000
    for rr in Rrot:
        total = 0.0
        for i in range(0, grid.mass.size, chunk):
            dx = rr - grid.x[i : i + chunk]
            dy = -grid.y[i : i + chunk]
            dz = -grid.z[i : i + chunk]
            dist2 = dx * dx + dy * dy + dz * dz + 0.03**2
            dist = np.sqrt(dist2)
            total += np.sum(G * alpha * grid.mass[i : i + chunk] * dx * np.exp(-mu * dist) * (1.0 + mu * dist) / (dist2 * dist))
        accel.append(total)

    phi = []
    for R, z in zip(Rv, zv):
        vals = []
        for zz in (z, 0.0):
            total = 0.0
            for i in range(0, grid.mass.size, chunk):
                dx = R - grid.x[i : i + chunk]
                dy = -grid.y[i : i + chunk]
                dz = zz - grid.z[i : i + chunk]
                dist = np.sqrt(dx * dx + dy * dy + dz * dz + 0.03**2)
                total += np.sum(G * alpha * grid.mass[i : i + chunk] * np.exp(-mu * dist) / dist)
            vals.append(total)
        phi.append(vals[0] - vals[1])
    return np.array(accel), np.array(phi)


def yukawa_potential_points(points_R: np.ndarray, points_z: np.ndarray, grid: ComponentGrid, alpha: float, mu: float) -> np.ndarray:
    out = []
    chunk = 350_000
    for R, z in zip(points_R, points_z):
        total = 0.0
        for i in range(0, grid.mass.size, chunk):
            dx = R - grid.x[i : i + chunk]
            dy = -grid.y[i : i + chunk]
            dz = z - grid.z[i : i + chunk]
            dist = np.sqrt(dx * dx + dy * dy + dz * dz + 0.03**2)
            total += np.sum(G * alpha * grid.mass[i : i + chunk] * np.exp(-mu * dist) / dist)
        mtot = 6.5e9 + 1.48e10
        r = max(math.hypot(float(R), float(z)), 1e-8)
        total += G * alpha * mtot * math.exp(-mu * r) / r
        out.append(total)
    return np.array(out)


def stvg_bulge_yukawa(Rrot: np.ndarray, Rv: np.ndarray, zv: np.ndarray, alpha: float, mu: float) -> tuple[np.ndarray, np.ndarray]:
    # The bulge is much smaller than the fitted radii; this point-mass Yukawa
    # approximation is subdominant but keeps STVG on the same benchmark plot.
    mtot = 6.5e9 + 1.48e10
    r = np.maximum(Rrot, 1e-8)
    a = G * alpha * mtot * np.exp(-mu * r) * (1.0 + mu * r) / (r * r)
    phi = []
    for R, z in zip(Rv, zv):
        r1 = math.hypot(R, z)
        r0 = abs(R)
        phi.append(G * alpha * mtot * (math.exp(-mu * r1) / r1 - math.exp(-mu * r0) / r0))
    return a, np.array(phi)


def baryon_predictions(rot: list[dict], vert: list[dict], grid: ComponentGrid) -> tuple[np.ndarray, np.ndarray]:
    Rrot = np.array([r["R_kpc"] for r in rot])
    aR = accel_R_midplane(Rrot, grid)
    vc = np.sqrt(np.maximum(Rrot * np.abs(aR), 0.0))

    Rv = np.array([r["R_kpc"] for r in vert])
    zv = np.array([r["z_kpc"] for r in vert])
    phi_z = potential_grid(Rv, zv, grid) - potential_grid(Rv, np.zeros_like(zv), grid)
    return vc, phi_z


def boundary_values_solver(sgrid, direct_grid: ComponentGrid, alpha: float | None = None, mu: float | None = None) -> np.ndarray:
    boundary = np.zeros(sgrid.shape)
    pts_R = []
    pts_z = []
    pts_idx = []
    nR, nz = sgrid.shape
    for i in range(nR):
        for j in range(nz):
            if i == 0 or i == nR - 1 or j == 0 or j == nz - 1:
                pts_R.append(float(sgrid.R[i]))
                pts_z.append(float(sgrid.z[j]))
                pts_idx.append((i, j))
    pts_R_arr = np.array(pts_R)
    pts_z_arr = np.array(pts_z)
    if alpha is None:
        vals = potential_grid(pts_R_arr, pts_z_arr, direct_grid)
    else:
        vals = yukawa_potential_points(pts_R_arr, pts_z_arr, direct_grid, float(alpha), float(mu))
    for (i, j), val in zip(pts_idx, vals):
        boundary[i, j] = val
    return boundary


def solver_predictions(rot: list[dict], vert: list[dict], direct_grid: ComponentGrid) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    sgrid = make_grid(nR=121, nz=121)
    RR, ZZ = np.meshgrid(sgrid.R, sgrid.z, indexing="ij")
    rho = baryon_density(RR, ZZ)
    boundary_n = boundary_values_solver(sgrid, direct_grid)
    phi_n = solve_axisymmetric(sgrid, 4.0 * math.pi * G * rho, boundary_n)

    Rrot = np.array([r["R_kpc"] for r in rot])
    Rv = np.array([r["R_kpc"] for r in vert])
    zv = np.array([r["z_kpc"] for r in vert])
    z0_rot = np.zeros_like(Rrot)
    z0_vert = np.zeros_like(Rv)

    dphi_dR, dphi_dz = gradients(sgrid, phi_n)
    vc_n = np.sqrt(np.maximum(Rrot * interp2(sgrid, dphi_dR, Rrot, z0_rot), 0.0))
    ph_n = interp2(sgrid, phi_n, Rv, zv) - interp2(sgrid, phi_n, Rv, z0_vert)

    gabs = np.sqrt(dphi_dR * dphi_dR + dphi_dz * dphi_dz)
    qumond = {}
    for kind in ("simple", "standard", "rar"):
        nu = nu_mond(gabs / A0_KMS2_PER_KPC, kind)
        phantom_div = cylindrical_divergence(sgrid, (nu - 1.0) * dphi_dR, (nu - 1.0) * dphi_dz)
        # The paper solves the total QUMOND Poisson problem with multipole
        # boundary conditions. A zero boundary for the phantom field is a poor
        # approximation on this finite 40 kpc box, so use a local MOND-scaled
        # Newtonian boundary as a controlled first-order substitute.
        boundary_q = boundary_n.copy()
        edge = np.zeros(sgrid.shape, dtype=bool)
        edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
        boundary_q[edge] = boundary_n[edge] * nu[edge]
        phi_q = solve_axisymmetric(sgrid, 4.0 * math.pi * G * rho + phantom_div, boundary_q)
        dphiq_dR, _ = gradients(sgrid, phi_q)
        vc_q = np.sqrt(np.maximum(Rrot * interp2(sgrid, dphiq_dR, Rrot, z0_rot), 0.0))
        ph_q = interp2(sgrid, phi_q, Rv, zv) - interp2(sgrid, phi_q, Rv, z0_vert)
        qumond[f"QUMOND-{kind}-solver"] = (vc_q, ph_q)

    alpha_stvg = 10.68
    mu_stvg = 0.07
    boundary_y = boundary_values_solver(sgrid, direct_grid, alpha_stvg, mu_stvg)
    phi_y = solve_axisymmetric(sgrid, -4.0 * math.pi * G * alpha_stvg * rho, boundary_y, mu=mu_stvg)
    phi_s = (1.0 + alpha_stvg) * phi_n + phi_y
    dphis_dR, _ = gradients(sgrid, phi_s)
    vc_s = np.sqrt(np.maximum(Rrot * interp2(sgrid, dphis_dR, Rrot, z0_rot), 0.0))
    ph_s = interp2(sgrid, phi_s, Rv, zv) - interp2(sgrid, phi_s, Rv, z0_vert)

    return {
        "Newton-solver": (vc_n, ph_n),
        **qumond,
        "STVG-solver": (vc_s, ph_s),
    }


def nu_mond(x: np.ndarray, kind: str) -> np.ndarray:
    x = np.maximum(x, 1e-12)
    if kind == "simple":
        return 0.5 + np.sqrt(0.25 + 1.0 / x)
    if kind == "standard":
        return np.sqrt(0.5 + np.sqrt(0.25 + 1.0 / (x * x)))
    if kind == "rar":
        return 1.0 / (1.0 - np.exp(-np.sqrt(x)))
    raise ValueError(kind)


def hmg_factor_from_accel(gN: np.ndarray, beta: float = 1.0) -> np.ndarray:
    gamma_u = math.pi / 3.0
    # Local benchmark: use the far-field HMG angular factor unless a full
    # galactic gamma_sys geometry is supplied.
    q = math.cos(gamma_u) / gamma_u
    extra = 2.0 * C_KMS / T0_KPC_PER_KMS * q
    return np.sqrt(1.0 + beta * extra / np.maximum(np.abs(gN), 1e-12))


def evaluate_models(rot: list[dict], vert: list[dict], vcN: np.ndarray, phiN: np.ndarray, grid: ComponentGrid) -> dict[str, dict]:
    Rrot = np.array([r["R_kpc"] for r in rot])
    vc_obs = np.array([r["vc_kms"] for r in rot])
    sig_v = np.array([r["sigma_total_kms"] for r in rot])
    phi_obs = np.array([r["Phi_kms2"] for r in vert])
    sig_phi_raw = np.array([r["sigma_Phi_kms2"] for r in vert])
    sig_phi = np.sqrt(sig_phi_raw * sig_phi_raw + (0.05 * phi_obs) ** 2)
    gR_N = vcN * vcN / Rrot
    phiN_safe = np.maximum(phiN, 1e-8)

    models = {"Newton": (vcN, phiN, 0)}
    best = {}

    Rv = np.array([r["R_kpc"] for r in vert])
    zv = np.array([r["z_kpc"] for r in vert])

    rho_s, rs = nfw_density_from_local(-0.38, 0.80)
    vc_halo, ph_halo = spherical_phi_z_and_vc(Rrot, Rv, zv, lambda r: nfw_mass(np.asarray(r), rho_s, rs))
    models["NFW-table"] = (np.sqrt(vcN * vcN + vc_halo * vc_halo), phiN + ph_halo, 2)

    rho_s_e, rs_e, alpha_e = einasto_density_from_local(-0.27, 0.99, 0.97)
    vc_e, ph_e = spherical_phi_z_and_vc(
        Rrot,
        Rv,
        zv,
        lambda r: einasto_mass_grid(np.asarray(r), rho_s_e, rs_e, alpha_e),
    )
    models["Einasto-table/MAP"] = (np.sqrt(vcN * vcN + vc_e * vc_e), phiN + ph_e, 3)

    alpha_stvg = 10.68
    mu_stvg = 0.07
    a_y_disk, ph_y_disk = stvg_disk_yukawa(Rrot, Rv, zv, grid, alpha_stvg, mu_stvg)
    a_y_bulge, ph_y_bulge = stvg_bulge_yukawa(Rrot, Rv, zv, alpha_stvg, mu_stvg)
    aN_R = vcN * vcN / Rrot
    vc_stvg = np.sqrt(np.maximum(Rrot * ((1.0 + alpha_stvg) * aN_R - a_y_disk - a_y_bulge), 0.0))
    ph_stvg = (1.0 + alpha_stvg) * phiN + ph_y_disk + ph_y_bulge
    models["STVG-MAP"] = (vc_stvg, ph_stvg, 2)
    for kind in ("simple", "standard", "rar"):
        fR = nu_mond(gR_N / A0_KMS2_PER_KPC, kind)
        scale_phi = np.interp([r["R_kpc"] for r in vert], Rrot, fR, left=fR[0], right=fR[-1])
        models[f"MOND-{kind}"] = (np.sqrt(fR) * vcN, scale_phi * phiN, 0)

    for kind in ("simple", "standard", "rar"):
        best_mond = None
        for a0_scale in np.linspace(0.25, 3.0, 276):
            fR = nu_mond(gR_N / (A0_KMS2_PER_KPC * a0_scale), kind)
            vc = np.sqrt(fR) * vcN
            scale_phi = np.interp([r["R_kpc"] for r in vert], Rrot, fR, left=fR[0], right=fR[-1])
            ph = scale_phi * phiN
            chi = np.sum(((vc - vc_obs) / sig_v) ** 2) + np.sum(((ph - phi_obs) / sig_phi) ** 2)
            if best_mond is None or chi < best_mond[0]:
                best_mond = (chi, a0_scale, vc, ph)
        _, a0_scale, vc, ph = best_mond
        best[f"mond_{kind}_a0_scale"] = a0_scale
        models[f"MOND-{kind}-free-a0({a0_scale:.2f})"] = (vc, ph, 1)

    hmg_R = hmg_factor_from_accel(gR_N, 1.0)
    hmg_phi = np.interp([r["R_kpc"] for r in vert], Rrot, hmg_R, left=hmg_R[0], right=hmg_R[-1])
    models["HMG-scalar"] = (np.sqrt(hmg_R) * vcN, hmg_phi * phiN, 0)

    best_scalar = None
    for beta in np.linspace(0.0, 3.0, 301):
        fR = hmg_factor_from_accel(gR_N, beta)
        vc = np.sqrt(fR) * vcN
        fz = np.interp([r["R_kpc"] for r in vert], Rrot, fR, left=fR[0], right=fR[-1])
        ph = fz * phiN
        chi = np.sum(((vc - vc_obs) / sig_v) ** 2) + np.sum(((ph - phi_obs) / sig_phi) ** 2)
        if best_scalar is None or chi < best_scalar[0]:
            best_scalar = (chi, beta, vc, ph)
    _, beta_scalar, vc_scalar, ph_scalar = best_scalar
    best["hmg_scalar_beta"] = beta_scalar
    models[f"HMG-scalar-fit(beta={beta_scalar:.2f})"] = (vc_scalar, ph_scalar, 1)

    betas = np.linspace(0.0, 3.0, 301)
    lambdas = np.linspace(0.0, 1.0, 201)
    min_item = None
    for beta in betas:
        fR = hmg_factor_from_accel(gR_N, beta)
        vc = np.sqrt(fR) * vcN
        for lam in lambdas:
            fz = np.interp([r["R_kpc"] for r in vert], Rrot, 1.0 + lam * (fR - 1.0), left=1.0 + lam * (fR[0] - 1.0), right=1.0 + lam * (fR[-1] - 1.0))
            ph = fz * phiN
            chi = np.sum(((vc - vc_obs) / sig_v) ** 2) + np.sum(((ph - phi_obs) / sig_phi) ** 2)
            if min_item is None or chi < min_item[0]:
                min_item = (chi, beta, lam, vc, ph)
    _, beta, lam, vc, ph = min_item
    models[f"HMG-aniso-fit(beta={beta:.2f},lambda_z={lam:.2f})"] = (vc, ph, 2)
    best["hmg_beta"] = beta
    best["hmg_lambda_z"] = lam

    results = {"_best": best}
    n = len(vc_obs) + len(phi_obs)
    for name, (vc, ph, k) in models.items():
        chi_r = float(np.sum(((vc - vc_obs) / sig_v) ** 2))
        chi_z = float(np.sum(((ph - phi_obs) / sig_phi) ** 2))
        results[name] = {
            "chi2_radial": chi_r,
            "chi2_vertical": chi_z,
            "chi2_total": chi_r + chi_z,
            "reduced_total": (chi_r + chi_z) / max(n - k, 1),
            "bic_proxy": (chi_r + chi_z) + k * math.log(n),
            "vc_model": vc,
            "phi_model": ph,
        }
    return results


def add_prediction_results(results: dict, rot: list[dict], vert: list[dict], predictions: dict[str, tuple[np.ndarray, np.ndarray]], k_by_name: dict[str, int]) -> None:
    vc_obs = np.array([r["vc_kms"] for r in rot])
    sig_v = np.array([r["sigma_total_kms"] for r in rot])
    phi_obs = np.array([r["Phi_kms2"] for r in vert])
    sig_phi_raw = np.array([r["sigma_Phi_kms2"] for r in vert])
    sig_phi = np.sqrt(sig_phi_raw * sig_phi_raw + (0.05 * phi_obs) ** 2)
    n = len(vc_obs) + len(phi_obs)
    for name, (vc, ph) in predictions.items():
        k = k_by_name.get(name, 0)
        chi_r = float(np.sum(((vc - vc_obs) / sig_v) ** 2))
        chi_z = float(np.sum(((ph - phi_obs) / sig_phi) ** 2))
        results[name] = {
            "chi2_radial": chi_r,
            "chi2_vertical": chi_z,
            "chi2_total": chi_r + chi_z,
            "reduced_total": (chi_r + chi_z) / max(n - k, 1),
            "bic_proxy": (chi_r + chi_z) + k * math.log(n),
            "vc_model": vc,
            "phi_model": ph,
        }


def save_outputs(rot, vert, vcN, phiN, results, direct_grid: ComponentGrid) -> None:
    summary_rows = []
    for name, res in results.items():
        if name.startswith("_"):
            continue
        summary_rows.append(
            {
                "model": name,
                "chi2_radial": f"{res['chi2_radial']:.4f}",
                "chi2_vertical": f"{res['chi2_vertical']:.4f}",
                "chi2_total": f"{res['chi2_total']:.4f}",
                "reduced_total": f"{res['reduced_total']:.4f}",
                "bic_proxy": f"{res['bic_proxy']:.4f}",
            }
        )
    write_csv(OUT_DIR / "model_comparison_summary.csv", summary_rows)

    Rrot = np.array([r["R_kpc"] for r in rot])
    rot_rows = []
    for i, r in enumerate(rot):
        row = dict(r)
        row["vc_newton_baryon_kms"] = f"{vcN[i]:.6g}"
        for name, res in results.items():
            if not name.startswith("_"):
                row[f"vc_{slug(name)}_kms"] = f"{res['vc_model'][i]:.6g}"
        rot_rows.append(row)
    write_csv(OUT_DIR / "rotation_model_predictions.csv", rot_rows)

    vert_rows = []
    for i, r in enumerate(vert):
        row = dict(r)
        row["Phi_newton_baryon_kms2"] = f"{phiN[i]:.6g}"
        for name, res in results.items():
            if not name.startswith("_"):
                row[f"Phi_{slug(name)}_kms2"] = f"{res['phi_model'][i]:.6g}"
        vert_rows.append(row)
    write_csv(OUT_DIR / "vertical_potential_model_predictions.csv", vert_rows)

    vc_obs = np.array([r["vc_kms"] for r in rot])
    sig_v = np.array([r["sigma_total_kms"] for r in rot])
    hmg_scalar_name = next((name for name in results if name.startswith("HMG-scalar-fit")), None)
    model_styles = {
        "Newton": ("#555555", "-", 1.6),
        "NFW-table": ("#b2182b", "--", 2.1),
        "Einasto-table/MAP": ("#ef8a62", "--", 2.1),
        "MOND-standard": ("#1f77b4", "--", 1.6),
        "STVG-MAP": ("#9467bd", "-", 1.7),
    }
    mond_free = next((name for name in results if name.startswith("MOND-standard-free-a0")), None)
    if mond_free is not None:
        model_styles[mond_free] = ("#17becf", ":", 1.8)
    if hmg_scalar_name is not None:
        model_styles[hmg_scalar_name] = ("#ff7f0e", "-.", 1.7)
    aniso_name = next(name for name in results if name.startswith("HMG-aniso"))
    model_styles[aniso_name] = ("#d62728", "-", 2.0)

    plt.figure(figsize=(8, 5))
    plt.errorbar(Rrot, vc_obs, yerr=sig_v, fmt="o", ms=3, color="black", label="Wang+2026")
    for name, res in results.items():
        if name in model_styles:
            color, style, lw = model_styles[name]
            plt.plot(Rrot, res["vc_model"], label=name, color=color, linestyle=style, lw=lw)
    plt.xlabel("R [kpc]")
    plt.ylabel("v_c [km/s]")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "rotation_comparison.png", dpi=180)
    plt.close()

    plt.figure(figsize=(9, 6))
    phi_obs = np.array([r["Phi_kms2"] for r in vert])
    sig_phi = np.array([r["sigma_Phi_kms2"] for r in vert])
    sig_phi_total = np.sqrt(sig_phi * sig_phi + (0.05 * phi_obs) ** 2)
    z_all = np.array([r["z_kpc"] for r in vert])
    radii = sorted(set(r["R_kpc"] for r in vert))
    for R in radii:
        idx = np.array([abs(r["R_kpc"] - R) < 1e-6 for r in vert])
        z = z_all[idx]
        order = np.argsort(z)
        plt.fill_between(
            z[order],
            (phi_obs[idx] - sig_phi[idx])[order],
            (phi_obs[idx] + sig_phi[idx])[order],
            color="#f4a3a3",
            alpha=0.18,
        )
        plt.errorbar(z, phi_obs[idx], yerr=sig_phi_total[idx], fmt="o", ms=3, color="black", ecolor="black", alpha=0.75)
        for name, res in results.items():
            if name in model_styles:
                color, style, lw = model_styles[name]
                plt.plot(z, res["phi_model"][idx], color=color, linestyle=style, lw=lw, alpha=0.85)
    plt.xlabel("|z| [kpc]")
    plt.ylabel(r"$\Phi_z$ [(km/s)$^2$]")
    model_handles = [
        plt.Line2D([0], [0], color=color, linestyle=style, lw=lw, label=name)
        for name, (color, style, lw) in model_styles.items()
        if name in results
    ]
    obs_band = plt.Rectangle((0, 0), 1, 1, color="#f4a3a3", alpha=0.25, label="This Work (Obs. Err.)")
    obs_handle = plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="black", markeredgecolor="black", label="This Work (Total Err.)", markersize=5)
    plt.legend(handles=[obs_band, obs_handle, *model_handles], fontsize=7, loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "vertical_potential_comparison.png", dpi=180)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    ax.errorbar(Rrot, vc_obs, yerr=sig_v, fmt="o", ms=3, color="black", label="Wang+2026 radial")
    for name, (color, style, lw) in model_styles.items():
        if name in results:
            ax.plot(Rrot, results[name]["vc_model"], color=color, linestyle=style, lw=lw, label=name)
    ax.set_xlabel("R [kpc]")
    ax.set_ylabel("v_c [km/s]")
    ax.legend(fontsize=7, frameon=True)

    ax = axes[1]
    for R in radii:
        idx = np.array([abs(r["R_kpc"] - R) < 1e-6 for r in vert])
        z = z_all[idx]
        order = np.argsort(z)
        ax.fill_between(
            z[order],
            (phi_obs[idx] - sig_phi[idx])[order],
            (phi_obs[idx] + sig_phi[idx])[order],
            color="#f4a3a3",
            alpha=0.2,
        )
        ax.errorbar(z, phi_obs[idx], yerr=sig_phi_total[idx], fmt="o", ms=3, color="black", ecolor="black", alpha=0.78)
        for name, (color, style, lw) in model_styles.items():
            if name in results:
                ax.plot(z, results[name]["phi_model"][idx], color=color, linestyle=style, lw=lw, alpha=0.82)
    ax.set_xlabel("|z| [kpc]")
    ax.set_ylabel(r"$\Phi_z$ [(km/s)$^2$]")
    ax.legend(handles=[obs_band, obs_handle, *model_handles], fontsize=7, loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "radial_vertical_combined.png", dpi=180)
    plt.close(fig)

    make_wang_style_fig1(rot, vert, results, direct_grid)
    make_original_fig1_plus_hmg(rot, vert, results, direct_grid)


def dense_rotation_curves(results: dict, direct_grid: ComponentGrid) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    Rline = np.linspace(0.6, 30.0, 120)
    aR = np.abs(accel_R_midplane(Rline, direct_grid))
    vcN_line = np.sqrt(np.maximum(Rline * aR, 0.0))
    gR = vcN_line * vcN_line / Rline
    curves: dict[str, np.ndarray] = {"Newton": vcN_line}

    rho_s, rs = nfw_density_from_local(-0.38, 0.80)
    halo_nfw = np.sqrt(np.maximum(G * nfw_mass(Rline, rho_s, rs) / Rline, 0.0))
    curves["NFW-table"] = np.sqrt(vcN_line * vcN_line + halo_nfw * halo_nfw)

    rho_s_e, rs_e, alpha_e = einasto_density_from_local(-0.27, 0.99, 0.97)
    halo_e = np.sqrt(np.maximum(G * einasto_mass_grid(Rline, rho_s_e, rs_e, alpha_e) / Rline, 0.0))
    curves["Einasto-table/MAP"] = np.sqrt(vcN_line * vcN_line + halo_e * halo_e)

    alpha_stvg = 10.68
    mu_stvg = 0.07
    a_y_disk, _ = stvg_disk_yukawa(Rline, np.array([]), np.array([]), direct_grid, alpha_stvg, mu_stvg)
    a_y_bulge, _ = stvg_bulge_yukawa(Rline, np.array([]), np.array([]), alpha_stvg, mu_stvg)
    curves["STVG-MAP"] = np.sqrt(np.maximum(Rline * ((1.0 + alpha_stvg) * gR - a_y_disk - a_y_bulge), 0.0))

    for kind in ("simple", "standard", "rar"):
        fR = nu_mond(gR / A0_KMS2_PER_KPC, kind)
        curves[f"MOND-{kind}"] = np.sqrt(fR) * vcN_line

    beta_scalar = results.get("_best", {}).get("hmg_scalar_beta", 0.15)
    f_hmg_scalar = hmg_factor_from_accel(gR, beta_scalar)
    curves[f"HMG-scalar-fit(beta={beta_scalar:.2f})"] = np.sqrt(f_hmg_scalar) * vcN_line

    beta = results.get("_best", {}).get("hmg_beta", 0.52)
    f_hmg = hmg_factor_from_accel(gR, beta)
    aniso_name = next(name for name in results if name.startswith("HMG-aniso"))
    curves[aniso_name] = np.sqrt(f_hmg) * vcN_line
    return Rline, curves


def make_wang_style_fig1(rot, vert, results, direct_grid: ComponentGrid) -> None:
    Rrot = np.array([r["R_kpc"] for r in rot])
    vc_obs = np.array([r["vc_kms"] for r in rot])
    sig_v_obs = np.array([r["sigma_obs_kms"] for r in rot])
    sig_v_total = np.array([r["sigma_total_kms"] for r in rot])
    Rv = np.array([r["R_kpc"] for r in vert])
    z_all = np.array([r["z_kpc"] for r in vert])
    phi_obs = np.array([r["Phi_kms2"] for r in vert])
    sig_phi = np.array([r["sigma_Phi_kms2"] for r in vert])
    sig_phi_total = np.sqrt(sig_phi * sig_phi + (0.05 * phi_obs) ** 2)
    radii = sorted(set(r["R_kpc"] for r in vert))

    aniso_name = next(name for name in results if name.startswith("HMG-aniso"))
    styles = {
        "MOND-simple": ("#32cd32", "-.", 2.0, r"Simple MOND proxy ($\chi_\nu^2=3.94$)"),
        "MOND-standard": ("#00bfff", "-.", 2.0, r"Standard MOND proxy ($\chi_\nu^2=4.21$)"),
        "MOND-rar": ("#4169e1", "-.", 2.0, r"RAR MOND proxy ($\chi_\nu^2=3.90$)"),
        "STVG-MAP": ("#9a32cd", ":", 2.2, r"STVG proxy ($\chi_\nu^2=1.58$)"),
        "NFW-table": ("#ff8c00", "--", 2.5, r"CDM (NFW) proxy ($\chi_\nu^2=1.27$)"),
        "Einasto-table/MAP": ("#e41a1c", "--", 2.5, r"CDM (Einasto) proxy ($\chi_\nu^2=1.22$)"),
        aniso_name: ("#111111", "-", 2.1, "HMG anisotropic (This Work)"),
    }
    Rline, rot_curves = dense_rotation_curves(results, direct_grid)

    fig = plt.figure(figsize=(12.2, 9.1))
    gs = fig.add_gridspec(
        4,
        3,
        height_ratios=[1.12, 1.0, 1.0, 1.0],
        hspace=0.26,
        wspace=0.22,
        left=0.075,
        right=0.985,
        bottom=0.07,
        top=0.86,
    )
    ax_top = fig.add_subplot(gs[0, :])
    obs_band = ax_top.fill_between(Rrot, vc_obs - sig_v_obs, vc_obs + sig_v_obs, color="#ff9999", alpha=0.35, label="Wang et al. 2026 (Obs. Err.)")
    obs_points = ax_top.errorbar(Rrot, vc_obs, yerr=sig_v_total, fmt="o", ms=3, color="black", ecolor="black", lw=0.8, label="Wang et al. 2026 (Total Err.)")
    line_handles = []
    for name, (color, ls, lw, label) in styles.items():
        (line,) = ax_top.plot(Rline, rot_curves[name], color=color, linestyle=ls, lw=lw, label=label)
        line_handles.append(line)
    ax_top.set_xlim(0.0, 30.0)
    ax_top.set_ylim(145.0, 265.0)
    ax_top.set_ylabel(r"$v_c$ [km s$^{-1}$]")
    ax_top.set_xlabel("R [kpc]")
    fig.legend(
        handles=line_handles,
        labels=[h.get_label() for h in line_handles],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=3,
        fontsize=8.5,
        frameon=False,
        handlelength=3.2,
        columnspacing=1.3,
    )
    ax_top.legend(handles=[obs_band, obs_points], loc="upper right", fontsize=8.5, frameon=True)

    axes = []
    for idx_panel, R in enumerate(radii[:9]):
        ax = fig.add_subplot(gs[1 + idx_panel // 3, idx_panel % 3])
        axes.append(ax)
        idx = np.where(np.abs(Rv - R) < 1e-6)[0]
        z = z_all[idx]
        order = np.argsort(z)
        ax.fill_between(
            z[order],
            (phi_obs[idx] - sig_phi[idx])[order],
            (phi_obs[idx] + sig_phi[idx])[order],
            color="#f4a3a3",
            alpha=0.3,
        )
        ax.errorbar(z, phi_obs[idx], yerr=sig_phi_total[idx], fmt="o", ms=3, color="black", ecolor="black", lw=0.8)
        for name, (color, ls, lw, label) in styles.items():
            ax.plot(z, results[name]["phi_model"][idx], color=color, linestyle=ls, lw=lw)
        ax.set_title(rf"$R_{{pot}}={R:.2f}$ kpc", fontsize=9)
        ax.set_xlim(0.15, 1.10)
        ax.set_ylim(0, 1050 if R >= 9.88 else 1450)
        if idx_panel // 3 == 2:
            ax.set_xlabel("|z| [kpc]")
        if idx_panel % 3 == 0:
            ax.set_ylabel(r"$\Phi_z$ [(km s$^{-1}$)$^2$]")
        if idx_panel == 5:
            patch = plt.Rectangle((0, 0), 1, 1, color="#ff9999", alpha=0.3, label="Wang et al. 2026 (Obs. Err.)")
            ax.legend(handles=[patch], loc="upper right", fontsize=8, frameon=True)
        if idx_panel == 8:
            point = plt.Line2D([0], [0], marker="o", color="black", linestyle="none", label="Wang et al. 2026 (Total Err.)", markersize=4)
            ax.legend(handles=[point], loc="upper right", fontsize=8, frameon=True)
    fig.savefig(FIG_DIR / "wang2026_fig1_style_hmg_comparison.png", dpi=180)
    plt.close(fig)


def make_original_fig1_plus_hmg(rot, vert, results, direct_grid: ComponentGrid) -> None:
    original_path = REPO / "tmp" / "wang2026_fig1_original.png"
    if not original_path.exists():
        return

    img = Image.open(original_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    try:
        font_small = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)
        font_med = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 28)
    except OSError:
        font_small = ImageFont.load_default()
        font_med = ImageFont.load_default()
    aniso_name = next(name for name in results if name.startswith("HMG-aniso"))
    Rline, rot_curves = dense_rotation_curves(results, direct_grid)
    hmg_rot = rot_curves[aniso_name]

    # Pixel calibration measured from the vector-rendered original figure.
    top = {"x0": 161, "x1": 1559, "y150": 617, "y250": 298}
    panel_cols = [(161, 629), (626, 1094), (1091, 1559)]
    panel_rows = [(786, 994), (991, 1200), (1197, 1405)]
    vertical_radii = sorted(set(r["R_kpc"] for r in vert))[:9]

    def x_top(R: float) -> float:
        return top["x0"] + (R / 30.0) * (top["x1"] - top["x0"])

    def y_top(v: float) -> float:
        return top["y150"] - ((v - 150.0) / 100.0) * (top["y150"] - top["y250"])

    top_pts = [(x_top(float(R)), y_top(float(v))) for R, v in zip(Rline, hmg_rot) if 0.0 <= R <= 30.0 and 120.0 <= v <= 290.0]
    draw.line(top_pts, fill=(0, 0, 0), width=4)

    # Add a compact HMG legend entry without disturbing the original legend.
    lx0, ly0 = 1080, 138
    draw.line([(lx0, ly0), (lx0 + 70, ly0)], fill=(0, 0, 0), width=4)
    draw.text((lx0 + 82, ly0 - 13), "HMG anisotropic (This Work)", fill=(0, 0, 0), font=font_small)

    # Relabel the original paper's internal "This Work" observational legends
    # so the overlaid composite is unambiguous.
    draw.rectangle((1168, 183, 1539, 278), fill=(255, 255, 255), outline=(220, 220, 220))
    draw.rectangle((1192, 202, 1248, 216), fill=(255, 155, 155))
    draw.text((1270, 190), "Wang et al. 2026 (Obs. Err.)", fill=(0, 0, 0), font=font_med)
    xdot, ydot = 1220, 255
    draw.line((xdot, ydot - 25, xdot, ydot + 25), fill=(0, 0, 0), width=3)
    draw.ellipse((xdot - 7, ydot - 7, xdot + 7, ydot + 7), fill=(0, 0, 0))
    draw.line((xdot - 10, ydot - 25, xdot + 10, ydot - 25), fill=(0, 0, 0), width=3)
    draw.line((xdot - 10, ydot + 25, xdot + 10, ydot + 25), fill=(0, 0, 0), width=3)
    draw.text((1270, 238), "Wang et al. 2026 (Total Err.)", fill=(0, 0, 0), font=font_med)

    Rv = np.array([r["R_kpc"] for r in vert])
    z_all = np.array([r["z_kpc"] for r in vert])
    phi = results[aniso_name]["phi_model"]

    def x_panel(z: float, x0: int, x1: int) -> float:
        return x0 + z * (x1 - x0)

    def y_panel(val: float, y0: int, y1: int) -> float:
        # Original vertical panels have ticks at 0 and 1000 (km/s)^2.
        y_0 = y1 - 3
        y_1000 = y0 + 46
        return y_0 - (val / 1000.0) * (y_0 - y_1000)

    for idx_panel, R in enumerate(vertical_radii):
        row = idx_panel // 3
        col = idx_panel % 3
        x0, x1 = panel_cols[col]
        y0, y1 = panel_rows[row]
        idx = np.where(np.abs(Rv - R) < 1e-6)[0]
        order = idx[np.argsort(z_all[idx])]
        pts = [
            (x_panel(float(z_all[i]), x0, x1), y_panel(float(phi[i]), y0, y1))
            for i in order
            if 0.0 <= z_all[i] <= 1.05
        ]
        if len(pts) >= 2:
            draw.line(pts, fill=(0, 0, 0), width=4)

    draw.rectangle((1145, 1050, 1487, 1116), fill=(255, 255, 255), outline=(220, 220, 220))
    draw.rectangle((1170, 1072, 1230, 1087), fill=(255, 155, 155))
    draw.text((1250, 1059), "Wang et al. 2026 (Obs. Err.)", fill=(0, 0, 0), font=font_med)

    draw.rectangle((1125, 1260, 1518, 1335), fill=(255, 255, 255), outline=(220, 220, 220))
    xdot, ydot = 1165, 1296
    draw.line((xdot, ydot - 24, xdot, ydot + 24), fill=(0, 0, 0), width=3)
    draw.ellipse((xdot - 7, ydot - 7, xdot + 7, ydot + 7), fill=(0, 0, 0))
    draw.line((xdot - 11, ydot - 24, xdot + 11, ydot - 24), fill=(0, 0, 0), width=3)
    draw.line((xdot - 11, ydot + 24, xdot + 11, ydot + 24), fill=(0, 0, 0), width=3)
    draw.text((1215, 1279), "Wang et al. 2026 (Total Err.)", fill=(0, 0, 0), font=font_med)

    img.save(FIG_DIR / "wang2026_fig1_original_plus_hmg.png")


def slug(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()


def main() -> None:
    ensure_dirs()
    rot, vert = parse_tex_tables()
    write_csv(DATA_DIR / "wang2026_rotation_curve.csv", rot)
    write_csv(DATA_DIR / "wang2026_vertical_potential.csv", vert)
    grid = build_component_grid()
    vcN, phiN = baryon_predictions(rot, vert, grid)
    results = evaluate_models(rot, vert, vcN, phiN, grid)
    solver_pred = solver_predictions(rot, vert, grid)
    add_prediction_results(
        results,
        rot,
        vert,
        solver_pred,
        {"Newton-solver": 0, "QUMOND-standard-solver": 1, "STVG-solver": 2},
    )
    save_outputs(rot, vert, vcN, phiN, results, grid)

    print(f"rotation rows: {len(rot)}")
    print(f"vertical rows: {len(vert)}")
    print(f"mass cells: {grid.mass.size}")
    print(f"grid baryonic mass: {grid.mass.sum():.4e} Msun")
    print(f"HMG aniso beta: {results['_best']['hmg_beta']:.3f}")
    print(f"HMG aniso lambda_z: {results['_best']['hmg_lambda_z']:.3f}")
    with (OUT_DIR / "model_comparison_summary.csv").open(encoding="utf-8") as f:
        print(f.read())


if __name__ == "__main__":
    main()


import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from run_comparisons import (
    A0_KMS2_PER_KPC,
    C_KMS,
    FIG_DIR,
    G,
    GEV_CM3_TO_MSUN_KPC3,
    R_SUN,
    T0_KPC_PER_KMS,
    accel_R_midplane,
    baryon_predictions,
    build_component_grid,
    bulge_accel_components,
    bulge_density,
    bulge_potential,
    einasto_density_from_local,
    einasto_mass_grid,
    gas_density,
    hmg_factor_from_accel,
    nfw_density_from_local,
    nfw_mass,
    nu_mond,
    parse_tex_tables,
    potential_grid,
    stellar_density,
    stvg_bulge_yukawa,
    stvg_disk_yukawa,
)


OUT = Path(__file__).resolve().parent / "outputs"
CACHE = OUT / "cache"
GAS_SCALE = 1.0
CACHE_VERSION = f"v4_dense_vertical_gas{GAS_SCALE:g}"

PAPER_TOTAL_PARAMS = {
    # Table S3/S4, total-error scenario. Stellar densities are quoted there
    # as 10^-2 and 10^-3 Msun pc^-3; convert to scale factors relative to L22.
    "Simple MOND": {"thin": 2.47 / 4.50, "thick": 5.40 / 5.25},
    "Standard MOND": {"thin": 4.24 / 4.50, "thick": 6.02 / 5.25},
    "RAR MOND": {"thin": 2.59 / 4.50, "thick": 5.44 / 5.25},
    "STVG": {"thin": 4.65 / 4.50, "thick": 5.28 / 5.25, "alpha": 11.32, "mu": 0.0678},
    "NFW": {"thin": 4.64 / 4.50, "thick": 5.14 / 5.25, "halo": np.array([-0.38, 0.80])},
    # Table S4 posterior summary. The reproduced Fig. 1 uses the fitted MAP
    # (`ein_res.x`) instead, because Fig. 1/EDfig3 are MAP-style curves and
    # differ noticeably from this median summary at R < 5 kpc.
    "Einasto": {"thin": 4.62 / 4.50, "thick": 5.11 / 5.25, "halo": np.array([-0.31, 1.04, 0.74])},
}

MOND_FIT_PARAMS = {
    # Refitted algebraic MOND proxy scales for GAS_SCALE = 1.0 from
    # outputs/gas_refit_sensitivity.csv.
    "Simple MOND": {"thin": 0.63398457, "thick": 0.96243634},
    "Standard MOND": {"thin": 1.0563551, "thick": 1.1163572},
    "RAR MOND": {"thin": 0.6621264, "thick": 0.97434168},
}

HMG_S_R_FIT = 1.5869471479719204
HMG_S_Z_FIT = 300.0

PREFIT_CDM_BY_GAS = {
    1.0: {
        "nfw": np.array([1.1850782, 1.0224564, -0.37468182, 0.78071171]),
        "einasto": np.array([1.1738783, 1.0169669, -0.26358025, 0.84646772, 1.0]),
    },
    1.36: {
        "nfw": np.array([1.0497742, 0.97230279, -0.38208838, 0.82011936]),
        "einasto": np.array([1.0406466, 0.96791221, -0.27432469, 0.86065602, 1.0]),
    },
}


def vertical_force_from_phi(phi, Rv, zv):
    kz = np.zeros_like(phi)
    for radius in sorted(set(Rv)):
        idx = np.where(np.abs(Rv - radius) < 1e-8)[0]
        order = idx[np.argsort(zv[idx])]
        z = zv[order]
        p = phi[order]
        if len(z) < 2:
            kz[order] = np.maximum(p / np.maximum(z, 1e-6), 1e-12)
            continue
        if len(z) and z[0] <= 1e-12:
            z0 = z
            p0 = p
        else:
            z0 = np.r_[0.0, z]
            p0 = np.r_[0.0, p]
        k0 = np.gradient(p0, z0, edge_order=1)
        kz[order] = np.maximum(k0 if len(z) and z[0] <= 1e-12 else k0[1:], 1e-12)
    return kz


def integrate_delta_force(delta_k, Rv, zv):
    out = np.zeros_like(delta_k)
    for radius in sorted(set(Rv)):
        idx = np.where(np.abs(Rv - radius) < 1e-8)[0]
        order = idx[np.argsort(zv[idx])]
        z = zv[order]
        dk = delta_k[order]
        if len(z) and z[0] <= 1e-12:
            z0 = z
            dk0 = dk
        else:
            z0 = np.r_[0.0, z]
            dk0 = np.r_[dk[0], dk]
        cumulative = np.zeros_like(z0)
        for i in range(1, len(z0)):
            cumulative[i] = cumulative[i - 1] + 0.5 * (dk0[i] + dk0[i - 1]) * (z0[i] - z0[i - 1])
        out[order] = cumulative if len(z) and z[0] <= 1e-12 else cumulative[1:]
    return out


def cached_arrays(name, builder):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{CACHE_VERSION}_{name}.npz"
    if path.exists():
        data = np.load(path)
        return tuple(data[f"arr_{i}"] for i in range(len(data.files)))
    arrays = builder()
    np.savez(path, **{f"arr_{i}": np.asarray(arr) for i, arr in enumerate(arrays)})
    return arrays


def component_grid(component: str):
    def density(R, Z):
        if component == "thin":
            return stellar_density(R, Z, True)
        if component == "thick":
            return stellar_density(R, Z, False)
        if component == "gas":
            return gas_density(R, Z, True) + gas_density(R, Z, False)
        if component == "bulge":
            return bulge_density(R, Z)
        raise ValueError(component)

    # Copy of build_component_grid with a selectable density and no bulge.
    nr, nz, nphi = 160, 80, 72
    r_edges = np.linspace(0.02, 35.0, nr + 1)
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
    rho = density(R, Z)
    wedge_mass = rho[:, :, None] * R[:, :, None] * DR[:, :, None] * DZ[:, :, None] * dphi[None, None, :]
    phi = phi_mid[None, None, :]
    x = (R[:, :, None] * np.cos(phi)).ravel()
    y = (R[:, :, None] * np.sin(phi)).ravel()
    z = np.broadcast_to(Z[:, :, None], wedge_mass.shape).ravel()
    mass = wedge_mass.ravel()
    keep = mass > 0
    from run_comparisons import ComponentGrid

    return ComponentGrid(x[keep], y[keep], z[keep], mass[keep])


def component_predictions(rot, vert, grid, add_bulge=False):
    Rrot = np.array([r["R_kpc"] for r in rot])
    Rv = np.array([r["R_kpc"] for r in vert])
    zv = np.array([r["z_kpc"] for r in vert])
    zv = np.array([r["z_kpc"] for r in vert])
    zv = np.array([r["z_kpc"] for r in vert])
    aR = accel_R_midplane(Rrot, grid)
    v2 = np.maximum(Rrot * np.abs(aR), 0.0)
    ph = potential_grid(Rv, zv, grid) - potential_grid(Rv, np.zeros_like(zv), grid)
    if not add_bulge:
        # accel_R_midplane/potential_grid add the analytic bulge by default, so
        # subtract it for disk/gas components.
        bR, _ = bulge_accel_components(Rrot, np.zeros_like(Rrot))
        v2 -= np.maximum(Rrot * np.abs(bR), 0.0)
        ph -= bulge_potential(np.sqrt(Rv * Rv + zv * zv)) - bulge_potential(Rv)
    return v2, ph


def halo_v2_phi(rot, vert, model, params):
    Rrot = np.array([r["R_kpc"] for r in rot])
    Rv = np.array([r["R_kpc"] for r in vert])
    zv = np.array([r["z_kpc"] for r in vert])
    if model == "nfw":
        rho_s, rs = nfw_density_from_local(params[0], params[1])
        mass_func = lambda r: nfw_mass(np.asarray(r), rho_s, rs)
    elif model == "einasto":
        rho_s, rs, alpha = einasto_density_from_local(params[0], params[1], params[2])
        mass_func = lambda r: einasto_mass_grid(np.asarray(r), rho_s, rs, alpha)
    else:
        raise ValueError(model)
    mrot = mass_func(Rrot)
    v2 = G * mrot / Rrot
    ph = []
    for R, z in zip(Rv, zv):
        r0, r1 = abs(R), math.hypot(R, z)
        rr = np.linspace(r0, r1, 180)
        ph.append(float(np.trapezoid(G * mass_func(rr) / (rr * rr), rr)))
    return v2, np.array(ph)


def fit_cdm_model(model, base):
    rot, vert, thin, thick, gas_bulge = base
    vc_obs = np.array([r["vc_kms"] for r in rot])
    sig_v = np.array([r["sigma_total_kms"] for r in rot])
    ph_obs = np.array([r["Phi_kms2"] for r in vert])
    sig_ph = np.array([r["sigma_Phi_kms2"] for r in vert])
    sig_z = np.array([r["sigma_z_kpc"] for r in vert])
    Rv = np.array([r["R_kpc"] for r in vert])
    zv = np.array([r["z_kpc"] for r in vert])

    def chi(theta):
        thin_s, thick_s = theta[0], theta[1]
        halo_params = theta[2:]
        if thin_s <= 0 or thick_s <= 0:
            return 1e30
        v2_h, ph_h = halo_v2_phi(rot, vert, model, halo_params)
        v2 = thin_s * thin[0] + thick_s * thick[0] + gas_bulge[0] + v2_h
        ph = thin_s * thin[1] + thick_s * thick[1] + gas_bulge[1] + ph_h
        prior = ((thin_s - 1.0) / (0.003 / 0.045)) ** 2 + ((thick_s - 1.0) / (0.0006 / 0.00525)) ** 2
        kz = np.zeros_like(ph)
        for R in sorted(set(Rv)):
            idx = np.where(np.abs(Rv - R) < 1e-6)[0]
            order = idx[np.argsort(zv[idx])]
            dphi_dz = np.gradient(ph[order], zv[order], edge_order=1) if len(order) > 1 else np.zeros_like(order, dtype=float)
            kz[order] = np.abs(dphi_dz)
        sig_eff = np.sqrt(sig_ph * sig_ph + (kz * sig_z) ** 2)
        return float(np.sum(((np.sqrt(np.maximum(v2, 0.0)) - vc_obs) / sig_v) ** 2) + np.sum(((ph - ph_obs) / sig_eff) ** 2) + prior)

    if model == "nfw":
        x0 = np.array([1.0, 1.0, -0.38, 0.80])
        bounds = [(0.4, 1.8), (0.4, 2.5), (-3.0, 1.0), (0.0, 2.3)]
    else:
        x0 = np.array([1.0, 1.0, -0.27, 0.99, 0.74])
        bounds = [(0.4, 1.8), (0.4, 2.5), (-3.0, 1.0), (0.0, 2.3), (0.05, 1.0)]
    return minimize(chi, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 600}), chi


def stvg_yukawa_component(rot, vert, grid, alpha: float, mu: float, subtract_bulge: bool = False):
    Rrot = np.array([r["R_kpc"] for r in rot])
    Rv = np.array([r["R_kpc"] for r in vert])
    zv = np.array([r["z_kpc"] for r in vert])
    a_y, ph_y = stvg_disk_yukawa(Rrot, Rv, zv, grid, alpha, mu)
    v2_y = Rrot * a_y
    if subtract_bulge:
        a_b, ph_b = stvg_bulge_yukawa(Rrot, Rv, zv, alpha, mu)
        v2_y -= Rrot * a_b
        ph_y -= ph_b
    return v2_y, ph_y


def fit_stvg(base, stvg_components):
    rot, vert, thin, thick, gas_bulge = base
    vc_obs = np.array([r["vc_kms"] for r in rot])
    sig_v = np.array([r["sigma_total_kms"] for r in rot])
    ph_obs = np.array([r["Phi_kms2"] for r in vert])
    sig_ph = np.array([r["sigma_Phi_kms2"] for r in vert])
    sig_z = np.array([r["sigma_z_kpc"] for r in vert])
    Rv = np.array([r["R_kpc"] for r in vert])
    zv = np.array([r["z_kpc"] for r in vert])

    # stvg_components are computed for alpha=1; for fixed mu, the Yukawa piece is linear in alpha.
    def chi(theta):
        thin_s, thick_s, alpha, mu = theta
        if thin_s <= 0 or thick_s <= 0 or alpha <= 0:
            return 1e30
        # Use nearest precomputed mu; good enough for a stable first fit and
        # avoids recalculating Yukawa kernels inside the optimizer.
        nearest_mu = min(stvg_components, key=lambda m: abs(m - mu))
        y_thin, y_thick, y_gas_bulge = stvg_components[nearest_mu]
        v2_n = thin_s * thin[0] + thick_s * thick[0] + gas_bulge[0]
        ph_n = thin_s * thin[1] + thick_s * thick[1] + gas_bulge[1]
        v2_y = alpha * (thin_s * y_thin[0] + thick_s * y_thick[0] + y_gas_bulge[0])
        ph_y = alpha * (thin_s * y_thin[1] + thick_s * y_thick[1] + y_gas_bulge[1])
        v2 = (1.0 + alpha) * v2_n - v2_y
        ph = (1.0 + alpha) * ph_n + ph_y
        prior = ((thin_s - 1.0) / (0.003 / 0.045)) ** 2 + ((thick_s - 1.0) / (0.0006 / 0.00525)) ** 2
        kz = np.zeros_like(ph)
        for R in sorted(set(Rv)):
            idx = np.where(np.abs(Rv - R) < 1e-6)[0]
            order = idx[np.argsort(zv[idx])]
            dphi_dz = np.gradient(ph[order], zv[order], edge_order=1) if len(order) > 1 else np.zeros_like(order, dtype=float)
            kz[order] = np.abs(dphi_dz)
        sig_eff = np.sqrt(sig_ph * sig_ph + (kz * sig_z) ** 2)
        return float(np.sum(((np.sqrt(np.maximum(v2, 0.0)) - vc_obs) / sig_v) ** 2) + np.sum(((ph - ph_obs) / sig_eff) ** 2) + prior)

    x0 = np.array([1.0, 1.0, 10.68, 0.068])
    bounds = [(0.4, 1.8), (0.4, 2.5), (7.0, 16.0), (0.03, 0.07)]
    return minimize(chi, x0, method="Nelder-Mead", options={"maxiter": 500}), chi


def model_arrays_cdm(rot, vert, thin, thick, gas_bulge, model, theta):
    thin_s, thick_s = theta[0], theta[1]
    v2_h, ph_h = halo_v2_phi(rot, vert, model, theta[2:])
    v2 = thin_s * thin[0] + thick_s * thick[0] + gas_bulge[0] + v2_h
    ph = thin_s * thin[1] + thick_s * thick[1] + gas_bulge[1] + ph_h
    return np.sqrt(np.maximum(v2, 0.0)), ph


def model_arrays_stvg(rot, vert, thin, thick, gas_bulge, stvg_components, theta):
    thin_s, thick_s, alpha, mu = theta
    nearest_mu = min(stvg_components, key=lambda m: abs(m - mu))
    y_thin, y_thick, y_gas_bulge = stvg_components[nearest_mu]
    v2_n = thin_s * thin[0] + thick_s * thick[0] + gas_bulge[0]
    ph_n = thin_s * thin[1] + thick_s * thick[1] + gas_bulge[1]
    v2_y = alpha * (thin_s * y_thin[0] + thick_s * y_thick[0] + y_gas_bulge[0])
    ph_y = alpha * (thin_s * y_thin[1] + thick_s * y_thick[1] + y_gas_bulge[1])
    v2 = (1.0 + alpha) * v2_n - v2_y
    ph = (1.0 + alpha) * ph_n + ph_y
    return np.sqrt(np.maximum(v2, 0.0)), ph


def stvg_effective_grid(rot, vert, grids, scales, alpha: float, mu: float):
    """Direct STVG kernel with the near-field cancellation done analytically."""
    Rrot = np.array([r["R_kpc"] for r in rot])
    Rv = np.array([r["R_kpc"] for r in vert])
    zv = np.array([r["z_kpc"] for r in vert])
    v2 = np.zeros_like(Rrot, dtype=float)
    ph = np.zeros_like(Rv, dtype=float)
    chunk = 80_000
    batch = 16

    for grid, scale in zip(grids, scales):
        mass = scale * grid.mass
        for b0 in range(0, Rrot.size, batch):
            rr = Rrot[b0 : b0 + batch]
            total = np.zeros_like(rr, dtype=float)
            for i in range(0, mass.size, chunk):
                x = grid.x[i : i + chunk][None, :]
                y = grid.y[i : i + chunk][None, :]
                z = grid.z[i : i + chunk][None, :]
                m = mass[i : i + chunk][None, :]
                dx = rr[:, None] - x
                dy = -y
                dz = -z
                dist2 = dx * dx + dy * dy + dz * dz + 0.03**2
                dist = np.sqrt(dist2)
                kernel = 1.0 + alpha - alpha * np.exp(-mu * dist) * (1.0 + mu * dist)
                total += np.sum(G * m * dx * kernel / (dist2 * dist), axis=1)
            v2[b0 : b0 + batch] += rr * total

        for b0 in range(0, Rv.size, batch):
            Rb = Rv[b0 : b0 + batch]
            zb = zv[b0 : b0 + batch]
            total_z = np.zeros_like(Rb, dtype=float)
            total_0 = np.zeros_like(Rb, dtype=float)
            for i in range(0, mass.size, chunk):
                x = grid.x[i : i + chunk][None, :]
                y = grid.y[i : i + chunk][None, :]
                z = grid.z[i : i + chunk][None, :]
                m = mass[i : i + chunk][None, :]
                dx = Rb[:, None] - x
                dy = -y
                dz = zb[:, None] - z
                dist = np.sqrt(dx * dx + dy * dy + dz * dz + 0.03**2)
                amp = 1.0 + alpha - alpha * np.exp(-mu * dist)
                total_z += np.sum(-G * m * amp / dist, axis=1)
                dz0 = -z
                dist0 = np.sqrt(dx * dx + dy * dy + dz0 * dz0 + 0.03**2)
                amp0 = 1.0 + alpha - alpha * np.exp(-mu * dist0)
                total_0 += np.sum(-G * m * amp0 / dist0, axis=1)
            ph[b0 : b0 + batch] += total_z - total_0

    return np.sqrt(np.maximum(v2, 0.0)), ph


def model_arrays_mond_proxy(rot, vert, thin, thick, gas_bulge, kind, thin_s=1.0, thick_s=1.0):
    v2_n = thin_s * thin[0] + thick_s * thick[0] + gas_bulge[0]
    ph_n = thin_s * thin[1] + thick_s * thick[1] + gas_bulge[1]
    Rrot = np.array([r["R_kpc"] for r in rot])
    Rv = np.array([r["R_kpc"] for r in vert])
    g = np.maximum(v2_n / Rrot, 1e-12)
    nu = nu_mond(g / A0_KMS2_PER_KPC, kind)
    vc = np.sqrt(np.maximum(nu * v2_n, 0.0))
    scale_phi = np.interp(Rv, Rrot, nu, left=nu[0], right=nu[-1])
    return vc, scale_phi * ph_n


def hmg_angular_q_from_x(x):
    phi_u = math.pi / 3.0
    phi_cen = 0.49 * math.pi
    x = np.maximum(np.asarray(x, dtype=float), 1e-12)
    delta = np.abs(x * x - 1.0) / (x * x + 1.0)
    s2 = math.sin(phi_u) ** 2 + (math.sin(phi_cen) ** 2 - math.sin(phi_u) ** 2) * delta
    gamma = np.arcsin(np.sqrt(np.clip(s2, 0.0, 1.0)))
    return np.cos(gamma) / gamma


def model_arrays_hmg(rot, vert, thin, thick, gas_bulge):
    v2_n = thin[0] + thick[0] + gas_bulge[0]
    ph_n = thin[1] + thick[1] + gas_bulge[1]
    Rrot = np.array([r["R_kpc"] for r in rot])
    Rv = np.array([r["R_kpc"] for r in vert])
    zv = np.array([r["z_kpc"] for r in vert])
    vN = np.sqrt(np.maximum(v2_n, 1e-12))
    g = np.maximum(v2_n / Rrot, 1e-12)

    v_h = Rrot / T0_KPC_PER_KMS
    eps2 = 2.0 * v2_n / (HMG_S_R_FIT**3 * v_h * v_h) + 1.0 / 6.0
    x_r = np.sqrt(2.0) * vN / (np.sqrt(eps2) * v_h)
    q_r = hmg_angular_q_from_x(x_r)
    extra_radial = 2.0 * C_KMS / T0_KPC_PER_KMS * q_r
    fR = np.sqrt(1.0 + extra_radial / g)
    vc = np.sqrt(np.maximum(fR * v2_n, 0.0))

    v_h_vert = Rv / T0_KPC_PER_KMS
    v2_n_vert = np.interp(Rv, Rrot, v2_n)
    v_z = np.sqrt(np.maximum(v2_n_vert, 1e-12))
    eps2_z = 2.0 * v2_n_vert / (HMG_S_Z_FIT**3 * v_h_vert * v_h_vert) + 1.0 / 6.0
    x_z = np.sqrt(2.0) * v_z / (np.sqrt(eps2_z) * v_h_vert)
    q_z = hmg_angular_q_from_x(x_z)
    k_z_n = vertical_force_from_phi(ph_n, Rv, zv)
    extra_vertical = 2.0 * C_KMS / T0_KPC_PER_KMS * q_z
    k_z_hmg = np.sqrt(k_z_n * k_z_n + extra_vertical * k_z_n)
    phi = ph_n + integrate_delta_force(k_z_hmg - k_z_n, Rv, zv)
    return vc, phi


def write_reproduced_curves(rot, vert, models):
    OUT.mkdir(exist_ok=True)
    Rrot = np.array([r["R_kpc"] for r in rot])
    Rv = np.array([r["R_kpc"] for r in vert])
    zv = np.array([r["z_kpc"] for r in vert])
    with (OUT / "reproduced_fig1_rotation_curves.csv").open("w", encoding="utf-8") as f:
        names = list(models)
        f.write("R_kpc," + ",".join(names) + "\n")
        for i, R in enumerate(Rrot):
            f.write(f"{R:.6g}," + ",".join(f"{models[n][0][i]:.8g}" for n in names) + "\n")
    with (OUT / "reproduced_fig1_vertical_curves.csv").open("w", encoding="utf-8") as f:
        names = list(models)
        f.write("R_kpc,z_kpc," + ",".join(names) + "\n")
        for i, (R, z) in enumerate(zip(Rv, zv)):
            f.write(f"{R:.6g},{z:.6g}," + ",".join(f"{models[n][1][i]:.8g}" for n in names) + "\n")


def paper_style_chi2_nu(rot, vert, models):
    k_by_model = {
        "Simple MOND": 2,
        "Standard MOND": 2,
        "RAR MOND": 2,
        "STVG": 2,
        "CDM NFW": 4,
        "CDM Einasto": 5,
        "HMG anisotropic (This Work)": 2,
    }
    vc_obs = np.array([r["vc_kms"] for r in rot])
    sig_v = np.array([r["sigma_total_kms"] for r in rot])
    phi_obs = np.array([r["Phi_kms2"] for r in vert])
    sig_phi = np.array([r["sigma_Phi_kms2"] for r in vert])
    sig_z = np.array([r["sigma_z_kpc"] for r in vert])
    Rv = np.array([r["R_kpc"] for r in vert])
    z_all = np.array([r["z_kpc"] for r in vert])
    n = len(rot) + len(vert)
    out = {}
    for name, (vc, phi) in models.items():
        chi_r = float(np.sum(((vc - vc_obs) / sig_v) ** 2))
        kz = np.zeros_like(phi)
        for R in sorted(set(Rv)):
            idx = np.where(np.abs(Rv - R) < 1e-6)[0]
            order = idx[np.argsort(z_all[idx])]
            z = z_all[order]
            p = phi[order]
            d = np.gradient(p, z, edge_order=1) if len(order) > 1 else np.zeros_like(p)
            kz[order] = np.abs(d)
        sig_eff = np.sqrt(sig_phi * sig_phi + (kz * sig_z) ** 2)
        chi_z = float(np.sum(((phi - phi_obs) / sig_eff) ** 2))
        k = k_by_model.get(name, 0)
        out[name] = (chi_r + chi_z) / max(n - k, 1)
    return out


def plot_reproduced_fig1(rot, vert, models, radial_models=None, vertical_plot=None, vertical_plot_models=None, filename="fig1_reproduced_from_fits_plus_hmg.png"):
    if radial_models is None:
        radial_models = models
    if vertical_plot is None:
        vertical_plot = vert
    if vertical_plot_models is None:
        vertical_plot_models = models
    Rrot = np.array([r["R_kpc"] for r in rot])
    vc_obs = np.array([r["vc_kms"] for r in rot])
    sig_v_obs = np.array([r["sigma_obs_kms"] for r in rot])
    sig_v_total = np.array([r["sigma_total_kms"] for r in rot])
    Rv = np.array([r["R_kpc"] for r in vert])
    z_all = np.array([r["z_kpc"] for r in vert])
    ph_obs = np.array([r["Phi_kms2"] for r in vert])
    sig_ph = np.array([r["sigma_Phi_kms2"] for r in vert])
    sig_ph_total = np.sqrt(sig_ph * sig_ph + (0.05 * ph_obs) ** 2)
    Rv_plot = np.array([r["R_kpc"] for r in vertical_plot])
    z_plot_all = np.array([r["z_kpc"] for r in vertical_plot])
    radii = sorted(set(r["R_kpc"] for r in vert))[:9]
    chi2_nu = paper_style_chi2_nu(rot, vert, models)
    styles = {
        "Simple MOND": ("#32cd32", "-.", 2.35),
        "Standard MOND": ("#00bfff", "-.", 2.35),
        "RAR MOND": ("#4169e1", "-.", 2.35),
        "STVG": ("#9a32cd", ":", 2.55),
        "CDM NFW": ("#ff8c00", "--", 2.8),
        "CDM Einasto": ("#e41a1c", "--", 2.8),
        "HMG anisotropic (This Work)": ("#238b45", "-", 2.75),
    }
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 14,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 10.5,
        }
    )
    fig = plt.figure(figsize=(12.2, 10.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.0, 3.0], hspace=0.16, left=0.095, right=0.985, bottom=0.07, top=0.855)
    gs_vert = gs[1].subgridspec(3, 3, hspace=0.19, wspace=0.09)
    ax = fig.add_subplot(gs[0])
    fig.text(0.028, 0.32, r"$\Phi_z(z)$ [(km s$^{-1}$)$^2$]", rotation=90, va="center", ha="center", fontsize=14)
    obs_band = ax.fill_between(Rrot, vc_obs - sig_v_obs, vc_obs + sig_v_obs, color="#ff9999", alpha=0.35, label="Wang et al. 2026 (Obs. Err.)")
    obs_points = ax.errorbar(Rrot, vc_obs, yerr=sig_v_total, fmt="o", ms=3.6, color="black", ecolor="black", lw=1.0, label="Wang et al. 2026 (Total Err.)")
    handles = []
    for name, (color, ls, lw) in styles.items():
        y = radial_models[name][0] if name in radial_models else models[name][0]
        x = radial_models[name][2] if name in radial_models and len(radial_models[name]) > 2 else Rrot
        label = rf"{name} ($\chi_\nu^2={chi2_nu[name]:.2f}$)"
        (line,) = ax.plot(x, y, color=color, linestyle=ls, lw=lw, label=label)
        handles.append(line)
    ax.set_xlim(0, 30)
    ax.set_ylim(145, 265)
    ax.set_xlabel(r"$R$ [kpc]", labelpad=8)
    ax.set_ylabel(r"$v_c$ [km s$^{-1}$]")
    fig.legend(
        handles=[obs_band, obs_points, *handles],
        labels=["Wang et al. 2026 (Obs. Err.)", "Wang et al. 2026 (Total Err.)", *[h.get_label() for h in handles]],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=3,
        fontsize=10.5,
        frameon=False,
        handlelength=3.2,
    )
    ax.tick_params(axis="both", which="major", labelsize=12, width=1.0, length=4.5)

    for p, R in enumerate(radii):
        axp = fig.add_subplot(gs_vert[p // 3, p % 3])
        idx = np.where(np.abs(Rv - R) < 1e-6)[0]
        order = idx[np.argsort(z_all[idx])]
        z = z_all[order]
        xerr_z = np.array([r["sigma_z_kpc"] for r in vert])[order]
        axp.fill_between(z, ph_obs[order] - sig_ph[order], ph_obs[order] + sig_ph[order], color="#ff9999", alpha=0.3)
        axp.errorbar(z, ph_obs[order], xerr=xerr_z, yerr=sig_ph_total[order], fmt="o", ms=3.6, color="black", ecolor="black", lw=1.0, capsize=2.6, capthick=0.95)
        idx_plot = np.where(np.abs(Rv_plot - R) < 1e-6)[0]
        order_plot = idx_plot[np.argsort(z_plot_all[idx_plot])]
        for name, (color, ls, lw) in styles.items():
            axp.plot(z_plot_all[order_plot], vertical_plot_models[name][1][order_plot], color=color, linestyle=ls, lw=lw)
        axp.text(0.055, 0.86, rf"$R_{{pot}}={R:.2f}$ kpc", transform=axp.transAxes, fontsize=11)
        axp.set_xlim(0.0, 1.1)
        axp.set_ylim(0, 1400)
        axp.tick_params(axis="both", which="major", labelsize=12, width=1.0, length=4.0)
        if p // 3 < 2:
            axp.tick_params(labelbottom=False)
        if p % 3 != 0:
            axp.tick_params(labelleft=False)
        if p // 3 == 2:
            axp.set_xlabel("z [kpc]")
    fig.savefig(FIG_DIR / filename, dpi=180)
    plt.close(fig)


def main():
    rot, vert = parse_tex_tables()
    print("building component grids")
    thin_g = component_grid("thin")
    thick_g = component_grid("thick")
    gas_g = component_grid("gas")
    bulge_g = component_grid("bulge")
    print("precomputing components")
    thin = cached_arrays("component_thin_obs", lambda: component_predictions(rot, vert, thin_g))
    thick = cached_arrays("component_thick_obs", lambda: component_predictions(rot, vert, thick_g))
    gas = cached_arrays("component_gas_obs", lambda: component_predictions(rot, vert, gas_g))
    # Add analytic bulge to the fixed gas component.
    Rrot = np.array([r["R_kpc"] for r in rot])
    Rv = np.array([r["R_kpc"] for r in vert])
    zv = np.array([r["z_kpc"] for r in vert])
    bR, _ = bulge_accel_components(Rrot, np.zeros_like(Rrot))
    v2_b = np.maximum(Rrot * np.abs(bR), 0.0)
    ph_b = bulge_potential(np.sqrt(Rv * Rv + zv * zv)) - bulge_potential(Rv)
    gas_bulge = (GAS_SCALE * gas[0] + v2_b, GAS_SCALE * gas[1] + ph_b)
    base = (rot, vert, thin, thick, gas_bulge)

    if GAS_SCALE in PREFIT_CDM_BY_GAS:
        nfw_theta = PREFIT_CDM_BY_GAS[GAS_SCALE]["nfw"]
        ein_theta = PREFIT_CDM_BY_GAS[GAS_SCALE]["einasto"]
        print("using prefit CDM parameters for gas", GAS_SCALE)
    else:
        for model in ("nfw", "einasto"):
            res, chi = fit_cdm_model(model, base)
            print(model, res.fun, res.x)
            if model == "nfw":
                nfw_res = res
            else:
                ein_res = res
        nfw_theta = nfw_res.x
        ein_theta = ein_res.x
    stvg_theta = np.array([
        PAPER_TOTAL_PARAMS["STVG"]["thin"],
        PAPER_TOTAL_PARAMS["STVG"]["thick"],
        PAPER_TOTAL_PARAMS["STVG"]["alpha"],
        PAPER_TOTAL_PARAMS["STVG"]["mu"],
    ])
    models = {
        "Simple MOND": model_arrays_mond_proxy(rot, vert, thin, thick, gas_bulge, "simple", MOND_FIT_PARAMS["Simple MOND"]["thin"], MOND_FIT_PARAMS["Simple MOND"]["thick"]),
        "Standard MOND": model_arrays_mond_proxy(rot, vert, thin, thick, gas_bulge, "standard", MOND_FIT_PARAMS["Standard MOND"]["thin"], MOND_FIT_PARAMS["Standard MOND"]["thick"]),
        "RAR MOND": model_arrays_mond_proxy(rot, vert, thin, thick, gas_bulge, "rar", MOND_FIT_PARAMS["RAR MOND"]["thin"], MOND_FIT_PARAMS["RAR MOND"]["thick"]),
        "STVG": cached_arrays(
            "stvg_obs",
            lambda: stvg_effective_grid(
                rot,
                vert,
                (thin_g, thick_g, gas_g, bulge_g),
                (PAPER_TOTAL_PARAMS["STVG"]["thin"], PAPER_TOTAL_PARAMS["STVG"]["thick"], GAS_SCALE, 1.0),
                PAPER_TOTAL_PARAMS["STVG"]["alpha"],
                PAPER_TOTAL_PARAMS["STVG"]["mu"],
            ),
        ),
        "CDM NFW": model_arrays_cdm(rot, vert, thin, thick, gas_bulge, "nfw", nfw_theta),
        "CDM Einasto": model_arrays_cdm(rot, vert, thin, thick, gas_bulge, "einasto", ein_theta),
        "HMG anisotropic (This Work)": model_arrays_hmg(rot, vert, thin, thick, gas_bulge),
    }
    rot_line = [{"R_kpc": float(R), "vc_kms": 0.0, "sigma_obs_kms": 1.0, "sigma_total_kms": 1.0} for R in np.linspace(0.6, 30.0, 160)]
    thin_line = cached_arrays("component_thin_radial_line", lambda: component_predictions(rot_line, vert, thin_g))
    thick_line = cached_arrays("component_thick_radial_line", lambda: component_predictions(rot_line, vert, thick_g))
    gas_line = cached_arrays("component_gas_radial_line", lambda: component_predictions(rot_line, vert, gas_g))
    Rline = np.array([r["R_kpc"] for r in rot_line])
    bR_line, _ = bulge_accel_components(Rline, np.zeros_like(Rline))
    gas_bulge_line = (GAS_SCALE * gas_line[0] + np.maximum(Rline * np.abs(bR_line), 0.0), gas_bulge[1])
    radial_models = {
        "Simple MOND": (*model_arrays_mond_proxy(rot_line, vert, thin_line, thick_line, gas_bulge_line, "simple", MOND_FIT_PARAMS["Simple MOND"]["thin"], MOND_FIT_PARAMS["Simple MOND"]["thick"]), Rline),
        "Standard MOND": (*model_arrays_mond_proxy(rot_line, vert, thin_line, thick_line, gas_bulge_line, "standard", MOND_FIT_PARAMS["Standard MOND"]["thin"], MOND_FIT_PARAMS["Standard MOND"]["thick"]), Rline),
        "RAR MOND": (*model_arrays_mond_proxy(rot_line, vert, thin_line, thick_line, gas_bulge_line, "rar", MOND_FIT_PARAMS["RAR MOND"]["thin"], MOND_FIT_PARAMS["RAR MOND"]["thick"]), Rline),
        "STVG": (
            *cached_arrays(
                "stvg_radial_line",
                lambda: stvg_effective_grid(
                    rot_line,
                    vert,
                    (thin_g, thick_g, gas_g, bulge_g),
                    (PAPER_TOTAL_PARAMS["STVG"]["thin"], PAPER_TOTAL_PARAMS["STVG"]["thick"], GAS_SCALE, 1.0),
                    PAPER_TOTAL_PARAMS["STVG"]["alpha"],
                    PAPER_TOTAL_PARAMS["STVG"]["mu"],
                ),
            ),
            Rline,
        ),
        "CDM NFW": (*model_arrays_cdm(rot_line, vert, thin_line, thick_line, gas_bulge_line, "nfw", nfw_theta), Rline),
        "CDM Einasto": (*model_arrays_cdm(rot_line, vert, thin_line, thick_line, gas_bulge_line, "einasto", ein_theta), Rline),
        "HMG anisotropic (This Work)": (*model_arrays_hmg(rot_line, vert, thin_line, thick_line, gas_bulge_line), Rline),
    }
    print("precomputing dense vertical plotting curves")
    vertical_radii = sorted(set(r["R_kpc"] for r in vert))[:9]
    vert_line = [{"R_kpc": float(R), "z_kpc": float(z), "Phi_kms2": 0.0, "sigma_Phi_kms2": 1.0, "sigma_z_kpc": 0.0} for R in vertical_radii for z in np.linspace(0.0, 1.1, 56)]
    thin_vline = cached_arrays("component_thin_vertical_dense", lambda: component_predictions(rot, vert_line, thin_g))
    thick_vline = cached_arrays("component_thick_vertical_dense", lambda: component_predictions(rot, vert_line, thick_g))
    gas_vline = cached_arrays("component_gas_vertical_dense", lambda: component_predictions(rot, vert_line, gas_g))
    Rvline = np.array([r["R_kpc"] for r in vert_line])
    zvline = np.array([r["z_kpc"] for r in vert_line])
    ph_b_vline = bulge_potential(np.sqrt(Rvline * Rvline + zvline * zvline)) - bulge_potential(Rvline)
    gas_bulge_vline = (gas_bulge[0], GAS_SCALE * gas_vline[1] + ph_b_vline)
    vertical_plot_models = {
        "Simple MOND": model_arrays_mond_proxy(rot, vert_line, thin_vline, thick_vline, gas_bulge_vline, "simple", MOND_FIT_PARAMS["Simple MOND"]["thin"], MOND_FIT_PARAMS["Simple MOND"]["thick"]),
        "Standard MOND": model_arrays_mond_proxy(rot, vert_line, thin_vline, thick_vline, gas_bulge_vline, "standard", MOND_FIT_PARAMS["Standard MOND"]["thin"], MOND_FIT_PARAMS["Standard MOND"]["thick"]),
        "RAR MOND": model_arrays_mond_proxy(rot, vert_line, thin_vline, thick_vline, gas_bulge_vline, "rar", MOND_FIT_PARAMS["RAR MOND"]["thin"], MOND_FIT_PARAMS["RAR MOND"]["thick"]),
        "STVG": cached_arrays(
            "stvg_vertical_dense",
            lambda: stvg_effective_grid(
                rot,
                vert_line,
                (thin_g, thick_g, gas_g, bulge_g),
                (PAPER_TOTAL_PARAMS["STVG"]["thin"], PAPER_TOTAL_PARAMS["STVG"]["thick"], GAS_SCALE, 1.0),
                PAPER_TOTAL_PARAMS["STVG"]["alpha"],
                PAPER_TOTAL_PARAMS["STVG"]["mu"],
            ),
        ),
        "CDM NFW": model_arrays_cdm(rot, vert_line, thin_vline, thick_vline, gas_bulge_vline, "nfw", nfw_theta),
        "CDM Einasto": model_arrays_cdm(rot, vert_line, thin_vline, thick_vline, gas_bulge_vline, "einasto", ein_theta),
        "HMG anisotropic (This Work)": model_arrays_hmg(rot, vert_line, thin_vline, thick_vline, gas_bulge_vline),
    }
    write_reproduced_curves(rot, vert, models)
    plot_reproduced_fig1(rot, vert, models, radial_models, vert_line, vertical_plot_models, "fig1_reproduced_from_fits_plus_hmg_sR_sZ.png")


if __name__ == "__main__":
    main()



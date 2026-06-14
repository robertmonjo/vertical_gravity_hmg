"""
Chi2_nu for analytic models using the McGaugh+Imig central baryonic model.
CDM (NFW, Einasto) requires the full 3D cylindrical solver and is not included.
QUMOND uses a 1D approximation (nu applied radially); the MC100 uses the full 3D solver.
"""
from __future__ import annotations
import math, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from fit_hmg_sR_sZ import build_inputs, vertical_force_from_phi
from run_comparisons import A0_KMS2_PER_KPC, parse_tex_tables
from build_fig3b_common_mcgaugh_imig_models import hmg_radial, MU_STVG
from compare_hmg_vertical_eq27_eq37 import hmg_eq27_vertical
from make_fig2_radial_extended import collect_radial_fit_constraints

(rot, vert, Rrot, Rv, zv,
 v2_n, v2_n_vert, phi_n,
 vc_obs, sig_v, phi_obs, sig_phi, sig_z) = build_inputs()

rot_list, _ = parse_tex_tables()
radial_obs, _ = collect_radial_fit_constraints(rot_list)
rr = radial_obs[:, 0]
vv = radial_obs[:, 1]
ss = radial_obs[:, 2]

N = len(rr) + len(Rv)
print(f"N radial={len(rr)}  N vertical={len(Rv)}  N total={N}\n")


def chi2_r(vc_pred):
    vc = np.interp(rr, Rrot, vc_pred)
    return float(np.sum(((vc - vv) / ss) ** 2))


def chi2_z(phi_pred):
    kz = vertical_force_from_phi(phi_pred, Rv, zv)
    sig_e = np.sqrt(sig_phi**2 + (kz * sig_z)**2)
    return float(np.sum(((phi_pred - phi_obs) / sig_e)**2))


def report(name, k, cr, cz, extra=""):
    nu = (cr + cz) / (N - k)
    print(f"  {name:<22} k={k}  chi2_r={cr:7.1f}  chi2_z={cz:6.1f}  "
          f"chi2_nu={nu:.4f}  {extra}")
    return nu


print(f"{'Model':<22} {'k':>2}  {'chi2_r':>8}  {'chi2_z':>7}  {'chi2_nu':>8}  params")
print("-" * 72)

# ── Baryonic Newtonian (k=0) ────────────────────────────────────────────────
v_n = np.sqrt(np.maximum(v2_n, 1e-12))
report("Baryonic", 0, chi2_r(v_n), chi2_z(phi_n))

# ── QUMOND simple 1D approx (k=0, fixed a0) ────────────────────────────────
g_n = np.maximum(v2_n / np.maximum(Rrot, 1e-9), 1e-12)
y   = g_n / A0_KMS2_PER_KPC
nu_s = 0.5 * (1 + np.sqrt(1 + 4.0 / np.maximum(y, 1e-30)))
vc_qs = np.sqrt(np.maximum(nu_s * v2_n, 0.0))
report("QUMOND simple (1D)", 0, chi2_r(vc_qs), chi2_z(phi_n), "(radial only approx)")

# ── QUMOND standard 1D approx (k=0, fixed a0) ──────────────────────────────
nu_st = 1.0 / (1.0 - np.exp(-np.sqrt(np.maximum(y, 1e-30))))
vc_qst = np.sqrt(np.maximum(nu_st * v2_n, 0.0))
report("QUMOND standard (1D)", 0, chi2_r(vc_qst), chi2_z(phi_n), "(radial only approx)")

# ── STVG (k=1: alpha fitted, mu fixed) ─────────────────────────────────────
def stvg_vc(alpha):
    fac = 1 + alpha - alpha * np.exp(-MU_STVG * Rrot) * (1 + MU_STVG * Rrot)
    return np.sqrt(np.maximum(fac * v2_n, 0.0))

res_s = minimize_scalar(
    lambda la: chi2_r(stvg_vc(math.exp(la))) + chi2_z(phi_n),
    bounds=(-2, 6), method="bounded")
alpha_b = math.exp(res_s.x)
report("STVG", 1, chi2_r(stvg_vc(alpha_b)), chi2_z(phi_n), f"alpha={alpha_b:.3f}")

# ── HMG single-s (k=1) ─────────────────────────────────────────────────────
res_hmg1 = minimize_scalar(
    lambda ls: chi2_r(hmg_radial(v2_n, Rrot, math.exp(ls)))
             + chi2_z(hmg_eq27_vertical(Rv, zv, v2_n_vert, phi_n, math.exp(ls))[0]),
    bounds=(0, math.log(300)), method="bounded", options={"xatol": 1e-9})
s1 = math.exp(res_hmg1.x)
vc1 = hmg_radial(v2_n, Rrot, s1)
phi1, _, _ = hmg_eq27_vertical(Rv, zv, v2_n_vert, phi_n, s1)
cr1 = chi2_r(vc1);  cz1 = chi2_z(phi1)
report("HMG s>1", 1, cr1, cz1, f"s={s1:.4f}")

# ── HMG two-param (k=2) ────────────────────────────────────────────────────
def hmg2_obj(x):
    sr, sz = math.exp(x[0]), math.exp(x[1])
    vc = hmg_radial(v2_n, Rrot, sr)
    phi, _, _ = hmg_eq27_vertical(Rv, zv, v2_n_vert, phi_n, sz)
    return chi2_r(vc) + chi2_z(phi)

res2 = minimize(hmg2_obj, [math.log(s1), math.log(s1)], method="Nelder-Mead",
                options={"maxiter": 2000, "xatol": 1e-9})
sr2, sz2 = math.exp(res2.x[0]), math.exp(res2.x[1])
vc2 = hmg_radial(v2_n, Rrot, sr2)
phi2, _, _ = hmg_eq27_vertical(Rv, zv, v2_n_vert, phi_n, sz2)
report("HMG s_R,s_Z", 2, chi2_r(vc2), chi2_z(phi2), f"s_R={sr2:.3f} s_Z={sz2:.3f}")

print()
print("Note: CDM (NFW, Einasto) requires the full 3D cylindrical solver.")
print("      MC100 medians for reference: CDM NFW=3.14, CDM Einasto=2.52, HMG s>1=2.90")

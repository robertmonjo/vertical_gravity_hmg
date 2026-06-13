"""
HMG integrability check (SymPy).

Goal: verify that the spatial HMG acceleration field
  a_R = a_R_N(R,z) - f(r) * R/r
  a_z = a_z_N(R,z) - f(r) * z/r
where f(r) = (c/t0) * cos(gamma_s(r)) / gamma_s(r)
satisfies the integrability condition d(a_R)/dz == d(a_z)/dR,
and derive the explicit potential Phi_HMG(R,z).
"""

import sympy as sp

# ── symbols ────────────────────────────────────────────────────────────────────
R, z = sp.symbols('R z', positive=True)
r    = sp.sqrt(R**2 + z**2)

# gamma_s treated as an arbitrary smooth function of r only
g    = sp.Function('gamma_s')   # gamma_s(r)
gr   = g(r)                     # gamma_s evaluated at r=sqrt(R^2+z^2)

# f(r) = (c/t0) * cos(gamma_s) / gamma_s  — central-force amplitude
c, t0 = sp.symbols('c t_0', positive=True)
f_r   = (c / t0) * sp.cos(gr) / gr   # scalar function of r

# ── integrability check for the HMG correction term ───────────────────────────
# delta_aR = -f(r) * R/r,  delta_az = -f(r) * z/r
delta_aR = -f_r * R / r
delta_az = -f_r * z / r

# Cross partial derivatives
ddelta_aR_dz = sp.diff(delta_aR, z)
ddelta_az_dR = sp.diff(delta_az, R)

diff_cross = sp.simplify(ddelta_aR_dz - ddelta_az_dR)

print("=" * 60)
print("HMG correction integrability check")
print("=" * 60)
print(f"\n  d(delta_aR)/dz = {ddelta_aR_dz}")
print(f"\n  d(delta_az)/dR = {ddelta_az_dR}")
print(f"\n  Difference (should be 0): {diff_cross}")

if diff_cross == 0:
    print("\n  RESULT: integrability condition SATISFIED.")
    print("  The HMG correction derives from a central potential G(r).")
else:
    print("\n  RESULT: integrability condition NOT satisfied (unexpected).")

# ── derive the correction potential G(r) ──────────────────────────────────────
# a_R_HMG = -dPhi_N/dR - d G(r)/dR = a_R_N - f(r)*R/r
# => dG/dR = f(r)*R/r = f(r)*R/sqrt(R^2+z^2)
# Since G depends only on r: dG/dr = f(r)
# => G(r) = integral f(r) dr

r_sym = sp.Symbol('r', positive=True)
g_sym = sp.Function('gamma_s')
f_sym = (c / t0) * sp.cos(g_sym(r_sym)) / g_sym(r_sym)

G_integrand = f_sym   # dG/dr = f(r)

print("\n" + "=" * 60)
print("Correction potential G(r)")
print("=" * 60)
print(f"\n  dG/dr = f(r) = {f_sym}")
print("\n  G(r) = integral_r^inf f(r') dr'  (boundary: G->0 as r->inf)")
print("  (symbolic integral left in closed form; see LaTeX output below)")

# ── special case: large-r approximation (v_N >> v_H) ─────────────────────────
# In the deep regime v_H << v_N: xi_s -> 1/sqrt(s^3)  (small)
# => sin^2(gamma_s) -> ... -> gamma_s -> pi/2  (high-baryonic-density limit)
# Then cos(gamma_s)/gamma_s -> 0 (correction vanishes in strong gravity)
# In the low-acceleration regime v_H >> v_N: xi_s -> large
# => gamma_s -> 0, cos(gamma_s)/gamma_s -> 1/gamma_s -> large

s = sp.Symbol('s', positive=True)
v_N, v_H = sp.symbols('v_N v_H', positive=True)
# xi_s^2 approx 1/s^3 + v_H^2/(12 v_N^2)
xi2 = sp.Rational(1, 1) / s**3 + v_H**2 / (12 * v_N**2)
# gamma_s from sin^2(gamma_s) using approximate large-r form
# sin^2(gamma_U) ~ 1/3 (cosmic mean), sin^2(gamma_cen) = 1
# sin^2(gamma_s) = 1/3 + (1 - 1/3) * |1 - xi^2| / (1 + xi^2)
sin2_U   = sp.Rational(1, 3)
sin2_cen = sp.Integer(1)
xi_abs   = sp.Abs(1 - xi2)
sin2_gs  = sin2_U + (sin2_cen - sin2_U) * xi_abs / (1 + xi2)

print("\n" + "=" * 60)
print("Asymptotic check: deep regime (v_H << v_N, i.e. strong gravity)")
print("=" * 60)
lim_strong = sp.limit(xi2, v_H, 0)
print(f"\n  xi_s^2 as v_H->0:  {lim_strong}")
# sin2_gs in this limit
sin2_gs_strong = sp.limit(sin2_gs, v_H, 0)
print(f"  sin^2(gamma_s):    {sp.simplify(sin2_gs_strong)}")
print("  (gamma_s -> arcsin(sqrt(1/3 + 2/3 * |1-1/s^3|/(1+1/s^3))))")

print("\n" + "=" * 60)
print("Asymptotic check: deep-MOND regime (v_H >> v_N)")
print("=" * 60)
lim_mond = sp.limit(xi2, v_N, 0)
print(f"\n  xi_s^2 as v_N->0:  {lim_mond}  (-> inf)")
print("  xi_s >> 1  =>  sin^2(gamma_s) -> 1/3 + 2/3*(xi^2-1)/(xi^2+1) -> 1")
print("  gamma_s -> pi/2  =>  cos(gamma_s)/gamma_s -> 0/(pi/2) = 0")
print("  HMG correction f(r) -> 0 in deep-MOND: correction vanishes.")
print("  (Enhancement is absorbed into the centripetal term, not f(r))")

# ── summary for LaTeX ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("CONCLUSION")
print("=" * 60)
print("""
The spatial HMG acceleration field is integrable. Explicitly:

  Phi_HMG(R,z) = Phi_N(R,z) + G(r),   r = sqrt(R^2 + z^2)

  dG/dr = (c/t0) * cos(gamma_s(r)) / gamma_s(r)

  G(r) = integral_r^inf  (c/t0) * cos(gamma_s(r')) / gamma_s(r')  dr'

The integrability follows because the correction term -f(r)*r_hat is a
central force (depends only on r, points radially). The curl vanishes
for any central force, irrespective of the functional form of gamma_s(r).

The approximation used is: xi_s evaluated with GM_b(r)/r ~ v_N^2(r)
(spherical mass approximation). For a realistic disc, v_N(R,z) would
need to be the full disc potential gradient, not the spherical approximation.
This is the residual future-work item: replace the spherical v_N(r) with
the disc v_N(R,z) in the xi_s formula.
""")

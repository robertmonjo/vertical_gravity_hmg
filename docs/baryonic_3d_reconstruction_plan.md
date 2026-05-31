# Three-dimensional Milky Way baryonic reconstruction: internal plan

## Scope

This note tracks the construction of a publication-grade three-dimensional
baryonic density for independent radial--vertical gravity calculations. It is
an internal planning document. It does not modify the public manuscript or
the primary figure.

## Current status

There is not yet a single validated public density model that simultaneously
provides the best available stellar disc, inner bar/bulge, gas distribution,
outer-disc continuation, and axisymmetric reduction required by the current
solver.

The strongest reproducible stellar-disc starting point currently implemented
is Imig et al. (2025). Their public table contains valid three-dimensional
fits for 186 APOGEE stellar populations and sums to
`M_star = 5.2703e10 Msun`. The existing internal script
`scripts/build_qumond_imig2025_3d.py` evaluates:

1. the literal extrapolation of the published stellar profiles;
2. a conservative outer taper between 20 and 30 kpc;
3. a smooth common radial recalibration against the adopted radial baryonic
   diagnostic.

The literal Imig branch differs from the adopted hybrid radial curve by an
RMS of `23.47 km/s` over 5--20 kpc. A smooth positive radial correction lowers
this to `4.43 km/s`, with weights between `0.253` and `1.497`. This is a useful
sensitivity test, not a final density model.

## Component map

### Stellar disc

Primary executable source:

- Imig et al. (2025), ApJ 990, 203,
  DOI: `10.3847/1538-4357/adf723`,
  arXiv: `2507.17629`.

Why it is useful:

- APOGEE final-release analysis;
- 203,197 RGB stars;
- population-resolved density fits over `R <= 20 kpc`;
- public `mw_density_params.fits`;
- published integrated stellar masses;
- broken-exponential low-alpha populations and approximately exponential
  high-alpha populations;
- population-dependent scale heights and flaring.

Current limitation:

- the observationally constrained domain ends at 20 kpc;
- the axisymmetrized density does not encode the newest azimuthal structure;
- the literal radial force is not identical to the adopted radial diagnostic.

Morphological control:

- Wu et al. (2026), ApJ, DOI: `10.3847/1538-4357/ae5236`,
  arXiv: `2604.24456`.

Why it matters:

- approximately 8.4 million Gaia BP/RP red-clump stars;
- radial and azimuthal structure;
- steep inner exponential below approximately 3 kpc;
- plateau over approximately 3--7 kpc;
- decline to approximately 13 kpc and sharper outer truncation;
- inner and outer flaring;
- localized 5--7 kpc density bump;
- evidence that the bar affects the inner profile.

Current limitation:

- tracer number density is not yet a directly executable stellar
  mass-density product;
- no public population-resolved mass conversion has yet been identified.

### Bar and bulge

Primary candidate:

- Sormani et al. (2022), MNRAS Letters 514, L1,
  DOI: `10.1093/mnrasl/slac046`,
  arXiv: `2204.13114`.

Why it is useful:

- analytic multicomponent three-dimensional Milky Way bar model;
- fitted to the Portail et al. made-to-measure N-body bar;
- reproduces the X-shape;
- potential distributed in the public AGAMA package:
  `https://github.com/GalacticDynamics-Oxford/Agama`.

Implementation question:

- the present Poisson solver is axisymmetric. A controlled audit should
  compare the azimuthally averaged Sormani density against the existing
  spherical two-Gaussian bulge approximation before considering a fully
  non-axisymmetric solver.

### Gas

Baseline currently used:

- McMillan (2017), MNRAS 465, 76,
  DOI: `10.1093/mnras/stw2759`,
  arXiv: `1608.00971`.

Why it remains useful:

- simple axisymmetric H I and H2 densities;
- directly reproducible;
- compatible with the Wang et al. control calculation.

Three-dimensional candidate:

- Johannesson et al. (2018), ApJ 856, 45,
  DOI: `10.3847/1538-4357/aab26e`,
  arXiv: `1802.08646`.

Why it matters:

- empirical three-dimensional H I and H2 models fitted to gas line surveys;
- incorporates spiral arms, warp, and increasing scale height with radius.

Implementation question:

- determine whether the public GALPROP/GALGAS distribution exposes a
  machine-readable density evaluator that can be axisymmetrized consistently;
- quantify whether the change matters for the vertical-potential range of
  the Wang et al. measurements.

Additional inner-gas reference:

- Ferriere et al. (2007), arXiv: `astro-ph/0702532`, for the innermost
  approximately 3 kpc.

### Solar-neighbourhood vertical normalization

Potential control:

- use direct Gaia-based local stellar density and surface-density
  measurements as an external normalization check before fitting gravity
  models.

The goal is to avoid absorbing a baryonic mismatch into gravity-model
parameters.

## Proposed audit sequence

1. Freeze the publication figure and manuscript.
2. Keep the Imig stellar disc as the executable reference branch.
3. Add an azimuthally averaged Sormani bar/bulge branch and compare its
   Newtonian `v_N(R)` and `Phi_z(R,z)` against the existing Gaussian bulge.
4. Inspect the public Johannesson/GALPROP gas implementation and build an
   axisymmetric density table if reproducible.
5. Quantify component-by-component changes:
   - stellar disc;
   - bar/bulge;
   - gas;
   - total Newtonian radial curve;
   - total Newtonian vertical potential.
6. Compare each candidate against:
   - the adopted hybrid radial baryonic diagnostic;
   - Wang et al. vertical radii and heights;
   - local stellar-density and surface-density controls.
7. Only after selecting one documented common three-dimensional baryonic
   baseline, rerun QUMOND, STVG, CDM, and HMG consistently.

## Open decisions

1. Should the publication calculation remain axisymmetric, with the bar
   azimuthally averaged, or should a later phase solve the full
   non-axisymmetric potential?
2. Which local stellar-density and surface-density measurements should define
   the external normalization prior?
3. Is the Johannesson gas model available in a form that can be evaluated
   reproducibly without importing the complete GALPROP toolchain?
4. Should Wu et al. be used only as a morphological validation layer, or can
   the authors provide a mass-calibrated density product?

## Primary sources

- Imig et al. (2025): https://arxiv.org/abs/2507.17629
- Wu et al. (2026): https://arxiv.org/abs/2604.24456
- Sormani et al. (2022): https://arxiv.org/abs/2204.13114
- AGAMA: https://github.com/GalacticDynamics-Oxford/Agama
- Johannesson et al. (2018): https://arxiv.org/abs/1802.08646
- McMillan (2017): https://arxiv.org/abs/1608.00971
- Ferriere et al. (2007): https://arxiv.org/abs/astro-ph/0702532

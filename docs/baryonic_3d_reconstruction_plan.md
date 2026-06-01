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

Executable status:

- the public AGAMA repository has been cloned internally under
  `vertical_gravity_hmg/data/external/Agama`;
- `py/example_mw_bar_potential.py` exposes `makeBarDensity()`, an analytic
  three-component density composed of an X-shaped inner bar and two long-bar
  terms;
- the same example warns that the standalone Portail/Sormani construction is
  intended for the central approximately 5 kpc rather than the complete
  Galaxy;
- `py/example_mw_potential_hunter24.py` provides the more appropriate
  whole-Galaxy control branch. It combines the Sormani bar with Sgr A*, a
  nuclear star cluster, a two-component nuclear stellar disc, thin and thick
  stellar discs, McMillan-like H I and H2 discs, and an optional spiral-arm
  perturbation. It explicitly exports an axisymmetrized potential alongside
  the full triaxial potential.

Whole-Galaxy control reference:

- Hunter et al. (2024), A&A 692, A216,
  DOI: `10.1051/0004-6361/202450000`,
  arXiv: `2403.18000`.

Use in the present audit:

- treat the axisymmetrized Hunter/Sormani branch as an independent control
  calculation for the inner baryonic force;
- do not replace the Imig population-resolved stellar disc wholesale with
  the Hunter stellar discs;
- compare component differences first, especially below 5 kpc, where the
  previous Gaussian bulge approximation is least informative.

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

Availability finding:

- the Johannesson et al. model is physically well motivated and explicitly
  includes a warped and flaring disc, four spiral arms, and a central bulge;
- GALGAS is described as a C++ forward-folding code for line-emission
  profiles, while GALPROP provides the public modelling framework and
  associated datasets;
- it is therefore not yet a drop-in lightweight density evaluator for the
  present Poisson solver. Reuse is plausible, but requires a dedicated
  extraction step or a tabulated axisymmetric reduction. The simple
  McMillan gas branch remains the reproducible baseline until this is done.

Additional inner-gas reference:

- Ferriere et al. (2007), arXiv: `astro-ph/0702532`, for the innermost
  approximately 3 kpc.

### Solar-neighbourhood vertical normalization

Potential control:

- use direct Gaia-based local stellar density and surface-density
  measurements as an external normalization check before fitting gravity
  models;
- an immediately usable primary control is Everall et al. (2022), MNRAS,
  DOI: `10.1093/mnras/stac305`, arXiv: `2111.08043`. From Gaia photometry and
  astrometry, they infer a local non-compact stellar mass density of
  `3.66e-2 Msun pc^-3`, with statistical and systematic uncertainties of
  `0.03e-2` and `0.52e-2 Msun pc^-3`, and a local stellar surface density of
  `23.17 Msun pc^-2`, with statistical and systematic uncertainties of
  `0.08` and `2.43 Msun pc^-2`;
- a newer complementary control is Lian et al. (2025), ApJL 990, L37,
  DOI: `10.3847/2041-8213/adfc73`, arXiv: `2508.13665`. They reconstruct the
  local vertical mass-density profile from Gaia and the radial surface
  mass-density profile from APOGEE after selection-function corrections.
  Their local stellar surface density is
  `31.563 +/- 2.813 (syst.) +/- 0.024 (stoch.) Msun pc^-2`, including
  remnants, and their inferred total stellar mass is
  `2.607 +/- 0.353 (syst.) +/- 0.085 (stoch.) e10 Msun`.

Interpretive caution:

- Imig et al. (2025) and Lian et al. (2025) do not yield interchangeable
  normalizations: the former reports a disc stellar mass of
  `5.2703e10 Msun`, whereas the latter infers a total stellar mass of
  `2.607e10 Msun`;
- this is a scientifically material modelling uncertainty, not a numerical
  nuisance. The audit should therefore compare both normalizations before
  selecting any common three-dimensional baseline.

Source audit of Lian et al. (2025):

- the arXiv source package has been downloaded internally under
  `vertical_gravity_hmg/data/external/lian2025_source`;
- Lian et al. reconstruct the local vertical profile from Gaia and the radial
  surface-density profile from APOGEE, after selection-function corrections;
- they explicitly report that the APOGEE radial profile gives a local surface
  density of `43.218 Msun pc^-2`, significantly above the Gaia value of
  `31.563 Msun pc^-2`. They adopt the Gaia measurement as more accurate and
  recalibrate the APOGEE radial surface-density profile with it;
- the Lian (2022)/Wang (2026) local priors used in branch B imply
  `44.025 Msun pc^-2`, which is close to the unrecalibrated APOGEE
  normalization identified by Lian et al. (2025);
- the source package contains the radial mass-profile figure but no
  machine-readable radial-density table. Branches D and E therefore apply
  the Lian (2025) Gaia local normalization to the simpler Lian (2022)
  broken-exponential geometry. They are informative local-normalization
  tests, not faithful reconstructions of the complete measured Lian (2025)
  radial profile;
- a publication-grade implementation of the complete Lian (2025) profile
  requires a machine-readable table from the authors or a clearly labelled
  digitization of their radial profile as a temporary internal approximation.

The goal is to avoid absorbing a baryonic mismatch into gravity-model
parameters.

## Implemented branch audit

The first modular audit is implemented in:

- `scripts/audit_baryonic_3d_branches.py`;
- `scripts/audit_gas_vertical_resolution.py`.

The scripts export reproducible tables under `data/baryonic_3d_*.csv`. They
do not feed the publication figure.

The Newtonian branch definitions are:

| Branch | Stellar disc | Central component | Gas |
| --- | --- | --- | --- |
| A | literal Imig (2025) populations | Wang (2026) Gaussian bulge | McMillan (2017) |
| B | Imig vertical shapes reweighted to the Lian (2022) geometry and Wang (2026) local priors | Wang (2026) Gaussian bulge | McMillan (2017) |
| C | as B | azimuthally averaged Sormani (2022) bar | McMillan (2017) |
| D | Imig vertical shapes reweighted to the Lian (2022) geometry but normalized to the local stellar surface density of Lian (2025) | Wang (2026) Gaussian bulge | McMillan (2017) |
| E | as D | azimuthally averaged Sormani (2022) bar | McMillan (2017) |

The current converged working grid uses `dR = 0.25 kpc` and
`dz = 0.0625 kpc`. The resulting summary is:

| Branch | `M_bar` [`Msun`] | `Sigma_bar(R_sun)` [`Msun pc^-2`] | RMS `Delta v_N`, 1--20 kpc [`km s^-1`] | RMS `Delta v_N`, 5--20 kpc [`km s^-1`] |
| --- | ---: | ---: | ---: | ---: |
| A | `8.5724e10` | `42.307` | `46.59` | `18.47` |
| B | `5.1877e10` | `56.303` | `35.41` | `41.67` |
| C | `4.8857e10` | `56.348` | `37.93` | `44.83` |
| D | `4.6539e10` | `43.841` | `39.77` | `48.69` |
| E | `4.3519e10` | `43.886` | `42.48` | `52.14` |

Here `Delta v_N` is measured relative to the currently adopted hybrid radial
baryonic diagnostic. It is a diagnostic discrepancy, not a fitting
objective. None of these physical branches should be forced to match that
hybrid curve before its provenance is resolved.

### What the first audit establishes

1. The Sormani bar is not the dominant uncertainty for the Wang vertical
   measurements. Replacing the Gaussian bulge by the axisymmetrized Sormani
   bar changes `Phi_z` by an RMS of only `0.98 km^2 s^-2` over the Wang
   locations, with a maximum absolute change of `2.77 km^2 s^-2`.
2. The stellar normalization is the dominant uncertainty. The Lian
   (2022)/Wang (2026) priors imply `Sigma_star(R_sun) = 44.025 Msun pc^-2`,
   whereas the Lian (2025) total local stellar surface density is
   `31.563 Msun pc^-2`. The corresponding radial rescaling factor is
   `0.71693`.
3. The literal Imig population sum, the Lian/Wang prior normalization, and
   the lower Lian (2025) normalization are materially different physical
   hypotheses. They must remain separate sensitivity branches until their
   definitions, remnant treatment, and integrated-mass conventions are
   reconciled.
4. Branches D and E are local-normalization sensitivity tests, not complete
   Lian (2025) reconstructions, because the machine-readable APOGEE radial
   profile is not distributed in the arXiv source package.
5. Branch C is not the full Hunter (2024) potential. It translates only the
   public Sormani bar density into the present axisymmetric solver. The full
   Hunter branch still requires AGAMA compilation or a validated translation
   of its nuclear components.

### Gas-grid convergence

The historical uniform grid had `dz = 0.125 kpc`, while the McMillan H I and
H2 scale heights are `0.085` and `0.045 kpc`. A dedicated convergence audit
gives:

| `dz` [`kpc`] | Grid gas mass [`Msun`] | Fractional mass bias | Maximum `Delta Phi_z` relative to previous grid [`km^2 s^-2`] |
| ---: | ---: | ---: | ---: |
| `0.1250` | `1.192654e10` | `2.50e-3` | -- |
| `0.0625` | `1.189701e10` | `1.44e-5` | `4.41` |
| `0.03125` | `1.189696e10` | `1.05e-5` | `0.62` |

The `dz = 0.0625 kpc` grid is the current working compromise. A final
publication-grade solve should either adopt `dz = 0.03125 kpc` or report the
remaining sub-`1 km^2 s^-2` gas-resolution sensitivity.

## Proposed audit sequence

1. Freeze the publication figure and manuscript.
2. Keep the Imig stellar disc as the executable reference branch. Completed.
3. Add an azimuthally averaged Sormani bar/bulge branch and compare its
   Newtonian `v_N(R)` and `Phi_z(R,z)` against the existing Gaussian bulge.
   Completed for the Sormani bar density.
4. Use the exported axisymmetric Hunter/Sormani potential as the first
   whole-Galaxy bar/bulge control and isolate its inner component changes.
5. Inspect the public Johannesson/GALPROP gas implementation and build an
   axisymmetric density table if reproducible.
6. Quantify component-by-component changes:
   - stellar disc;
   - bar/bulge;
   - gas;
   - total Newtonian radial curve;
   - total Newtonian vertical potential.
7. Compare each candidate against:
   - the adopted hybrid radial baryonic diagnostic;
   - Wang et al. vertical radii and heights;
   - local stellar-density and surface-density controls.
8. Only after selecting one documented common three-dimensional baryonic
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
- Hunter et al. (2024): https://arxiv.org/abs/2403.18000
- AGAMA: https://github.com/GalacticDynamics-Oxford/Agama
- Johannesson et al. (2018): https://arxiv.org/abs/1802.08646
- McMillan (2017): https://arxiv.org/abs/1608.00971
- Ferriere et al. (2007): https://arxiv.org/abs/astro-ph/0702532
- Everall et al. (2022): https://arxiv.org/abs/2111.08043
- Lian et al. (2025): https://arxiv.org/abs/2508.13665

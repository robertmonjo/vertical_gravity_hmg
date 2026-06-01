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

## McGaugh radial reconstruction: value and circularity boundary

The public Milky Way model pages maintained by Stacy McGaugh provide a
machine-readable radial reconstruction:

- model index: `https://astroweb.case.edu/ssm/models/`;
- velocity decomposition:
  `https://astroweb.case.edu/ssm/models/MW2018model.dat`;
- decomposition with surface densities:
  `https://astroweb.case.edu/ssm/models/MW2018modelWSD.dat`;
- McGaugh (2018), RNAAS 2, 156, DOI:
  `10.3847/2515-5172/aadd4b`, arXiv: `1808.09435`;
- McGaugh (2019), ApJ 885, 87, DOI:
  `10.3847/1538-4357/ab479b`, arXiv: `1909.02011`.

The table includes `R`, the radial rotation contributions of the bulge, gas,
stellar disc, and halo, and the associated bulge, disc, and gas surface
densities. The tabulated baryonic masses are:

- disc: `4.93e10 Msun`;
- bulge: `1.28e10 Msun`;
- gas: `1.216e10 Msun`.

This is particularly valuable because it resolves the non-monotonic radial
structure that is absent from a two-component smooth broken exponential.
McGaugh (2019) interprets the disc `bumps and wiggles` as the imprint of
massive spiral arms and uses them to reconcile stellar and interstellar-gas
rotation curves.

The reconstruction has a clear model-dependence boundary. It is obtained by
fitting terminal velocities using the radial acceleration relation (RAR).
Therefore it is not an independent baryonic-density measurement in the same
sense as selection-function-corrected star counts. If adopted literally as
the common baryonic baseline, it may favour MOND/RAR-like theories because
the inferred baryonic profile has already been conditioned on a MOND-like
radial relation. This does not make the table incorrect or uninformative. It
means that it should be used with an explicit label:

- as a high-resolution radial MOND/RAR-informed control;
- as a source of relative radial morphology;
- not as the sole theory-neutral normalization of a joint radial--vertical
  gravity comparison.

The converse caveat applies to the Lian (2022)/Wang (2026) smooth
broken-exponential baseline. It is motivated by selection-function-corrected
stellar-population work and carries independent local-density priors, but its
lower and smoother inner baryonic contribution leaves more radial support to
a dark halo. In a gravity comparison this can improve CDM relative to
MOND-like theories. The scientifically useful statement is therefore not
that either analysis is biased, but that the inferred gravity ranking is
sensitive to the provenance and geometry of the baryonic baseline.

### Defensible role of the McGaugh branch

The McGaugh reconstruction can nevertheless be used as a principal
high-resolution branch if the scientific claim is stated at the correct
level. The intended conclusion is not that HMG is selected over every
alternative by a theory-neutral likelihood. The narrower and defensible
question is whether HMG remains competitive with CDM when every gravity
solver inherits the same radially resolved baryonic input.

This comparison is informative because the McGaugh table preserves
inner-Galaxy structure that is smoothed out by the compact Lian/Wang
parametrization. Its RAR conditioning must remain explicit in the manuscript
and prevents the radial chi-square from being interpreted as wholly
independent evidence for MOND-like behaviour. Conversely, the smoother and
less massive Lian/Wang inner disc predicts a smaller Newtonian baryonic
acceleration. It necessarily assigns a larger fraction of the observed
radial support to a halo and is therefore structurally more favourable to
CDM. This is a model-comparison sensitivity, not evidence that either group
has selected an improper prior.

The reporting rule should be:

1. apply each baryonic branch consistently to every gravity model;
2. label the McGaugh branch as `RAR-conditioned`;
3. use the McGaugh branch to test HMG competitiveness, not neutral model
   selection;
4. quantify robustness with Lian/Wang and Imig sensitivity branches;
5. reserve any strong theory-ranking statement for conclusions stable across
   the documented baryonic family.

### Proposed McGaugh sensitivity branches

Two further internal branches should be implemented:

| Branch | Radial stellar surface density | Vertical conditional profile | Intended use |
| --- | --- | --- | --- |
| F | literal McGaugh (2018) `Sigma_disk(R)` | population-resolved Imig (2025) `p(z|R)` | RAR-informed control; do not present as theory neutral |
| G | theory-neutral smooth profile multiplied by relative McGaugh residual structure `Sigma_McGaugh(R)/Sigma_McGaugh,smooth(R)` | population-resolved Imig (2025) `p(z|R)` | morphology sensitivity audit |

In equations,

```text
rho_F(R,z) = Sigma_McGaugh(R) p_Imig(z|R),

rho_G(R,z) = Sigma_neutral(R)
             [Sigma_McGaugh(R) / Sigma_McGaugh,smooth(R)]
             p_Imig(z|R).
```

Here `p_Imig(z|R)` is normalized to unit surface density at each radius. The
construction preserves Imig's observed vertical structure while isolating
the effect of McGaugh's radial morphology. For branch G,
`Sigma_neutral(R)` must be stated explicitly. The preferred choice is the
complete Lian (2025) radial table when available from the authors. Until
then, a clearly labelled Lian (2022) or spline sensitivity surrogate may be
used internally, but not promoted to the definitive publication baseline.

### Implemented McGaugh-conditioned QUMOND branch

Branch F has now been implemented as a reproducible internal control in
`scripts/build_qumond_mcgaugh_3d.py`. The public
`MW2018modelWSD.dat` table supplies `Dbulge`, `Ddisk`, and `Dgas` in addition
to the radial component velocities. The implemented density uses:

1. literal McGaugh projected bulge, stellar-disc, and gas surface densities
   for `R <= 25 kpc`;
2. a cubic-Hermite blend over `25 < R < 45 kpc`;
3. the Wang/Lian baseline beyond `45 kpc`;
4. the Wang/Lian component shapes in `z`, normalized column by column so that
   each integral over `z` matches the adopted projected density.

This first implementation uses the compact Wang/Lian vertical closure rather
than the population-resolved Imig closure proposed above. It is intentionally
labelled `McGaugh-conditioned 3D`, because its inner radial profile remains
RAR-informed. The source table is included as `data/MW2018modelWSD.dat`; the
outputs are stored under `data/qumond_mcgaugh_3d_*.csv`.

The Newtonian reconstruction has total baryonic mass
`7.36177e10 Msun` and reproduces the Fig. 3 hybrid radial baseline with
`rms(v_N) = 4.0160 km/s` over `1 <= R <= 60 kpc`. This improves substantially
upon the earlier smooth Wang-profile reweighting, which had
`rms(v_N) = 10.0611 km/s` and saturated its maximum inner stellar weight
`w = 4`.

| QUMOND branch | `chi2_radial` | `chi2_vertical` | diagnostic `chi2_nu` |
| --- | ---: | ---: | ---: |
| simple | 435.7 | 747.2 | 6.035 |
| standard | 7162.0 | 151.9 | 37.32 |
| RAR | 745.7 | 660.6 | 7.175 |

These are internal diagnostics on the current `N = 196` primary vector. They
do not enter Fig. 3. The improved Newtonian radial reconstruction confirms
that the literal McGaugh surface-density table is useful. The remaining
vertical tension demonstrates that the vertical closure must be audited
before any QUMOND curve is promoted to the manuscript. The next branch should
replace the compact Wang/Lian conditional profiles with population-resolved
Imig `p(z|R)` profiles while preserving the same McGaugh projected surface
densities.

That follow-up branch has also been implemented in
`scripts/build_qumond_mcgaugh_imig_3d.py`. It retains the literal McGaugh
projected densities and uses the tapered, population-resolved Imig stellar
shape as the vertical conditional profile; the gas and bulge shapes remain
the reproducible Wang/Lian controls.

| McGaugh-conditioned closure | `rms(v_N)` [km/s] | QUMOND simple `chi2_nu` | QUMOND standard `chi2_nu` | QUMOND RAR `chi2_nu` |
| --- | ---: | ---: | ---: | ---: |
| compact Wang/Lian | 4.0160 | 6.035 | 37.32 | 7.175 |
| population-resolved Imig stellar closure | 3.3745 | 4.214 | 36.37 | 5.231 |

For the Imig-closure branch, the detailed simple-QUMOND split is
`chi2_radial = 368.4` and `chi2_vertical = 457.6`; the RAR-QUMOND split is
`632.9` and `392.5`. The improvement confirms that the vertical conditional
profile matters materially. These numbers remain internal diagnostics: the
branch has not yet been adopted in Fig. 3 and should not be interpreted as a
validated final QUMOND prediction.

An alternative diagnostic rendering has been generated as
`figures/fig3_alternative_qumond_mcgaugh_imig.png`. It preserves the
publication Fig. 3 and overlays only the best current QUMOND branch:
`QUMOND simple 3D diagnostic [McGaugh+Imig]`. The corresponding plotting
script and table are:

- `scripts/make_fig3_alternative_qumond.py`;
- `data/fig3_alternative_qumond_mcgaugh_imig_summary.csv`.

The alternative figure is for visual assessment only. It does not replace
the primary figure and is not referenced by `main.tex`.

The refined alternative rendering replaces the pale-green published
McGaugh MOND line with the formal
`QUMOND simple 3D [McGaugh+Imig]` prediction while preserving the same visual
role. It also classifies the adopted baryonic baseline as a model-dependent
observation, moves the upper-panel radial label closer to its axis, enlarges
the observation legends, and shortens the Wang (2020) labels. The secondary
Wang points are labelled `Wang et al. 2020 Table A1 compilation`: they cannot
be summarized honestly as a single KG or BHB tracer sample because Table A1
combines heterogeneous literature measurements and methods. The exact
source identity remains encoded row by row in
`data/fig2_observational_catalog.csv`.

### Promotion criterion for the consolidated figure

The QUMOND branch is now sufficiently mature to be discussed seriously in
the manuscript as a formal three-dimensional McGaugh-conditioned prediction.
Its radial resemblance to the published McGaugh line is expected and is a
useful consistency check, because both inherit the same RAR-informed inner
surface-density reconstruction.

It is not yet rigorous to claim that every gravity model in the alternative
figure has been propagated through the same common `rho_b(R,z)`. QUMOND uses
the explicit McGaugh+Imig three-dimensional density, whereas the currently
displayed STVG, CDM, and HMG branches still inherit their established cached
pipelines. Before promoting the alternative PNG to the unique consolidated
publication figure, the next calculation should rerun STVG, CDM, and HMG
from the same McGaugh+Imig Newtonian density and quantify the changes in both
`v_c(R)` and `Phi_z(R,z)`.

### Implemented common-density Fig. 3b audit

The common-density rerun has now been implemented in:

- `scripts/build_fig3b_common_mcgaugh_imig_models.py`;
- `scripts/make_fig3b_alternative_common_mcgaugh_imig.py`.

The rendered diagnostic is:

- `figures/fig3b_alternative_common_mcgaugh_imig.png`.

Every displayed model now inherits the same McGaugh-conditioned,
Imig-closure three-dimensional density. The primary fit vector contains
`152` model-independent radial constraints and `44` Wang vertical-potential
constraints. The branches are:

1. simple and standard QUMOND, propagated without refitting from the common
   `rho_b(R,z)`;
2. STVG, with the Yukawa field solved over the common density, fixed
   `mu = 0.0678 kpc^-1`, and one jointly fitted `alpha`;
3. NFW and Einasto CDM, with spherical halo parameters jointly fitted around
   the same Newtonian baryonic potential;
4. anisotropic HMG, with the total effective radial relation and the spatial
   projected vertical relation jointly fitted under `s_R,s_z >= 1`.

| Model | Parameters | `chi2_radial` | `chi2_vertical` | `chi2_nu` |
| --- | --- | ---: | ---: | ---: |
| QUMOND simple 3D | fixed common `rho_b` | 368.4 | 457.6 | 4.214 |
| QUMOND standard 3D | fixed common `rho_b` | 7063.3 | 66.2 | 36.37 |
| STVG | `alpha=5.4939`, fixed `mu=0.0678` | 960.8 | 75.4 | 5.314 |
| CDM NFW | `logrho=-0.49595`, `logrs=1.28786` | 340.2 | 84.2 | 2.188 |
| CDM Einasto | `logrho=-0.45488`, `logrs=1.00938`, `alpha=0.58741` | 294.6 | 82.1 | 1.952 |
| HMG anisotropic | `s_R=2.3934`, `s_z=2.4916` | 413.5 | 65.1 | 2.467 |

The common baryonic reconstruction materially changes the comparison. Einasto
and NFW CDM improve relative to the earlier mixed-pipeline rendering. HMG
remains competitive on the primary vector, with a particularly good vertical
projection but a somewhat larger radial chi-square than the CDM branches.
Its outer rise beyond approximately `100 kpc` is now visually exposed and
must be treated as an important physical diagnostic. The extrapolated regime
should be confronted with the halo-tracer sensitivity vector and with the
expected HMG return towards the Newtonian regime before promoting this branch
to a consolidated publication figure.

Fig. 3b remains internal. It is a substantially stronger candidate for the
future consolidated figure because the displayed model families now share
one explicit `rho_b(R,z)`, but its outer-radius treatment and sensitivity
statistics still require a dedicated audit.

### What each external source contributes

| Source | Main contribution | Main limitation for the common 3D solver |
| --- | --- | --- |
| Lian et al. (2022) | selection-function-corrected MAP density geometry; broken exponential and flaring | compact thin-plus-thick summary suppresses population detail and azimuthal structure |
| McGaugh (2018, 2019) | public high-resolution radial surface densities and component forces, including spiral-arm-scale radial structure | RAR-informed inversion; not a theory-neutral 3D mass measurement |
| Imig et al. (2025) | public population-resolved 3D APOGEE density fits for 186 valid populations | constrained to `R <= 20 kpc`; literal normalization differs from other recent estimates |
| Lian et al. (2025) | Gaia local normalization and APOGEE radial reconstruction, with a lower total stellar mass | arXiv package does not include a machine-readable radial-density table |
| Everall et al. (2022) | independent Gaia-based local vertical-density control | solar-neighbourhood control rather than a full Galactic reconstruction |
| Wu et al. (2026) | 8.4 million Gaia red-clump tracers; radial breaks, azimuthal dependence, flaring, and a 5--7 kpc bump | tracer density is not yet an executable stellar mass-density product |
| Sormani et al. (2022) | analytic non-axisymmetric X-shaped bar distributed through AGAMA | central component only; must be combined with an outer-disc model |
| Hunter et al. (2024) | realistic whole-Galaxy control potential with bar, nuclear structures, discs, gas, and optional spirals | AGAMA branch requires compilation or a validated translation; it is a control rather than the selected common baseline |
| McMillan (2017) | simple reproducible H I and H2 density laws | axisymmetric smooth gas model |
| Johannesson et al. (2018) | empirical 3D gas distribution with warp, flaring, arms, and central structure | not yet available as a lightweight drop-in density evaluator for the present solver |

### If author tables are difficult to obtain

Contacting the authors remains worthwhile, especially for the
machine-readable Lian (2025) radial stellar-mass profile and any
mass-calibrated Wu et al. (2026) product. However, the work need not stop if
responses are delayed:

1. retain Lian (2022)/Wang (2026) as the fully specified reference branch;
2. use Lian (2025) local normalization as an explicitly limited sensitivity
   test;
3. use McGaugh literally only as an RAR-informed radial control;
4. use the relative McGaugh residual structure as a morphology perturbation;
5. report the spread across these documented branches as baryonic-model
   sensitivity rather than hiding it in gravity-model parameters.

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
5. Should McGaugh's relative radial residual structure be applied to a
   theory-neutral smooth profile as branch G before author-provided Lian
   (2025) tables become available?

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
- McGaugh (2018): https://arxiv.org/abs/1808.09435
- McGaugh model tables: https://astroweb.case.edu/ssm/models/
- McGaugh (2019): https://arxiv.org/abs/1909.02011

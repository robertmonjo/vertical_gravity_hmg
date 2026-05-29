# Milky Way rotation-curve source inventory

This file tracks original sources considered for the extended radial Fig. 2.
The Wikimedia/Commons file `Rotation curve Milky Way.svg` is used only as a
source map. Numerical points should be taken from the original papers, their
machine-readable tables, or explicitly documented derived conversions.

## Sources already used

### Wang et al. (2026)

- Role: main Fig. 1 rotation curve and vertical-potential constraints.
- Data used: public tables parsed from the arXiv source.
- Current use: black rotation-curve points in Fig. 2; all Fig. 1 fitting.

### Feng et al. (2026), Gaia DR3 Cepheids

- Reference: Feng, Huang, Zhang & Liu, MNRAS 546, stag011.
- DOI: `10.1093/mnras/stag011`.
- Role: independent inner/outer disc rotation-curve check over
  `6 < R < 18 kpc`.
- Data used: Table 1 values for `R`, `V_c`, and `sigma_Vc`.
- Local file: `data/feng2026_cepheid_rotation_curve.csv`.
- Current use: magenta hexagons in Fig. 2.

### Deason et al. (2021)

- Reference: Deason et al., MNRAS 501, 5964.
- DOI: `10.1093/mnras/staa3984`.
- Role: outer-halo mass constraint.
- Data used: `M(<100 kpc)` converted to equivalent circular speed via
  `v_c = sqrt(G M(<R) / R)`.
- Current use: square marker in Fig. 2.

### Callingham et al. (2019)

- Reference: Callingham et al., MNRAS 484, 5453.
- DOI: `10.1093/mnras/stz365`.
- Role: satellite-dynamical Milky Way virial-scale constraint.
- Data used: representative virial mass/radius converted to equivalent
  circular speed. This is an interpretive diagnostic, not a disc rotation
  curve measurement.
- Current use: diamond marker in Fig. 2.

## Sources identified from the Commons figure

The Commons description lists the following source papers. These should be
checked one by one for machine-readable or tabulated data before being added
to Fig. 2.

### McGaugh (2018)

- DOI: `10.3847/2515-5172/aadd4b`.
- Role in Commons file: precise Milky Way rotation-curve model for
  Galactocentric distance calibration.
- Status: identified, not yet imported.

### McClure-Griffiths & Dickey (2007)

- DOI: `10.1086/522297`.
- Role: fourth-quadrant subcentral-point kinematics.
- Status: identified, not yet imported.

### McClure-Griffiths & Dickey (2016)

- DOI: `10.3847/0004-637X/831/2/124`.
- Role: uniform inner-Galaxy H I terminal-velocity curve.
- Status: identified, not yet imported.

### Eilers et al. (2019)

- DOI: `10.3847/1538-4357/aaf648`.
- Role: APOGEE/Gaia red-giant circular-velocity curve over roughly
  `5 <= R <= 25 kpc`.
- Status: included in Fig. 2 as the published linear summary trend
  `v_c(R_sun)=229.0 km/s` with slope `-1.7 km/s/kpc`. The full tabulated
  curve should still be imported from the authors' data release when needed.

### McGaugh (2019)

- DOI: `10.3847/1538-4357/ab479b`.
- Role: spiral-arm imprint on the Galactic rotation curve.
- Status: identified, not yet imported.

### Portail et al. (2017)

- DOI: `10.1093/mnras/stw2819`.
- Role: inner bulge/bar dynamical modelling.
- Status: identified, not yet imported.

### Reid et al. (2019)

- DOI: `10.3847/1538-4357/ab4a11`.
- Role: high-mass star-forming region parallaxes and Milky Way structure.
- Status: included in Fig. 2 as the original-source solar-circle summary
  `R_0=8.15 kpc`, `Theta_0=236 km/s`.

### Wang et al. (2022)

- DOI listed by Commons: `10.1093/mnras/stac2036`.
- Role: Milky Way mass from K giants and BHB stars using LAMOST,
  SDSS/SEGUE, and Gaia.
- Status: included as Bird et al. (2022) virial-mass constraints for the K
  giant and BHB samples, converted to equivalent circular speed at `R_200`.

### Wang et al. (2023)

- DOI relevant to Gaia DR3 extended disc rotation curve:
  `10.1093/mnras/stad989`.
- Role: Gaia DR3 disc rotation curve to approximately 30 kpc.
- Status: identified, should be checked as a priority because it extends the
  disc farther than the Cepheid sample.

### Sofue (2020)

- DOI: `10.3390/galaxies8020037`.
- Role: review/compilation of Milky Way rotation and mass data.
- Status: identified, useful as a compilation, but original tracers should be
  preferred when the same points are available from primary sources.

### Watkins et al. (2019)

- DOI: `10.3847/1538-4357/ab089f`.
- Role: Gaia DR2 halo globular-cluster mass estimate.
- Status: included in Fig. 2 as the enclosed-mass point
  `M(<39.5 kpc)=0.42e12 Msun`, converted to equivalent circular speed.

### Wang et al. (2020)

- DOI: `10.1007/s11433-019-1541-6`.
- Role: review of Milky Way mass determinations.
- Status: cited by the Wikipedia figure but not plotted, because it is a
  review/synthesis rather than a single independent rotation-curve data set.

## Working rule

For publication-quality comparison, Fig. 2 should distinguish:

1. direct rotation-curve measurements (`R`, `V_c`, uncertainty);
2. inferred enclosed-mass constraints converted to an equivalent circular
   speed;
3. external analogue constraints such as weak-lensing BTFR bands.

Only class 1 is a true rotation curve. Classes 2 and 3 are useful diagnostics
for the large-radius HMG behaviour, but they should not be fitted together
with the disc rotation curve unless the likelihood is reformulated.

## HMG radial-scale convention

The local scale parameter `s` is not treated as a radial function. Fits may use
constant anisotropic values `s_R` and `s_Z`, because the disc environment can
be sampled differently in the radial and vertical directions. Any radial
variation must instead enter through the environmental neighbourhood density,
or equivalently through an explicitly modelled `epsilon_H(R)`, not through an
ad hoc `s(R)`.

# Vertical Gravity HMG Benchmark

This folder contains a first reproducible benchmark against Wang et al. (2026),
arXiv:2605.10857, using the numerical tables and baryonic model stated in the
paper supplement.

## Inputs

The script parses the arXiv source file downloaded to:

`tmp/wang2026_source/prl_.tex`

and writes:

- `data/wang2026_rotation_curve.csv`
- `data/wang2026_vertical_potential.csv`

These correspond to the paper's Tables S1 and S2.

## Baryonic Model

The implemented Milky Way baryonic model follows the supplement:

- thin and thick stellar disks with broken-exponential radial profiles;
- flaring exponential vertical profiles;
- HI and H2 gas disks from the fixed McMillan-like formula;
- a two-component spherical Gaussian bulge.

The disk and gas fields are computed by direct axisymmetric volume integration.
The bulge is handled analytically.

## Compared Models

- Newtonian baryons.
- Algebraic MOND proxies: simple, standard, and RAR interpolation functions.
- MOND with a free global `a0` scale.
- HMG scalar proxy using the published local acceleration expression.
- HMG scalar proxy with a free amplitude `beta`.
- HMG anisotropic diagnostic with radial amplitude `beta` and vertical coupling
  `lambda_z`.
- Experimental finite-difference solvers:
  - `Newton-solver`: cylindrical Poisson solve.
  - `QUMOND-standard-solver`: Newtonian Poisson solve plus phantom-density
    Poisson solve for the standard interpolation function.
  - `STVG-solver`: cylindrical Helmholtz solve for the Yukawa field.

The MOND entries are scalar proxies, not a full QUMOND Poisson solve. They are
included as a sanity check and qualitative comparison. The HMG anisotropic model
is a diagnostic parameterization, not yet a derived galactic HMG field equation.
The solver entries are first-pass numerical diagnostics. The STVG Helmholtz
solver still needs validation against the direct Yukawa integral before being
used as a publication-grade curve.

## Run

From the repository root:

```powershell
python vertical_gravity_hmg\run_comparisons.py
```

Outputs:

- `outputs/model_comparison_summary.csv`
- `outputs/rotation_model_predictions.csv`
- `outputs/vertical_potential_model_predictions.csv`
- `figures/rotation_comparison.png`
- `figures/vertical_potential_comparison.png`

For the detailed Fig. 1 reproduction workflow, including the STVG low-radius
kernel correction and the Einasto MAP-vs-median issue, see:

`FIG1_REPRODUCTION_METHODOLOGY.md`

## Canonical article project

This directory is the canonical local and synchronized project. There is no
separate working clone. The manuscript is `main.tex`, publication figures are
in `figures/`, promoted reproducibility scripts are in `scripts/`, and
exploratory or superseded programs are in `old_scripts/`.

The full working methodology, rejected alternatives, and candidate analyses
are documented in:

`docs/internal_doc.tex`

The current article figures are:

- Fig. 1: `figures/fig1_baryonic_density_spiral_tracers.png` — face-on surface
  density (hybrid-centre calibration) with Reid+2019 spiral arm loci.
- Fig. 2: `figures/fig2_consolidated.png` — consolidated radial+vertical
  comparison across all gravity models (MC100 stochastic ensemble).

Superseded intermediate figures have been moved to `figures/old_figures/`.

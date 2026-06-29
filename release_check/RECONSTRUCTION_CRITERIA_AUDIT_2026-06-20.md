# release2 baryonic-reconstruction criteria audit (2026-06-20)

This audit checks whether `release2` follows the baryonic-reconstruction
criteria stated in `../main.tex`.

## Verdict

`release2` is not yet a faithful reproduction of the manuscript pipeline.
The gravity-model calculations completed, but the baryonic ensemble used by
`release2` does not fully match the criteria described in the paper.
Therefore the latest `release2` chi-square values should be treated as a
diagnostic run, not as manuscript-ready numbers.

## Manuscript criteria

The manuscript states that the primary fit uses:

- `N = 196` constraints: 152 model-independent radial kinematic points plus
  44 Wang et al. vertical-potential measurements.
- A mass-constrained stochastic MC100 baryonic ensemble.
- Five documented baryonic families: McGaugh/Imig, Wang/Lian, McMillan,
  de Salas, and Barros.
- The five families are conditioned on the same inner-radial baryonic
  information, so the ensemble propagates baryonic systematics rather than
  a single ad hoc radial rescaling.
- Every gravity model uses the same baryonic realization: radial `v_N(R)`
  and the corresponding three-dimensional Newtonian potential `Phi_N(R,z)`.

## Detected mismatch 1: wrong baryonic draw source

File: `vgrav/baryonic.py`, function `load_baryon_band()`.

Current behaviour:

```python
p = Path(path) if path is not None else _DATA_DIR / "baryon_band.csv"
```

This means the MC100 generator uses `data/baryon_band.csv`.
However, `release2/data/baryonic_target_band.csv` contains the conditioned
target percentiles explicitly named in the consolidated figure products:

```text
Baryonic_target_p5, Baryonic_target_p16, Baryonic_target_p50,
Baryonic_target_p84, Baryonic_target_p95
```

The manuscript figure caption describes the plotted pale-blue band as the
MC100 baryonic-realization interval, while the five author families are
shown as dotted contextual curves.  The release2 generator currently mixes
these two layers.

Concrete comparison at selected radii:

| R [kpc] | canonical fig2 p50 | release2 target-band p50 | release2 raw hybrid centre |
|---:|---:|---:|---:|
| 5  | 196.66 | 197.68 | 196.61 |
| 8  | 187.29 | 186.67 | 186.71 |
| 20 | 122.99 | 124.15 | 123.88 |
| 50 | 77.48  | 75.63  | 76.00  |

The medians are close, but the uncertainty interpretation differs.  The
script must explicitly state and use the same target layer as the manuscript.

## Detected mismatch 2: radial-calibrated 3D density does not preserve the adopted radial baryonic curve

Files:

- `vgrav/baryonic.py`, functions `solve_radial_weights()` and
  `calibrate_radial_density()`.
- `scripts/step1_build_baryonic_mc100.py`, full MC100 regeneration path.

The generated release2 baryonic MC100 radial curve has:

| R [kpc] | release2 baryonic p16 | release2 baryonic p50 | release2 baryonic p84 |
|---:|---:|---:|---:|
| 5  | 176.54 | 198.82 | 206.28 |
| 8  | 169.27 | 188.99 | 199.39 |
| 20 | 111.82 | 121.82 | 130.91 |
| 50 | 98.33  | 101.81 | 105.02 |

This is inconsistent with the canonical figure products at large radius:

| R [kpc] | canonical p16 | canonical p50 | canonical p84 |
|---:|---:|---:|---:|
| 50 | 75.12 | 77.48 | 80.78 |

The problem is not a small rounding difference.  At `R ~ 50 kpc`, the
release2 reconstructed three-dimensional density predicts a baryonic
Newtonian circular speed about `24 km/s` higher than the canonical baryonic
curve.

Likely technical cause:

- The release2 radial-calibration basis uses a single parametric template
  with stellar radial weights on `CONTROL_R`.
- It does not reproduce the five-family 3D baryonic realizations directly.
- Outer priors and the fixed gas/bulge template can force the reconstructed
  3D mass profile away from the accepted radial `v_N(R)` target.

This violates the manuscript criterion that the radial `v_N(R)` and the
three-dimensional `Phi_N(R,z)` correspond to the same adopted baryonic
realization.

## Detected mismatch 3: observational catalogue includes 263 radial plotting rows

File: `outputs/fig2_observational_data.csv`.

Current generated catalogue:

- `radial`: 263 rows.
- `vertical`: 44 rows.

The manuscript fit uses 152 radial points.  The fitting code appears to use
`radial_fit_arrays(... fig2_observational_catalog.csv)` and should filter
`kind=direct_rotation` and `used_in_fit=true`, but the plotted catalogue
contains additional radial context rows.  This is acceptable only if:

1. The 152 rows entering chi-square are explicitly audited.
2. The figure visually separates fit points from context points.
3. The release documentation never implies that all 263 radial rows are used
   in the fit.

This needs a direct count test in the release checklist.

## Detected mismatch 4: manuscript table and release2 results no longer agree

The current `main.tex` table reports, for example:

- QUMOND Simple: `chi2_nu = 7.7^{+18.6}_{-3.9}`
- STVG: `chi2_nu = 7.0^{+18.6}_{-4.0}`
- CDM Einasto: `chi2_nu = 2.5^{+1.0}_{-0.5}`
- HMG: `chi2_nu = 2.9^{+4.3}_{-0.6}`

The latest release2 diagnostic run gives:

- QUMOND Simple: `14.138`
- STVG: `16.758`
- CDM Einasto: `2.881`
- HMG: `3.319`

This discrepancy is consistent with the baryonic-reconstruction mismatch
above.  The release2 numbers must not replace the manuscript table until the
baryonic ensemble is corrected.

## Required correction

The release pipeline should be reorganized so that Step 1 does one of the
following, in order of preference:

1. Reproduce the consolidated five-family MC100 products directly from the
   accepted author-family density realizations, with the same conditioning
   and stochastic weighting used for the manuscript figure.
2. If the release is meant to be lightweight, copy the already-consolidated
   per-draw baryonic radial/vertical CSV products into `release2/data` and
   treat them as frozen inputs, with a clear provenance note.
3. Only as a diagnostic option, generate the current radial-weighted
   approximate density closure; this should be labelled approximate and
   disabled by default.

The publication-default path must reproduce the accepted baryonic `v_N(R)`
band at both inner and outer radii before fitting any gravity model.


# Publication rerun acceptance report (2026-06-21)

## Status

The source-to-products computation completed successfully. The corrected
pipeline regenerated the five-family baryonic construction, the stochastic
MC100 ensemble, all gravity fits, the common-s HMG branch, the consolidated
figure, the observational export, and the 100-draw model table.

The numerical products pass the release acceptance checks. The abstract,
results, model table, paired HMG--Einasto comparison, chi-square equation,
and data-availability description in main.tex were reconciled with this rerun.

## Verified data and baryonic checks

- Primary fit vector: 152 radial plus 44 vertical constraints, N = 196.
- Observational export: exactly 152 radial and 44 vertical rows marked as
  fitted; model-dependent rows remain plotting context.
- MC100: 100 draws for every prescription.
- Five baryonic families: McGaugh/Imig, Wang/Lian, McMillan, de Salas, Barros.
- Regenerated baryonic p16/p50/p84 [km/s]:
  - R=5 kpc: 188.280 / 196.661 / 206.205
  - R=8 kpc: 178.957 / 187.371 / 195.825
  - R=20 kpc: 118.504 / 123.025 / 128.876
  - R=50 kpc: 75.021 / 77.383 / 80.673
- The R=50 kpc median reproduces the accepted low-outer-mass branch, not the
  rejected approximately 102 km/s diagnostic.

## Regenerated chi-square percentiles

Values are p16 / p50 / p84 of reduced chi-square over the same MC100 family.

| Prescription | n | p16 | p50 | p84 |
|---|---:|---:|---:|---:|
| QUMOND Simple 3D | 0 | 3.911 | 5.857 | 11.487 |
| QUMOND Standard 3D | 0 | 29.935 | 50.615 | 71.322 |
| QUMOND MLS/RAR 3D | 0 | 3.245 | 7.386 | 15.218 |
| STVG | 1 | 4.389 | 8.222 | 14.594 |
| CDM NFW | 2 | 2.571 | 3.270 | 4.431 |
| CDM Einasto | 3 | 2.199 | 2.783 | 3.603 |
| HMG common s>1 | 1 | 2.327 | 2.898 | 7.208 |
| f(R) screened proxy | 2 | 7.323 | 8.282 | 9.682 |
| Refracted Gravity proxy | 2 | 7.353 | 8.942 | 11.453 |
| Verlinde emergent gravity, fixed a_EG | 0 | 9.076 | 26.435 | 49.909 |
| VEG, free a_EG | 1 | 6.732 | 7.748 | 8.844 |

The fitted HMG scale is s = 1.724 / 2.171 / 2.664 at p16/p50/p84.

## Paired HMG--Einasto audit

Using matched draw identifiers and the common-s HMG branch:

- HMG has lower reduced chi-square than Einasto in 36 of 100 draws.
- The median ratio chi2nu(HMG)/chi2nu(Einasto) is 1.100.
- The absolute relative difference |HMG-Einasto|/Einasto is <=10% in
  20 of 100 draws.
- HMG is no more than 10% worse than Einasto in 50 of 100 draws.

The manuscript values 30%, 47%, and median ratio 1.11 are not a single
reproducible set under the present common-s definition. The value 47% appears
compatible with an older one-sided criterion, whereas the prose calls it an
absolute difference. This wording and statistic require correction.

## Corrected implementation defects

1. The final assembler looked for obsolete HMG and extra-model cache names.
2. Extra-model chi-square keys used the wrong stat_ prefix instead of s_.
3. The observational export marked 157 rather than 152 radial rows as fitted
   and omitted the Reid et al. solar-circle row from provenance.
4. VEG with free a_EG was calculated but omitted from the final gravity export.
5. The displayed figure used obsolete two-scale HMG curves while the table
   used common-s HMG. The figure now uses common-s HMG in both projections.
6. The old two-scale HMG fits are not a valid nested comparator: in multiple
   draws they are worse than the restricted model. They must not be used for
   AIC/BIC until refitted with a robust optimizer.

## Canonical products

- outputs/mc100_chi2_all_models.csv
- outputs/fig2_observational_data.csv
- outputs/model_*_radial.csv
- outputs/model_*_vertical.csv
- outputs/fig2_consolidated_hmg_common_s_mc100_detail.csv
- figs/fig2_reproduced.png

All are regenerated snapshots, not source inputs.
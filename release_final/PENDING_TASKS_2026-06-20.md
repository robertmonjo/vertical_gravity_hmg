# Release2 consolidation status (2026-06-21)

## Completed

- [x] Regenerated the five-family baryonic source construction.
- [x] Regenerated the weighted hybrid baryonic band.
- [x] Regenerated all 100 correlated baryonic realizations from source.
- [x] Used the full 3D QUMOND and STVG publication paths.
- [x] Fitted all gravity prescriptions on 152 radial + 44 vertical points.
- [x] Adopted HMG with one common scale s>1 and gamma_cen=pi/2.
- [x] Exported all 11 gravity prescriptions, including fixed and free VEG.
- [x] Corrected the observational fit mask to exactly 152+44.
- [x] Replaced obsolete anisotropic HMG curves in the figure by common-s HMG.
- [x] Regenerated and snapshotted final CSVs and figure into release2.
- [x] Passed the inner- and outer-radius baryonic-band checks.
- [x] Reconciled main.tex statistics, parameter counts, paired comparisons,
      chi-square notation, and reproducibility text with the accepted rerun.
- [x] Compiled main.tex successfully after the reconciliation.

## Optional future diagnostic

- [ ] Refit the obsolete two-scale HMG branch with a robust separable or
      multi-start optimizer before attempting any nested AIC/BIC comparison.
      This branch is not part of the adopted one-parameter HMG result and does
      not block the publication-default release.

See PUBLICATION_RERUN_ACCEPTANCE_2026-06-21.md.
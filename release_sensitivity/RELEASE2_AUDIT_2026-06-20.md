# release2 audit and correction log (2026-06-20)

This document records the reproducibility audit performed after the first
`release2` run produced unphysical chi-square values.

## Corrected defects

1. **Global stellar-scale baryonic calibration was not the consolidated method.**
   - Old behaviour: `step1_build_baryonic_mc100.py` used a single stellar scale
     factor via `calibrate_scale()`.
   - Correct behaviour: each MC100 baryonic target curve is fitted using
     regularised radial stellar weights on `CONTROL_R`, then the 3D Newtonian
     potential is reconstructed from the fixed+stellar basis.
   - Files changed:
     - `vgrav/baryonic.py`
     - `scripts/step1_build_baryonic_mc100.py`
     - `scripts/step2_fit_all_models.py`

2. **QUMOND/STVG could have used a different 3D mass model from the Step 1
   baryonic curves.**
   - Old behaviour: Step 2 recomputed a scalar stellar scale from the target
     curves.
   - Correct behaviour: Step 1 writes `outputs/mc100_baryonic_weights.csv`;
     Step 2 reads these weights and reconstructs the same 3D density for
     QUMOND and STVG.

3. **HMG radial branch used the wrong radial input and an incorrect radial
   factor.**
   - Old behaviour: `release2` used the Poisson-smoothed `vc_N` curve as the
     HMG radial input and applied `v_c^2 = (1 + extra/g_N) v_N^2`.
   - Correct behaviour: the common-s HMG fit follows the canonical script:
     the radial branch uses the smooth baryonic target `target_v` while the
     vertical branch uses the 3D Poisson Newtonian quantities.  The radial
     factor is `f_R = sqrt(1 + extra/g_N)`, with
     `v_c = sqrt(f_R v_N^2)`.

4. **HMG central angle convention.**
   - Adopted default: `gamma_cen = pi/2`.
   - Diagnostic comparison: `gamma_cen = 0.49*pi` produces indistinguishable
     chi-square percentiles for the corrected MC100 ensemble.
   - Diagnostic output: `outputs/diagnostic_hmg_gamma_compare.csv`.

5. **Old draw labels could allow stale checkpoint reuse.**
   - New generated labels are `draw_001` ... `draw_100`.
   - Step 2 checkpoint reading rejects non-contiguous/non-`draw_` labels.

## Current validated MC100 results

All values below use the corrected MC100 baryonic ensemble and the common
152 radial + 44 vertical data vector.  STVG is still running separately.

| Model | k | chi2_nu p16 | chi2_nu p50 | chi2_nu p84 |
|---|---:|---:|---:|---:|
| Baryonic Newtonian | 0 | 134.165 | 187.153 | 297.433 |
| QUMOND simple 3D | 0 | 8.918 | 14.138 | 49.753 |
| QUMOND standard 3D | 0 | 47.133 | 72.509 | 144.040 |
| QUMOND MLS/RAR 3D | 0 | 10.222 | 17.668 | 57.790 |
| VEG original | 0 | 14.246 | 31.650 | 57.722 |
| VEG free | 1 | 11.025 | 12.938 | 13.762 |
| CDM NFW | 2 | 3.034 | 3.212 | 3.485 |
| CDM Einasto | 3 | 2.720 | 2.881 | 3.182 |
| HMG common-s (This Work) | 1 | 2.708 | 3.319 | 7.225 |
| f(R) screened | 2 | 10.673 | 11.829 | 14.796 |
| Refracted Gravity | 2 | 10.621 | 12.126 | 16.973 |

## Running / pending

- STVG exact direct-summation run is still in progress:
  - stdout: `outputs/step2_stvg_run.log.out`
  - stderr: `outputs/step2_stvg_run.log.err`
- After STVG completes:
  - rerun `scripts/step3_reproduce_fig2_table2.py --no-figure`;
  - generate the final figure if the statistics are accepted;
  - update the expected-values docstring in Step 3;
  - run/repair Step 4 if HMG parameter summaries are needed.

## Notes for future auditors

- Do not treat the first failed values as publication results.  The failed
  run used an inconsistent baryonic 3D reconstruction and produced, for
  example, `CDM NFW chi2_nu p50 = 18.098` and `HMG chi2_nu p50 = 42.584`.
- The corrected HMG gamma diagnostic gives:
  - `0.49*pi`: chi2_nu p16/p50/p84 = 2.7075 / 3.3191 / 7.2245;
  - `pi/2`: chi2_nu p16/p50/p84 = 2.7075 / 3.3191 / 7.2245.

# Vertical Gravity HMG — Milky Way Radial–Vertical Gravity Analysis

Reproducibility code for Monjo & Banik (2026, in preparation): a joint radial
and vertical gravity benchmark of multiple dark-matter and modified-gravity
models against Milky Way kinematic data.

## Overview

The pipeline fits 11 gravity model variants to 196 observational constraints
(152 radial rotation-curve points + 44 vertical-potential points from Wang et
al. 2026) using a 100-draw Monte Carlo baryonic ensemble.  Goodness of fit is
reported as reduced chi-squared (chi²_nu = chi² / (N − k)).

### Models benchmarked

| Model | k | Notes |
|---|---|---|
| Baryonic Newtonian | 0 | baseline, no dark matter or modified gravity |
| QUMOND simple | 0 | algebraic MOND proxy, simple interpolation function |
| QUMOND standard | 0 | algebraic MOND proxy, standard interpolation function |
| QUMOND MLS/RAR | 0 | algebraic MOND proxy, RAR interpolation function |
| VEG (fixed a_EG) | 0 | Verlinde emergent gravity, fixed coupling |
| VEG (free a_EG) | 1 | Verlinde emergent gravity, optimised coupling |
| STVG | 2 | Scalar–tensor–vector gravity (Moffat 2006) |
| CDM NFW | 2 | cold dark matter with NFW halo profile |
| CDM Einasto | 3 | cold dark matter with Einasto halo profile |
| HMG (This Work) | 1 | hyperconical modified gravity, single free parameter s |
| f(R) screened | 2 | screened f(R) gravity |
| Refracted Gravity | 2 | refracted-gravity model |

### Baryonic reconstructions

The baryonic band is built from up to four Milky Way mass models combined by a
log-radius kernel weighting (sigma_log = 0.50):

| Label | Reconstruction |
|---|---|
| MI | McGaugh (2018) + Imig (2025) |
| LW | Wang (2026) + Lian (2022) |
| B2 | de Salas (2019, model B2) |
| MM | McMillan (2017) |

The default publication run uses all four (MI + LW + B2 + MM, `nbar=4`).

## Repository layout

```
release_final/          main publication pipeline
  scripts/              step0 … step4 + run_all_nbar.py
  vgrav/                shared Python library (chi2, figures, solvers)
  data/                 observational catalog + baryonic band CSV
  figs/                 generated figures
  outputs/              computed model CSVs (generated, not committed)

release_sensitivity/    sigma_log sensitivity study
  outputs/              nbar variants at sigma=0.35, 0.50, 1.00, inf
```

## Quickstart

```bash
cd release_final

# Step 0: rebuild baryonic band (4 reconstructions, sigma_log=0.50)
python scripts/rebuild_baryon_band.py --nbar 4

# Step 1: build 100-draw stochastic baryonic ensemble
python scripts/step1_build_baryonic_mc100.py

# Step 2: fit all gravity models to the MC100 ensemble
python scripts/step2_fit_all_models.py

# Step 3: compute chi2_nu summary and reproduce Fig. 2
python scripts/step3_reproduce_fig2_table2.py

# Or run all nbar variants in sequence:
python scripts/run_all_nbar.py
```

## Publication outputs

After a successful run with `nbar=4`:

- `outputs/nbar4/mc100_chi2_all_models.csv` — chi²_nu per draw per model
- `outputs/nbar4/model_*_radial.csv` / `model_*_vertical.csv` — per-draw fits
- `figs/fig2_nbar4.png` — reproduction of Fig. 2

## Data sources

- Rotation curve: compiled observational catalog in `data/fig2_observational_catalog.csv`
- Vertical potential: Wang et al. (2026, arXiv:2605.10857) Tables S1–S2
- Baryonic band: see `data/baryon_band.csv` (rebuilt by step 0)

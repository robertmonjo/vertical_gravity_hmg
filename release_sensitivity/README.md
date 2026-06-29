# vgrav release2

Reproducibility workspace for the vertical-gravity Milky Way benchmark in
Monjo & Banik (2026, manuscript in preparation).

The governing rule is simple: the default release path must reproduce the
analysis described in `../main.tex`.  If a calculation differs from the
manuscript, it is diagnostic unless the difference is explicitly justified as
scientifically more rigorous.

See:

- `FINAL_REPRODUCTION_CRITERIA.md`
- `RECONSTRUCTION_CRITERIA_AUDIT_2026-06-20.md`
- `PUBLICATION_PIPELINE_MANIFEST.md`

## Publication Pipeline

Run the manuscript-faithful pipeline from source scripts:

```bash
python scripts/run_publication_from_zero.py
```

This runner:

1. rebuilds the four baryonic reconstruction source curves;
2. rebuilds the weighted-hybrid baryonic band;
3. generates the MC100 common-baryon realization family;
4. fits the gravity models with the canonical solvers;
5. removes generated caches by default;
6. snapshots regenerated outputs into `release2/outputs`.

The runner is the only default route intended to reproduce the paper from
source inputs.

## Diagnostic Shortcuts

The following commands are useful only for testing code paths.  They must not
be used for the publication table unless explicitly documented as diagnostics.

```bash
# Diagnostic only: simplified radial-template baryonic reconstruction
python scripts/step1_build_baryonic_mc100.py --full --diagnostic-radial-template

# Diagnostic only: algebraic QUMOND proxies
python scripts/step2_fit_all_models.py --full --approx-qumond

# Diagnostic only: skip slow STVG
python scripts/step2_fit_all_models.py --full --no-stvg --resume

# Diagnostic only: few-draw smoke test
python scripts/step2_fit_all_models.py --full --n-draws 3 --no-stvg
```

## Acceptance Checks

A publication rerun is acceptable only when:

- the radial fit vector has exactly 152 model-independent points;
- the vertical fit vector has exactly 44 Wang et al. potential points;
- the MC100 baryonic band matches the manuscript/consolidated band at inner
  and outer radii;
- the same baryonic realization is used for radial `v_N(R)` and vertical
  `Phi_N(R,z)`;
- all model statistics use `chi2_nu = chi2 / (N - n)` with `N = 196`;
- HMG uses the common scale `s > 1` and `gamma_cen = pi/2` by default.

The old radial-template reconstruction failed this test by producing an
outer baryonic median near `R ~ 50 kpc` that was much too high.  It is now
blocked by default.

## Main Outputs

After a successful publication rerun, the important generated files are:

- `outputs/mc100_chi2_all_models.csv`
- `outputs/model_*_radial.csv`
- `outputs/model_*_vertical.csv`
- `outputs/fig2_observational_data.csv`
- `figs/fig2_reproduced.png` or the corresponding manuscript figure generated
  by the canonical project scripts

Output snapshots in `release2/outputs` are generated products, not input data.


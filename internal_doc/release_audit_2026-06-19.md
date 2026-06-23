# Release audit, 2026-06-19

Scope: `vertical_gravity_hmg/release`. This document lists the current script, data-output, and documentation inconsistencies that must be corrected before treating the release as publication-grade or Zenodo-ready. I have not edited the release scripts in this pass; each item below gives explicit line references and states how the code currently behaves versus how it should behave.

## Executive summary

The release is not yet internally consistent. The main blocking issue is that the manuscript and several release outputs still describe a primary data vector of `N=196` (`152` radial plus `44` vertical points), while the current release code defines `N_PRIMARY=195` (`151` radial plus `44` vertical points). A second blocking issue is that the VEG model naming has been partially migrated from `veg_original`/`emergent_gravity` to `veg_fixed`/`veg_free`, but the old outputs and plotting code still use the old keys. A third blocking issue is that CDM Einasto is described as a three-parameter model in the manuscript and old outputs, but the current scripts set it to `k=2`.

Until these three issues are reconciled, the figure, table, and chi-square summaries cannot be considered fully reproducible from the release scripts.

## 1. Primary data vector mismatch: `N=196` in the paper, `N=195` in the release code

Severity: BLOCKER.

Evidence:

- `main.tex:41` states that the analysis combines `44` vertical-potential points with `152` radial constraints into `N=196`.
- `main.tex:158` states `N_{\rm primary}=196`, with `44` vertical and `152` radial entries.
- `main.tex:204`, `main.tex:222`, `main.tex:232`, and `main.tex:262` all use or describe the same `N=196` data vector.
- `release/vgrav/chi2.py:13` still documents `N_PRIMARY = 196 = 152 radial + 44 vertical`.
- `release/vgrav/chi2.py:20` currently sets `N_OBS_RAD: int = 151`.
- `release/vgrav/chi2.py:22` therefore sets `N_PRIMARY = N_OBS_RAD + N_OBS_VERT  # 195`.
- `release/scripts/step3_reproduce_fig2_table2.py:33` sets `N_PRIMARY=195`.
- `release/scripts/step3_reproduce_fig2_table2.py:142` prints `N_PRIMARY = 195 (151 radial + 44 vertical obs points)`.
- `release/vgrav/observations.py:74-76` states that the release loads all `151` `direct_rotation / used_in_fit=true` rows.
- `release/vgrav/observations.py:90-97` filters the primary radial catalogue to `kind == "direct_rotation"` and `used_in_fit == "true"`.

Current state:

The release code has silently moved from the published `152+44=196` vector to a `151+44=195` vector, but the manuscript and much of the documentation still describe `196`. The catalogue count currently confirms `151` fitted direct radial points in `release/data/fig2_observational_catalog.csv`.

What it should be:

There must be one authoritative primary vector. Given the current manuscript, caption, and statistical interpretation, the release should restore the missing radial point and use `152+44=196` everywhere. If the exclusion of one radial point is intentional, then the manuscript, figure caption, table caption, degrees of freedom, and all reported `chi^2_\nu` values must be updated to `151+44=195`, with a clear scientific reason for the exclusion.

Recommended correction:

1. Identify the missing radial entry, likely the solar-circle maser/Reid constraint mentioned in `main.tex:160`.
2. Either restore that row to `release/data/fig2_observational_catalog.csv` with `kind=direct_rotation` and `used_in_fit=true`, or explicitly remove it from the manuscript description.
3. Set `N_OBS_RAD`, `N_PRIMARY`, and all printed summaries to the same value.
4. Regenerate all model fits and summary tables after fixing the primary vector.

## 2. Two observational catalogues carry incompatible fit flags

Severity: BLOCKER.

Evidence:

- `release/data/fig2_observational_catalog.csv` is read by `release/vgrav/observations.py:90-97` and gives `151` fitted direct radial points.
- `release/outputs/fig2_observational_data.csv` has columns `type,dataset,source_paper,tracer,method,R_kpc,z_kpc,vc_kms,sigma_vc_kms,sigma_obs_kms,Phi_kms2,sigma_Phi_kms2,sigma_z_kpc,in_chi2_fit`.
- The output catalogue contains a separate `in_chi2_fit` flag that is not identical in meaning or count to the source catalogue used by `observations.py`.
- `release/vgrav/figures.py:107-113` reads `release/outputs/fig2_observational_data.csv` for plotting, so the displayed catalogue can disagree with the fitted catalogue.

Current state:

The fitting scripts and plotting scripts can present different notions of which radial observations are “in the fit.” This is dangerous because a reader may inspect `fig2_observational_data.csv` and infer a different fitted data vector than the one used by `observations.py`.

What it should be:

There should be one authoritative flag for the primary statistical vector, or two explicitly named flags with different meanings. For example:

- `used_in_primary_fit`: the exact rows entering `chi^2`.
- `plotted_as_context`: rows drawn only for context.

Recommended correction:

Use `release/data/fig2_observational_catalog.csv` as the authoritative catalogue, regenerate `fig2_observational_data.csv` from it, and ensure the plotted flag cannot contradict the fitted flag. The figure may still show model-dependent context points, but those must be explicitly marked as not entering the primary `chi^2`.

## 3. VEG model keys are half-migrated and currently inconsistent

Severity: BLOCKER.

Evidence:

- `release/scripts/step2_fit_all_models.py:67` defines `veg_fixed` and `veg_free` in `MODEL_K`.
- `release/scripts/step2_fit_all_models.py:358-359` fits `veg_fixed` and `veg_free`.
- `release/scripts/step3_reproduce_fig2_table2.py:63-64` expects `veg_fixed` and `veg_free`.
- `release/outputs/` now contains untracked `model_veg_fixed_radial.csv`, `model_veg_fixed_vertical.csv`, `model_veg_free_radial.csv`, and `model_veg_free_vertical.csv`.
- `release/outputs/` still contains the old tracked `model_veg_original_radial.csv` and `model_veg_original_vertical.csv`.
- `release/outputs/mc100_chi2_all_models.csv` still contains old model keys `veg_original` and `emergent_gravity`, not the new `veg_fixed` and `veg_free` keys.
- `release/vgrav/figures.py:37` styles `emergent_gravity` as `VEG (free a_EG)`.
- `release/vgrav/figures.py:489-491` includes `emergent_gravity` in the model print order.
- `release/vgrav/figures.py` has no corresponding style entry for `veg_fixed` or `veg_free`.
- `release/README.md:66-67` still shows `VEG original` and `VEG free a_EG` in the expected output block.
- `release/README.md:246-247` uses the newer keys `veg_fixed` and `veg_free`.

Current state:

The codebase has two incompatible naming systems for VEG. Step 2 and Step 3 expect the new names, while the existing chi-square summary and figure code still use the old names.

What it should be:

Use one naming scheme everywhere. The clearest scheme is:

- `veg_fixed`: Verlinde emergent gravity with fixed acceleration scale.
- `veg_free`: Verlinde emergent gravity with fitted acceleration scale.

Recommended correction:

1. Update `release/vgrav/figures.py` to style and plot `veg_fixed` and `veg_free`.
2. Regenerate `release/outputs/mc100_chi2_all_models.csv` with the new keys.
3. Remove or archive the old `model_veg_original_*` and `model_emergent_gravity_*` outputs after confirming they are superseded.
4. Make `README.md`, `CITATION.cff`, `.zenodo.json`, and table labels use the same names.

## 4. CDM Einasto is fitted as three parameters in the paper, but current scripts set `k=2`

Severity: BLOCKER.

Evidence:

- `main.tex:255` states that CDM-Einasto uses three fitted parameters: `logrho`, `log r_s`, and `alpha`.
- `release/outputs/mc100_chi2_all_models.csv` currently records `cdm_einasto` with `k=3` and `dof=193`, consistent with `N=196`.
- `release/scripts/step2_fit_all_models.py:69` sets `"cdm_einasto": 2`.
- `release/scripts/step2_fit_all_models.py:362` lists `("cdm_einasto", 2, "cdm_einasto")`.
- `release/scripts/step3_reproduce_fig2_table2.py:28` documents `CDM Einasto (k=2)`.
- `release/scripts/step3_reproduce_fig2_table2.py:67` lists `("cdm_einasto", "CDM Einasto", 2, "qcopula")`.
- `release/README.md:250` says `cdm_einasto` has `k=2` and only `rho_s` and `r_s` free.
- `release/vgrav/models.py:22` says `(rho_s, r_s, alpha) fitted; k=2 in reduced chi2`, which is internally contradictory.

Current state:

The old output table and the manuscript count CDM Einasto as a three-parameter model, while the current release scripts and README count it as two. This changes the reduced chi-square denominator and the AIC/BIC interpretation.

What it should be:

If `alpha` is fitted per baryonic realization, Einasto must be `k=3`. If `alpha` is fixed, then the manuscript and model description must state the fixed value and the fitting code must enforce it. The current scientific text indicates the intended model is `k=3`.

Recommended correction:

Set `cdm_einasto` to `k=3` in `step2_fit_all_models.py`, `step3_reproduce_fig2_table2.py`, `README.md`, and `vgrav/models.py`. Regenerate all chi-square summaries after this correction.

## 5. QUMOND and proxy documentation is stale relative to the current solver

Severity: MAJOR.

Evidence:

- `release/scripts/step2_fit_all_models.py:50` imports `predict_qumond_solver`.
- `release/scripts/step2_fit_all_models.py:389` calls `predict_qumond_solver`, so current Step 2 is no longer using the old pointwise proxy for QUMOND.
- `release/vgrav/models.py:9-10` still describes QUMOND simple/standard/MLS as a “proxy.”
- `release/vgrav/models.py:26-30` says the proxy is used for the main publication figures, then mentions `predict_qumond_solver()` as a more rigorous alternative.
- `release/vgrav/models.py:473-507` still defines `predict_mond_proxy`.
- `release/vgrav/__init__.py:80-82` still exports `predict_mond_proxy`, `predict_hmg_proxy`, and `predict_nu_proxy`.

Current state:

The public API and module documentation make it sound as if QUMOND proxies still generate the main figure. The current Step 2 script appears to use the 3D/cylindrical QUMOND solver, so the documentation is misleading.

What it should be:

The release should clearly distinguish:

- Main publication functions: used for Figure 2/Table 2.
- Legacy or diagnostic functions: kept for reproducibility of old tests only.

Recommended correction:

Update `vgrav/models.py` and `vgrav/__init__.py` so that QUMOND solver functions are documented as the production path. Move old proxy functions under a “legacy diagnostic” heading, or remove them from the public exports if they are not required for the release.

## 6. HMG proxy helpers remain exported although the paper uses common-s HMG

Severity: MAJOR.

Evidence:

- `release/vgrav/models.py:74` defines `hmg_factor`, an old beta-style helper.
- `release/vgrav/models.py:507-533` defines `predict_hmg_proxy`.
- `release/vgrav/__init__.py:72` exports `hmg_factor`.
- `release/vgrav/__init__.py:80-82` exports `predict_hmg_proxy`.
- Current scientific text and release results refer to the common-neighbourhood HMG closure, `s_R=s_z\equiv s`, rather than the old anisotropic/proxy beta formulation.

Current state:

A user importing `vgrav` may reasonably assume `predict_hmg_proxy` is the published HMG model, when it is not.

What it should be:

The public HMG API should expose the actual release model first, with a name like `predict_hmg_common_s`, and mark `predict_hmg_proxy` as legacy or remove it from `__all__`.

Recommended correction:

Update `vgrav/__init__.py` and `vgrav/models.py` docstrings to reflect that the release result uses the common-s HMG closure. Do not leave old “anisotropic beta proxy” names as the apparent main model.

## 7. Figure-building code still expects old model keys

Severity: MAJOR.

Evidence:

- `release/vgrav/figures.py:37` styles `emergent_gravity`, not `veg_free`.
- `release/vgrav/figures.py:489-491` includes `emergent_gravity` in the print/order list.
- `release/vgrav/figures.py:420-424` skips `baryonic` and `qumond_mls` in the vertical panels. This may be intentional, but it must match the caption and final legend.
- `release/scripts/step3_reproduce_fig2_table2.py:63-64` now expects `veg_fixed` and `veg_free`, so the figure code and Step 3 are no longer aligned.

Current state:

Even if Step 2 regenerates new VEG outputs, the figure builder may fail to plot them or may silently omit them from the final figure.

What it should be:

The plotting style dictionary, print order, legend order, and CSV model keys must match exactly.

Recommended correction:

After settling the model key names, update `_MODEL_STYLES` and the print order in `figures.py`. Then regenerate `release/figs/fig2_reproduced.png` and compare it with the article figure.

## 8. HMG competitive-summary values may be stale

Severity: MAJOR.

Evidence:

- `release/scripts/step4_analyze_hmg.py:8` says “Close realizations (ratio < 1.10).”
- `release/scripts/step4_analyze_hmg.py:106-107` classifies winners and close cases using the HMG/Einasto ratio.
- The manuscript currently reports HMG preferred over CDM Einasto in `30%` of baryonic realizations and within/equal to `10%` in `47` of `100` realizations.
- `release/CITATION.cff:26-27` still says “HMG anisotropic” and “competitive with CDM Einasto in ~46%.”

Current state:

The competitive-summary output and metadata may not correspond to the latest scripts, especially because `N_PRIMARY`, Einasto `k`, and VEG/model-key changes are currently unsettled.

What it should be:

The HMG competitive percentages should be regenerated only after the primary vector and all `k` values are fixed. The text should then use exactly the regenerated values.

Recommended correction:

Run `step4_analyze_hmg.py` after Step 2/Step 3 are clean. If the text says “difference is equal to or less than 10%,” the comparison should use `ratio <= 1.10`, not `ratio < 1.10`, unless the strict inequality is stated explicitly.

## 9. README mixes old and new methodological states

Severity: MAJOR.

Evidence:

- `release/README.md:57` defines expected output using `N_PRIMARY`.
- `release/README.md:66-67` still lists old VEG labels.
- `release/README.md:70` lists CDM Einasto as `k=3`, while `release/README.md:250` later says `k=2`.
- `release/README.md:75` says QUMOND MLS uses an “old stochastic ensemble,” but `step3_reproduce_fig2_table2.py:62` now labels it as `qcopula`.
- `release/README.md:84` refers to “HMG anisotropic,” while the current consolidated model is common-s HMG.
- `release/README.md:129` says `wang2026_rotation_curve.csv` contains `152 radial data points`, but the primary radial vector is now built from the observational catalogue, not from that file alone.
- `release/README.md:171-177` exposes old proxy functions in the API example.
- `release/README.md:189-211` contains an incomplete example using undefined objects such as `phi_n_at_obs`.

Current state:

The README is not a reliable guide to reproducing the current release.

What it should be:

The README should describe only the final release workflow and should match the actual scripts. It should not mix old diagnostic pathways with the publication pathway.

Recommended correction:

After the scripts are fixed, rewrite the README sections on:

- data-vector definition;
- model list and parameter counts;
- exact reproduction commands;
- expected numerical output;
- public API.

## 10. Release metadata is stale

Severity: MAJOR.

Evidence:

- `release/CITATION.cff:25-27` refers to “HMG anisotropic” and `~46%` competitive cases.
- `release/.zenodo.json:4` uses similar old wording and values.
- `release/pyproject.toml:8` says “baryonic MC100 + 11 gravity models,” while the release includes a Newtonian baryonic baseline plus gravity prescriptions; the count should be phrased unambiguously.
- `release/pyproject.toml:26-27` uses `vgrav = ["../data/*.csv"]` as package data, which is fragile because the CSV files live outside the `vgrav` package directory.

Current state:

The archival metadata does not match the final terminology and may not package data robustly.

What it should be:

Metadata should describe the final model names, final competitive percentages, final figure/table, and robust package-data handling.

Recommended correction:

Update `CITATION.cff`, `.zenodo.json`, and `pyproject.toml` only after the scientific outputs are regenerated. Consider moving release data into `vgrav/data` or adding a `MANIFEST.in` so source distributions include all required CSV files.

## 11. Generated build artefacts are present in the release tree

Severity: MINOR.

Evidence:

- `release/vgrav.egg-info/` exists.
- `release/scripts/__pycache__/` exists.
- `release/vgrav/__pycache__/` exists.
- `release/.gitignore:1-4` indicates that `__pycache__/` and `*.egg-info/` should be ignored.

Current state:

Generated Python artefacts are present in the release tree.

What it should be:

A clean release should contain source files, data, figures, and documentation only. Build artefacts should be absent.

Recommended correction:

Delete these generated artefacts before final packaging, after confirming no source file is stored inside them. I have not deleted them in this audit.

## 12. Figure reproducibility mismatch for Figure 1

Severity: MINOR to MAJOR, depending on whether byte-level identity is required.

Evidence:

- `release/figs/fig2_reproduced.png` is byte-identical to `vertical_gravity_hmg/figures/fig2_consolidated.png`.
- `release/figs/fig1_reproduced.png` is not byte-identical to `vertical_gravity_hmg/figures/fig1_baryonic_density_spiral_tracers.png`.

Current state:

Figure 2 appears synchronized at the binary-file level. Figure 1 appears close but not byte-identical, so either it was regenerated with small rendering differences or the release is not using the exact article figure.

What it should be:

If the release claims to reproduce the article figures, the regenerated release figure should either match exactly or the README should specify why minor rendering differences are expected.

Recommended correction:

Regenerate Figure 1 from the final release script and compare again. If the difference is intentional, document the reason; otherwise replace the stale figure.

## 13. Main manuscript has minor textual issues that interact with release interpretation

Severity: MINOR for compilation, MAJOR for polish.

Evidence:

- `main.tex:272` begins with `Thee quantitative comparison`, a typographical error.
- Several release-related statements in `main.tex` assume `N=196`, `152` radial points, and CDM Einasto `k=3`. These are correct only if the release scripts are restored to those choices.

Current state:

The manuscript is more coherent than the release scripts on the data-vector and Einasto parameter count, but it cannot be declared synchronized until the release is corrected or the manuscript is deliberately changed.

What it should be:

The manuscript should remain the scientific authority only after the scripts reproduce it exactly.

Recommended correction:

Fix the release first; then run a final manuscript consistency pass.

## Suggested correction order

1. Decide and freeze the primary vector: preferably restore `152+44=196`, including the missing radial point.
2. Decide and freeze the model keys: preferably `veg_fixed` and `veg_free`; remove old `veg_original`/`emergent_gravity` from production outputs.
3. Restore CDM Einasto to `k=3`, unless `alpha` is explicitly fixed everywhere.
4. Regenerate Step 1, Step 2, Step 3, and Step 4 outputs from a clean release tree.
5. Update `figures.py` styles/order and regenerate `fig1_reproduced.png` and `fig2_reproduced.png`.
6. Update README, `CITATION.cff`, `.zenodo.json`, and `pyproject.toml`.
7. Remove generated build artefacts.
8. Re-run a final audit: git status, compile/check manuscript, compare figure hashes, verify table values against regenerated CSV files.


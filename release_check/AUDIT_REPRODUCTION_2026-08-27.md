---
tema: auditoria de reproduccio release_check
estat: actiu
actualitzat: 2026-08-27
fitxers: release_check/scripts, release_check/vgrav, release_check/data, release_check/outputs, release_check/figs
seguent: aportar/generar outputs nbar*/bc_nbar* per reproduir Fig. 2 i Table 3
---

# Auditoria de reproduccio - 2026-08-27

## Abast

S'han auditat els scripts copiats a `release_check/` i s'han executat els camins de reproduccio que el directori diu que ofereix. Tots els outputs generats en aquesta passada s'han guardat dins de `release_check/`.

## Comprovacions generals

- `python -m compileall -q scripts vgrav` passa correctament: no hi ha errors sintactics en els scripts ni en el paquet `vgrav`.
- `data/` existeix i conte les dades base principals (`baryon_band*.csv`, `fig1_density_grid.npz`, `fig1_spiral_arms.csv`, `fig2_observational_*.csv`, `mw_density_params.fits`, etc.).
- En l'estat inicial d'aquesta copia, `outputs/` i `figs/` no existien. Per tant, els scripts que nomes resumeixen CSVs precomputats no podien reproduir Fig. 2/Table 3 sense executar abans Step 1a/Step 2 o copiar els outputs corresponents.

## Resultats reproduits

### Fig. 1

Comanda:

```powershell
python scripts/step0_reproduce_fig1.py --dpi 220
```

Resultat:

- OK.
- Figura generada: `figs/fig1_reproduced.png`.

### Table 2 Wang-78, excepte STVG

Comandes:

```powershell
New-Item -ItemType Directory -Force -Path outputs,figs,logs | Out-Null
python scripts/step1_table2_wang78_joint_disc.py *> outputs\wang78_table2_joint_disc_run_20260827.log
python scripts/step1_table2_wang78_joint_disc.py *> outputs\wang78_table2_joint_disc_run2_20260827.log
python scripts/step1_table2_wang78_joint_disc.py --table-only *> outputs\wang78_table2_latex_from_csv_20260827.txt
```

Les dues passades llargues van esgotar el temps de la sessio, pero el script escriu incrementalment i va completar 44 files: les quatre reconstruccions per a 11 models. Queda pendent STVG.

CSV generat:

- `outputs/wang78_table2_joint_disc.csv`

Taula LaTeX generada:

- `outputs/wang78_table2_latex_from_csv_20260827.txt`

Valors reproduits (`chi2_nu`):

| model | MI | LW | B2 | MM |
|---|---:|---:|---:|---:|
| Baryonic Newtonian | 4.9994 | 10.2500 | 11.4198 | 6.0956 |
| QUMOND simple | 1.8157 | 4.2276 | 1.5936 | 2.4847 |
| QUMOND standard | 1.6781 | 3.8797 | 2.2914 | 2.2018 |
| QUMOND MLS/RAR | 1.6862 | 4.1218 | 1.5322 | 2.3720 |
| VEG fixed | 5.7244 | 6.4414 | 1.3084 | 6.0586 |
| VEG free | 1.5639 | 3.9244 | 1.3198 | 2.1544 |
| f(R) screened | 0.9952 | 2.7559 | 0.8329 | 1.5061 |
| Refracted gravity | 0.9888 | 2.7979 | 0.8256 | 1.4975 |
| CDM-NFW | 1.4391 | 1.6592 | 2.8288 | 1.3005 |
| CDM-Einasto | 1.2616 | 1.4949 | 2.3583 | 1.1389 |
| HMG | 1.2993 | 1.4118 | 2.0817 | 1.1556 |
| STVG | pendent | pendent | pendent | pendent |

Aquestes 44 files coincideixen amb els valors esperats documentats al docstring de `scripts/step1_table2_wang78_joint_disc.py`, dins del redondeig mostrat.

## Resultats no reproduits en aquesta copia

### Fig. 2 / Table 3 classic (`step3_reproduce_fig2_table2.py`)

Comanda:

```powershell
python scripts/step3_reproduce_fig2_table2.py *> outputs\step3_reproduce_fig2_table2_20260827.log
```

Resultat:

- No reprodueix Fig. 2 ni la taula MC100 perque falten els inputs `outputs/nbar4/model_*_{radial,vertical}.csv`.
- El log queda en `outputs/step3_reproduce_fig2_table2_20260827.log`.

### Fig. 2 BC / Table 3 BC (`step3_bc_fig2.py`, `bc_leads_table.py`)

Comandes:

```powershell
python scripts/step3_bc_fig2.py --no-figure *> outputs\step3_bc_fig2_nofigure_20260827.log
python scripts/bc_leads_table.py *> outputs\bc_leads_table_20260827.log
```

Resultat:

- No reprodueixen Fig. 2 BC ni Table 3 BC perque falten els inputs `outputs/bc_nbar{1,2,3,4}/mc100_chi2_all_models_bc.csv` i `model_bc_*_{radial,vertical}.csv`.
- Els logs queden en:
  - `outputs/step3_bc_fig2_nofigure_20260827.log`
  - `outputs/bc_leads_table_20260827.log`

## Problemes de release/documentacio detectats

1. `README.md` promet `scripts/extras/hmg_hybrid_table2_extra.py`, pero aquesta ruta no existeix en `release_check/`.
2. `PUBLICATION_PIPELINE_MANIFEST.md` referencia scripts antics (`build_multiauthor_baryonic_families.py`, `build_weighted_hybrid_baryon_band.py`, `build_fig2c_weighted_hybrid_models.py`, `fit_hmg_common_s_mc100.py`, `make_fig2b_consolidated.py`, `reproduce_fig2_table2.py`) que no existeixen en aquesta copia. El manifest no descriu l'estat real de `release_check`.
3. `README.md` diu que els outputs principals de Step 2-3 son `outputs/nbar4/...` i `figs/fig2_nbar4.png`, pero els outputs no estan inclosos ni generats en aquesta copia inicial.
4. `step3_reproduce_fig2_table2.py` documenta `figures/fig2_reproduced.png`, pero el codi actual escriu a `figs/fig2_{outputs_dir.name}.png`.
5. `step3_reproduce_fig2_table2.py` encara documenta QUMOND MLS/RAR com `old_stochastic`, que contradiu el criteri final que exigeix mateixa familia MC100/qcopula per als models de publicacio.
6. `vgrav/models_old_please_remove_at_the_end.py` continua present en la release_check.

## Estat final d'aquesta passada

Reproduit:

- Fig. 1: si.
- Table 2 Wang-78: parcial robusta, 11/12 models complets; falta STVG.

No reproduit per inputs absents:

- Fig. 2 classic.
- Fig. 2 BC.
- Table 3 classic/BC.
- verificacions `s` multi-nbar, que depenen de `outputs/nbar*/mc100_baryonic_*.csv` i/o `model_hmg_k1_params.csv`.

Seguent accio recomanada:

1. Decidir si volem acabar STVG de Table 2 amb un script paral.lel/dedicat o deixar STVG com a valor importat d'una execucio canonica ja documentada.
2. Generar o copiar dins de `release_check/outputs/` els directoris `nbar1..4` i `bc_nbar1..4` amb els CSVs MC100 necessaris.
3. Reexecutar:

```powershell
python scripts/step3_reproduce_fig2_table2.py
python scripts/step3_bc_fig2.py
python scripts/bc_leads_table.py
python scripts/verify_s_chi2_all_nbars.py
```

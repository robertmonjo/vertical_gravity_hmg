---
name: reference-experimental-paths
description: Rutes de tots els outputs d'experiments i proves anteriors al projecte vertical_gravity_hmg
metadata:
  type: reference
---

> **Document complet:** `release_experimental/EXPERIMENTS.md` (local OneDrive) — registre canònic de tots els models, scripts→outputs i resultats de Taula 2/3. Llegir-lo primer.

# Rutes d'experiments — vertical_gravity_hmg

## Directoris principals

| Host | Ruta base | Contingut |
|---|---|---|
| Local (Windows) | `C:\Users\rober\OneDrive\Documents\Codex_Portatil\00_projectes\vertical_gravity_hmg\` | Repo principal (git) |
| Granizo | `/tank/home_hielo/robert/overleaf/vertical-gravity-hmg/release_final/` | Còpia Overleaf (git Overleaf) |
| Nieve | `/home/robert/vertical-gravity-hmg/` | Còpia de càlcul (NO git) |

## Outputs canònics de resultats

### Table 2 (step1)

| Fitxer | Host | Contingut |
|---|---|---|
| `release_final/outputs/wang78_table2_joint_disc.csv` | Local + Nieve | Taula 2 canònica. Models: hmg, e2d_k2, hmg_sr (k=1, R_HYD_INF). Valors: hmg MI=1.2993, e2d_k2 MI=1.4713, hmg_sr(k=1) MI=1.4344 |
| `release_experimental/outputs/wang78_table2_joint_disc.csv` | Local + Nieve | Versió experimental. Conté hmg_sr k=2 (n_D=4): MI=1.0864, LW=1.3293, B2=1.6873, MM=1.0204 — GENERAT PER VERSIÓ ANTIGA DEL CODI (4D Nelder-Mead, r_hyd lliure) |

**IMPORTANT:** el CSV experimental `hmg_sr` (MI=1.09) és k=2, no k=1. El codi que el va generar (4D fit_hmg_sr_table2) ja no existeix al repo. Cal reimplementar si s'ha d'afegir al paper.

### BC step2 (per nbar)

**Experimental (Nieve):** `/home/robert/vertical-gravity-hmg/release_experimental/outputs/bc_nbar{1,2,3,4}/`
- bc_nbar1 té tots els models complets (hmg_k1, hmg_sr k=1, e2d_k2, tots els altres)
- bc_nbar2/3/4 només tenen hmg_sr (k=1), e2d_k2, i mc100 CSV

**Release final (Nieve):** `/home/robert/vertical-gravity-hmg/release_final/outputs/bc_nbar{1,2,3,4}/`
- Copiat des de l'experimental. Conté tots els models.

**Logs de runs BC (Nieve, experimental):**
| Fitxer | chi2_nu p50 |
|---|---|
| `bc_nbar1/hmg_sr_run.log` | hmg_sr k=1: p50=2.700 |
| `bc_nbar2/hmg_sr_run.log` | hmg_sr k=1: p50=3.810 |
| `bc_nbar3/hmg_sr_run.log` | hmg_sr k=1: p50=3.991 |
| `bc_nbar4/hmg_sr_run.log` | hmg_sr k=1: p50=4.207 |

**Nota:** BC values de hmg_sr k=1. Els valors 2.618/3.692/3.968/4.228 que apareixien a la memòria NO corresponen a cap run real — probablement eren valors provisionals d'un run diferent o confusió amb altra variant.

### Scripts

| Script | Host | Versió |
|---|---|---|
| `release_final/scripts/step1_table2_wang78_joint_disc.py` | Local + Nieve | Conté hmg (k=1), e2d_k2 (k=2), hmg_sr (k=1, 3D). FAST_MODELS=("hmg",3),("hmg_sr",3),("e2d_k2",4) |
| `release_experimental/scripts/step1_table2_wang78_joint_disc.py` | Nieve | Conté fit_hmg_sr_table2 (3D), fit_e2d_k2_table2 (4D). La versió 4D que generà MI=1.09 JA NO hi és |
| `release_final/scripts/step2_bc.py` | Local + Nieve | _fit_hmg_sr usa minimize_scalar, R_HYD_INF=1e9 (k=1) |
| `release_experimental/scripts/step2_bc.py` | Nieve | Igual que release_final step2 per a hmg_sr |

### Figura 2

| Fitxer | Correspon a |
|---|---|
| `figures/fig2_reproduced_4fam.png` (local, HEAD=92ff344) | Overlay hmg_k1 p50=2.634 (62 leads). Overleaf b4d8b2c. |
| `release_final/figs/fig2_bc_nbar4.png` (Nieve) | Regenerada 2026-08-13 amb hmg_sp (hmg_k1) overlay corregit |

## Model hmg_sk2 — IMPLEMENTAT 2026-08-14

El model híbrid **hmg_sk2** (hmg_radial Eq.37 radial + e2d_k2_vertical vertical, mateixa `s`, r_hyd lliure, k=2) ha estat reimplementat i executat a Nieve.

### Scripts patchejats (Nieve, release_experimental)

| Script | Canvis |
|---|---|
| `release_experimental/scripts/step1_table2_wang78_joint_disc.py` | `("hmg_sk2", 4)` a FAST_MODELS, TABLE_ROWS, `fit_hmg_sk2_table2` (4D Nelder-Mead), dispatch Phase 1 |
| `release_experimental/scripts/step2_bc.py` | `("hmg_sk2", 2, "hmg_sk2")` a model_specs, `_fit_hmg_sk2` (2D Nelder-Mead log_s+log_r_hyd), dispatch |

Scripts de patch locals (scratchpad sessió): `patch_step1_sk2.py`, `patch_step2_bc_sk2.py`.

### Taula 2 hmg_sk2 (step1, nbar4 centre)

CSV: `release_experimental/outputs/wang78_table2_joint_disc.csv`

| Config | chi2_nu | s | r_hyd |
|---|---|---|---|
| MI (mcgaugh_imig) | **1.0864** | 2.3360 | 5.31 kpc |
| LW (lian_wang) | **1.3293** | 1.7861 | 6.18 kpc |
| B2 (de_salas) | **1.6873** | 2.3218 | 4.40 kpc |
| MM (mcmillan) | **1.0204** | 2.1516 | 6.06 kpc |

**Nota:** reprodueix exactament els valors de l'antic CSV experimental (MI=1.0864). Model confirmat correcte i reproducible.

### Taula 3 hmg_sk2 (step2_bc, 100 draws MC)

CSVs: `release_experimental/outputs/bc_nbar{N}/mc100_chi2_all_models_bc.csv` (Nieve)
Fonts bariòniques: `release_final/outputs/bc_nbar{N}/mc100_baryonic_*.csv` (nbar2/3: `release_final/outputs/nbar{N}/`)

| nbar | chi2_nu p50 | vs hmg_sp | vs e2d_k2 |
|---|---|---|---|
| nbar1 | **2.567** | millor (2.634) | molt millor (2.924) |
| nbar2 | **3.282** | millor (3.777) | millor (3.319) |
| nbar3 | **3.376** | millor (3.824) | millor (3.924) |
| nbar4 | **3.720** | millor (4.081) | pitjor (3.512) |

**Atenció nbar4:** e2d_k2 p50=3.512 < hmg_sk2 p50=3.720 — e2d_k2 és millor en mediana a nbar4, però hmg_sk2 guanya més draws individuals.

### Recompte de leads — competició completa (13 models, 2026-08-14)

Leads reconstruïts per nbar2/3 des de `model_bc_*_radial/vertical.csv` a Granizo. Verificació: coincideix exactament amb el paper (s-HMG: 62/43/25/16; sr_h-HMG: 38/34/17/23).

**Paper actual** (s-HMG + sr_h-HMG E-2D, competició 13 models):
| nbar | s-HMG | sr_h-HMG E-2D | CDM-Ein | CDM-NFW | altres |
|---|---|---|---|---|---|
| nbar1 | 62 | 38 | 0 | 0 | 0 |
| nbar2 | 43 | 34 | 21 | 1 | 1 |
| nbar3 | 25 | 17 | 55 | 2 | 1 |
| nbar4 | 16 | 23 | 60 | 1 | 0 |

**Substitució simulada** (s/r_h-HMG [pm/E2D] = hmg_sk2 reemplaça sr_h-HMG E-2D):
| nbar | s-HMG | s/r_h-HMG | CDM-Ein | CDM-NFW | altres |
|---|---|---|---|---|---|
| nbar1 | 0 | 83 | 7 | 10 | 0 |
| nbar2 | 0 | 48 | 49 | 2 | 1 |
| nbar3 | 0 | 39 | 59 | 1 | 1 |
| nbar4 | 0 | 26 | 73 | 1 | 0 |

Nota: hmg_sk2 guanya més draws que e2d_k2 per separat (83>38, 48>34, 39>17, 26>23) però absorbeix tots els leads de s-HMG (que queda a 0). Total HMG actual: 100/77/42/39; substitució: 83/48/39/26.

### r_hyd literatura

Kalberla & Dedes 2008 (A&A, HI outer MW) **no defineix** cap "radi d'equilibri hidrostàtic" a 5.5 kpc ni cap altra valor fix. L'equilibri hidrostàtic és condició local (ρ⁻¹dp/dz=k_z). Radis rellevants del paper: R_s=3.75 kpc, R_n=3.15 kpc, R_0=9.8 kpc, llindar exterior ~35 kpc. No hi ha base bibliogràfica per a fixar r_hyd a cap valor estàndard des d'aquesta referència.

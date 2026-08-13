---
name: reference-experimental-paths
description: Rutes de tots els outputs d'experiments i proves anteriors al projecte vertical_gravity_hmg
metadata:
  type: reference
---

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

## Decisió pendent

El model "sr-HMG híbrid" (hmg_radial + e2d_k2_vertical, r_hyd lliure, k=2, MI=1.09) EXISTEIX als outputs experimentals però el codi que el generà JA NO EXISTEIX. Cal reimplementar la funció `fit_hmg_sr_table2` com a 4D i reexecutar step1 + step2 per obtenir valors BC canònics si el PI vol afegir-lo al paper. Veure [[pendents]] secció "Nou model s/r_h-HMG".

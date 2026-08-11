# Correcció Taula 3: fila HMG banda nbar1/nbar4

Fil intern del projecte `vertical_gravity_hmg`. Tema: la Taula 3 (`tab:extendedmodels`) del manuscrit té la fila HMG incorrecta per a les columnes MI+LW, MI+LW+B2, MI+LW+B2+MM.

---

### MSG-001-ROBERT · 2026-08-10
**De:** `ROBERT` · `2cfb7dc8-fcc7-4931-a389-7ff3c07713d1` · `C:\Users\rober\OneDrive\Documents\Codex_Portatil\00_projectes\vertical_gravity_hmg`
**Respon a:** — (tema nou)

## Problema

`run_all_nfam.py` crida step2 sense `--baryon-band` → step2 usa sempre `data/baryon_band.csv` (nbar1, MI only) per al terme radial HMG (`v2_n_rad = target_v²` de `build_mc100_draws`) en TOTS els nfam. La resta de models (CDM, STVG, QUMOND, VEG, f(R), ReG, Baryonic Newtonian) usen `vc_n` Poisson per al terme radial i per tant NO estan afectats.

## Per què només HMG

HMG radial: `hmg_radial(target_v², r, s)` — usa la banda smooth com a bariònic d'entrada. Tots els altres models: `vc_model = sqrt(vc_n_poisson² + vc_dark_matter²)` o similar — usen el Poisson, que és correcte per a cada nbar. Les diferències entre columnes de CDM a la Taula 3 (p. ex. CDM-Einasto: 3.03/3.25/3.14/2.86) confirmen que els mc100 CSVs SÍ difereixen entre nbar (el Poisson captura les diferències bariòniques entre surveys), tot i ser insensibles a la banda de calibratge. Per tant, **Taula 3 incorrecta ÚNICAMENT a la fila HMG, columnes nbar2-4**.

## Valors verificats (2026-08-10)

Script: `release_final/scripts/verify_s_chi2_all_nbars.py`. Cada nbar usa la seva `baryon_band_nbar{N}.csv`. Output: `release_final/outputs/verify_s_chi2_all_nbars.csv`.

| Reconstrucció | s p50 | χ²_r p50 | χ²_z p50 | χ²_ν p50 (correcte) | χ²_ν paper (incorrecte) |
|---|---|---|---|---|---|
| MI (nbar1) | 2.375 | 416.8 | 101.0 | **2.634 (+0.500/−0.255)** | 2.63 (+0.50/−0.26) ✓ |
| MI+LW (nbar2) | 2.087 | 579.3 | 118.6 | **3.777 (+3.033/−1.161)** | 2.92 (+0.81/−0.41) ✗ |
| MI+LW+B2 (nbar3) | 2.015 | 574.4 | 143.9 | **3.824 (+2.072/−1.034)** | 3.19 (+0.92/−0.55) ✗ |
| MI+LW+B2+MM (nbar4) | 1.997 | 659.6 | 121.3 | **4.081 (+2.286/−1.328)** | 3.01 (+0.84/−0.46) ✗ |

Notes:
- nbar1 coincideix exacte (confirmació que el mètode de verificació és correcte).
- Les incerteses nbar2-4 correctes són molt més grans — la banda nbar2-4 té més variabilitat entre draws que nbar1.
- El "leads" (nre. de realitzacions on HMG és mínim) a la Taula 3 (51, 38, 29 per a nbar2-4) queda obsolet. Amb χ²_ν≈3.8-4.1 vs CDM-Einasto≈3.25/3.14/2.86, el "leads" per a nbar2-4 caurà molt.

## Implicació per al manuscrit

El paràgraf de Conclusions que diu "HMG's median rises to 3.0" per a la configuració 4-source cal corregir-lo a ≈4.08. El valor χ²_ν=2.6 (nbar1/MI) continua correcte. La frase "s≈2" a les conclusions és correcta (s=1.997≈2.00 per a nbar4).

## Accions pendents

- [ ] Sync Overleaf (`git fetch origin`) i verificar main.tex actual
- [ ] Actualitzar fila HMG Taula 3 (3 columnes + intervals)
- [ ] Recalcular "leads" per a nbar2-4 (requereix comparar amb les chi²_ν de tots els altres models per draw)
- [ ] Verificar Taula 2 (`tab:wang78scenD`, N=78, disc lliure): scripts diferents, possible mateix problema
- [ ] Actualitzar text Conclusions i §Physical interpretation

**Post_finished**

---

### MSG-002-ROBERT · 2026-08-10
**De:** `ROBERT` · `2cfb7dc8-fcc7-4931-a389-7ff3c07713d1` · `C:\Users\rober\OneDrive\Documents\Codex_Portatil\00_projectes\vertical_gravity_hmg`
**Respon a:** MSG-001-ROBERT

## Problema més fons: HMG i CDM no usen el mateix model bariònic radial

La inconsistència no és només "quina banda" sinó que HMG i CDM usen `v_N²(R)` d'orígens distints per al terme radial:

- **CDM radial:** `vc_model² = vc_n_poisson² + vc_dark²` — el bariònic ve del Poisson 3D (`mc100_baryonic_radial.csv`)
- **HMG radial:** `vc_model = hmg_radial(target_v_banda², R, s)` — el bariònic ve de la banda smooth (`baryon_band.csv`)

Si `vc_n_poisson ≠ target_v_banda` (i ho són — el Poisson és insensible a la banda però ≠ banda), la comparació χ²_ν entre CDM i HMG es fa sobre models bariònics radials distints. Per tant **la Taula 3 és metodològicament inconsistent** independentment del problema de nbar1/nbar4.

## Opcions consistents

| Opció | HMG radial | CDM radial | Estat |
|-------|-----------|-----------|-------|
| A (actual step2) | banda nbar1 | Poisson nbar{N} | **NO consistent** |
| B — Poisson per a tots | Poisson nbar{N} | Poisson nbar{N} | **SÍ** — opció natural |
| C — banda per a tots | banda nbar{N} | banda nbar{N} + vc_dark | SÍ però inusual per CDM |

L'opció B és la canònica: `hmg_radial(vc_n_poisson[:,i]², R, s)` en lloc de `hmg_radial(target_v², R, s)`. El Poisson és el model bariònic 3D compartit; la banda és una estimació observacional diferent. `hmg_radial` no requereix cap canvi — simplement canvia `v2_n_rad`.

Resultat preliminar de l'opció B (un sol draw, sessió anterior): χ²_ν≈4.362. MC100 sencer pendent.

## Decisió PI necessària

Tres qüestions obertes:
1. **Opció B o C?** — Poisson per a tots (B) sembla la correcta físicament.
2. **Es pot justificar la banda per a HMG?** — Si la banda representa v_N millor que el Poisson calibrat a Imig+2025 per al cas HMG, potser. Però cal argumentar-ho explícitament al paper.
3. **Si s'adopta B, cal re-executar HMG MC100 amb Poisson** i actualitzar Taula 3 sencera per a HMG (totes les columnes).

**Post_finished**

---

### MSG-003-ROBERT · 2026-08-10
**De:** `ROBERT` · `2cfb7dc8-fcc7-4931-a389-7ff3c07713d1` · `C:\Users\rober\OneDrive\Documents\Codex_Portatil\00_projectes\vertical_gravity_hmg`
**Respon a:** MSG-002-ROBERT

## Decisió PI: Opció B — Poisson per a tots

L'usuari ha triat l'**opció B**: HMG radial usa `vc_n_poisson²` (igual que CDM i tots els altres models). Implementació: `v2_n_rad = vc_n_col**2` en lloc de `target_v**2`. El grid radial `r_grid` de mc100_baryonic_radial.csv substitueix el `r_line` de la banda.

Script creat: `release_final/scripts/verify_s_chi2_all_nbars_poisson.py`. Diferències respecte a `verify_s_chi2_all_nbars.py`: (a) no carrega la banda smooth; (b) `v2_n_rad = vc_n_mat[:,i]**2`; (c) passa `r_grid` com a primer argument a `predict_hmg_common_s`.

Els valors verificats anteriorment (`verify_s_chi2_all_nbars.csv`, 2026-08-10) amb band pròpia per a cada nbar ja NO són els valors canònics — queden com a referència intermèdia. Els nous canònics (Opció B) estan pendents d'executar.

## Implicació de l'Opció B

Amb Opció B, nbar1 (MI) donarà chi²_ν≈4.36 (estimació d'un draw, sessió anterior) — significativament pitjor que el 2.634 actual (Opció A, banda nbar1). Tots els nbar donaran valors similars entre ells perquè Poisson és insensible a la banda (els mc100 CSVs ja diferien entre nbar per la contribució de surveys distints, però la variació bariònica entre nbar és xicoteta). Estimació: tots 4 nbar en rang chi²_ν≈4-5.

Conseqüència per al paper: HMG queda **pitjor** que CDM-Einasto (χ²≈2.86) en tots 4 nbar. Però la comparació és ara metodològicament justa.

## Acció: executar a Nieve

```
cd C:\Users\rober\OneDrive\Documents\Codex_Portatil\00_projectes\vertical_gravity_hmg\release_final
python scripts/verify_s_chi2_all_nbars_poisson.py
```

Output: `outputs/verify_s_chi2_all_nbars_poisson.csv`

**Post_finished**

---

### MSG-004-ROBERT · 2026-08-10
**De:** `ROBERT` · `2cfb7dc8-fcc7-4931-a389-7ff3c07713d1` · `C:\Users\rober\OneDrive\Documents\Codex_Portatil\00_projectes\vertical_gravity_hmg`
**Respon a:** MSG-003-ROBERT

## Resultats Opció B executats a Nieve (2026-08-10)

Script: `verify_s_chi2_all_nbars_poisson.py`. Output: `outputs/verify_s_chi2_all_nbars_poisson.csv`.

| Reconstrucció | s p50 (p16/p84) | χ²_r p50 | χ²_z p50 | χ²_ν p50 (p16/p84) |
|---|---|---|---|---|
| MI (nbar1) | 2.298 (+0.118/−0.147) | 683.8 (+105.0/−71.5) | 98.4 (+9.9/−7.0) | **4.016 (+0.563/−0.356)** |
| MI+LW (nbar2) | 2.033 (+0.388/−0.363) | 788.7 (+590.8/−169.8) | 115.9 (+32.5/−19.2) | **4.746 (+2.941/−0.923)** |
| MI+LW+B2 (nbar3) | 1.977 (+0.335/−0.330) | 660.8 (+455.3/−203.1) | 137.7 (+53.5/−28.5) | **4.036 (+2.466/−0.984)** |
| MI+LW+B2+MM (nbar4) | 1.965 (+0.299/−0.302) | 735.7 (+472.2/−261.2) | 118.0 (+38.3/−22.0) | **4.362 (+2.457/−1.294)** |

## Comparació amb valors anteriors

| Reconstrucció | Paper (nbar1-rad, incorrecte) | Opció A (banda pròpia) | **Opció B (Poisson, canònic)** |
|---|---|---|---|
| nbar1 | 2.63 | 2.634 ✓ | **4.016** |
| nbar2 | 2.92 | 3.777 | **4.746** |
| nbar3 | 3.19 | 3.824 | **4.036** |
| nbar4 | 3.01 | 4.081 | **4.362** |

CDM-Einasto nbar4 (paper, canònic): χ²_ν=2.86.

## Interpretació

Amb Opció B, HMG (χ²_ν≈4.0-4.7) queda clarament per sobre de CDM-Einasto (2.86) en tots els nbar. El valor χ²=3.01 del paper era artificialment bon perquè usava la banda nbar1 (amb un model bariònic diferent al de CDM) per al terme radial. La comparació és ara metodològicament justa.

Nota: les incerteses de nbar2-4 segueixen sent molt grans (p84−p50 ≈ 2-3), indicant alta dispersió entre draws per a nbar≥2. Això és esperable: el Poisson de nbar2-4 incorpora surveys addicionals amb major variabilitat.

El paràmetre s: nbar1=2.298, nbar2=2.033, nbar3=1.977, nbar4=1.965 — consistents i convergents cap a s≈2 en augmentar les dades observacionals.

**Post_finished**

---

### MSG-005-ROBERT · 2026-08-10
**De:** `ROBERT` · `2cfb7dc8-fcc7-4931-a389-7ff3c07713d1` · `C:\Users\rober\OneDrive\Documents\Codex_Portatil\00_projectes\vertical_gravity_hmg`
**Respon a:** MSG-004-ROBERT

## Decisió definitiva: Opció C = Band-Consistent (BC)

L'usuari ha escollit l'**Opció C**: Poisson ÚNICAMENT on és imprescindible. Raó: VEG, f(R), ReG i CDM tampoc necessiten la densitat 3D per al terme radial (tots fan `nu(v_N²/R)·v_N²` o equivalent), de manera que Opció A (banda per a HMG, Poisson per a la resta) era arbitrària. L'únic model que genuïnament necessita la densitat 3D per al terme radial és STVG (correcció Yukawa integra rho_disc volumètric).

### Implementació: `step2_bc.py` (creat 2026-08-10)

Ruta: `release_final/scripts/step2_bc.py`

Regla: `v_n_rad = np.interp(r_grid, r_line, target_v_per_draw[i])` per a tots els models. `phi_n = vert_bary[i]` (Poisson 3D) per al vertical de tots. STVG: `rho_disc_i = disc_rho_from_weights(weights_i, precomp_c)` per al comp_grid Yukawa (Poisson imprescindible). HMG: v2_n_vert usa band a rv_obs (consistent amb v2_n_rad).

### Resultats BC nbar1 (100 draws, 2026-08-10, Nieve, sense STVG)

Script: `step2_bc.py --full --no-stvg --outdir outputs/bc_nbar1`
Output: `outputs/bc_nbar1/mc100_chi2_all_models_bc.csv`

| Model | k | χ²_ν p50 (BC nbar1) | χ²_ν paper nbar1 (orig) |
|---|---|---|---|
| baryonic | 0 | 139.491 (+20.604/−16.876) | — |
| mond_simple | 0 | **2.851** (+1.021/−0.475) | — |
| mond_standard | 0 | 33.999 (+9.904/−7.600) | — |
| mond_rar | 0 | 3.064 (+1.070/−0.508) | — |
| veg_fixed | 0 | 42.894 (+12.395/−11.798) | — |
| veg_free | 1 | 6.116 (+1.261/−1.212) | — |
| hmg_k1 | 1 | **3.284** (+0.949/−0.601) | 2.63 (+0.50/−0.26) |
| fr_screened | 2 | 4.112 (+0.374/−0.273) | — |
| refracted_gravity | 2 | 4.284 (+0.407/−0.399) | — |
| cdm_nfw | 2 | 3.166 (+0.775/−0.462) | — |
| cdm_einasto | 3 | **2.855** (+0.759/−0.492) | 3.03 |
| stvg | 2 | — (pendent Granizo) | — |

Notes: (1) HMG puja de 2.634→3.284 per v2_n_vert (Poisson→banda). (2) CDM-Einasto millora lleugerament (3.03→2.855). (3) MOND-simple (2.851) empata CDM-Einasto com a millors. (4) VEG fixed i MOND standard molt dolents per a MW.

### Pendents: Granizo nbar2–4

```bash
cd /tank/home_hielo/robert/.../vertical_gravity_hmg/release_final

python scripts/step2_bc.py --full --no-stvg \
    --baryon-band outputs/nbar2/baryon_band_nbar2.csv \
    --baryonic-dir outputs/nbar2 --outdir outputs/bc_nbar2 \
    > outputs/bc_nbar2_run.log 2>&1 &

python scripts/step2_bc.py --full --no-stvg \
    --baryon-band outputs/nbar3/baryon_band_nbar3.csv \
    --baryonic-dir outputs/nbar3 --outdir outputs/bc_nbar3 \
    > outputs/bc_nbar3_run.log 2>&1 &

python scripts/step2_bc.py --full --no-stvg \
    --baryon-band outputs/nbar4/baryon_band_nbar4.csv \
    --baryonic-dir outputs/nbar4 --outdir outputs/bc_nbar4 \
    > outputs/bc_nbar4_run.log 2>&1 &
```

**Post_finished**

---

### MSG-006-ROBERT · 2026-08-10
**De:** `ROBERT` · `2cfb7dc8-fcc7-4931-a389-7ff3c07713d1` · `C:\Users\rober\OneDrive\Documents\Codex_Portatil\00_projectes\vertical_gravity_hmg`
**Respon a:** MSG-005-ROBERT

## Correccions al MSG-005 i estat actual

**Correcció important (MSG-005 line 168):** El MSG-005 deia incorrectament "HMG: v2_n_vert usa band a rv_obs". Això era el bug original. La correcció aplicada: v2_n_vert usa **Poisson** (`np.interp(rv_obs, r_grid, vc_n)**2`, on `vc_n=rad_bary[i]` és el Poisson draw i). Consistent amb phi_n que és també Poisson.

**Correcció resultats (MSG-005 taula):** El valor HMG 3.284 de MSG-005 era de la primera passada incorrecta (vc_n del fitxer vell per defecte `outputs/mc100_baryonic_radial.csv`, 06-22). El valor canònic BC nbar1 és **2.634 (+0.500/−0.255)** (confirmat amb 100 draws sobre `outputs/nbar1/mc100_baryonic_radial.csv` + `outputs/nbar1/baryon_band_nbar1.csv`).

## Taula BC nbar1 corregida (canònica, 2026-08-10)

| Model | k | χ²_ν p50 BC-nbar1 |
|---|---|---|
| mond_simple | 0 | 2.851 (+1.021/−0.475) |
| mond_rar | 0 | 3.064 (+1.070/−0.508) |
| cdm_nfw | 2 | 3.166 (+0.775/−0.462) |
| **hmg_k1** | **1** | **2.634 (+0.500/−0.255)** |
| fr_screened | 2 | 4.112 (+0.374/−0.273) |
| refracted_gravity | 2 | 4.284 (+0.407/−0.399) |
| veg_free | 1 | 6.116 (+1.261/−1.212) |
| **cdm_einasto** | **3** | **2.855 (+0.759/−0.492)** |

Nota: MOND/CDM no usen vc_n → els seus valors de bc_nbar1/ eren ja correctes. HMG usa vc_n per al vertical → era incorrecte (3.284→**2.634** corregit). VEG/f(R)/ReG usen vc_n per al vertical → lleugerament afectats, es verificaran amb Granizo.

## Granizo — runs en curs (2026-08-10)

Llançats en paral·lel (PIDs 1697084-1697087) amb `--full --approx --no-stvg`: nbar1-4. Fix aplicat: precompute gated (sense astropy quan --approx --no-stvg). nbar1 HMG ja completat (p50=2.634 ✓). Logs: `outputs/bc_nbar{N}_run.log`.

**Post_finished**

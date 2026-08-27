---
tema: tasques pendents
estat: actiu
actualitzat: 2026-08-10
fitxers: -
seguent: GitHub Release v1.0.0 → Zenodo DOI
---

# Pendents — Vertical Gravity HMG (Monjo & Banik 2026)

Estats: `[ ]` pendent · `[~]` en curs · `[x]` fet · `[!]` bloquejat · `[-]` descartat

## Tancats recentment (2026-08-09)

- [x] **r_nei MW nbar4** — executat i reportat al fil lensing_RAR_KiDS. MW efectivament puntual (r_nei→∞, clip inactiu), scalar-s és forma exacta. Triangle KiDS↔MW↔X-COP tancat amb números. Output: `release_final/outputs/rnei_mw_nbar4.csv`.

## Prioritat crítica (bloqueig de resultats)

- [~] **AUDITORIA GLOBAL RESULTATS (2026-08-12) — parcialment resolt** — Resolt: (1) CSVs e2d_k2 sincronitzats localment (radial/vertical nbar1-3 + append e2d_k2 als mc100, ara 1200 files/nbar); (2) fig2 bruta substituïda (SHA1 `c9ea3c...`). Pendent PI: (3) README/CITATION.cff/.zenodo.json desactualitzats; (4) DOI Zenodo `10.5281/zenodo.21048438` pendent verificació; (5) asterisc baryonic Taula 2 (generador vs manuscrit). Detall: `memory/auditoria_global_resultats_2026-08-12.md`.

- [x] **AUDITORIA TAULA 2 — tots 5 fixes COMPLETATS (2026-08-12)** — [1] e2d_k2 al CSV (Granizo); [2] print_latex_table() usa n_D del CSV; [3+4] main.tex push Overleaf (commit 5b7e332): STVG bold eliminat, comentaris DELETE eliminats; [5] paràmetres sr_h CONFIRMATS: filtre `s<1 AND r_hyd<30 kpc` → 68/100 draws, s=0.460+0.078/-0.093, r_hyd=17.36+1.86/-1.58 kpc. (El 80/100 era sense filtre r_hyd; 12 draws espuris amb r_hyd>30 kpc fins a 1.46M kpc.) Detall: `memory/auditoria_taula2_overleaf_2026-08-12.md`.

- [x] **`fit_rnei_mw.py` corregit + executat (2026-08-10)** — ara usa `data/baryon_band.csv` (nbar1 default, idèntic a step2) per a `v²_N radial`; `mc100_baryonic_*.csv` per vertical. Resultats canònics: scalar-s χ²=3.008 s=2.367 ✓; r_nei e₀=1 χ²=190.7 (100% al límit); general χ²=3.023 s=2.367 (r_nei→∞). Output: `outputs/rnei_mw_nbar4.csv`.
  Nota: la "contaminació" mc100 era falsa — Poisson insensible a la banda. La discrepància 4.08 vs 3.01 venia d'usar baryon_band_nbar4 (nbar4) vs default (nbar1) per al terme radial.

- [ ] **DECISIÓ PAPER (PI): quin s i χ²_ν reportar per nbar4 HMG?**
  Opcions: (a) s=2.37+χ²=3.01 (model nbar1-radial, consistent intern però etiqueta nbar4); (b) s=2.00+χ²=4.08 (model nbar4-radial, consistent amb compute_s_all_nbars.py). El paper ara reporta s=2.00+χ²=3.01 = inconsistent.

- [x] **CORRECCIÓ TAULA 3 (tab:extendedmodels) — COMPLETADA 2026-08-11**
  **Problema original:** step2 usava banda nbar1 per a HMG (tots nfam) i Poisson per a la resta — inconsistència doble (nbar i model bariònic).
  **Decisió final PI: Opció C = Band-Consistent (BC)** — Poisson ÚNICAMENT on és imprescindible (phi_N vertical tots; rho_disc STVG Yukawa). Banda smooth v_N(R) per al terme radial de tots els models (HMG, VEG, f(R), ReG, CDM, QUMOND proxy). Justificació: cap d'aquests models necessita la densitat 3D per al terme radial; tots usen únicament v_c(R).
  Script canònic: `release_final/scripts/step2_bc.py` (creat 2026-08-10; update 2026-08-10: precompute gated per --approx --no-stvg → sense astropy).
  **Bugs trobats i resolts a step2_bc.py + vgrav/models.py (2026-08-10):**
  1. CDM: passava `v_n_rad` (banda) en lloc de `vc_n` (Poisson) → fix: CDM usa `vc_n` (físicament correcte: vc_total²=vc_baryon²+vc_halo²).
  2. `vgrav/models.py` usava `np.trapezoid`/`np.trapz` incompatibles entre numpy 1.x i 2.x → fix: shim `_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)`.
  3. Precompute Imig gated: sense astropy quan `--approx --no-stvg`.
  **VALORS BC CANÒNICS — Granizo nbar1–4 (2026-08-10, 100 draws, --approx --no-stvg, output: `outputs/bc_nbar{N}/`):**
  CDM-Einasto EN CURS (draw ~10/100 aprox 19:40).
  | Model | k | nbar1 | nbar2 | nbar3 | nbar4 |
  |---|---|---|---|---|---|
  | baryonic | 0 | 137.903 | 184.667 | 200.154 | 203.141 |
  | mond_simple | 0 | 4.079 | 8.200 | 7.301 | 8.223 |
  | mond_standard | 0 | 33.368 | 53.688 | 59.479 | 62.521 |
  | mond_rar | 0 | 4.181 | 8.151 | 9.898 | 11.231 |
  | veg_fixed | 1 | 46.147 | 25.509 | 22.197 | 20.295 |
  | veg_free | 1 | 7.404 | 7.069 | 7.842 | 7.366 |
  | **hmg_k1** | **1** | **2.634** | **3.777** | **3.824** | **4.081** |
  | fr_screened | 2 | 5.840 | 6.718 | 6.204 | 6.728 |
  | refracted_gravity | 2 | 6.008 | 7.428 | 6.897 | 7.620 |
  | cdm_nfw | 2 | 3.021 | 3.408 | 3.407 | 3.184 |
  | cdm_einasto | 3 | 3.032 (+0.117/-0.100) | 3.247 (+0.424/-0.422) | 3.110 (+0.519/-0.373) | 2.860 (+0.496/-0.294) |
  Nota: CDM-NFW ara usa Poisson vc_n. STVG no inclòs (--no-stvg); valors STVG del paper (7.2/6.3/5.5/5.4) es mantenen.
  **LEADS BC (per draw, dels 100):**
  | Model | nbar1 | nbar2 | nbar3 | nbar4 |
  |---|---|---|---|---|
  | cdm_nfw | 13 | 3 | 2 | 1 |
  | cdm_einasto | 7 | 52 | 72 | 83 |
  | hmg_k1 | 80 | 44 | 25 | 16 |
  | refracted_gravity | 0 | 1 | 1 | 0 |
  **COMPLETAT — Granizo nbar1–4 (2026-08-10/11, outputs: `outputs/bc_nbar{N}/`):** summaris copiats a local.
  **[x] Accions completades 2026-08-11 (commit fccda8d → Overleaf master):**
  → [x] 1. Sync Overleaf + tracked changes a Taula 3 (totes les files, totes les columnes)
  → [x] 2. §Physical interpretation: "29 of 100" → "16 of 100" (tracked change)
  → [x] 3. Conclusions: "HMG's median rises to 3.0" → "4.1" (tracked change)
  → [x] 4. Tablefoot: afegida nota sobre BC (banda per models mod-grav, Poisson per CDM/STVG)
  → [x] 5. Abstract: "≥5 in all configs" → "≥4" (tracked change; MOND Simple nbar1=4.08 < 5)
  → [x] 6. **Taula 2 (tab:wang78scenD) srh-HMG — AFEGIT 2026-08-12** — Fila "$sr_\text{h}$-HMG (This Work)" en blau (tracked) afegida a Overleaf (commit 1be1828). Valors: MI=1.47, LW=1.54, B2=3.27, MM=1.31 (N=78, disc lliure). Paràmetres mode físic (68/100 draws, s<1): s=0.46+0.08/-0.09, r_hyd=17.4+1.8/-1.5 kpc. El coautor ja havia afegit "12 implementations" (commit 394e96e) coherentment.
  → [x] 7. Enviar MSG-002-ROBERT a lensing_RAR_KiDS/conversation/260810_chi2nu-modelC-galgal-consolidation.md amb taula BC completa (2026-08-11)

## Nou model hmg_sk2 s/r_h-HMG (IMPLEMENTAT 2026-08-14)

- [x] **Implementació `hmg_sk2` — COMPLETADA 2026-08-14**
  **Model:** hmg_radial (Eq.37, puntual) per al radial + e2d_k2_vertical (no-puntual, r_hyd lliure) per al vertical. **Mateix `s`** per als dos. k=2 (s + r_hyd). 4D Nelder-Mead (zt, zk, log_s, log_r_hyd).
  **Taula 2 (step1, reproduce l'antic CSV):** MI=1.0864, LW=1.3293, B2=1.6873, MM=1.0204 — reprodueix exactament els valors antics. r_hyd ajustat: 5.31/6.18/4.40/6.06 kpc per MI/LW/B2/MM.
  **Taula 3 (step2_bc, 100 draws):** nbar1=2.567, nbar2=3.282, nbar3=3.376, nbar4=3.720.
  **Leads (substitució e2d_k2→hmg_sk2):** nbar1=83/100, nbar4=26/100.
  **Detall complet:** `memory/reference_experimental_paths.md` secció "Model hmg_sk2".
  **Scripts patchejats a Nieve:** `release_experimental/scripts/step1_table2_wang78_joint_disc.py` i `step2_bc.py`.

- [ ] **DECISIÓ PI: afegir hmg_sk2 al paper?**
  Pros: millor chi2_nu a Taula 2 (MI=1.09 vs 1.30 s-HMG, 1.47 sr_h-HMG), millors leads nbar1 (83/100 vs 62 s-HMG, 38 sr_h-HMG).
  Contras: p50 nbar4=3.720 pitjor que e2d_k2 (3.512); fixar r_hyd=const no té base bibliogràfica (Kalberla & Dedes 2008 no dona cap "radi d'equilibri hidrostàtic" estàndard). Com a model k=2, afegeix un paràmetre respecte a s-HMG (k=1).
  Valors anteriors `hmg_sr` (k=1, R_HYD_INF): MI=1.43, LW=1.53, B2=2.97, MM=1.29. BC: nbar1=2.700, nbar2=3.810, nbar3=3.991, nbar4=4.207.

## Prioritat crítica (pendents menors)

- [x] **MSG-002-ROBERT a cluster_galaxy_relation_review_2027 (2026-08-11)** — respostes a Q1 (r_eq≈417 kpc, coincideix amb 418 kpc cluster), Q2 (band fins a 800 kpc, s·R=68 kpc < 800 kpc, cap extrapolació), Q3 (N=196 radial+vertical vs 151 radial; lensing s=2.00 usa bariònic distint)

- [x] **Taula 3 HMG n=2 (E-2D 2p) provisional — AFEGIT 2026-08-11** — Fila "HMG (This Work) & 2" omplerta a Overleaf (commit 0682061) amb tracked changes (blue). Valors del cluster MSG-001 (estimació puntual del draw central, NO MC100 complet): nbar1=2.79, nbar2=3.21, nbar3=3.51, nbar4=2.88; paràmetres nbar4: s≃0.43, r_hyd≃18 kpc. Nom paràmetre: r_hyd (no r_nei, corrrecció PI).

- [x] **MC100 complet per E-2D 2p (e2d_k2) — EXECUTAT 2026-08-11** — 100 draws × 4 nbar a Granizo (outputs: `release_final/outputs/bc_nbar{N}/mc100_chi2_all_models_bc.csv`). ATENCIÓ: aquest CSV conté ÚNICAMENT e2d_k2 (el run va usar `open(..., "w")` sobreescrivint els altres models). Resultats reconstruïts des dels per-model CSVs. χ²ν (p16/p50/p84) i leads: nbar1=2.92+0.27−0.17 (38), nbar2=3.32+1.08−0.73 (34), nbar3=3.94+1.16−0.78 (17), nbar4=3.53+0.87−0.77 (23). Leads recalculats amb e2d_k2 en competència: CDM-NFW (0/1/?/?), CDM-Ein (0/21/55/60), HMG-k1 (62/43/?/?).
- [x] **PUSH Overleaf amb resultats e2d_k2 — COMPLETAT 2026-08-12** — `git rm --cached` 1547 CSV/NPZ (fil 2c389749, clon nou) va netejar el tree (`e84ea5d`). Fil `2cfb7dc8` va pujat main.tex definitiu: co-autor Sasi, appendix reestructurat, leads MC100, fila e2d_k2. Push net: `e84ea5d..8f06f4d → master`.

- [x] **Neteja release_final/ — COMPLETADA 2026-08-12** — 16 scripts obsolets, 12 directoris de test/diagnòstic, 30+ logs/txt i `vgrav/models_old_please_remove_at_the_end.py` moguts a `archive_release_final_2026-08-12/`. Scripts canònics que resten: step0_reproduce_fig1.py, step1_build_baryonic_mc100.py, step1_table2_wang78_joint_disc.py, step2_bc.py, step2_stvg_parallel.py, step3_bc_fig2.py, compute_s_all_nbars.py, fit_rnei_mw.py, rebuild_baryon_band.py, run_all_nbar.py. Figs: fig1_reproduced.png + fig2_reproduced_4fam.png.

## Prioritat alta

- [~] **GitHub Release v1.0.0** — tag creat, formulari en curs (commit base ara: ea3b216)
  → Publicar a github.com/robertmonjo/vertical_gravity/releases/new (tag v1.0.0)

- [ ] **Zenodo DOI** — necessari per citar al paper
  → 1. Anar a zenodo.org/account/settings/github, activar toggle per a `vertical_gravity`
  → 2. Si el release ja existeix: crear-ne un nou o upload manual a Zenodo
  → 3. Afegir el DOI obtingut a CITATION.cff i README del release repo

- [ ] **Acceptar tracked changes a Overleaf** — STVG Table 2 + Apèndix en mode track-changes
  → Revisar commits 8fbfcac (μ lliure), c176624 (4 columnes Table 2), 006bdd0 (fig2)
  → Acceptar o rebutjar i fer push net un cop aprovat pel coautor

## Prioritat mitjana

- [x] **`vgrav.egg-info/`** eliminat del release repo (commit ea3b216)

- [ ] **`release_final/figs/`** local — directori buit (les figs van caure al commit b17e109)
  → Copiar `fig1_reproduced.png` i `fig2_reproduced.png` del release repo a `release_final/figs/`
  → `git show vertical-gravity/main:figs/fig2_reproduced.png > release_final/figs/fig2_reproduced.png`

- [ ] **Actualitzar MEMORY.md global** — apuntar a la nova ruta `00_projectes/vertical_gravity_hmg/memory/`
  → Editar `C:\Users\rober\.claude\projects\C--Users-rober\memory\MEMORY.md`

## Prioritat baixa / idees

- [ ] **Tag Zenodo al `.zenodo.json`** del release — afegir DOI un cop disponible
- [ ] **`hmg` umbrella**: afegir entrada per a `hmg-udg-repro` actualitzada si escau

## Tancats recentment

- [x] Valor `s` HMG Milky Way verificat per release final nbar4: p50=2.367, p16=2.230, p84=2.506
- [x] STVG nbar4 executat a Granizo (α=1.61, μ=0.258, χ²ν=5.37)
- [x] `step2_stvg_parallel.py` — workspace fix + 45× speedup (commit aa7c448)
- [x] `vertical_gravity` release publicat: STVG pipeline, nbar1-4, fig2 neta
- [x] Historial `vertical_gravity` reescrit sense Co-Authored-By: Claude
- [x] `hmg` umbrella apunta a `vertical_gravity` (release, no dev repo)
- [x] Neteja directoris antics (`release_1fam_imig`, etc.) del dev repo
- [x] README + CITATION.cff del release nets (sense metadiscurs, URL correcta)

## Nota afegida 2026-08-05

- [ ] **Reconciliar `s` HMG a `main.tex`** - la taula/text actual sembla donar `s=2.02^{+0.38}_{-0.33}` de `nbar3`, mentre que el release final `nbar4` dona `s=2.3665406`.
  -> Decidir si la Taula 2 ha de reportar `nbar3` o `nbar4`; si es `nbar4`, actualitzar a `s \simeq 2.37`.

- [x] Valor `s` HMG Milky Way verificat per release final nbar4: p50=2.3665406 (~=2.37), p16=2.2295679, p84=2.5057204; documentat a `memory/hmg_s_value_verification.md`.

## Nota afegida 2026-08-05 - auditoria HMG `s` (RESOLTS)

- [x] `compute_s_all_nbars.py` + `outputs/s_hmg_all_nbars.csv` publicats al release (commit ea3b216)
  → Valors correctes: nbar4 p50=1.997 (era 2.37 per contaminació banda nfam1)
- [ ] **Reconciliar `s` a `main.tex`** — Taula 2 diu s=2.00 (nbar4 directe), text diu s=2.02 (nbar3)
  → Decidir família primària i unificar. Recomanat: usar nbar4 s=2.00^{+0.34}_{-0.30} a tot arreu
- [ ] **Netejar `hmg_s_value_verification.md`** — moure la diagnosi obsoleta a arxiu
## Nota afegida 2026-08-13 - auditoria paper/release

Document complet: `memory/auditoria_paper_release_2026-08-13.md`.

- [!] **Release no sincronitzat amb paper actual**: Overleaf/local, `release_final`, GitHub public i Zenodo no descriuen el mateix estat.
- [!] **Fig. 2 no es unica**: paper/Overleaf hash `45e623f...`; `release_final` hash `7e82441...`; GitHub public hash `de81d9d...`.
- [!] **Zenodo/GitHub public encara diuen 11 variants i 46/28**, mentre el paper actual parla de 12 implementacions i inclou `sr_h-HMG/e2d_k2`.
- [!] **Scripts de taules incomplets**: `bc_leads_table.py` no inclou `e2d_k2`; `step1_table2_wang78_joint_disc.py --table-only` no imprimeix `e2d_k2`/`hmg_sr` malgrat que el CSV els conte.
- [x] **`s-HMG` verificat**: `verify_s_chi2_all_nbars.py` dona nbar1..4 `s=2.375, 2.087, 2.015, 1.997` i `chi2nu=2.634, 3.777, 3.824, 4.081`.
- [x] **`sr_h-HMG` identificat com `e2d_k2`**: medians `2.924, 3.319, 3.924, 3.512`; leads `38, 34, 17, 23`.
- [ ] **Seguent accio**: preparar release nou (`v1.0.1` o `v1.1.0`) sincronitzant README/CITATION/.zenodo, scripts i figura amb el paper.

## Nota afegida 2026-08-27 - auditoria release_check

- [~] **Auditoria `release_check` (2026-08-27)** � Fig. 1 reproduida (`release_check/figs/fig1_reproduced.png`) i Table 2 Wang-78 reproduida parcialment (11/12 models; falta STVG) en `release_check/outputs/wang78_table2_joint_disc.csv`. Fig. 2/Table 3 no reproduides perqu� falten outputs MC100 `outputs/nbar*` i `outputs/bc_nbar*`. Detall: `memory/release_check_audit_2026-08-27.md` i `release_check/AUDIT_REPRODUCTION_2026-08-27.md`.

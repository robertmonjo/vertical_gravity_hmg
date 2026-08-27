# Memory index - Vertical Gravity HMG

> **Parany de rutes (2026-08-28).** `release_final/outputs/nbar{1..4}/` i
> `release_final/outputs/bc_nbar{1..4}/` contenen fitxers amb **el mateix nom i
> contingut distint**. Els models `bc_*` van amb els segons. Usar els primers
> infla el χ²_radial un ~70% (416.7 → 722.9 a nbar1) i va provocar una auditoria
> retractada: `conversation/auditoria_chi2_radial_260828.md`. A més,
> `observations.radial_fit_arrays()` torna **34** punts si no se li passa
> `chi2_catalog_path`, i **152** si se li passa.

0. `README.md` - protocol local de memoria del projecte.
1. `ESTAT.md` - estat curt actual i ultima decisio operativa.
2. `PENDENTS.md` - llista historica de pendents i notes de treball.
3. `auditoria_paper_release_2026-08-13.md` - auditoria fresca del paper, release local, GitHub i Zenodo a 2026-08-13.
4. `reference_experimental_paths.md` - **LLEGIR PRIMER si es busquen outputs d'experiments/proves**: rutes exactes de tots els CSVs (table2, BC nbar1-4, logs), scripts (release_final vs release_experimental), i la figura. Inclou notes sobre quina versió del codi va generar cada resultat i si el codi encara existeix.
5. `reference_reviewers.md` - revisors suggerits per a la submissió a A&A (Dong Zhang, Zonoozi, Cha, Joo, Desmond); adreces, afiliacions, exclusions i notes sobre la cover letter.

6. `release_check_audit_2026-08-27.md` - auditoria executable de `release_check`: Fig. 1 reproduida, Table 2 Wang-78 reproduida parcialment 11/12 models, Fig. 2/Table 3 bloquejades per outputs MC100 absents.

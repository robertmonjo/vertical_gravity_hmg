# Vertical Gravity HMG Article

Draft article folder for the Milky Way vertical-gravity comparison and the HMG
anisotropic response.

Overleaf project:

- https://www.overleaf.com/project/6a176bf6d1e35bba66fc88f1

## Contents

- `main.tex`: MNRAS-style manuscript draft.
- `references.bib`: bibliography used by the draft.
- `figures/fig1_vertical_gravity_hmg.png`: current production comparison
  figure, generated from the parent project.
- `scripts/`: snapshot of the scripts needed to regenerate the figure and
  statistics.
- `data/`: current chi-square and gas-sensitivity tables.
- `docs/methodology.md`: detailed working methodology and diagnostics.

## Current Figure Convention

The included Fig. 1 uses the diagnostic gas normalization:

```text
gas_scale = 1.36
```

This gives a figure closer to the published Wang et al. Fig. 1 inside our
reconstructed pipeline, but it remains marked as diagnostic because the
McMillan gas prescription does not require a blanket helium/metals correction
for the HI component.

## Rebuild

From the repository root:

```powershell
& "C:\Users\rober\miniconda3\python.exe" vertical_gravity_hmg\reproduce_fig1_fit.py
& "C:\Users\rober\miniconda3\python.exe" vertical_gravity_hmg\paper_style_stats.py
```

Then copy the updated figure into this article folder:

```powershell
Copy-Item -Force vertical_gravity_hmg\figures\fig1_reproduced_from_fits_plus_hmg_sR_sZ.png vertical_gravity_hmg\article\figures\fig1_vertical_gravity_hmg.png
```

## Compile

Use the standard sequence:

```powershell
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

Overleaf should also compile with pdfLaTeX and BibTeX.

## Sync Notes

The intended Overleaf Git remote is usually:

```text
https://git.overleaf.com/6a176bf6d1e35bba66fc88f1
```

If Git authentication is available, clone the blank Overleaf project and copy
this folder's article files into it.

# Overleaf Sync

Target Overleaf project:

```text
https://www.overleaf.com/project/6a176bf6d1e35bba66fc88f1
```

Expected Git remote:

```text
https://git.overleaf.com/6a176bf6d1e35bba66fc88f1
```

Recommended workflow:

1. Clone the Overleaf project into a local sibling folder.
2. Copy `main.tex`, `references.bib`, `figures/`, `data/`, `scripts/`, and
   `docs/` into the clone.
3. Commit and push to Overleaf.
4. Compile on Overleaf with pdfLaTeX + BibTeX.

This folder is intentionally self-contained so that the Overleaf project can be
recreated from it.

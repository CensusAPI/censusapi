# Census-reader paper, v11 (CensusAPI Technical Report #1)

Self-contained LaTeX source, class file (`anvil-paper.cls`), bibliography, PGFPlots figures, and public-domain NARA 1940 evidence crops for *The Path to an Open Census Reading Model: Why Scale Loses to Domain Data on 1940s Handwriting, and How to Close the Gap*.

Unlike `census-reader.10`, this revision embeds no unlicensed CENSUS-HWR image crops (Panel (a) of Figure 3 tabulates verbatim predictions and single-word labels only, while Panel (b) uses four public-domain NARA 1940 cell crops from frame `01077`), vendors `anvil-paper.cls`, records the August 2026 `X3` capacity-vs-duration rematch, and includes Section 7's December 2026 postscript.

## Build

```bash
cd papers/census-reader.11
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

The built PDF is archived on Zenodo at <https://doi.org/10.5281/zenodo.25571265> (concept DOI `10.5281/zenodo.25571264`) and served on the site at `/papers/census-reader-draft.pdf` (`site/public/papers/census-reader-draft.pdf`).

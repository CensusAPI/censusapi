# Census-pipeline paper, v1 (CensusAPI Technical Report #2)

Self-contained LaTeX source, class file (`anvil-paper.cls`), bibliography, PGFPlots figures, and public-domain NARA 1940 evidence crops for *Geometry, Context, and Local Silicon: Systems Lessons from End-to-End 1940 Census Microfilm Transcription* — the second report in the CensusAPI technical-report series (companion to Technical Report #1, [`10.5281/zenodo.25571265`](https://doi.org/10.5281/zenodo.25571265)).

Every embedded raster image (`figures/reg-tilt-01085.jpg`, `figures/reg-faint-01089.jpg`, `figures/strip-01077-L41-45.jpg`, `figures/L42C7_name.jpg`, `figures/crop-english.jpg`, `figures/crop-age49.jpg`, `figures/crop-browneugene.jpg`) is cut from public-domain United States Government 1940 census microfilm (NARA microfilm publication T627, roll `m-t0627-00837`) by [`figures/src/make_nara_panels.py`](figures/src/make_nara_panels.py).

## Build

```bash
cd papers/census-pipeline.1
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

The built PDF is archived on Zenodo at <https://doi.org/10.5281/zenodo.25574451> (concept DOI `10.5281/zenodo.25574450`) and served on the site at `/papers/census-pipeline-v1.pdf` (`site/public/papers/census-pipeline-v1.pdf`).

# `pipeline/` — the Tier-1 / Tier-2 transcription pipeline

This package turns one enumeration district's 1940 population-schedule images
into a versioned, graded Parquet work unit. A page is registered, cut into
cells using `templates/1940/layout.json`, read by a near-free Tier-1 pass over
*every* cell, escalated to a capable VLM (Tier-2) only for the cells Tier-1
could not settle, assembled into person rows and households, then graded
against the FamilySearch index and written out with a cost report:

```
image -> per-page registration -> cells -> Tier-1 read -> Tier-2 read
      -> person rows -> households -> graded Parquet + cost report
```

Two properties are load-bearing. **It costs $0 by default** — Tier-2 runs as a
first-class stub unless you explicitly ask for a live backend and have
credentials — and **a re-run is a diff, not a migration**: every cell read is
cached under `(image sha256, layout_version, cell id)`, so re-running touches
only cells that are still unsettled. Every third-party dependency is imported
lazily, so the whole test suite runs under a bare interpreter with the
dependent tests reported as skipped.

## Module map

| Module | What it does |
|---|---|
| `__init__.py` | Tier-1 / Tier-2 transcription pipeline for 1940 US census population schedules. |
| `layout.py` | Cell enumeration and column semantics on top of `templates/1940/layout.json`. |
| `registration.py` | Production per-page registration for 1940 schedule frames. |
| `ocr.py` | Tier-1 OCR engines: a `tesseract` wrapper and an optional HTR model. |
| `tier1.py` | Tier-1: the near-free pass that reads *every* cell (DESIGN.md §4, tier 1). |
| `tier2.py` | Tier-2: a capable VLM reads only the cells Tier-1 could not settle. |
| `charclass.py` | A dedicated classifier for the schedule's single-character columns. |
| `codes.py` | Known answer sets for the 1940 schedule's single-mark columns. |
| `cache.py` | Idempotency: make a re-run a diff, not a migration. |
| `cost.py` | Cost accounting. |
| `assemble.py` | Person rows and household assembly (DESIGN.md §4: "household assembly"). |
| `parquet.py` | The DESIGN.md §4 work-unit contract, as Parquet. |
| `grading.py` | Grading: the number that decides everything (DESIGN.md §5). |
| `weak_label.py` | Weak labels: row-align index values to registered cell crops. |
| `report.py` | Render the Phase-0 accuracy + cost/page report section for `docs/phase0.md`. |
| `run.py` | Transcribe one enumeration district end to end (CLI entry point). |

Not modules: `ground_truth/` holds the grading fixtures — the committed
FamilySearch-shaped extract for ED 53-51 and its test fixture.
`requirements.txt` (Pillow, numpy, pyarrow, plus the optional `tesseract`
*binary*) and `requirements-trocr.txt` (the optional local handwriting engine,
`--tier1 trocr`) carry their own install instructions in comments.

Each `test_*.py` sits next to the module it exercises.

## Running the pipeline

Install into a virtualenv — Homebrew/system Pythons are PEP 668 "externally
managed" and refuse a bare `pip install`:

```bash
python3 -m venv .venv
./.venv/bin/pip install -r pipeline/requirements.txt
```

Then, from the repository root:

```bash
# $0 run of the whole Phase-0 ED (Tier-2 stubbed unless a key is present)
python -m pipeline.run

# explicit manifest and Tier-2 mode
python -m pipeline.run --manifest data/manifests/il-53-51.json --tier2 auto

# one page, for a quick look
python -m pipeline.run --frames 01077

# re-run: proves idempotency -- only unsettled cells are touched
python -m pipeline.run

# live Tier-2 (spends money; needs ANTHROPIC_API_KEY)
python -m pipeline.run --tier2 api --tier2-model claude-sonnet-4-6
```

`python -m pipeline.run --help` lists the rest (`--layout`, `--out`,
`--cache`, `--tier1`, `--grading-path`, `--report`, `--no-write`, …).

The **In** side of the DESIGN.md §4 work-unit contract is the committed
manifest (`data/manifests/<state>-<ed>.json`): ED id, image list, SHA256s.
Image hashes are taken *from the manifest*, never recomputed, so a
transcription is bound to the exact bytes the manifest promises.

## Running the tests

```bash
# from the repository root
python3 -m unittest discover -s pipeline -p 'test_*.py' -t .

# same thing via npm (also part of `npm test`)
npm run test:pipeline
```

The suite is offline and needs no third-party packages: tests that require
Pillow / numpy / pyarrow / `tesseract` skip themselves and report as skipped.

## Further reading

- [`docs/phase0.md` §7 — Phase-0 transcription run: accuracy and cost/page](../docs/phase0.md#7-phase-0-transcription-run-accuracy-and-costpage)
  — the auto-generated report this pipeline writes: where cells landed on the
  ladder, rows and households, cost, accuracy, calibration, idempotency.
- [`eval/registration/`](../eval/registration/README.md) — how well
  `registration.py` + `templates/1940/layout.json` actually fit NARA microfilm
  T627, measured per frame over the whole ED: rule-fit residuals, row phase
  against the printed line-number margins, and the film skew the template had
  only assumed. Regenerate with `scripts/registration_calibration.py`.
- [`docs/architecture-v2.md`](../docs/architecture-v2.md) — GPU bulk OCR →
  programmatic page grading → frontier patch-repair, the scaled-up design whose
  shape the Tier-1/Tier-2 split here is an early version of.
- [`docs/tier2-model-matrix.md`](../docs/tier2-model-matrix.md) — measured
  accuracy and cost per page across vision models and a 13-engine OCR/VLM sweep.
- [`DESIGN.md`](../DESIGN.md) §4 (work-unit contract), §5 (grading), §6
  (Phase-0 output).

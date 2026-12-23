"""Tier-1 / Tier-2 transcription pipeline for 1940 US census population schedules.

Turns one enumeration district's schedule images into a versioned Parquet
work unit, per DESIGN.md §4:

    image -> per-page registration -> cells -> Tier-1 read -> Tier-2 read
          -> person rows -> households -> graded Parquet + cost report

Module map
----------
``layout``        Cell enumeration + column semantics on top of ``templates/1940/layout.json``.
``registration``  Production per-page registration (every page, not just the calibration frame).
``ocr``           Thin ``tesseract`` subprocess wrapper (TSV word boxes + confidences).
``tier1``         Near-free pass over every cell: ink gating, column-aware strategy, confidence.
``tier2``         Pluggable capable-VLM pass over low-confidence cells (live + required $0 stub).
``cache``         Idempotency store keyed by (image sha256, layout_version, cell id).
``cost``          Per-page / per-run cost accounting.
``assemble``      Person rows and household assembly (joins across page breaks).
``parquet``       Work-unit schema + Parquet writers.
``grading``       Pluggable ground-truth sources + accuracy / calibration grader.
``weak_label``    Row-aligns index expectations to cell crops -> (crop, label) training pairs.
``report``        Markdown report renderer for ``docs/phase0.md``.
``run``           CLI entry point (``python -m pipeline.run``).

Everything here is import-safe without the optional third-party dependencies:
modules that need Pillow / numpy / pyarrow import them lazily so the test suite
can exercise the pure logic under a bare interpreter.
"""

__all__ = ["PIPELINE_VERSION"]

#: Bumped when a change would alter transcription output for identical inputs.
#: Recorded in every Parquet row so a re-read is a diff, not a migration.
PIPELINE_VERSION = "0.2.0"

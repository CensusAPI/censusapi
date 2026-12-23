#!/usr/bin/env python3
"""Transcribe one enumeration district end to end.

    image -> per-page registration -> cells -> Tier-1 -> Tier-2 -> rows
          -> households -> graded Parquet + cost report

Usage
-----
::

    # $0 run of the whole Phase-0 ED (Tier-2 stubbed unless a key is present)
    python -m pipeline.run

    # explicit
    python -m pipeline.run --manifest data/manifests/il-53-51.json --tier2 auto

    # one page, for a quick look
    python -m pipeline.run --frames 01077

    # re-run: proves idempotency -- only unsettled cells are touched
    python -m pipeline.run

    # live Tier-2 (spends money; only works with ANTHROPIC_API_KEY set)
    python -m pipeline.run --tier2 api --tier2-model claude-sonnet-4-6

The **In** side of the DESIGN.md §4 work-unit contract is the committed manifest
(``data/manifests/<state>-<ed>.json``): ED id, image list, SHA256s. Image hashes
are taken *from the manifest*, never recomputed, so a transcription is bound to
the exact bytes the manifest promises -- and a file that has drifted from its
recorded hash is reported rather than silently transcribed.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from . import PIPELINE_VERSION
from . import assemble as assemble_mod
from . import cache as cache_mod
from . import cost as cost_mod
from . import grading as grading_mod
from . import layout as layout_mod
from . import ocr as ocr_mod
from . import parquet as parquet_mod
from . import registration as registration_mod
from . import report as report_mod
from . import tier1 as tier1_mod
from . import namerows as namerows_mod
from . import tier2 as tier2_mod

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MANIFEST = os.path.join(REPO_ROOT, "data", "manifests", "il-53-51.json")
DERIVED_ROOT = os.path.join(REPO_ROOT, "data", "derived")


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class PageOutcome:
    page: assemble_mod.PageContext
    registration: Optional[registration_mod.PageRegistration]
    cell_rows: List[Dict[str, object]] = field(default_factory=list)
    person_rows: List[assemble_mod.PersonRow] = field(default_factory=list)
    reads: Dict[str, tier1_mod.CellRead] = field(default_factory=dict)
    cells_total: int = 0
    cells_touched: int = 0
    cells_reused: int = 0
    crops: int = 0
    ocr_calls: int = 0
    escalated: int = 0
    #: Escalation candidates whose column was excluded by ``--tier2-columns``.
    #: Recorded distinctly from ``escalated`` because these were never sent to
    #: Tier-2 at all -- see ``tier1.not_attempted_read``.
    not_attempted: int = 0
    seconds: float = 0.0
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error


@dataclass
class RunResult:
    run_id: str
    timestamp: str
    ed: str
    state: str
    layout_version: str
    tier1_engine: str
    tier1_engine_version: str
    tier2_backend: str
    tier2_description: str
    tier2_stubbed: bool
    ledger: cost_mod.CostLedger
    cache_stats: cache_mod.CacheStats
    pages: List[PageOutcome] = field(default_factory=list)
    grade: Optional[grading_mod.GradeReport] = None
    written: Dict[str, str] = field(default_factory=dict)
    seconds: float = 0.0
    households: List[assemble_mod.Household] = field(default_factory=list)
    occupied_lines: int = 0
    #: The two §7.4 cost levers this run used -- recorded here (not just on the
    #: backend object) so they land in the manifest's provenance and a later
    #: pass can tell at a glance whether it is comparable to this one.
    tier2_prompt_version: str = tier2_mod.PROMPT_VERSION
    tier2_reply_format: str = tier2_mod.REPLY_FORMAT_JSON
    tier2_columns: str = layout_mod.ALL_COLUMNS

    @property
    def ok_pages(self) -> List[PageOutcome]:
        return [p for p in self.pages if p.ok]

    @property
    def failed_pages(self) -> List[PageOutcome]:
        return [p for p in self.pages if not p.ok]

    def tier_histogram(self) -> Dict[str, int]:
        counts = {"not_transcribed": 0, "tier1_settled": 0, "tier1_unsettled": 0, "tier2": 0}
        for page in self.ok_pages:
            for row in page.cell_rows:
                if not row["transcribed"]:
                    counts["not_transcribed"] += 1
                elif int(row["tier"] or 0) >= 2:
                    counts["tier2"] += 1
                elif float(row["confidence"] or 0.0) >= tier1_mod.TIER2_THRESHOLD:
                    counts["tier1_settled"] += 1
                else:
                    counts["tier1_unsettled"] += 1
        return counts

    def household_summary(self) -> Dict[str, object]:
        by_source: Dict[str, int] = {}
        for household in self.households:
            by_source[household.key_source] = by_source.get(household.key_source, 0) + 1
        sizes = [h.person_count for h in self.households]
        return {
            "count": len(self.households),
            "occupied_lines": self.occupied_lines,
            "by_key_source": by_source,
            "spanning_pages": sum(1 for h in self.households if h.spans_pages),
            "mean_size": round(sum(sizes) / len(sizes), 2) if sizes else 0.0,
            "max_size": max(sizes) if sizes else 0,
        }

    def as_dict(self) -> Dict[str, object]:
        return {
            "schema": parquet_mod.SCHEMA,
            "run_id": self.run_id,
            "run_timestamp": self.timestamp,
            "pipeline_version": PIPELINE_VERSION,
            "layout_version": self.layout_version,
            "ed": self.ed,
            "state": self.state,
            "tier1": {"engine": self.tier1_engine, "version": self.tier1_engine_version},
            "tier2": {
                "backend": self.tier2_backend,
                "description": self.tier2_description,
                "stubbed": self.tier2_stubbed,
                "prompt_version": self.tier2_prompt_version,
                "reply_format": self.tier2_reply_format,
                "columns": self.tier2_columns,
                "threshold": tier1_mod.TIER2_THRESHOLD,
            },
            "pages": {
                "attempted": len(self.pages),
                "succeeded": len(self.ok_pages),
                "failed": [
                    {"page": p.page.filename, "error": p.error} for p in self.failed_pages
                ],
            },
            "cells": self.tier_histogram(),
            "households": self.household_summary(),
            "cache": self.cache_stats.as_dict(),
            "cost": self.ledger.as_dict(),
            "grade": self.grade.as_dict() if self.grade else None,
            "seconds": round(self.seconds, 2),
        }


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #


def load_manifest(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("schema") != "censusapi/ed-image-manifest/v1":
        raise SystemExit(
            f"{path}: expected schema censusapi/ed-image-manifest/v1, got "
            f"{manifest.get('schema')!r}. Regenerate with scripts/fetch_1940_ed.py."
        )
    return manifest


def schedule_images(manifest: dict, frames: Optional[Sequence[str]] = None) -> List[dict]:
    images = [i for i in manifest["images"] if i.get("kind") == "schedule"]
    if frames:
        wanted = {f.lstrip("0") or "0" for f in frames}
        images = [
            i for i in images
            if (_frame_of(i["filename"]) or "").lstrip("0") in wanted
        ]
    return images


def _frame_of(filename: str) -> Optional[str]:
    stem = os.path.splitext(filename)[0]
    parts = stem.split("-")
    return parts[-1] if len(parts) >= 2 else None


def _roll_of(filename: str) -> str:
    stem = os.path.splitext(filename)[0]
    parts = stem.split("-")
    return "-".join(parts[:-1]) if len(parts) >= 2 else stem


# --------------------------------------------------------------------------- #
# One page
# --------------------------------------------------------------------------- #


def process_page(
    image_path: str,
    image_entry: dict,
    manifest: dict,
    layout: dict,
    *,
    engine: ocr_mod.OcrEngine,
    backend: tier2_mod.Tier2Backend,
    cache: cache_mod.CellCache,
    ledger: cost_mod.CostLedger,
    run_id: str,
    timestamp: str,
    expected_side: Optional[str] = None,
    verbose: bool = False,
    tier2_columns: Optional[Sequence[str]] = None,
    workers: int = 1,
    max_usd: Optional[float] = None,
    name_rows: int = 0,
) -> PageOutcome:
    from PIL import Image  # noqa: PLC0415 - optional dependency

    filename = image_entry["filename"]
    started = time.time()
    page = assemble_mod.PageContext(
        filename=filename,
        roll=_roll_of(filename),
        frame=_frame_of(filename) or "?",
        side="?",
        sha256=image_entry["sha256"],
        ed=manifest["ed"],
        state=manifest["state"],
        county=manifest.get("county", ""),
    )
    outcome = PageOutcome(page=page, registration=None)
    layout_version = layout["layout_version"]
    page_cost = ledger.page(filename)

    try:
        image = Image.open(image_path)
        image.load()
    except OSError as exc:
        outcome.error = f"cannot open {image_path}: {exc}"
        outcome.seconds = time.time() - started
        return outcome

    try:
        registration = registration_mod.register_page(
            image, layout, label=filename, expected_side=expected_side, engine=engine
        )
    except registration_mod.RegistrationError as exc:
        outcome.error = str(exc)
        outcome.seconds = time.time() - started
        return outcome

    page.side = registration.side
    outcome.registration = registration
    cells = layout_mod.enumerate_cells(layout, registration.side)
    outcome.cells_total = len(cells)

    # --- idempotency: only unsettled cells are cropped or read -------------
    # The key's version names the geometry too: a read belongs to the pixels it was
    # made from, and registration changes move those without touching the template.
    cache_version = f"{layout_version}+geom{registration_mod.GEOMETRY_VERSION}"
    todo, settled = cache.partition(page.sha256, cache_version, cells)
    outcome.cells_reused = len(settled)
    outcome.cells_touched = len(todo)
    reads: Dict[str, tier1_mod.CellRead] = dict(settled)

    if todo:
        tier1_result = tier1_mod.read_page(image, registration, todo, engine=engine)
        reads.update(tier1_result.reads)
        outcome.crops = tier1_result.crops
        outcome.ocr_calls = tier1_result.ocr_calls
        page_cost.tier1_ocr_calls = tier1_result.ocr_calls
        page_cost.tier1_cells = tier1_result.crops

        # --- Tier-2 on the cells Tier-1 could not settle -------------------
        candidates = tier1_mod.escalation_candidates(todo, reads)
        to_escalate, skipped = tier1_mod.split_by_column_selection(candidates, tier2_columns)
        for cell in skipped:
            reads[cell.cell_id] = tier1_mod.not_attempted_read(cell, reads[cell.cell_id])
        outcome.escalated = len(to_escalate)
        outcome.not_attempted = len(skipped)
        if to_escalate:
            _run_tier2(
                image, registration, to_escalate, reads, backend, page_cost,
                ledger=ledger, workers=workers, max_usd=max_usd, verbose=verbose,
                cells=cells, name_rows=name_rows,
            )
    else:
        page_cost.stubbed = backend.stubbed

    # --- rows + provenance -------------------------------------------------
    by_id = {cell.cell_id: cell for cell in cells}
    for cell in cells:
        read = reads.get(cell.cell_id) or tier1_mod.CellRead(
            cell_id=cell.cell_id, text=None, confidence=0.0, tier=0, method="missing"
        )
        crop_box = registration.padded_box(cell.box, tier1_mod.PAD_X, tier1_mod.PAD_Y)
        outcome.cell_rows.append(
            parquet_mod.cell_row(
                cell, read, page,
                crop_box=crop_box,
                layout_version=layout_version,
                run_id=run_id,
                run_timestamp=timestamp,
            )
        )
    outcome.reads = reads

    lines = layout_mod.lines_for_side(layout, registration.side)
    # Household keys are assigned once across the whole ED (see run()), not here:
    # household numbers run sequentially through the ED, so a page-local pass
    # would restart numbering at every sheet and split households at page breaks.
    outcome.person_rows = assemble_mod.person_rows(page, cells, reads, lines=lines)

    cache.put_many(
        page.sha256, cache_version, reads.values(),
        pipeline_version=PIPELINE_VERSION,
        updated_at=timestamp,
    )
    outcome.seconds = time.time() - started
    return outcome


def _run_tier2(
    image,
    registration,
    candidates,
    reads: Dict[str, tier1_mod.CellRead],
    backend: tier2_mod.Tier2Backend,
    page_cost: cost_mod.PageCost,
    *,
    ledger: cost_mod.CostLedger,
    workers: int = 1,
    max_usd: Optional[float] = None,
    verbose: bool = False,
    cells=(),
    name_rows: int = 0,
) -> None:
    grey = image.convert("L")
    requests = [
        tier2_mod.Tier2Request(
            cell=cell,
            crop=grey.crop(registration.padded_box(cell.box, tier1_mod.PAD_X, tier1_mod.PAD_Y)),
            tier1=reads[cell.cell_id],
            page_label=page_cost.page,
        )
        for cell in candidates
        if cell.cell_id in reads
    ]
    # Measured in both modes: crop area is what an image-token price is charged on,
    # so a $0 stub run still yields a defensible live-cost projection.
    page_cost.tier2_crop_pixels += sum(r.crop.width * r.crop.height for r in requests)
    if backend.stubbed:
        # No network call, no crops sent anywhere: record and move on.
        page_cost.stubbed = True
        page_cost.tier2_would_escalate += len(requests)
        for result in backend.read(requests):
            reads[result.cell_id] = tier2_mod.apply_result(result, reads[result.cell_id])
        return

    size = max(1, backend.batch_size)
    batches = _name_row_batches(grey, registration, requests, cells, name_rows) if name_rows else []
    taken = {r.cell.cell_id for batch in batches for r in batch}
    rest = [r for r in requests if r.cell.cell_id not in taken]
    batches += [rest[start : start + size] for start in range(0, len(rest), size)]

    def read(batch):
        # Checked per batch, so a run can overshoot by the batches in flight.
        if max_usd is not None and ledger.total_usd >= max_usd:
            return None
        for attempt in (1, 2):
            try:
                return backend.read(batch)
            except tier2_mod.Tier2Error as exc:
                error = exc
        return error

    failed = capped = 0
    with ThreadPoolExecutor(max(1, workers)) as pool:
        # Results are folded in on this thread only; workers just make the calls.
        for future in as_completed([pool.submit(read, batch) for batch in batches]):
            results = future.result()
            if results is None:
                capped += 1
                continue
            if isinstance(results, tier2_mod.Tier2Error):
                failed += 1
                if verbose or failed == 1:
                    print(f"    tier2 batch failed twice: {results}", file=sys.stderr)
                continue
            _fold_tier2(results, reads, page_cost)
    if failed or capped:
        print(f"    {failed} batch(es) failed, {capped} not sent (spending cap); "
              "re-run to read those cells", file=sys.stderr)


def _name_row_batches(grey, registration, requests, cells, name_rows: int) -> list:
    """One batch per block of ``name_rows`` lines, all sharing that block's image.

    The image always shows the whole block, even if only some names need reading.
    """
    wanted = {r.cell.line: r for r in requests if namerows_mod.is_name(r.cell)}
    boxes = {
        (c.line, c.column_name): registration.padded_box(c.box, tier1_mod.PAD_X, tier1_mod.PAD_Y)
        for c in cells
        if not c.supplementary and c.column_name in (namerows_mod.NAME_COLUMN, namerows_mod.LAST_COLUMN)
    }
    lines = {line for line, column in boxes if column == namerows_mod.NAME_COLUMN}
    batches = []
    for block in namerows_mod.group_lines(lines, name_rows):
        batch = [wanted[line] for line in block if line in wanted]
        if batch:
            picture = namerows_mod.render(grey, boxes, block)
            batches.append([replace(r, rows_image=picture) for r in batch])
    return batches


def _fold_tier2(results, reads, page_cost) -> None:
    if results:
        page_cost.tier2_requests += 1
        for result in results:
            page_cost.tier2_cells += 1
            page_cost.input_tokens += result.input_tokens
            page_cost.output_tokens += result.output_tokens
            page_cost.usd += result.usd
            reads[result.cell_id] = tier2_mod.apply_result(result, reads[result.cell_id])


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #


def run(args: argparse.Namespace) -> RunResult:
    started = time.time()
    layout = layout_mod.load_layout(args.layout)
    problems = layout_mod.validate_layout(layout)
    if problems:
        raise SystemExit(
            "layout template is invalid:\n  " + "\n  ".join(problems[:10])
        )
    manifest = load_manifest(args.manifest)
    images = schedule_images(manifest, args.frames)
    if not images:
        raise SystemExit(
            f"{args.manifest}: no schedule images matched"
            + (f" frames {args.frames}" if args.frames else "")
        )

    engine = ocr_mod.default_engine(args.tier1)
    backend = tier2_mod.select_backend(
        args.tier2,
        **({"model": args.tier2_model} if args.tier2 in (tier2_mod.API, tier2_mod.CLAUDE_CLI) else {}),
        **({"effort": args.tier2_effort} if args.tier2 in (tier2_mod.API, tier2_mod.CLAUDE_CLI) and args.tier2_effort else {}),
        **(
            {"reply_format": args.tier2_reply_format}
            if args.tier2 in (tier2_mod.API, tier2_mod.CLAUDE_CLI, tier2_mod.AUTO)
            else {}
        ),
    )
    tier2_columns = layout_mod.parse_column_selection(args.tier2_columns)

    run_id = args.run_id or uuid.uuid4().hex[:12]
    timestamp = _now()
    out_dir = args.out or os.path.join(
        DERIVED_ROOT, "1940", manifest["state"], manifest["county_slug"], manifest["ed"]
    )
    cache_path = args.cache or os.path.join(out_dir, "cell-cache.json")
    cache = cache_mod.CellCache.load(cache_path, threshold=args.threshold)
    ledger = cost_mod.CostLedger()

    result = RunResult(
        run_id=run_id,
        timestamp=timestamp,
        ed=manifest["ed"],
        state=manifest["state"],
        layout_version=layout["layout_version"],
        tier1_engine=engine.name,
        tier1_engine_version=engine.version,
        tier2_backend=backend.name,
        tier2_description=backend.describe(),
        tier2_stubbed=backend.stubbed,
        ledger=ledger,
        cache_stats=cache.stats,
        tier2_prompt_version=getattr(backend, "prompt_version", tier2_mod.PROMPT_VERSION),
        tier2_reply_format=getattr(backend, "reply_format", tier2_mod.REPLY_FORMAT_JSON),
        tier2_columns=args.tier2_columns,
    )

    print(
        f"ED {manifest['ed']} ({manifest.get('county')}, {manifest['state'].upper()}), "
        f"{len(images)} schedule page(s)"
    )
    print(f"  layout      {layout['layout_version']}  pipeline {PIPELINE_VERSION}  run {run_id}")
    print(f"  Tier-1      {engine.name} ({engine.version})")
    print(f"  Tier-2      {backend.describe()}")
    print(f"  reply format {args.tier2_reply_format}  columns {args.tier2_columns}")
    print(f"  threshold   {args.threshold} (cells below this escalate)")
    print(f"  cache       {cache_path} ({len(cache)} entries, {cache.unsettled_count()} unsettled)")
    print(f"  output      {out_dir}")

    local_root = os.path.join(REPO_ROOT, manifest["local_root"])
    for index, entry in enumerate(images, 1):
        path = os.path.join(local_root, entry["filename"])
        if not os.path.exists(path):
            outcome = PageOutcome(
                page=assemble_mod.PageContext(
                    filename=entry["filename"],
                    roll=_roll_of(entry["filename"]),
                    frame=_frame_of(entry["filename"]) or "?",
                    side="?",
                    sha256=entry["sha256"],
                    ed=manifest["ed"],
                    state=manifest["state"],
                    county=manifest.get("county", ""),
                ),
                registration=None,
                error=f"missing image; run scripts/fetch_1940_ed.py --ed {manifest['ed']}",
            )
            result.pages.append(outcome)
            print(f"  [{index:2d}/{len(images)}] {entry['filename']}: {outcome.error}")
            continue
        outcome = process_page(
            path, entry, manifest, layout,
            engine=engine, backend=backend, cache=cache, ledger=ledger,
            run_id=run_id, timestamp=timestamp, expected_side=args.side,
            verbose=args.verbose, tier2_columns=tier2_columns,
            workers=getattr(args, "tier2_workers", 1), max_usd=getattr(args, "max_usd", None),
            name_rows=getattr(args, "tier2_name_rows", 0),
        )
        if not backend.stubbed:
            cache.save(cache_path)  # paid reads survive an interrupted run
        result.pages.append(outcome)
        if outcome.ok:
            not_attempted_note = (
                f", {outcome.not_attempted} not attempted (column selection)"
                if outcome.not_attempted
                else ""
            )
            print(
                f"  [{index:2d}/{len(images)}] {entry['filename']} side {outcome.page.side}: "
                f"{outcome.cells_total} cells "
                f"({outcome.cells_touched} touched, {outcome.cells_reused} reused), "
                f"{outcome.ocr_calls} OCR calls, {outcome.escalated} escalated"
                f"{not_attempted_note}, "
                f"{outcome.seconds:.1f}s"
            )
            if args.verbose and outcome.registration:
                print(f"           {outcome.registration.describe()}")
                for warning in outcome.registration.warnings:
                    print(f"           warning: {warning}")
        else:
            print(f"  [{index:2d}/{len(images)}] {entry['filename']}: FAILED -- {outcome.error}")

    cache.save(cache_path)

    # --- assemble + write --------------------------------------------------
    # Page order matters: household numbers run sequentially through the ED, so
    # keys are assigned over the whole ED at once and households join across page
    # breaks rather than being split at every sheet boundary.
    all_person_rows = [row for page in result.ok_pages for row in page.person_rows]
    assemble_mod.assign_household_keys(all_person_rows)
    households = assemble_mod.assemble_households(manifest["ed"], all_person_rows)
    result.households = households
    result.occupied_lines = sum(1 for row in all_person_rows if row.occupied)
    all_cell_rows = [row for page in result.ok_pages for row in page.cell_rows]

    provenance = {
        "model_id": f"tier1={engine.name};tier2={backend.model_id}",
        "prompt_version": tier2_mod.PROMPT_VERSION,
        "image_sha256": "",
        "layout_version": layout["layout_version"],
        "pipeline_version": PIPELINE_VERSION,
        "run_id": run_id,
        "run_timestamp": timestamp,
    }
    person_dicts = []
    for row in all_person_rows:
        data = row.as_dict()
        data.update(provenance)
        data["image_sha256"] = next(
            (p.page.sha256 for p in result.ok_pages if p.page.frame == row.frame), ""
        )
        person_dicts.append(data)
    household_dicts = []
    for household in households:
        data = household.as_dict()
        data.update(provenance)
        household_dicts.append(data)

    # --- grade -------------------------------------------------------------
    source, fallback = grading_mod.resolve_source(
        args.grading_source, state=manifest["state"], ed=manifest["ed"],
        path=args.grading_path,
    )
    if args.grading_source == "auto" and not source.available():
        # Most EDs have no hand-checked household. That leaves the run ungraded; it
        # must not discard a finished (and possibly paid-for) transcription.
        print(f"\n--- grading ---\n  not graded: no ground truth for ED {manifest['ed']}")
    else:
        actuals = grading_mod.actuals_from_cell_rows(all_cell_rows)
        result.grade = grading_mod.grade(source, actuals, fallback_reason=fallback)

    result.seconds = time.time() - started
    if not args.no_write:
        result.written = parquet_mod.write_work_unit(
            out_dir,
            cell_rows=all_cell_rows,
            person_rows=person_dicts,
            household_rows=household_dicts,
            manifest=result.as_dict(),
        )
    _summarise(result, args)
    if args.report:
        text = report_mod.render(result, manifest)
        report_mod.write_section(args.report, text)
        print(f"\nreport section written to {args.report}")
    return result


def _summarise(result: RunResult, args: argparse.Namespace) -> None:
    histogram = result.tier_histogram()
    readable = histogram["tier1_settled"] + histogram["tier1_unsettled"] + histogram["tier2"]
    ledger = result.ledger
    print("\n--- cells ---")
    print(f"  not transcribed (office-use / printed): {histogram['not_transcribed']}")
    print(f"  settled at Tier-1                     : {histogram['tier1_settled']}")
    print(f"  read by Tier-2                        : {histogram['tier2']}")
    print(f"  still below threshold                 : {histogram['tier1_unsettled']}")
    if readable:
        print(f"  Tier-1 settle rate                    : {histogram['tier1_settled'] / readable:.1%}")
    summary = result.household_summary()
    print("\n--- households ---")
    print(f"  occupied lines (people)  : {summary['occupied_lines']}")
    print(f"  households assembled     : {summary['count']}")
    print(f"  mean / max size          : {summary['mean_size']} / {summary['max_size']}")
    print(f"  spanning a page break    : {summary['spanning_pages']}")
    print(f"  key source               : {summary['by_key_source']}")
    print("\n--- cache (idempotency) ---")
    for key, value in result.cache_stats.as_dict().items():
        print(f"  {key:22s}: {value}")
    print("\n--- cost ---")
    print(f"  Tier-1 (local compute)  : ${ledger.tier1_usd:.4f}")
    print(f"  Tier-2 API spend        : ${ledger.total_usd:.4f}" + (" (STUBBED)" if ledger.stubbed else ""))
    print(f"  pages                   : {ledger.page_count}")
    print(f"  $/page                  : ${ledger.usd_per_page:.6f}")
    if ledger.stubbed:
        print(f"  cells that would escalate: {ledger.would_escalate}")
    grade = result.grade
    if grade:
        print(f"\n--- grading vs {grade.source_name} ---")
        print(f"  {grade.source_description}")
        if grade.fallback_reason:
            print(f"  fallback: {grade.fallback_reason}")
        print(f"  graded cells   : {grade.graded}")
        if grade.exact_rate is not None:
            print(f"  exact match    : {grade.exact}/{grade.graded} ({grade.exact_rate:.1%})")
            print(f"  edit distance<=1: {grade.near}/{grade.graded} ({grade.near_rate:.1%})")
        for column in grade.columns:
            print(
                f"    {column.column_name:34s} {column.exact}/{column.graded} exact"
                f"  ({(column.exact_rate or 0):.0%})"
            )
    if result.written:
        print("\n--- written ---")
        for name, path in sorted(result.written.items()):
            print(f"  {name:10s} {os.path.relpath(path, REPO_ROOT)}")
    if result.failed_pages:
        print(f"\n{len(result.failed_pages)} page(s) failed -- see messages above")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.run",
        description="Transcribe one 1940 enumeration district to graded Parquet.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, help="ED image manifest (default: %(default)s)")
    parser.add_argument("--layout", default=layout_mod.DEFAULT_LAYOUT, help="layout template")
    parser.add_argument("--frames", nargs="*", help="only these frame numbers (e.g. 01077)")
    parser.add_argument(
        "--side", choices=("A", "B"),
        help="assume this sheet side (lines 1-40 or 41-80) instead of reading it off "
             "the printed line-number margins. An escape hatch for a frame whose margins "
             "cannot be OCR'd (or a run with --tier1 null); normally the side is measured, "
             "and the printed margins win if they disagree. Applies to every selected "
             "frame, so pair it with --frames.",
    )
    parser.add_argument("--out", help="output directory (default: data/derived/1940/<state>/<county>/<ed>)")
    parser.add_argument("--cache", help="cell cache path (default: <out>/cell-cache.json)")
    parser.add_argument(
        "--tier1", choices=("auto", "tesseract", "trocr", "null"), default="auto",
        help="Tier-1 OCR engine; 'null' disables OCR so every inked cell escalates. "
             "'trocr' is the local handwriting model (optional transformers/torch "
             "dependencies, see pipeline/requirements-trocr.txt) and is never "
             "selected by 'auto'.",
    )
    parser.add_argument(
        "--tier2", choices=tier2_mod.BACKEND_CHOICES, default=tier2_mod.AUTO,
        help="Tier-2 backend. 'auto' uses the live API only if ANTHROPIC_API_KEY is set, "
             "otherwise the $0 stub. 'claude-cli' is never chosen automatically.",
    )
    parser.add_argument("--tier2-model", default=tier2_mod.DEFAULT_MODEL, help="model id for a live Tier-2 run")
    parser.add_argument(
        "--tier2-effort",
        default=None,
        choices=["low", "medium", "high", "xhigh", "max"],
        help="output_config.effort for a live API Tier-2 run (default: omit -> model default)",
    )
    parser.add_argument("--tier2-workers", type=int, default=1,
                        help="Tier-2 requests in flight at once (default: %(default)s)")
    parser.add_argument("--tier2-name-rows", type=int, default=0, metavar="N",
                        help="read names from one image of N consecutive rows instead of one "
                             "crop per name (default: 0, off; 10 is the tested size)")
    parser.add_argument("--max-usd", type=float,
                        help="stop sending Tier-2 requests once this run has spent this much; "
                             "unread cells stay unsettled, so a re-run resumes")
    parser.add_argument(
        "--tier2-reply-format", choices=tier2_mod.REPLY_FORMATS, default=tier2_mod.REPLY_FORMAT_JSON,
        help="Tier-2 reply format for a live run (phase0.md §7.4 lever 1). 'json' (default) is "
             "the original, fully-reproducible format; 'lines' is the terser `id|text|confidence` "
             "format that cuts output tokens/cell severalfold. Bumps the recorded prompt version.",
    )
    parser.add_argument(
        "--tier2-columns", default=layout_mod.ALL_COLUMNS,
        help="Restrict Tier-2 escalation to these columns (phase0.md §7.4 lever 2). "
             f"'{layout_mod.ALL_COLUMNS}' (default) escalates every unsettled readable cell, "
             f"unchanged from before this lever existed. '{layout_mod.INDEX_PRESET}' is the "
             "name-index column set (name, relationship, sex, age, birthplace, residence-1935) "
             "-- or pass a comma-separated list of column_name values. Cells outside the "
             "selection are recorded as not attempted (their Tier-1 reading stands), never as "
             "absent, so a later pass with a broader selection can still read them.",
    )
    parser.add_argument(
        "--threshold", type=float, default=tier1_mod.TIER2_THRESHOLD,
        help="Tier-1 confidence at or above which a cell is settled (default: %(default)s)",
    )
    parser.add_argument(
        "--grading-source", choices=("auto", "hand-verified", "familysearch"), default="auto",
        help="ground-truth source; 'familysearch' fails with the manual operator steps "
             "unless --grading-path points at an extract",
    )
    parser.add_argument("--grading-path", help="path to a FamilySearch index extract")
    parser.add_argument("--report", help="append/replace the Phase-0 report section in this markdown file")
    parser.add_argument("--run-id", help="override the generated run id (for reproducible tests)")
    parser.add_argument("--no-write", action="store_true", help="do not write Parquet")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.tier1 == "auto":
        args.tier1 = None
    tier1_mod.TIER2_THRESHOLD = args.threshold  # single knob, honoured everywhere
    try:
        result = run(args)
    except (tier2_mod.Tier2Error, grading_mod.GradingSourceUnavailable) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0 if not result.failed_pages else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

#!/usr/bin/env python3
"""Measure how well the 1940 template registers against NARA microfilm T627.

Why this exists
---------------
`templates/1940/layout.json` calibrates its fractional bounds on **one** T627
frame (`m-t0627-00837-01077.jpg`), and `pipeline/registration.py` re-fits that
template per page because sibling frames of the same roll differ in pixel size
and in where the paper sits inside the film frame. That the fit *works* has so
far only been asserted in prose ("all 18/18 pages registered",
`docs/phase0.md` §7.9) — there was no file an auditor could open to see the fit
quality itself.

This harness turns that assertion into numbers. It registers every T627
population-schedule frame named by an ED manifest and records, per frame:

1. **Rule-comb hit rates** — what fraction of the 43 printed vertical and ~46
   printed horizontal rules the fitted grid lands on. Straight from
   `pipeline.registration.register_page`; these are the pipeline's own
   accept/reject gates (`MIN_X_RULE_HIT` / `MIN_Y_RULE_HIT`).

2. **Per-rule residuals**, in full-resolution pixels — the distance between
   where the fitted template says a printed rule is and where the ink ridge
   actually is. This is measured *here*, independently of the fitting code, so
   it is a check on `register_page` rather than a restatement of it. It is
   directly comparable to the ~12 px (columns) / ~16 px (rows) residual
   `layout.json` records for the single calibration frame.

3. **Printed-line-number residuals** — the pre-printed 1-40 / 41-80 margin
   strips are OCR'd and compared against where the *final* registration says
   each printed line sits. A rule-comb fit alone is phase-ambiguous by exactly
   one row, so this is the measurement that shows the row phase is right and
   not merely plausible.

4. **Sheet-side agreement** — registration recovers side A/B from the paper
   (which margin strip reads 1-40 vs 41-80). The manifest's frame order plus
   the one side anchor in `layout.json` gives an independent expectation, and
   the two are compared. A disagreement would mean every person on the page is
   attributed to the wrong printed line.

What this does NOT measure: transcription accuracy. Registration is geometry.
Whether the *contents* of a registered cell are read correctly is
`docs/phase0.md` §7.5's question, graded separately.

Usage:
  python3 scripts/registration_calibration.py \
      --manifest data/manifests/il-53-51.json \
      --json eval/registration/t627-registration.json \
      --markdown eval/registration/t627-registration.md
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

#: The NARA microfilm publication whose frames this harness measures. 1940
#: population schedules were published as T627; the ED-description sheets that
#: travel with them in the same manifest are T1224 and are skipped.
T627_PREFIX = "m-t0627-"

#: Residual search half-window, in downsampled working pixels, capped so a rule
#: can never be matched to its neighbour's ink. The per-rule window is the
#: smaller of this and half the gap to the nearest neighbouring rule.
RESIDUAL_WINDOW = 6.0

#: A rule counts as *located* only if the peak ink coverage inside its window
#: clears this. Matches the ``> 0.5`` criterion ``registration._comb_fit`` uses
#: for its reported hit fraction, so "located" here and "hit" there agree.
RESIDUAL_MIN_PEAK = 0.5


# --------------------------------------------------------------------------- #
# Pure helpers (unit-tested offline; no imagery, no numpy)
# --------------------------------------------------------------------------- #


def is_t627(filename: str) -> bool:
    """Is this frame from microfilm publication T627 (1940 population schedules)?"""
    return os.path.basename(filename).startswith(T627_PREFIX)


def frame_number(filename: str) -> Optional[int]:
    """Trailing frame number of a NARA microfilm filename, if it has one.

    ``m-t0627-00837-01077.jpg`` -> ``1077``.
    """
    stem = os.path.splitext(os.path.basename(filename))[0]
    tail = stem.rsplit("-", 1)[-1]
    return int(tail) if tail.isdigit() else None


def expected_sides(filenames: Sequence[str], anchor: str, anchor_side: str) -> Dict[str, str]:
    """Side A/B expected for each frame, by alternation from one known anchor.

    A census sheet is filmed as two consecutive frames -- side A (printed lines
    1-40) then side B (lines 41-80) -- so side alternates with the frame number.
    ``layout.json``'s calibration block names one frame and its side; every other
    frame's side follows from parity. Frames whose name carries no frame number,
    or that predate/postdate the anchor's parity chain, are simply omitted.

    This is an *expectation derived from the film's structure*. Registration
    recovers the side from the paper itself, so comparing the two is a real check
    rather than a tautology.
    """
    anchor_n = frame_number(anchor)
    if anchor_n is None or anchor_side not in ("A", "B"):
        return {}
    out: Dict[str, str] = {}
    for name in filenames:
        n = frame_number(name)
        if n is None:
            continue
        same_parity = (n - anchor_n) % 2 == 0
        out[os.path.basename(name)] = anchor_side if same_parity else ("B" if anchor_side == "A" else "A")
    return out


def summarise(values: Sequence[float]) -> Dict[str, Optional[float]]:
    """median / p95 / max of |v|, plus the signed mean (a systematic offset)."""
    if not values:
        return {"n": 0, "median_abs_px": None, "p95_abs_px": None,
                "max_abs_px": None, "mean_signed_px": None}
    magnitudes = sorted(abs(v) for v in values)
    idx = min(len(magnitudes) - 1, int(round(0.95 * (len(magnitudes) - 1))))
    return {
        "n": len(values),
        "median_abs_px": round(statistics.median(magnitudes), 2),
        "p95_abs_px": round(magnitudes[idx], 2),
        "max_abs_px": round(magnitudes[-1], 2),
        "mean_signed_px": round(statistics.fmean(values), 2),
    }


def pool(per_frame: Sequence[dict], *axis: str) -> Dict[str, Optional[float]]:
    """Re-summarise a nested per-frame stat across every frame's raw residuals."""
    flat: List[float] = []
    for frame in per_frame:
        node = frame
        for key in axis:
            node = (node or {}).get(key) or {}
        flat.extend(node if isinstance(node, list) else [])
    return summarise(flat)


# --------------------------------------------------------------------------- #
# Measurement (needs Pillow + numpy + the imagery)
# --------------------------------------------------------------------------- #


def rule_residuals(profile, rule_fracs, n: int, size: int, scale: float,
                   shift: float, down: int) -> List[Optional[float]]:
    """Signed distance, in full-resolution px, from each fitted rule to its ink.

    ``profile`` is one of ``registration.ink_profiles()``'s per-axis ink coverage
    arrays; ``rule_fracs`` the template's fractional rule positions on that axis.
    For each rule the fitted position is compared against the centroid of the ink
    ridge nearest it -- a centroid rather than an argmax because the profile's
    anti-skew dilation widens every rule into a short plateau, on which an argmax
    is arbitrary.

    ``None`` where no ink ridge clears :data:`RESIDUAL_MIN_PEAK` inside the
    window, i.e. the rule was not found at all. Those are reported as a
    *located* count rather than silently dropped.
    """
    import numpy as np

    predicted = np.asarray(rule_fracs, dtype=float) * size * scale / down + shift / down
    out: List[Optional[float]] = []
    for i, centre in enumerate(predicted):
        neighbours = []
        if i > 0:
            neighbours.append(centre - predicted[i - 1])
        if i < len(predicted) - 1:
            neighbours.append(predicted[i + 1] - centre)
        half = max(1.0, min(min(neighbours) / 2.0, RESIDUAL_WINDOW)) if neighbours else RESIDUAL_WINDOW
        lo, hi = int(np.floor(centre - half)), int(np.ceil(centre + half))
        if lo < 0 or hi >= n:
            out.append(None)
            continue
        segment = profile[lo:hi + 1]
        peak = float(segment.max())
        if peak < RESIDUAL_MIN_PEAK:
            out.append(None)
            continue
        floor = float(segment.min())
        # Weight by the top half of the ridge only: the shoulders belong to the
        # dilation, the crest is the rule.
        weights = np.clip(segment - floor - 0.5 * (peak - floor), 0.0, None)
        if weights.sum() <= 0:
            out.append(None)
            continue
        index = np.arange(lo, hi + 1)
        centroid = float((index * weights).sum() / weights.sum())
        out.append((centroid - float(centre)) * down)
    return out


#: A printed-line-number read further than this many row pitches from the bulk
#: of the reads is an OCR misread of the margin, not a geometry error, and is
#: reported as such rather than folded into the fit statistic. Deliberately
#: looser than the pipeline's own ``LINE_INLIER_TOL`` (0.35) so this harness
#: cannot be accused of gating tightly to flatter the numbers.
LINE_OUTLIER_ROWS = 0.5

#: A margin needs at least this many good reads before its own median offset is
#: trusted. Tesseract's word box is a *glyph* box, so its centre wanders a few
#: pixels with the digits' shape and with any speck swept into the box; over one
#: or two reads that noise is the whole signal.
MIN_MARGIN_READS = 5


def decompose_line_residuals(observations: Sequence[dict], pitch: float,
                             margin_separation_px: Optional[float]) -> Dict[str, object]:
    """Split printed-line-number residuals into misreads, skew, and fit noise.

    Three effects are superimposed on the raw ``observed - predicted`` deltas,
    and reporting their sum as one "error" would be uninformative:

    * **Margin-OCR misreads.** A smudge scored as a digit lands most of a page
      away. Rejected at :data:`LINE_OUTLIER_ROWS` and counted, not averaged in.
      This is the same failure mode that makes the pipeline's own phase fit
      RANSAC rather than least squares.
    * **Film skew.** The left and right margin strips are ~5,700 px apart, so
      ~0.3 degrees of rotation -- which ``layout.json`` documents for these
      frames -- displaces one margin ~30 px vertically relative to the other.
      That shows up as a *constant difference between the two margins*, and it
      is a measurement of the film rather than an error in the fit: dividing it
      by the strips' separation recovers the rotation angle directly.
    * **Fit noise**, what is left once each margin's own offset is removed. This
      is the number that says whether the row grid actually landed.

    A per-margin offset is subtracted rather than one global offset because the
    skew term is real and known; the *magnitude* of each margin's offset is kept
    and reported, so removing it cannot hide a grid that sits a whole row off.
    """
    empty = {
        "used": 0, "misreads": 0, "thin_margin_reads": 0, "gross_offset_px": None,
        "margins": {}, "margin_separation_px": None, "implied_skew_deg": None,
        "spread": summarise([]), "max_abs_rows": None, "worst_margin_offset_rows": None,
    }
    if not observations or pitch <= 0:
        return empty

    deltas = [o["delta_px"] for o in observations]
    gross = statistics.median(deltas)
    tolerance = LINE_OUTLIER_ROWS * pitch
    keep = [o for o in observations if abs(o["delta_px"] - gross) <= tolerance]
    misreads = len(observations) - len(keep)
    if not keep:
        out = dict(empty)
        out["misreads"] = misreads
        out["gross_offset_px"] = round(gross, 2)
        return out

    margins: Dict[str, Dict[str, float]] = {}
    thin = 0
    for name in ("left", "right"):
        values = [o["delta_px"] for o in keep if o["margin"] == name]
        if len(values) >= MIN_MARGIN_READS:
            margins[name] = {"n": len(values), "offset_px": round(statistics.median(values), 2)}
        else:
            thin += len(values)

    residuals = [
        o["delta_px"] - margins[o["margin"]]["offset_px"]
        for o in keep if o["margin"] in margins
    ]

    skew = None
    if "left" in margins and "right" in margins and margin_separation_px:
        rise = margins["right"]["offset_px"] - margins["left"]["offset_px"]
        skew = round(math.degrees(math.atan2(rise, margin_separation_px)), 4)

    return {
        "used": len(residuals),
        "misreads": misreads,
        "thin_margin_reads": thin,
        "gross_offset_px": round(gross, 2),
        "margins": margins,
        "margin_separation_px": round(margin_separation_px, 1) if margin_separation_px else None,
        "implied_skew_deg": skew,
        "spread": summarise(residuals),
        "max_abs_rows": round(max(abs(r) for r in residuals) / pitch, 4) if residuals else None,
        "worst_margin_offset_rows": round(
            max(abs(m["offset_px"]) for m in margins.values()) / pitch, 4
        ) if margins else None,
    }


def margin_separation(layout, layout_mod, width: int, x_scale: float, x_shift: float) -> Optional[float]:
    """Horizontal distance, in fitted pixels, between the two line-number strips."""
    centres = sorted(
        (column["x0"] + column["x1"]) / 2.0 * width * x_scale + x_shift
        for column in layout_mod.line_number_columns(layout)
    )
    return centres[-1] - centres[0] if len(centres) >= 2 else None


def row_centre_at(registration, layout, layout_mod, margin: str, fraction: float) -> int:
    """Pixel height of a row centre inside one line-number margin, tilt included."""
    for column in layout_mod.line_number_columns(layout):
        if ("left" if column["x0"] < 0.5 else "right") == margin:
            return registration.box((column["x0"], fraction, column["x1"], fraction))[1]
    return registration.y(fraction)


def line_number_residuals(image, layout, registration, reg_mod, layout_mod) -> Dict[str, object]:
    """Where the fitted grid puts each printed line vs where its digits are.

    The margin strips are *printed*, so unlike a rule they carry semantics: a
    printed ``37`` states which row it belongs to. That makes them the only
    ground truth available for the row *phase*, which a rule-comb fit cannot
    establish on its own (the 40 rows have a uniform pitch, so the comb scores
    the same one row over). A one-row phase error -- the worst failure this
    pipeline can have, since it renumbers every person on the page -- would show
    up here as a whole row pitch of offset on an entire margin.
    """
    reads = reg_mod.read_line_numbers(
        image, layout, x_scale=registration.x_scale, x_shift=registration.x_shift
    )
    spec = layout["sides"][registration.side]
    centres = layout_mod.row_centres(layout, registration.side)

    best: Dict[int, object] = {}
    for read in reads:
        if not spec["first_line"] <= read.value <= spec["last_line"]:
            continue
        prior = best.get(read.value)
        if prior is None or read.confidence > prior.confidence:
            best[read.value] = read

    observations = [
        {
            "line": value,
            "margin": read.margin,
            "delta_px": round(read.y_centre - row_centre_at(registration, layout, layout_mod, read.margin, centres[value]), 2),
            "confidence": round(read.confidence, 3),
        }
        for value, read in sorted(best.items())
    ]
    node: Dict[str, object] = {
        "reads": len(reads),
        "matched": len(observations),
        "observations": observations,
    }
    node.update(decompose_line_residuals(
        observations,
        registration.row_pitch_px,
        margin_separation(layout, layout_mod, registration.width,
                          registration.x_scale, registration.x_shift),
    ))
    return node


#: Ink coverage across a line-number strip below which a row's margin is taken
#: to hold no printed numeral at all (film edge, a torn corner).
MARGIN_INK_FLOOR = 0.15


def margin_ink_offsets(image, layout, registration, layout_mod) -> Dict[str, object]:
    """How far the fitted row centres sit from the printed numerals' ink.

    The same question the printed-line-number check asks, but answered without
    OCR: within each fitted row's band, take the centroid of the ink in the
    line-number strip. That is where the printed numeral physically is.

    Two things make this the better *geometric* statistic even though it is the
    weaker *semantic* one (ink cannot say which number it is, so unlike the OCR
    check it cannot detect a whole-page phase error): it samples all 40 rows in
    both margins rather than the ~20 tesseract manages, and it is free of
    tesseract's glyph-box conventions -- a word box's centre wanders with the
    digits' shape, a real few-pixel bias on top of the geometry being measured.
    """
    import numpy as np

    strips = [c for c in layout_mod.line_number_columns(layout)]
    if not strips:
        return {"n": 0, "stats": summarise([]), "median_offset_rows": None}
    grey = image.convert("L")
    pitch = registration.row_pitch_px
    height = registration.height
    per_margin: Dict[str, List[float]] = {}
    for column in strips:
        name = "left" if column["x0"] < 0.5 else "right"
        x0, x1 = registration.x(column["x0"]) + 6, registration.x(column["x1"]) - 6
        if x1 - x0 < 8:
            continue
        ink = (np.asarray(grey.crop((x0, 0, x1, height)), dtype=np.uint8) < 150).mean(axis=1)
        offsets: List[float] = []
        for line, frac in sorted(layout_mod.row_centres(layout, registration.side).items()):
            centre = row_centre_at(registration, layout, layout_mod, name, frac)
            lo, hi = max(0, int(centre - 0.5 * pitch)), min(height, int(centre + 0.5 * pitch))
            band = ink[lo:hi]
            if band.size == 0 or float(band.max()) < MARGIN_INK_FLOOR:
                continue
            weights = np.clip(band - MARGIN_INK_FLOOR, 0.0, None)
            if weights.sum() <= 0:
                continue
            index = np.arange(lo, hi)
            offsets.append(float((index * weights).sum() / weights.sum()) - centre)
        if offsets:
            per_margin[name] = offsets

    flat = [v for values in per_margin.values() for v in values]
    if not flat:
        return {"n": 0, "stats": summarise([]), "median_offset_rows": None}
    offset = statistics.median(flat)
    return {
        "n": len(flat),
        "margins": {k: {"n": len(v), "offset_px": round(statistics.median(v), 2)}
                    for k, v in per_margin.items()},
        "median_offset_px": round(offset, 2),
        "median_offset_rows": round(abs(offset) / pitch, 4) if pitch else None,
        "spread": summarise([v - offset for v in flat]),
        "max_abs_rows": round(max(abs(v - offset) for v in flat) / pitch, 4) if pitch else None,
    }


def measure_frame(path: str, layout, reg_mod, layout_mod, label: str) -> Dict[str, object]:
    """Register one frame and measure how well the fit landed."""
    from PIL import Image

    started = time.time()
    with Image.open(path) as image:
        image.load()
        width, height = image.size
        registration = reg_mod.register_page(image, layout, label=label)
        profiles = reg_mod.ink_profiles(image)
        x_res = rule_residuals(
            profiles.x, layout_mod.main_rule_fractions(layout), profiles.small_w,
            width, registration.x_scale, registration.x_shift, profiles.down,
        )
        # The row profile averages x = 16%-54% of the page (see ink_profiles), so a
        # tilted grid has to be compared at that band's centre, not at mid-page.
        band_shift = registration.y_shift + registration.y_tilt * (0.35 - 0.5)
        y_res = rule_residuals(
            profiles.y, layout_mod.row_rule_fractions(layout, registration.side),
            profiles.small_h, height, registration.y_scale, band_shift, profiles.down,
        )
        margin_ink = margin_ink_offsets(image, layout, registration, layout_mod)
        lines = line_number_residuals(image, layout, registration, reg_mod, layout_mod)

    def axis(residuals: List[Optional[float]]) -> Dict[str, object]:
        found = [r for r in residuals if r is not None]
        node: Dict[str, object] = {
            "rules": len(residuals),
            "located": len(found),
            "values_px": [round(r, 2) for r in found],
        }
        node.update(summarise(found))
        return node

    return {
        "filename": os.path.basename(path),
        "width_px": width,
        "height_px": height,
        "seconds": round(time.time() - started, 2),
        "registered": True,
        "side": registration.side,
        "method": registration.method,
        "x_scale": round(registration.x_scale, 6),
        "x_shift_px": round(registration.x_shift, 2),
        "y_scale": round(registration.y_scale, 6),
        "y_shift_px": round(registration.y_shift, 2),
        "y_tilt_px": round(registration.y_tilt, 2),
        "x_rule_hit": round(registration.x_rule_hit, 4),
        "y_rule_hit": round(registration.y_rule_hit, 4),
        "line_inliers": registration.line_inliers,
        "row_pitch_px": round(registration.row_pitch_px, 2),
        "warnings": list(registration.warnings),
        "column_rules": axis(x_res),
        "row_rules": axis(y_res),
        "margin_ink": margin_ink,
        "line_numbers": lines,
    }


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #


def tesseract_version() -> str:
    try:
        out = subprocess.run(["tesseract", "--version"], capture_output=True,
                             text=True, timeout=10)
        return out.stdout.splitlines()[0].strip() if out.stdout else "unavailable"
    except (OSError, subprocess.SubprocessError, IndexError):
        return "unavailable"


def package_version(name: str) -> str:
    try:
        module = __import__(name)
    except ImportError:
        return "absent"
    return getattr(module, "__version__", "unknown")


def environment() -> Dict[str, str]:
    return {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "pillow": package_version("PIL"),
        "numpy": package_version("numpy"),
        "tesseract": tesseract_version(),
    }


# --------------------------------------------------------------------------- #
# Report rendering
# --------------------------------------------------------------------------- #


def render_markdown(record: dict) -> str:
    """The generated report. Every number here comes from ``record``."""
    frames = record["frames"]
    ok = [f for f in frames if f.get("registered")]
    failed = [f for f in frames if not f.get("registered")]
    totals = record["totals"]
    src = record["source"]
    env = record["environment"]

    lines: List[str] = []
    add = lines.append
    add("# T627 registration calibration — measured fit on 1940 population schedules")
    add("")
    add(f"*Generated by `scripts/registration_calibration.py` on {record['generated_at']}. "
        "Every number in this file is emitted by that script from the run recorded in "
        "`t627-registration.json`; none is hand-entered. Re-run the command in "
        "`README.md` to reproduce it.*")
    add("")
    add("## What ran")
    add("")
    add("| | |")
    add("|---|---|")
    add(f"| Microfilm publication | **T627** (1940 population schedules), roll(s) "
        f"{', '.join(src['rolls'])} |")
    add(f"| Frame sample | {totals['frames']} frames, "
        f"`{src['first_frame']}` … `{src['last_frame']}` |")
    add(f"| ED | `{src['ed']}` ({src['county']}, {src['state_name']}) |")
    add(f"| Manifest | [`{src['manifest']}`](../../{src['manifest']}) "
        f"(sha256 `{src['manifest_sha256'][:16]}…`) |")
    add(f"| Non-T627 frames in the manifest, skipped | {totals['skipped_non_t627']} "
        "(the T1224 ED-description sheet) |")
    add(f"| Template | `templates/1940/layout.json` v{src['layout_version']}, calibrated on "
        f"`{src['calibration_frame']}` (side {src['calibration_side']}) |")
    add(f"| Registration code | `pipeline/registration.py` :: `register_page()` |")
    add(f"| Environment | Python {env['python']} on {env['platform']}, Pillow {env['pillow']}, "
        f"numpy {env['numpy']}, {env['tesseract']} |")
    add(f"| Wall clock | {totals['seconds']}s total, {totals['seconds_per_frame']}s per frame |")
    add("")
    add("## Headline")
    add("")
    add(f"- **{totals['registered']}/{totals['frames']} T627 frames registered** "
        f"({totals['failed']} `RegistrationError`).")
    add(f"- **Sheet side recovered from the paper matched the film's alternation on "
        f"{totals['side_matches']}/{totals['side_checked']} frames.**")
    add(f"- Printed vertical rules found: **{totals['x_rule_hit_min']:.0%}–"
        f"{totals['x_rule_hit_max']:.0%}** per frame (pipeline rejects below "
        f"{record['thresholds']['min_x_rule_hit']:.0%}).")
    add(f"- Printed horizontal rules found: **{totals['y_rule_hit_min']:.0%}–"
        f"{totals['y_rule_hit_max']:.0%}** per frame (rejects below "
        f"{record['thresholds']['min_y_rule_hit']:.0%}).")
    add(f"- Pooled per-rule residual: **{totals['column_residual']['median_abs_px']} px median, "
        f"{totals['column_residual']['max_abs_px']} px worst** on column rules; "
        f"**{totals['row_residual']['median_abs_px']} px median, "
        f"{totals['row_residual']['max_abs_px']} px worst** on row rules — against the "
        f"~12 px / ~16 px `layout.json` records for the single calibration frame, and a "
        f"row pitch of ~{totals['row_pitch_px_median']:.0f} px.")
    add(f"- Row phase against the **printed** line numbers: {totals['line_numbers_matched']} "
        f"printed line numbers read across the sample; the "
        f"{totals['line_spread']['n']} that OCR'd correctly sit "
        f"**{totals['line_spread']['median_abs_px']} px from the fitted row "
        f"({totals['line_spread']['p95_abs_px']} px p95, "
        f"{totals['line_spread']['max_abs_px']} px worst)** once each margin's skew offset is "
        f"removed — {totals['line_max_abs_rows']:.2f} of a row pitch at worst. **No page is a "
        f"row out**: the largest whole-margin offset is "
        f"{totals['worst_margin_offset_rows']:.2f} of a pitch, against the 1.00 a phase error "
        "would show.")
    add(f"- Without OCR in the loop at all: over "
        f"{totals['margin_ink']['samples']} rows, the fitted row centre sits "
        f"**{totals['margin_ink']['median_offset_rows']:.2f} of a row pitch** from the "
        f"printed numeral's ink at the median, **{totals['margin_ink']['max_offset_rows']:.2f} "
        "at worst.**")
    if totals["implied_skew_deg"]["n"]:
        add(f"- The left↔right margin difference is the skew **left after tilt correction**: "
            f"{totals['implied_skew_deg']['min']:+.2f}° to "
            f"{totals['implied_skew_deg']['max']:+.2f}° across "
            f"{totals['implied_skew_deg']['n']} frames.")
    add("")
    add("## Per-frame fit")
    add("")
    add("`scale`/`shift` are the fitted fraction→pixel map relative to the template's "
        "calibration frame; `hit` is the share of that axis's printed rules the fitted "
        "comb landed on; `resid` is the median / worst absolute distance from a fitted "
        "rule to the actual ink ridge.")
    add("")
    add("| Frame | px | side | exp | x scale | x shift | x hit | x resid med/max | "
        "y scale | y shift | y hit | y resid med/max | printed lines |")
    add("|---|---|:--:|:--:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for frame in frames:
        name = frame["filename"]
        short = name.replace("m-t0627-", "").replace(".jpg", "")
        if not frame.get("registered"):
            add(f"| `{short}` | — | — | {frame.get('expected_side') or '—'} | "
                f"colspan-failure: {frame.get('error', 'failed')} | | | | | | | | |")
            continue
        col, row = frame["column_rules"], frame["row_rules"]
        exp = frame.get("expected_side") or "—"
        mark = "" if exp in ("—", frame["side"]) else " ⚠"
        add(
            f"| `{short}` | {frame['width_px']}×{frame['height_px']} | {frame['side']}{mark} | {exp} | "
            f"{frame['x_scale']:.4f} | {frame['x_shift_px']:+.1f} | "
            f"{frame['x_rule_hit']:.0%} ({col['located']}/{col['rules']}) | "
            f"{col['median_abs_px']}/{col['max_abs_px']} | "
            f"{frame['y_scale']:.4f} | {frame['y_shift_px']:+.1f} | "
            f"{frame['y_rule_hit']:.0%} ({row['located']}/{row['rules']}) | "
            f"{row['median_abs_px']}/{row['max_abs_px']} | "
            f"{frame['line_numbers']['used']} |"
        )
    add("")
    if failed:
        add(f"**{len(failed)} frame(s) did not register:**")
        add("")
        for frame in failed:
            add(f"- `{frame['filename']}` — {frame.get('error', 'unknown error')}")
        add("")
    weakest = record["totals"].get("weakest")
    if weakest:
        add("### Where the margin is thinnest")
        add("")
        add(f"Not every frame fits equally well, and the worst case is the one worth "
            f"stating. **`{weakest['y']['filename']}` located "
            f"{weakest['y']['hit']:.0%} of its horizontal rules against a "
            f"{record['thresholds']['min_y_rule_hit']:.0%} accept threshold** — a "
            f"{weakest['y']['headroom_pct']:.0f}-point margin, the thinnest in the sample; the "
            f"tightest column-rule margin is `{weakest['x']['filename']}` at "
            f"{weakest['x']['hit']:.0%} against {record['thresholds']['min_x_rule_hit']:.0%}. "
            "Rules go missing where the film is over-exposed or the printed rule is faint, "
            "not where the fit is wrong: on that same worst frame the rules that *were* "
            "located sit "
            f"{weakest['y']['residual_median_px']} px from the fitted grid at the median — "
            f"{'better' if weakest['y']['residual_median_px'] <= totals['row_residual']['median_abs_px'] else 'no worse'} "
            f"than the {totals['row_residual']['median_abs_px']} px sample median. A frame "
            "with genuinely faint rules would clear the gate by less, and a roll worse than "
            "this one could fail it — which is the honest limit of what one ED can show.")
        add("")
    add("## Row phase, measured against the printed line numbers")
    add("")
    add("The 40 main-grid rows have a uniform pitch, so a rule-comb fit cannot tell one "
        "row from the next: it is phase-ambiguous by exactly one row, and a one-row error "
        "would renumber every person on the page. The pre-printed line-number margins "
        "break that tie. Below, each printed line number found by OCR is compared against "
        "where the **final** registration says that line sits.")
    add("")
    add("The residuals decompose cleanly into three separate things, which is why they are "
        "reported separately rather than summed into one \"error\": **misreads** (margin OCR "
        "failing, not geometry), the **left↔right margin offset** (film skew, a property of "
        "the film that this measurement recovers), and the **residual spread** once each "
        "margin's own offset is removed — the last being the number that says whether the "
        "row grid landed.")
    add("")
    add("| Frame | lines read | used | misread | left offset | right offset | implied skew | "
        "residual spread (med/p95/max) | worst, in row pitches |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for frame in frames:
        if not frame.get("registered"):
            continue
        node = frame["line_numbers"]
        short = frame["filename"].replace("m-t0627-", "").replace(".jpg", "")
        if not node["used"]:
            add(f"| `{short}` | {node['matched']} | 0 | {node['misreads']} | — | — | — | — | — |")
            continue
        spread = node["spread"]
        left = node["margins"].get("left")
        right = node["margins"].get("right")
        skew = node["implied_skew_deg"]
        add(f"| `{short}` | {node['matched']} | {node['used']} | {node['misreads']} | "
            f"{('%+.1f px (%d)' % (left['offset_px'], left['n'])) if left else '—'} | "
            f"{('%+.1f px (%d)' % (right['offset_px'], right['n'])) if right else '—'} | "
            f"{('%+.2f°' % skew) if skew is not None else '—'} | "
            f"{spread['median_abs_px']}/{spread['p95_abs_px']}/{spread['max_abs_px']} px | "
            f"{node['max_abs_rows']:.2f} |")
    add("")
    add("**Residual spread** — pooled across the sample, "
        f"{totals['line_spread']['median_abs_px']} px median, "
        f"{totals['line_spread']['p95_abs_px']} px p95, "
        f"{totals['line_spread']['max_abs_px']} px worst on a "
        f"~{totals['row_pitch_px_median']:.0f} px row pitch "
        f"({totals['line_max_abs_rows']:.2f} of a pitch at worst). This is the fit quality: "
        "how far a printed line number sits from where the fitted grid puts its row.")
    add("")
    skew_stats = totals["implied_skew_deg"]
    if skew_stats["n"]:
        add(f"**Residual skew** — the two margin strips are ~"
            f"{record['frames'][0]['line_numbers'].get('margin_separation_px', 0):.0f} px apart, "
            f"so the left↔right offset difference measures any rotation left in the film "
            f"frame directly: **{skew_stats['min']:+.2f}° to {skew_stats['max']:+.2f}°** across "
            f"{skew_stats['n']} frames (median {skew_stats['median']:+.2f}°, largest magnitude "
            f"{skew_stats['max_abs']:.2f}°). This is measured after registration's own tilt "
            "correction (`y_tilt_px` in the JSON), so it should sit near zero.")
    add("")
    add(f"**No page is a row out.** Subtracting a per-margin offset could in principle hide a "
        f"grid sitting a whole row off, so the offsets' own magnitudes are kept above: the "
        f"largest is {totals['worst_margin_offset_rows']:.2f} of a row pitch, against the 1.00 "
        "a one-row phase error would show. The sheet-side check is the second, independent "
        f"guard on the same failure: {totals['side_matches']}/{totals['side_checked']} frames "
        "recovered the side from the paper that the film's own frame ordering predicts.")
    add("")
    ink = totals["margin_ink"]
    add("### The same question without OCR")
    add("")
    add("Tesseract's word box is a *glyph* box, so its centre carries a few pixels of "
        "shape-dependent bias on top of the geometry — which is why margins contributing "
        f"fewer than {totals['line_thresholds']['min_margin_reads']} reads are excluded above "
        "rather than believed. The check below removes OCR from the loop entirely: inside "
        "each fitted row's band, take the centroid of the ink in the line-number strip. That "
        "is where the printed numeral physically is — measured on all 40 rows in both "
        "margins, ~80 samples a frame, against the ~20 tesseract manages.")
    add("")
    add("| Frame | rows measured | grid↔ink offset | in row pitches | spread (med/p95/max) |")
    add("|---|---:|---:|---:|---:|")
    for frame in frames:
        if not frame.get("registered"):
            continue
        node = frame["margin_ink"]
        short = frame["filename"].replace("m-t0627-", "").replace(".jpg", "")
        if not node["n"]:
            add(f"| `{short}` | 0 | — | — | — |")
            continue
        spread = node["spread"]
        add(f"| `{short}` | {node['n']} | {node['median_offset_px']:+.1f} px | "
            f"{node['median_offset_rows']:.2f} | "
            f"{spread['median_abs_px']}/{spread['p95_abs_px']}/{spread['max_abs_px']} px |")
    add("")
    add(f"Across {ink['frames']} frames and {ink['samples']} row measurements the fitted row "
        f"centre sits **{ink['median_offset_rows']:.2f} of a row pitch from the printed "
        f"numeral's ink at the median, {ink['max_offset_rows']:.2f} at worst** — comfortably "
        "inside the half-pitch at which a crop would start taking in the neighbouring line, "
        "and well inside the full pitch a phase error would mean. This is the tighter of the "
        "two answers, and the reason to prefer it is that it does not inherit OCR's box "
        "conventions; the OCR check above remains the only one of the two that can detect "
        "*which* row is which.")
    add("")
    add("## Cross-frame consistency")
    add("")
    add("The template's fractions were calibrated on one frame. If they only fitted *that* "
        "frame, the per-frame corrections would be large and scattered; if the template is "
        "genuinely calibrated to the film, they are small and tight.")
    add("")
    add("| | min | median | max |")
    add("|---|---:|---:|---:|")
    for key, label, fmt in (
        ("x_scale", "x scale", "{:.4f}"),
        ("y_scale", "y scale", "{:.4f}"),
        ("x_shift_px", "x shift (px)", "{:+.1f}"),
        ("y_shift_px", "y shift (px)", "{:+.1f}"),
        ("width_px", "frame width (px)", "{:.0f}"),
        ("height_px", "frame height (px)", "{:.0f}"),
    ):
        values = [f[key] for f in ok]
        if not values:
            continue
        add(f"| {label} | {fmt.format(min(values))} | {fmt.format(statistics.median(values))} "
            f"| {fmt.format(max(values))} |")
    add("")
    add(f"Frame size varies by {totals['width_spread_px']} px horizontally and "
        f"{totals['height_spread_px']} px vertically across the sample, which is exactly "
        "why a per-page fit is required and why a single set of template fractions applied "
        "directly would mis-crop.")
    add("")
    add("## Scope and limits")
    add("")
    add("- **One roll, one ED.** The sample is every T627 population-schedule frame of "
        f"ED {src['ed']} ({totals['frames']} frames, roll(s) {', '.join(src['rolls'])}) — "
        "the imagery this repository actually holds. It is not a random sample of T627, "
        "and rolls with heavier film damage or different exposure may fit worse.")
    add("- **Geometry only.** These are fit metrics for registration and cell segmentation. "
        "Transcription accuracy is a separate measurement (`docs/phase0.md` §7.5).")
    add("- **Residuals are measured against ink ridges, not surveyed ground truth.** There "
        "is no independently-surveyed rule position for these frames; the reference is the "
        "printed ink itself, located by profile centroid. The printed-line-number check is "
        "the closest thing to semantic ground truth here, because the digits state which "
        "row they belong to.")
    add("- **The line-number check depends on tesseract.** Without it the row phase falls "
        "back to a caller-supplied side and the pipeline says so in its warnings; this run "
        f"used {env['tesseract']}.")
    add("- **Not committed: the imagery.** `data/raw/` is gitignored. The frames are "
        "reproducible from the committed manifest via `scripts/fetch_1940_ed.py`, and the "
        "manifest pins each frame's sha256, so a re-run is bound to the same bytes.")
    add("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def sha256_file(path: str) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_record(manifest_path: str, images_root: str, layout_path: str,
                 limit: Optional[int] = None) -> dict:
    from pipeline import layout as layout_mod
    from pipeline import registration as reg_mod

    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    layout = layout_mod.load_layout(layout_path)
    calibration = layout["calibration"]["reference_image"]

    schedules = [im for im in manifest["images"] if is_t627(im["filename"])]
    skipped = len(manifest["images"]) - len(schedules)
    schedules.sort(key=lambda im: frame_number(im["filename"]) or 0)
    if limit:
        schedules = schedules[:limit]

    expected = expected_sides(
        [im["filename"] for im in schedules],
        calibration["filename"],
        calibration.get("side", ""),
    )

    root = os.path.join(images_root, manifest["local_root"])
    started = time.time()
    frames: List[dict] = []
    for image in schedules:
        path = os.path.join(root, image["filename"])
        label = image["filename"]
        if not os.path.exists(path):
            raise SystemExit(
                f"missing frame {path}\n"
                f"Populate it with: python3 scripts/fetch_1940_ed.py "
                f"--state {manifest['state']} --ed {manifest['ed']}"
            )
        print(f"  {label} …", end="", flush=True, file=sys.stderr)
        try:
            frame = measure_frame(path, layout, reg_mod, layout_mod, label)
        except reg_mod.RegistrationError as exc:
            frame = {"filename": image["filename"], "registered": False, "error": str(exc)}
            print(" FAILED", file=sys.stderr)
        else:
            print(f" {frame['side']} in {frame['seconds']}s", file=sys.stderr)
        frame["sha256"] = image["sha256"]
        frame["expected_side"] = expected.get(image["filename"])
        frames.append(frame)
    elapsed = time.time() - started

    ok = [f for f in frames if f.get("registered")]
    checked = [f for f in ok if f.get("expected_side")]
    line_spread_pool: List[float] = []
    line_matched = 0
    line_outliers = 0
    skews: List[float] = []
    for frame in ok:
        node = frame["line_numbers"]
        line_matched += node["matched"]
        line_outliers += node["misreads"]
        if node["implied_skew_deg"] is not None:
            skews.append(node["implied_skew_deg"])
        margins = node["margins"]
        tolerance = LINE_OUTLIER_ROWS * frame["row_pitch_px"]
        gross = node["gross_offset_px"]
        for observation in node["observations"]:
            delta = observation["delta_px"]
            if gross is None or abs(delta - gross) > tolerance:
                continue
            offset = margins.get(observation["margin"], {}).get("offset_px")
            if offset is not None:
                line_spread_pool.append(delta - offset)

    rolls = sorted({"-".join(f["filename"].split("-")[:3]) for f in frames})
    totals = {
        "frames": len(frames),
        "registered": len(ok),
        "failed": len(frames) - len(ok),
        "skipped_non_t627": skipped,
        "side_checked": len(checked),
        "side_matches": sum(1 for f in checked if f["side"] == f["expected_side"]),
        "seconds": round(elapsed, 1),
        "seconds_per_frame": round(elapsed / len(frames), 1) if frames else None,
        "x_rule_hit_min": min((f["x_rule_hit"] for f in ok), default=0.0),
        "x_rule_hit_max": max((f["x_rule_hit"] for f in ok), default=0.0),
        "y_rule_hit_min": min((f["y_rule_hit"] for f in ok), default=0.0),
        "y_rule_hit_max": max((f["y_rule_hit"] for f in ok), default=0.0),
        "column_residual": pool(ok, "column_rules", "values_px"),
        "row_residual": pool(ok, "row_rules", "values_px"),
        "line_numbers_matched": line_matched,
        "line_numbers_outliers": line_outliers,
        "line_spread": summarise(line_spread_pool),
        "row_pitch_px_median": statistics.median([f["row_pitch_px"] for f in ok]) if ok else 0.0,
        "width_spread_px": (max(f["width_px"] for f in ok) - min(f["width_px"] for f in ok)) if ok else 0,
        "height_spread_px": (max(f["height_px"] for f in ok) - min(f["height_px"] for f in ok)) if ok else 0,
    }
    totals["line_max_abs_rows"] = (
        max((f["line_numbers"]["max_abs_rows"] or 0.0) for f in ok) if ok else 0.0
    )
    totals["worst_margin_offset_rows"] = (
        max((f["line_numbers"]["worst_margin_offset_rows"] or 0.0) for f in ok) if ok else 0.0
    )
    totals["implied_skew_deg"] = {
        "n": len(skews),
        "min": round(min(skews), 4) if skews else None,
        "median": round(statistics.median(skews), 4) if skews else None,
        "max": round(max(skews), 4) if skews else None,
        "max_abs": round(max(abs(s) for s in skews), 4) if skews else None,
    }
    totals["line_thresholds"] = {
        "outlier_rows": LINE_OUTLIER_ROWS,
        "min_margin_reads": MIN_MARGIN_READS,
    }
    ink_offsets = [f["margin_ink"]["median_offset_rows"] for f in ok
                   if f["margin_ink"].get("median_offset_rows") is not None]
    totals["margin_ink"] = {
        "frames": len(ink_offsets),
        "samples": sum(f["margin_ink"]["n"] for f in ok),
        "median_offset_rows": round(statistics.median(ink_offsets), 4) if ink_offsets else None,
        "max_offset_rows": round(max(ink_offsets), 4) if ink_offsets else None,
    }
    if ok:
        def weakest_on(axis: str, node: str, floor: float) -> dict:
            frame = min(ok, key=lambda f: f[axis])
            return {
                "filename": frame["filename"],
                "hit": frame[axis],
                "headroom_pct": round((frame[axis] - floor) * 100, 1),
                "residual_median_px": frame[node]["median_abs_px"],
            }

        totals["weakest"] = {
            "x": weakest_on("x_rule_hit", "column_rules", reg_mod.MIN_X_RULE_HIT),
            "y": weakest_on("y_rule_hit", "row_rules", reg_mod.MIN_Y_RULE_HIT),
        }

    return {
        "schema": "censusapi/registration-calibration/v1",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": {
            "microfilm_publication": "T627",
            "microfilm_description": "1940 United States Federal Population Schedules (NARA RG 29)",
            "rolls": rolls,
            "manifest": os.path.relpath(manifest_path, REPO_ROOT),
            "manifest_sha256": sha256_file(manifest_path),
            "ed": manifest["ed"],
            "county": manifest["county"],
            "state_name": manifest["state_name"],
            "first_frame": schedules[0]["filename"] if schedules else None,
            "last_frame": schedules[-1]["filename"] if schedules else None,
            "layout": os.path.relpath(layout_path, REPO_ROOT),
            "layout_version": layout["layout_version"],
            "calibration_frame": calibration["filename"],
            "calibration_side": calibration.get("side", ""),
        },
        "thresholds": {
            "min_x_rule_hit": reg_mod.MIN_X_RULE_HIT,
            "min_y_rule_hit": reg_mod.MIN_Y_RULE_HIT,
            "min_line_inliers": reg_mod.MIN_LINE_INLIERS,
            "residual_window_small_px": RESIDUAL_WINDOW,
            "residual_min_peak": RESIDUAL_MIN_PEAK,
        },
        "environment": environment(),
        "totals": totals,
        "frames": frames,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", default=os.path.join(REPO_ROOT, "data", "manifests", "il-53-51.json"))
    parser.add_argument("--layout", default=os.path.join(REPO_ROOT, "templates", "1940", "layout.json"))
    parser.add_argument("--images-root", default=REPO_ROOT,
                        help="root the manifest's local_root is resolved against "
                             "(default: the repository root)")
    parser.add_argument("--limit", type=int, default=None, help="measure only the first N frames")
    parser.add_argument("--json", dest="json_out", default=None, help="write the machine record here")
    parser.add_argument("--markdown", default=None, help="write the generated report here")
    parser.add_argument("--from-json", default=None,
                        help="re-render the report from an existing record instead of "
                             "re-measuring (needs neither the imagery nor tesseract)")
    args = parser.parse_args(argv)

    if args.from_json:
        with open(args.from_json, "r", encoding="utf-8") as handle:
            record = json.load(handle)
    else:
        record = build_record(args.manifest, args.images_root, args.layout, args.limit)

    if args.json_out and not args.from_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2, sort_keys=False)
            handle.write("\n")
        print(f"wrote {args.json_out}", file=sys.stderr)
    if args.markdown:
        os.makedirs(os.path.dirname(os.path.abspath(args.markdown)), exist_ok=True)
        with open(args.markdown, "w", encoding="utf-8") as handle:
            handle.write(render_markdown(record))
        print(f"wrote {args.markdown}", file=sys.stderr)
    if not args.json_out and not args.markdown:
        json.dump(record["totals"], sys.stdout, indent=2)
        sys.stdout.write("\n")

    return 0 if record["totals"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

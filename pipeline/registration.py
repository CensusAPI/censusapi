"""Production per-page registration for 1940 schedule frames.

Why this module exists
---------------------
``templates/1940/layout.json`` calibrates its fractional bounds on **one** frame
(``m-t0627-00837-01077.jpg``). Sibling frames of the same roll differ in pixel
size (7144-7208 x 5356-5468 px measured across ED 53-51) and in where the paper
sits inside the film frame, so applying the template fractions directly
mis-crops most pages. ``scripts/overlay_template.py`` says as much in
``build_transform()``: its ``--register`` flag is a *best-effort diagnostic*, and
"a real per-image registration/deskew step belongs in the OCR pipeline, not in a
visualisation tool". This is that step.

Measured against the 18 ED 53-51 schedule frames, the diagnostic anchor finder
in ``overlay_template.detect_anchors()`` outright fails or is rejected on 5 of
18 pages (it looks for the *outermost* rules and gets a film margin or a
bled-through rule instead), and it mislocates the bottom rule even on the
calibration frame. So this module fits the whole printed grid rather than four
extreme rules.

How it works
------------
1. **x axis -- rule-comb fit.** Every vertical rule of the main grid (43 unique
   fractional x) is a tooth of a comb. A 2-parameter (scale, shift) search
   maximises the ink coverage under the teeth. Using all 43 rules instead of the
   outer 2 makes the fit robust to any single rule being lost to film damage.

2. **Row phase -- printed line numbers.** The main grid's 40 rows have a uniform
   pitch, so a comb fit against rows alone is *phase-ambiguous by exactly one
   row*: sliding the comb a whole pitch scores about as well. A one-row error
   would silently renumber every person on the page, which is the worst failure
   this pipeline can have. So the phase is recovered *semantically* instead: the
   pre-printed line-number margin strips (1-40 on side A, 41-80 on side B) are
   OCR'd with a digits-only whitelist and a RANSAC line fit maps printed line
   number to pixel y. That also identifies **which side of the sheet this frame
   is** without trusting frame ordering.

3. **y axis -- constrained rule-comb refinement.** The line-number fit measures
   digit centres, which sit slightly below the row centres, so the phase from
   step 2 is refined against the horizontal rules -- but constrained to within
   half a row pitch of the semantic solution, which is what keeps the
   refinement from re-introducing the aliasing that step 2 removed.

Every page is registered before any cell is cropped, and a page whose grid
cannot be found fails with an actionable :class:`RegistrationError` rather than
silently mis-cropping.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace, field
from typing import Dict, List, Optional, Sequence, Tuple

from . import layout as layout_mod
from . import ocr as ocr_mod


class RegistrationError(RuntimeError):
    """Raised when a page's printed grid cannot be located.

    The message always names the page and what was actually measured, so an
    operator can decide between "re-fetch this image" and "this frame is not a
    population schedule".
    """


# --- tuning ---------------------------------------------------------------- #

#: 8-bit level below which a pixel counts as printed ink. Matches
#: ``overlay_template._INK``; a percentile-adaptive threshold was measured to be
#: *worse* on these frames (it discards the lighter printed rules).
INK_LEVEL = 150

#: Target width of the downsampled working image. Registration runs on a ~1800px
#: reduction of the 7100px scan: 40x less pixel work, and the reduction itself
#: acts as an anti-aliasing prefilter on the thin printed rules.
WORK_WIDTH = 1800

#: Plausible per-axis scale relative to the calibration frame. Anything outside
#: this is a mis-fit, not a differently-sized scan.
SCALE_RANGE = (0.94, 1.06)
#: Coarse/fine scale search steps.
SCALE_STEP = 0.002
SCALE_FINE_STEP = 0.0004
#: Shift search range, as a fraction of the axis length.
SHIFT_RANGE = 0.06

#: Minimum fraction of comb teeth that must land on ink for a fit to be trusted.
MIN_X_RULE_HIT = 0.60
MIN_Y_RULE_HIT = 0.50
#: Minimum number of agreeing printed line numbers for a semantic row phase.
MIN_LINE_INLIERS = 4
#: A line-number read is an inlier within this fraction of a row pitch.
LINE_INLIER_TOL = 0.35

#: Version of the fraction -> pixel geometry. It is part of the cell-cache key:
#: bump it whenever crops move, or reads of the old crops will be reused.
#: 2 = page tilt is fitted (1 assumed every printed row was exactly horizontal).
GEOMETRY_VERSION = 2

#: Vertical strips used to measure page tilt.
TILT_STRIPS = 40
#: Largest left-to-right row drift considered, as a fraction of the grid width.
MAX_TILT = 0.016
#: The best tilt must beat every clearly different tilt by this factor, or the
#: page is left untilted with a warning. ED 53-51 frames measure 1.5-4.3.
MIN_TILT_PEAK_RATIO = 1.3
#: Where a printed line number sits relative to its row's centre, in rows
#: (positive = below). Measured: 0.10-0.36 on correctly phased ED 53-51 frames.
LINE_NUMBER_OFFSET = 0.2


def _np():
    try:
        import numpy  # noqa: PLC0415 - optional dependency, imported lazily
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RegistrationError(
            "registration needs numpy: pip install -r pipeline/requirements.txt"
        ) from exc
    return numpy


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PageRegistration:
    """Fraction -> pixel map fitted to one specific page image.

    Same ``px = frac * size * scale + shift`` convention as
    ``overlay_template.Transform``, so a registration produced here can be
    handed to the overlay renderer for a visual check.
    """

    width: int
    height: int
    side: str
    x_scale: float
    x_shift: float
    y_scale: float
    y_shift: float
    x_rule_hit: float
    y_rule_hit: float
    line_inliers: int
    method: str
    warnings: Tuple[str, ...] = ()
    #: Pixels a printed row drops from the left to the right image edge. ``y()``
    #: is the row's height at mid-width; ``box()`` applies the tilt.
    y_tilt: float = 0.0

    def x(self, fraction: float) -> int:
        return int(round(fraction * self.width * self.x_scale + self.x_shift))

    def y(self, fraction: float) -> int:
        return int(round(fraction * self.height * self.y_scale + self.y_shift))

    def box(self, frac_box: Sequence[float]) -> Tuple[int, int, int, int]:
        x0, y0, x1, y1 = frac_box
        drop = int(round(self.y_tilt * ((x0 + x1) / 2 * self.width * self.x_scale
                                        + self.x_shift - self.width / 2) / self.width))
        return (self.x(x0), self.y(y0) + drop, self.x(x1), self.y(y1) + drop)

    def padded_box(
        self, frac_box: Sequence[float], pad_x: int = 0, pad_y: int = 0
    ) -> Tuple[int, int, int, int]:
        """Pixel box grown by a margin and clipped to the image.

        ``layout.json`` records a ~12px horizontal / ~16px vertical residual
        between a single rectilinear grid and the printed rules even on the
        calibration frame (microfilm skew plus mild non-linear film distortion),
        so cells are cropped with a margin *in addition to* registration rather
        than assuming a perfect fit.
        """
        x0, y0, x1, y1 = self.box(frac_box)
        return (
            max(0, min(self.width, x0 - pad_x)),
            max(0, min(self.height, y0 - pad_y)),
            max(0, min(self.width, x1 + pad_x)),
            max(0, min(self.height, y1 + pad_y)),
        )

    @property
    def row_pitch_px(self) -> float:
        return self.height * self.y_scale * 0.014222

    def describe(self) -> str:
        return (
            f"side {self.side} via {self.method}: "
            f"x scale {self.x_scale:.4f} shift {self.x_shift:+.1f}px (rule hit {self.x_rule_hit:.0%}), "
            f"y scale {self.y_scale:.4f} shift {self.y_shift:+.1f}px (rule hit {self.y_rule_hit:.0%}), "
            f"tilt {self.y_tilt:+.1f}px, "
            f"{self.line_inliers} printed line numbers agreed"
        )

    def as_provenance(self) -> Dict[str, object]:
        return {
            "registration_method": self.method,
            "registration_side": self.side,
            "registration_x_scale": round(self.x_scale, 6),
            "registration_x_shift": round(self.x_shift, 3),
            "registration_y_scale": round(self.y_scale, 6),
            "registration_y_shift": round(self.y_shift, 3),
            "registration_y_tilt": round(self.y_tilt, 3),
            "registration_geometry_version": GEOMETRY_VERSION,
            "registration_x_rule_hit": round(self.x_rule_hit, 4),
            "registration_y_rule_hit": round(self.y_rule_hit, 4),
            "registration_line_inliers": self.line_inliers,
            "registration_warnings": list(self.warnings),
        }


# --------------------------------------------------------------------------- #
# Ink profiles
# --------------------------------------------------------------------------- #


@dataclass
class _Profiles:
    x: object  # numpy array, per downsampled column
    y: object  # numpy array, per downsampled row
    small_w: int
    small_h: int
    down: int


def _dilate(mask, axis: int, k: int):
    """Widen the ink mask along one axis.

    Every microfilm frame carries ~0.3 degrees of skew, which smears a straight
    printed rule across several pixels of the opposite axis. Without this a
    drifting rule averages out to a low, unfittable coverage.
    """
    np = _np()
    out = mask.copy()
    for shift in range(1, k + 1):
        out |= np.roll(mask, shift, axis=axis)
        out |= np.roll(mask, -shift, axis=axis)
    return out


def fit_tilt(
    image, x0: float, x1: float, row_ys: Sequence[float]
) -> Optional[Tuple[float, float]]:
    """Measure how far printed rows drift from horizontal.

    Returns ``(tilt, offset)`` in pixels: the drop from ``x0`` to ``x1``, and how
    far the supplied row rules must move to meet the printed ones at the midpoint.
    ``None`` when no tilt stands out.

    The tilt is found without reference to ``row_ys``: each strip's thin-line
    profile is sheared by a trial tilt and the strips summed, and the sum is
    sharpest when the printed rules line up. Scoring trial tilts against the
    template grid instead is a trap -- a tilt of one whole row pitch lands on
    rules at both page edges and can outscore the true one.
    """
    np = _np()
    grey = np.asarray(image.convert("L"), dtype=np.float32)
    ys = np.asarray(sorted(row_ys), dtype=float)
    pitch = float(np.median(np.diff(ys)))
    reach = 7  # rules are thinner than this; most pen strokes are not horizontal
    line = np.zeros_like(grey)
    line[reach:-reach] = (
        np.minimum(grey[: -2 * reach], grey[2 * reach :]) - grey[reach:-reach]
    ).clip(0, 60)
    margin = int(round(pitch))
    top = max(0, int(ys[0]) - margin)
    bottom = min(grey.shape[0], int(ys[-1]) + margin)
    edges = np.linspace(max(0, x0), min(grey.shape[1], x1), TILT_STRIPS + 1).astype(int)
    if bottom - top < 3 * pitch or (np.diff(edges) < 1).any():
        return None
    strips = np.stack([line[top:bottom, a:b].mean(axis=1) for a, b in zip(edges, edges[1:])])
    strips -= np.stack([np.convolve(s, np.ones(31) / 31, "same") for s in strips])
    position = np.linspace(-0.5, 0.5, TILT_STRIPS)

    def aligned(tilt):
        return np.mean(
            [np.roll(s, -int(round(tilt * p))) for s, p in zip(strips, position)], axis=0
        )

    limit = int(MAX_TILT * (x1 - x0)) // 2 * 2
    tilts = np.arange(-limit, limit + 1, 2)
    sharpness = np.array([aligned(t).var() for t in tilts])
    best = int(sharpness.argmax())
    rivals = sharpness[np.abs(tilts - tilts[best]) > 14]
    if sharpness[best] <= 0 or not len(rivals) or (
        sharpness[best] < MIN_TILT_PEAK_RATIO * rivals.max()
    ):
        return None
    profile = aligned(tilts[best])
    span = int(0.45 * pitch)  # never a whole row: the line numbers own the phase
    offsets = np.arange(-span, span + 1)
    rows = np.rint(ys[None] - top + offsets[:, None]).astype(int).clip(0, len(profile) - 1)
    return float(tilts[best]), float(offsets[int(profile[rows].mean(axis=1).argmax())])


def ink_profiles(image) -> _Profiles:
    """Per-axis ink coverage of one page, on a downsampled working copy."""
    np = _np()
    grey = image.convert("L")
    down = max(1, int(round(grey.size[0] / WORK_WIDTH)))
    small = grey.reduce(down) if down > 1 else grey
    array = np.asarray(small, dtype=np.uint8)
    ink = array < INK_LEVEL
    h, w = ink.shape
    x_k = max(1, int(round(8 / down)))
    y_k = max(1, int(round(16 / down)))
    x_prof = _dilate(ink, 1, x_k)[int(h * 0.30) : int(h * 0.70), :].mean(axis=0)
    y_prof = _dilate(ink, 0, y_k)[:, int(w * 0.16) : int(w * 0.54)].mean(axis=1)
    return _Profiles(x=x_prof, y=y_prof, small_w=w, small_h=h, down=down)


def _windowed_max(profile, tol: int):
    np = _np()
    if tol <= 0:
        return profile
    padded = np.pad(profile, tol)
    view = np.lib.stride_tricks.sliding_window_view(padded, 2 * tol + 1)
    return view.max(axis=1)


def _comb_fit(
    profile,
    rule_fracs: Sequence[float],
    n: int,
    *,
    tol: int,
    scales: Sequence[float],
    shifts: Sequence[float],
) -> Optional[Tuple[float, float, float, float]]:
    """Best ``(score, scale, shift, hit)`` of a comb of rules against a profile.

    ``score`` is the mean ink coverage under the teeth; ``hit`` is the fraction
    of teeth that landed on a well-inked pixel, which is the number worth
    reporting because it degrades gracefully when one rule is lost to damage.
    """
    np = _np()
    win = _windowed_max(profile, tol)
    base = np.asarray(rule_fracs, dtype=float) * n
    best: Optional[Tuple[float, float, float, float]] = None
    for scale in scales:
        scaled = base * scale
        for shift in shifts:
            pos = np.rint(scaled + shift).astype(int)
            if pos.min() < 0 or pos.max() >= n:
                continue
            values = win[pos]
            score = float(values.mean())
            if best is None or score > best[0]:
                best = (score, float(scale), float(shift), float((values > 0.5).mean()))
    return best


def _search_grids(n: int, coarse: bool = True):
    np = _np()
    lo, hi = SCALE_RANGE
    step = SCALE_STEP if coarse else SCALE_FINE_STEP
    scales = np.arange(lo, hi + step / 2, step)
    shifts = np.arange(-SHIFT_RANGE * n, SHIFT_RANGE * n, 1.0)
    return scales, shifts


def _refine(profile, rule_fracs, n, *, tol, scale, shift, scale_window, shift_window):
    np = _np()
    lo, hi = SCALE_RANGE
    scales = np.arange(
        max(lo, scale - scale_window), min(hi, scale + scale_window) + SCALE_FINE_STEP / 2, SCALE_FINE_STEP
    )
    shifts = np.arange(shift - shift_window, shift + shift_window + 0.25, 0.25)
    return _comb_fit(profile, rule_fracs, n, tol=tol, scales=scales, shifts=shifts)


# --------------------------------------------------------------------------- #
# Semantic row phase from the printed line-number margins
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class LineNumberRead:
    value: int
    y_centre: float  # full-resolution pixels
    confidence: float
    margin: str


_DIGITS = re.compile(r"^[0-9]{1,2}$")


def read_line_numbers(
    image,
    layout: dict,
    *,
    x_scale: float,
    x_shift: float,
    engine: Optional[ocr_mod.OcrEngine] = None,
) -> List[LineNumberRead]:
    """OCR the pre-printed line-number strips in both margins.

    These are *printed* digits on a fixed form, which is the one thing
    conventional OCR does reliably on 1940 microfilm -- so they make a far
    better registration anchor than any handwritten field.
    """
    engine = engine or ocr_mod.default_engine()
    if not engine.available:
        return []
    width, height = image.size
    reads: List[LineNumberRead] = []
    y0 = int(height * 0.16)
    y1 = int(height * 0.82)
    for column in layout_mod.line_number_columns(layout):
        margin = "left" if column["x0"] < 0.5 else "right"
        cx0 = int(round(column["x0"] * width * x_scale + x_shift)) - 12
        cx1 = int(round(column["x1"] * width * x_scale + x_shift)) + 12
        cx0, cx1 = max(0, cx0), min(width, cx1)
        if cx1 - cx0 < 8:
            continue
        crop = image.convert("L").crop((cx0, y0, cx1, y1))
        crop = crop.resize((crop.width * 2, crop.height * 2))
        for word in engine.words(crop, psm=6, whitelist="0123456789"):
            text = word.text.strip()
            if not _DIGITS.match(text):
                continue
            value = int(text)
            if not 1 <= value <= 80:
                continue
            reads.append(
                LineNumberRead(
                    value=value,
                    y_centre=y0 + (word.y0 + word.y1) / 4.0,  # /2 for the 2x upscale
                    confidence=word.confidence,
                    margin=margin,
                )
            )
    return reads


@dataclass(frozen=True)
class _PhaseFit:
    side: str
    scale: float
    shift: float
    inliers: int


def fit_row_phase(
    layout: dict,
    reads: Sequence[LineNumberRead],
    height: int,
) -> Optional[_PhaseFit]:
    """RANSAC a ``line number -> pixel y`` model, and with it the sheet side.

    Two-point models over every pair of reads; the winner is the side/model with
    the most agreeing reads. OCR noise on the margins is common (a stray tick
    read as ``1``, a ``58`` read as ``39``), so an outlier-tolerant fit is
    mandatory -- a least-squares fit over all reads would be dragged off phase
    by a single bad one.
    """
    best: Optional[_PhaseFit] = None
    for side in layout_mod.sides(layout):
        spec = layout["sides"][side]
        centres = layout_mod.row_centres(layout, side)
        pitch_px = layout_mod.row_pitch(layout, side) * height
        tol = LINE_INLIER_TOL * pitch_px
        candidates = [r for r in reads if spec["first_line"] <= r.value <= spec["last_line"]]
        if len(candidates) < 2:
            continue
        # Deduplicate: keep the highest-confidence read per printed line.
        by_value: Dict[int, LineNumberRead] = {}
        for read in candidates:
            prior = by_value.get(read.value)
            if prior is None or read.confidence > prior.confidence:
                by_value[read.value] = read
        points = [(centres[r.value] * height, r.y_centre) for r in by_value.values()]
        if len(points) < 2:
            continue
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                (px0, py0), (px1, py1) = points[i], points[j]
                if abs(px1 - px0) < pitch_px:
                    continue  # too close together to define a scale
                scale = (py1 - py0) / (px1 - px0)
                if not SCALE_RANGE[0] <= scale <= SCALE_RANGE[1]:
                    continue
                shift = py0 - px0 * scale
                inliers = sum(1 for px, py in points if abs(px * scale + shift - py) <= tol)
                if best is None or inliers > best.inliers:
                    best = _PhaseFit(side=side, scale=scale, shift=shift, inliers=inliers)
    if best is None or best.inliers < MIN_LINE_INLIERS:
        return None
    return best


def whole_row_error(
    registration: PageRegistration, layout: dict, reads: Sequence[LineNumberRead]
) -> int:
    """Whole rows the fitted grid must move down to agree with the line numbers.

    On a tilted page the two margins disagree about where a row is, so the
    pre-tilt phase can settle on the neighbouring row. Once the tilt is known both
    margins should agree, and any remaining offset is a whole number of rows.
    """
    centres = layout_mod.row_centres(layout, registration.side)
    x_at = {}
    for column in layout_mod.line_number_columns(layout):
        x_at["left" if column["x0"] < 0.5 else "right"] = (column["x0"], column["x1"])
    errors = []
    for read in reads:
        if read.value in centres and read.margin in x_at:
            x0, x1 = x_at[read.margin]
            y = centres[read.value]
            expected = registration.box((x0, y, x1, y))[1]
            errors.append((read.y_centre - expected) / registration.row_pitch_px)
    if len(errors) < MIN_LINE_INLIERS:
        return 0
    return int(round(float(_np().median(errors)) - LINE_NUMBER_OFFSET))


# --------------------------------------------------------------------------- #
# The registration pass
# --------------------------------------------------------------------------- #


def register_page(
    image,
    layout: dict,
    *,
    label: str = "page",
    expected_side: Optional[str] = None,
    engine: Optional[ocr_mod.OcrEngine] = None,
) -> PageRegistration:
    """Fit the template to one page image. Raises :class:`RegistrationError`."""
    np = _np()
    width, height = image.size
    profiles = ink_profiles(image)
    warnings: List[str] = []

    # --- x axis: rule comb over every vertical rule of the main grid --------
    x_rules = layout_mod.main_rule_fractions(layout)
    tol_x = max(1, int(round(6 / profiles.down)))
    scales, shifts = _search_grids(profiles.small_w)
    coarse = _comb_fit(profiles.x, x_rules, profiles.small_w, tol=tol_x, scales=scales, shifts=shifts)
    if coarse is None:
        raise RegistrationError(
            f"{label}: no plausible horizontal placement of the 1940 column grid "
            f"(image {width}x{height}). Is this frame a population schedule and not an "
            "ED-description or map sheet?"
        )
    fine = _refine(
        profiles.x,
        x_rules,
        profiles.small_w,
        tol=tol_x,
        scale=coarse[1],
        shift=coarse[2],
        scale_window=SCALE_STEP,
        shift_window=1.0,
    )
    x_fit = fine or coarse
    if x_fit[3] < MIN_X_RULE_HIT:
        raise RegistrationError(
            f"{label}: column-rule registration failed -- only {x_fit[3]:.0%} of the "
            f"{len(x_rules)} printed vertical rules were found (need {MIN_X_RULE_HIT:.0%}). "
            "The frame is probably not a 1940 population schedule, is heavily "
            "over/under-exposed, or is cropped. Inspect it with "
            "`scripts/overlay_template.py --register` before transcribing."
        )
    x_scale = x_fit[1] * (profiles.small_w * profiles.down) / width
    x_shift = x_fit[2] * profiles.down

    # --- row phase: printed line numbers (aliasing-proof) ------------------
    reads = read_line_numbers(image, layout, x_scale=x_scale, x_shift=x_shift, engine=engine)
    phase = fit_row_phase(layout, reads, height)

    if phase is not None:
        side = phase.side
        y_seed_scale, y_seed_shift = phase.scale, phase.shift
        inliers = phase.inliers
        method = "line-numbers+rule-comb"
        if expected_side and expected_side != side:
            warnings.append(
                f"printed line numbers say side {side}, caller expected {expected_side}; "
                "trusting the paper"
            )
    else:
        if expected_side is None:
            raise RegistrationError(
                f"{label}: could not read the pre-printed line-number margins "
                f"({len(reads)} plausible digits found, need {MIN_LINE_INLIERS} agreeing) and no "
                "expected side was supplied, so the sheet side and row phase are unknown. "
                "A rule-comb fit alone cannot tell one uniform row pitch from the next, and a "
                "one-row phase error would renumber every person on the page. Supply "
                "--side A|B for this frame, or install tesseract so the margins can be read."
            )
        side = expected_side
        centres = layout_mod.row_centres(layout, side)
        y_seed_scale, y_seed_shift = 1.0, 0.0
        inliers = 0
        method = "rule-comb (unverified side)"
        warnings.append(
            f"row phase not verified against the printed line numbers "
            f"({len(reads)} digits read); side {side} taken on trust from the caller"
        )

    # --- y axis: rule comb, constrained to the semantic phase --------------
    y_rules = layout_mod.row_rule_fractions(layout, side)
    tol_y = max(1, int(round(8 / profiles.down)))
    pitch_small = layout_mod.row_pitch(layout, side) * profiles.small_h
    seed_scale_small = y_seed_scale * height / (profiles.small_h * profiles.down)
    seed_shift_small = y_seed_shift / profiles.down
    if phase is not None:
        y_fit = _refine(
            profiles.y,
            y_rules,
            profiles.small_h,
            tol=tol_y,
            scale=seed_scale_small,
            shift=seed_shift_small,
            scale_window=0.006,
            shift_window=0.45 * pitch_small,
        )
    else:
        scales_y, shifts_y = _search_grids(profiles.small_h)
        y_fit = _comb_fit(
            profiles.y, y_rules, profiles.small_h, tol=tol_y, scales=scales_y, shifts=shifts_y
        )
        if y_fit is not None:
            y_fit = _refine(
                profiles.y,
                y_rules,
                profiles.small_h,
                tol=tol_y,
                scale=y_fit[1],
                shift=y_fit[2],
                scale_window=SCALE_STEP,
                shift_window=1.0,
            ) or y_fit
    if y_fit is None:
        raise RegistrationError(
            f"{label}: no plausible vertical placement of the 1940 row grid "
            f"(image {width}x{height})."
        )
    if y_fit[3] < MIN_Y_RULE_HIT:
        raise RegistrationError(
            f"{label}: row-rule registration failed -- only {y_fit[3]:.0%} of the "
            f"{len(y_rules)} printed horizontal rules were found (need {MIN_Y_RULE_HIT:.0%}). "
            "Refusing to crop rather than shifting every person on the page onto the wrong line."
        )
    y_scale = y_fit[1] * (profiles.small_h * profiles.down) / height
    y_shift = y_fit[2] * profiles.down

    # --- tilt: the fits above assume every printed row is horizontal --------
    left = min(x_rules) * width * x_scale + x_shift
    right = max(x_rules) * width * x_scale + x_shift
    tilt = fit_tilt(image, left, right, [f * height * y_scale + y_shift for f in y_rules])
    y_tilt = 0.0
    if tilt is None:
        warnings.append("page tilt could not be measured; rows assumed horizontal")
    else:
        y_tilt = tilt[0] * width / (right - left)
        # fit_tilt's offset is at the grid's midpoint; y() is defined at the page's.
        y_shift += tilt[1] - y_tilt * ((left + right) / 2 - width / 2) / width

    registration = PageRegistration(
        width=width,
        height=height,
        side=side,
        x_scale=x_scale,
        x_shift=x_shift,
        y_scale=y_scale,
        y_shift=y_shift,
        x_rule_hit=x_fit[3],
        y_rule_hit=y_fit[3],
        line_inliers=inliers,
        method=method,
        warnings=tuple(warnings),
        y_tilt=y_tilt,
    )
    rows_off = whole_row_error(registration, layout, reads)
    if rows_off:
        registration = replace(
            registration,
            y_shift=y_shift + rows_off * registration.row_pitch_px,
            warnings=registration.warnings
            + (f"grid moved {rows_off:+d} row(s) to match the printed line numbers",),
        )
        if whole_row_error(registration, layout, reads):
            raise RegistrationError(
                f"{label}: the row grid and the printed line numbers still disagree after "
                "correction. Refusing to crop rather than putting people on the wrong line."
            )
    return registration

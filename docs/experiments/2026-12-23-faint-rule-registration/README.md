# Faint horizontal rules on sparsely filled schedule pages (issue #6)

2026-12-23. Investigates why horizontal-rule detection dropped from 93–100% on frames
`01072`–`01086` of ED 53-51 to 76% (`01087`), 65% (`01088`), and 52% (`01089`) against a
50% rejection gate (`MIN_Y_RULE_HIT = 0.50`), and records the measured decision between
adapting `MIN_Y_RULE_HIT` and adapting `ink_profiles()`.

## 1. Which rules were missing, and why

`scripts/overlay_template.py --register` located the heavy outer border anchors on all
three trailing frames (`01087`–`01089`), confirming the printed table is intact and the
fitted grid sits within ~5 px of the rules that were detected.

Auditing all 46 fitted horizontal rules frame by frame exposed two compounding causes:

1. **Form structure + 4x downsampling:** Paper brightness in the `x = 16%–54%` measurement
   band is nearly constant across the entire roll (85th-percentile grey `201–203` on
   `01072`–`01086` vs. `204–205` on `01087`–`01089`). On the 1940 schedule, only the outer
   borders, supplementary sampled-line boxes (lines 14/29 and 55/68), and every-3rd-row
   guide rules are printed heavy (`full-res min grey 55–135`). The remaining two-thirds of
   row dividers are ~1.5-px hairlines (`full-res min grey 151–185`, 20–50 levels below
   `~202` paper). Box-averaging 4x (`WORK_WIDTH = 1800`) dilutes those hairlines with
   neighbouring paper pixels to `153–178`, above the fixed `INK_LEVEL = 150` cutoff.
2. **Handwriting masked the defect on occupied rows:** `y_prof` averages `x = 16%–54%`
   (name, relationship, personal description, birthplace, 1935 residence) after `+-16 px`
   vertical dilation (`y_k = 4` working pixels) plus `+-8 px` comb windowing. On written
   rows, cursive strokes (`grey < 150`) bleed across the row boundary and push `y_prof >
   0.50` even where the hairline itself sits above `150`. Every missing main-grid rule on
   the trailing sheets sat in their **unwritten rows**:
   - `01087` (side B, written lines 41–69, blank 70–80): 35/46 found; all 10 missed
     main-grid rules (`r27`, `r30`–`r34`, `r36`, `r37`, `r39`, `r40`) sit in the blank
     tail (plus `r44`, inner supplementary divider).
   - `01088` (side A, written lines 1–17, blank 18–40): 30/46 found; 19/19 rules through
     line 18 found, all 15 missed main-grid rules sit in blank lines 18–40 (plus `r43`).
   - `01089` (side B, 0/40 lines written): 24/46 found — only the heavy borders,
     supplementary boxes, and every-3rd-row guide rules cleared `150`; 21 thin inter-row
     hairlines (plus `r43`) missed.

This also explains why an earlier whole-image ink-quantile threshold performed poorly: an
ink quantile (e.g. 20th percentile) shifts from `~105` on a densely written page (discarding
light rules) to `~185` on a blank page, whereas the **85th percentile** stays anchored on
paper (`201–205`) across 0/40 to 40/40 occupancy.

## 2. Decision: adapt `ink_profiles()`, keep `MIN_Y_RULE_HIT = 0.50`

Lowering or occupancy-adapting `MIN_Y_RULE_HIT` leaves the detector blind to exposure shifts:
on `01089` brightened by 15% (`grey * 1.15 + 18`) or reduced in contrast by 40%, even the
heavy guide rules rise above `150` and registration fails outright; on a dark scan (`grey *
0.65`, paper `~131 < 150`) or a uniform dark non-schedule (`grey = 120`), fixed `INK_LEVEL =
150` treats the entire page as 100% ink and falsely accepts non-schedules or mis-shifts
columns by 500+ px.

Instead, `pipeline/registration.py` keeps `MIN_Y_RULE_HIT = 0.50` and updates
`ink_profiles()` and `_comb_fit()` (`GEOMETRY_VERSION = 3`):

- **Vertical rules (`x_prof`):** smooth vertically along the rules (`+-24` full-res px,
  cancelling pixel grain) and threshold relative to the page's 85th-percentile interior
  paper level (`min(0.74 * paper, paper - 20)`).
- **Horizontal rules (`y_prof`):** smooth horizontally along the rules (`+-6` working px,
  `~+-24` full-res px) and require each row to sit darker than *both* its upper and lower
  paper flanks (`np.minimum` at `+-2` and `+-4` working px, `>= max(5, 0.045 * flank)`),
  matching `fit_tilt()`'s thin-ridge criterion.
- **Peak-centred comb fit & margin inset:** tent-tapered dilation (`1.0` at centre to
  `0.85` at `+-k`) plus `0.75 * windowed + 0.25 * centre` scoring breaks flat-top `1.0`
  plateaus in `_windowed_max` (which previously shifted `01078`'s vertical grid ~18 px
  right of the printed column rules), profiles with median `> 0.78` (uniform white noise /
  halftones) are rejected, and `read_line_numbers()` insets `+-4` full-res px inside the
  now tightly centred vertical border bars (raising two-margin Tesseract digit recovery
  from 12/18 to 18/18 frames and unique matched printed lines from 472 to 599).

### Measured comparison (18 frames of ED 53-51 + McLean ED 57-66 + stress controls)

| Metric | Baseline (`INK_LEVEL = 150`) | Updated (`GEOMETRY_VERSION = 3`) |
|---|---:|---:|
| ED 53-51 `y_rule_hit` range | 52%–100% (`01089` = 24/46) | **96%–100%** (`01087`–`01088` = 46/46, `01089` = 45/46) |
| ED 53-51 `x_rule_hit` range | 86%–91% | **84%–91%** |
| Pooled column-rule residual (median / max) | 5.15 / 17.93 px | **1.56 / 14.60 px** |
| Pooled row-rule residual (median / max) | 7.91 / 25.14 px (762 rules) | **6.94 / 24.96 px** (823 rules) |
| Unique printed line numbers matched / used | 472 / 447 | **599 / 568** (18/18 two-margin `>= 4`) |
| Line-number spread (median / p95 / max) | 3.75 / 16.0 / 36.75 px (0.50 pitch) | **3.31 / 12.75 / 35.75 px (0.48 pitch)** |
| McLean ED 57-66 (3 frames) `y_rule_hit` | 100%, 100%, 100% | **100%, 100%, 100%** |
| `01089` brightened (`x1.15 + 18`) | `RegistrationError` | **registered** (`x` 86%, `y` 96%) |
| `01089` darkened (`x0.65`, paper `< 150`) | `dx = 527 px` mis-fit | **registered** (`x` 88%, `y` 96%) |
| `01089` 40% lower contrast | `RegistrationError` | **registered** (`x` 72%, `y` 93%) |
| Negative controls (2x T1224, white/dark blanks, 2x grain, halftone, prose) | dark blank & grain accepted | **8/8 rejected** |

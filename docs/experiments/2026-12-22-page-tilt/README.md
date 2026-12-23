# Page tilt: crops were cut across rows (2026-12-22)

Registration fitted scale and shift but no rotation. ED 53-51 pages drift by up to
88 px from left to right, on rows about 76 px tall. Many crops therefore held parts of
two rows, and on frames **01073, 01075 and 01085** right-hand columns came from the
neighbouring line (printed numbers in the right margin sat 1.0-1.2 rows off the grid).

`pipeline/registration.py` now measures the tilt from the printed rules, then checks
whole-row position against the printed line numbers. On all 18 frames both margins
agree with the grid wherever they could be read.

## Effect on reading accuracy

60 random cells from six closed-vocabulary columns, re-read by the same model (Claude
CLI, session default) with old and new crops. Truth was labelled by Claude from wide
context before any reading was seen; 3 cells were left out as uncallable. This is one
labeller, not a human check. Data: `blind-sample.json`.

| | Correct | Without the 3 shifted pages |
|---|---|---|
| Old crops | 41/57 | 35/47 |
| New crops | **51/57** | **43/47** |

11 cells fixed, 1 broken (sign test p = 0.006). Re-reading cost $2.05.

An earlier 57-cell sample (47 -> 54) is not used as evidence: it was labelled with boxes
one row off on the three shifted pages. Its other 46 cells went 43 -> 46.

## Consequences

- Existing ED 53-51 readings are unreliable and need a re-run. The cache key now
  includes the geometry version, so a re-run will not reuse them.
- The classifier in `../2026-12-22-cell-classifier/` was trained on those readings.
  Its agreement score is not a usable accuracy estimate until it is retrained.
- Rows curve slightly on some pages and handwriting overflows its cell, so some crops
  are still imperfect.

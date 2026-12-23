# Closed-vocabulary cell classifier, first run (2026-12-22)

A small column-conditioned CNN (`scripts/train_cell_classifier.py`) trained on raw
bordered ED 53-51 cells, aimed at the empty `TrainedCharClassifier` slot (#28).
Labels are the pipeline's own Tier-2 API reads. 3 folds split by page, about 80 s
in total on an M5 Max.

**Scores are agreement with the API reads, not accuracy.** All 18 pages are one ED,
so transfer to other enumerators is unmeasured.

| 9,826 cells, 25 columns, held-out pages | |
|---|---|
| Per-column majority baseline | 63.6% |
| Classifier | **89.8%** |
| Cells at confidence >= 0.95 (preset, not tuned) | 70.5%, agreeing 98.5% |

Those confident cells are about 38% of the ED's 18,216 Tier-2 cells. Macro recall is
only 58.0%: rare codes are poorly learned. Per-column results: `report.json`.

## The API labels are a limiting factor

- Of 102 confident disagreements, a random 40 were judged by eye (by Claude, one pass,
  not blind): classifier right 23, API right 9, ambiguous 8.
- `residence_1935_on_farm` is the weakest large column (68.7%). In a random 60 cells
  the API read as `No`, most visibly say `yes`. Its crops often clip the leading `y`
  and include part of the row above. That may be the cause; it is untested.
- Neighbouring-row misattribution was tested and not supported: the API matches the
  confident read one row above (1.9%) no more often than two or three rows away
  (1.5%, 2.3%).

## X3 on real cells

On the 14 name cells of `eval/gpu/benchmarks/parity-crops`, the X3 adapter is within
one edit of the API read on 0 and base olmOCR-2 on 3. X3 often drops initials
(`Clara E` -> `clara`) or answers in CENSUS-HWR's vocabulary (`Alice M` -> `labor`,
`49` -> `h-2`). The 91.1% CENSUS-HWR score does not carry over to this workload.

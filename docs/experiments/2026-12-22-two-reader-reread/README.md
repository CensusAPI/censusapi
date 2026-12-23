# Re-reading ED 53-51 with two readers, and testing in a second county

2026-12-22. Crops use registration geometry 2 (tilt fix). Both readers ran through the
Claude CLI at low effort, 12 cells per request.

## Reading the district

| Reader | Cells | Cost | Correct on blind cells |
|---|---:|---:|---:|
| Original run, old crops | | | 83 / 103 |
| Opus 5.6 | 17,287 | $47.82 | 98 / 103 |
| Sonnet 5.6 | 17,287 | $24.49 | 100 / 103 |
| Cells where both agree | | | 96 / 97 |

- The two readers agree on 92.8% of cells. The weakest large columns are names (68%),
  1935 city (72%), 1935 county (80%) and highest grade (83%).
- Both readers agree with each other and differ from the original run on 2,942 cells (17%).
  Pages 01073, 01075 and 01085, whose old crops were a row off at the right, changed most.
- Opus and Sonnet are not separable on this sample. Sonnet costs half as much.

## The human-verified household

On the 13 cells of the anchor household (frame 01077, lines 42-44), the original run had 11
right and both new readers 12. Line 43's age, read as `8` before, is now `53`. All three
misread "Zollinger".

The run manifests report 14/18 before and 13/18 now. That count adds a surname and a given
name score on top of the name cell, and splits them at a comma. The paper has no commas in
these names; the original run wrote "Gates, John" and the new ones write "Gates John", which
is what is on the page. The grader needs a better surname rule.

The two new readers give the same name for 68% of name cells, and within one letter for 84%.

## Cost at list price

The CLI bills every request as a one-hour cache write (2x input), so its dollars overstate a
direct API run. Tokens for the Sonnet run: 3,856,260 in, 905,947 out, i.e. 223 in and 52.4
out per cell. List prices 2026-12: Sonnet 5.6 $2/$10, Haiku 5.5 $0.10/$0.50 per MTok, Batch
API half of that. 17,287 cells / 18 pages; Illinois 219,590 pages; national 3.7M.

| Configuration | Correct / 103 | $/page | Illinois | National |
|---|---:|---:|---:|---:|
| Sonnet, JSON, as run via CLI | 95-100 | $1.361 | $298,800 | $5.03M |
| Sonnet, JSON, list price | 95-100 | $0.932 | $204,609 | $3.45M |
| Sonnet, JSON, Batch API (not run) | | $0.466 | $102,304 | $1.72M |
| + `lines` reply (21.3 out per cell) | 95 | $0.317 | $69,504 | $1.17M |
| + index columns only (29.3% of cells) | | $0.093 | $20,397 | $344k |
| Haiku, `lines`, Batch API, all columns | 75-82 | $0.023 | $5,072 | $85k |

Repeat runs vary: Sonnet scored 96, 100 and 95 with JSON replies. Reply tokens for the last three
rows come from the 103 check cells only. docs/phase0.md §7.4 projected $0.5748/page by
assuming 25 output tokens per cell, which was too low.

## The local classifier

Trained on cells where both readers agree. "Agreement" is with the Opus reading.

| Test | Agreement | At confidence >= 0.95 | Coverage there |
|---|---:|---:|---:|
| Held-out pages, same district (9,448 cells) | 96.4% | 98.8% | 92.6% |
| McLean County ED 57-66, 3 pages (1,664 cells) | 88.2% | 97.6% | 74.1% |

On the blind cells it could be scored on, held-out predictions were right on 81 of 88, and on
70 of 70 at confidence >= 0.95.

It loses accuracy with a new enumerator's handwriting: relationship 96% -> 62%, highest
grade 88% -> 61%. It is not ready to replace the paid reader. More enumerators in the
training data is the obvious next step.

## Limits

- The 103 blind cells (`eval/local/blind-marks-53-51.json`) were labelled by Claude, not a
  person, in six closed-vocabulary columns. They say nothing about names or places.
- The second county is one enumerator and three pages, scored against model readings.
- The $ for ED 57-66 was not recorded: the run stopped before writing its manifest because
  the ED has no ground truth (fixed here). At the per-cell rates above it was about $14.
- The classifier is still not wired into the pipeline.

## Reproduce

    python -m pipeline.run --tier2 claude-cli --tier2-model claude-sonnet-5-6 \
      --tier2-effort low --tier2-workers 14 --max-usd 30 --out <dir>
    python scripts/train_cell_classifier.py --ed <opus dir> --second <sonnet dir> \
      --truth eval/local/blind-marks-53-51.json --out report.json

# 2026-07-30 — Tier-2 model/effort config sweep (ED 53-51)

Raw `run.json` records (schema `censusapi/ed-transcription/v1`) from the live
paid Tier-2 pipeline runs behind
[`docs/tier2-model-matrix.md`](../../tier2-model-matrix.md)'s config table —
one full-ED run per model/effort configuration, all on Livingston County, IL
ED 53-51:

| dir / file | config |
|---|---|
| `fable5-default/` | Fable 5, default effort |
| `fable5-low/` | Fable 5, effort=low (the matrix's winning config) |
| `opus5-default/` | Opus 5, default effort |
| `sonnet5-labeled/` | Sonnet 5, labeled batching |
| `sonnet5-low/` | Sonnet 5, effort=low |
| `mainline-sonnet5-labeled-run.json` | the mainline pipeline run the sweep branched from |

Each record carries per-run cost, cache, cell/page counts, household assembly,
and grading blocks; the matrix doc is the analysis, these are the evidence.

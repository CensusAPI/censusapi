# Local inference benchmark — raw artifacts

Produced by `scripts/local_infer_bench.py` on the Mac Studio (M3 Ultra, 96 GB),
2026-08-03. Full write-up and the projections that matter:
[`docs/local-inference.md`](../../docs/local-inference.md).

| File | What it is |
|---|---|
| `bench-x3-last.json` | Batch sweep (1/8/16/32/64) at n=128, olmOCR-2-7B + X3 `last/` adapter |
| `bench-power.json` | Confirmation run, batch 64 at n=512 — the run power was sampled during |
| `power-samples-mw.txt` | 40 × 1 s `powermetrics` Combined Power samples (mW) taken during that run |

Follow-on measurements live in their own subdirectories, each with its own
README:

| Directory | What it is |
|---|---|
| [`parity/`](parity/README.md) | MPS vs CUDA backend agreement on the X3 adapter, 100 checked-in crops (#105) |
| [`mlx/`](mlx/README.md) | mlx-vlm vs PyTorch-MPS throughput and output equivalence, incl. 4-bit quantization (#92) |

## Read the `usd_*` fields with care

Both JSONs were generated **before** power was measured, so their
`power_assumption.watts` is the old conservative default of **200 W**, correctly
labelled `"assumed, not metered"` in the file itself.

The measurement came afterwards, from `power-samples-mw.txt`: **101.8 W mean,
122.7 W peak** package power (CPU+GPU+ANE) under batch-64 load, against ~9 W
idle. The harness default is now 102 W, so a re-run will report roughly **half**
these dollar figures.

The `crops_per_s`, `seconds`, `seconds_per_page` and `*_days` fields are
unaffected — they are measurements, not projections, and they are the numbers
the scale-up decision actually turns on. Electricity cost is ~30× below the
fully-levered API path at either wattage, which is why the ambiguity was not
worth re-running the sweep to remove.

## What these do *not* contain

No accuracy. The 1,000 crops these timings ran against have no ground truth —
the extractor emits `truth` blank by design. The X3 adapter's in-domain accuracy
is still the open n=13 question (#64).

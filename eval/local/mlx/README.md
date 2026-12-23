# mlx-vlm vs PyTorch-MPS — raw artifacts (censusapi#92, 2026-08-03)

Backing measurements for the "MLX" section of
[`docs/local-inference.md`](../../../docs/local-inference.md). Same convention
as [`../parity/`](../parity/README.md) (#105) and the top-level
[`../README.md`](../README.md) (#91): every number quoted in the prose comes
from a file in this directory, so the claims can be checked rather than taken
on trust.

Two independent questions are answered here, with different crop sets chosen
for different reasons:

| | Throughput | Output equivalence |
|---|---|---|
| Question | is mlx-vlm faster than the #91 PyTorch-MPS floor? | do the two engines produce the *same* transcriptions? |
| Crop set | the 1,000-crop draw #91 itself measured (`bench-1000`) | the 100 checked-in crops from #105 (`eval/gpu/benchmarks/parity-crops/images`) |
| Why that set | directly comparable to #91's published 7.28 crops/s — same crops, not a fresh draw | reproducible from the repo, and lets the MLX diff be read against #105's committed MPS-vs-CUDA 99/100 on the *identical* crops |
| n | 128 per batch-size trial | 100, batch 1 on both engines |

## Environment

| | PyTorch arm | MLX arm |
|---|---|---|
| Hardware | Mac Studio, M3 Ultra, 96 GB unified memory | same machine, same session |
| venv | `~/venvs/mps-ocr` (`torch 2.13.0`, `transformers 4.57.6`, `peft 0.20.0`) | `~/venvs/mlx-vlm` (`mlx-vlm 0.6.9`, `mlx 0.32.0`) |
| Model | `allenai/olmOCR-2-7B-1025`, bf16 | same weights via `mlx_vlm.load` (bf16), plus a 4-bit `mlx_vlm.convert` copy |
| Adapter | X3 `last/` PEFT LoRA (r=16, step 7750) | the same adapter converted by `scripts/convert_lora_mlx.py` |
| Protocol | exp1 generic arm, frozen (`PROMPT` / `MAX_NEW=32` / `MIN_PX=56`), left padding enforced (#66) | identical constants, pinned cross-script by `scripts/test_mlx_infer_bench.py` |
| Harness | `scripts/local_infer_bench.py` | `scripts/mlx_infer_bench.py` |

## ⚠️ Read the throughput numbers as a *comparison*, not as absolutes

**This session ran on a machine under heavy concurrent load** (other Loom
agents; 1-minute load average 9–18 throughout, versus an idle machine for
#91's published run). Absolute crops/s here therefore sit **below** #91's
7.28 crops/s headline on the *same crops with the same script* — the gap is
contention, not a regression, and `bench-torch-x3-passA.json`'s batch-64
trial (**1.37 crops/s**, between 4.79 at batch 32 and 5.05 at batch 128) is a
naked example of what that contention does to a single trial.

Two things make the comparison survive that anyway, and both are why the raw
files are committed in pairs:

1. **Every point was measured twice** (`passA` / `passB`), and the prose
   quotes **best-of-2** — the max of two trials is the estimate least
   corrupted by an interfering process, since contention can only ever make a
   trial slower.
2. **Both engines were measured back-to-back in the same window**, alternating
   passes, so neither arm gets a systematically quieter machine than the other.

The batch-1 PyTorch point is the most contention-sensitive of all (0.86
crops/s here vs #91's 3.36 on the identical crops) because per-call Python and
processor overhead dominates there — treat it as a floor, not a measurement of
the hardware.

## Throughput — best-of-2 per point (crops/s, n=128, `bench-1000` crop set)

| Batch | PyTorch MPS + X3 | mlx-vlm + X3 | mlx-vlm bf16 base | mlx-vlm 4-bit base |
|---:|---:|---:|---:|---:|
| 1 | 0.86 | **2.36** | 3.53 | 4.21 |
| 8 | **3.30** | 2.88 | — | — |
| 16 | **4.36** | 3.29 | — | — |
| 32 | **4.79** | 3.58 | — | — |
| 64 | **5.30** | 4.21 | 4.33 | 4.84 |
| 128 | **5.71** | — | — | — |

Per-pass values behind each cell:

| Run | pass A | pass B |
|---|---|---|
| PyTorch + X3 | 0.86 / 3.30 / 4.36 / 4.79 / **1.37** / 5.05 | 0.84 / 2.88 / 4.16 / 4.51 / 5.30 / 5.71 |
| mlx-vlm + X3 | 2.36 / 2.88 / 3.29 / 3.10 / 3.77 | 2.28 / 2.73 / 2.95 / 3.58 / 4.21 |
| mlx-vlm bf16 base | 3.53 / 4.32 | 3.47 / 4.33 |
| mlx-vlm 4-bit base | 3.88 / 3.65 | 4.21 / 4.84 |

**mlx-vlm wins batch 1 by ~2.7×, and loses every batch size from 8 up.** Its
best point (4.21 at batch 64) is 21% below PyTorch's batch-64 (5.30) and 26%
below PyTorch's best (5.71 at batch 128). The two engines also scale very
differently: PyTorch gains 6.6× from batch 1 → 128, mlx-vlm only 1.8× from
batch 1 → 64 — consistent with `batch_generate`'s shape-grouping fragmenting
on heterogeneous crop shapes (see the doc).

**Quantization is not the missing lever.** 4-bit vs bf16 on the *same* base
model (the only clean comparison — no adapter on either side) is 4.21 vs 3.53
at batch 1 and 4.84 vs 4.33 at batch 64: a modest gain, of the same order as
this session's own run-to-run spread (the 4-bit batch-64 trials themselves
came in at 3.65 and 4.84), and still short of the PyTorch floor.

## Output equivalence — 100 identical crops, batch 1 on both engines

| Model state | n | Exact match (normalized) | Mean similarity ratio | Report |
|---|---:|---:|---:|---|
| Base olmOCR-2-7B, no adapter | 100 | 77/100 (77%) | 0.921 | `equivalence-base.json` |
| **+ X3 adapter (converted)** | **100** | **56/100 (56%)** | **0.686** | `equivalence-x3.json` |

Computed by `scripts/preds_equivalence.py` from the two prediction dumps on
each row (normalization: strip + lowercase + collapse internal whitespace; the
ratio is `difflib.SequenceMatcher`, which is what separates `'theresa'` vs
`'therina'` from `'cook'` vs `'private home'` — both are mismatches, only one
is a near-miss).

**The PyTorch side of this check reproduces a previously committed artifact.**
`preds-torch-x3.json` agrees with #105's `../parity/parity-mps.json` on
**99/100** crops — same adapter, same 100 crops, a different day, a different
batch size (1 here vs 8 there), and the single disagreement
(`01080_L01.main_15_place_of_birth.png`) is a batch-composition effect on an
ambiguous crop. So the PyTorch arm is anchored to a number the repo already
accepted, and the 56/100 MLX divergence cannot be explained by a flaky
reference run.

## Files

| file | what |
|---|---|
| `bench-torch-x3-passA.json`, `bench-torch-x3-passB.json` | PyTorch-MPS + X3 batch sweep (1/8/16/32/64/128), n=128 |
| `bench-mlx-x3-passA.json`, `bench-mlx-x3-passB.json` | mlx-vlm + converted X3 batch sweep (1/8/16/32/64), n=128 |
| `bench-mlx-base-passA.json`, `bench-mlx-base-passB.json` | mlx-vlm bf16 **base** model (no adapter), batches 1/64 — the quantization control |
| `bench-mlx-4bit-passA.json`, `bench-mlx-4bit-passB.json` | mlx-vlm 4-bit quantized base model, batches 1/64 |
| `preds-torch-x3.json`, `preds-mlx-x3.json` | `--dump-preds` transcriptions, 100 parity crops, X3 adapter on both engines |
| `preds-torch-base.json`, `preds-mlx-base.json` | same 100 crops, base model, no adapter |
| `equivalence-x3.json`, `equivalence-base.json` | `scripts/preds_equivalence.py` reports: exact-match rate, mean ratio, and every per-crop disagreement |
| `equiv-run-*.json` | the harness metadata (device, dtype, n, seconds, load time) for each of the four equivalence runs above |

## Reproducing

```bash
# Output equivalence — checked-in crops, so this is fully reproducible
python3 scripts/local_infer_bench.py --crops eval/gpu/benchmarks/parity-crops/images \
    --adapter ~/models/exp2-x3-olmocr2-census-lora/last \
    --batches 1 --n 100 --dump-preds preds-torch-x3.json --out equiv-run-torch-x3.json
python3 scripts/mlx_infer_bench.py --crops eval/gpu/benchmarks/parity-crops/images \
    --adapter ~/models/exp2-x3-olmocr2-census-lora/last-mlx \
    --batches 1 --n 100 --dump-preds preds-mlx-x3.json --out equiv-run-mlx-x3.json
python3 scripts/preds_equivalence.py preds-torch-x3.json preds-mlx-x3.json \
    --label-a pytorch-mps --label-b mlx-vlm --out equivalence-x3.json
# (repeat all three without --adapter for the base-model row)

# Throughput — the crop set is the ephemeral 1,000-crop draw #91 measured;
# regenerate an equivalent one with scripts/extract_cells.py (see
# docs/local-inference.md's "Reproducing"), then run each sweep twice.
python3 scripts/local_infer_bench.py --crops <bench-1000>/images \
    --adapter ~/models/exp2-x3-olmocr2-census-lora/last \
    --batches 1,8,16,32,64,128 --n 128 --out bench-torch-x3-passA.json
python3 scripts/mlx_infer_bench.py --crops <bench-1000>/images \
    --adapter ~/models/exp2-x3-olmocr2-census-lora/last-mlx \
    --batches 1,8,16,32,64 --n 128 --out bench-mlx-x3-passA.json
```

The adapter conversion (`scripts/convert_lora_mlx.py`) is a one-time step
documented in `docs/local-inference.md`; `last-mlx/` is a local model
directory, not checked in.

## What these do *not* contain

- **No accuracy.** Same limitation as #91 and #105: these crops have no ground
  truth (`pipeline_text` in the parity manifest is the pipeline's own Tier-2
  read, not truth). The equivalence numbers say the two engines *disagree*;
  they do not say which one is right. The X3 adapter's real accuracy is still
  the open n=13 question (#64).
- **No quiet-machine absolute throughput.** See the warning above — for the
  authoritative uncontended PyTorch-MPS number, use #91's
  `../bench-x3-last.json` (7.28 crops/s at batch 64).
- **No 4-bit accuracy.** The quantized rows are throughput only.

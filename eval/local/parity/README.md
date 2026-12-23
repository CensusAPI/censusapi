# MPS vs CUDA backend parity — X3 adapter, fixed 100-crop set (2026-08-03)

Filed by #94: `docs/local-inference.md` (#91) pinned `transformers==4.57.6`
and reused exp1's frozen generic protocol so the local benchmark's *software*
stays comparable to the exp1/exp1b/X3 register (91.1% / 86.7% / 53.8%). That
claim never covered the *backend* — every register number came from A100/H100
**CUDA**; PR #91's local run was PyTorch **MPS** on Apple silicon. bf16
accumulation order, attention kernel selection, and image-preprocessing paths
can all differ between backends. This is the measurement that closes that
gap: same adapter, same 100 crops, same frozen protocol, one run per backend,
diffed prediction-by-prediction.

## What ran

| | MPS (`parity-mps.json`) | CUDA (`parity-cuda.json`) |
|---|---|---|
| Hardware | Mac Studio, M3 Ultra, 96 GB unified memory | Lambda Cloud `gpu_1x_a100_sxm4`, 1× A100-SXM4-40GB (us-east-1) |
| torch | 2.13.0 | 2.7.0 (stock Lambda image, system CUDA build) |
| transformers | 4.57.6 | 4.57.6 |
| peft | 0.20.0 | 0.20.0 |
| Model | `allenai/olmOCR-2-7B-1025` + X3 `last/` LoRA adapter (r=16, step 7750) — same adapter directory copied to both machines | same |
| Protocol | exp1 generic arm, frozen (`PROMPT`/`MAX_NEW=32`/`MIN_PX=56` from `scripts/local_infer_bench.py`), left padding enforced (`eval/gpu/padding_guard.py`, #66) | same |
| Crops | 100 real bordered cell crops, stratified across all 7 `column_type`s, ED 53-51 — `../../gpu/benchmarks/parity-crops/` (seed 9466, `scripts/extract_cells.py`) | same 100 files, copied byte-for-byte via `scp` |
| Batch size | 8 | 8 |
| Harness | `scripts/backend_parity_check.py` | same script |

The torch version differs by construction: the Mac side is the pinned
system-site venv from #91 (2.13.0); the Lambda side is whatever ships on the
stock Lambda GPU image's system Python (2.7.0, `--system-site-packages`
venv, same recipe as `eval/gpu/README.md`). Pinning torch identically across
architectures is not meaningful — CUDA and MPS ship different torch builds by
necessity — so this checks output equivalence across the actual deployment
each backend uses, not a byte-identical dependency tree.

## Result

**99/100 exact match (99.0%).** One divergence, `01075_L48.main_08_relationship_to_head.png`:

| Backend | Prediction |
|---|---|
| MPS | `sonne` |
| CUDA | `sonth` |

The crop itself (`../../gpu/benchmarks/parity-crops/images/01075_L48.main_08_relationship_to_head.png`)
reads as genuinely ambiguous handwriting for a `relationship_to_head` cell.
The pipeline's own live Tier-2 read of the same cell (`pipeline_text` in
`../../gpu/benchmarks/parity-crops/manifest.json`, **not ground truth**) is
`"Son"` at confidence 0.66 — one of the lower-confidence cells in the
100-crop set. Neither backend's prediction matches the pipeline's own read
either, which is consistent with this being an edge-of-distribution crop
where small numeric differences (bf16 accumulation order, attention kernel
selection) are more likely to flip the decode. This is not investigated
further as a bug: it is a single low-confidence item, not a systematic
divergence, and the full 100-item diff (`parity-report.json`) shows no
pattern across `column_type`, batch position, or crop size.

## What this establishes, and what it doesn't

**Established, as a measured fact:** on this adapter, this protocol, this
crop set, MPS and CUDA agree on 99/100 predictions exactly, and the one
disagreement is plausibly a genuine near-the-boundary decode rather than a
backend defect (no #66-style empty-string pattern, no systematic skew by
column type). This is now the evidence behind "local accuracy is
register-comparable" — before this run, that claim was an inference from
matching software versions, not something anyone had measured against the
CUDA arm.

**Not established:**
- **This is a correctness check, not a re-run of the throughput number.**
  PR #91's 7.28 crops/s stands as measured; this run says nothing about
  Lambda-side throughput and did not attempt to reproduce it.
- **n=100 is not the full 1,000-crop throughput workload** — that set was
  ephemeral (`/tmp/bench`, PR #91) and not retained. This run drew a fresh,
  seeded, stratified 100-crop sample from the same ED and checked it into
  the repo (`../../gpu/benchmarks/parity-crops/`) specifically so this check
  is reproducible.
- **A single A100 run is not a distribution over CUDA hardware.** H100s,
  different driver/CUDA-toolkit versions, or a different attention backend
  could in principle behave differently; this establishes that *a*
  representative CUDA deployment matches, not that *every* CUDA deployment
  will.
- **No ground truth was scored.** Like PR #91, this checks backend
  *agreement*, not accuracy against the register's 91.1% / 86.7% / 53.8% —
  those numbers still come only from the CUDA runs that produced them
  (`docs/experiments/2026-08-02-exp2-x3-olmocr2-lora/`).

## Files

| file | what |
|---|---|
| `parity-mps.json` | 100 raw predictions, MPS backend |
| `parity-cuda.json` | 100 raw predictions, CUDA (A100) backend |
| `parity-report.json` | `scripts/backend_parity_diff.py` output: exact-match rate + full mismatch list |

## Reproducing

```bash
# Same crop set on both machines (already checked in):
#   eval/gpu/benchmarks/parity-crops/images/

# One run per backend, same adapter, same batch size:
python3 scripts/backend_parity_check.py \
    --crops eval/gpu/benchmarks/parity-crops/images \
    --adapter ~/models/exp2-x3-olmocr2-census-lora/last \
    --device mps --batch 8 --out parity-mps.json

python3 scripts/backend_parity_check.py \
    --crops eval/gpu/benchmarks/parity-crops/images \
    --adapter ~/models/exp2-x3-olmocr2-census-lora/last \
    --device cuda --batch 8 --out parity-cuda.json

# Diff string-by-string:
python3 scripts/backend_parity_diff.py parity-mps.json parity-cuda.json \
    --out parity-report.json
```

Lambda instance: `gpu_1x_a100_sxm4`, us-east-1, launched and terminated via
the API (`~/.lambda/credentials.env`, ssh key `mac-studio`) — total instance
wall time ~15 minutes, cost well under $1. Env recipe matches
`eval/gpu/README.md`'s `--system-site-packages` venv (`transformers==4.57.6`,
`peft`, `accelerate`), no torchvision (not needed by this script, and
installing it is the known trap that upgrades torch out from under the
pinned version — see `docs/local-inference.md`'s reproducing section).

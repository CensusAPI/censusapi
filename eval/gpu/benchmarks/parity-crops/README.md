# Fixed crop set for MPS/CUDA backend parity (#94)

100 real bordered cell crops from ED 53-51, stratified across all 7
`column_type`s, extracted via:

```bash
python3 scripts/extract_cells.py \
    --ed data/derived/1940/il/livingston-county/53-51 \
    --raw data/raw/1940/il/livingston-county/53-51 \
    --out /tmp/parity-crops --n 100 --seed 9466
```

Checked into the repo (unlike the ephemeral 1,000-crop set PR #91's
throughput benchmark used) specifically so the backend parity check in
`../../../local/parity/` is reproducible without needing a fresh ED
transcription. `manifest.json` carries the pipeline's own Tier-2 read per
cell (`pipeline_text`) for context only — it is **not** ground truth (see
`scripts/extract_cells.py`'s module docstring).

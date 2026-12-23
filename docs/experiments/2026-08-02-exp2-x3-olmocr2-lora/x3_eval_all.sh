#!/bin/bash
# X2 both-padding evals for X3 (censusapi#73): 4 adapters x 2 padding sides x
# 3 benchmarks, one eval process per GPU (8 GPUs = 8 runs, one wave).
# Harness: eval_exp1b_v2.py (generic arm, byte-for-byte exp1 protocol,
# explicit --padding-side per #66).
set -u
RUN=$HOME/exp1/runs/x3
OUT=$HOME/exp1/evals
mkdir -p "$OUT"
declare -a JOBS=(
  "x3_ckpt2000 $RUN/KEEP-checkpoint-2000"
  "x3_ckpt4000 $RUN/KEEP-checkpoint-4000"
  "x3_best $RUN/best"
  "x3_last $RUN/last"
)
g=0
for job in "${JOBS[@]}"; do
  set -- $job
  label=$1; adapter=$2
  for side in left right; do
    CUDA_VISIBLE_DEVICES=$g USE_TF=0 nohup ~/venv/bin/python ~/x3/eval_exp1b_v2.py \
      lora_generic --adapter "$adapter" --label "$label" --padding-side $side \
      --out "$OUT/eval_x3_${label#x3_}_${side}pad.json" \
      > "$OUT/${label#x3_}_${side}.log" 2>&1 < /dev/null &
    echo "gpu$g -> $label $side"
    g=$((g+1))
  done
done
wait
echo ALL_EVALS_DONE

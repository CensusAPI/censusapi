#!/bin/bash
# X5 rider (censusapi#73): checkpoint-2000 (~epoch 0.52) and checkpoint-4000
# (~epoch 1.03) would be rotated away by save_total_limit=5 long before the
# run ends. Copy them aside as KEEP-checkpoint-N the moment they are complete.
# X1's fate (weights not retained -> experiment permanently infeasible) is why
# this runs as a paranoid independent process, not a post-hoc step.
RUN_DIR="${1:-$HOME/exp1/runs/x3}"
while true; do
  for s in 2000 4000; do
    src="$RUN_DIR/checkpoint-$s"
    dst="$RUN_DIR/KEEP-checkpoint-$s"
    if [ -d "$src" ] && [ ! -d "$dst" ] && [ -f "$src/trainer_state.json" ]; then
      sleep 30   # let the save fully finish
      cp -r "$src" "$dst.tmp" && mv "$dst.tmp" "$dst" && \
        echo "$(date -u +%FT%TZ) KEEP-checkpoint-$s retained" | tee -a "$RUN_DIR/keep_watcher.log"
    fi
  done
  # stop once both exist
  if [ -d "$RUN_DIR/KEEP-checkpoint-2000" ] && [ -d "$RUN_DIR/KEEP-checkpoint-4000" ]; then
    echo "$(date -u +%FT%TZ) both KEEP checkpoints retained; watcher exiting" | tee -a "$RUN_DIR/keep_watcher.log"
    exit 0
  fi
  sleep 60
done

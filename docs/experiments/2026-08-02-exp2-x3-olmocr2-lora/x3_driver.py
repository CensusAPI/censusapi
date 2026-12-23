#!/usr/bin/env python3
"""X3 driver (censusapi#73): run canonical scripts/train_hwr_lora.py with
capacity held at exp1 (r=16, alpha=32) and everything else at exp1b.

The canonical script hardcodes build_lora_kwargs() defaults (r=32, alpha=64 =
exp1b capacity) and single-GPU-era batch settings (per_device 16, grad_accum 4
= global batch 64). This driver patches BOTH before calling main():

  1. LoRA capacity -> r=16, alpha=32 (the X3 config delta; everything else in
     build_lora_kwargs -- dropout 0.05, target modules, task type -- untouched).
  2. Under DDP (torchrun, WORLD_SIZE=N) per-device batch and grad-accum are
     rescaled so the GLOBAL batch stays 64 and the step count stays 7750
     (3875/epoch on 248k rows), reproducing exp1b's effective schedule:
        world=1 -> (16, 4);  world=2 -> (16, 2);  world=4 -> (16, 1);
        world=8 -> (8, 1)
     Per-device micro-batch composition differs from exp1b's 16 at world=8;
     global batch / LR / schedule are identical. Documented in the run record.

Run:  USE_TF=0 torchrun --nproc_per_node=8 x3_driver.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_hwr_lora as t

WORLD = int(os.environ.get("WORLD_SIZE", "1"))
GLOBAL_BATCH = 64  # exp1b: 16 per-device x 1 gpu x 4 accum
_SCHED = {1: (16, 4), 2: (16, 2), 4: (16, 1), 8: (8, 1)}
if WORLD not in _SCHED:
    raise SystemExit(f"unsupported WORLD_SIZE={WORLD}; add to _SCHED keeping "
                     f"per_device*world*accum == {GLOBAL_BATCH}")
PER_DEVICE, ACCUM = _SCHED[WORLD]
assert PER_DEVICE * WORLD * ACCUM == GLOBAL_BATCH

_orig_lora = t.build_lora_kwargs
_orig_train = t.build_training_kwargs


def x3_lora_kwargs(**overrides):
    kw = {"r": 16, "lora_alpha": 32}
    kw.update(overrides)
    return _orig_lora(**kw)


def x3_training_kwargs(output_dir, **overrides):
    kw = {
        "per_device_train_batch_size": PER_DEVICE,
        "gradient_accumulation_steps": ACCUM,
    }
    kw.update(overrides)
    return _orig_train(output_dir, **kw)


t.build_lora_kwargs = x3_lora_kwargs
t.build_training_kwargs = x3_training_kwargs

# ---------------------------------------------------------------------------
# DDP rank guards: train_hwr_lora.main() was written single-GPU and runs its
# post-training tail (last-checkpoint copy, manifest write, processor saves)
# unconditionally. Under torchrun all N ranks would race on the same files.
# Trainer.save_model is already rank-0-only internally; guard the rest.
# ---------------------------------------------------------------------------
RANK = int(os.environ.get("RANK", "0"))

if RANK != 0:
    _orig_snapshot = t.snapshot_last_adapter
    t.snapshot_last_adapter = lambda out_dir, last_dir: t.latest_checkpoint(out_dir)
    t.write_manifest = lambda path, manifest: None

    import transformers

    _real_ap = transformers.AutoProcessor

    class _GuardedAutoProcessor:
        @classmethod
        def from_pretrained(cls, *a, **k):
            proc = _real_ap.from_pretrained(*a, **k)
            proc.save_pretrained = lambda *aa, **kk: None
            return proc

    transformers.AutoProcessor = _GuardedAutoProcessor

if __name__ == "__main__":
    if RANK == 0:
        print(f"X3 driver: WORLD_SIZE={WORLD} per_device={PER_DEVICE} "
              f"grad_accum={ACCUM} global_batch={GLOBAL_BATCH} "
              f"lora r=16 alpha=32", flush=True)
    t.main()

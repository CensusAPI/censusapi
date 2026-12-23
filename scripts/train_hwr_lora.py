#!/usr/bin/env python3
"""LoRA fine-tune olmOCR-2-7B on CENSUS-HWR crops, keeping the BEST checkpoint.

Canonical successor to the as-run ``train_lora.py`` copies preserved under
``docs/experiments/2026-07-31-exp1-olmocr2-lora/``,
``docs/experiments/2026-07-31-exp1b-olmocr2-lora/`` and
``papers/census-reader/refs/exp1-run-record/`` (do not edit those — they are
run records). This version fixes censusapi#61: the as-run scripts set
``save_total_limit=2`` with neither ``load_best_model_at_end`` nor
``metric_for_best_model``, so (a) checkpoints rotated purely by recency and
the best-scoring checkpoint was scheduled for deletion as soon as two newer
ones landed (hit live during exp1b at checkpoint-4500, rescued only by a
manual copy), and (b) ``<run_dir>/final`` silently meant "last step", not
"best checkpoint".

Changes vs. the as-run scripts:

1. ``TrainingArguments`` now set ``load_best_model_at_end=True``,
   ``metric_for_best_model="eval_loss"``, ``greater_is_better=False``, and a
   raised, env-configurable ``save_total_limit`` (default 5; the best
   checkpoint is additionally exempt from rotation by HF ``Trainer``).
   ``load_best_model_at_end`` hard-requires ``save_strategy == eval_strategy``
   and ``save_steps`` a positive integer multiple of ``eval_steps``;
   :func:`build_training_kwargs` asserts both.
2. The ambiguous ``final/`` alias is gone. The run now ends with an explicit
   ``<run_dir>/best/`` (the eval_loss-best adapter, reloaded by the trainer)
   and ``<run_dir>/last/`` (the last-step adapter, copied from the newest
   on-disk checkpoint), plus ``<run_dir>/adapters_manifest.json`` recording
   the global step, metric value, and source checkpoint of each — so harvest
   procedures reference checkpoints by step number, never by a bare alias.
3. Config assembly (:func:`build_training_kwargs`, :func:`build_lora_kwargs`,
   output naming, manifest writing) is stdlib-only and importable without
   ``transformers``/``peft``/``torch`` installed; the heavyweight imports are
   guarded and only required by :func:`main`. Offline tests:
   ``python3 scripts/test_train_hwr_lora.py``.

CAVEAT (censusapi#62): ``eval_loss`` on the filtered val split is NOT a
reliable external quality signal — the val split shares the training
distribution's confidence floor and human/machine label mix, so "best by
eval_loss" is distribution-relative. ``load_best_model_at_end`` is a
mitigation (the loss-best adapter is never silently deleted), not a guarantee
that ``best/`` is the externally best checkpoint. External benchmarks decide
final model selection.

Training environment knobs (``HWR_*`` preferred, ``EXP1_*`` accepted for
continuity with the as-run scripts): ``HWR_MODEL``, ``HWR_DATA``, ``HWR_OUT``,
``HWR_SAVE_TOTAL_LIMIT``.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance

# ---------------------------------------------------------------------------
# Heavyweight deps (remote GPU instances only) — guarded so this module
# imports, and its config-assembly logic tests, on machines without them.
# ---------------------------------------------------------------------------
try:  # pragma: no cover - exercised only on GPU instances
    import torch
    from torch.utils.data import Dataset

    _HAVE_TORCH = True
except ImportError:  # local/offline: config assembly + tests still work
    Dataset = object
    _HAVE_TORCH = False

# transformers/peft are only imported inside main(); probe availability
# cheaply so the guard reflects the full training stack, not just torch.
HAVE_TRAINING_DEPS = _HAVE_TORCH and all(
    importlib.util.find_spec(m) is not None for m in ("transformers", "peft"))

DEFAULT_MODEL = "allenai/olmOCR-2-7B-1025"
DEFAULT_DATA = "~/exp1/prepared"
DEFAULT_OUT = "~/exp1/runs/olmocr2-census-lora"
PROMPT = ("Transcribe the handwritten text in this image. "
          "Respond with only the transcription, nothing else.")

# Keep several recent checkpoints besides the rotation-exempt best one:
# eval_loss-best is distribution-relative (censusapi#62), so recent
# checkpoints preserve options at harvest time.
DEFAULT_SAVE_TOTAL_LIMIT = 5

EVAL_LOSS_CAVEAT = (
    "CAVEAT (censusapi#62): eval_loss on the filtered val split is "
    "distribution-relative — val shares the training filter and human/machine "
    "label mix — so the 'best' adapter is best by eval_loss only, not a "
    "guaranteed external-quality winner. External benchmarks decide final "
    "model selection."
)

# Checkpoint files that are training state, not part of the adapter itself.
ADAPTER_SKIP_FILES = {"optimizer.pt", "scheduler.pt", "scaler.pt"}
ADAPTER_SKIP_PREFIXES = ("rng_state",)


def env_setting(name, default):
    """Read HWR_<name>, falling back to EXP1_<name> (as-run continuity)."""
    return os.environ.get(f"HWR_{name}", os.environ.get(f"EXP1_{name}", default))


def build_training_kwargs(output_dir, *, eval_steps=500, save_steps=500,
                          save_total_limit=DEFAULT_SAVE_TOTAL_LIMIT,
                          **overrides):
    """Assemble the ``TrainingArguments`` kwargs (stdlib-only, returns dict).

    Enforces the censusapi#61 best-checkpoint-retention contract:
    ``load_best_model_at_end=True`` with an explicit ``metric_for_best_model``
    and the ``save_steps``/``eval_steps`` compatibility it hard-requires.
    """
    if eval_steps <= 0 or save_steps <= 0:
        raise ValueError(
            f"eval_steps ({eval_steps}) and save_steps ({save_steps}) must be "
            "positive")
    if save_steps % eval_steps != 0:
        raise ValueError(
            f"save_steps ({save_steps}) must be a positive integer multiple "
            f"of eval_steps ({eval_steps}): load_best_model_at_end requires "
            "every save point to have a matching eval")
    if save_total_limit < 2:
        raise ValueError(
            f"save_total_limit ({save_total_limit}) must be >= 2 to retain "
            "recent checkpoints besides the rotation-exempt best one "
            "(censusapi#61)")
    kwargs = dict(
        output_dir=str(output_dir),
        num_train_epochs=2,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=save_total_limit,
        # censusapi#61: keep the best checkpoint, don't rotate it away.
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        dataloader_num_workers=8,
        remove_unused_columns=False,
        report_to=[],
    )
    kwargs.update(overrides)
    if kwargs["save_strategy"] != kwargs["eval_strategy"]:
        raise ValueError(
            f"save_strategy ({kwargs['save_strategy']!r}) must equal "
            f"eval_strategy ({kwargs['eval_strategy']!r}) when "
            "load_best_model_at_end is set")
    return kwargs


def build_lora_kwargs(**overrides):
    """Assemble the ``LoraConfig`` kwargs (stdlib-only, returns dict)."""
    kwargs = dict(
        r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM")
    kwargs.update(overrides)
    return kwargs


def output_dirs(out_dir):
    """Explicit output names replacing the ambiguous ``final/`` alias."""
    out = Path(out_dir)
    return {
        "best": str(out / "best"),
        "last": str(out / "last"),
        "manifest": str(out / "adapters_manifest.json"),
        "sha256_manifest": str(out / "artifacts.sha256"),
    }


def checkpoint_step(path):
    """Global step encoded in a ``checkpoint-<N>`` directory name, or None."""
    if path is None:
        return None
    name = Path(path).name
    prefix = "checkpoint-"
    if name.startswith(prefix) and name[len(prefix):].isdigit():
        return int(name[len(prefix):])
    return None


def latest_checkpoint(out_dir):
    """Newest on-disk ``checkpoint-<N>`` dir by step number (not lexicographic)."""
    candidates = [
        p for p in Path(out_dir).glob("checkpoint-*")
        if p.is_dir() and checkpoint_step(p) is not None
    ]
    if not candidates:
        return None
    return str(max(candidates, key=checkpoint_step))


def select_adapter_files(names):
    """Filter checkpoint files down to the adapter (drop optimizer/rng state)."""
    kept = []
    for name in names:
        if name in ADAPTER_SKIP_FILES:
            continue
        if name.startswith(ADAPTER_SKIP_PREFIXES):
            continue
        kept.append(name)
    return kept


def build_manifest(*, metric_for_best_model, best_metric, best_model_checkpoint,
                   trainer_final_step, last_checkpoint, outputs):
    """Record which step each named adapter corresponds to (stdlib-only).

    Downstream harvest must reference adapters by these step numbers, never
    by a bare directory alias (censusapi#61 acceptance criteria).
    """
    best_step = checkpoint_step(best_model_checkpoint)
    last_step = checkpoint_step(last_checkpoint)
    return {
        "issue": "censusapi#61",
        "metric_for_best_model": metric_for_best_model,
        "trainer_final_step": trainer_final_step,
        "outputs": {
            "best": {
                "dir": outputs["best"],
                "global_step": best_step,
                "metric_value": best_metric,
                "source_checkpoint": best_model_checkpoint,
                "role": "best",
            },
            "last": {
                "dir": outputs["last"],
                "global_step": last_step,
                "source_checkpoint": last_checkpoint,
                "role": "last",
            },
        },
        "best_is_last": (best_step == last_step
                         if best_step is not None and last_step is not None
                         else None),
        "caveat": EVAL_LOSS_CAVEAT,
        "sha256_manifest": Path(outputs["sha256_manifest"]).name,
    }


def write_manifest(path, manifest):
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")


# ---------------------------------------------------------------------------
# SHA-256 artifact manifest (censusapi#86 / lessons-learned.md lesson 1).
#
# adapters_manifest.json above records *which* on-disk checkpoint each output
# corresponds to; it does not prove the bytes that land on the archive
# machine after an rsync are the bytes that existed on the training instance
# before it was terminated. This section adds a sha256sum-compatible manifest
# covering every artifact class the sync-before-terminate checklist names, so
# step 2 of that checklist is a single `sha256sum -c artifacts.sha256`.
#
# Note on trainer_state.json: this script does not write a top-level
# `<out_dir>/trainer_state.json` (HF Trainer only writes one per checkpoint
# dir). `snapshot_last_adapter()` already copies the newest checkpoint's copy
# into `last/trainer_state.json` (kept by `select_adapter_files`, see
# `test_select_adapter_files_drops_training_state`), and that is the copy the
# sync-before-terminate checklist actually rsyncs home. Hashing `last/`
# recursively therefore already covers it — `artifact_roots()` below also
# checks for a top-level `trainer_state.json` (option (b) from the issue) so
# a future harvest step that *does* copy one to the run root is picked up
# without further changes, but no new top-level copy is introduced by this
# change alone.
# ---------------------------------------------------------------------------

def _sha256_file(path, chunk_size=1 << 20):
    """Streamed SHA-256 of one file (safe for multi-GB safetensors shards)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def artifact_roots(out_dir):
    """Every directory/file class the sync-before-terminate checklist
    (docs/lessons-learned.md #1, step 2) requires a hash for.

    Returns a list of ``(root_path, is_dir)`` pairs. ``KEEP-checkpoint-*`` is
    globbed, not hardcoded, so this generalizes past the X3 run's 2000/4000
    steps to any future retention scheme (including none at all).
    """
    out = Path(out_dir)
    outputs = output_dirs(out_dir)
    roots = [(Path(outputs["best"]), True), (Path(outputs["last"]), True)]
    roots += [(p, True) for p in sorted(out.glob("KEEP-checkpoint-*")) if p.is_dir()]
    trainer_state = out / "trainer_state.json"
    if trainer_state.is_file():
        roots.append((trainer_state, False))
    return roots


def build_artifact_hashes(out_dir):
    """Build the sorted list of ``(hexdigest, relative_path)`` pairs covering
    every artifact class named by the sync-before-terminate checklist.

    Skip-safe: an absent class (e.g. no ``KEEP-checkpoint-*`` directories, no
    ``best/``/``last/`` yet) is silently omitted rather than raising.
    """
    out = Path(out_dir)
    entries = []
    for root, is_dir in artifact_roots(out_dir):
        if not root.exists():
            continue
        files = sorted(p for p in root.rglob("*") if p.is_file()) if is_dir else [root]
        for f in files:
            entries.append((_sha256_file(f), str(f.relative_to(out))))
    entries.sort(key=lambda pair: pair[1])
    return entries


def write_artifact_hashes(out_dir, sha256_path):
    """Write a ``sha256sum -c``-compatible manifest (one line per file, sorted
    by path for stable diffs across runs) covering every artifact class.
    """
    entries = build_artifact_hashes(out_dir)
    lines = [f"{digest}  {rel}\n" for digest, rel in entries]
    with open(sha256_path, "w") as f:
        f.writelines(lines)
    return entries


# ---------------------------------------------------------------------------
# Training pipeline (unchanged from the as-run exp1b script apart from the
# checkpoint-retention fix; requires the guarded heavyweight deps above).
# ---------------------------------------------------------------------------

def cellify(img: Image.Image, rng: random.Random) -> Image.Image:
    """Simulate a raw bordered census cell around a tight word crop."""
    w, h = img.size
    mx, my = int(w * rng.uniform(0.05, 0.30)), int(h * rng.uniform(0.15, 0.60))
    bg = int(rng.uniform(180, 235))
    canvas = Image.new("L", (w + 2 * mx, h + 2 * my), color=bg)
    canvas.paste(img.convert("L"), (mx, my))
    d = ImageDraw.Draw(canvas)
    line = int(rng.uniform(30, 90))
    lw = rng.choice([1, 1, 2, 3])
    if rng.random() < 0.9:  # cell border / grid lines, sometimes clipped
        for x in (rng.randint(0, max(1, mx // 2)), canvas.width - 1 - rng.randint(0, max(1, mx // 2))):
            d.line([(x, 0), (x, canvas.height)], fill=line, width=lw)
        for y in (rng.randint(0, max(1, my // 2)), canvas.height - 1 - rng.randint(0, max(1, my // 2))):
            d.line([(0, y), (canvas.width, y)], fill=line, width=lw)
    if rng.random() < 0.4:  # microfilm contrast wobble
        canvas = ImageEnhance.Contrast(canvas).enhance(rng.uniform(0.6, 1.3))
    if rng.random() < 0.3:
        canvas = canvas.rotate(rng.uniform(-2.0, 2.0), expand=False, fillcolor=bg)
    return canvas.convert("RGB")


class CensusCrops(Dataset):
    def __init__(self, jsonl_path, augment=True, seed=40):
        self.rows = [json.loads(l) for l in open(jsonl_path)]
        self.augment = augment
        self.seed = seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        img = Image.open(row["image"]).convert("RGB")
        rng = random.Random(hash((self.seed, i)) & 0xFFFFFFFF)
        if self.augment and rng.random() < 0.35:
            img = cellify(img, rng)
        # keep tiny crops from degenerating below the processor's 28px patch grid
        w, h = img.size
        if min(w, h) < 56:
            s = 56.0 / min(w, h)
            img = img.resize((max(56, int(w * s)), max(56, int(h * s))))
        return {"image": img, "text": row["text"]}


class Collator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):
        texts, prompts, images = [], [], []
        for ex in batch:
            user = [{"role": "user", "content": [{"type": "image"},
                                                 {"type": "text", "text": PROMPT}]}]
            full = user + [{"role": "assistant",
                            "content": [{"type": "text", "text": ex["text"]}]}]
            texts.append(self.processor.apply_chat_template(full, tokenize=False))
            prompts.append(self.processor.apply_chat_template(
                user, tokenize=False, add_generation_prompt=True))
            images.append(ex["image"])
        enc = self.processor(text=texts, images=images, return_tensors="pt", padding=True)
        penc = self.processor(text=prompts, images=images, return_tensors="pt", padding=True)
        labels = enc["input_ids"].clone()
        pad_id = self.processor.tokenizer.pad_token_id
        labels[labels == pad_id] = -100
        # mask the prompt span per sample (right-padded: prompt length = non-pad count)
        plens = (penc["input_ids"] != pad_id).sum(dim=1)
        for j, plen in enumerate(plens):
            labels[j, :plen] = -100
        enc["labels"] = labels
        return enc


def snapshot_last_adapter(out_dir, last_dir):
    """Copy the newest on-disk checkpoint's adapter files to ``last/``.

    With ``load_best_model_at_end=True`` the in-memory model after ``train()``
    is the BEST checkpoint, so the last-step adapter is recovered from disk
    (HF ``Trainer`` saves a checkpoint at the final step when a save strategy
    is set). Training state (optimizer/scheduler/rng) is not copied.
    """
    import shutil

    ckpt = latest_checkpoint(out_dir)
    if ckpt is None:
        return None
    dest = Path(last_dir)
    dest.mkdir(parents=True, exist_ok=True)
    for name in select_adapter_files(os.listdir(ckpt)):
        src = Path(ckpt) / name
        if src.is_dir():
            shutil.copytree(src, dest / name, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dest / name)
    return ckpt


def main():
    if not HAVE_TRAINING_DEPS:
        raise SystemExit(
            "transformers/peft/torch are not installed — this entry point "
            "runs on GPU training instances only (config assembly and tests "
            "work without them: python3 scripts/test_train_hwr_lora.py)")
    from transformers import (AutoProcessor, Qwen2_5_VLForConditionalGeneration,
                              Trainer, TrainingArguments)
    from peft import LoraConfig, get_peft_model

    model_id = env_setting("MODEL", DEFAULT_MODEL)
    data_dir = Path(os.path.expanduser(env_setting("DATA", DEFAULT_DATA)))
    out_dir = os.path.expanduser(env_setting("OUT", DEFAULT_OUT))
    save_total_limit = int(env_setting("SAVE_TOTAL_LIMIT",
                                       str(DEFAULT_SAVE_TOTAL_LIMIT)))

    processor = AutoProcessor.from_pretrained(
        model_id, min_pixels=56 * 56, max_pixels=1024 * 1024)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(**build_lora_kwargs()))
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    train_ds = CensusCrops(data_dir / "train.jsonl", augment=True)
    val_ds = CensusCrops(data_dir / "val.jsonl", augment=False)

    args = TrainingArguments(**build_training_kwargs(
        out_dir, save_total_limit=save_total_limit))
    trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                      eval_dataset=val_ds, data_collator=Collator(processor))
    trainer.train(resume_from_checkpoint=any(Path(out_dir).glob("checkpoint-*")))

    # load_best_model_at_end reloaded the eval_loss-best checkpoint into
    # memory before train() returned — save it under an explicit name.
    outputs = output_dirs(out_dir)
    trainer.save_model(outputs["best"])
    processor.save_pretrained(outputs["best"])
    last_ckpt = snapshot_last_adapter(out_dir, outputs["last"])
    if last_ckpt is not None:
        processor.save_pretrained(outputs["last"])

    manifest = build_manifest(
        metric_for_best_model=args.metric_for_best_model,
        best_metric=trainer.state.best_metric,
        best_model_checkpoint=trainer.state.best_model_checkpoint,
        trainer_final_step=trainer.state.global_step,
        last_checkpoint=last_ckpt,
        outputs=outputs)
    write_manifest(outputs["manifest"], manifest)
    hashed = write_artifact_hashes(out_dir, outputs["sha256_manifest"])

    best = manifest["outputs"]["best"]
    last = manifest["outputs"]["last"]
    print(f"TRAINING COMPLETE: {out_dir}")
    print(f"BEST adapter: {best['dir']} (step {best['global_step']}, "
          f"{manifest['metric_for_best_model']}={best['metric_value']}, "
          f"from {best['source_checkpoint']})")
    print(f"LAST adapter: {last['dir']} (step {last['global_step']}, "
          f"from {last['source_checkpoint']})")
    print(f"SHA-256 manifest: {outputs['sha256_manifest']} ({len(hashed)} files)")
    print(EVAL_LOSS_CAVEAT)


if __name__ == "__main__":
    main()

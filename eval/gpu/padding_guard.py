"""Harness guards from the exp1 padding postmortem (censusapi#66).

Right-padded batched generation on a decoder-only model resumes decoding from
pad positions, so every sequence shorter than its batch max returns an empty
string — silently. exp1's published numbers shipped that way and reproduced
exactly on rerun. Two guards, both cheap enough to be unconditional:

  enforce_left_padding(processor_or_tokenizer)
      Force padding_side='left' and fail loudly if it does not stick. Call
      immediately after loading any processor/tokenizer, even for batch-size-1
      harnesses — the guard is what makes future batching safe.

  check_empty_rate(preds, label="", max_frac=0.34)
      The smoke test that would have caught #66: a large empty-prediction
      fraction is a harness smell, not a model result. Raises unless
      CENSUS_EVAL_ALLOW_EMPTY=1 (set it only after reading raw predictions
      and confirming the empties are genuine model behavior — record why).
"""
import os


def enforce_left_padding(processor_or_tokenizer):
    tok = getattr(processor_or_tokenizer, "tokenizer", processor_or_tokenizer)
    if tok is None or not hasattr(tok, "padding_side"):
        raise RuntimeError(
            "padding_guard: no tokenizer with padding_side found — cannot "
            "guarantee left padding for batched generation (censusapi#66)")
    tok.padding_side = "left"
    if tok.padding_side != "left":
        raise RuntimeError(
            f"padding_guard: padding_side is {tok.padding_side!r} after "
            "forcing 'left' (censusapi#66)")
    return processor_or_tokenizer


def check_empty_rate(preds, label="", max_frac=0.34):
    vals = list(preds.values()) if isinstance(preds, dict) else list(preds)
    if not vals:
        return
    empties = sum(1 for p in vals if not str(p).strip())
    frac = empties / len(vals)
    if frac > max_frac and os.environ.get("CENSUS_EVAL_ALLOW_EMPTY") != "1":
        raise RuntimeError(
            f"padding_guard: {empties}/{len(vals)} empty predictions "
            f"({frac:.0%}) on {label or 'benchmark'} — suspect the harness "
            "before the model (padding_side? truncation? prompt template?). "
            "Read the raw predictions; if the empties are genuinely the "
            "model's output, rerun with CENSUS_EVAL_ALLOW_EMPTY=1 and record "
            "the reason. See censusapi#66.")

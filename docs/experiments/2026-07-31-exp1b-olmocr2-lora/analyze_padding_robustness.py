#!/usr/bin/env python3
"""Offline padding-robustness analysis for censusapi#69.

Mines the seven committed right/left-padding eval JSONs in this directory
(no GPU, no network, no ML dependencies -- stdlib only) and prints every
table used by ``padding-robustness-analysis.md``. Run from anywhere:

    python3 docs/experiments/2026-07-31-exp1b-olmocr2-lora/analyze_padding_robustness.py

Arms from *other* experiment directories (later register entries: X3, X4,
X6, ...) join the same report through ``--arms``, which reads a small JSON
manifest of extra arm specs (adapter label + per-side eval JSON paths,
resolved relative to the manifest) and renders them with this script's own
table generator in section 10:

    python3 docs/experiments/2026-07-31-exp1b-olmocr2-lora/analyze_padding_robustness.py \
        --arms docs/experiments/2026-08-02-exp2-x3-olmocr2-lora/x3_arms.json

Every quantitative claim in the analysis doc is regenerable from this
script's stdout. Deterministic: pure JSON -> arithmetic, no sampling.

Unit tests (synthetic fixtures, no real JSONs needed):

    python3 docs/experiments/2026-07-31-exp1b-olmocr2-lora/test_analyze_padding_robustness.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))

# An arm spec is the 5-tuple (label, model, padding, path, top-level key).
# ``path`` is either a bare filename resolved against the report directory
# (the base arms below) or an absolute path (extension arms resolved from
# their manifest's directory -- see load_arm_manifest).
ARM_FIELDS = ("label", "model", "padding", "path", "key")

# The seven committed JSONs of this directory -- ten arms.
# eval_results_1b*.json each carry two arms (base + exp1b lora).
BASE_ARM_SPECS = [
    ("exp1/right", "exp1", "right", "eval_exp1_rightpad.json", "exp1_rightpad_generic"),
    ("exp1/left", "exp1", "left", "eval_exp1_leftpad.json", "exp1_leftpad_generic"),
    ("exp1b/right", "exp1b", "right", "eval_results_1b.json", "lora_generic"),
    ("exp1b/left", "exp1b", "left", "eval_results_1b_leftpad.json", "lora_generic"),
    ("base/right", "base", "right", "eval_results_1b.json", "base_generic"),
    ("base/left", "base", "left", "eval_results_1b_leftpad.json", "base_generic"),
    ("base/left-diag", "base", "left", "diag_leftpad.json", "base_generic"),
    ("exp1b/left-diag", "exp1b", "left", "diag_leftpad.json", "final_leftpad_generic"),
    ("ckpt4500/right", "ckpt4500", "right", "diag_KEEP-checkpoint-4500.json",
     "KEEP-checkpoint-4500_generic"),
    ("ckpt6000/right", "ckpt6000", "right", "diag_KEEP-checkpoint-6000.json",
     "KEEP-checkpoint-6000_generic"),
]

# The live arm table: the base arms plus whatever ``--arms`` manifests (or a
# direct register_arms() call from another experiment's script) contribute.
# Mutated in place by register_arms/reset_arms so importers keep one view.
ARM_SPECS = list(BASE_ARM_SPECS)

# Registered extension groups: [(group label, [arm spec, ...]), ...] in
# registration order. Section 10 renders one sub-report per group.
EXTENSION_GROUPS = []

BENCHMARKS = ["snippets", "cells", "census_hwr_test"]

# Eval harness constant (eval_exp1b_v2.py: BATCH = 32 for the generic arm).
GENERIC_BATCH = 32


# ---------------------------------------------------------------------------
# Arm extension mechanism (censusapi#84)
# ---------------------------------------------------------------------------

def normalize_arm_spec(spec, base_dir=None):
    """Validate one arm spec -> canonical (label, model, padding, path, key).

    Accepts either a mapping (manifest JSON form; ``label`` optional and
    defaulted to ``model/padding``) or any 5-element sequence. A relative
    ``path`` is resolved against *base_dir* when one is given, so a manifest
    may name its eval JSONs relative to itself.
    """
    if isinstance(spec, dict):
        unknown = sorted(set(spec) - set(ARM_FIELDS))
        if unknown:
            raise ValueError(f"arm spec has unknown field(s) {unknown}; "
                             f"allowed: {list(ARM_FIELDS)}")
        missing = [f for f in ("model", "padding", "path", "key") if f not in spec]
        if missing:
            raise ValueError(f"arm spec missing required field(s) {missing}")
        model, padding = spec["model"], spec["padding"]
        path, key = spec["path"], spec["key"]
        label = spec.get("label") or f"{model}/{padding}"
    else:
        values = tuple(spec)
        if len(values) != len(ARM_FIELDS):
            raise ValueError(f"arm spec must have {len(ARM_FIELDS)} fields "
                             f"{list(ARM_FIELDS)}, got {len(values)}: {values!r}")
        label, model, padding, path, key = values
    for name, value in zip(ARM_FIELDS, (label, model, padding, path, key)):
        if not isinstance(value, str) or not value:
            raise ValueError(f"arm spec field {name!r} must be a nonempty "
                             f"string, got {value!r}")
    if padding not in ("left", "right"):
        raise ValueError(f"arm spec {label!r}: padding must be 'left' or "
                         f"'right', got {padding!r}")
    if base_dir is not None and not os.path.isabs(path):
        path = os.path.normpath(os.path.join(base_dir, path))
    return (label, model, padding, path, key)


def register_arms(specs, base_dir=None, target=None):
    """Validate *specs* and append them to the live arm table (in place).

    Returns the normalized specs. Rejects duplicate labels -- two arms with
    the same label would silently overwrite each other in ``load_arms``.
    All specs are validated before any is appended (no partial registration).
    """
    table = ARM_SPECS if target is None else target
    normalized = [normalize_arm_spec(s, base_dir) for s in specs]
    seen = {a[0] for a in table}
    for spec in normalized:
        if spec[0] in seen:
            raise ValueError(f"duplicate arm label {spec[0]!r}")
        seen.add(spec[0])
    table.extend(normalized)
    return normalized


def reset_arms():
    """Restore the live arm table to the base arms (drops all extensions)."""
    ARM_SPECS[:] = list(BASE_ARM_SPECS)
    EXTENSION_GROUPS[:] = []


def load_arm_manifest(path):
    """Read an arm manifest -> (group label, [normalized arm spec, ...]).

    Manifest schema (JSON object):

        {"group": "X3 + X5 (2026-08-02)",
         "arms": [{"model": "x3-last", "padding": "left",
                   "path": "eval_x3_last_leftpad.json",
                   "key": "x3_last_generic"}, ...]}

    Arm ``path`` values are resolved relative to the manifest's own directory,
    so a manifest lives beside the eval JSONs it declares.
    """
    with open(path) as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or not isinstance(data.get("arms"), list):
        raise ValueError(f"{path}: manifest must be a JSON object with an "
                         f"'arms' list")
    if not data["arms"]:
        raise ValueError(f"{path}: manifest declares no arms")
    base_dir = os.path.dirname(os.path.abspath(path))
    specs = [normalize_arm_spec(s, base_dir) for s in data["arms"]]
    group = data.get("group") or os.path.basename(path)
    return group, specs


def register_manifest(path):
    """Load an arm manifest and register it as an extension group."""
    group, specs = load_arm_manifest(path)
    register_arms(specs)
    EXTENSION_GROUPS.append((group, specs))
    return group, specs


def arm_index(specs):
    """{(model, padding): label} over *specs*, first spec wins.

    First-wins keeps the canonical arms ahead of the replication diag arms
    (``base/left`` before ``base/left-diag``).
    """
    index = {}
    for label, model, padding, _path, _key in specs:
        index.setdefault((model, padding), label)
    return index


def paired_models(specs):
    """Models in *specs* that have both a left and a right arm, in order."""
    index = arm_index(specs)
    out = []
    for _label, model, _padding, _path, _key in specs:
        if model not in out and (model, "left") in index and (model, "right") in index:
            out.append(model)
    return out


def common_dir(specs):
    """The directory every spec's path lives in, or None if they differ."""
    dirs = {os.path.dirname(path) for _l, _m, _p, path, _k in specs}
    return dirs.pop() if len(dirs) == 1 else None


def display_path(path, directory):
    """Report-friendly path: relative to the report directory when possible."""
    if not os.path.isabs(path):
        return path
    try:
        return os.path.relpath(path, directory)
    except ValueError:  # different drive on Windows
        return path


# ---------------------------------------------------------------------------
# Harness-identical normalization (copied from eval_exp1b_v2.py::norm)
# ---------------------------------------------------------------------------

def norm(s):
    """Byte-for-byte the harness's normalizer (eval_exp1b_v2.py line 85-87)."""
    return " ".join(str(s).replace(",", " ").replace("(X)", "").split()).lower().rstrip(".!,)")


def keep(rec):
    """The harness's 'near' criterion: edit distance <= 1."""
    return rec["edit"] <= 1


# ---------------------------------------------------------------------------
# Loading / joining
# ---------------------------------------------------------------------------

def load_arms(directory, specs=None):
    """Load all arms -> {label: {bench: [detail records]}} (order preserved).

    Relative arm paths resolve against *directory*; absolute ones (extension
    arms, already resolved against their manifest) are used as-is.
    """
    arms = {}
    for label, _model, _pad, path, key in (ARM_SPECS if specs is None else specs):
        with open(os.path.join(directory, path)) as fh:
            data = json.load(fh)
        arms[label] = {b: v["details"] for b, v in data[key].items()}
    return arms


def join_items(arms, bench):
    """Join per-item records across every arm that scored *bench*.

    Returns (images, {label: {image: record}}). Fails loudly (ValueError) if
    any arm is missing items present in another arm, or holds extras --
    silent drops would corrupt every downstream cross-tab.
    """
    per_arm = {}
    ref_images = None
    ref_label = None
    for label, benches in arms.items():
        if bench not in benches:
            continue  # diag files legitimately lack census_hwr_test
        details = benches[bench]
        images = [d["image"] for d in details]
        dup = [i for i, c in Counter(images).items() if c > 1]
        if dup:
            raise ValueError(f"{label}/{bench}: duplicate image keys {dup[:5]}")
        if ref_images is None:
            ref_images, ref_label = images, label
        elif set(images) != set(ref_images):
            missing = sorted(set(ref_images) - set(images))[:5]
            extra = sorted(set(images) - set(ref_images))[:5]
            raise ValueError(
                f"{label}/{bench} item set differs from {ref_label}: "
                f"missing {missing} extra {extra}")
        per_arm[label] = {d["image"]: d for d in details}
    if ref_images is None:
        raise ValueError(f"no arm scored benchmark {bench!r}")
    return ref_images, per_arm


# ---------------------------------------------------------------------------
# Error morphology
# ---------------------------------------------------------------------------

def classify(rec):
    """Classify one prediction record.

    empty            -- pred is empty/whitespace-only (the right-pad signature)
    exact            -- edit == 0
    near_miss        -- edit == 1 (still 'kept' by the harness)
    truncated_prefix -- nonempty proper prefix of the truth, edit >= 2
    corrupted        -- everything else (nonempty, edit >= 2, not a prefix)
    """
    pred = rec["pred"].strip()
    if not pred:
        return "empty"
    if rec["edit"] == 0:
        return "exact"
    if rec["edit"] == 1:
        return "near_miss"
    npred, ntruth = norm(pred), norm(rec["truth"])
    if npred and npred != ntruth and ntruth.startswith(npred):
        return "truncated_prefix"
    return "corrupted"


MORPH_ORDER = ["empty", "exact", "near_miss", "truncated_prefix", "corrupted"]


def morphology_counts(records):
    c = Counter(classify(r) for r in records)
    return {k: c.get(k, 0) for k in MORPH_ORDER}


def empty_but_kept(records):
    """Records where pred is empty yet edit<=1 (truth of length <=1).

    A scoring artifact: on single-character truths (e.g. education grade '0')
    an empty prediction is one deletion away and counts as 'near'. These
    inflate right-padded keep counts.
    """
    return [r for r in records if classify(r) == "empty" and keep(r)]


def short_truth_images(images, per_arm, max_len=1):
    """Images whose normalized truth is at most *max_len* characters.

    This is the population that makes ``empty_but_kept`` possible: an empty
    prediction is exactly len(norm(truth)) edits from the truth, so on a
    <=1-character truth it still scores edit<=1 and counts as 'near'. Every
    empty-but-kept record is therefore drawn from this set.

    Truths are a property of the item, not the arm, so every arm must agree --
    fails loudly (ValueError) if they do not, since a silent disagreement would
    make the reported count arm-dependent.
    """
    out = []
    for img in images:
        lens = {len(norm(recs[img]["truth"])) for recs in per_arm.values()}
        if len(lens) > 1:
            raise ValueError(
                f"{img}: arms disagree on truth length {sorted(lens)}")
        if lens.pop() <= max_len:
            out.append(img)
    return out


def strict_keep(rec):
    """X2 'strict keep': edit<=1 AND a nonempty prediction.

    The keep criterion with the empty-but-kept scoring artifact excluded: an
    empty prediction one deletion from a single-character truth still scores
    edit<=1 but reflects no model output at all, so it must not count toward a
    robustness metric.
    """
    return keep(rec) and classify(rec) != "empty"


def x2_delta(left_records, right_records):
    """X2 robustness metric for one adapter x benchmark (register entry X2):
    right-minus-left strict-keep delta, in items and percentage points.

    0 = fully padding-robust; more negative = more right-pad brittle.
    """
    n = len(left_records)
    if len(right_records) != n:
        raise ValueError(
            f"arm size mismatch: left n={n} right n={len(right_records)}")
    kl = sum(1 for r in left_records if strict_keep(r))
    kr = sum(1 for r in right_records if strict_keep(r))
    return {"n": n, "left_strict": kl, "right_strict": kr,
            "delta": kr - kl, "delta_pp": 100.0 * (kr - kl) / n}


# ---------------------------------------------------------------------------
# Statistics (stdlib implementations)
# ---------------------------------------------------------------------------

def point_biserial(flags, values):
    """Point-biserial correlation = Pearson r of a 0/1 flag vs a value."""
    if len(flags) != len(values):
        raise ValueError("length mismatch")
    n = len(flags)
    if n < 2:
        raise ValueError("need >= 2 observations")
    mx = statistics.fmean(flags)
    my = statistics.fmean(values)
    sxy = sum((x - mx) * (y - my) for x, y in zip(flags, values))
    sxx = sum((x - mx) ** 2 for x in flags)
    syy = sum((y - my) ** 2 for y in values)
    if sxx == 0 or syy == 0:
        raise ValueError("zero variance")
    return sxy / math.sqrt(sxx * syy)


def rankdata(values):
    """Average ranks (1-based) with ties, as in the Mann-Whitney U test."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def mann_whitney(xs, ys):
    """Two-sided Mann-Whitney U with tie-corrected normal approximation.

    Returns dict with U (for xs), z, p (two-sided), and the rank-biserial
    effect size r = 2*U/(n1*n2) - 1  (positive => xs stochastically larger).
    """
    n1, n2 = len(xs), len(ys)
    if n1 == 0 or n2 == 0:
        raise ValueError("empty group")
    combined = list(xs) + list(ys)
    ranks = rankdata(combined)
    r1 = sum(ranks[:n1])
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    n = n1 + n2
    tie_counts = Counter(combined).values()
    tie_term = sum(t ** 3 - t for t in tie_counts)
    var = n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1.0)))
    if var <= 0:
        raise ValueError("degenerate variance (all values tied)")
    # continuity correction toward the mean
    z = (u1 - mu - (0.5 if u1 > mu else -0.5 if u1 < mu else 0.0)) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2.0))
    rb = 2.0 * u1 / (n1 * n2) - 1.0
    return {"U": u1, "z": z, "p": p, "rank_biserial": rb}


# ---------------------------------------------------------------------------
# Field typing
# ---------------------------------------------------------------------------

_CELL_FIELD = re.compile(r"^L\d+C\d+_(.+)\.jpg$")
_CENSUS_FIELD = re.compile(r"_([a-z]+)_row_\d+\.jpg$")
_SURNAME_STYLE = re.compile(r"^\d+_\d+_\d+\.jpg$")


def field_of(image, bench):
    """Field type inferable from the image filename.

    snippets: all surname crops. cells: L42C7_name.jpg -> 'name'. census:
    surname-style '004952479_00034_23.jpg' -> 'surname'; 1940 crops
    'm-t0627-...-_edu_row_15.jpg' -> 'edu' / 'occ' / 'ind'.
    """
    if bench == "snippets":
        return "surname"
    if bench == "cells":
        m = _CELL_FIELD.match(image)
        return m.group(1) if m else "unknown"
    if _SURNAME_STYLE.match(image):
        return "surname"
    m = _CENSUS_FIELD.search(image)
    return m.group(1) if m else "unknown"


# ---------------------------------------------------------------------------
# Cross-tabulation
# ---------------------------------------------------------------------------

def crosstab(images, arm_a, arm_b):
    """2x2 keep/lose cross-tab of arm_a vs arm_b over joined items.

    Returns {'both_keep': [...], 'a_only': [...], 'b_only': [...],
             'neither': [...]} of image keys (order = benchmark order).
    """
    out = {"both_keep": [], "a_only": [], "b_only": [], "neither": []}
    for img in images:
        ka, kb = keep(arm_a[img]), keep(arm_b[img])
        if ka and kb:
            out["both_keep"].append(img)
        elif ka:
            out["a_only"].append(img)
        elif kb:
            out["b_only"].append(img)
        else:
            out["neither"].append(img)
    return out


def batch_empty_profile(records, batch_size=GENERIC_BATCH):
    """Empties per consecutive generation batch (harness batches in order)."""
    counts = []
    for i in range(0, len(records), batch_size):
        chunk = records[i:i + batch_size]
        counts.append(sum(1 for r in chunk if classify(r) == "empty"))
    return counts


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def pct(k, n):
    return f"{100.0 * k / n:.1f}%"


def fmt_row(cells, widths=None):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def print_table(header, rows):
    print(fmt_row(header))
    print("|" + "|".join("---" for _ in header) + "|")
    for r in rows:
        print(fmt_row(r))
    print()


def section(title):
    print(f"\n## {title}\n")


def report(directory):
    arms = load_arms(directory)
    joined = {b: join_items(arms, b) for b in BENCHMARKS}

    # ---- 1. headline keep table -------------------------------------------
    section("1. Keep (edit<=1) per arm x benchmark")
    rows = []
    for label, _m, _p, path, _k in ARM_SPECS:
        r = []
        for b in BENCHMARKS:
            if b not in arms[label]:
                r.append("--")
                continue
            det = arms[label][b]
            k = sum(1 for d in det if keep(d))
            e = sum(1 for d in det if d["edit"] == 0)
            r.append(f"{k}/{len(det)} ({pct(k, len(det))}), exact {e}")
        rows.append([label, display_path(path, directory)] + r)
    print_table(["arm", "file"] + BENCHMARKS, rows)

    print("Issue-headline verification (snippets edit<=1):")
    for label in ["exp1/right", "exp1/left", "exp1b/right", "exp1b/left"]:
        det = arms[label]["snippets"]
        k = sum(1 for d in det if keep(d))
        print(f"  {label}: {k}/{len(det)} = {pct(k, len(det))}")

    # ---- 2. morphology ----------------------------------------------------
    section("2. Error morphology per arm x benchmark")
    rows = []
    for label, _m, _p, _f, _k in ARM_SPECS:
        for b in BENCHMARKS:
            if b not in arms[label]:
                continue
            det = arms[label][b]
            mc = morphology_counts(det)
            ebk = len(empty_but_kept(det))
            rows.append([f"{label}", b, len(det)] + [mc[c] for c in MORPH_ORDER] + [ebk])
    print_table(["arm", "benchmark", "n"] + MORPH_ORDER + ["empty_but_kept"], rows)
    print("`empty_but_kept` = empty predictions that STILL score edit<=1 because the\n"
          "truth is a single character (e.g. education grade '0') -- a scoring artifact\n"
          "that inflates right-padded keep counts.\n")

    print("Short-truth population backing that artifact (normalized truth length <=1;\n"
          "an empty prediction is 1 deletion from a 1-char truth, so it still scores\n"
          "edit<=1). Truths are per item, not per arm, so one count per benchmark:")
    short_by_bench = {}
    for b in BENCHMARKS:
        images_b, per_arm_b = joined[b]
        short_by_bench[b] = len(short_truth_images(images_b, per_arm_b))
        print(f"  {b}: {short_by_bench[b]} of {len(images_b)} truths have "
              f"normalized length <=1 "
              f"({pct(short_by_bench[b], len(images_b))})")
    print()

    print("Per-arm overlap with that population -- what fraction of the <=1-char\n"
          "truths each arm actually turned into an empty-but-kept artifact:")
    rows = []
    for label, _m, _p, _f, _k in ARM_SPECS:
        for b in BENCHMARKS:
            if b not in arms[label]:
                continue
            ebk = len(empty_but_kept(arms[label][b]))
            ns = short_by_bench[b]
            rows.append([label, b, ns, ebk, pct(ebk, ns) if ns else "n/a"])
    print_table(["arm", "benchmark", "truths len<=1", "empty_but_kept",
                 "share of len<=1 truths"], rows)

    print("Representative right-pad failures (exp1b snippets, first 5 empties) with the\n"
          "same items under exp1 right-pad (graceful degradation) as contrast:")
    images, per_arm = joined["snippets"]
    shown = 0
    for img in images:
        r1b = per_arm["exp1b/right"][img]
        if classify(r1b) == "empty" and shown < 5:
            r1 = per_arm["exp1/right"][img]
            print(f"  {img}: truth={r1b['truth']!r} exp1b/right={r1b['pred']!r} "
                  f"exp1/right={r1['pred']!r} exp1b/left={per_arm['exp1b/left'][img]['pred']!r}")
            shown += 1
    print()

    # ---- 3. per-item loss/keep cross-tabs ---------------------------------
    section("3. Per-item keep/lose cross-tabs (joined by image filename)")
    pairs = [
        ("exp1b/left", "exp1b/right", "exp1b: left vs right"),
        ("exp1/left", "exp1/right", "exp1: left vs right"),
        ("base/left", "base/right", "base: left vs right"),
        ("exp1/right", "exp1b/right", "right-pad: exp1 vs exp1b"),
        ("exp1/left", "exp1b/left", "left-pad: exp1 vs exp1b"),
    ]
    for b in BENCHMARKS:
        images, per_arm = joined[b]
        rows = []
        for a_label, b_label, name in pairs:
            if a_label not in per_arm or b_label not in per_arm:
                continue
            ct = crosstab(images, per_arm[a_label], per_arm[b_label])
            rows.append([name, len(ct["both_keep"]), len(ct["a_only"]),
                         len(ct["b_only"]), len(ct["neither"])])
        print(f"### {b} (n={len(images)})\n")
        print_table(["pair (A vs B)", "both keep", "A only", "B only", "neither"], rows)

    # snippets: name the items exp1 keeps right-padded that exp1b loses
    images, per_arm = joined["snippets"]
    ct = crosstab(images, per_arm["exp1/right"], per_arm["exp1b/right"])
    print("Snippets kept by exp1/right but lost by exp1b/right "
          f"({len(ct['a_only'])} items):")
    for img in ct["a_only"]:
        a, bb = per_arm["exp1/right"][img], per_arm["exp1b/right"][img]
        print(f"  {img}: truth={a['truth']!r} exp1/right={a['pred']!r} "
              f"exp1b/right={bb['pred']!r} ({classify(bb)})")
    ct2 = crosstab(images, per_arm["exp1b/right"], per_arm["exp1/right"])
    print(f"Snippets kept by exp1b/right but lost by exp1/right: {len(ct2['a_only'])}")
    print()

    # how many of exp1b's right-pad losses (vs its own left arm) are empties?
    for b in BENCHMARKS:
        images, per_arm = joined[b]
        ct = crosstab(images, per_arm["exp1b/left"], per_arm["exp1b/right"])
        lost = ct["a_only"]
        n_empty = sum(1 for img in lost if classify(per_arm["exp1b/right"][img]) == "empty")
        print(f"exp1b {b}: {len(lost)} items kept left-padded but lost right-padded; "
              f"{n_empty} of those right-pad preds are empty "
              f"({pct(n_empty, len(lost)) if lost else 'n/a'})")
    print()

    # ---- 4. census field breakdown ----------------------------------------
    section("4. census_hwr_test field breakdown (from filenames)")
    images, per_arm = joined["census_hwr_test"]
    fields = sorted({field_of(i, "census_hwr_test") for i in images})
    field_n = Counter(field_of(i, "census_hwr_test") for i in images)
    rows = []
    for label in ["exp1/right", "exp1b/right", "base/right",
                  "exp1/left", "exp1b/left", "base/left"]:
        for f in fields:
            recs = [per_arm[label][i] for i in images
                    if field_of(i, "census_hwr_test") == f]
            k = sum(1 for r in recs if keep(r))
            e = sum(1 for r in recs if classify(r) == "empty")
            tl = statistics.fmean(len(norm(r["truth"])) for r in recs)
            rows.append([label, f, len(recs), f"{k} ({pct(k, len(recs))})",
                         f"{e} ({pct(e, len(recs))})", f"{tl:.2f}"])
    print_table(["arm", "field", "n", "keep", "empty preds", "mean truth len"], rows)
    print(f"Field sizes: {dict(sorted(field_n.items()))}\n")

    # ---- 5. truth-length vs emptiness statistics --------------------------
    section("5. Truth length vs right-pad emptiness (point-biserial + Mann-Whitney)")
    rows = []
    for label in ["exp1b/right", "base/right", "exp1/right"]:
        for scope in ["all", "surname-only"]:
            recs = [per_arm[label][i] for i in images
                    if scope == "all" or field_of(i, "census_hwr_test") == "surname"]
            flags = [1 if classify(r) == "empty" else 0 for r in recs]
            lens = [len(norm(r["truth"])) for r in recs]
            n1 = sum(flags)
            if n1 == 0 or n1 == len(flags):
                rows.append([label, scope, len(recs), n1, "--", "--", "--", "--", "--"])
                continue
            r_pb = point_biserial(flags, lens)
            le = [l for f, l in zip(flags, lens) if f]
            ln = [l for f, l in zip(flags, lens) if not f]
            mw = mann_whitney(le, ln)
            rows.append([label, scope, len(recs), n1,
                         f"{statistics.fmean(le):.2f}", f"{statistics.fmean(ln):.2f}",
                         f"{r_pb:+.3f}", f"{mw['z']:+.2f} (p={mw['p']:.2e})",
                         f"{mw['rank_biserial']:+.3f}"])
    print_table(["arm", "scope", "n", "n empty", "mean len (empty)",
                 "mean len (non-empty)", "point-biserial r", "MWU z (p, 2-sided)",
                 "rank-biserial"], rows)
    print("Negative r / rank-biserial = empty predictions fall on SHORTER truths.\n"
          "surname-only rows de-confound the field mix (edu truths are mostly the\n"
          "single digit '0', which dominates the short-truth pool).\n")

    # snippets truth-length contrast for exp1b/right (n=30; descriptive only)
    s_images, s_arm = joined["snippets"]
    recs = [s_arm["exp1b/right"][i] for i in s_images]
    le = [len(norm(r["truth"])) for r in recs if classify(r) == "empty"]
    ln = [len(norm(r["truth"])) for r in recs if classify(r) != "empty"]
    print(f"exp1b/right snippets (descriptive, n=30): mean truth len "
          f"empty={statistics.fmean(le):.2f} (n={len(le)}) vs "
          f"non-empty={statistics.fmean(ln):.2f} (n={len(ln)})\n")

    # ---- 6. batch-structure probe -----------------------------------------
    section(f"6. Empties per generation batch (batch size {GENERIC_BATCH}, "
            "census_hwr_test, right-pad arms)")
    rows = []
    for label in ["exp1b/right", "base/right", "exp1/right"]:
        det = arms[label]["census_hwr_test"]
        prof = batch_empty_profile(det)
        rows.append([label, len(prof), f"{statistics.fmean(prof):.1f}",
                     min(prof), max(prof),
                     sum(1 for c in prof if c == GENERIC_BATCH),
                     sum(1 for c in prof if c == 0)])
    print_table(["arm", "batches", "mean empties/batch", "min", "max",
                 "all-empty batches", "zero-empty batches"], rows)
    print("The harness batches items in details-array order (eval_exp1b_v2.py\n"
          "run_model), so consecutive 32-item windows reconstruct the actual\n"
          "generation batches. Every batch mixing empties with non-empties shows\n"
          "the failure is per-item (padded-length-dependent), not per-batch.\n")

    # ---- 7. checkpoint trajectory -----------------------------------------
    section("7. Checkpoint trajectory under right-padding (snippets + cells)")
    rows = []
    for label in ["base/right", "ckpt4500/right", "ckpt6000/right", "exp1b/right",
                  "exp1b/left"]:
        r = [label]
        for b in ["snippets", "cells"]:
            det = arms[label][b]
            k = sum(1 for d in det if keep(d))
            e = sum(1 for d in det if classify(d) == "empty")
            r.append(f"keep {k}/{len(det)} ({pct(k, len(det))}), {e} empty")
        rows.append(r)
    print_table(["arm", "snippets", "cells"], rows)
    print("ASYMMETRY (stated per #69 curation): checkpoints 4500/6000 were scored\n"
          "under RIGHT padding only -- no left-pad checkpoint data exists, so the\n"
          "trajectory of correct-protocol quality across training is not measurable\n"
          "offline; only the trajectory of right-pad brittleness is.\n")

    # step -> epoch mapping from trainer_state.json (offline, stdlib)
    ts_path = os.path.join(directory, "trainer_state.json")
    if os.path.exists(ts_path):
        with open(ts_path) as fh:
            ts = json.load(fh)
        total = ts["global_step"]
        epochs = ts["num_train_epochs"]
        steps_per_epoch = total / epochs
        print(f"Step->epoch mapping (trainer_state.json: {total} steps, "
              f"{epochs} epochs, ~{steps_per_epoch:.0f} steps/epoch):")
        for step in (4500, 6000, total):
            print(f"  step {step} = epoch {step / steps_per_epoch:.2f}")
        print("Both measured checkpoints fall AFTER the 1-epoch boundary "
              f"(step ~{steps_per_epoch:.0f}). No epoch-1 checkpoint was scored, so\n"
              "'brittle from the start of training' vs 'brittleness emerged during\n"
              "epoch 1' is NOT distinguishable from the committed data.\n")

    # ---- 8. replication check ---------------------------------------------
    section("8. Replication: diag_leftpad.json vs eval_results_1b_leftpad.json")
    for a_label, b_label in [("base/left", "base/left-diag"),
                             ("exp1b/left", "exp1b/left-diag")]:
        for b in ["snippets", "cells"]:
            images_b, per_arm_b = joined[b]
            agree = sum(1 for i in images_b
                        if per_arm_b[a_label][i]["pred"] == per_arm_b[b_label][i]["pred"])
            print(f"  {a_label} vs {b_label} on {b}: identical predictions "
                  f"{agree}/{len(images_b)}")
    print("\nTwo independent left-pad runs of the same arms produce these agreement\n"
          "rates under greedy decoding -- a determinism/replication check.\n")

    # ---- 9. X2 robustness metric ------------------------------------------
    section("9. X2 robustness metric: right-minus-left strict-keep delta "
            "(empty-but-kept excluded)")
    rows = []
    for model in ["exp1", "exp1b", "base"]:
        for b in BENCHMARKS:
            images_b, per_arm_b = joined[b]
            left = [per_arm_b[f"{model}/left"][i] for i in images_b]
            right = [per_arm_b[f"{model}/right"][i] for i in images_b]
            d = x2_delta(left, right)
            raw_l = sum(1 for r in left if keep(r))
            raw_r = sum(1 for r in right if keep(r))
            rows.append([
                model, b, d["n"],
                f"{d['left_strict']} ({pct(d['left_strict'], d['n'])})",
                f"{d['right_strict']} ({pct(d['right_strict'], d['n'])})",
                d["delta"], f"{d['delta_pp']:+.1f}",
                f"{raw_r - raw_l:+d} ({100.0 * (raw_r - raw_l) / d['n']:+.1f})",
            ])
    print_table(["adapter", "benchmark", "n", "left strict keep",
                 "right strict keep", "delta (items)", "delta (pp)",
                 "raw keep delta (items, pp)"], rows)
    print("strict keep = edit<=1 AND nonempty prediction; delta = right - left.\n"
          "0 pp = fully padding-robust, more negative = more right-pad brittle.\n"
          "The 'raw' column keeps the empty-but-kept artifact for contrast --\n"
          "on census it understates every adapter's brittleness (467/424/330\n"
          "artifact keeps for exp1/exp1b/base right-pad, section 2).\n"
          "ckpt4500/ckpt6000 have no left-pad arms and their weights were not\n"
          "retained (X1 infeasible), so no X2 delta is computable for them.\n")

    # ---- 10. registered extension arms ------------------------------------
    report_extension_arms(directory, arms, joined)


def x2_row(joined, model, index=None, benchmarks=None):
    """{benchmark: x2_delta(...)} for one model over the joined item sets.

    *index* is an ``arm_index`` mapping (defaults to the live arm table);
    benchmarks the model's arms did not score are simply absent from the
    result, so callers render them as "--".
    """
    index = arm_index(ARM_SPECS) if index is None else index
    out = {}
    for b in (BENCHMARKS if benchmarks is None else benchmarks):
        images_b, per_arm_b = joined[b]
        left_label, right_label = index[(model, "left")], index[(model, "right")]
        if left_label not in per_arm_b or right_label not in per_arm_b:
            continue
        out[b] = x2_delta([per_arm_b[left_label][i] for i in images_b],
                          [per_arm_b[right_label][i] for i in images_b])
    return out


def report_extension_arms(directory, arms, joined, groups=None):
    """Section 10: the same tables as sections 1/2/9, for extension arms.

    Renders one sub-report per registered extension group (``--arms``
    manifest): keep table, empty-prediction morphology, and the X2
    right-minus-left strict-keep delta with the base adapters as reference
    rows -- so a later register entry (X3/X4/X6) is a data declaration, not
    a hand-maintained addendum.
    """
    groups = EXTENSION_GROUPS if groups is None else groups
    if not groups:
        return
    section("10. Registered extension arms (--arms manifests)")
    base_models = paired_models(BASE_ARM_SPECS)
    for group, specs in groups:
        print(f"### {group}\n")
        common = common_dir(specs)
        if common:
            print(f"Arm source dir: {display_path(common, directory)}\n")

        print("Keep (harness keep = edit<=1; exact-match count in brackets):\n")
        rows = []
        for label, model, padding, path, _key in specs:
            cells = []
            for b in BENCHMARKS:
                if b not in arms[label]:
                    cells.append("--")
                    continue
                det = arms[label][b]
                k = sum(1 for d in det if keep(d))
                e = sum(1 for d in det if d["edit"] == 0)
                cells.append(f"{k}/{len(det)} ({pct(k, len(det))}) [{e}]")
            file_cell = (os.path.basename(path) if common
                         else display_path(path, directory))
            rows.append([model, padding, file_cell] + cells)
        print_table(["adapter", "pad", "file"] + BENCHMARKS, rows)

        print("Empty predictions (the #66 failure mode):\n")
        rows = []
        for label, model, padding, _path, _key in specs:
            cells = []
            for b in BENCHMARKS:
                if b not in arms[label]:
                    cells.append("--")
                    continue
                det = arms[label][b]
                cells.append(f"{sum(1 for d in det if classify(d) == 'empty')}"
                             f"/{len(det)}")
            rows.append([model, padding] + cells)
        print_table(["adapter", "pad"] + BENCHMARKS, rows)

        print("X2 metric: right-minus-left strict-keep delta (pp), with the\n"
              "base adapters (section 9) as reference rows:\n")
        header = ["adapter"] + [f"{b} (pp)" for b in BENCHMARKS] + \
                 ["census right strict keep"]
        rows = []
        index = arm_index(list(specs) + list(ARM_SPECS))
        models = paired_models(specs) + base_models
        for model in models:
            deltas = x2_row(joined, model, index)
            cells = [f"{deltas[b]['delta_pp']:+.1f}" if b in deltas else "--"
                     for b in BENCHMARKS]
            census = deltas.get("census_hwr_test")
            cells.append(
                f"{census['right_strict']} "
                f"({pct(census['right_strict'], census['n'])})"
                if census else "--")
            rows.append([model] + cells)
        print_table(header, rows)
    print("Extension arms are declared in JSON manifests and rendered by this\n"
          "script's own table generator (censusapi#84) -- the tables above are\n"
          "regenerated, not hand-maintained.\n")


def extension_report(directory=HERE, groups=None):
    """Section 10 on its own (loads + joins every registered arm first).

    The entry point another experiment directory's script uses to print its
    own arms through this analyzer -- see
    ``../2026-08-02-exp2-x3-olmocr2-lora/x3_padding_tables.py``.
    """
    arms = load_arms(directory)
    joined = {b: join_items(arms, b) for b in BENCHMARKS}
    report_extension_arms(directory, arms, joined, groups)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default=HERE,
                    help="directory containing the seven eval JSONs "
                         "(default: this script's directory)")
    ap.add_argument("--arms", action="append", default=[], metavar="MANIFEST",
                    help="JSON manifest of extra arm specs to include as an "
                         "extension group in section 10 (repeatable)")
    args = ap.parse_args(argv)
    for manifest in args.arms:
        register_manifest(manifest)
    print("# Padding-robustness offline analysis (censusapi#69)")
    print(f"# source dir: {os.path.relpath(args.dir, os.getcwd())}")
    for group, specs in EXTENSION_GROUPS:
        print(f"# extension arms: {group} ({len(specs)} arms)")
    report(args.dir)


if __name__ == "__main__":
    main()

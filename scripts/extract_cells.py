#!/usr/bin/env python3
"""Extract real bordered cell crops from a transcribed ED into a benchmark set.

Two consumers, one extractor:

  * **#64** — the raw-cells benchmark currently rests on n=13, wide enough that
    "barely works" and "fine" both sit inside the interval. This emits a
    stratified, seeded sample of crops for hand-labelling, spanning word fields,
    digit fields and single-character fields as #64's acceptance asks.
  * **local inference benchmarking** — `local_infer_bench.py` needs a realistic
    workload, meaning the actual bordered crops the pipeline escalates, not
    pre-segmented de-bordered snippets.

Crops are cut from the *raw* frame using the crop box recorded on each cell row,
and the frame is located by hashing rather than by filename, so a crop can never
be silently taken from the wrong image.

IMPORTANT — `pipeline_text` in the manifest is the pipeline's own Tier-2 read,
NOT ground truth. It is carried so a labeller can see what the model said, and
so a scoring run can be assembled without a second parquet read. Grading against
it measures self-consistency, not accuracy. `truth` is emitted empty for a human
to fill in.

Usage:
  python3 scripts/extract_cells.py \
      --ed data/derived/1940/il/livingston-county/53-51 \
      --raw data/raw/1940/il/livingston-county/53-51 \
      --out eval/gpu/benchmarks/cells-expanded --n 200
"""
import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

# Cell rows carry the crop box the pipeline actually used; re-deriving it from
# the layout template would risk drifting from what was transcribed.
BOX = ("crop_x0", "crop_y0", "crop_x1", "crop_y1")


def index_frames_by_sha(raw_dir):
    """Map SHA-256 -> path. Cells reference their source image by hash, which is
    what makes a crop provably from the frame that was read."""
    out = {}
    for p in sorted(Path(raw_dir).glob("*.jpg")):
        out[hashlib.sha256(p.read_bytes()).hexdigest()] = p
    if not out:
        sys.exit(f"no .jpg frames under {raw_dir}")
    return out


def stratified_sample(rows, n, seed):
    """Round-robin across column_type so single-character columns (yes_no, enum)
    cannot crowd out the person_name/place cells, which are both the rarest and
    the ones a name index actually needs."""
    buckets = collections.defaultdict(list)
    for r in rows:
        buckets[r["column_type"] or "unknown"].append(r)
    rng = random.Random(seed)
    for v in buckets.values():
        rng.shuffle(v)

    picked, order = [], sorted(buckets)
    while len(picked) < n and any(buckets[k] for k in order):
        for k in order:
            if buckets[k] and len(picked) < n:
                picked.append(buckets[k].pop())
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ed", required=True, help="derived ED dir holding cells.parquet")
    ap.add_argument("--raw", required=True, help="dir of raw frames for that ED")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=64, help="default names the issue it serves")
    ap.add_argument("--min-tier", type=int, default=2,
                    help="2 = only cells that escalated, i.e. the real Tier-2 workload")
    ap.add_argument("--pad", type=int, default=0,
                    help="extra px around the recorded box (0 keeps the pipeline's own crop)")
    args = ap.parse_args()

    cells = pq.read_table(Path(args.ed) / "cells.parquet").to_pylist()
    rows = [r for r in cells
            if r["transcribed"] and (r["tier"] or 0) >= args.min_tier
            and all(r[b] is not None for b in BOX)]
    if not rows:
        sys.exit("no transcribed cells at the requested tier")

    picked = stratified_sample(rows, args.n, args.seed)
    frames = index_frames_by_sha(args.raw)

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    cache, manifest = {}, []

    for r in picked:
        src = frames.get(r["image_sha256"])
        if src is None:
            # A missing frame means the parquet and data/raw have diverged;
            # skipping silently would produce a benchmark with invisible holes.
            sys.exit(f"cell {r['cell_id']}: no frame on disk with sha "
                     f"{r['image_sha256'][:12]}… — parquet and data/raw disagree")
        if src not in cache:
            cache[src] = Image.open(src).convert("RGB")
        img = cache[src]

        x0, y0, x1, y1 = (r[b] for b in BOX)
        if args.pad:
            x0, y0 = max(0, x0 - args.pad), max(0, y0 - args.pad)
            x1, y1 = min(img.width, x1 + args.pad), min(img.height, y1 + args.pad)

        name = f"{r['frame']}_{r['cell_id']}.png".replace("/", "_")
        img.crop((x0, y0, x1, y1)).save(out / "images" / name)

        manifest.append({
            "image": name,
            "truth": "",                       # for a human to fill in
            "pipeline_text": r["text"],        # NOT truth — see module docstring
            "pipeline_confidence": r["confidence"],
            "pipeline_tier": r["tier"],
            "cell_id": r["cell_id"],
            "frame": r["frame"], "side": r["side"], "line": r["line"],
            "column_name": r["column_name"], "column_type": r["column_type"],
            "column_group": r["column_group"],
            "crop_px": [x0, y0, x1, y1],
            "source_sha256": r["image_sha256"],
        })

    meta = {
        "ed": Path(args.ed).name,
        "n": len(manifest),
        "seed": args.seed,
        "min_tier": args.min_tier,
        "pad": args.pad,
        "pool_size": len(rows),
        "by_column_type": dict(collections.Counter(m["column_type"] for m in manifest)),
        "note": "pipeline_text is a Tier-2 read, not ground truth; truth is blank by design",
    }
    (out / "manifest.json").write_text(json.dumps({"meta": meta, "cells": manifest}, indent=2))

    print(f"wrote {len(manifest)} crops to {out}/images")
    print(f"pool: {len(rows)} escalated cells; by column_type: {meta['by_column_type']}")


if __name__ == "__main__":
    main()

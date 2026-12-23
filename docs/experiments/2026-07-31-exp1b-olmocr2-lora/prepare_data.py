"""Prepare CENSUS-HWR training data for the olmOCR-2 LoRA (Experiment 1, censusapi#58).

Reads the extracted CENSUS-HWR tsv metadata, filters by label confidence,
samples ~200k crops stratified across field types, and writes train/val jsonl
records of {"image": <abs path>, "text": <label>, "kind": <field type>}.

Column layout is auto-detected from the tsv header (the dataset ships
metadata.tsv / train.tsv / test.tsv variants; we only assume there is an image
path column, a label column, and optionally a confidence column).
"""
import argparse, csv, json, random, sys
from pathlib import Path

def sniff_columns(header):
    cols = {h.lower().strip(): i for i, h in enumerate(header)}
    def find(*names):
        for n in names:
            if n in cols:
                return cols[n]
        return None
    img = find("image", "image_path", "path", "filename", "file", "img")
    lab = find("label", "text", "transcription", "word", "gt")
    conf = find("confidence", "conf", "score", "label_confidence")
    kind = find("kind", "type", "field", "field_type", "category", "split")
    return img, lab, conf, kind

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", required=True)
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target", type=int, default=200_000)
    ap.add_argument("--val", type=int, default=2_000)
    ap.add_argument("--min-conf", type=float, default=None,
                    help="explicit confidence floor; default = raise floor until <= target rows remain")
    ap.add_argument("--seed", type=int, default=40)  # issue number :)
    args = ap.parse_args()

    root = Path(args.image_root)
    rows = []
    with open(args.tsv, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)
        img_i, lab_i, conf_i, kind_i = sniff_columns(header)
        if img_i is None or lab_i is None:
            # headerless fallback: assume col0=path col1=label (col2=conf if numeric)
            f.seek(0)
            reader = csv.reader(f, delimiter="\t")
            img_i, lab_i = 0, 1
            conf_i = 2
            kind_i = None
            probe = next(reader)
            try:
                float(probe[2])
            except (IndexError, ValueError):
                conf_i = None
            f.seek(0)
            reader = csv.reader(f, delimiter="\t")
        for r in reader:
            if len(r) <= max(img_i, lab_i):
                continue
            path, label = r[img_i].strip(), r[lab_i].strip()
            if not path or not label:
                continue
            conf = None
            if conf_i is not None and len(r) > conf_i:
                try:
                    conf = float(r[conf_i])
                except ValueError:
                    conf = None
            kind = r[kind_i].strip() if (kind_i is not None and len(r) > kind_i) else infer_kind(path)
            rows.append((path, label, conf, kind))

    print(f"parsed {len(rows)} rows; kinds: {sorted({k for *_, k in rows})[:10]}")
    have_conf = sum(1 for *_, c, _k in [(a, b, c, k) for a, b, c, k in rows] if c is not None)
    print(f"rows with confidence: {have_conf}")

    rng = random.Random(args.seed)
    if args.min_conf is not None:
        kept = [r for r in rows if r[2] is None or r[2] >= args.min_conf]
    elif have_conf > len(rows) * 0.5:
        # raise the floor in steps until we're near target (confidence-filtered per spec)
        kept = rows
        for floor in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95):
            cand = [r for r in rows if r[2] is not None and r[2] >= floor]
            if len(cand) >= args.target:
                kept = cand
            else:
                break
        print(f"confidence floor chosen leaves {len(kept)} rows")
    else:
        kept = rows

    # stratified sample: cap any one kind at 60% of target so surnames don't drown the rest
    by_kind = {}
    for r in kept:
        by_kind.setdefault(r[3], []).append(r)
    for v in by_kind.values():
        rng.shuffle(v)
    target = min(args.target, len(kept))
    cap = int(target * 0.6)
    sample = []
    # round-robin drain, respecting per-kind cap
    order = sorted(by_kind, key=lambda k: -len(by_kind[k]))
    taken = {k: 0 for k in order}
    while len(sample) < target:
        progressed = False
        for k in order:
            if taken[k] < min(len(by_kind[k]), cap) and len(sample) < target:
                sample.append(by_kind[k][taken[k]])
                taken[k] += 1
                progressed = True
        if not progressed:
            break
    rng.shuffle(sample)
    print(f"sampled {len(sample)}: " + ", ".join(f"{k}={taken[k]}" for k in order))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    val, train = sample[: args.val], sample[args.val :]
    missing = 0
    for name, chunk in (("train", train), ("val", val)):
        with open(out / f"{name}.jsonl", "w") as f:
            for path, label, conf, kind in chunk:
                p = root / path
                if not p.exists():
                    missing += 1
                    continue
                f.write(json.dumps({"image": str(p), "text": label, "kind": kind}) + "\n")
    print(f"wrote {out}/train.jsonl + val.jsonl; missing image files: {missing}")
    if missing > len(sample) * 0.05:
        sys.exit("ERROR: >5% of sampled images missing — image root is wrong")

def infer_kind(path):
    p = path.lower()
    for k in ("surname", "edu", "occ", "ind", "given", "name"):
        if k in p:
            return k
    return "unknown"

if __name__ == "__main__":
    main()

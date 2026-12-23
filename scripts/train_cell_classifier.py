#!/usr/bin/env python3
"""Train/evaluate a small closed-vocabulary classifier on raw 1940 cells.

One CNN shared by every closed-vocabulary column, conditioned on the column, with
its output masked to that column's legal answers plus "blank". Labels are the
pipeline's own Tier-2 API reads ("silver" labels), so:

  * every score here is AGREEMENT with those reads, not accuracy; and
  * folds are split by page, never by cell, but all pages come from one ED --
    nothing here measures transfer to another enumerator's handwriting.

  python scripts/train_cell_classifier.py --out report.json

Needs torch, numpy, Pillow, pyarrow (torch is deliberately not in
pipeline/requirements.txt).
"""
import argparse
import collections
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import codes  # noqa: E402

BLANK, OTHER = "", "<other>"
H, W = 64, 160
RELATION = ("Head", "Wife", "Son", "Daughter")
GRADES = ("None",) + tuple("12345678") + tuple(f"H-{i}" for i in range(1, 5)) + tuple(
    f"C-{i}" for i in range(1, 6))


def vocabulary(column):
    """Legal answers for a column this model covers, or None."""
    if column == "relationship_to_head":
        return RELATION + (OTHER,)
    if column == "highest_grade_completed":
        return GRADES
    marks = codes.MARK_CODES.get(column)
    if marks is None:
        return None
    return tuple(dict.fromkeys(codes.normalise_mark(column, m)[0] for m in marks))


def label_for(column, text):
    """Map a Tier-2 read onto the vocabulary; None = unusable as a label."""
    text = (text or "").strip()
    if not text:
        return BLANK
    vocab = vocabulary(column)
    if column == "relationship_to_head":
        word = re.sub(r"[^a-z]", "", text.casefold())
        return next((v for v in RELATION if v.casefold() == word), OTHER if word else None)
    if column == "highest_grade_completed":
        t = re.sub(r"[\s.]", "", text).upper()
        t = re.sub(r"^([HC])-?(\d)$", r"\1-\2", t)
        return next((v for v in vocab if v.upper() == t), None)
    value, plausible = codes.normalise_mark(column, text)
    return value if plausible == 1.0 and value in vocab else None


def load_cells(ed_dir, raw_dir, second_dir=None):
    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image

    frames = {hashlib.sha256(p.read_bytes()).hexdigest(): p for p in raw_dir.glob("*.jpg")}
    rows, dropped = collections.defaultdict(list), collections.Counter()
    second = {}
    if second_dir:
        for r in pq.read_table(second_dir / "cells.parquet").to_pylist():
            if r["tier"] == 2:
                second[r["frame"], r["cell_id"]] = r["text"]
    for r in pq.read_table(ed_dir / "cells.parquet").to_pylist():
        if r["tier"] != 2 or vocabulary(r["column_name"]) is None:
            continue
        y = label_for(r["column_name"], r["text"])
        if y is None:
            dropped[r["column_name"]] += 1
            continue
        agreed = not second_dir or (
            (r["frame"], r["cell_id"]) in second
            and label_for(r["column_name"], second[r["frame"], r["cell_id"]]) == y)
        rows[r["image_sha256"]].append((r, y, agreed))
    meta, images = [], []
    for sha, cells in rows.items():
        page = Image.open(frames[sha]).convert("L")  # KeyError = wrong/missing frame
        for r, y, agreed in cells:
            crop = page.crop((r["crop_x0"], r["crop_y0"], r["crop_x1"], r["crop_y1"]))
            k = min(W / crop.width, H / crop.height)
            crop = crop.resize((max(1, round(crop.width * k)), max(1, round(crop.height * k))),
                               Image.BILINEAR)
            a = np.asarray(crop, np.float32)
            a = np.clip(a / max(np.percentile(a, 85), 1), 0, 1.2)
            canvas = np.ones((H, W), np.float32)
            canvas[(H - a.shape[0]) // 2:, (W - a.shape[1]) // 2:][:a.shape[0], :a.shape[1]] = a
            images.append(canvas)
            meta.append(dict(frame=r["frame"], cell=r["cell_id"], column=r["column_name"], y=y,
                             conf=r["confidence"], agreed=agreed))
    return meta, np.stack(images), dropped


def build_model(n_columns, n_classes):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            # Stride-2 stem: strokes are ~4 px wide at this scale, and full-resolution
            # convolutions were most of the step time.
            layers, c = [nn.Conv2d(1, 32, 5, stride=2, padding=2), nn.BatchNorm2d(32),
                         nn.ReLU()], 32
            for out in (64, 128, 192):
                layers += [nn.Conv2d(c, out, 3, padding=1), nn.BatchNorm2d(out), nn.ReLU(),
                           nn.Conv2d(out, out, 3, padding=1), nn.BatchNorm2d(out), nn.ReLU(),
                           nn.MaxPool2d(2)]
                c = out
            self.trunk = nn.Sequential(*layers)
            self.column = nn.Embedding(n_columns, 32)
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(192 * 2 * 5 + 32, 256),
                                      nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, n_classes))

        def forward(self, x, col, mask):
            f = nn.functional.avg_pool2d(self.trunk(x), 2).flatten(1)
            return self.head(torch.cat([f, self.column(col)], 1)).masked_fill(~mask, -1e4)

    return Net()


def augment(x):
    import torch
    n = x.shape[0]
    th = torch.zeros(n, 2, 3, device=x.device)
    s = 1 + (torch.rand(n, device=x.device) - .5) * .25
    th[:, 0, 0] = s
    th[:, 1, 1] = s * (1 + (torch.rand(n, device=x.device) - .5) * .15)
    th[:, 0, 1] = (torch.rand(n, device=x.device) - .5) * .3
    th[:, :, 2] = (torch.rand(n, 2, device=x.device) - .5) * .2
    g = torch.nn.functional.affine_grid(th, x.shape, align_corners=False)
    x = torch.nn.functional.grid_sample(x, g, padding_mode="border", align_corners=False)
    return x * (1 + (torch.rand(n, 1, 1, 1, device=x.device) - .5) * .2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ed = "1940/il/livingston-county/53-51"
    ap.add_argument("--ed", type=Path, default=ROOT / "data/derived" / ed)
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw" / ed)
    ap.add_argument("--second", type=Path,
                    help="another reader's output dir: train only on cells where both agree")
    ap.add_argument("--truth", type=Path, help="blind labels to score held-out predictions on")
    ap.add_argument("--test-ed", type=Path,
                    help="hold out this other ED instead of cross-validating by page")
    ap.add_argument("--test-raw", type=Path, help="frames for --test-ed")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import numpy as np
    import torch
    torch.manual_seed(0)
    np.random.seed(0)
    dev = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    meta, x, dropped = load_cells(a.ed, a.raw, a.second)
    n_train = len(meta)
    if a.test_ed:
        more, more_x, _ = load_cells(a.test_ed, a.test_raw)
        meta, x = meta + more, np.concatenate([x, more_x])
    columns = sorted({m["column"] for m in meta})
    classes = [BLANK] + sorted({v for c in columns for v in vocabulary(c)})
    ci = {c: i for i, c in enumerate(classes)}
    masks = torch.zeros(len(columns), len(classes), dtype=torch.bool)
    for i, c in enumerate(columns):
        masks[i, [ci[v] for v in (BLANK,) + vocabulary(c)]] = True
    masks = masks.to(dev)
    X = torch.tensor(1 - x, device=dev)[:, None]
    C = torch.tensor([columns.index(m["column"]) for m in meta], device=dev)
    Y = torch.tensor([ci[m["y"]] for m in meta], device=dev)
    pages = sorted({m["frame"] for m in meta})
    fold = np.array([pages.index(m["frame"]) % a.folds for m in meta])
    if a.test_ed:  # fold 0 = the other ED; fold 1 is trained on and never scored
        a.folds, fold = 1, (np.arange(len(meta)) < n_train).astype(int)
    agreed = np.array([m["agreed"] for m in meta])
    if a.second:
        print(f"readers agree on {agreed.mean():.1%} of cells; training on those only")
    print(f"{len(meta)} cells, {len(pages)} pages, {len(columns)} columns, "
          f"{sum(dropped.values())} unusable labels, load {time.time() - t0:.0f}s", flush=True)

    pred, conf = np.zeros(len(meta), int), np.zeros(len(meta))
    majority = np.zeros(len(meta), int)
    for f in range(a.folds):
        tr = torch.tensor(np.where((fold != f) & agreed)[0], device=dev)
        te = np.where(fold == f)[0]
        for c in range(len(columns)):
            sel = Y[tr][C[tr] == c]
            majority[te[(C[te] == c).cpu().numpy()]] = (
                torch.bincount(sel, minlength=len(classes)).argmax().item() if len(sel) else 0)
        # Balance classes within a column (sqrt-inverse frequency).
        key = C[tr] * len(classes) + Y[tr]
        freq = torch.bincount(key, minlength=len(columns) * len(classes)).float()[key]
        weight = (freq.max() / freq).sqrt().clamp(max=8).cpu()
        model = build_model(len(columns), len(classes)).to(dev)
        steps = a.epochs * (len(tr) // 128)
        opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=.05)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
        t1 = time.time()
        for _ in range(steps):
            b = tr[torch.multinomial(weight, 128).to(dev)]
            loss = torch.nn.functional.cross_entropy(
                model(augment(X[b]), C[b], masks[C[b]]), Y[b], label_smoothing=.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            for i in range(0, len(te), 512):
                j = te[i:i + 512]
                p = model(X[j], C[j], masks[C[j]]).softmax(1).max(1)
                pred[j], conf[j] = p.indices.cpu().numpy(), p.values.cpu().numpy()
        print(f"fold {f}: agreement {(pred[te] == Y[te].cpu().numpy()).mean():.4f} "
              f"loss {loss.item():.3f} {time.time() - t1:.0f}s", flush=True)

    y, col = Y.cpu().numpy(), C.cpu().numpy()
    ok = pred == y
    report = {}
    print(f"{'column':34}{'n':>5}{'major':>7}{'model':>7}{'macroR':>7}{'cov@.95':>8}{'agr@.95':>8}")
    scored = fold < a.folds
    groups = [("ALL", np.where(scored)[0])]
    if a.second and not a.test_ed:
        groups.append(("ALL, readers agree", np.where(agreed)[0]))
    for name, idx in groups + [
            (c, np.where((col == i) & scored)[0]) for i, c in enumerate(columns)]:
        if not len(idx):
            continue
        hi = idx[conf[idx] >= .95]
        rec = [ok[idx][y[idx] == k].mean() for k in np.unique(y[idx])]
        r = dict(n=len(idx), majority=float((majority[idx] == y[idx]).mean()),
                 model=float(ok[idx].mean()), macro_recall=float(np.mean(rec)),
                 coverage_95=len(hi) / len(idx), agreement_95=float(ok[hi].mean()) if len(hi) else None)
        report[name] = r
        print(f"{name:34}{r['n']:5}{r['majority']:7.3f}{r['model']:7.3f}{r['macro_recall']:7.3f}"
              f"{r['coverage_95']:8.3f}{r['agreement_95'] or 0:8.3f}")
    cells = [dict(m, pred=classes[p], model_conf=round(float(q), 4))
             for m, p, q, s in zip(meta, pred, conf, scored) if s]
    if a.truth:
        truth = {(t["frame"], t["cell"]): t["truth"] for t in json.loads(a.truth.read_text())["cells"]}
        hit = [c for c in cells if (c["frame"], c["cell"]) in truth]
        good = [c["pred"] == truth[c["frame"], c["cell"]] for c in hit]
        sure = [g for c, g in zip(hit, good) if c["model_conf"] >= .95]
        report["blind_truth"] = dict(n=len(hit), of=len(truth), correct=sum(good),
                                     n_95=len(sure), correct_95=sum(sure))
        print("blind truth:", report["blind_truth"])
    a.out.write_text(json.dumps(dict(folds=a.folds, epochs=a.epochs, dropped=dropped,
                                     report=report, cells=cells), indent=1) + "\n")


if __name__ == "__main__":
    main()

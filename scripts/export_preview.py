#!/usr/bin/env python3
"""Build the site's search preview for one district from pipeline output.

Writes one JSON file, one CSV file and one image strip per schedule page. Only the
name, relationship, sex, age and birthplace columns are exported.

    python scripts/export_preview.py --reads DIR [--also DIR ...] --out site/public/preview/il-53-51

``--reads`` supplies the reading shown. Each ``--also`` is an earlier reading of the
same pages, used only as extra spellings to search.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("name", "relationship", "sex", "age", "place_of_birth")
#: Schedule column -> exported field.
COLUMNS = {
    "name": "name",
    "relationship_to_head": "relationship",
    "sex": "sex",
    "age_at_last_birthday": "age",
    "place_of_birth": "place_of_birth",
}
FIRST, LAST = "name", "age"
STRIP_WIDTH = 900
ROOM = 0.6  # paper kept above the first and below the last row, in row heights

SHORT_NAMES = {"wm", "ed", "al", "jo"}
NOT_FAMILY = ("hired", "boarder", "lodger", "keeper", "servant", "help")


def clean(text: Optional[str]) -> str:
    """Drop the informant mark, ditto marks, dashes and stray punctuation."""
    text = re.sub(r"\(\s*[xX]\s*\)|[^A-Za-z.' -]", " ", text or "")
    words = [w.strip("-.'") for w in text.split()]
    words = [w.capitalize() if w.isupper() and len(w) > 2 else w for w in words]
    return " ".join(w for w in words if w)


def _full(word: str) -> bool:
    return len(word) > 2 or word.lower() in SHORT_NAMES


def split_name(text: str, relationship: str, family: str, first_on_page: bool) -> Tuple[Optional[str], str]:
    """``(surname, given)``; surname is ``None`` when the row does not write one.

    A head's row starts with the surname. Relatives usually have only given names,
    except on a page's first line or when the surname differs from the head's.
    """
    words = clean(text).split()
    relation = clean(relationship).lower()
    if len(words) < 2:
        return (words[0], "") if words and relation == "head" else (None, " ".join(words))
    # "Alta S" is a given name and initial, whatever the relationship column was read as.
    if family and len(words) == 2 and re.fullmatch(r"[A-Za-z](\.?[A-Za-z])?", words[1]) and not _full(words[1]) and words[1].lower() not in SHORT_NAMES:
        return None, " ".join(words)
    take = 2 if words[0].lower() in {"mc", "mac", "de", "van", "von", "la", "le"} and len(words) > 2 else 1
    surname, given = " ".join(words[:take]), " ".join(words[take:])
    surname = re.sub(r"^(Mc|Mac) ", r"\1", surname)
    if relation == "head":
        return surname, given
    if family and difflib.SequenceMatcher(None, words[0].lower(), family.lower()).ratio() >= 0.7:
        return surname, given
    close = not re.search(r"\b(in|law)\b", relation) and re.search(r"wife|son\b|daughter", relation)
    if words[0].lower() == words[1].lower():
        return None, " ".join(words[1:])
    marked = re.match(r"\s*[-—–\"]", text or "")
    if not marked and _full(words[0]) and _full(words[1]) and (first_on_page or not close or len(words) > 2):
        return surname, given
    return None, " ".join(words)


def resolve(rows: Sequence[dict]) -> List[dict]:
    """Attach ``surname``, ``given`` and ``inferred`` to rows in census order."""
    family, out, page = "", [], None
    for row in rows:
        surname, given = split_name(row["name"], row["relationship"], family, row["frame"] != page)
        page = row["frame"]
        out.append({**row, "surname": surname or family, "given": given, "inferred": surname is None})
        if surname and not any(w in (row["relationship"] or "").lower() for w in NOT_FAMILY):
            family = surname
    return out


def tidy(field: str, value: Optional[str]) -> str:
    value = clean(value) if field != "age" else re.sub(r"[^0-9/ ]", "", value or "").strip()
    if field == "sex":
        return value.upper() if value.upper() in {"M", "F"} else ""
    return value[:1].upper() + value[1:].lower() if field == "relationship" else value


def load(directory: Path):
    import pyarrow.parquet as pq  # noqa: PLC0415 - optional dependency

    rows, boxes = {}, {}
    for r in pq.read_table(directory / "cells.parquet").to_pylist():
        if r["supplementary"] or r["column_name"] not in COLUMNS:
            continue
        key, field = (r["frame"], r["line"]), COLUMNS[r["column_name"]]
        rows.setdefault(key, {"frame": r["frame"], "line": r["line"]})[field] = r["text"] or ""
        boxes[key + (field,)] = tuple(r[c] for c in ("crop_x0", "crop_y0", "crop_x1", "crop_y1"))
        if field == "name":
            rows[key]["confidence"] = round(float(r["confidence"] or 0), 2)
    keep = [rows[k] for k in sorted(rows) if clean(rows[k]["name"])]
    keep = [r for r in keep if any(tidy(f, r[f]) for f in ("relationship", "sex", "age"))]
    return resolve(keep), boxes


def strip_for(image, boxes, frame: str, lines: Sequence[int]):
    """The page's name-to-age columns, and where each line sits in it (0 to 1)."""
    from PIL import Image  # noqa: PLC0415 - optional dependency

    first = {n: boxes[frame, n, FIRST] for n in lines}
    last = {n: boxes[frame, n, LAST] for n in lines}
    height = sum(b[3] - b[1] for b in first.values()) / len(first)
    x0 = min(b[0] for b in first.values())
    x1 = max(b[2] for b in last.values())
    y0 = max(0, round(min(b[1] for b in first.values()) - ROOM * height))
    y1 = min(image.height, round(max(b[3] for b in first.values()) + ROOM * height))
    out = image.crop((x0, y0, x1, y1)).convert("L")
    out = out.resize((STRIP_WIDTH, round(out.height * STRIP_WIDTH / out.width)), Image.LANCZOS)
    middle = {n: round(((first[n][1] + first[n][3] + last[n][1] + last[n][3]) / 4 - y0) / (y1 - y0), 4) for n in lines}
    return out, middle, round(height / (y1 - y0), 5)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reads", type=Path, required=True)
    ap.add_argument("--also", type=Path, action="append", default=[])
    ap.add_argument("--manifest", type=Path, default=ROOT / "data/manifests/il-53-51.json")
    ap.add_argument("--images", type=Path, required=True, help="folder holding the page images")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    from PIL import Image  # noqa: PLC0415 - optional dependency

    manifest = json.loads(a.manifest.read_text())
    people, boxes = load(a.reads)
    others = [{(p["frame"], p["line"]): p for p in load(d)[0]} for d in a.also]
    a.out.mkdir(parents=True, exist_ok=True)

    pages, records = [], []
    for entry in manifest["images"]:
        if entry["kind"] != "schedule":
            continue
        frame = entry["filename"].rsplit("-", 1)[1].split(".")[0]
        if not any(p["frame"] == frame for p in people):
            continue
        lines = sorted({n for f, n, c in boxes if f == frame and c == FIRST})
        strip, middle, row = strip_for(Image.open(a.images / entry["filename"]), boxes, frame, lines)
        strip.save(a.out / f"{frame}.webp", quality=55, method=6)
        pages.append({
            "frame": frame, "image": f"{frame}.webp", "width": strip.width, "height": strip.height, "row": row,
            "source": f"{manifest['endpoint']}/{entry['key']}",
        })
        for p in (p for p in people if p["frame"] == frame):
            alternates = []
            for other in others:
                o = other.get((frame, p["line"]))
                if o:
                    for part in ("surname", "given"):
                        if o[part] and clean(o[part]).lower() != clean(p[part]).lower() and o[part] not in alternates:
                            alternates.append(o[part])
            records.append({
                "id": f"{frame}-{p['line']}", "page": len(pages) - 1, "line": p["line"], "y": middle[p["line"]],
                "surname": p["surname"], "given": p["given"], "inferred": p["inferred"],
                **{f: tidy(f, p[f]) for f in FIELDS[1:]}, "confidence": p["confidence"], "also": alternates,
            })
    meta = {"ed": manifest["ed"], "county": manifest["county"], "state": manifest["state_name"], "year": manifest["census_year"]}
    (a.out / "people.json").write_text(json.dumps({**meta, "pages": pages, "people": records}, ensure_ascii=False, separators=(",", ":")) + "\n")
    with open(a.out / "people.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ed", "frame", "line", "surname", "surname_inferred", "given", *FIELDS[1:], "name_confidence", "other_readings", "source_image"])
        for r in records:
            page = pages[r["page"]]
            writer.writerow([meta["ed"], page["frame"], r["line"], r["surname"], r["inferred"], r["given"], *(r[f] for f in FIELDS[1:]), r["confidence"], "; ".join(r["also"]), page["source"]])
    print(f"{len(records)} people, {len(pages)} pages -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

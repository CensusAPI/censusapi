#!/usr/bin/env python3
"""Fetch the 1940 census population-schedule images for one enumeration district (ED).

Source: the public NARA 1940 census bucket ``s3://nara-1940-census`` (region
``us-east-2``), read over anonymous HTTPS. No AWS CLI, no boto3, no credentials,
no third-party packages -- Python 3.9+ standard library only.

Two enumeration strategies (see ``docs/phase0.md``):

``index`` (default, preferred)
    ``metadata/json/<state>.json`` is a complete ED -> S3-key index published by
    NARA. One GET yields every schedule key for every ED in the state.

``crawl`` (fallback)
    Paginated ``ListObjectsV2`` walk of
    ``population-schedules/<state>/<county>/ed/<ed>/``. Used when the state index
    is missing or does not cover the requested ED. If ``--county`` is omitted the
    county slug is discovered by listing ``population-schedules/<state>/`` and
    probing each county for the ED prefix.

The fetch is idempotent: an image already on disk whose SHA256 matches the
recorded manifest hash is not re-downloaded, and the manifest file is only
rewritten when its content actually changes.

Examples
--------
    # Default: Livingston County, IL ED 53-51 (see docs/phase0.md for rationale)
    scripts/fetch_1940_ed.py

    # Explicit ED, custom output root
    scripts/fetch_1940_ed.py --ed 57-66 --out /tmp/census

    # Re-hash local files against the committed manifest (no network)
    scripts/fetch_1940_ed.py --ed 53-51 --verify

    # Exercise the crawler fallback and small-page pagination
    scripts/fetch_1940_ed.py --ed 53-51 --source crawl --page-size 7
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

TOOL = "scripts/fetch_1940_ed.py"
TOOL_VERSION = "1"
MANIFEST_SCHEMA = "censusapi/ed-image-manifest/v1"

DEFAULT_BUCKET = "nara-1940-census"
DEFAULT_REGION = "us-east-2"
DEFAULT_STATE = "il"
DEFAULT_ED = "53-51"

S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
USER_AGENT = "censusapi-fetch-1940-ed/1 (+https://github.com/CensusAPI/censusapi)"

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------- #
# HTTP helpers (anonymous, retried)
# --------------------------------------------------------------------------- #


def endpoint_for(bucket: str, region: str) -> str:
    """Virtual-hosted-style, region-specific endpoint (avoids a 301 redirect)."""
    return f"https://{bucket}.s3.{region}.amazonaws.com"


def http_get(url: str, retries: int = 4, timeout: int = 120) -> bytes:
    """GET ``url`` anonymously, retrying transient failures with backoff."""
    last: Optional[BaseException] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:  # noqa: PERF203 - retry loop
            # 4xx other than 429 will not fix themselves.
            if exc.code != 429 and 400 <= exc.code < 500:
                raise
            last = exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
        if attempt < retries - 1:
            time.sleep(2**attempt)
    raise RuntimeError(f"GET failed after {retries} attempts: {url} ({last})")


def s3_list(
    endpoint: str,
    prefix: str,
    delimiter: Optional[str] = None,
    page_size: Optional[int] = None,
) -> Tuple[List[Dict[str, object]], List[str]]:
    """List a bucket prefix via ``ListObjectsV2``, following every page.

    Returns ``(objects, common_prefixes)`` where each object is
    ``{"key", "size", "etag"}``. Bucket listings cap at 1000 keys per response,
    so the continuation token loop is mandatory, not optional -- an ED with more
    than 1000 pages, or a small ``--page-size``, would otherwise truncate.
    """
    objects: List[Dict[str, object]] = []
    common: List[str] = []
    token: Optional[str] = None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if delimiter:
            params["delimiter"] = delimiter
        if page_size:
            params["max-keys"] = str(page_size)
        if token:
            params["continuation-token"] = token
        body = http_get(f"{endpoint}/?{urllib.parse.urlencode(params)}")
        root = ET.fromstring(body)
        for node in root.findall(f"{S3_NS}Contents"):
            key = node.findtext(f"{S3_NS}Key") or ""
            if key.endswith("/"):
                continue  # directory placeholder object
            objects.append(
                {
                    "key": key,
                    "size": int(node.findtext(f"{S3_NS}Size") or 0),
                    "etag": (node.findtext(f"{S3_NS}ETag") or "").strip('"'),
                }
            )
        for node in root.findall(f"{S3_NS}CommonPrefixes"):
            value = node.findtext(f"{S3_NS}Prefix")
            if value:
                common.append(value)
        if (root.findtext(f"{S3_NS}IsTruncated") or "false").lower() != "true":
            return objects, common
        token = root.findtext(f"{S3_NS}NextContinuationToken")
        if not token:  # defensive: truncated but no token => stop rather than loop
            return objects, common


# --------------------------------------------------------------------------- #
# ED enumeration: index path
# --------------------------------------------------------------------------- #


def state_index_key(state: str) -> str:
    return f"metadata/json/{state}.json"


def load_state_index(
    endpoint: str, state: str, cache_path: Optional[str], refresh: bool = False
) -> Optional[dict]:
    """Load ``metadata/json/<state>.json``, caching it on disk (26 MB for IL).

    Returns ``None`` when the state has no published index (crawler fallback).
    """
    if cache_path and os.path.exists(cache_path) and not refresh:
        with open(cache_path, "rb") as handle:
            return json.loads(handle.read().decode("utf-8"))
    url = f"{endpoint}/{state_index_key(state)}"
    try:
        raw = http_get(url)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        tmp = f"{cache_path}.tmp"
        with open(tmp, "wb") as handle:
            handle.write(raw)
        os.replace(tmp, cache_path)
    return json.loads(raw.decode("utf-8"))


def iter_index_eds(index: dict) -> Iterator[Tuple[str, dict]]:
    """Yield ``(county_name, ed_summary_entry)`` for every ED in a state index."""
    for county in index.get("county", []) or []:
        name = county.get("name") or ""
        for entry in county.get("ed-summary", []) or []:
            yield name, entry


def find_ed_in_index(index: dict, ed: str) -> Optional[Tuple[str, dict]]:
    for county_name, entry in iter_index_eds(index):
        if (entry.get("ed") or "").upper() == ed.upper():
            return county_name, entry
    return None


# --------------------------------------------------------------------------- #
# ED enumeration: crawler fallback
# --------------------------------------------------------------------------- #


def ed_prefix(state: str, county_slug: str, ed: str) -> str:
    return f"population-schedules/{state}/{county_slug}/ed/{ed}/"


def list_county_slugs(endpoint: str, state: str, page_size: Optional[int] = None) -> List[str]:
    _, common = s3_list(
        endpoint, f"population-schedules/{state}/", delimiter="/", page_size=page_size
    )
    return [p.rstrip("/").rsplit("/", 1)[-1] for p in common]


def crawl_ed_keys(
    endpoint: str,
    state: str,
    ed: str,
    county_slug: Optional[str] = None,
    page_size: Optional[int] = None,
    verbose: bool = True,
) -> Tuple[Optional[str], List[Dict[str, object]]]:
    """Find an ED's schedule keys by prefix-walking ``population-schedules/``.

    When ``county_slug`` is unknown, probe every county in the state. 1940 ED ids
    are ``<county-number>-<ed-number>`` and unique within a state, so the first
    non-empty prefix is the answer.
    """
    candidates = [county_slug] if county_slug else list_county_slugs(endpoint, state, page_size)
    if not county_slug and verbose:
        print(f"  crawl: probing {len(candidates)} counties under {state}/ for ED {ed}")
    for slug in candidates:
        assert slug is not None
        objects, _ = s3_list(endpoint, ed_prefix(state, slug, ed), page_size=page_size)
        if objects:
            return slug, sorted(objects, key=lambda o: str(o["key"]))
    return None, []


# --------------------------------------------------------------------------- #
# Download + hashing
# --------------------------------------------------------------------------- #


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_image(
    endpoint: str,
    key: str,
    dest: str,
    known_sha256: Optional[str] = None,
    dry_run: bool = False,
) -> Tuple[str, int, str]:
    """Ensure ``key`` is present at ``dest``. Returns ``(status, bytes, sha256)``.

    ``status`` is ``"cached"`` (present and hash-verified), ``"downloaded"``,
    ``"rehashed"`` (present, no prior hash to compare against), or ``"planned"``
    under ``--dry-run``.
    """
    if os.path.exists(dest):
        actual = sha256_file(dest)
        size = os.path.getsize(dest)
        if known_sha256 is None:
            return "rehashed", size, actual
        if actual == known_sha256:
            return "cached", size, actual
        print(f"  ! hash mismatch on disk, re-downloading: {os.path.basename(dest)}")
    if dry_run:
        return "planned", 0, ""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    payload = http_get(f"{endpoint}/{urllib.parse.quote(key)}")
    tmp = f"{dest}.part"
    with open(tmp, "wb") as handle:
        handle.write(payload)
    os.replace(tmp, dest)
    return "downloaded", len(payload), hashlib.sha256(payload).hexdigest()


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #

_REQUIRED_TOP = (
    "schema",
    "census_year",
    "state",
    "ed",
    "county",
    "bucket",
    "region",
    "enumerated_via",
    "images",
)
_REQUIRED_IMAGE = ("key", "filename", "bytes", "sha256")


def validate_manifest(manifest: object) -> List[str]:
    """Return a list of schema violations (empty list == valid).

    Kept dependency-free and pure so ``scripts/test_fetch_1940_ed.py`` can
    exercise it without network access.
    """
    errors: List[str] = []
    if not isinstance(manifest, dict):
        return ["manifest must be a JSON object"]
    for field in _REQUIRED_TOP:
        if field not in manifest:
            errors.append(f"missing required field: {field}")
    if manifest.get("schema") not in (None, MANIFEST_SCHEMA):
        errors.append(f"unknown schema: {manifest.get('schema')!r}")
    if "census_year" in manifest and manifest["census_year"] != 1940:
        errors.append(f"census_year must be 1940, got {manifest['census_year']!r}")
    if manifest.get("enumerated_via") not in (None, "index", "crawl"):
        errors.append(f"enumerated_via must be 'index' or 'crawl', got {manifest.get('enumerated_via')!r}")

    images = manifest.get("images")
    if not isinstance(images, list):
        errors.append("images must be a list")
        return errors
    if not images:
        errors.append("images must not be empty")
    seen_keys = set()
    seen_names = set()
    for position, image in enumerate(images):
        label = f"images[{position}]"
        if not isinstance(image, dict):
            errors.append(f"{label} must be an object")
            continue
        for field in _REQUIRED_IMAGE:
            if field not in image:
                errors.append(f"{label} missing required field: {field}")
        digest = image.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64 or not all(
            c in "0123456789abcdef" for c in digest
        ):
            errors.append(f"{label}.sha256 must be 64 lowercase hex chars, got {digest!r}")
        size = image.get("bytes")
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            errors.append(f"{label}.bytes must be a positive int, got {size!r}")
        key = image.get("key")
        if isinstance(key, str):
            if key in seen_keys:
                errors.append(f"{label}.key duplicated: {key}")
            seen_keys.add(key)
        name = image.get("filename")
        if isinstance(name, str):
            if name in seen_names:
                errors.append(f"{label}.filename duplicated: {name}")
            seen_names.add(name)
    return errors


def _payload(manifest: dict) -> dict:
    """Manifest content excluding volatile timestamps (for change detection)."""
    return {k: v for k, v in manifest.items() if k not in ("created_at", "updated_at")}


def write_manifest(path: str, manifest: dict) -> str:
    """Write the manifest only if its content changed. Returns a status string.

    Timestamps are excluded from the comparison and carried over from the
    previous file so that a no-op re-fetch leaves the committed manifest
    byte-identical (idempotency requirement).
    """
    existing: Optional[dict] = None
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                existing = json.load(handle)
        except (OSError, json.JSONDecodeError):
            existing = None
    if isinstance(existing, dict) and _payload(existing) == _payload(manifest):
        return "unchanged"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest["created_at"] = (
        existing.get("created_at") if isinstance(existing, dict) and existing.get("created_at") else now
    )
    manifest["updated_at"] = now
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=False)
        handle.write("\n")
    os.replace(tmp, path)
    return "written" if existing is None else "updated"


def manifest_path(manifest_dir: str, state: str, ed: str, partial: bool = False) -> str:
    """``data/manifests/<state>-<ed>.json`` (``-partial.json`` when ``partial``).

    The state prefix is load-bearing: 1940 ED ids are only unique *within* a
    state (IL 53-51 and OH 53-51 both exist), so a bare ``<ed>.json`` would
    collide once a second state is fetched.

    ``partial=True`` (set by ``--limit``) selects a distinct sibling path so an
    N-image partial fetch can never silently overwrite the committed full
    manifest. ``*-partial.json`` is gitignored -- see ``data/.gitignore``.
    """
    suffix = "-partial" if partial else ""
    return os.path.join(manifest_dir, f"{state}-{ed}{suffix}.json".lower())


# --------------------------------------------------------------------------- #
# Main flow
# --------------------------------------------------------------------------- #


def repo_relative(path: str) -> str:
    """Path relative to the repo root when inside it, else unchanged.

    Committed manifests must never embed a machine-specific absolute path (it
    would differ per checkout and per worktree, making the manifest non-portable
    and its diffs noisy).
    """
    absolute = os.path.abspath(path)
    root = os.path.join(REPO_ROOT, "")
    return os.path.relpath(absolute, REPO_ROOT) if absolute.startswith(root) else absolute


def county_slug_from_key(key: str) -> str:
    parts = key.split("/")
    return parts[2] if len(parts) > 3 else ""


def resolve_ed(
    args: argparse.Namespace, endpoint: str
) -> Tuple[str, List[str], List[str], str, str]:
    """Return ``(enumerated_via, schedule_keys, description_keys, county_slug, county_name)``."""
    index = None
    if args.source in ("auto", "index"):
        cache = None if args.no_index_cache else os.path.join(args.cache_dir, f"{args.state}.json")
        index = load_state_index(endpoint, args.state, cache, refresh=args.refresh_index)
        if index is None:
            print(f"  no metadata/json/{args.state}.json index published for this state")
            if args.source == "index":
                raise SystemExit(f"error: --source index requested but no index for '{args.state}'")
        else:
            found = find_ed_in_index(index, args.ed)
            if found:
                county_name, entry = found
                images = entry.get("images", {}) or {}
                schedules = sorted(images.get("schedules", []) or [])
                descriptions = sorted(images.get("descriptions", []) or [])
                slug = county_slug_from_key(schedules[0]) if schedules else (args.county or "")
                print(f"  index hit: {county_name} ED {entry.get('ed')} -- {entry.get('description', '')}")
                return "index", schedules, descriptions, slug, county_name
            print(f"  ED {args.ed} not present in the {args.state} index; falling back to crawl")
            if args.source == "index":
                raise SystemExit(f"error: ED {args.ed} not found in the {args.state} index")

    slug, objects = crawl_ed_keys(
        endpoint, args.state, args.ed, args.county, page_size=args.page_size
    )
    if not objects:
        raise SystemExit(
            f"error: no schedule images found for ED {args.ed} in state '{args.state}' "
            f"(searched {'county ' + args.county if args.county else 'all counties'})"
        )
    keys = [str(o["key"]) for o in objects]
    county_name = (slug or "").replace("-", " ").title()
    print(f"  crawl hit: {slug} ({len(keys)} objects)")
    return "crawl", keys, [], slug or "", county_name


def cmd_list_eds(endpoint: str, args: argparse.Namespace) -> int:
    cache = None if args.no_index_cache else os.path.join(args.cache_dir, f"{args.state}.json")
    index = load_state_index(endpoint, args.state, cache, refresh=args.refresh_index)
    if index is None:
        print(f"no metadata/json/{args.state}.json index published for '{args.state}'")
        return 1
    needle = (args.county or "").replace("-", " ").lower()
    rows = []
    for county_name, entry in iter_index_eds(index):
        if needle and needle not in county_name.lower():
            continue
        pages = len((entry.get("images", {}) or {}).get("schedules", []) or [])
        rows.append((county_name, entry.get("ed", ""), pages, entry.get("description", "")))
    rows.sort(key=lambda r: (r[0], r[2]))
    print(f"{'county':22s} {'ed':10s} {'pages':>5s}  description")
    for county_name, ed, pages, desc in rows:
        print(f"{county_name[:22]:22s} {ed:10s} {pages:5d}  {desc[:90]}")
    print(f"\n{len(rows)} EDs listed")
    return 0


def run(args: argparse.Namespace) -> int:
    endpoint = endpoint_for(args.bucket, args.region)
    # --limit produces a partial (N-image) manifest, which is written -- and
    # read back -- at a distinct ``*-partial.json`` path. The committed full
    # manifest is therefore never touched by a limited run.
    mpath = manifest_path(args.manifest_dir, args.state, args.ed, partial=bool(args.limit))

    if args.list_eds:
        return cmd_list_eds(endpoint, args)

    prior: Dict[str, str] = {}
    prior_manifest: Optional[dict] = None
    if os.path.exists(mpath):
        with open(mpath, "r", encoding="utf-8") as handle:
            prior_manifest = json.load(handle)
        for image in prior_manifest.get("images", []) or []:
            prior[str(image.get("key"))] = str(image.get("sha256"))

    if args.verify:
        if prior_manifest is None:
            print(f"error: no manifest at {mpath} to verify against", file=sys.stderr)
            return 2
        return verify(args, prior_manifest, mpath)

    print(f"ED {args.ed} ({args.state.upper()}) from s3://{args.bucket} [{args.region}]")
    via, schedules, descriptions, slug, county_name = resolve_ed(args, endpoint)

    if args.limit:
        schedules = schedules[: args.limit]
    out_dir = os.path.join(args.out, args.state, slug or "unknown-county", args.ed)

    records: List[Dict[str, object]] = []
    counts = {"downloaded": 0, "cached": 0, "rehashed": 0, "planned": 0}
    groups: Sequence[Tuple[str, List[str]]] = [("schedule", schedules)]
    if descriptions and not args.skip_descriptions:
        groups = list(groups) + [("ed-description", descriptions)]

    total = sum(len(keys) for _, keys in groups)
    print(f"  {total} images -> {out_dir}")
    for kind, keys in groups:
        for position, key in enumerate(keys, start=1):
            filename = key.rsplit("/", 1)[-1]
            dest = os.path.join(out_dir, filename)
            status, size, digest = fetch_image(
                endpoint, key, dest, prior.get(key), dry_run=args.dry_run
            )
            counts[status] += 1
            if status != "planned":
                records.append(
                    {
                        "key": key,
                        "filename": filename,
                        "kind": kind,
                        "bytes": size,
                        "sha256": digest,
                    }
                )
            if args.verbose or status == "downloaded":
                print(f"  [{position:3d}/{len(keys):3d}] {status:10s} {filename} ({size} B)")

    summary = ", ".join(f"{v} {k}" for k, v in counts.items() if v)
    print(f"  done: {summary}")

    if args.dry_run:
        print("  dry run: manifest not written")
        return 0

    records.sort(key=lambda r: (str(r["kind"]) != "schedule", str(r["key"])))
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "census_year": 1940,
        "state": args.state.lower(),
        "state_name": (
            "Illinois" if args.state.lower() == "il" else args.state.upper()
        ),
        "ed": args.ed,
        "county": county_name,
        "county_slug": slug,
        "bucket": args.bucket,
        "region": args.region,
        "endpoint": endpoint,
        "enumerated_via": via,
        "local_root": repo_relative(out_dir),
        "image_count": len(records),
        "total_bytes": sum(int(r["bytes"]) for r in records),
        "tool": TOOL,
        "tool_version": TOOL_VERSION,
        "images": records,
    }
    if args.limit:
        manifest["partial"] = True

    problems = validate_manifest(manifest)
    if problems:
        for problem in problems:
            print(f"  MANIFEST INVALID: {problem}", file=sys.stderr)
        return 3

    status = write_manifest(mpath, manifest)
    print(f"  manifest {status}: {os.path.relpath(mpath, REPO_ROOT)}")
    if args.limit:
        full = manifest_path(args.manifest_dir, args.state, args.ed)
        print(
            f"  (--limit {args.limit}: partial manifest, "
            f"{os.path.relpath(full, REPO_ROOT)} left untouched)"
        )
    return 0


def verify(args: argparse.Namespace, manifest: dict, mpath: str) -> int:
    """Re-hash every local file and diff against the manifest. No network."""
    root = manifest.get("local_root") or os.path.join(
        args.out, args.state, manifest.get("county_slug") or "", args.ed
    )
    if not os.path.isabs(root):
        root = os.path.join(REPO_ROOT, root)
    print(f"verifying {manifest.get('image_count')} images in {root}")
    missing, mismatched, ok = [], [], 0
    for image in manifest.get("images", []) or []:
        path = os.path.join(root, str(image["filename"]))
        if not os.path.exists(path):
            missing.append(str(image["filename"]))
            continue
        digest = sha256_file(path)
        size = os.path.getsize(path)
        if digest != image["sha256"] or size != image["bytes"]:
            mismatched.append(str(image["filename"]))
        else:
            ok += 1
    print(f"  ok={ok} missing={len(missing)} mismatched={len(mismatched)}")
    for name in missing:
        print(f"  MISSING     {name}")
    for name in mismatched:
        print(f"  MISMATCHED  {name}")
    problems = validate_manifest(manifest)
    for problem in problems:
        print(f"  SCHEMA      {problem}")
    return 0 if not (missing or mismatched or problems) else 4


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download one 1940 census ED's schedule images from the public NARA S3 bucket.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--ed", default=DEFAULT_ED, help=f"ED id, e.g. 53-51 (default: {DEFAULT_ED})")
    parser.add_argument("--state", default=DEFAULT_STATE, help=f"state abbreviation, lowercase (default: {DEFAULT_STATE})")
    parser.add_argument("--county", default=None, help="county slug (e.g. livingston-county); only needed for --source crawl")
    parser.add_argument("--source", choices=("auto", "index", "crawl"), default="auto", help="ED enumeration strategy (default: auto = index, fall back to crawl)")
    parser.add_argument("--out", default=os.path.join(REPO_ROOT, "data", "raw", "1940"), help="image output root (gitignored)")
    parser.add_argument("--manifest-dir", default=os.path.join(REPO_ROOT, "data", "manifests"), help="manifest output directory (committed)")
    parser.add_argument("--cache-dir", default=os.path.join(REPO_ROOT, "data", "cache", "metadata"), help="state-index cache directory (gitignored)")
    parser.add_argument("--bucket", default=DEFAULT_BUCKET)
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--page-size", type=int, default=None, help="ListObjectsV2 max-keys; lower it to exercise pagination")
    parser.add_argument("--limit", type=int, default=None, help="fetch only the first N schedule images; writes a partial manifest to the <state>-<ed>-partial.json sibling, never the committed one")
    parser.add_argument("--skip-descriptions", action="store_true", help="do not fetch the ED-description image")
    parser.add_argument("--no-index-cache", action="store_true", help="do not read or write the state-index cache")
    parser.add_argument("--refresh-index", action="store_true", help="re-download the state index even if cached")
    parser.add_argument("--list-eds", action="store_true", help="list EDs (with page counts) instead of downloading; combine with --county")
    parser.add_argument("--verify", action="store_true", help="re-hash local files against the existing manifest and exit")
    parser.add_argument("--dry-run", action="store_true", help="enumerate and report without downloading or writing a manifest")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    args.state = args.state.lower()
    try:
        return run(args)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except (urllib.error.URLError, RuntimeError) as exc:
        # ``http_get`` raises HTTPError (a URLError subclass) immediately for a
        # non-429 4xx, and a plain RuntimeError once retries are exhausted. Both
        # are expected operational failures, so report them the way the
        # enumeration errors do -- one actionable line, no traceback.
        print(f"error: network request failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

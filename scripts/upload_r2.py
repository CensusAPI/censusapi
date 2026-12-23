#!/usr/bin/env python3
"""Push a Phase-0 release (manifest + Parquet) to the ``census-data`` R2 bucket.

Uploads are performed by shelling out to ``wrangler r2 object put`` rather than
talking to R2's S3-compatible API with ``boto3``. That keeps credential
management to exactly one mechanism — the ``wrangler login`` session the rest of
this project already needs (see docs/cloudflare.md) — instead of adding a
separate R2 API token/secret pair. The trade-off is a hard size limit: ``wrangler
r2 object put`` is a single HTTP PUT, capped around 315 MB, so this script
refuses larger objects during planning (see WRANGLER_SINGLE_PUT_CEILING_BYTES).

Everything except the actual subprocess call works offline, so ``--dry-run``
needs no Cloudflare account, no network, and no credentials:

    python3 scripts/upload_r2.py --dry-run --manifest releases/phase0/manifest.json

Manifest format (JSON, version 1)::

    {
      "manifest_version": 1,
      "dataset": "census-1940",
      "release": "phase0-ed-1940-001",
      "files": [
        {
          "path": "rows.parquet",       # required, relative to --base-dir
          "key": "…/rows.parquet",      # optional, defaults to <prefix>/<path>
          "sha256": "<64 hex chars>",   # optional, verified when present
          "bytes": 12345,               # optional, verified when present
          "content_type": "…"           # optional, defaults by extension
        }
      ]
    }

Exit codes: ``0`` success, ``1`` manifest/plan error (nothing uploaded),
``2`` an upload failed (see stderr for the failing object).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

MANIFEST_VERSION = 1
DEFAULT_BUCKET = "census-data"
DEFAULT_WRANGLER_CMD = "npx wrangler"
CHUNK_SIZE = 1024 * 1024

# ``wrangler r2 object put`` performs a *single* HTTP PUT; Cloudflare/wrangler
# impose a ceiling around 315 MB on that path. Anything larger needs R2's
# S3-compatible multipart API (boto3) or ``rclone``, not this script. The figure
# is approximate, so the check is strictly greater-than: an object exactly at
# WRANGLER_SINGLE_PUT_CEILING_BYTES is allowed through.
WRANGLER_SINGLE_PUT_CEILING_BYTES = 315 * 1024 * 1024

CONTENT_TYPES = {
    ".parquet": "application/vnd.apache.parquet",
    ".json": "application/json",
    ".jsonl": "application/x-ndjson",
    ".csv": "text/csv",
    ".md": "text/markdown",
    ".txt": "text/plain",
    ".sqlite": "application/vnd.sqlite3",
}
FALLBACK_CONTENT_TYPE = "application/octet-stream"


class ManifestError(Exception):
    """Manifest is missing, malformed, or inconsistent with files on disk."""


class UploadError(Exception):
    """An upload subprocess failed."""


@dataclass(frozen=True)
class PlannedUpload:
    """One object to be written to R2."""

    source: Path
    key: str
    size_bytes: int
    sha256: str
    content_type: str

    def describe(self, bucket: str) -> str:
        return (
            f"{self.source} -> r2://{bucket}/{self.key} "
            f"({self.size_bytes} bytes, sha256={self.sha256[:12]}…, {self.content_type})"
        )


@dataclass(frozen=True)
class Manifest:
    """A parsed, structurally validated release manifest."""

    path: Path
    dataset: str
    release: str
    files: list[dict[str, Any]] = field(default_factory=list)

    @property
    def default_prefix(self) -> str:
        return f"{self.dataset}/{self.release}"


def content_type_for(path: Path) -> str:
    """Map a file extension to a content type, defaulting to octet-stream."""
    return CONTENT_TYPES.get(path.suffix.lower(), FALLBACK_CONTENT_TYPE)


def sha256_file(path: Path) -> str:
    """Streaming SHA-256 so multi-GB Parquet files never land in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def normalize_key(key: str) -> str:
    """Collapse an R2 object key to a canonical form (no leading/duplicate '/')."""
    parts = [segment for segment in key.split("/") if segment not in ("", ".")]
    if any(segment == ".." for segment in parts):
        raise ManifestError(f"object key must not contain '..': {key!r}")
    return "/".join(parts)


def check_single_put_ceiling(label: str, source: Path, size_bytes: int) -> None:
    """Reject objects too large for wrangler's single-PUT upload path.

    Pre-flight only: raises ManifestError during planning so ``main`` exits 1
    with nothing uploaded, rather than failing partway through ``run_uploads``
    after earlier objects are already live in the bucket.
    """
    if size_bytes > WRANGLER_SINGLE_PUT_CEILING_BYTES:
        raise ManifestError(
            f"{label} exceeds the wrangler single-PUT ceiling "
            f"(~315 MB / {WRANGLER_SINGLE_PUT_CEILING_BYTES} bytes): "
            f"{source.name} is {size_bytes} bytes. Use R2's S3-compatible "
            f"multipart API (boto3) or rclone for objects this size — "
            f"see docs/cloudflare.md."
        )


def load_manifest(manifest_path: Path) -> Manifest:
    """Read and validate a manifest. Raises ManifestError on any problem."""
    try:
        raw = manifest_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ManifestError(f"manifest not found: {manifest_path}") from exc
    except OSError as exc:
        raise ManifestError(f"cannot read manifest {manifest_path}: {exc}") from exc

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ManifestError(f"manifest {manifest_path} is not valid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ManifestError(f"manifest {manifest_path} must be a JSON object")

    version = data.get("manifest_version")
    if version != MANIFEST_VERSION:
        raise ManifestError(
            f"unsupported manifest_version {version!r} "
            f"(this script understands {MANIFEST_VERSION})"
        )

    for required in ("dataset", "release"):
        value = data.get(required)
        if not isinstance(value, str) or not value.strip():
            raise ManifestError(f"manifest field {required!r} must be a non-empty string")

    files = data.get("files")
    if not isinstance(files, list) or not files:
        raise ManifestError("manifest field 'files' must be a non-empty list")

    for index, entry in enumerate(files):
        if not isinstance(entry, dict):
            raise ManifestError(f"files[{index}] must be an object")
        if not isinstance(entry.get("path"), str) or not entry["path"].strip():
            raise ManifestError(f"files[{index}].path must be a non-empty string")

    return Manifest(
        path=manifest_path,
        dataset=data["dataset"],
        release=data["release"],
        files=files,
    )


def _plan_entry(
    entry: dict[str, Any], index: int, base_dir: Path, prefix: str
) -> PlannedUpload:
    relative = entry["path"]
    source = (base_dir / relative).resolve()
    # Confinement guard: manifest 'path' values may be generated programmatically
    # by the transcription pipeline, so an absolute path (which pathlib lets
    # silently replace base_dir) or a '../' escape must never reach the network.
    # Checked before is_file() so an existing-but-outside path like /etc/passwd
    # reports the confinement violation rather than a misleading "does not exist".
    if not source.is_relative_to(base_dir):
        raise ManifestError(
            f"files[{index}].path escapes --base-dir: {source} not under {base_dir}"
        )
    if not source.is_file():
        raise ManifestError(f"files[{index}].path does not exist: {source}")

    key_value = entry.get("key") or (f"{prefix}/{relative}" if prefix else relative)
    if not isinstance(key_value, str):
        raise ManifestError(f"files[{index}].key must be a string")
    key = normalize_key(key_value)
    if not key:
        raise ManifestError(f"files[{index}] resolves to an empty object key")

    size_bytes = source.stat().st_size
    declared_bytes = entry.get("bytes")
    if declared_bytes is not None:
        if not isinstance(declared_bytes, int) or isinstance(declared_bytes, bool):
            raise ManifestError(f"files[{index}].bytes must be an integer")
        if declared_bytes != size_bytes:
            raise ManifestError(
                f"files[{index}] size mismatch for {relative}: "
                f"manifest says {declared_bytes}, file is {size_bytes}"
            )

    check_single_put_ceiling(f"files[{index}].path", source, size_bytes)

    checksum = sha256_file(source)
    declared_sha = entry.get("sha256")
    if declared_sha is not None:
        if not isinstance(declared_sha, str):
            raise ManifestError(f"files[{index}].sha256 must be a string")
        if declared_sha.lower() != checksum:
            raise ManifestError(
                f"files[{index}] checksum mismatch for {relative}: "
                f"manifest says {declared_sha.lower()}, computed {checksum}"
            )

    content_type = entry.get("content_type") or content_type_for(source)
    if not isinstance(content_type, str):
        raise ManifestError(f"files[{index}].content_type must be a string")

    return PlannedUpload(
        source=source,
        key=key,
        size_bytes=size_bytes,
        sha256=checksum,
        content_type=content_type,
    )


def build_plan(
    manifest: Manifest,
    *,
    base_dir: Path | None = None,
    prefix: str | None = None,
    include_manifest: bool = True,
    extra_files: Sequence[Path] = (),
) -> list[PlannedUpload]:
    """Turn a manifest (plus any ad-hoc --file arguments) into an upload plan.

    Pure local work: stats and hashes files, derives object keys, verifies any
    declared sizes/checksums. Never touches the network.

    Manifest ``path`` entries are confined to ``base_dir`` (see ``_plan_entry``)
    because manifests may be machine-generated. ``--file`` paths are deliberately
    exempt: like ``--manifest`` itself, they are explicit operator intent typed on
    the command line, not data, so they may point anywhere the operator can read.
    """
    resolved_base = (base_dir or manifest.path.parent).resolve()
    resolved_prefix = normalize_key(
        manifest.default_prefix if prefix is None else prefix
    )

    plan = [
        _plan_entry(entry, index, resolved_base, resolved_prefix)
        for index, entry in enumerate(manifest.files)
    ]

    for extra in extra_files:
        source = Path(extra).resolve()
        if not source.is_file():
            raise ManifestError(f"--file does not exist: {source}")
        key = normalize_key(
            f"{resolved_prefix}/{source.name}" if resolved_prefix else source.name
        )
        if any(item.key == key for item in plan):
            continue
        extra_size = source.stat().st_size
        check_single_put_ceiling(f"--file {source}", source, extra_size)
        plan.append(
            PlannedUpload(
                source=source,
                key=key,
                size_bytes=extra_size,
                sha256=sha256_file(source),
                content_type=content_type_for(source),
            )
        )

    if include_manifest:
        manifest_path = manifest.path.resolve()
        manifest_key = normalize_key(
            f"{resolved_prefix}/{manifest_path.name}"
            if resolved_prefix
            else manifest_path.name
        )
        # The manifest is a small JSON pointer file, so this check is trivially
        # satisfied — it is applied anyway so every construction path is covered.
        manifest_size = manifest_path.stat().st_size
        check_single_put_ceiling(str(manifest_path.name), manifest_path, manifest_size)
        # Manifest last: it is the pointer readers trust, so it must not appear
        # before the objects it describes.
        plan.append(
            PlannedUpload(
                source=manifest_path,
                key=manifest_key,
                size_bytes=manifest_size,
                sha256=sha256_file(manifest_path),
                content_type=content_type_for(manifest_path),
            )
        )

    return plan


def wrangler_argv(
    upload: PlannedUpload,
    *,
    bucket: str,
    wrangler_cmd: str = DEFAULT_WRANGLER_CMD,
) -> list[str]:
    """Build the ``wrangler r2 object put`` argv for one planned upload.

    ``--remote`` is required: without it wrangler writes to the local miniflare
    simulation instead of the real bucket.
    """
    return [
        *shlex.split(wrangler_cmd),
        "r2",
        "object",
        "put",
        f"{bucket}/{upload.key}",
        "--file",
        str(upload.source),
        "--content-type",
        upload.content_type,
        "--remote",
    ]


def format_plan(
    plan: Iterable[PlannedUpload],
    *,
    bucket: str,
    wrangler_cmd: str,
    dry_run: bool,
) -> str:
    """Human-readable upload plan (what --dry-run prints)."""
    items = list(plan)
    header = "DRY RUN — no network calls, nothing uploaded" if dry_run else "Uploading"
    lines = [
        f"{header}",
        f"  bucket: {bucket}",
        f"  objects: {len(items)}",
        f"  total bytes: {sum(item.size_bytes for item in items)}",
        "",
    ]
    for index, item in enumerate(items, start=1):
        lines.append(f"[{index}/{len(items)}] {item.describe(bucket)}")
        lines.append(
            "        "
            + shlex.join(wrangler_argv(item, bucket=bucket, wrangler_cmd=wrangler_cmd))
        )
    return "\n".join(lines)


def run_uploads(
    plan: Sequence[PlannedUpload],
    *,
    bucket: str,
    wrangler_cmd: str,
    runner=subprocess.run,
) -> None:
    """Execute the plan, aborting on the first failure.

    Only called outside --dry-run; ``runner`` is injectable for testing.
    """
    for index, item in enumerate(plan, start=1):
        argv = wrangler_argv(item, bucket=bucket, wrangler_cmd=wrangler_cmd)
        print(f"[{index}/{len(plan)}] put {bucket}/{item.key}", flush=True)
        result = runner(argv)
        if result.returncode != 0:
            raise UploadError(
                f"wrangler exited {result.returncode} for {bucket}/{item.key}: "
                f"{shlex.join(argv)}"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="upload_r2.py",
        description="Upload a release manifest and its data files to Cloudflare R2.",
    )
    parser.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help="Path to the release manifest JSON.",
    )
    parser.add_argument(
        "--bucket",
        default=os.environ.get("R2_BUCKET", DEFAULT_BUCKET),
        help=f"R2 bucket name (default: {DEFAULT_BUCKET}).",
    )
    parser.add_argument(
        "--prefix",
        default=None,
        help="Object key prefix (default: <dataset>/<release> from the manifest).",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=None,
        help="Directory that manifest 'path' values are relative to "
        "(default: the manifest's own directory).",
    )
    parser.add_argument(
        "--file",
        dest="extra_files",
        action="append",
        default=[],
        type=Path,
        help="Extra file to upload alongside the manifest entries (repeatable). "
        "Unlike manifest 'path' entries, these are not confined to --base-dir: "
        "they are explicit operator intent given on the command line.",
    )
    parser.add_argument(
        "--skip-manifest",
        action="store_true",
        help="Upload the data files but not the manifest itself.",
    )
    parser.add_argument(
        "--wrangler-cmd",
        default=os.environ.get("WRANGLER_CMD", DEFAULT_WRANGLER_CMD),
        help=f"Command used to invoke wrangler (default: {DEFAULT_WRANGLER_CMD!r}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the manifest and print the upload plan without any network call.",
    )
    return parser


def main(argv: Sequence[str] | None = None, *, runner=subprocess.run) -> int:
    args = build_parser().parse_args(argv)

    try:
        manifest = load_manifest(args.manifest)
        plan = build_plan(
            manifest,
            base_dir=args.base_dir,
            prefix=args.prefix,
            include_manifest=not args.skip_manifest,
            extra_files=args.extra_files,
        )
    except ManifestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        format_plan(
            plan,
            bucket=args.bucket,
            wrangler_cmd=args.wrangler_cmd,
            dry_run=args.dry_run,
        )
    )

    if args.dry_run:
        return 0

    try:
        run_uploads(
            plan,
            bucket=args.bucket,
            wrangler_cmd=args.wrangler_cmd,
            runner=runner,
        )
    except FileNotFoundError as exc:
        print(
            f"error: could not run wrangler ({exc}). "
            "Install it (npm i -D wrangler) or pass --wrangler-cmd.",
            file=sys.stderr,
        )
        return 2
    except UploadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"\nUploaded {len(plan)} object(s) to r2://{args.bucket}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

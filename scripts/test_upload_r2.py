#!/usr/bin/env python3
"""Tests for scripts/upload_r2.py.

Stdlib ``unittest`` on purpose: no new test-framework dependency for one script.
Every test runs offline — the dry-run tests assert that ``subprocess.run`` is
never reached, so a regression that starts calling the network fails here.

    python3 -m unittest discover -s scripts -p 'test_*.py' -v
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import upload_r2  # noqa: E402


PARQUET_BYTES = b"PAR1fake-parquet-payload-for-tests"


def exploding_runner(*_args, **_kwargs):  # pragma: no cover - must never run
    raise AssertionError("subprocess must not be invoked in --dry-run mode")


def fake_size(target: Path, size_bytes: int):
    """Patch ``Path.stat`` so ``target`` reports ``size_bytes``, others unchanged.

    Lets the ~315 MB single-PUT ceiling be tested without committing (or writing)
    a real 315 MB fixture: the file on disk stays a few dozen bytes, only the
    reported ``st_size`` is faked.

    The target is identified by its ``(st_dev, st_ino)`` pair, captured *before*
    the patch is installed. Doing any path work inside ``patched`` -- notably
    ``self.resolve()`` -- is a recursion trap: on CPython <= 3.12 ``Path.resolve``
    calls ``Path.stat`` internally, so the patch re-enters itself until the
    interpreter raises ``RecursionError``. 3.13's pathlib rewrite happens to drop
    that internal call, which makes such a patch silently version-dependent.
    Comparing inode identity keeps this helper correct on every minor, and is
    more accurate besides: it matches through symlinks and hardlinks.
    """
    real_stat = Path.stat
    target_stat = real_stat(target)
    target_id = (target_stat.st_dev, target_stat.st_ino)

    def patched(self, *args, **kwargs):
        result = real_stat(self, *args, **kwargs)
        if (result.st_dev, result.st_ino) == target_id:
            fields = list(result)
            fields[6] = size_bytes  # st_size
            return os.stat_result(tuple(fields))
        return result

    return mock.patch.object(Path, "stat", patched)


class ManifestFixture:
    """A temp directory holding a manifest plus its referenced data files."""

    def __init__(self, tmpdir: str, **overrides):
        self.dir = Path(tmpdir)
        self.parquet = self.dir / "rows.parquet"
        self.parquet.write_bytes(PARQUET_BYTES)
        self.parquet_sha256 = hashlib.sha256(PARQUET_BYTES).hexdigest()

        body = {
            "manifest_version": 1,
            "dataset": "census-1940",
            "release": "phase0-ed-1940-001",
            "files": [
                {
                    "path": "rows.parquet",
                    "sha256": self.parquet_sha256,
                    "bytes": len(PARQUET_BYTES),
                }
            ],
        }
        body.update(overrides)
        self.manifest = self.dir / "manifest.json"
        self.manifest.write_text(json.dumps(body), encoding="utf-8")


class ChecksumTests(unittest.TestCase):
    def test_sha256_file_matches_hashlib(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "blob.bin"
            payload = b"x" * (upload_r2.CHUNK_SIZE + 17)  # forces >1 read chunk
            target.write_bytes(payload)
            self.assertEqual(
                upload_r2.sha256_file(target), hashlib.sha256(payload).hexdigest()
            )

    def test_content_type_by_extension(self):
        self.assertEqual(
            upload_r2.content_type_for(Path("a/rows.parquet")),
            "application/vnd.apache.parquet",
        )
        self.assertEqual(
            upload_r2.content_type_for(Path("manifest.JSON")), "application/json"
        )
        self.assertEqual(
            upload_r2.content_type_for(Path("mystery.bin")),
            upload_r2.FALLBACK_CONTENT_TYPE,
        )


class LoadManifestTests(unittest.TestCase):
    def test_parses_valid_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(tmp)
            manifest = upload_r2.load_manifest(fixture.manifest)
            self.assertEqual(manifest.dataset, "census-1940")
            self.assertEqual(manifest.release, "phase0-ed-1940-001")
            self.assertEqual(manifest.default_prefix, "census-1940/phase0-ed-1940-001")
            self.assertEqual(len(manifest.files), 1)

    def test_missing_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(upload_r2.ManifestError, "manifest not found"):
                upload_r2.load_manifest(Path(tmp) / "nope.json")

    def test_malformed_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "manifest.json"
            bad.write_text("{not json", encoding="utf-8")
            with self.assertRaisesRegex(upload_r2.ManifestError, "not valid JSON"):
                upload_r2.load_manifest(bad)

    def test_wrong_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(tmp, manifest_version=99)
            with self.assertRaisesRegex(
                upload_r2.ManifestError, "unsupported manifest_version"
            ):
                upload_r2.load_manifest(fixture.manifest)

    def test_empty_file_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(tmp, files=[])
            with self.assertRaisesRegex(upload_r2.ManifestError, "non-empty list"):
                upload_r2.load_manifest(fixture.manifest)

    def test_missing_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(tmp, dataset="")
            with self.assertRaisesRegex(upload_r2.ManifestError, "'dataset'"):
                upload_r2.load_manifest(fixture.manifest)


class BuildPlanTests(unittest.TestCase):
    def test_plan_derives_keys_checksums_and_uploads_manifest_last(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(tmp)
            plan = upload_r2.build_plan(upload_r2.load_manifest(fixture.manifest))

            self.assertEqual(len(plan), 2)
            data, manifest_obj = plan
            self.assertEqual(
                data.key, "census-1940/phase0-ed-1940-001/rows.parquet"
            )
            self.assertEqual(data.sha256, fixture.parquet_sha256)
            self.assertEqual(data.size_bytes, len(PARQUET_BYTES))
            self.assertEqual(data.content_type, "application/vnd.apache.parquet")
            self.assertEqual(
                manifest_obj.key, "census-1940/phase0-ed-1940-001/manifest.json"
            )

    def test_explicit_key_and_prefix_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(
                tmp,
                files=[{"path": "rows.parquet", "key": "/custom//rows.parquet"}],
            )
            plan = upload_r2.build_plan(
                upload_r2.load_manifest(fixture.manifest),
                prefix="ignored-for-explicit-keys",
                include_manifest=False,
            )
            self.assertEqual([item.key for item in plan], ["custom/rows.parquet"])

    def test_skip_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(tmp)
            plan = upload_r2.build_plan(
                upload_r2.load_manifest(fixture.manifest), include_manifest=False
            )
            self.assertEqual(len(plan), 1)

    def test_extra_files_appended_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(tmp)
            extra = fixture.dir / "accuracy.csv"
            extra.write_text("column,accuracy\nsurname,0.97\n", encoding="utf-8")
            plan = upload_r2.build_plan(
                upload_r2.load_manifest(fixture.manifest),
                include_manifest=False,
                # the parquet is already planned via the manifest: must not duplicate
                extra_files=[extra, fixture.parquet],
            )
            keys = [item.key for item in plan]
            self.assertEqual(
                keys,
                [
                    "census-1940/phase0-ed-1940-001/rows.parquet",
                    "census-1940/phase0-ed-1940-001/accuracy.csv",
                ],
            )

    def test_missing_data_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(tmp)
            fixture.parquet.unlink()
            with self.assertRaisesRegex(upload_r2.ManifestError, "does not exist"):
                upload_r2.build_plan(upload_r2.load_manifest(fixture.manifest))

    def test_checksum_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(tmp, files=[{"path": "rows.parquet", "sha256": "00" * 32}])
            with self.assertRaisesRegex(upload_r2.ManifestError, "checksum mismatch"):
                upload_r2.build_plan(upload_r2.load_manifest(fixture.manifest))

    def test_size_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(tmp, files=[{"path": "rows.parquet", "bytes": 1}])
            with self.assertRaisesRegex(upload_r2.ManifestError, "size mismatch"):
                upload_r2.build_plan(upload_r2.load_manifest(fixture.manifest))

    def test_key_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(
                tmp, files=[{"path": "rows.parquet", "key": "a/../../etc/passwd"}]
            )
            with self.assertRaisesRegex(upload_r2.ManifestError, r"must not contain"):
                upload_r2.build_plan(upload_r2.load_manifest(fixture.manifest))


class SourceConfinementTests(unittest.TestCase):
    """Manifest ``path`` values must resolve inside ``--base-dir``.

    ``normalize_key`` already guards the *destination* key; these guard the
    *source* file, which a machine-generated manifest could otherwise point at
    any readable file on the host.
    """

    def test_absolute_path_rejected(self):
        # pathlib drops the left operand when the right is absolute, so
        # (base_dir / "/etc/passwd") is just /etc/passwd — no '..' required.
        with tempfile.TemporaryDirectory() as tmp:
            outside = Path(tmp) / "outside"
            outside.mkdir()
            secret = outside / "secret.txt"
            secret.write_text("classified\n", encoding="utf-8")
            base = Path(tmp) / "base"
            base.mkdir()
            fixture = ManifestFixture(str(base), files=[{"path": str(secret)}])
            with self.assertRaisesRegex(
                upload_r2.ManifestError, r"escapes --base-dir"
            ):
                upload_r2.build_plan(upload_r2.load_manifest(fixture.manifest))

    def test_relative_escape_with_innocuous_key_rejected(self):
        # The destination key looks fine; only the *source* path escapes.
        with tempfile.TemporaryDirectory() as tmp:
            secret = Path(tmp) / "secret.txt"
            secret.write_text("classified\n", encoding="utf-8")
            base = Path(tmp) / "release"
            base.mkdir()
            fixture = ManifestFixture(
                str(base),
                files=[{"path": "../secret.txt", "key": "ds/r1/innocent.txt"}],
            )
            with self.assertRaisesRegex(
                upload_r2.ManifestError, r"escapes --base-dir"
            ):
                upload_r2.build_plan(upload_r2.load_manifest(fixture.manifest))

    def test_in_bounds_dotdot_path_accepted(self):
        # '..' that still resolves inside base_dir is legitimate: the check is on
        # the resolved path, not a string scan for '..'.
        with tempfile.TemporaryDirectory() as tmp:
            # explicit key: a derived key would inherit the literal '..' and be
            # rejected by normalize_key, which is a separate (destination) guard.
            fixture = ManifestFixture(
                tmp,
                files=[
                    {"path": "sub/../rows.parquet", "key": "ds/r1/rows.parquet"}
                ],
            )
            (fixture.dir / "sub").mkdir()
            plan = upload_r2.build_plan(
                upload_r2.load_manifest(fixture.manifest), include_manifest=False
            )
            self.assertEqual(len(plan), 1)
            self.assertEqual(plan[0].source, fixture.parquet.resolve())

    def test_escaping_source_never_hashed(self):
        # Fail fast: the guard runs before sha256_file (and before the size
        # ceiling check), so an out-of-bounds file is never read.
        with tempfile.TemporaryDirectory() as tmp:
            secret = Path(tmp) / "secret.txt"
            secret.write_text("classified\n", encoding="utf-8")
            base = Path(tmp) / "release"
            base.mkdir()
            fixture = ManifestFixture(str(base), files=[{"path": "../secret.txt"}])
            manifest = upload_r2.load_manifest(fixture.manifest)
            with mock.patch.object(upload_r2, "sha256_file") as hasher:
                with mock.patch.object(
                    upload_r2, "check_single_put_ceiling"
                ) as ceiling:
                    with self.assertRaises(upload_r2.ManifestError):
                        upload_r2.build_plan(manifest)
            hasher.assert_not_called()
            ceiling.assert_not_called()

    def test_extra_file_outside_base_dir_still_accepted(self):
        # --file is deliberately exempt: explicit CLI-level operator intent.
        with tempfile.TemporaryDirectory() as tmp:
            outside = Path(tmp) / "elsewhere"
            outside.mkdir()
            extra = outside / "accuracy.csv"
            extra.write_text("column,accuracy\nsurname,0.97\n", encoding="utf-8")
            base = Path(tmp) / "release"
            base.mkdir()
            fixture = ManifestFixture(str(base))
            plan = upload_r2.build_plan(
                upload_r2.load_manifest(fixture.manifest),
                include_manifest=False,
                extra_files=[extra],
            )
            self.assertIn(
                "census-1940/phase0-ed-1940-001/accuracy.csv",
                [item.key for item in plan],
            )


class SinglePutCeilingTests(unittest.TestCase):
    """The ~315 MB ceiling on ``wrangler r2 object put`` (a single HTTP PUT).

    All sizes are faked via ``fake_size`` — no large fixture is ever written.
    """

    CEILING = upload_r2.WRANGLER_SINGLE_PUT_CEILING_BYTES

    def test_ceiling_constant_is_315_mib(self):
        self.assertEqual(self.CEILING, 315 * 1024 * 1024)

    def test_manifest_entry_over_ceiling_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            # no declared 'bytes': the faked size must trip the ceiling check,
            # not the pre-existing size-mismatch check
            fixture = ManifestFixture(tmp, files=[{"path": "rows.parquet"}])
            manifest = upload_r2.load_manifest(fixture.manifest)
            with fake_size(fixture.parquet, self.CEILING + 1):
                with self.assertRaises(upload_r2.ManifestError) as caught:
                    upload_r2.build_plan(manifest)

        message = str(caught.exception)
        self.assertIn("files[0].path", message)
        self.assertIn("single-PUT ceiling", message)
        self.assertIn("~315 MB", message)
        self.assertIn(str(self.CEILING + 1), message)
        # the message must point at the escape hatch, not just the failure
        self.assertIn("multipart", message)
        self.assertIn("rclone", message)
        self.assertIn("docs/cloudflare.md", message)

    def test_exactly_at_ceiling_is_allowed(self):
        # documented boundary: the check is strictly greater-than, because the
        # 315 MB figure is a conservative approximation of Cloudflare's limit
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(tmp, files=[{"path": "rows.parquet"}])
            manifest = upload_r2.load_manifest(fixture.manifest)
            with fake_size(fixture.parquet, self.CEILING):
                plan = upload_r2.build_plan(manifest, include_manifest=False)
        self.assertEqual([item.size_bytes for item in plan], [self.CEILING])

    def test_one_byte_under_ceiling_is_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(tmp, files=[{"path": "rows.parquet"}])
            manifest = upload_r2.load_manifest(fixture.manifest)
            with fake_size(fixture.parquet, self.CEILING - 1):
                plan = upload_r2.build_plan(manifest, include_manifest=False)
        self.assertEqual([item.size_bytes for item in plan], [self.CEILING - 1])

    def test_extra_file_over_ceiling_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(tmp)
            extra = fixture.dir / "accuracy.csv"
            extra.write_text("column,accuracy\nsurname,0.97\n", encoding="utf-8")
            manifest = upload_r2.load_manifest(fixture.manifest)
            with fake_size(extra, self.CEILING + 1):
                with self.assertRaisesRegex(
                    upload_r2.ManifestError, "single-PUT ceiling"
                ) as caught:
                    upload_r2.build_plan(manifest, extra_files=[extra])
        self.assertIn("--file", str(caught.exception))
        self.assertIn("accuracy.csv", str(caught.exception))

    def test_small_manifest_passes_trivially(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(tmp)
            plan = upload_r2.build_plan(upload_r2.load_manifest(fixture.manifest))
        self.assertEqual(plan[-1].source.name, "manifest.json")
        self.assertLess(plan[-1].size_bytes, self.CEILING)

    def test_check_helper_raises_only_above_ceiling(self):
        target = Path("rows.parquet")
        upload_r2.check_single_put_ceiling("files[0].path", target, self.CEILING)
        with self.assertRaises(upload_r2.ManifestError):
            upload_r2.check_single_put_ceiling(
                "files[0].path", target, self.CEILING + 1
            )

    def test_oversized_object_exits_1_before_any_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(tmp, files=[{"path": "rows.parquet"}])
            err = io.StringIO()
            out = io.StringIO()
            with fake_size(fixture.parquet, self.CEILING + 1):
                with redirect_stdout(out):
                    stderr, sys.stderr = sys.stderr, err
                    try:
                        # not --dry-run: the check must fire during planning, so
                        # the exploding runner is never reached
                        code = upload_r2.main(
                            ["--manifest", str(fixture.manifest)],
                            runner=exploding_runner,
                        )
                    finally:
                        sys.stderr = stderr

        self.assertEqual(code, 1)
        self.assertIn("single-PUT ceiling", err.getvalue())
        self.assertEqual(out.getvalue(), "")


class WranglerArgvTests(unittest.TestCase):
    def _one_upload(self, tmp: str) -> upload_r2.PlannedUpload:
        fixture = ManifestFixture(tmp)
        return upload_r2.build_plan(
            upload_r2.load_manifest(fixture.manifest), include_manifest=False
        )[0]

    def test_argv_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            upload = self._one_upload(tmp)
            argv = upload_r2.wrangler_argv(upload, bucket="census-data")
            self.assertEqual(
                argv[:6],
                [
                    "npx",
                    "wrangler",
                    "r2",
                    "object",
                    "put",
                    "census-data/census-1940/phase0-ed-1940-001/rows.parquet",
                ],
            )
            self.assertEqual(argv[6:8], ["--file", str(upload.source)])
            self.assertIn("--content-type", argv)
            # --remote is load-bearing: without it wrangler writes to the local
            # miniflare simulation instead of the real bucket.
            self.assertIn("--remote", argv)

    def test_custom_wrangler_cmd_is_tokenized(self):
        with tempfile.TemporaryDirectory() as tmp:
            upload = self._one_upload(tmp)
            argv = upload_r2.wrangler_argv(
                upload, bucket="b", wrangler_cmd="pnpm dlx wrangler@4"
            )
            self.assertEqual(argv[:3], ["pnpm", "dlx", "wrangler@4"])


class RunUploadsTests(unittest.TestCase):
    def test_calls_runner_per_object(self):
        calls: list[list[str]] = []

        def runner(argv, **_kwargs):
            calls.append(argv)
            return subprocess.CompletedProcess(argv, 0)

        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(tmp)
            plan = upload_r2.build_plan(upload_r2.load_manifest(fixture.manifest))
            with redirect_stdout(io.StringIO()):
                upload_r2.run_uploads(
                    plan,
                    bucket="census-data",
                    wrangler_cmd="wrangler",
                    runner=runner,
                )
        self.assertEqual(len(calls), 2)

    def test_aborts_on_first_failure(self):
        attempts: list[list[str]] = []

        def runner(argv, **_kwargs):
            attempts.append(argv)
            return subprocess.CompletedProcess(argv, 1)

        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(tmp)
            plan = upload_r2.build_plan(upload_r2.load_manifest(fixture.manifest))
            with redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(upload_r2.UploadError, "exited 1"):
                    upload_r2.run_uploads(
                        plan,
                        bucket="census-data",
                        wrangler_cmd="wrangler",
                        runner=runner,
                    )
        self.assertEqual(len(attempts), 1)


class MainTests(unittest.TestCase):
    def test_dry_run_prints_plan_without_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(tmp)
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = upload_r2.main(
                    ["--dry-run", "--manifest", str(fixture.manifest)],
                    runner=exploding_runner,
                )
            output = buffer.getvalue()

        self.assertEqual(code, 0)
        self.assertIn("DRY RUN", output)
        self.assertIn("census-data/census-1940/phase0-ed-1940-001/rows.parquet", output)
        self.assertIn("--remote", output)
        self.assertIn(fixture.parquet_sha256[:12], output)

    def test_dry_run_with_extra_file_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(tmp)
            report = fixture.dir / "accuracy.csv"
            report.write_text("column,accuracy\n", encoding="utf-8")
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = upload_r2.main(
                    [
                        "--dry-run",
                        "--manifest",
                        str(fixture.manifest),
                        "--file",
                        str(report),
                    ],
                    runner=exploding_runner,
                )
        self.assertEqual(code, 0)
        self.assertIn("accuracy.csv", buffer.getvalue())

    def test_dry_run_custom_bucket_and_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(tmp)
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = upload_r2.main(
                    [
                        "--dry-run",
                        "--manifest",
                        str(fixture.manifest),
                        "--bucket",
                        "census-data-staging",
                        "--prefix",
                        "staging/run-1",
                    ],
                    runner=exploding_runner,
                )
            output = buffer.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("census-data-staging/staging/run-1/rows.parquet", output)

    def test_malformed_manifest_exits_1_and_uploads_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "manifest.json"
            bad.write_text("{oops", encoding="utf-8")
            err = io.StringIO()
            out = io.StringIO()
            with redirect_stdout(out):
                stderr, sys.stderr = sys.stderr, err
                try:
                    code = upload_r2.main(
                        ["--manifest", str(bad)], runner=exploding_runner
                    )
                finally:
                    sys.stderr = stderr

        self.assertEqual(code, 1)
        self.assertIn("not valid JSON", err.getvalue())
        self.assertEqual(out.getvalue(), "")

    def test_missing_manifest_exits_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            err = io.StringIO()
            with redirect_stdout(io.StringIO()):
                stderr, sys.stderr = sys.stderr, err
                try:
                    code = upload_r2.main(
                        ["--manifest", str(Path(tmp) / "absent.json")],
                        runner=exploding_runner,
                    )
                finally:
                    sys.stderr = stderr
        self.assertEqual(code, 1)
        self.assertIn("manifest not found", err.getvalue())

    def test_upload_failure_exits_2(self):
        def failing_runner(argv, **_kwargs):
            return subprocess.CompletedProcess(argv, 1)

        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(tmp)
            err = io.StringIO()
            with redirect_stdout(io.StringIO()):
                stderr, sys.stderr = sys.stderr, err
                try:
                    code = upload_r2.main(
                        ["--manifest", str(fixture.manifest)], runner=failing_runner
                    )
                finally:
                    sys.stderr = stderr
        self.assertEqual(code, 2)
        self.assertIn("wrangler exited 1", err.getvalue())

    def test_missing_wrangler_binary_exits_2(self):
        def absent_runner(argv, **_kwargs):
            raise FileNotFoundError("no such file: wrangler")

        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(tmp)
            err = io.StringIO()
            with redirect_stdout(io.StringIO()):
                stderr, sys.stderr = sys.stderr, err
                try:
                    code = upload_r2.main(
                        ["--manifest", str(fixture.manifest)], runner=absent_runner
                    )
                finally:
                    sys.stderr = stderr
        self.assertEqual(code, 2)
        self.assertIn("could not run wrangler", err.getvalue())


class PlanFormattingTests(unittest.TestCase):
    def test_printed_command_is_shell_quotable(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = ManifestFixture(tmp)
            plan = upload_r2.build_plan(
                upload_r2.load_manifest(fixture.manifest), include_manifest=False
            )
            text = upload_r2.format_plan(
                plan, bucket="census-data", wrangler_cmd="npx wrangler", dry_run=True
            )
            command_line = text.strip().splitlines()[-1].strip()
            # round-trips through shlex, i.e. the operator can copy/paste it
            self.assertEqual(
                shlex.split(command_line),
                upload_r2.wrangler_argv(plan[0], bucket="census-data"),
            )


if __name__ == "__main__":
    unittest.main()

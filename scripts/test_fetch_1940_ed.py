#!/usr/bin/env python3
"""Offline unit tests for scripts/fetch_1940_ed.py.

Stdlib ``unittest`` only, no network, no third-party packages:

    python3 scripts/test_fetch_1940_ed.py
    python3 -m unittest discover -s scripts -p 'test_*.py'
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from typing import Optional, Sequence
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fetch_1940_ed as mod  # noqa: E402

VALID = {
    "schema": mod.MANIFEST_SCHEMA,
    "census_year": 1940,
    "state": "il",
    "ed": "53-51",
    "county": "Livingston County",
    "county_slug": "livingston-county",
    "bucket": "nara-1940-census",
    "region": "us-east-2",
    "enumerated_via": "index",
    "images": [
        {
            "key": "population-schedules/il/livingston-county/ed/53-51/a.jpg",
            "filename": "a.jpg",
            "kind": "schedule",
            "bytes": 100,
            "sha256": "a" * 64,
        },
        {
            "key": "population-schedules/il/livingston-county/ed/53-51/b.jpg",
            "filename": "b.jpg",
            "kind": "schedule",
            "bytes": 200,
            "sha256": "b" * 64,
        },
    ],
}


class ValidateManifestTest(unittest.TestCase):
    def test_valid_manifest_has_no_errors(self):
        self.assertEqual(mod.validate_manifest(VALID), [])

    def test_committed_manifest_is_valid(self):
        path = mod.manifest_path(
            os.path.join(mod.REPO_ROOT, "data", "manifests"), "il", "53-51"
        )
        if not os.path.exists(path):
            self.skipTest(f"{path} not present")
        with open(path, "r", encoding="utf-8") as handle:
            self.assertEqual(mod.validate_manifest(json.load(handle)), [])

    def test_rejects_non_object(self):
        self.assertEqual(mod.validate_manifest([]), ["manifest must be a JSON object"])

    def test_missing_required_field(self):
        broken = copy.deepcopy(VALID)
        del broken["county"]
        self.assertIn("missing required field: county", mod.validate_manifest(broken))

    def test_rejects_wrong_census_year(self):
        broken = copy.deepcopy(VALID)
        broken["census_year"] = 1950
        self.assertTrue(any("census_year" in e for e in mod.validate_manifest(broken)))

    def test_rejects_bad_enumerated_via(self):
        broken = copy.deepcopy(VALID)
        broken["enumerated_via"] = "guess"
        self.assertTrue(any("enumerated_via" in e for e in mod.validate_manifest(broken)))

    def test_rejects_empty_image_list(self):
        broken = copy.deepcopy(VALID)
        broken["images"] = []
        self.assertIn("images must not be empty", mod.validate_manifest(broken))

    def test_rejects_short_or_uppercase_sha256(self):
        for bad in ("abc", "A" * 64, None, 1):
            broken = copy.deepcopy(VALID)
            broken["images"][0]["sha256"] = bad
            self.assertTrue(
                any("sha256" in e for e in mod.validate_manifest(broken)), f"accepted {bad!r}"
            )

    def test_rejects_non_positive_bytes(self):
        for bad in (0, -1, "100", True):
            broken = copy.deepcopy(VALID)
            broken["images"][0]["bytes"] = bad
            self.assertTrue(
                any("bytes" in e for e in mod.validate_manifest(broken)), f"accepted {bad!r}"
            )

    def test_rejects_duplicate_keys_and_filenames(self):
        broken = copy.deepcopy(VALID)
        broken["images"][1] = copy.deepcopy(broken["images"][0])
        errors = mod.validate_manifest(broken)
        self.assertTrue(any("key duplicated" in e for e in errors))
        self.assertTrue(any("filename duplicated" in e for e in errors))

    def test_requires_sha256_on_every_image(self):
        broken = copy.deepcopy(VALID)
        del broken["images"][1]["sha256"]
        self.assertIn("images[1] missing required field: sha256", mod.validate_manifest(broken))


class ManifestWriteTest(unittest.TestCase):
    def test_write_is_idempotent_and_preserves_created_at(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "il-53-51.json")
            self.assertEqual(mod.write_manifest(path, copy.deepcopy(VALID)), "written")
            with open(path, "r", encoding="utf-8") as handle:
                first = json.load(handle)
            self.assertIn("created_at", first)
            with open(path, "rb") as handle:
                before = handle.read()

            self.assertEqual(mod.write_manifest(path, copy.deepcopy(VALID)), "unchanged")
            with open(path, "rb") as handle:
                self.assertEqual(handle.read(), before)

            changed = copy.deepcopy(VALID)
            changed["images"][0]["bytes"] = 999
            self.assertEqual(mod.write_manifest(path, changed), "updated")
            with open(path, "r", encoding="utf-8") as handle:
                second = json.load(handle)
            self.assertEqual(second["created_at"], first["created_at"])

    def test_manifest_path_is_state_scoped(self):
        self.assertTrue(mod.manifest_path("/m", "il", "53-51").endswith("/m/il-53-51.json"))
        self.assertTrue(mod.manifest_path("/m", "OH", "53-51").endswith("/m/oh-53-51.json"))

    def test_partial_manifest_path_is_a_distinct_sibling(self):
        full = mod.manifest_path("/m", "il", "53-51")
        partial = mod.manifest_path("/m", "il", "53-51", partial=True)
        self.assertTrue(partial.endswith("/m/il-53-51-partial.json"))
        self.assertNotEqual(full, partial)


class IndexParsingTest(unittest.TestCase):
    INDEX = {
        "name": "Illinois",
        "county": [
            {
                "name": "Livingston County",
                "ed-summary": [
                    {
                        "ed": "53-51",
                        "description": "SULLIVAN TOWNSHIP OUTSIDE CULLOM VILLAGE",
                        "images": {
                            "schedules": [
                                "population-schedules/il/livingston-county/ed/53-51/b.jpg",
                                "population-schedules/il/livingston-county/ed/53-51/a.jpg",
                            ],
                            "descriptions": ["ed-descriptions/il/livingston-county/d.jpg"],
                        },
                    }
                ],
            }
        ],
    }

    def test_find_ed_in_index(self):
        found = mod.find_ed_in_index(self.INDEX, "53-51")
        self.assertIsNotNone(found)
        county, entry = found
        self.assertEqual(county, "Livingston County")
        self.assertEqual(len(entry["images"]["schedules"]), 2)

    def test_missing_ed_returns_none(self):
        self.assertIsNone(mod.find_ed_in_index(self.INDEX, "99-99"))

    def test_county_slug_derived_from_key(self):
        self.assertEqual(
            mod.county_slug_from_key(
                "population-schedules/il/livingston-county/ed/53-51/a.jpg"
            ),
            "livingston-county",
        )

    def test_ed_prefix(self):
        self.assertEqual(
            mod.ed_prefix("il", "livingston-county", "53-51"),
            "population-schedules/il/livingston-county/ed/53-51/",
        )


class HelperTest(unittest.TestCase):
    def test_repo_relative_strips_repo_root(self):
        inside = os.path.join(mod.REPO_ROOT, "data", "raw", "1940")
        self.assertEqual(mod.repo_relative(inside), os.path.join("data", "raw", "1940"))

    def test_repo_relative_keeps_outside_paths_absolute(self):
        self.assertEqual(mod.repo_relative("/tmp/census/x"), "/tmp/census/x")

    def test_committed_manifest_local_root_is_relative(self):
        path = mod.manifest_path(
            os.path.join(mod.REPO_ROOT, "data", "manifests"), "il", "53-51"
        )
        if not os.path.exists(path):
            self.skipTest(f"{path} not present")
        with open(path, "r", encoding="utf-8") as handle:
            root = json.load(handle).get("local_root", "")
        self.assertFalse(os.path.isabs(root), f"local_root must be repo-relative, got {root!r}")

    def test_endpoint_is_region_specific(self):
        self.assertEqual(
            mod.endpoint_for("nara-1940-census", "us-east-2"),
            "https://nara-1940-census.s3.us-east-2.amazonaws.com",
        )

    def test_sha256_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "x")
            with open(path, "wb") as handle:
                handle.write(b"abc")
            self.assertEqual(
                mod.sha256_file(path),
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            )

    def test_cached_image_is_not_redownloaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "x.jpg")
            with open(path, "wb") as handle:
                handle.write(b"abc")
            digest = mod.sha256_file(path)
            # A network call here would raise; "cached" proves it was skipped.
            status, size, actual = mod.fetch_image("https://invalid.invalid", "k", path, digest)
            self.assertEqual(status, "cached")
            self.assertEqual((size, actual), (3, digest))

    def test_unhashed_local_image_is_rehashed_not_redownloaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "x.jpg")
            with open(path, "wb") as handle:
                handle.write(b"abc")
            status, _, _ = mod.fetch_image("https://invalid.invalid", "k", path, None)
            self.assertEqual(status, "rehashed")


def _list_page(
    keys: Sequence[str],
    *,
    truncated: bool = False,
    token: Optional[str] = None,
    prefixes: Sequence[str] = (),
) -> bytes:
    """Canned ``ListObjectsV2`` XML, shaped like the real S3 response."""
    contents = "".join(
        f"<Contents><Key>{key}</Key><Size>{10 + i}</Size>"
        f"<ETag>&quot;etag-{i}&quot;</ETag></Contents>"
        for i, key in enumerate(keys)
    )
    commons = "".join(f"<CommonPrefixes><Prefix>{p}</Prefix></CommonPrefixes>" for p in prefixes)
    next_token = f"<NextContinuationToken>{token}</NextContinuationToken>" if token else ""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"<IsTruncated>{'true' if truncated else 'false'}</IsTruncated>"
        f"{contents}{commons}{next_token}"
        "</ListBucketResult>"
    ).encode("utf-8")


class S3ListPaginationTest(unittest.TestCase):
    """``s3_list``'s continuation-token loop, exercised offline with canned XML.

    S3 caps a listing response at 1000 keys regardless of ``max-keys``, so this
    loop is load-bearing for any ED that spans more than one page.
    """

    ENDPOINT = "https://example.invalid"

    def test_follows_continuation_token_across_two_pages(self):
        pages = [
            _list_page(["a.jpg"], truncated=True, token="tok-2"),
            _list_page(["b.jpg"]),
        ]
        with mock.patch.object(mod, "http_get", side_effect=pages) as getter:
            objects, common = mod.s3_list(self.ENDPOINT, "prefix/")
        self.assertEqual([o["key"] for o in objects], ["a.jpg", "b.jpg"])
        self.assertEqual(common, [])
        self.assertEqual(getter.call_count, 2)
        first_url, second_url = (call[0][0] for call in getter.call_args_list)
        self.assertNotIn("continuation-token", first_url)
        self.assertIn("continuation-token=tok-2", second_url)

    def test_follows_continuation_token_across_three_pages(self):
        pages = [
            _list_page(["a.jpg"], truncated=True, token="tok-2"),
            _list_page(["b.jpg"], truncated=True, token="tok-3"),
            _list_page(["c.jpg"]),
        ]
        with mock.patch.object(mod, "http_get", side_effect=pages) as getter:
            objects, _ = mod.s3_list(self.ENDPOINT, "prefix/")
        self.assertEqual([o["key"] for o in objects], ["a.jpg", "b.jpg", "c.jpg"])
        self.assertEqual(getter.call_count, 3)
        tokens = [call[0][0] for call in getter.call_args_list]
        self.assertIn("continuation-token=tok-2", tokens[1])
        self.assertIn("continuation-token=tok-3", tokens[2])

    def test_accumulates_common_prefixes_across_pages(self):
        pages = [
            _list_page([], truncated=True, token="tok-2", prefixes=["p/adams-county/"]),
            _list_page([], prefixes=["p/brown-county/", "p/cook-county/"]),
        ]
        with mock.patch.object(mod, "http_get", side_effect=pages):
            objects, common = mod.s3_list(self.ENDPOINT, "p/", delimiter="/")
        self.assertEqual(objects, [])
        self.assertEqual(common, ["p/adams-county/", "p/brown-county/", "p/cook-county/"])

    def test_truncated_without_token_stops_rather_than_looping(self):
        # Defensive guard: a response claiming IsTruncated=true but supplying no
        # NextContinuationToken must return, not re-request the same page forever.
        page = _list_page(["a.jpg"], truncated=True, token=None)
        with mock.patch.object(mod, "http_get", return_value=page) as getter:
            objects, _ = mod.s3_list(self.ENDPOINT, "prefix/")
        self.assertEqual([o["key"] for o in objects], ["a.jpg"])
        self.assertEqual(getter.call_count, 1)

    def test_skips_directory_placeholder_objects_and_parses_fields(self):
        page = _list_page(["prefix/", "prefix/a.jpg"])
        with mock.patch.object(mod, "http_get", return_value=page):
            objects, _ = mod.s3_list(self.ENDPOINT, "prefix/")
        self.assertEqual(objects, [{"key": "prefix/a.jpg", "size": 11, "etag": "etag-1"}])

    def test_passes_prefix_delimiter_and_page_size(self):
        with mock.patch.object(mod, "http_get", return_value=_list_page(["a.jpg"])) as getter:
            mod.s3_list(self.ENDPOINT, "population-schedules/il/", delimiter="/", page_size=7)
        url = getter.call_args_list[0][0][0]
        self.assertIn("list-type=2", url)
        self.assertIn("prefix=population-schedules%2Fil%2F", url)
        self.assertIn("delimiter=%2F", url)
        self.assertIn("max-keys=7", url)


class MainErrorHandlingTest(unittest.TestCase):
    """``main()`` must turn network failures into one clean line, not a traceback."""

    def _args(self, tmp, *extra):
        return [
            "--ed", "53-51",
            "--state", "il",
            "--out", os.path.join(tmp, "raw"),
            "--manifest-dir", os.path.join(tmp, "manifests"),
            "--cache-dir", os.path.join(tmp, "cache"),
            "--no-index-cache",
            *extra,
        ]

    def _run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = mod.main(argv)
        return code, err.getvalue()

    def test_http_error_exits_non_zero_with_a_clean_message(self):
        failure = urllib.error.HTTPError(
            "https://example.invalid/metadata/json/il.json", 403, "Forbidden", {}, None
        )
        self.addCleanup(failure.close)  # HTTPError is file-like; avoids a ResourceWarning
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(mod, "http_get", side_effect=failure):
                code, err = self._run_main(self._args(tmp))
        self.assertEqual(code, 1)
        self.assertIn("error: network request failed", err)
        self.assertNotIn("Traceback", err)

    def test_exhausted_retries_runtime_error_exits_non_zero(self):
        failure = RuntimeError("GET failed after 4 attempts: https://example.invalid (timeout)")
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(mod, "http_get", side_effect=failure):
                code, err = self._run_main(self._args(tmp))
        self.assertEqual(code, 1)
        self.assertIn("error: network request failed", err)
        self.assertIn("GET failed after 4 attempts", err)

    def test_download_failure_mid_run_is_reported_cleanly(self):
        failure = urllib.error.URLError("nodename nor servname provided")
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                mod, "resolve_ed", return_value=("index", ["k/a.jpg"], [], "livingston-county", "Livingston County")
            ), mock.patch.object(mod, "http_get", side_effect=failure):
                code, err = self._run_main(self._args(tmp))
        self.assertEqual(code, 1)
        self.assertIn("error: network request failed", err)
        self.assertNotIn("Traceback", err)

    def test_keyboard_interrupt_still_exits_130(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(mod, "run", side_effect=KeyboardInterrupt):
                code, err = self._run_main(self._args(tmp))
        self.assertEqual(code, 130)
        self.assertIn("interrupted", err)

    def test_system_exit_paths_are_not_swallowed(self):
        # SystemExit does not subclass Exception, and the new except clause is
        # narrow, so the existing clean-exit enumeration errors are unaffected.
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(mod, "load_state_index", return_value=None):
                with self.assertRaises(SystemExit) as caught:
                    self._run_main(self._args(tmp, "--source", "index"))
        self.assertIn("no index for 'il'", str(caught.exception))


class LimitWritesPartialManifestTest(unittest.TestCase):
    """``--limit`` must never overwrite the committed full manifest."""

    KEYS = [f"population-schedules/il/livingston-county/ed/53-51/{n}.jpg" for n in "abcd"]

    def _args(self, tmp, *extra):
        return mod.build_parser().parse_args([
            "--ed", "53-51",
            "--state", "il",
            "--out", os.path.join(tmp, "raw"),
            "--manifest-dir", os.path.join(tmp, "manifests"),
            "--cache-dir", os.path.join(tmp, "cache"),
            "--no-index-cache",
            *extra,
        ])

    @contextlib.contextmanager
    def _offline(self):
        def fake_fetch(endpoint, key, dest, known=None, dry_run=False):
            if dry_run:
                return "planned", 0, ""
            return "downloaded", 100, format(abs(hash(key)) % (1 << 64), "064x")

        with mock.patch.object(
            mod,
            "resolve_ed",
            return_value=("index", list(self.KEYS), [], "livingston-county", "Livingston County"),
        ), mock.patch.object(mod, "fetch_image", side_effect=fake_fetch):
            with contextlib.redirect_stdout(io.StringIO()):
                yield

    def test_limited_run_writes_partial_sibling_and_leaves_full_manifest_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            full = mod.manifest_path(os.path.join(tmp, "manifests"), "il", "53-51")
            partial = mod.manifest_path(os.path.join(tmp, "manifests"), "il", "53-51", partial=True)

            with self._offline():
                self.assertEqual(mod.run(self._args(tmp)), 0)
            with open(full, "rb") as handle:
                before = handle.read()

            with self._offline():
                self.assertEqual(mod.run(self._args(tmp, "--limit", "2")), 0)

            with open(full, "rb") as handle:
                self.assertEqual(handle.read(), before, "--limit overwrote the full manifest")
            self.assertTrue(os.path.exists(partial), "no -partial.json sibling written")
            with open(partial, "r", encoding="utf-8") as handle:
                written = json.load(handle)
            self.assertTrue(written["partial"])
            self.assertEqual(len(written["images"]), 2)
            self.assertEqual(json.loads(before)["image_count"], len(self.KEYS))
            self.assertNotIn("partial", json.loads(before))

    def test_limit_with_dry_run_writes_no_manifest_at_all(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self._offline():
                self.assertEqual(mod.run(self._args(tmp, "--limit", "2", "--dry-run")), 0)
            self.assertEqual(os.listdir(os.path.join(tmp, "manifests")) if os.path.isdir(
                os.path.join(tmp, "manifests")) else [], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)

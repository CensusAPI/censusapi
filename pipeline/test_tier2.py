"""Tier-2 tests: backend selection, the $0 stub path, and the live API path.

Both paths are exercised. The live path is tested without a network call and
without a real key, by driving :meth:`AnthropicVisionBackend._results` (the reply
parser and cost split) directly and by stubbing ``urllib.request.urlopen``.
"""

from __future__ import annotations

import json
import os
import unittest
from unittest import mock

from pipeline import cost as cost_mod
from pipeline import layout as layout_mod
from pipeline import tier2 as tier2_mod
from pipeline import tier1 as tier1_mod


def make_cell(selector: str = "7", line: int = 42) -> layout_mod.CellRef:
    layout = layout_mod.load_layout()
    return next(
        c
        for c in layout_mod.enumerate_cells(layout, "B")
        if c.line == line and str(c.column_number) == str(selector)
    )


class _FakeCrop:
    """Stands in for a PIL image; only ``size``/``convert``/``save`` are used."""

    def __init__(self, width: int = 100, height: int = 40) -> None:
        self.width, self.height = width, height

    def convert(self, mode):  # pragma: no cover - trivial
        return self

    def save(self, target, format=None):  # pragma: no cover - trivial
        if hasattr(target, "write"):
            target.write(b"png")


def request(cell_id_selector: str = "7", *, text="guess", confidence=0.3):
    cell = make_cell(cell_id_selector)
    return tier2_mod.Tier2Request(
        cell=cell,
        crop=_FakeCrop(),
        tier1=tier1_mod.CellRead(
            cell.cell_id, text, confidence, 1, "tesseract:strip",
            alternates=("raw",), ink_fraction=0.2, model_id="tesseract/5",
        ),
        page_label="m-t0627-00837-01077.jpg",
    )


class SelectionTests(unittest.TestCase):
    def test_auto_without_a_key_selects_the_stub(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            backend = tier2_mod.select_backend("auto")
        self.assertIsInstance(backend, tier2_mod.StubTier2Backend)
        self.assertTrue(backend.stubbed)
        self.assertIn("ANTHROPIC_API_KEY", backend.describe())

    def test_auto_with_a_key_selects_the_live_api(self) -> None:
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test"}, clear=True):
            backend = tier2_mod.select_backend("auto")
        self.assertIsInstance(backend, tier2_mod.AnthropicVisionBackend)
        self.assertFalse(backend.stubbed)

    def test_auto_never_picks_the_claude_cli_even_when_present(self) -> None:
        """A resolvable binary is not an authenticated session.

        Silently spending an operator's session budget because ``claude`` happened
        to be on PATH is not an acceptable default, so the CLI is opt-in only.
        """
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch("shutil.which", return_value="/usr/local/bin/claude"):
            backend = tier2_mod.select_backend("auto")
        self.assertIsInstance(backend, tier2_mod.StubTier2Backend)

    def test_explicit_api_without_a_key_fails_loudly(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(tier2_mod.Tier2Error) as caught:
                tier2_mod.select_backend("api")
        self.assertIn("ANTHROPIC_API_KEY", str(caught.exception))
        self.assertIn("--tier2 stub", str(caught.exception))

    def test_explicit_claude_cli_without_a_binary_fails_loudly(self) -> None:
        with mock.patch("shutil.which", return_value=None):
            with self.assertRaises(tier2_mod.Tier2Error):
                tier2_mod.select_backend("claude-cli")

    def test_explicit_stub_always_available(self) -> None:
        backend = tier2_mod.select_backend("stub")
        self.assertTrue(backend.available())
        self.assertTrue(backend.stubbed)

    def test_unknown_choice_rejected(self) -> None:
        with self.assertRaises(ValueError):
            tier2_mod.select_backend("magic")


class StubBackendTests(unittest.TestCase):
    def test_makes_no_network_call_and_costs_nothing(self) -> None:
        backend = tier2_mod.StubTier2Backend()
        requests = [request("7"), request("15")]
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network!")):
            results = backend.read(requests)
        self.assertEqual(2, len(results))
        for result in results:
            self.assertTrue(result.stubbed)
            self.assertEqual(0.0, result.usd)
            self.assertEqual(0, result.input_tokens)
            self.assertEqual(0, result.output_tokens)

    def test_tier1_reading_stands(self) -> None:
        result = tier2_mod.StubTier2Backend().read([request("7", text="guess", confidence=0.31)])[0]
        self.assertEqual("guess", result.text)
        self.assertAlmostEqual(0.31, result.confidence)

    def test_applying_a_stub_result_keeps_the_cell_at_tier_1(self) -> None:
        """Critical: a stubbed cell must stay unsettled.

        Recording it as if Tier-2 had read it would poison the idempotency cache
        into never revisiting it once credentials arrive.
        """
        req = request("7", text="guess", confidence=0.31)
        result = tier2_mod.StubTier2Backend().read([req])[0]
        folded = tier2_mod.apply_result(result, req.tier1)
        self.assertEqual(1, folded.tier)
        self.assertAlmostEqual(0.31, folded.confidence)
        self.assertIn("would escalate", folded.note)
        self.assertIn("stubbed", folded.note)
        self.assertFalse(folded.settled)


class PromptTests(unittest.TestCase):
    def test_prompt_lists_every_cell_id_in_order(self) -> None:
        requests = [request("7"), request("15"), request("28")]
        prompt = tier2_mod.build_prompt(requests)
        positions = [prompt.index(r.cell.cell_id) for r in requests]
        self.assertEqual(sorted(positions), positions)
        self.assertIn("ditto", prompt)
        self.assertIn("JSON", prompt)

    def test_prompt_version_is_recorded(self) -> None:
        self.assertTrue(tier2_mod.PROMPT_VERSION)
        self.assertEqual(tier2_mod.PROMPT_VERSION, tier2_mod.Tier2Result("c", "t", 0.5).prompt_version)


class ReplyParsingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.backend = tier2_mod.AnthropicVisionBackend(model="claude-sonnet-4-6")
        self.requests = [request("7"), request("11")]

    def reply(self) -> str:
        return json.dumps({
            "cells": [
                {
                    "id": self.requests[0].cell.cell_id,
                    "text": "Zollinger, Lee W",
                    "confidence": 0.93,
                    "alternates": ["Zollinger, Lee W."],
                },
                {"id": self.requests[1].cell.cell_id, "text": "57", "confidence": 0.88},
            ]
        })

    def test_parses_and_splits_cost(self) -> None:
        results = self.backend._results(self.requests, self.reply(), 1500, 300, 0.009)
        self.assertEqual(2, len(results))
        self.assertEqual("Zollinger, Lee W", results[0].text)
        self.assertAlmostEqual(0.93, results[0].confidence)
        self.assertEqual(("Zollinger, Lee W.",), results[0].alternates)
        self.assertAlmostEqual(0.009, sum(r.usd for r in results), places=6)
        for result in results:
            self.assertFalse(result.stubbed)
            self.assertEqual("claude-sonnet-4-6", result.model_id)

    def test_tolerates_prose_and_code_fences(self) -> None:
        wrapped = "Sure!\n```json\n" + self.reply() + "\n```\nHope that helps."
        results = self.backend._results(self.requests, wrapped, 10, 10, 0.001)
        self.assertEqual("Zollinger, Lee W", results[0].text)

    def test_omitted_cell_falls_back_to_tier_1(self) -> None:
        partial = json.dumps({"cells": [
            {"id": self.requests[0].cell.cell_id, "text": "ok", "confidence": 0.9}
        ]})
        results = self.backend._results(self.requests, partial, 10, 10, 0.002)
        missing = next(r for r in results if r.cell_id == self.requests[1].cell.cell_id)
        self.assertIn("omitted", missing.error)
        self.assertEqual(self.requests[1].tier1.text, missing.text)

    def test_confidence_is_clamped(self) -> None:
        wild = json.dumps({"cells": [
            {"id": self.requests[0].cell.cell_id, "text": "x", "confidence": 4.2},
            {"id": self.requests[1].cell.cell_id, "text": "y", "confidence": -1},
        ]})
        results = self.backend._results(self.requests, wild, 1, 1, 0.0)
        self.assertEqual(1.0, results[0].confidence)
        self.assertEqual(0.0, results[1].confidence)

    def test_ids_outside_the_batch_are_ignored(self) -> None:
        spoofed = json.dumps({"cells": [
            {"id": "L99.not_a_cell", "text": "junk", "confidence": 1.0},
            {"id": self.requests[0].cell.cell_id, "text": "ok", "confidence": 0.9},
        ]})
        results = self.backend._results(self.requests, spoofed, 1, 1, 0.0)
        self.assertEqual({r.cell.cell_id for r in self.requests},
                         {r.cell_id for r in results})

    def test_non_json_reply_raises(self) -> None:
        with self.assertRaises(tier2_mod.Tier2Error):
            self.backend._results(self.requests, "I cannot read these.", 1, 1, 0.0)

    def test_reply_without_cells_array_raises(self) -> None:
        with self.assertRaises(tier2_mod.Tier2Error):
            self.backend._results(self.requests, '{"answer": "no"}', 1, 1, 0.0)

    def test_applying_a_live_result_promotes_the_cell_to_tier_2(self) -> None:
        results = self.backend._results(self.requests, self.reply(), 1500, 300, 0.009)
        folded = tier2_mod.apply_result(results[0], self.requests[0].tier1)
        self.assertEqual(2, folded.tier)
        self.assertAlmostEqual(0.93, folded.confidence)
        self.assertEqual("claude-sonnet-4-6", folded.model_id)
        self.assertEqual(tier2_mod.PROMPT_VERSION, folded.prompt_version)
        self.assertTrue(folded.settled)


@unittest.skipUnless(
    __import__("importlib").util.find_spec("PIL") is not None, "needs Pillow"
)
class LiveApiTransportTests(unittest.TestCase):
    """Exercise the live path's request construction without touching the network."""

    def test_posts_images_and_prompt_and_bills_from_usage(self) -> None:
        from PIL import Image

        cell = make_cell("7")
        req = tier2_mod.Tier2Request(
            cell=cell,
            crop=Image.new("L", (120, 60), 255),
            tier1=tier1_mod.CellRead(cell.cell_id, "guess", 0.2, 1, "m"),
            page_label="p",
        )
        payload = {
            "content": [{"type": "text", "text": json.dumps(
                {"cells": [{"id": cell.cell_id, "text": "Zollinger", "confidence": 0.9}]}
            )}],
            "usage": {"input_tokens": 1200, "output_tokens": 40},
        }
        captured = {}

        class _Response:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                return json.dumps(payload).encode("utf-8")

        def fake_urlopen(http_request, timeout=None):
            captured["url"] = http_request.full_url
            captured["headers"] = {k.lower(): v for k, v in http_request.headers.items()}
            captured["body"] = json.loads(http_request.data.decode("utf-8"))
            return _Response()

        backend = tier2_mod.AnthropicVisionBackend(model="claude-sonnet-4-6")
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test"}, clear=True), \
             mock.patch("urllib.request.urlopen", fake_urlopen):
            results = backend.read([req])

        self.assertEqual(tier2_mod.API_URL, captured["url"])
        self.assertEqual("sk-test", captured["headers"]["x-api-key"])
        self.assertEqual(tier2_mod.API_VERSION, captured["headers"]["anthropic-version"])
        content = captured["body"]["messages"][0]["content"]
        # Interleaved layout: per-cell id label, then its image, then the prompt.
        self.assertEqual("text", content[0]["type"])
        self.assertIn(cell.cell_id, content[0]["text"])
        self.assertEqual("image", content[1]["type"])
        self.assertEqual("base64", content[1]["source"]["type"])
        self.assertEqual("text", content[-1]["type"])
        self.assertIn(cell.cell_id, content[-1]["text"])

        self.assertEqual("Zollinger", results[0].text)
        expected = cost_mod.token_cost("claude-sonnet-4-6", 1200, 40)
        self.assertAlmostEqual(expected, results[0].usd, places=8)
        self.assertGreater(results[0].usd, 0.0)

    def test_missing_key_raises_before_any_request(self) -> None:
        backend = tier2_mod.AnthropicVisionBackend()
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch("urllib.request.urlopen", side_effect=AssertionError("network!")):
            with self.assertRaises(tier2_mod.Tier2Error):
                backend.read([])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()


from pipeline import tier2


class ParseReplySalvageTest(unittest.TestCase):
    def _requests(self, ids):
        return [
            type("R", (), {"cell": type("C", (), {"cell_id": i})()})()
            for i in ids
        ]

    def test_malformed_reply_salvages_good_cells(self):
        # cell b has an unescaped inner quote -> whole-reply json.loads fails
        text = (
            '{"cells": ['
            '{"id": "a", "text": "Zollinger Lee W", "confidence": 0.9},\n'
            '{"id": "b", "text": "said "hired" man", "confidence": 0.5},\n'
            '{"id": "c", "text": "Illinois", "confidence": 0.95}\n'
            "]}"
        )
        out = tier2._parse_reply(text, self._requests(["a", "b", "c"]))
        self.assertIn("a", out)
        self.assertIn("c", out)
        self.assertNotIn("b", out)

    def test_totally_unparseable_reply_raises(self):
        with self.assertRaises(tier2.Tier2Error):
            tier2._parse_reply("{ nothing useful here", self._requests(["a"]))


class ReplyFormatTests(unittest.TestCase):
    """The terser ``lines`` reply format (issue #93 / phase0.md §7.4 lever 1)."""

    def _requests(self, ids):
        return [
            type("R", (), {"cell": type("C", (), {"cell_id": i})()})()
            for i in ids
        ]

    def test_json_stays_the_default_and_reproducible_format(self) -> None:
        prompt = tier2.build_prompt([request("7")])
        self.assertIn("JSON", prompt)
        self.assertEqual(tier2.PROMPT_VERSION, tier2.PROMPT_VERSION_JSON)

    def test_lines_prompt_asks_for_the_terser_format(self) -> None:
        prompt = tier2.build_prompt([request("7")], reply_format=tier2.REPLY_FORMAT_LINES)
        self.assertNotIn("JSON", prompt)
        self.assertIn("|", prompt)

    def test_each_reply_format_has_its_own_prompt_version(self) -> None:
        self.assertNotEqual(
            tier2.prompt_version_for(tier2.REPLY_FORMAT_JSON),
            tier2.prompt_version_for(tier2.REPLY_FORMAT_LINES),
        )
        self.assertTrue(tier2.prompt_version_for(tier2.REPLY_FORMAT_LINES))

    def test_unknown_reply_format_rejected(self) -> None:
        with self.assertRaises(ValueError):
            tier2.prompt_version_for("xml")
        with self.assertRaises(ValueError):
            tier2.build_reply([("a", "x", 0.5)], reply_format="xml")

    def test_build_reply_lines_round_trips_through_parse(self) -> None:
        cells = [("a", "Zollinger, Lee W", 0.93), ("b", "57", 0.88)]
        reply = tier2.build_reply(cells, reply_format=tier2.REPLY_FORMAT_LINES)
        self.assertEqual(2, reply.count("\n") + 1)
        out = tier2._parse_reply(reply, self._requests(["a", "b"]), reply_format=tier2.REPLY_FORMAT_LINES)
        self.assertEqual("Zollinger, Lee W", out["a"]["text"])
        self.assertAlmostEqual(0.93, out["a"]["confidence"])
        self.assertEqual("57", out["b"]["text"])

    def test_build_reply_json_round_trips_through_parse(self) -> None:
        cells = [("a", "Zollinger", 0.9)]
        reply = tier2.build_reply(cells, reply_format=tier2.REPLY_FORMAT_JSON)
        out = tier2._parse_reply(reply, self._requests(["a"]), reply_format=tier2.REPLY_FORMAT_JSON)
        self.assertEqual("Zollinger", out["a"]["text"])

    def test_lines_reply_is_smaller_than_json_for_the_same_content(self) -> None:
        cells = [("a", "Zollinger, Lee W", 0.93), ("b", "57", 0.88), ("c", "Head", 0.7)]
        json_reply = tier2.build_reply(cells, reply_format=tier2.REPLY_FORMAT_JSON)
        lines_reply = tier2.build_reply(cells, reply_format=tier2.REPLY_FORMAT_LINES)
        self.assertLess(len(lines_reply), len(json_reply))

    def test_echoed_empty_cell_notation_is_read_as_blank(self) -> None:
        out = tier2._parse_reply('a|""|0.95\nb|"|0.80', self._requests(["a", "b"]),
                                 reply_format=tier2.REPLY_FORMAT_LINES)
        self.assertEqual("", out["a"]["text"])
        self.assertEqual('"', out["b"]["text"])  # a lone quote is a real ditto mark

    def test_truncated_lines_reply_salvages_every_complete_line(self) -> None:
        """A model reply cut off mid-cell (token limit) must not kill the batch.

        Every complete line before the cut still salvages; only the incomplete
        trailing fragment is dropped, at most costing itself.
        """
        text = (
            "a|Zollinger Lee W|0.90\n"
            "b|57|0.85\n"
            "c|Hea"  # truncated mid-line: no second '|', no confidence
        )
        out = tier2._parse_reply(text, self._requests(["a", "b", "c"]), reply_format=tier2.REPLY_FORMAT_LINES)
        self.assertIn("a", out)
        self.assertIn("b", out)
        self.assertNotIn("c", out)
        self.assertEqual("Zollinger Lee W", out["a"]["text"])
        self.assertEqual("57", out["b"]["text"])

    def test_malformed_confidence_drops_only_that_line(self) -> None:
        text = "a|Zollinger|0.9\nb|Illinois|not-a-number\nc|Head|0.7"
        out = tier2._parse_reply(text, self._requests(["a", "b", "c"]), reply_format=tier2.REPLY_FORMAT_LINES)
        self.assertIn("a", out)
        self.assertIn("c", out)
        self.assertNotIn("b", out)

    def test_lines_tolerates_a_code_fence(self) -> None:
        text = "```\na|Zollinger|0.9\nb|57|0.8\n```"
        out = tier2._parse_reply(text, self._requests(["a", "b"]), reply_format=tier2.REPLY_FORMAT_LINES)
        self.assertEqual({"a", "b"}, set(out))

    def test_ids_outside_the_batch_are_ignored_in_lines_format(self) -> None:
        text = "spoofed|junk|1.0\na|ok|0.9"
        out = tier2._parse_reply(text, self._requests(["a"]), reply_format=tier2.REPLY_FORMAT_LINES)
        self.assertEqual({"a"}, set(out))

    def test_totally_unparseable_lines_reply_raises(self) -> None:
        with self.assertRaises(tier2.Tier2Error):
            tier2._parse_reply("nothing here at all", self._requests(["a"]), reply_format=tier2.REPLY_FORMAT_LINES)

    def test_reading_containing_a_pipe_still_parses_via_maxsplit(self) -> None:
        """The confidence is always the text after the *last* '|' on the line."""
        text = "a|price | 12|0.8"
        out = tier2._parse_reply(text, self._requests(["a"]), reply_format=tier2.REPLY_FORMAT_LINES)
        self.assertEqual("price | 12", out["a"]["text"])
        self.assertAlmostEqual(0.8, out["a"]["confidence"])


class BackendReplyFormatTests(unittest.TestCase):
    """The reply-format switch threaded through the live backends."""

    def test_backend_defaults_to_json(self) -> None:
        backend = tier2_mod.AnthropicVisionBackend(model="claude-sonnet-4-6")
        self.assertEqual(tier2_mod.REPLY_FORMAT_JSON, backend.reply_format)
        self.assertEqual(tier2_mod.PROMPT_VERSION_JSON, backend.prompt_version)

    def test_backend_can_be_configured_for_the_lines_format(self) -> None:
        backend = tier2_mod.AnthropicVisionBackend(
            model="claude-sonnet-4-6", reply_format=tier2_mod.REPLY_FORMAT_LINES
        )
        self.assertEqual(tier2_mod.REPLY_FORMAT_LINES, backend.reply_format)
        self.assertEqual(tier2_mod.PROMPT_VERSION_LINES, backend.prompt_version)

    def test_results_use_the_lines_parser_and_stamp_the_lines_prompt_version(self) -> None:
        backend = tier2_mod.AnthropicVisionBackend(
            model="claude-sonnet-4-6", reply_format=tier2_mod.REPLY_FORMAT_LINES
        )
        requests = [request("7"), request("11")]
        reply = (
            f"{requests[0].cell.cell_id}|Zollinger, Lee W|0.93\n"
            f"{requests[1].cell.cell_id}|57|0.88"
        )
        results = backend._results(requests, reply, 100, 20, 0.001)
        self.assertEqual("Zollinger, Lee W", results[0].text)
        self.assertEqual(tier2_mod.PROMPT_VERSION_LINES, results[0].prompt_version)
        self.assertEqual((), results[0].alternates)  # the lines format has no alternates field

    def test_claude_cli_backend_forwards_reply_format(self) -> None:
        backend = tier2_mod.ClaudeCliBackend(
            binary="/usr/local/bin/claude", model="claude-sonnet-4-6",
            reply_format=tier2_mod.REPLY_FORMAT_LINES,
        )
        self.assertEqual(tier2_mod.REPLY_FORMAT_LINES, backend.reply_format)
        self.assertEqual(tier2_mod.PROMPT_VERSION_LINES, backend.prompt_version)


class LeanCliBackendTests(unittest.TestCase):
    """The CLI backend, against a stand-in ``claude`` binary (no network, $0)."""

    def setUp(self):
        import stat
        import sys
        import tempfile

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = os.path.join(tmp.name, "call.json")
        self.binary = os.path.join(tmp.name, "claude")
        with open(self.binary, "w", encoding="utf-8") as handle:
            handle.write(f"""#!{sys.executable}
import json, os, sys
message = json.loads(sys.stdin.read())
json.dump({{"argv": sys.argv[1:], "message": message}}, open({self.log!r}, "w"))
ids = [b["text"].split('"')[1] for b in message["message"]["content"]
       if b["type"] == "text" and b["text"].startswith("Next image")]
bad = os.environ.get("FAKE_CLAUDE_FAIL")
print(json.dumps({{"type": "system"}}))
print(json.dumps({{"type": "result", "is_error": bool(bad), "total_cost_usd": 0.5,
    "usage": {{"input_tokens": 2, "cache_creation_input_tokens": 98, "output_tokens": 10}},
    "result": bad or json.dumps([{{"id": i, "text": "M", "confidence": 0.9}} for i in ids])}}))
""")
        os.chmod(self.binary, os.stat(self.binary).st_mode | stat.S_IXUSR)

    def requests(self, n):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("needs Pillow")
        cells = [c for c in layout_mod.enumerate_cells(layout_mod.load_layout(), "A")
                 if c.column_name == "sex"][:n]
        return [tier2_mod.Tier2Request(
            cell=c, crop=Image.new("L", (40, 40), 200), page_label="p",
            tier1=tier1_mod.CellRead(cell_id=c.cell_id, text="", confidence=0.1, tier=1,
                                     method="t")) for c in cells]

    def test_sends_crops_inline_with_the_requested_model_and_no_tools(self):
        backend = tier2_mod.ClaudeCliBackend(
            binary=self.binary, model="claude-opus-5-6", effort="low")
        results = backend.read(self.requests(3))
        self.assertEqual(["M"] * 3, [r.text for r in results])
        self.assertAlmostEqual(0.5, sum(r.usd for r in results))
        with open(self.log, encoding="utf-8") as handle:
            call = json.load(handle)
        argv = call["argv"]
        self.assertEqual("claude-opus-5-6", argv[argv.index("--model") + 1])
        self.assertEqual("low", argv[argv.index("--effort") + 1])
        self.assertEqual("", argv[argv.index("--tools") + 1])
        kinds = [b["type"] for b in call["message"]["message"]["content"]]
        self.assertEqual(["text", "image"] * 3 + ["text"], kinds)

    def test_cli_error_is_raised_not_parsed(self):
        with mock.patch.dict(os.environ, {"FAKE_CLAUDE_FAIL": "usage limit reached"}):
            with self.assertRaisesRegex(tier2_mod.Tier2Error, "usage limit"):
                tier2_mod.ClaudeCliBackend(binary=self.binary).read(self.requests(1))

    def test_spending_cap_leaves_the_rest_unread(self):
        from PIL import Image

        from pipeline import cost as cost_mod
        from pipeline import run as run_mod

        requests = self.requests(36)
        reads = {r.cell.cell_id: r.tier1 for r in requests}
        registration = mock.Mock()
        registration.padded_box.return_value = (0, 0, 40, 40)
        ledger = cost_mod.CostLedger()
        backend = tier2_mod.ClaudeCliBackend(binary=self.binary)
        run_mod._run_tier2(
            Image.new("L", (100, 100), 200), registration, [r.cell for r in requests],
            reads, backend, ledger.page("p"), ledger=ledger, workers=1, max_usd=0.4)
        read = sum(1 for r in reads.values() if r.tier == 2)
        self.assertLess(read, 36)
        self.assertGreaterEqual(read, 12)


class AnchorHouseholdFormatEquivalenceTests(unittest.TestCase):
    """Issue #93's accuracy guard: "a terser reply must not cost correctness".

    A live paid Tier-2 pass would be needed to see whether the *model* reads a
    crop differently under the two prompts -- that needs credentials this
    environment does not have (see the PR description). What this test does
    check, with no network at all: given the *same* correct transcription (the
    anchor household graded in docs/phase0.md §7.5), the terser format's own
    parsing and salvage code round-trips it losslessly -- so switching formats
    cannot itself be the source of a correctness regression on real content.
    """

    def _requests(self, ids):
        return [
            type("R", (), {"cell": type("C", (), {"cell_id": i})()})()
            for i in ids
        ]

    def test_anchor_household_cells_round_trip_identically_in_both_formats(self) -> None:
        sample = cost_mod.MEASURED_SAMPLE_CELLS  # real anchor-household output, §7.5
        ids = [cell_id for cell_id, _, _ in sample]
        requests = self._requests(ids)

        json_reply = tier2_mod.build_reply(sample, reply_format=tier2_mod.REPLY_FORMAT_JSON)
        lines_reply = tier2_mod.build_reply(sample, reply_format=tier2_mod.REPLY_FORMAT_LINES)

        json_out = tier2_mod._parse_reply(json_reply, requests, reply_format=tier2_mod.REPLY_FORMAT_JSON)
        lines_out = tier2_mod._parse_reply(lines_reply, requests, reply_format=tier2_mod.REPLY_FORMAT_LINES)

        self.assertEqual(set(ids), set(json_out))
        self.assertEqual(set(ids), set(lines_out))
        for cell_id, expected_text, expected_confidence in sample:
            self.assertEqual(expected_text, json_out[cell_id]["text"], cell_id)
            self.assertEqual(expected_text, lines_out[cell_id]["text"], cell_id)
            self.assertAlmostEqual(expected_confidence, json_out[cell_id]["confidence"], places=2)
            self.assertAlmostEqual(expected_confidence, lines_out[cell_id]["confidence"], places=2)
        # Identical text in both formats means identical edit distance against
        # ground truth -- the format switch is not itself a source of error.

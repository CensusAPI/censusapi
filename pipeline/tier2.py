"""Tier-2: a capable VLM reads only the cells Tier-1 could not settle.

DESIGN.md §4, tier 2: "capable VLM reads only cells flagged low-confidence --
mostly names and places."

Backends are pluggable behind :class:`Tier2Backend`, and the **stub backend is a
first-class path, not a fallback of last resort**. A live vision pass costs real
money per cell, so the default is cost-safe:

* :class:`AnthropicVisionBackend` -- live, used only when ``ANTHROPIC_API_KEY`` is
  actually present in the environment. Talks to the Messages API over stdlib
  ``urllib``; no SDK dependency, no key ever read from anywhere but the
  environment.
* :class:`ClaudeCliBackend` -- live, via the ``claude`` CLI. **Opt-in only**
  (``--tier2 claude-cli``): a ``claude`` binary on ``PATH`` does not imply an
  authenticated session, and silently spending an operator's session budget
  because a binary happened to resolve is not an acceptable default.
* :class:`StubTier2Backend` -- makes **no network call at all**. Every escalated
  cell keeps its Tier-1 text and confidence, is tagged ``tier2_stubbed``, and is
  counted so the report can state exactly which cells *would* have been billed
  and what a live run would have cost. Spend: $0.

Backend selection happens **once at pipeline start** (:func:`select_backend`),
not per cell, so a run cannot drift between modes halfway through.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from . import cost as cost_mod
from .layout import CellRef
from .tier1 import CellRead

#: Bump when the wording of the read prompt changes -- it is recorded per cell so
#: a future re-read is a diff against a known prompt, per DESIGN.md §4.
PROMPT_VERSION = "1940-cell-read/v1"

#: The two reply formats a Tier-2 backend can be asked for (phase0.md §7.4's
#: first lever). ``json`` is the original, fully-reproducible format and stays
#: the default; ``lines`` is the terser ``id|text|confidence`` format that cuts
#: output tokens/cell severalfold by dropping JSON's per-field punctuation and
#: the (usually empty) ``alternates`` array. Selecting a format is a prompt
#: change, so each has its own :data:`PROMPT_VERSION`-shaped constant below --
#: a cell re-read under a different reply format is a diff against a known
#: prompt, exactly like any other prompt-version bump.
REPLY_FORMAT_JSON = "json"
REPLY_FORMAT_LINES = "lines"
REPLY_FORMATS = (REPLY_FORMAT_JSON, REPLY_FORMAT_LINES)

PROMPT_VERSION_JSON = PROMPT_VERSION
PROMPT_VERSION_LINES = "1940-cell-read/v2-lines"


def prompt_version_for(reply_format: str) -> str:
    if reply_format == REPLY_FORMAT_LINES:
        return PROMPT_VERSION_LINES
    if reply_format == REPLY_FORMAT_JSON:
        return PROMPT_VERSION_JSON
    raise ValueError(f"unknown Tier-2 reply format {reply_format!r}; expected one of {REPLY_FORMATS}")

#: Recorded for names read from a shared image of several rows (:mod:`pipeline.namerows`).
PROMPT_VERSION_NAME_ROWS = "1940-name-rows/v1"

API_KEY_ENV = "ANTHROPIC_API_KEY"
API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
DEFAULT_MODEL = "claude-sonnet-4-6"

#: Cells per request. Batching amortises the prompt across several crops, which
#: is the single biggest lever on $/page.
DEFAULT_BATCH = 12

STUB = "stub"
API = "api"
CLAUDE_CLI = "claude-cli"
AUTO = "auto"
BACKEND_CHOICES = (AUTO, API, CLAUDE_CLI, STUB)


class Tier2Error(RuntimeError):
    pass


@dataclass
class Tier2Request:
    """One low-confidence cell, with the crop and the context needed to read it."""

    cell: CellRef
    crop: object  # PIL.Image.Image
    tier1: CellRead
    page_label: str
    #: Set when the whole batch is read from one image of several rows.
    rows_image: Optional[object] = None

    def context(self) -> str:
        return (
            f"line {self.cell.line}, column {self.cell.column_number or self.cell.code_letter}: "
            f"{self.cell.column_label} (type {self.cell.column_type})"
        )


@dataclass
class Tier2Result:
    cell_id: str
    text: Optional[str]
    confidence: float
    alternates: Tuple[str, ...] = ()
    model_id: str = ""
    prompt_version: str = PROMPT_VERSION
    stubbed: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0
    error: str = ""


# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #

_INSTRUCTIONS_COMMON = (
    "You are transcribing cropped cells from a 1940 US Census population schedule "
    "(microfilm, cursive handwriting by a single enumerator). For each cell, return "
    "exactly what is written, preserving the enumerator's spelling and abbreviations. "
    "A ditto mark (\", do., or a vertical stroke) means 'same as the cell above' -- "
    "return the literal ditto mark, not the resolved value. An empty cell is \"\". "
    "Do not guess a plausible name if the writing is illegible: return your best "
    "reading and a low confidence.\n\n"
)

_INSTRUCTIONS_JSON = _INSTRUCTIONS_COMMON + (
    "Reply with JSON only, no prose:\n"
    '{"cells": [{"id": "<cell id>", "text": "<reading>", '
    '"confidence": <0.0-1.0>, "alternates": ["<other plausible reading>"]}]}'
)

#: The terser reply format (phase0.md §7.4's first lever): one line per cell,
#: no JSON punctuation, no ``alternates`` array. Output tokens are priced ~5x
#: input, and the JSON format carries ~25 tokens/cell mostly as structure this
#: format drops.
_INSTRUCTIONS_LINES = _INSTRUCTIONS_COMMON + (
    "Reply with exactly one line per cell, no header, no prose, no code fence, "
    "in this pipe-delimited format:\n"
    "<cell id>|<reading>|<confidence 0.0-1.0>\n"
    "One line per cell id listed below, in that order. If a reading itself "
    "contains a `|` character, still emit only two more `|` after it -- the "
    "confidence is always the text after the *last* `|` on the line."
)

# Backward-compatible name: existing callers imported ``_INSTRUCTIONS`` directly
# for the JSON-format wording.
_INSTRUCTIONS = _INSTRUCTIONS_JSON


def _instructions_for(reply_format: str) -> str:
    if reply_format == REPLY_FORMAT_LINES:
        return _INSTRUCTIONS_LINES
    if reply_format == REPLY_FORMAT_JSON:
        return _INSTRUCTIONS_JSON
    raise ValueError(f"unknown Tier-2 reply format {reply_format!r}; expected one of {REPLY_FORMATS}")


def build_prompt(requests: Sequence[Tier2Request], reply_format: str = REPLY_FORMAT_JSON) -> str:
    lines = [_instructions_for(reply_format), "", "Cells, in the order the images are attached:"]
    for request in requests:
        lines.append(f"- id {request.cell.cell_id}: {request.context()}")
    return "\n".join(lines)


def build_name_rows_prompt(
    requests: Sequence[Tier2Request], reply_format: str = REPLY_FORMAT_JSON
) -> str:
    lines = [
        "The image shows consecutive rows of the name column, then relationship to head of "
        "household and sex. The printed number at the left of each row is its line number. "
        "A head of household is written surname first; family members below usually have "
        "only given names. Transcribe only the names, one per line number.",
        "",
        _instructions_for(reply_format),
        "",
        "Cells, in order:",
    ]
    lines += [f"- id {r.cell.cell_id}: the name on line {r.cell.line}" for r in requests]
    return "\n".join(lines)


def build_reply(
    cells: Sequence[Tuple[str, str, float]], reply_format: str = REPLY_FORMAT_JSON
) -> str:
    """Build the reply text a model would send for ``cells`` (id, text, confidence).

    Not used on the live path (the model produces its own reply) -- this is for
    tests that round-trip a known-correct reply through :func:`_parse_reply`, and
    for :func:`pipeline.cost.measured_output_tokens_per_cell`, which measures each
    format's output-token cost from real transcribed text instead of assuming one.
    """
    if reply_format == REPLY_FORMAT_LINES:
        return "\n".join(f"{cell_id}|{text}|{confidence:.2f}" for cell_id, text, confidence in cells)
    if reply_format == REPLY_FORMAT_JSON:
        return json.dumps(
            {
                "cells": [
                    {"id": cell_id, "text": text, "confidence": confidence}
                    for cell_id, text, confidence in cells
                ]
            }
        )
    raise ValueError(f"unknown Tier-2 reply format {reply_format!r}; expected one of {REPLY_FORMATS}")


def _png_bytes(image) -> bytes:
    buffer = io.BytesIO()
    image.convert("L").save(buffer, format="PNG")
    return buffer.getvalue()


def _image_block(image) -> dict:
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": base64.b64encode(_png_bytes(image)).decode("ascii"),
        },
    }


def _parse_reply(
    text: str, requests: Sequence[Tier2Request], reply_format: str = REPLY_FORMAT_JSON
) -> Dict[str, dict]:
    """Pull each cell's answer out of a model reply, tolerating fences and prose.

    Dispatches on ``reply_format``: a reply that is not well-formed as a whole
    must not kill the run in either format, so each has its own salvage path that
    recovers every intact cell and drops only the damaged one(s).
    """
    if reply_format == REPLY_FORMAT_LINES:
        return _parse_reply_lines(text, requests)
    if reply_format == REPLY_FORMAT_JSON:
        return _parse_reply_json(text, requests)
    raise ValueError(f"unknown Tier-2 reply format {reply_format!r}; expected one of {REPLY_FORMATS}")


def _parse_reply_json(text: str, requests: Sequence[Tier2Request]) -> Dict[str, dict]:
    """Pull the JSON object out of a model reply, tolerating fences and prose.

    A reply that is not valid JSON as a whole (one unescaped quote inside a
    transcribed name is enough) must not kill the run: fall back to salvaging
    each flat ``{... "id" ...}`` cell object independently, so a single bad
    cell costs at most itself. Cells that cannot be salvaged fall through to
    the caller's missing-entry path (Tier-1 text + an error note).
    """
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise Tier2Error(f"no JSON object in the model reply: {text[:200]!r}")
    try:
        payload = json.loads(text[start : end + 1])
        cells = payload.get("cells")
        if not isinstance(cells, list):
            raise Tier2Error("model reply has no 'cells' array")
    except json.JSONDecodeError:
        cells = []
        for match in re.finditer(r"\{[^{}]*\}", text):
            try:
                obj = json.loads(match.group(0))
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and "id" in obj:
                cells.append(obj)
        if not cells:
            raise Tier2Error(f"unparseable model reply, nothing salvageable: {text[:200]!r}")
    valid = {r.cell.cell_id for r in requests}
    out: Dict[str, dict] = {}
    for entry in cells:
        if isinstance(entry, dict) and entry.get("id") in valid:
            out[str(entry["id"])] = entry
    return out


_LINE_FENCE = re.compile(r"^```\w*$")


def _parse_reply_lines(text: str, requests: Sequence[Tier2Request]) -> Dict[str, dict]:
    """Parse the terser ``id|text|confidence`` reply format, salvaging per line.

    Each line is independent, so a truncated reply -- the model's output cut off
    mid-cell, e.g. by a token limit -- costs at most its own last, incomplete
    line: every earlier, complete line still salvages. That is the same
    per-unit-costs-at-most-itself guarantee :func:`_parse_reply_json` gives the
    JSON format, just applied to lines instead of ``{...}`` objects.
    """
    valid = {r.cell.cell_id for r in requests}
    out: Dict[str, dict] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or _LINE_FENCE.match(line):
            continue
        # The confidence is always the text after the *last* '|', and the id is
        # always the text before the *first* '|' -- so a reading that itself
        # contains a '|' (rare, but the prompt allows it) still parses, and only
        # a line with fewer than two '|' at all (truncated, or stray prose) is
        # dropped.
        first_pipe = line.find("|")
        last_pipe = line.rfind("|")
        if first_pipe < 0 or first_pipe == last_pipe:
            continue
        cell_id = line[:first_pipe].strip()
        cell_text = line[first_pipe + 1 : last_pipe].strip()
        if cell_text == '""':  # the prompt's own notation for an empty cell, echoed
            cell_text = ""
        confidence_str = line[last_pipe + 1 :].strip()
        if cell_id not in valid:
            continue
        try:
            confidence = float(confidence_str)
        except ValueError:
            continue
        out[cell_id] = {"id": cell_id, "text": cell_text, "confidence": confidence}
    if not out:
        raise Tier2Error(f"unparseable line-format model reply, nothing salvageable: {text[:200]!r}")
    return out


# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #


class Tier2Backend:
    """Read a batch of cell crops; return text + confidence + alternates."""

    name = "abstract"
    model_id = "abstract"
    prompt_version = PROMPT_VERSION
    stubbed = False
    batch_size = DEFAULT_BATCH

    def available(self) -> bool:
        raise NotImplementedError

    def describe(self) -> str:
        raise NotImplementedError

    def read(self, requests: Sequence[Tier2Request]) -> List[Tier2Result]:
        raise NotImplementedError


class StubTier2Backend(Tier2Backend):
    """The required $0 path: record what would escalate, call nothing.

    Every escalated cell keeps its Tier-1 reading and confidence and is flagged
    ``tier2_stubbed`` in the Parquet provenance. The run completes end to end and
    produces a valid work unit -- it simply has not had its hard cells read yet,
    which is a *state the schema can express* rather than a failure.
    """

    name = STUB
    model_id = "stub/none"
    stubbed = True

    def __init__(self, reason: str = "no Tier-2 credentials in the environment") -> None:
        self.reason = reason

    def available(self) -> bool:
        return True

    def describe(self) -> str:
        return f"stub (no network calls, $0): {self.reason}"

    def read(self, requests: Sequence[Tier2Request]) -> List[Tier2Result]:
        return [
            Tier2Result(
                cell_id=request.cell.cell_id,
                text=request.tier1.text,
                confidence=request.tier1.confidence,
                alternates=request.tier1.alternates,
                model_id=self.model_id,
                stubbed=True,
                usd=0.0,
            )
            for request in requests
        ]


class AnthropicVisionBackend(Tier2Backend):
    """Live Claude vision via the Messages API (stdlib ``urllib``, no SDK).

    Only ever constructed when :func:`select_backend` has confirmed
    ``ANTHROPIC_API_KEY`` is set. The key is read from the environment at call
    time and never stored, logged, or written to any output.
    """

    name = API

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        max_tokens: int = 8192,
        timeout: float = 180.0,
        batch_size: int = DEFAULT_BATCH,
        price_in: Optional[float] = None,
        price_out: Optional[float] = None,
        effort: Optional[str] = None,
        reply_format: str = REPLY_FORMAT_JSON,
    ) -> None:
        self.model_id = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.batch_size = batch_size
        self.price_in = price_in
        self.price_out = price_out
        self.reply_format = reply_format
        self.prompt_version = prompt_version_for(reply_format)

    def available(self) -> bool:
        return bool(os.environ.get(API_KEY_ENV))

    def describe(self) -> str:
        return f"live Anthropic Messages API, model {self.model_id} (billed per call)"

    def read(self, requests: Sequence[Tier2Request]) -> List[Tier2Result]:
        import urllib.error  # noqa: PLC0415
        import urllib.request  # noqa: PLC0415

        key = os.environ.get(API_KEY_ENV)
        if not key:
            raise Tier2Error(f"{API_KEY_ENV} is not set")
        content = self._content(requests)
        body = json.dumps(
            {
                "model": self.model_id,
                "max_tokens": self.max_tokens,
                "messages": [{"role": "user", "content": content}],
                # output_config.effort is GA (no beta header); omit entirely when unset
                # so pre-effort models see a byte-identical request.
                **({"output_config": {"effort": self.effort}} if self.effort else {}),
            }
        ).encode("utf-8")
        http = urllib.request.Request(
            API_URL,
            data=body,
            headers={
                "content-type": "application/json",
                "x-api-key": key,
                "anthropic-version": API_VERSION,
            },
        )
        try:
            with urllib.request.urlopen(http, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:  # pragma: no cover - network
            detail = exc.read().decode("utf-8", "replace")[:400]
            raise Tier2Error(f"Anthropic API returned {exc.code}: {detail}") from exc
        except OSError as exc:  # pragma: no cover - network
            raise Tier2Error(f"Anthropic API request failed: {exc}") from exc

        text = "".join(
            block.get("text", "") for block in payload.get("content", []) if isinstance(block, dict)
        )
        usage = payload.get("usage") or {}
        input_tokens = int(usage.get("input_tokens") or 0)
        output_tokens = int(usage.get("output_tokens") or 0)
        usd = cost_mod.token_cost(
            self.model_id,
            input_tokens,
            output_tokens,
            price_in=self.price_in,
            price_out=self.price_out,
        )
        return self._results(requests, text, input_tokens, output_tokens, usd)

    def _content(self, requests: Sequence[Tier2Request]) -> List[dict]:
        """Message content: each crop preceded by its label, then the prompt."""
        if requests and requests[0].rows_image is not None:
            return [
                _image_block(requests[0].rows_image),
                {"type": "text", "text": build_name_rows_prompt(requests, self.reply_format)},
            ]
        content: List[dict] = []
        for request in requests:
            # Anchor attribution: a text label BEFORE each image ties the cell id
            # to the crop directly. Without it the model must count images against
            # a trailing id list, and off-by-one misattribution (neighboring
            # columns' answers landing under the wrong id) dominates the error
            # rate -- observed live on frame 01077.
            content.append(
                {
                    "type": "text",
                    "text": f'Next image = cell id "{request.cell.cell_id}" ({request.context()}):',
                }
            )
            content.append(_image_block(request.crop))
        content.append({"type": "text", "text": build_prompt(requests, reply_format=self.reply_format)})
        return content

    def _results(
        self,
        requests: Sequence[Tier2Request],
        text: str,
        input_tokens: int,
        output_tokens: int,
        usd: float,
    ) -> List[Tier2Result]:
        parsed = _parse_reply(text, requests, reply_format=self.reply_format)
        share = usd / len(requests) if requests else 0.0
        tokens_in = input_tokens // max(1, len(requests))
        tokens_out = output_tokens // max(1, len(requests))
        rows = bool(requests) and requests[0].rows_image is not None
        prompt_version = PROMPT_VERSION_NAME_ROWS if rows else self.prompt_version
        results: List[Tier2Result] = []
        for request in requests:
            entry = parsed.get(request.cell.cell_id)
            if entry is None:
                results.append(
                    Tier2Result(
                        cell_id=request.cell.cell_id,
                        text=request.tier1.text,
                        confidence=request.tier1.confidence,
                        alternates=request.tier1.alternates,
                        model_id=self.model_id,
                        prompt_version=prompt_version,
                        input_tokens=tokens_in,
                        output_tokens=tokens_out,
                        usd=share,
                        error="model reply omitted this cell",
                    )
                )
                continue
            # The terser "lines" format has no alternates field at all (that
            # array is most of what it saves), so this is always empty there.
            alternates = entry.get("alternates") or []
            results.append(
                Tier2Result(
                    cell_id=request.cell.cell_id,
                    text=str(entry.get("text", "")),
                    confidence=max(0.0, min(1.0, float(entry.get("confidence") or 0.0))),
                    alternates=tuple(str(a) for a in alternates if a),
                    model_id=self.model_id,
                    prompt_version=prompt_version,
                    input_tokens=tokens_in,
                    output_tokens=tokens_out,
                    usd=share,
                )
            )
        return results


class ClaudeCliBackend(AnthropicVisionBackend):
    """Live Claude vision by shelling out to the ``claude`` CLI.

    Opt-in only. Useful on a machine with an authenticated CLI session but no API
    key. Cost comes from the CLI's own ``total_cost_usd`` when it reports one,
    which is more accurate than a price-table estimate.

    Crops go inline in the message and the agent is switched off (no tools, MCP
    servers or settings, one-line system prompt). Asking a full agent session to
    Read each crop from disk measured about 6x the cost per cell for the same reads.
    """

    SYSTEM_PROMPT = (
        "You transcribe handwritten US census cells exactly as written. "
        "Reply only in the requested format."
    )

    name = CLAUDE_CLI
    SESSION_DEFAULT = "claude-cli/session-default"

    def __init__(self, binary: Optional[str] = None, timeout: float = 300.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.binary = binary or shutil.which("claude")
        self.timeout = timeout
        self.model_id = kwargs.get("model", self.SESSION_DEFAULT)

    def available(self) -> bool:
        return bool(self.binary)

    def describe(self) -> str:
        return f"live `claude` CLI at {self.binary}, model {self.model_id} (billed to the session's account)"

    def read(self, requests: Sequence[Tier2Request]) -> List[Tier2Result]:
        if not self.binary:
            raise Tier2Error("no `claude` binary on PATH")
        argv = [
            self.binary, "-p", "--system-prompt", self.SYSTEM_PROMPT, "--tools", "",
            "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence",
            "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
        ]
        if self.model_id != self.SESSION_DEFAULT:
            argv += ["--model", self.model_id]
        if self.effort:
            argv += ["--effort", self.effort]
        message = json.dumps(
            {"type": "user", "message": {"role": "user", "content": self._content(requests)}}
        )
        # An empty working directory, so no project instructions reach the prompt.
        with tempfile.TemporaryDirectory(prefix="censusapi-tier2-") as tmp:
            try:
                proc = subprocess.run(
                    argv, input=message + "\n", capture_output=True, text=True,
                    timeout=self.timeout, cwd=tmp,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise Tier2Error(f"`claude` CLI failed: {exc}") from exc
        envelope = None
        for line in proc.stdout.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and event.get("type") == "result":
                envelope = event
        if proc.returncode != 0 or envelope is None or envelope.get("is_error"):
            detail = (envelope or {}).get("result") or proc.stderr or proc.stdout
            raise Tier2Error(f"`claude` CLI exited {proc.returncode}: {str(detail)[:400]}")
        text = envelope.get("result")
        usage = envelope.get("usage") or {}
        usd = float(envelope.get("total_cost_usd") or 0.0)
        return self._results(
            requests,
            str(text or ""),
            sum(int(usage.get(k) or 0) for k in (
                "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")),
            int(usage.get("output_tokens") or 0),
            usd,
        )


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #


def select_backend(choice: str = AUTO, **kwargs) -> Tier2Backend:
    """Resolve the Tier-2 backend once, at pipeline start.

    ``auto`` picks the live API backend if -- and only if -- ``ANTHROPIC_API_KEY``
    is present, and otherwise the $0 stub. The ``claude`` CLI is never selected
    automatically: a resolvable binary is not an authenticated session, and
    quietly spending an operator's session budget is not a safe default.
    """
    if choice not in BACKEND_CHOICES:
        raise ValueError(f"unknown Tier-2 backend {choice!r}; expected one of {BACKEND_CHOICES}")
    if choice == STUB:
        return StubTier2Backend("--tier2 stub requested")
    if choice == API:
        backend = AnthropicVisionBackend(**kwargs)
        if not backend.available():
            raise Tier2Error(
                f"--tier2 api requested but {API_KEY_ENV} is not set. Export the key, "
                "or use --tier2 stub for a $0 run."
            )
        return backend
    if choice == CLAUDE_CLI:
        backend = ClaudeCliBackend(**kwargs)
        if not backend.available():
            raise Tier2Error(
                "--tier2 claude-cli requested but no `claude` binary is on PATH."
            )
        return backend
    # auto
    api = AnthropicVisionBackend(**kwargs)
    if api.available():
        return api
    return StubTier2Backend(
        f"{API_KEY_ENV} is not set (the `claude` CLI is not used automatically -- "
        "pass --tier2 claude-cli to opt in)"
    )


def apply_result(result: Tier2Result, tier1: CellRead) -> CellRead:
    """Fold a Tier-2 result back into the cell's current best read.

    A stubbed result keeps the cell at tier 1 -- the cell has *not* been read by
    Tier-2, and recording it as if it had would poison the idempotency cache into
    never revisiting it once credentials arrive.
    """
    if result.stubbed:
        return CellRead(
            cell_id=tier1.cell_id,
            text=tier1.text,
            confidence=tier1.confidence,
            tier=1,
            method=tier1.method,
            alternates=tier1.alternates,
            ink_fraction=tier1.ink_fraction,
            model_id=tier1.model_id,
            prompt_version=tier1.prompt_version,
            note="would escalate to Tier-2; stubbed ($0), Tier-1 read stands",
        )
    if result.error and result.text is None:
        return tier1
    return CellRead(
        cell_id=tier1.cell_id,
        text=result.text,
        confidence=result.confidence,
        tier=2,
        method=f"tier2:{result.model_id}",
        alternates=result.alternates or tier1.alternates,
        ink_fraction=tier1.ink_fraction,
        model_id=result.model_id,
        prompt_version=result.prompt_version,
        note=result.error or f"Tier-1 read was {tier1.text!r} @ {tier1.confidence:.2f}",
    )

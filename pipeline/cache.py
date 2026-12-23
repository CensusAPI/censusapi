"""Idempotency: make a re-run a diff, not a migration.

DESIGN.md §4: "Re-runs touch only Tier-2/3 cells -- never the settled 95%", and
"a 2029 re-read of a 2027 unit is a diff, not a migration".

Every cell read is cached under a key that names everything a read depends on::

    (source image SHA256, layout_version, cell id)

``layout_version`` here is the template version plus the registration geometry
version (``1.0.0+geom2``), since either one changes which pixels a cell covers. The image hash comes from the **committed manifest**, not from re-hashing the
file, so the cache key ties a transcription to the exact bytes the work-unit
contract promises (``docs/phase0.md`` §5). A cell is re-processed only when:

* it has no cache entry at all; or
* its cached confidence is below the Tier-2 escalation threshold *and* it has not
  already had a Tier-2 read (i.e. it is genuinely still unsettled); or
* the source image hash changed (a different scan), or ``layout_version`` changed
  (a re-calibrated template) -- either of which changes the key, so the old entry
  is simply not found.

The important consequence, and the one the test suite asserts: on an unchanged
re-run with the same backend, **zero cells are cropped and zero OCR/API calls are
made**. Cells that settled at high Tier-1 confidence are not re-read; cells that
already got a Tier-2 read are not re-read either. Only cells still below
threshold are revisited -- which is precisely the behaviour that makes a
better model cheap to deploy later.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .tier1 import TIER2_THRESHOLD, CellRead

SCHEMA = "censusapi/cell-cache/v1"


def cache_key(image_sha256: str, layout_version: str, cell_id: str) -> str:
    return f"{image_sha256}|{layout_version}|{cell_id}"


@dataclass
class CacheStats:
    """What a run did, in cache terms. The idempotency proof lives here."""

    reused: int = 0
    reprocessed: int = 0
    new: int = 0
    invalidated_unsettled: int = 0

    @property
    def touched(self) -> int:
        return self.reprocessed + self.new

    def as_dict(self) -> Dict[str, int]:
        return {
            "reused": self.reused,
            "reprocessed": self.reprocessed,
            "new": self.new,
            "touched": self.touched,
            "invalidated_unsettled": self.invalidated_unsettled,
        }


class CellCache:
    """A JSON-backed store of per-cell reads, keyed by content not by position."""

    def __init__(self, path: Optional[str] = None, threshold: float = TIER2_THRESHOLD) -> None:
        self.path = path
        self.threshold = threshold
        self.entries: Dict[str, dict] = {}
        self.stats = CacheStats()
        self._loaded_from: Optional[str] = None

    # --- persistence ------------------------------------------------------- #

    @classmethod
    def load(cls, path: Optional[str], threshold: float = TIER2_THRESHOLD) -> "CellCache":
        cache = cls(path=path, threshold=threshold)
        if not path or not os.path.exists(path):
            return cache
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if data.get("schema") != SCHEMA:
            raise ValueError(
                f"{path}: unexpected cache schema {data.get('schema')!r} (want {SCHEMA!r}). "
                "Delete the file to rebuild from scratch."
            )
        cache.entries = dict(data.get("entries") or {})
        cache._loaded_from = path
        return cache

    def save(self, path: Optional[str] = None) -> Optional[str]:
        target = path or self.path
        if not target:
            return None
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        payload = {"schema": SCHEMA, "threshold": self.threshold, "entries": self.entries}
        directory = os.path.dirname(os.path.abspath(target))
        handle = tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=directory, delete=False, suffix=".tmp"
        )
        try:
            json.dump(payload, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            handle.close()
        os.replace(handle.name, target)
        return target

    # --- the decision ------------------------------------------------------ #

    def settled(self, entry: dict) -> bool:
        """Is this cached read final for the current threshold?

        Tier-2 reads are final regardless of confidence -- Tier-2 is the top of
        the ladder this pipeline implements, so re-reading a Tier-2 cell with the
        same model would only spend money to get the same answer. Tier-3
        (disagreement arbitration between two independent Tier-2 reads) is where
        those cells go next, and that is future work, not a re-run of this pass.
        """
        if int(entry.get("tier") or 0) >= 2:
            return True
        if entry.get("method", "").startswith("not-transcribed"):
            return True
        return float(entry.get("confidence") or 0.0) >= self.threshold

    def lookup(
        self, image_sha256: str, layout_version: str, cell_id: str
    ) -> Optional[CellRead]:
        """A settled cached read for this cell, or ``None`` if work is needed."""
        entry = self.entries.get(cache_key(image_sha256, layout_version, cell_id))
        if entry is None:
            return None
        if not self.settled(entry):
            return None
        return CellRead.from_dict(entry)

    def partition(
        self,
        image_sha256: str,
        layout_version: str,
        cells: Sequence["object"],
    ) -> Tuple[List[object], Dict[str, CellRead]]:
        """Split cells into (needs work, already settled).

        The returned "needs work" list is the *only* thing the caller crops or
        reads, which is what makes the re-run cheap rather than merely
        idempotent in its output.
        """
        todo: List[object] = []
        settled: Dict[str, CellRead] = {}
        for cell in cells:
            cell_id = getattr(cell, "cell_id")
            entry = self.entries.get(cache_key(image_sha256, layout_version, cell_id))
            if entry is None:
                self.stats.new += 1
                todo.append(cell)
                continue
            if self.settled(entry):
                self.stats.reused += 1
                settled[cell_id] = CellRead.from_dict(entry)
                continue
            self.stats.reprocessed += 1
            self.stats.invalidated_unsettled += 1
            todo.append(cell)
        return todo, settled

    def put(self, image_sha256: str, layout_version: str, read: CellRead, **provenance) -> None:
        entry = read.as_dict()
        entry.update(provenance)
        self.entries[cache_key(image_sha256, layout_version, read.cell_id)] = entry

    def put_many(
        self, image_sha256: str, layout_version: str, reads: Iterable[CellRead], **provenance
    ) -> None:
        for read in reads:
            self.put(image_sha256, layout_version, read, **provenance)

    # --- introspection ----------------------------------------------------- #

    def __len__(self) -> int:
        return len(self.entries)

    def unsettled_count(self) -> int:
        return sum(1 for entry in self.entries.values() if not self.settled(entry))

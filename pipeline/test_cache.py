"""Idempotency tests: a re-run must touch only cells that are still unsettled."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from pipeline import cache as cache_mod
from pipeline import layout as layout_mod
from pipeline import tier1 as tier1_mod

SHA = "a" * 64
OTHER_SHA = "b" * 64
VERSION = "1.0.0"


def read(cell_id: str, confidence: float, tier: int = 1, method: str = "m") -> tier1_mod.CellRead:
    return tier1_mod.CellRead(cell_id, "text", confidence, tier, method)


class KeyTests(unittest.TestCase):
    def test_key_includes_image_layout_and_cell(self) -> None:
        key = cache_mod.cache_key(SHA, VERSION, "L42.main_07_name")
        self.assertIn(SHA, key)
        self.assertIn(VERSION, key)
        self.assertIn("L42.main_07_name", key)

    def test_different_image_or_layout_gives_a_different_key(self) -> None:
        base = cache_mod.cache_key(SHA, VERSION, "c")
        self.assertNotEqual(base, cache_mod.cache_key(OTHER_SHA, VERSION, "c"))
        self.assertNotEqual(base, cache_mod.cache_key(SHA, "2.0.0", "c"))


class SettledTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cache = cache_mod.CellCache(threshold=0.8)

    def test_high_confidence_tier1_is_settled(self) -> None:
        self.assertTrue(self.cache.settled({"tier": 1, "confidence": 0.9}))

    def test_low_confidence_tier1_is_not(self) -> None:
        self.assertFalse(self.cache.settled({"tier": 1, "confidence": 0.4}))

    def test_tier2_is_settled_regardless_of_confidence(self) -> None:
        """Re-reading a Tier-2 cell with the same model would just re-buy the answer."""
        self.assertTrue(self.cache.settled({"tier": 2, "confidence": 0.1}))

    def test_not_transcribed_cells_are_settled(self) -> None:
        self.assertTrue(
            self.cache.settled({"tier": 0, "confidence": 1.0, "method": "not-transcribed:office_use"})
        )

    def test_threshold_is_respected(self) -> None:
        strict = cache_mod.CellCache(threshold=0.95)
        self.assertFalse(strict.settled({"tier": 1, "confidence": 0.9}))


class PartitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.layout = layout_mod.load_layout()
        cls.cells = layout_mod.enumerate_cells(cls.layout, "B")[:60]

    def test_first_run_touches_everything(self) -> None:
        cache = cache_mod.CellCache(threshold=0.8)
        todo, settled = cache.partition(SHA, VERSION, self.cells)
        self.assertEqual(len(self.cells), len(todo))
        self.assertEqual({}, settled)
        self.assertEqual(len(self.cells), cache.stats.new)
        self.assertEqual(0, cache.stats.reused)

    def test_second_run_touches_only_unsettled_cells(self) -> None:
        """The core idempotency claim (DESIGN.md §4)."""
        cache = cache_mod.CellCache(threshold=0.8)
        cache.partition(SHA, VERSION, self.cells)
        # Settle two thirds, leave one third unsettled.
        unsettled_ids = set()
        for index, cell in enumerate(self.cells):
            confidence = 0.4 if index % 3 == 0 else 0.95
            if confidence < 0.8:
                unsettled_ids.add(cell.cell_id)
            cache.put(SHA, VERSION, read(cell.cell_id, confidence))

        second = cache_mod.CellCache(threshold=0.8)
        second.entries = dict(cache.entries)
        todo, settled = second.partition(SHA, VERSION, self.cells)

        self.assertEqual(unsettled_ids, {c.cell_id for c in todo})
        self.assertEqual(len(self.cells) - len(unsettled_ids), len(settled))
        self.assertEqual(0, second.stats.new)
        self.assertEqual(len(unsettled_ids), second.stats.touched)

    def test_fully_settled_page_is_not_touched_at_all(self) -> None:
        """Zero re-crops and zero re-reads on unchanged, settled input."""
        cache = cache_mod.CellCache(threshold=0.8)
        for cell in self.cells:
            cache.put(SHA, VERSION, read(cell.cell_id, 0.99))
        second = cache_mod.CellCache(threshold=0.8)
        second.entries = dict(cache.entries)
        todo, settled = second.partition(SHA, VERSION, self.cells)
        self.assertEqual([], todo)
        self.assertEqual(0, second.stats.touched)
        self.assertEqual(len(self.cells), second.stats.reused)

    def test_a_changed_image_hash_invalidates_everything(self) -> None:
        cache = cache_mod.CellCache(threshold=0.8)
        for cell in self.cells:
            cache.put(SHA, VERSION, read(cell.cell_id, 0.99))
        todo, settled = cache.partition(OTHER_SHA, VERSION, self.cells)
        self.assertEqual(len(self.cells), len(todo))
        self.assertEqual({}, settled)

    def test_a_changed_layout_version_invalidates_everything(self) -> None:
        cache = cache_mod.CellCache(threshold=0.8)
        for cell in self.cells:
            cache.put(SHA, VERSION, read(cell.cell_id, 0.99))
        todo, _ = cache.partition(SHA, "2.0.0", self.cells)
        self.assertEqual(len(self.cells), len(todo))

    def test_tier2_cells_survive_a_re_run(self) -> None:
        cache = cache_mod.CellCache(threshold=0.8)
        for cell in self.cells:
            cache.put(SHA, VERSION, read(cell.cell_id, 0.2, tier=2, method="tier2:m"))
        todo, settled = cache.partition(SHA, VERSION, self.cells)
        self.assertEqual([], todo)
        self.assertEqual(len(self.cells), len(settled))

    def test_lookup_returns_none_for_unsettled(self) -> None:
        cache = cache_mod.CellCache(threshold=0.8)
        cache.put(SHA, VERSION, read("c1", 0.3))
        cache.put(SHA, VERSION, read("c2", 0.9))
        self.assertIsNone(cache.lookup(SHA, VERSION, "c1"))
        self.assertIsNone(cache.lookup(SHA, VERSION, "missing"))
        self.assertIsNotNone(cache.lookup(SHA, VERSION, "c2"))

    def test_unsettled_count(self) -> None:
        cache = cache_mod.CellCache(threshold=0.8)
        cache.put(SHA, VERSION, read("c1", 0.3))
        cache.put(SHA, VERSION, read("c2", 0.9))
        self.assertEqual(1, cache.unsettled_count())


class PersistenceTests(unittest.TestCase):
    def test_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "nested", "cache.json")
            cache = cache_mod.CellCache(path=path, threshold=0.8)
            cache.put(SHA, VERSION, read("c1", 0.9), updated_at="2026-07-30T00:00:00Z")
            cache.save()
            self.assertTrue(os.path.exists(path))

            loaded = cache_mod.CellCache.load(path, threshold=0.8)
            self.assertEqual(1, len(loaded))
            entry = loaded.lookup(SHA, VERSION, "c1")
            self.assertIsNotNone(entry)
            self.assertEqual("text", entry.text)

    def test_missing_file_loads_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = cache_mod.CellCache.load(os.path.join(tmp, "absent.json"))
            self.assertEqual(0, len(cache))

    def test_unknown_schema_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cache.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"schema": "something/else", "entries": {}}, handle)
            with self.assertRaises(ValueError) as caught:
                cache_mod.CellCache.load(path)
            self.assertIn("Delete the file", str(caught.exception))

    def test_save_is_atomic(self) -> None:
        """A crash mid-save must not leave a truncated cache behind."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cache.json")
            cache = cache_mod.CellCache(path=path)
            cache.put(SHA, VERSION, read("c1", 0.9))
            cache.save()
            leftovers = [n for n in os.listdir(tmp) if n.endswith(".tmp")]
            self.assertEqual([], leftovers)
            with open(path, "r", encoding="utf-8") as handle:
                json.load(handle)  # valid JSON, not a partial write

    def test_save_without_a_path_is_a_no_op(self) -> None:
        self.assertIsNone(cache_mod.CellCache().save())


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

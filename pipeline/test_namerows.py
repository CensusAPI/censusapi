"""Names read from one image of several consecutive rows."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from pipeline import cost as cost_mod
from pipeline import namerows, tier1, tier2
from pipeline import run as run_mod

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None


def cell(line, column, supplementary=False):
    return SimpleNamespace(
        cell_id=f"L{line}.{column}{'.s' if supplementary else ''}", line=line, column_name=column,
        column_label=column, column_number=7, code_letter=None, column_type="text",
        supplementary=supplementary,
        box=(100 if column == "name" else 400, line * 40, 390 if column == "name" else 450, line * 40 + 40),
    )


class Registration:
    @staticmethod
    def padded_box(box, pad_x, pad_y):
        return tuple(box)


class Backend(tier2.AnthropicVisionBackend):
    """Live request building with the network call replaced."""

    def __init__(self):
        super().__init__(model="claude-sonnet-5-6", reply_format=tier2.REPLY_FORMAT_LINES)
        self.sent = []

    def read(self, requests):
        self.sent.append((list(requests), self._content(requests)))
        reply = "\n".join(f"{r.cell.cell_id}|name {r.cell.line}|0.9" for r in requests)
        return self._results(requests, reply, 100, 50, 0.01)


class GroupTests(unittest.TestCase):
    def test_a_side_of_forty_lines_makes_four_blocks_of_ten(self):
        blocks = namerows.group_lines(range(41, 81), 10)
        self.assertEqual([(b[0], b[-1]) for b in blocks], [(41, 50), (51, 60), (61, 70), (71, 80)])


@unittest.skipIf(Image is None, "Pillow is not installed")
class RunTests(unittest.TestCase):
    def go(self, wanted, name_rows=10):
        cells = [cell(n, c) for n in range(1, 21) for c in ("name", "sex")] + [cell(3, "name", True)]
        reads = {c.cell_id: tier1.CellRead(cell_id=c.cell_id, text="", confidence=0.0, tier=1, method="ink")
                 for c in cells}
        backend, ledger = Backend(), cost_mod.CostLedger()
        run_mod._run_tier2(
            Image.new("L", (600, 1000), 200), Registration, [c for c in cells if wanted(c)], reads,
            backend, ledger.page("p.jpg"), ledger=ledger, cells=cells, name_rows=name_rows,
        )
        return backend, reads

    def test_names_share_one_image_and_everything_else_keeps_its_own_crop(self):
        backend, reads = self.go(lambda c: True)
        rows = [s for s in backend.sent if s[0][0].rows_image is not None]
        self.assertEqual(sorted(len(r) for r, _ in rows), [10, 10])
        for requests, content in rows:
            self.assertEqual([b["type"] for b in content], ["image", "text"])
            self.assertTrue(all(namerows.is_name(r.cell) for r in requests))
        self.assertEqual(reads["L7.name"].text, "name 7")
        self.assertEqual(reads["L7.name"].prompt_version, tier2.PROMPT_VERSION_NAME_ROWS)
        self.assertEqual(reads["L3.name.s"].prompt_version, tier2.PROMPT_VERSION_LINES)
        self.assertEqual(sum(len(r) for r, _ in backend.sent), 41)

    def test_only_unread_names_are_asked_for_but_the_image_keeps_all_rows(self):
        backend, _ = self.go(lambda c: c.cell_id == "L5.name")
        (requests, content), = backend.sent
        self.assertEqual([r.cell.line for r in requests], [5])
        self.assertIn("L5.name", content[1]["text"])
        self.assertNotIn("L6.name", content[1]["text"])
        self.assertGreater(requests[0].rows_image.height, 10 * 40)

    def test_off_means_every_cell_is_read_from_its_own_crop(self):
        backend, _ = self.go(lambda c: True, name_rows=0)
        self.assertTrue(all(r.rows_image is None for requests, _ in backend.sent for r in requests))

    def test_the_option_is_off_by_default(self):
        self.assertEqual(run_mod.build_parser().parse_args([]).tier2_name_rows, 0)


if __name__ == "__main__":
    unittest.main()

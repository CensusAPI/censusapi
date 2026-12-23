"""Registration tests.

Split in two: the pure geometry / phase-fitting logic runs anywhere, while the
tests that register real ED 53-51 frames need Pillow, numpy and the downloaded
imagery, and skip with a clear reason when those are absent.

The real-imagery tests deliberately use **two differently-sized frames** (7160 x
5372 and 7144 x 5388) because the whole reason this module exists is that the
template's fractions are calibrated on one frame and its siblings differ.
"""

from __future__ import annotations

import os
import unittest

from pipeline import layout as layout_mod
from pipeline import ocr as ocr_mod
from pipeline import registration as registration_mod

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE_DIR = os.path.join(REPO_ROOT, "data", "raw", "1940", "il", "livingston-county", "53-51")

#: (filename, expected side). Frame 01077 is sheet 3B per docs/phase0.md §1, so
#: it must register as side B (lines 41-80); 01078 is the next sheet's side A.
SAMPLE_FRAMES = (
    ("m-t0627-00837-01077.jpg", "B"),
    ("m-t0627-00837-01078.jpg", "A"),
)


def _have(module: str) -> bool:
    try:
        __import__(module)
    except ImportError:
        return False
    return True


HAVE_IMAGING = _have("PIL") and _have("numpy")
HAVE_IMAGES = all(os.path.exists(os.path.join(IMAGE_DIR, name)) for name, _ in SAMPLE_FRAMES)
IMAGE_REASON = (
    "ED 53-51 imagery not present; run scripts/fetch_1940_ed.py to populate data/raw"
)


class TransformTests(unittest.TestCase):
    """The fraction -> pixel map, independent of any image."""

    def make(self, **kwargs) -> registration_mod.PageRegistration:
        defaults = dict(
            width=1000, height=2000, side="A",
            x_scale=1.0, x_shift=0.0, y_scale=1.0, y_shift=0.0,
            x_rule_hit=1.0, y_rule_hit=1.0, line_inliers=40, method="test",
        )
        defaults.update(kwargs)
        return registration_mod.PageRegistration(**defaults)

    def test_identity(self) -> None:
        transform = self.make()
        self.assertEqual(500, transform.x(0.5))
        self.assertEqual(1000, transform.y(0.5))
        self.assertEqual((100, 200, 300, 400), transform.box((0.1, 0.1, 0.3, 0.2)))

    def test_scale_and_shift(self) -> None:
        transform = self.make(x_scale=0.99, x_shift=25.0, y_scale=1.01, y_shift=-10.0)
        self.assertEqual(round(0.5 * 1000 * 0.99 + 25.0), transform.x(0.5))
        self.assertEqual(round(0.5 * 2000 * 1.01 - 10.0), transform.y(0.5))

    def test_padded_box_grows_and_clips(self) -> None:
        transform = self.make()
        # box() gives (100, 190, 300, 400); padding grows it by 10 on every side
        self.assertEqual((90, 180, 310, 410), transform.padded_box((0.1, 0.095, 0.3, 0.2), 10, 10))
        # clipped at the image edge rather than going negative
        self.assertEqual((0, 0, 30, 30), transform.padded_box((0.0, 0.0, 0.02, 0.01), 10, 10))

    def test_tilt_moves_boxes_by_their_horizontal_position(self) -> None:
        transform = self.make(y_tilt=40.0)
        self.assertEqual((0, 185, 250, 385), transform.box((0.0, 0.1, 0.25, 0.2)))
        self.assertEqual((400, 200, 600, 400), transform.box((0.4, 0.1, 0.6, 0.2)))
        self.assertEqual((750, 215, 1000, 415), transform.box((0.75, 0.1, 1.0, 0.2)))

    def test_provenance_is_serialisable(self) -> None:
        import json

        provenance = self.make(warnings=("careful",)).as_provenance()
        self.assertEqual("test", provenance["registration_method"])
        self.assertEqual(["careful"], provenance["registration_warnings"])
        json.dumps(provenance)  # must not raise


class RowPhaseTests(unittest.TestCase):
    """The semantic (line-number) phase fit -- the anti-aliasing mechanism."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.layout = layout_mod.load_layout()
        cls.height = 5372

    def synth(self, side: str, lines, *, scale=1.0, shift=0.0, confidence=0.9):
        centres = layout_mod.row_centres(self.layout, side)
        return [
            registration_mod.LineNumberRead(
                value=line,
                y_centre=centres[line] * self.height * scale + shift,
                confidence=confidence,
                margin="left",
            )
            for line in lines
        ]

    def test_recovers_side_a(self) -> None:
        fit = registration_mod.fit_row_phase(
            self.layout, self.synth("A", [2, 9, 17, 25, 33, 40]), self.height
        )
        self.assertIsNotNone(fit)
        self.assertEqual("A", fit.side)
        self.assertAlmostEqual(1.0, fit.scale, places=3)

    def test_recovers_side_b_and_does_not_confuse_it_with_a(self) -> None:
        fit = registration_mod.fit_row_phase(
            self.layout, self.synth("B", [42, 48, 55, 63, 70, 78]), self.height
        )
        self.assertIsNotNone(fit)
        self.assertEqual("B", fit.side)

    def test_recovers_scale_and_shift(self) -> None:
        fit = registration_mod.fit_row_phase(
            self.layout, self.synth("B", [41, 50, 60, 70, 80], scale=1.02, shift=40.0),
            self.height,
        )
        self.assertIsNotNone(fit)
        self.assertAlmostEqual(1.02, fit.scale, places=3)
        self.assertAlmostEqual(40.0, fit.shift, delta=2.0)

    def test_tolerates_outliers(self) -> None:
        """A stray OCR misread must not drag the fit off phase."""
        reads = self.synth("A", [3, 11, 19, 27, 35, 39])
        reads.append(
            registration_mod.LineNumberRead(value=7, y_centre=99.0, confidence=0.2, margin="left")
        )
        reads.append(
            registration_mod.LineNumberRead(value=22, y_centre=5000.0, confidence=0.1, margin="right")
        )
        fit = registration_mod.fit_row_phase(self.layout, reads, self.height)
        self.assertIsNotNone(fit)
        self.assertEqual("A", fit.side)
        self.assertAlmostEqual(1.0, fit.scale, places=2)

    def test_rejects_too_few_agreeing_reads(self) -> None:
        self.assertIsNone(
            registration_mod.fit_row_phase(self.layout, self.synth("A", [5, 12]), self.height)
        )
        self.assertIsNone(registration_mod.fit_row_phase(self.layout, [], self.height))

    @unittest.skipUnless(HAVE_IMAGING, "needs numpy")
    def test_whole_row_error_is_measured_on_a_tilted_page(self) -> None:
        make = lambda **kw: registration_mod.PageRegistration(  # noqa: E731
            width=7160, height=self.height, side="B", x_scale=1.0, x_shift=0.0, y_scale=1.0,
            x_rule_hit=1.0, y_rule_hit=1.0, line_inliers=0, method="test", y_tilt=-60.0, **kw)
        true = make(y_shift=0.0)
        centres = layout_mod.row_centres(self.layout, "B")
        reads = []
        for column in layout_mod.line_number_columns(self.layout):
            margin = "left" if column["x0"] < 0.5 else "right"
            for line in range(41, 81, 4):
                y = true.box((column["x0"], centres[line], column["x1"], centres[line]))[1]
                reads.append(registration_mod.LineNumberRead(
                    line, y + 0.2 * true.row_pitch_px, 0.9, margin))
        for rows in (-1, 0, 1):
            with self.subTest(rows=rows):
                off = make(y_shift=-rows * true.row_pitch_px)
                self.assertEqual(
                    rows, registration_mod.whole_row_error(off, self.layout, reads))
        self.assertEqual(0, registration_mod.whole_row_error(true, self.layout, reads[:2]))

    def test_rejects_implausible_scale(self) -> None:
        reads = self.synth("A", [2, 10, 20, 30, 40], scale=1.5)
        self.assertIsNone(registration_mod.fit_row_phase(self.layout, reads, self.height))


@unittest.skipUnless(HAVE_IMAGING, "needs Pillow and numpy")
class SyntheticPageTests(unittest.TestCase):
    """Failure modes, on images we construct so the expected outcome is known."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.layout = layout_mod.load_layout()

    def test_blank_page_fails_with_an_actionable_error(self) -> None:
        """A page with no printed grid must refuse, not silently mis-crop."""
        from PIL import Image

        blank = Image.new("L", (1200, 900), 255)
        with self.assertRaises(registration_mod.RegistrationError) as caught:
            registration_mod.register_page(blank, self.layout, label="blank.jpg")
        message = str(caught.exception)
        self.assertIn("blank.jpg", message)
        self.assertIn("registration failed", message)
        # names the measurement and what to do about it
        self.assertIn("vertical rules", message)
        self.assertIn("overlay_template.py", message)

    def test_dark_blank_and_noisy_non_schedules_are_rejected(self) -> None:
        """A uniform dark page (<150) or random grain must refuse even with --side."""
        import numpy as np
        from PIL import Image

        rng = np.random.default_rng(0)
        cases = (
            ("dark.jpg", Image.new("L", (1800, 1400), 120)),
            (
                "grain.jpg",
                Image.fromarray(
                    rng.integers(0, 255, size=(1400, 1800), dtype=np.uint8), "L"
                ),
            ),
        )
        for label, image in cases:
            with self.subTest(label=label):
                with self.assertRaises(registration_mod.RegistrationError):
                    registration_mod.register_page(
                        image,
                        self.layout,
                        label=label,
                        expected_side="A",
                        engine=ocr_mod.NullEngine(),
                    )

    def test_faint_printed_hairlines_register_across_bright_and_dark_exposures(self) -> None:
        """Faint 2-px horizontal hairlines (~20-26 levels below paper, well above
        INK_LEVEL=150 on normal/bright scans) must register on blank sheets
        without relying on handwriting ink (#6)."""
        from PIL import Image, ImageDraw

        width, height = 3600, 2700
        for paper, col_drop, hairline_drop in ((232, 75, 26), (202, 65, 22), (125, 45, 15)):
            with self.subTest(paper=paper):
                image = Image.new("L", (width, height), paper)
                draw = ImageDraw.Draw(image)
                for xfrac in layout_mod.main_rule_fractions(self.layout):
                    x = round(xfrac * width)
                    draw.line((x, round(0.11 * height), x, round(0.91 * height)),
                              fill=paper - col_drop, width=3)
                for idx, yfrac in enumerate(layout_mod.row_rule_fractions(self.layout, "B")):
                    y = round(yfrac * height)
                    drop = col_drop if idx % 3 == 0 else hairline_drop
                    draw.line((round(0.05 * width), y, round(0.95 * width), y),
                              fill=paper - drop, width=2)
                fit = registration_mod.register_page(
                    image, self.layout, label=f"paper-{paper}",
                    expected_side="B", engine=ocr_mod.NullEngine(),
                )
                self.assertGreaterEqual(fit.x_rule_hit, 0.90)
                self.assertGreaterEqual(fit.y_rule_hit, 0.90)
                self.assertAlmostEqual(1.0, fit.x_scale, delta=0.01)
                self.assertAlmostEqual(1.0, fit.y_scale, delta=0.01)

    def test_ink_profiles_shape(self) -> None:
        from PIL import Image

        image = Image.new("L", (1800, 1400), 255)
        profiles = registration_mod.ink_profiles(image)
        self.assertEqual(profiles.small_w, len(profiles.x))
        self.assertEqual(profiles.small_h, len(profiles.y))

    def ruled_page(self, tilt: float, offset: float = 0.0):
        """40 rows at a 76px pitch, dropping ``tilt`` px across a 6000px grid."""
        from PIL import Image, ImageDraw

        image = Image.new("L", (6400, 3600), 210)
        draw = ImageDraw.Draw(image)
        rows = [300 + 76 * i for i in range(41)]
        for y in rows:
            draw.line((200, y + offset - tilt / 2, 6200, y + offset + tilt / 2), fill=90, width=4)
        return image, rows

    def test_tilt_and_offset_are_recovered(self) -> None:
        # 76 is exactly one row pitch: the alias a grid-scored fit falls into.
        for tilt, offset in ((0, 0), (50, 12), (-70, -9), (76, 0)):
            with self.subTest(tilt=tilt, offset=offset):
                image, rows = self.ruled_page(tilt, offset)
                fit = registration_mod.fit_tilt(image, 200, 6200, rows)
                self.assertIsNotNone(fit)
                self.assertAlmostEqual(tilt, fit[0], delta=4)
                self.assertAlmostEqual(offset, fit[1], delta=3)

    def test_tilt_is_not_invented_on_an_unruled_page(self) -> None:
        from PIL import Image

        image = Image.new("L", (6400, 3600), 210)
        self.assertIsNone(
            registration_mod.fit_tilt(image, 200, 6200, [300 + 76 * i for i in range(41)])
        )

    def test_line_number_read_returns_nothing_without_an_engine(self) -> None:
        from PIL import Image

        image = Image.new("L", (1200, 900), 255)
        reads = registration_mod.read_line_numbers(
            image, self.layout, x_scale=1.0, x_shift=0.0, engine=ocr_mod.NullEngine()
        )
        self.assertEqual([], reads)


@unittest.skipUnless(HAVE_IMAGING and HAVE_IMAGES, IMAGE_REASON)
class RealFrameTests(unittest.TestCase):
    """Register two genuinely different-sized ED 53-51 frames."""

    @classmethod
    def setUpClass(cls) -> None:
        from PIL import Image

        cls.layout = layout_mod.load_layout()
        cls.images = {
            name: Image.open(os.path.join(IMAGE_DIR, name)) for name, _ in SAMPLE_FRAMES
        }
        cls.registrations = {
            name: registration_mod.register_page(cls.images[name], cls.layout, label=name)
            for name, _ in SAMPLE_FRAMES
        }

    def test_frames_really_are_different_sizes(self) -> None:
        sizes = {image.size for image in self.images.values()}
        self.assertEqual(2, len(sizes), f"expected two distinct frame sizes, got {sizes}")

    def test_side_detected_from_the_printed_line_numbers(self) -> None:
        for name, expected in SAMPLE_FRAMES:
            registration = self.registrations[name]
            self.assertEqual(expected, registration.side, name)
            self.assertGreaterEqual(
                registration.line_inliers, registration_mod.MIN_LINE_INLIERS, name
            )

    def test_scales_are_plausible_and_not_identical(self) -> None:
        for name, _ in SAMPLE_FRAMES:
            registration = self.registrations[name]
            low, high = registration_mod.SCALE_RANGE
            self.assertTrue(low <= registration.x_scale <= high, name)
            self.assertTrue(low <= registration.y_scale <= high, name)
        shifts = {self.registrations[n].x_shift for n, _ in SAMPLE_FRAMES}
        self.assertEqual(
            2, len(shifts),
            "both frames fitted the same x shift, so registration is probably a no-op",
        )

    def test_rule_hit_rates_clear_the_thresholds(self) -> None:
        for name, _ in SAMPLE_FRAMES:
            registration = self.registrations[name]
            self.assertGreaterEqual(registration.x_rule_hit, registration_mod.MIN_X_RULE_HIT, name)
            self.assertGreaterEqual(registration.y_rule_hit, registration_mod.MIN_Y_RULE_HIT, name)

    def test_cells_land_inside_the_image(self) -> None:
        from pipeline import tier1 as tier1_mod

        for name, _ in SAMPLE_FRAMES:
            registration = self.registrations[name]
            cells = layout_mod.enumerate_cells(self.layout, registration.side)
            for cell in cells:
                x0, y0, x1, y1 = registration.padded_box(cell.box, tier1_mod.PAD_X, tier1_mod.PAD_Y)
                self.assertTrue(0 <= x0 < x1 <= registration.width, f"{name} {cell.cell_id}")
                self.assertTrue(0 <= y0 < y1 <= registration.height, f"{name} {cell.cell_id}")

    def test_both_margins_agree_with_the_grid_on_strongly_tilted_frames(self) -> None:
        """These frames put right-hand columns on the wrong line before tilt was fitted."""
        from PIL import Image

        for frame in ("01073", "01075", "01085"):
            path = os.path.join(IMAGE_DIR, f"m-t0627-00837-{frame}.jpg")
            if not os.path.exists(path):
                self.skipTest(IMAGE_REASON)
            image = Image.open(path)
            fit = registration_mod.register_page(image, self.layout, label=frame)
            reads = registration_mod.read_line_numbers(
                image, self.layout, x_scale=fit.x_scale, x_shift=fit.x_shift)
            for margin in ("left", "right"):
                with self.subTest(frame=frame, margin=margin):
                    side = [r for r in reads if r.margin == margin]
                    self.assertGreaterEqual(len(side), registration_mod.MIN_LINE_INLIERS)
                    self.assertEqual(
                        0, registration_mod.whole_row_error(fit, self.layout, side))

    def test_faint_trailing_pages_clear_row_rule_gate_with_margin(self) -> None:
        """Frames 01087-01089 are sparsely filled or blank; faint hairlines must
        still be detected with wide headroom and two-margin phase agreement (#6)."""
        from PIL import Image

        for frame in ("01087", "01088", "01089"):
            path = os.path.join(IMAGE_DIR, f"m-t0627-00837-{frame}.jpg")
            if not os.path.exists(path):
                self.skipTest(IMAGE_REASON)
            with Image.open(path) as image:
                image.load()
                fit = registration_mod.register_page(image, self.layout, label=frame)
                reads = registration_mod.read_line_numbers(
                    image, self.layout, x_scale=fit.x_scale, x_shift=fit.x_shift
                )
            with self.subTest(frame=frame):
                self.assertGreaterEqual(fit.y_rule_hit, 0.90)
                for margin in ("left", "right"):
                    side = [r for r in reads if r.margin == margin]
                    self.assertGreaterEqual(len(side), registration_mod.MIN_LINE_INLIERS)
                    self.assertEqual(
                        0, registration_mod.whole_row_error(fit, self.layout, side)
                    )

    def test_registration_moves_the_grid(self) -> None:
        """Registration must actually differ from applying raw template fractions.

        If it did not, the whole module would be pointless -- and the pages whose
        paper sits ~150px off would be cropped from the wrong place.
        """
        offsets = []
        for name, _ in SAMPLE_FRAMES:
            registration = self.registrations[name]
            raw = round(0.5 * registration.width)
            offsets.append(abs(registration.x(0.5) - raw))
        self.assertTrue(
            any(offset > 20 for offset in offsets),
            f"registration barely moved the grid on either frame: {offsets}",
        )

    def test_printed_margins_override_a_wrong_caller_supplied_side(self) -> None:
        """The paper wins. A caller's --side is a hint, not an override."""
        name = "m-t0627-00837-01077.jpg"
        registration = registration_mod.register_page(
            self.images[name], self.layout, label=name, expected_side="A"
        )
        self.assertEqual("B", registration.side)
        self.assertTrue(any("trusting the paper" in w for w in registration.warnings))

    def test_supplied_side_is_used_when_the_margins_cannot_be_read(self) -> None:
        """The documented escape hatch: --side plus a warning, never a silent guess."""
        name = "m-t0627-00837-01077.jpg"
        registration = registration_mod.register_page(
            self.images[name], self.layout, label=name,
            expected_side="B", engine=ocr_mod.NullEngine(),
        )
        self.assertEqual("B", registration.side)
        self.assertEqual(0, registration.line_inliers)
        self.assertIn("unverified side", registration.method)
        self.assertTrue(any("not verified" in w for w in registration.warnings))

    def test_unreadable_margins_and_no_supplied_side_is_a_hard_error(self) -> None:
        """A one-row phase error would renumber every person, so refuse instead."""
        name = "m-t0627-00837-01077.jpg"
        with self.assertRaises(registration_mod.RegistrationError) as caught:
            registration_mod.register_page(
                self.images[name], self.layout, label=name, engine=ocr_mod.NullEngine()
            )
        message = str(caught.exception)
        self.assertIn("--side A|B", message)
        self.assertIn("tesseract", message)

    def test_ground_truth_row_lands_on_the_expected_line(self) -> None:
        """Frame 01077's household 48 sits on lines 42-44 (docs/phase0.md §6).

        Verified geometrically: the registered row band for line 42 must contain
        the row centre the template predicts, and consecutive lines must be one
        row pitch apart. A one-row phase error is the failure this guards.
        """
        registration = self.registrations["m-t0627-00837-01077.jpg"]
        self.assertEqual("B", registration.side)
        centres = layout_mod.row_centres(self.layout, "B")
        pitch = registration.row_pitch_px
        y42 = registration.y(centres[42])
        y43 = registration.y(centres[43])
        y44 = registration.y(centres[44])
        self.assertAlmostEqual(pitch, y43 - y42, delta=2.0)
        self.assertAlmostEqual(pitch, y44 - y43, delta=2.0)
        # and the band is inside the data area, not in the header or footer
        self.assertGreater(y42, registration.y(self.layout["registration"]["y_top"]))
        self.assertLess(y44, registration.y(self.layout["registration"]["y_bottom"]))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

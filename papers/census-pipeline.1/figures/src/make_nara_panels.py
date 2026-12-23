#!/usr/bin/env python3
"""Generate public-domain NARA 1940 microfilm figure crops for Technical Report #2.

All source frames come from NARA microfilm publication T627, roll m-t0627-00837
(ED 53-51, Livingston County, Illinois -- public-domain US Government work):
  1. reg-tilt-01085.jpg: right-hand margin of frame 01085 (lines 56-61),
     contrasting untilted horizontal row bounds (red dashed, off by ~1 row at
     the right margin due to -56.8 px page tilt) against tilt-corrected geom3
     row bounds (solid blue).
  2. reg-faint-01089.jpg: unwritten rows on blank trailing frame 01089 (lines
     47-53), showing heavy every-3rd-row guide rules (<150 grey) vs ~1.5-px
     inter-row hairlines (155-182 grey) missed by fixed INK_LEVEL=150 and
     recovered by geom3 thin-ridge flank contrast (45/46 = 96%).
  3. strip-01077-L41-45.jpg: 5-row slice of a multi-row (name, relationship,
     sex) context strip on frame 01077 around the anchor Zollinger household
     (lines 41-45), showing unclipped ascenders/descenders and shared hand.
  4. crop-english.jpg, crop-age49.jpg, crop-browneugene.jpg: three public-domain
     bordered cell crops from eval/gpu/benchmarks/parity-crops/images/.
"""

from __future__ import annotations

import os
import sys
from PIL import Image, ImageDraw

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from pipeline import layout as layout_mod
from pipeline import registration as reg_mod

RAW_DIR = os.path.join(REPO_ROOT, "data", "raw", "1940", "il", "livingston-county", "53-51")
PARITY_DIR = os.path.join(REPO_ROOT, "eval", "gpu", "benchmarks", "parity-crops", "images")
OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def draw_dashed_hline(draw: ImageDraw.ImageDraw, x0: int, x1: int, y: int, color, width: int = 3, dash: int = 14, gap: int = 9) -> None:
    x = x0
    while x < x1:
        draw.line([(x, y), (min(x1, x + dash), y)], fill=color, width=width)
        x += dash + gap


def main() -> None:
    layout = layout_mod.load_layout()

    # 1. Tilt comparison crop on far-right columns + right line-number strip of 01085
    p085 = os.path.join(RAW_DIR, "m-t0627-00837-01085.jpg")
    with Image.open(p085) as im085:
        reg085 = reg_mod.register_page(im085, layout, label="01085")
        rgb = im085.convert("RGB")
        # Crop right-hand columns (occupation/industry/income + right line numbers, lines 55-61)
        rows_b = {r["line"]: r for r in layout["rows"]["B"]}
        x0 = reg085.x(0.77)
        x1 = min(reg085.width, reg085.x(0.955))
        y_top = reg085.box((0.77, rows_b[55]["y0"], 0.955, rows_b[55]["y1"]))[1] - 28
        y_bot = reg085.box((0.77, rows_b[60]["y0"], 0.955, rows_b[60]["y1"]))[3] + 28
        patch = rgb.crop((x0, y_top, x1, y_bot))
        draw = ImageDraw.Draw(patch)
        for ln in range(55, 61):
            r = rows_b[ln]
            # Tilt-corrected row top & bottom at the patch's horizontal span
            _, ty0, _, ty1 = reg085.box((0.77, r["y0"], 0.955, r["y1"]))
            # Untilted row top (y() at mid-width, ignoring y_tilt = -56.8 px)
            uy0 = reg085.y(r["y0"])
            draw.line([(0, ty0 - y_top), (patch.width, ty0 - y_top)], fill=(25, 85, 190), width=4)
            draw_dashed_hline(draw, 0, patch.width, uy0 - y_top, color=(205, 40, 40), width=3)
            if ln == 60:
                uy1 = reg085.y(r["y1"])
                draw.line([(0, ty1 - y_top), (patch.width, ty1 - y_top)], fill=(25, 85, 190), width=4)
                draw_dashed_hline(draw, 0, patch.width, uy1 - y_top, color=(205, 40, 40), width=3)
        patch = patch.resize((900, int(round(900 * patch.height / patch.width))), Image.Resampling.LANCZOS)
        patch.save(os.path.join(OUT_DIR, "reg-tilt-01085.jpg"), quality=86, optimize=True)

    # 2. Faint-rule comparison crop on unwritten rows of 01089 (left margin + name/rel columns, lines 47-52)
    p089 = os.path.join(RAW_DIR, "m-t0627-00837-01089.jpg")
    with Image.open(p089) as im089:
        reg089 = reg_mod.register_page(im089, layout, label="01089")
        rgb = im089.convert("RGB")
        rows_b = {r["line"]: r for r in layout["rows"]["B"]}
        x0 = max(0, reg089.x(0.052))
        x1 = reg089.x(0.32)
        y_top = reg089.box((0.052, rows_b[47]["y0"], 0.32, rows_b[47]["y1"]))[1] - 24
        y_bot = reg089.box((0.052, rows_b[52]["y0"], 0.32, rows_b[52]["y1"]))[3] + 24
        patch = rgb.crop((x0, y_top, x1, y_bot))
        draw = ImageDraw.Draw(patch)
        # Mark fitted horizontal rules along the right 55% of the patch so the raw
        # paper + faint printed hairlines remain unobstructed on the left 45%!
        mx0 = int(patch.width * 0.48)
        for ln in range(47, 53):
            r = rows_b[ln]
            _, ty0, _, ty1 = reg089.box((0.052, r["y0"], 0.32, r["y1"]))
            draw.line([(mx0, ty0 - y_top), (patch.width, ty0 - y_top)], fill=(25, 85, 190), width=4)
            if ln == 52:
                draw.line([(mx0, ty1 - y_top), (patch.width, ty1 - y_top)], fill=(25, 85, 190), width=4)
        patch = patch.resize((900, int(round(900 * patch.height / patch.width))), Image.Resampling.LANCZOS)
        patch.save(os.path.join(OUT_DIR, "reg-faint-01089.jpg"), quality=86, optimize=True)

    # 3. Multi-row name+relationship+sex context strip on 01077 (lines 41-45, Zollinger household)
    p077 = os.path.join(RAW_DIR, "m-t0627-00837-01077.jpg")
    with Image.open(p077) as im077:
        reg077 = reg_mod.register_page(im077, layout, label="01077")
        rgb = im077.convert("RGB")
        rows_b = {r["line"]: r for r in layout["rows"]["B"]}
        col_name = layout_mod.find_column(layout, "name")
        col_sex = layout_mod.find_column(layout, "sex")
        x0 = reg077.x(col_name["x0"]) - 10
        x1 = reg077.x(col_sex["x1"]) + 10
        y_top = reg077.box((col_name["x0"], rows_b[41]["y0"], col_sex["x1"], rows_b[41]["y1"]))[1] - 10
        y_bot = reg077.box((col_name["x0"], rows_b[45]["y0"], col_sex["x1"], rows_b[45]["y1"]))[3] + 10
        strip = rgb.crop((x0, y_top, x1, y_bot))
        strip = strip.resize((860, int(round(860 * strip.height / strip.width))), Image.Resampling.LANCZOS)
        strip.save(os.path.join(OUT_DIR, "strip-01077-L41-45.jpg"), quality=86, optimize=True)

    # 4. Three public-domain parity-crops examples + L42C7 single-cell crop
    shutil.copy_list = [
        ("01079_L68.supp_38_mother_tongue.png", "crop-english.jpg"),
        ("01080_L33.main_11_age_at_last_birthday.png", "crop-age49.jpg"),
        ("01081_L68.supp_35_name.png", "crop-browneugene.jpg"),
    ]
    for src_name, dst_name in shutil.copy_list:
        with Image.open(os.path.join(PARITY_DIR, src_name)) as cim:
            cim.convert("RGB").save(os.path.join(OUT_DIR, dst_name), quality=90, optimize=True)


if __name__ == "__main__":
    import shutil
    main()
    print("Generated NARA public-domain figure crops in", OUT_DIR)

"""Show Tier-2 several consecutive rows of the name column as one image.

A crop of one name cell cuts through tall letters and includes the bottom of the
row above. Reading ten rows together, with the relationship and sex columns
alongside, avoids that and shows which surnames belong to one household. Each name
is still its own cell with its own id, confidence and provenance.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from .layout import CellRef

NAME_COLUMN = "name"
LAST_COLUMN = "sex"

#: Extra paper above the first row and below the last, in row heights.
ROOM_ABOVE = 0.33
ROOM_BELOW = 0.5
GUTTER = 70


def is_name(cell: CellRef) -> bool:
    return cell.column_name == NAME_COLUMN and not cell.supplementary


def group_lines(lines: Sequence[int], size: int) -> List[Tuple[int, ...]]:
    """Split one side's lines into consecutive blocks of ``size``."""
    ordered = sorted(lines)
    return [tuple(ordered[i : i + size]) for i in range(0, len(ordered), size)]


def render(grey, boxes: Dict[Tuple[int, str], Tuple[int, int, int, int]], lines: Sequence[int]):
    """The rows ``lines`` from the name to the sex column, line numbers at the left."""
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415 - optional dependency

    names = [boxes[line, NAME_COLUMN] for line in lines]
    ends = [boxes[line, LAST_COLUMN] for line in lines]
    height = sum(b[3] - b[1] for b in names) / len(names)
    left = max(0, min(b[0] for b in names) - 10)
    right = min(grey.width, max(b[2] for b in ends) + 10)
    top = max(0, round(min(b[1] for b in names) - ROOM_ABOVE * height))
    bottom = min(grey.height, round(max(b[3] for b in names) + ROOM_BELOW * height))

    out = Image.new("L", (right - left + GUTTER, bottom - top), 255)
    out.paste(grey.crop((left, top, right, bottom)), (GUTTER, 0))
    try:
        font = ImageFont.load_default(size=34)
    except TypeError:  # Pillow < 10.1 has one fixed size
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(out)
    for line, box in zip(lines, names):
        draw.text((12, (box[1] + box[3]) // 2 - top - 20), str(line), font=font, fill=0)
    return out

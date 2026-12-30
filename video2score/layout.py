"""Re-typeset scores measure by measure: normalize staff spacing, pack end-to-end into rows, slightly stretch short rows to justify, and paginate into a PDF.

Each row starts with a system header (clef, key signature), with the first measure number of that row printed above it.
"""

from __future__ import annotations

import io
import re
from itertools import groupby
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from video2score.clean import CleanMeasure
from video2score.header import Header

# Portrait A4 at 200 dpi.
DPI = 200
PAGE_W = 1654
PAGE_H = 2339
MARGIN_X = 110
MARGIN_Y = 120
# Target staff spacing after layout (pixels): ~1.7 mm at 200 dpi, close to standard printed scores.
SPACING = 13.0
# Maximum horizontal stretch factor to justify a row; beyond this, leave it ragged to avoid distorting notes.
_MAX_STRETCH = 1.18
# Vertical gap between rows (in staff spaces).
_ROW_GAP = 1.2


@dataclass
class _Placed:
    image: np.ndarray
    staff_top: int


def scale_measure(measure: CleanMeasure, start: int | None = None, stretch_left: bool = True) -> _Placed:
    """Scale to uniform staff spacing and trim empty vertical margins (always keeping the staff-line span).

    start: left column to start from (after trimming an embedded system header); defaults to the left barline.
    When stretch_left is False, also drop the left barline (for a measure immediately following a system header).
    """
    factor = SPACING / measure.spacing
    size = (
        max(1, int(round(measure.image.shape[1] * factor))),
        max(1, int(round(measure.image.shape[0] * factor))),
    )
    image = cv2.resize(measure.image, size, interpolation=cv2.INTER_AREA)
    staff_top = measure.staff_top * factor
    staff_bottom = staff_top + (measure.lines[-1] if measure.lines else 0) * factor
    rows = np.flatnonzero((image < 200).any(axis=1))
    top = int(min(rows[0], staff_top)) if rows.size else int(staff_top)
    bottom = int(max(rows[-1] + 1, staff_bottom + 1)) if rows.size else int(staff_bottom + 1)
    top = max(0, top - 2)
    bottom = min(image.shape[0], bottom + 2)
    # Outer margins outside the barlines overlap during layout; crop cleanly to the left and right barlines.
    left = int(round((start if start is not None else measure.left_bar) * factor))
    if start is None and not stretch_left:
        left += max(2, int(round(0.2 * SPACING)))
    right = int(round(measure.right_bar * factor)) + 1
    return _Placed(image=image[top:bottom, left:right], staff_top=int(round(staff_top - top)))


def scale_header(header: Header) -> _Placed:
    factor = SPACING / header.spacing
    size = (
        max(1, int(round(header.image.shape[1] * factor))),
        max(1, int(round(header.image.shape[0] * factor))),
    )
    image = cv2.resize(header.image, size, interpolation=cv2.INTER_AREA)
    rows = np.flatnonzero((image < 200).any(axis=1))
    top = max(0, int(rows[0]) - 2) if rows.size else 0
    bottom = min(image.shape[0], int(rows[-1]) + 3) if rows.size else image.shape[0]
    return _Placed(image=image[top:bottom], staff_top=int(round(header.staff_top * factor - top)))


def layout_rows(
    measures: list[CleanMeasure],
    width: int = PAGE_W - 2 * MARGIN_X,
    *,
    header: Header | None = None,
    starts: list[int | None] | None = None,
    numbers: list[int | None] | None = None,
    opening: Header | None = None,
) -> list[np.ndarray]:
    """Pack measures into row images, sharing barlines between adjacent measures.

    header: clef/key header placed at the start of every row; starts: content start column when a measure has an embedded header to trim;
    numbers: measure numbers printed at the start of each row; opening: prefix placed only at the very start of row 1 (instrument name, tuning letters).
    """
    starts = starts or [None] * len(measures)
    numbers = numbers or [None] * len(measures)
    head = scale_header(header) if header is not None else None
    head_width = head.image.shape[1] if head is not None else 0
    first = scale_header(opening) if opening is not None else None
    first_width = first.image.shape[1] if first is not None else 0
    rows: list[list[int]] = []
    current: list[int] = []
    used = head_width + first_width
    for index, measure in enumerate(measures):
        item_width = scale_measure(measure, starts[index]).image.shape[1]
        if current and used + item_width - 1 > width:
            rows.append(current)
            current, used = [], head_width
        current.append(index)
        used += item_width - (1 if len(current) > 1 else 0)
    if current:
        rows.append(current)
    images: list[np.ndarray] = []
    for position, row in enumerate(rows):
        placed = [
            scale_measure(measures[index], starts[index], stretch_left=head is None or offset > 0)
            for offset, index in enumerate(row)
        ]
        lead = ([first] if first is not None and position == 0 else []) + ([head] if head is not None else [])
        image = _join_row(lead + placed)
        last = position == len(rows) - 1
        natural = image.shape[1]
        if natural > width:
            image = cv2.resize(image, (width, max(1, int(round(image.shape[0] * width / natural)))), interpolation=cv2.INTER_AREA)
        elif not last and natural * _MAX_STRETCH >= width:
            image = cv2.resize(image, (width, image.shape[0]), interpolation=cv2.INTER_LINEAR)
        offset = head_width + (first_width if position == 0 else 0)
        images.append(_with_number(image, numbers[row[0]], offset))
    return images


def _with_number(row: np.ndarray, number: int | None, x: int) -> np.ndarray:
    """Print the measure number above the row start (adding a top whitespace band to hold it)."""
    band = int(round(1.6 * SPACING))
    canvas = np.full((row.shape[0] + band, row.shape[1]), 255, np.uint8)
    canvas[band:] = row
    if number is not None:
        from PIL import Image, ImageDraw

        picture = Image.fromarray(canvas)
        font = _number_font()
        ImageDraw.Draw(picture).text((max(0, x - 4), 0), str(number), fill=0, font=font)
        canvas = np.array(picture)
    return canvas


def _number_font():
    from PIL import ImageFont

    from video2score.ocr import _FONT_DIRS

    size = int(round(1.4 * SPACING))
    for name in ("times.ttf", "Times New Roman.ttf", "DejaVuSerif.ttf", "LiberationSerif-Regular.ttf"):
        for directory in _FONT_DIRS:
            path = directory / name
            if path.is_file():
                return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def _join_row(row: list[_Placed]) -> np.ndarray:
    """Concatenate items into one row aligned by staff lines, taking the darker pixel so adjoining barlines merge into one."""
    above = max(item.staff_top for item in row)
    below = max(item.image.shape[0] - item.staff_top for item in row)
    total = sum(item.image.shape[1] for item in row) - (len(row) - 1)
    canvas = np.full((above + below, total), 255, np.uint8)
    x = 0
    for item in row:
        y = above - item.staff_top
        height, item_width = item.image.shape
        region = canvas[y : y + height, x : x + item_width]
        np.minimum(region, item.image, out=region)
        x += item_width - 1
    return canvas


def paginate(rows: list[np.ndarray]) -> list[np.ndarray]:
    """Pack rows sequentially onto A4 pages."""
    pages: list[np.ndarray] = []
    page = _blank_page()
    y = MARGIN_Y
    gap = int(round(SPACING * _ROW_GAP))
    for row in rows:
        height, width = row.shape
        if y > MARGIN_Y and y + height > PAGE_H - MARGIN_Y:
            pages.append(page)
            page = _blank_page()
            y = MARGIN_Y
        height = min(height, PAGE_H - MARGIN_Y - y)
        page[y : y + height, MARGIN_X : MARGIN_X + width] = row[:height]
        y += height + gap
    pages.append(page)
    return pages


def _blank_page() -> np.ndarray:
    return np.full((PAGE_H, PAGE_W), 255, np.uint8)


def write_pdf(path: Path, pages: list[np.ndarray], title: str | None = None, artist: str = "", credit: str = "") -> None:
    """Embed one grayscale PNG per page filling A4. Top-left of page 1 shows title and artist; footer shows page number on the right and clickable credit/source on the left."""
    import pymupdf

    width_pt = PAGE_W * 72.0 / DPI
    height_pt = PAGE_H * 72.0 / DPI
    heading = " — ".join(item for item in (title, artist) if item)
    document = pymupdf.open()
    try:
        for number, page_image in enumerate(pages, start=1):
            page = document.new_page(width=width_pt, height=height_pt)
            ok, encoded = cv2.imencode(".png", page_image)
            if not ok:
                raise RuntimeError("页面图片编码失败。")
            page.insert_image(page.rect, stream=io.BytesIO(encoded.tobytes()).getvalue())
            label = f"{number} / {len(pages)}"
            page.insert_text(
                (width_pt - 36 - pymupdf.get_text_length(label, fontname="helv", fontsize=8), height_pt - 18),
                label,
                fontsize=8,
                fontname="helv",
                color=(0.4, 0.4, 0.4),
            )
            if credit:
                _write_credit(page, credit, (36, height_pt - 18))
            if number == 1 and heading:
                _write_line(page, (36, 28), heading, 9, (0.4, 0.4, 0.4))
        document.save(path, deflate=True, garbage=4)
    finally:
        document.close()


def _runs(text: str) -> list[tuple[str, str]]:
    """Split text into font runs: Helvetica for Latin, PyMuPDF's built-in Simplified Chinese font for CJK (its Latin glyphs are full-width and cannot be mixed)."""

    return [(name, "".join(group)) for name, group in groupby(text, key=lambda char: "helv" if ord(char) < 0x100 else "china-s")]


def _text_width(text: str, size: float) -> float:
    import pymupdf

    return sum(pymupdf.get_text_length(run, fontname=name, fontsize=size) for name, run in _runs(text))


def _write_line(page, origin: tuple[float, float], text: str, size: float, color: tuple[float, float, float]) -> None:
    x, y = origin
    for name, run in _runs(text):
        page.insert_text((x, y), run, fontsize=size, fontname=name, color=color)
        x += _text_width(run, size)


def _write_credit(page, text: str, origin: tuple[float, float]) -> None:
    """Draw the bottom-left source credit and attach clickable URI links to any embedded URLs."""
    import pymupdf

    size = 7
    _write_line(page, origin, text, size, (0.35, 0.35, 0.35))
    for match in re.finditer(r"https?://\S+", text):
        left = origin[0] + _text_width(text[: match.start()], size)
        rect = pymupdf.Rect(left, origin[1] - size, left + _text_width(match.group(0), size), origin[1] + 2)
        page.insert_link({"kind": pymupdf.LINK_URI, "from": rect, "uri": match.group(0)})

"""Low-level TAB reading primitives: staff/fret data structures, cached digit template bank,
glyph extraction from measure images, single-glyph classification, and song-level font adaptation.

The `tab_bank` cache lives solely here; `tab`, `tab_segment`, and `tab_marks` all share it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import cv2
import numpy as np
from video2score.numbers import _DIGIT_BANKS, _HOLES, _fit_glyph, _glyph_corr, _holes, corr_all
from video2score.ocr import _font_paths, fit_gray


# Minimum correlation and margin over runner-up required to classify a glyph.
MIN_SCORE = 0.60
MIN_MARGIN = 0.04

# Non-digit templates (TAB clef letters, parentheses, dead-note X, slide slashes) so matching blobs are not read as frets.
_EXTRA = ("T", "A", "B", "(", ")", "x", "X", "/", "\\")

Bank = tuple[tuple[str, np.ndarray], ...]


@dataclass
class TabStaff:
    """A TAB staff's string lines. `lines` holds absolute y-coordinates in the measure image, top to bottom."""

    lines: tuple[float, ...]
    spacing: float
    # Effective glyph height for this score: 0 means roughly equal to string spacing;
    # for bold oversized digits (>1.2x spacing), holds the measured glyph height (see `_large_digits`).
    size: float = 0.0

    @property
    def top(self) -> float:
        return self.lines[0]

    @property
    def bottom(self) -> float:
        return self.lines[-1]

    @property
    def strings(self) -> int:
        return len(self.lines)


@dataclass
class FretNote:
    string: int
    fret: int
    x: float
    left: int
    right: int
    score: float
    # Parenthesized: tied continuation of the preceding note (Guitar Pro and MuseScore convention).
    paren: bool = False
    # Trailing slide slash: "/" slides up, "\\" slides down. `slide_next` means another note follows
    # in the same group (slide to that note); otherwise it is a slide-out ("/" up, "\\" down).
    slide: str | None = None
    slide_next: bool = False
    # Leading slide slash (at the start of a digit group): slide-in ("/" slides in from below).
    slide_in: str | None = None
    # Horizontal center of the trailing slide slash (used to judge proximity to neighboring notes).
    slide_x: float | None = None
    # Both a slash and an arc connect to the next note: legato slide (also emit a slur).
    slur_next: bool = False
    # "sl." printed above the slash: legato slide (emit slide only, no slur).
    legato: bool = False
    # Dead note / mute: written as X in TAB, stored with fret = 0.
    dead: bool = False
    # Slur/tie arc touching from above (H/P): "start" extends right, "stop" extends left.
    arc: str | None = None
    # Separate arc drawn above or below the digits connecting to the next note on the same string.
    arc_next: bool = False
    # Arc extending right out of / left into this note (only the end near the note is visible).
    arc_out: bool = False
    arc_in: bool = False
    # Smaller-than-normal digit: grace note.
    small: bool = False
    # Seen in exactly half of the frames (1 of 2 frames): keep only if confirmed on the cleaned image.
    weak: bool = field(default=False, repr=False)
    # Slide won a 50/50 frame tie (1 of 2 frames): drop if the same note on the cleaned image has no slide.
    slide_weak: bool = field(default=False, repr=False)
    # Alternate fret candidates seen across frames, deferred to standard-staff notehead resolution (`tabscore_tuning._settle_split_votes`).
    others: tuple[int, ...] = field(default=(), repr=False)
    canvases: list[np.ndarray] = field(repr=False, default_factory=list)


@dataclass
class Onset:
    """A group of notes sounding simultaneously (single note or chord)."""

    x: float
    notes: list[FretNote]


@dataclass
class _Glyph:
    x0: int
    y0: int
    x1: int
    y1: int
    mask: np.ndarray
    string: int = -1
    # Variant with trailing string-line stubs trimmed from the sides; tried if raw classification fails (common on parentheses).
    trimmed: "_Glyph | None" = None
    # End of a tie arc or a flag passing this string (set by `_glyphs`): never a slide slash.
    stray: bool = False

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0


@lru_cache(maxsize=1)
def tab_bank() -> Bank:
    """Digits (hand-crafted + font templates) plus letters and parentheses (font): load frozen `resources/glyphs.npz` when present, else render from local fonts."""
    from video2score.glyphs import frozen_bank

    return frozen_bank("tab") or _tab_bank_from_fonts()


def _tab_bank_from_fonts() -> Bank:
    bank: list[tuple[str, np.ndarray]] = [(str(digit), template) for digit, template in _DIGIT_BANKS]
    for path in _font_paths():
        bank.extend(_render(path, "0123456789" + "".join(_EXTRA)))
    return tuple(bank)


def _render(path: object, characters: str) -> list[tuple[str, np.ndarray]]:
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype(str(path), 64)
    except OSError:
        return []
    rendered: list[tuple[str, np.ndarray]] = []
    for character in characters:
        canvas = Image.new("L", (110, 110), 0)
        ImageDraw.Draw(canvas).text((20, 10), character, fill=255, font=font)
        ink = np.array(canvas) > 127
        rows = np.flatnonzero(ink.any(axis=1))
        cols = np.flatnonzero(ink.any(axis=0))
        if not rows.size:
            continue
        crop = ink[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        rendered.append((character, _fit_glyph(crop)))
        if character.isdigit():
            # Some scores print fret numbers directly over an unbroken string line, leaving a horizontal bar across the digit ('0' looks like θ).
            # The crossing height varies by font (e.g. centered, or flush with the top bar of '7'), so render at 0, 1/4, 1/2, 3/4, and 1.
            thickness = max(1, crop.shape[0] // 14)
            for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
                crossed = crop.copy()
                row = min(crossed.shape[0] - thickness, int(round(fraction * (crossed.shape[0] - thickness))))
                crossed[row : row + thickness] = True
                rendered.append((character, _fit_glyph(crossed)))
    return rendered


def _glyph_region(image: np.ndarray, staff: TabStaff) -> tuple[np.ndarray, list[float], float]:
    """Return the inverted (white-ink-on-black) TAB strip, per-string y-coordinates inside it, and effective glyph size."""
    size = max(staff.spacing, staff.size)
    margin = size if staff.size else 0.8 * size  # A ring around a large digit (half/whole note) reaches ~1.6 glyph heights.
    y0 = max(0, int(staff.top - margin))
    y1 = min(image.shape[0], int(staff.bottom + margin) + 1)
    region = (255 - image[y0:y1]).astype(np.uint8)
    top = max(0, int(staff.top - 4.0 * staff.spacing))
    for hook in bend_hooks(image[top:y1], [line - top for line in staff.lines], staff.spacing):
        # An arrow drawn among the digits would be read as a "1": paint it over with what lies beside it.
        left, right = max(0, hook.x0 - 2), min(region.shape[1], hook.x1 + 2)
        rows = slice(max(0, hook.y0 + top - y0 - 2), max(0, hook.y1 + top - y0 + 2))
        region[rows, left:right] = np.minimum(region[rows, max(0, left - 1)], region[rows, min(region.shape[1] - 1, right)])[:, None]
    for x0, x1, top, bottom in _release_heads(region, [line - y0 for line in staff.lines], size):
        region[top:bottom, x0:x1] = np.minimum(region[top:bottom, max(0, x0 - 1)], region[top:bottom, min(region.shape[1] - 1, x1)])[:, None]
    return region, [line - y0 for line in staff.lines], size


def _release_heads(region: np.ndarray, lines: list[float], size: float) -> list[tuple[int, int, int, int]]:
    """Boxes `(x0, x1, y0, y1)` covering the arrows that let a bend down onto a fret number: a solid triangle 0.3-0.6 glyph sizes wide whose point
    touches the top of the number, which it would turn into another digit or a parenthesis, and the shaft above it row by row."""
    runs = [_runs_of(row) for row in region >= 110]
    found: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
    for line in lines:
        bottom = int(round(line - 0.42 * size))
        for top in range(max(1, int(round(line - 0.85 * size))), bottom - 2):
            for x0, x1 in runs[top]:
                if not 0.3 * size <= x1 - x0 <= 0.6 * size or (bottom, x0) in found or (bottom, x0 - 1) in found or (bottom, x0 + 1) in found:
                    continue
                # Every row below is one run inside the run above; the last one before the number is at most three quarters as wide.
                left, right = x0, x1
                for row in runs[top + 1 : bottom + 1]:
                    inside = [(a, b) for a, b in row if a >= left and b <= right]
                    if len(inside) != 1:
                        break
                    left, right = inside[0]
                else:
                    if right - left > 0.75 * (x1 - x0) or abs(left + right - x0 - x1) > 0.2 * size:
                        continue
                    boxes, middle = [(x0 - 1, x1 + 1, top - 1, bottom)], (x0 + x1 - 1) / 2.0
                    for y in range(top - 1, -1, -1):
                        near = [(a, b) for a, b in runs[y] if a - 2 <= middle <= b + 1 and b - a <= 0.25 * size]
                        if near:
                            middle = (near[0][0] + near[0][1] - 1) / 2.0
                            boxes.append((near[0][0] - 1, near[0][1] + 1, y, y + 1))
                        elif y < top - 2:  # The barbs of the head may spread over two rows
                            break
                    if len(boxes) > 0.3 * size or boxes[-1][2] == 0:  # The strip may start right above the head
                        found[bottom, x0] = boxes
    return [box for boxes in found.values() for box in boxes]


def _runs_of(row: np.ndarray) -> list[tuple[int, int]]:
    """Return the `(start, end)` of every inked run."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


@dataclass
class BendHook:
    """A bend arrow in the form "5⤴": a short hook from the right edge of a fret number into an upright shaft with an arrowhead."""

    x: float  # Column of the shaft and its tip
    string: int  # 0 = top string
    x0: int
    y0: int
    x1: int
    y1: int


def bend_hooks(image: np.ndarray, lines: list[float], spacing: float) -> list[BendHook]:
    """Find bend arrows with an upright shaft that start beside a fret number (strings at rows `lines`); see `BendHook`."""
    ink = (image < 145).astype(np.uint8)
    if not ink.size:
        return []
    shafts = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(5, int(round(0.8 * spacing))), 1), np.uint8))
    stats = cv2.connectedComponentsWithStats(shafts, connectivity=8)[2]
    soft = (image < 185).astype(np.uint8)  # Barbs and hook are thinner than the shaft
    side, near = int(round(0.5 * spacing)), int(round(0.3 * spacing))
    found = []
    for x, y, width, height, _area in stats[1:].tolist():
        foot = y + height
        if width > max(3, 0.25 * spacing) or height < 0.9 * spacing or x < side or x + width + side > ink.shape[1]:
            continue
        # Head: within 0.4 spacings of the tip the shaft widens evenly on both sides, and nothing goes on above it.
        head = soft[max(0, y - 2) : y + int(round(0.4 * spacing)), x - side : x + width + side]
        left = np.cumprod(head[:, side - 1 :: -1], axis=1).sum(axis=1)
        right = np.cumprod(head[:, side + width :], axis=1).sum(axis=1)
        barbs = (np.minimum(left, right) >= max(2, int(0.1 * spacing))) & (np.maximum(left, right) < side) & (abs(left.astype(int) - right.astype(int)) <= 3)
        if barbs.sum() < 2 or ink[max(0, y - near) : y, x : x + width].any(axis=1).all():
            continue
        # The shaft stands free, unlike the stroke of a "4" or the edge of a background picture.
        shaft = slice(y + int(round(0.4 * spacing)), foot - near)
        if any(soft[shaft, columns].any(axis=1).mean() > 0.3 for columns in (slice(x - near, x - 2), slice(x + width + 2, x + width + near)) if shaft.stop > shaft.start):
            continue
        # Hook: the foot bends left, not right, and ends on the level of a string.
        bend = soft[foot - near : foot + near, x - side : x + width + side].copy()
        string = min(range(len(lines)), key=lambda index: abs(lines[index] - foot))
        row = int(round(lines[string])) - foot + near
        if 0 <= row < len(bend) and bend[max(0, row - 1) : row + 2].any(axis=0).mean() > 0.8:
            bend[max(0, row - 1) : row + 2] = 0  # The string line itself
        _count, parts = cv2.connectedComponents(bend, connectivity=8)
        columns = np.flatnonzero((parts == parts[0, side : side + width].max()).any(axis=0)) if parts[0, side : side + width].any() else np.array([], int)
        if not columns.size or side - columns[0] < 0.2 * spacing or columns[-1] - side - width >= 0.15 * spacing or not -0.35 * spacing <= lines[string] - foot <= 0.6 * spacing:
            continue
        reach = int(max(left.max(), right.max()))
        found.append(BendHook(x + (width - 1) / 2.0, string, x - side + int(columns[0]), y - 2, x + width + reach, foot + near // 2))
    return found


def _string_bands(ink: np.ndarray, lines: list[float], spacing: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Return `(long_runs, band, reach)` for string-line erasure. Only erase horizontal runs inside the string bands so horizontal digit strokes at most lose those few rows."""
    length = max(9, int(round(1.2 * spacing)))
    long_runs = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1)))
    band = np.zeros_like(ink)
    reach = max(2, int(round(0.1 * spacing)))
    for line in lines:
        row = int(round(line))
        band[max(0, row - reach) : row + reach + 1] = 1
    return long_runs, band, reach


def _large_digits(measures: list[tuple[np.ndarray, TabStaff, tuple[int, int] | None]]) -> float:
    """Detect bold oversized fret digits (1.2x–1.7x string spacing) whose vertical strokes are long enough to be mistaken for stems.

    Returns the median height-to-spacing ratio, or 0 if digits are normal-sized.
    Counts standalone components centered on a single string taller than spacing, requiring at least
    one per measure on average; stacked TAB clef letters are excluded.
    """
    found: list[float] = []
    for image, staff, _bars in measures:
        spacing = staff.spacing
        region, lines, _size = _glyph_region(image, TabStaff(staff.lines, spacing))
        ink = (region >= 110).astype(np.uint8)
        long_runs, band, _reach = _string_bands(ink, lines, spacing)
        _count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(cv2.subtract(ink, long_runs & band), connectivity=8)
        big = [
            (int(x), int(x + w), h / spacing)
            for x, y, w, h, area in stats[1:]
            if 1.2 * spacing <= h <= 1.7 * spacing
            and 0.35 * h <= w <= 0.8 * h
            and area >= 0.3 * w * h
            and min(abs(y + h / 2.0 - line) for line in lines) <= 0.25 * spacing
        ]
        found += [h for x0, x1, h in big if sum(a < x1 and x0 < b for a, b, _h in big) == 1]
    return float(np.median(found)) if found and len(found) >= len(measures) else 0.0


def _glyphs(region: np.ndarray, lines: list[float], spacing: float, size: float = 0.0) -> list[_Glyph]:
    """Extract glyph-sized ink components near the string lines. `size` is the effective glyph height (`TabStaff.size`, floored at `spacing`)."""
    size = max(size, spacing)
    ink = (region >= 110).astype(np.uint8)
    if size == spacing:
        ink = _without_ovals(ink, lines, spacing)  # Before the rings: the end of an oval with a digit beside it passes for one
    ink = _without_rings(ink, lines, size, size == spacing)
    # First erase stems and barlines: vertical lines longer than 1.1x glyph size (no single digit stroke is that tall).
    # Must happen before erasing string lines while stems are still unbroken across strings.
    tall = max(9, int(round(1.1 * size)))
    # Digits split by string erasure are rejoined below.
    long_runs, band, reach = _string_bands(ink, lines, spacing)

    def erect() -> np.ndarray:
        """Vertical runs of at least `tall` rows, plus thin stems running past the next string that step sideways or fade for 1-2 rows where
        they cross a string line, with their soft sides: the pieces left around the crossing would look like a '1' centred on the string.
        Such bridged runs must be longer (1.6 glyph heights), as the letters of a TAB clef also nearly touch across string lines."""
        # Between the strings only thin strokes count: the foot of a digit right above a stem, or a digit under a playhead, is not a stem.
        wide = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, int(round(0.3 * size)) + 1), np.uint8))
        thin = cv2.subtract(ink, cv2.subtract(wide, band))
        bridged = thin | (cv2.morphologyEx(thin, cv2.MORPH_CLOSE, np.ones((reach + 1, 1), np.uint8)) & band)
        through = cv2.morphologyEx(bridged, cv2.MORPH_OPEN, np.ones((int(round(1.6 * size)), 1), np.uint8))
        sides = cv2.dilate(through, np.ones((1, 3), np.uint8)) & thin
        return cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((tall, 1), np.uint8)) | through | sides

    _part_brackets(ink, long_runs & band, lines, size)
    stems = erect()
    if _part_stacked(ink, stems, long_runs & band, lines, size, reach):
        stems = erect()
    _keep_brackets(stems, cv2.subtract(ink, long_runs & band), size)
    # Preserve intersections of vertical lines with string lines so horizontal opening does not break string lines.
    without_stems = cv2.subtract(ink, stems)
    cleaned = cv2.subtract(without_stems, long_runs & band)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    # An arc squeezed in between two strings joins the numbers of a chord on them: part them midway.
    parted = False
    for index in range(1, count) if size == spacing else ():
        _x, y, width, height, _area = (int(value) for value in stats[index])
        for upper, lower in zip(lines, lines[1:]):
            if width > 1.3 * size and y <= upper - 0.3 * size and lower + 0.3 * size <= y + height:
                row = int(round((upper + lower) / 2.0))
                cleaned[row][labels[row] == index] = 0
                parted = True
    if parted:
        count, labels, stats, _centroids = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    pieces: list[_Glyph] = []
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        # Keep small fragments for now: detached digit tails cut off by line erasure will be rejoined.
        # Circled digits (Guitar Pro half/whole notes) attached to a trailing tie arc are wider than a normal digit; keep them too.
        circle_like = 1.0 * size <= height and width <= 1.35 * height
        if width > (1.6 if circle_like else 1.3) * size and height <= 1.8 * size:
            # A circled digit trailing a long tie arc (e.g. ⑤⌣⌣(5)) merges its bottom semicircle with the arc after line erasure:
            # keep the leftmost slice (where the circle sits) so it rejoins with the top semicircle, and drop the trailing arc.
            # When a slide slash fuses two digits into a long strip, the right end is also digit-tall (arc/slash ends are not),
            # so keep the right slice as well; if the left end is shorter than a digit (slash starts there), keep only the right slice.
            keep = int(round(1.25 * size))
            block = labels[y : y + height, x : x + width] == index
            digit = int(round(0.6 * size))
            left_tall, right_tall = (
                _end_height(cleaned, band, y, y + height, start, start + digit) >= 0.7 * size for start in (x, x + width - digit)
            )
            spans = [(0, keep)] if left_tall or not right_tall else []
            if right_tall:
                spans.append((max(keep if left_tall else 0, width - keep), width))
            for start, end in spans:
                part = block[:, start:end]
                rows = np.flatnonzero(part.any(axis=1))
                if rows.size:
                    pieces.append(_Glyph(x + start, y + int(rows[0]), x + end, y + int(rows[-1]) + 1, part[rows[0] : rows[-1] + 1]))
            continue
        if area < 2 or width > (1.6 if circle_like else 1.3) * size or height > 1.8 * size:
            continue
        pieces.append(_Glyph(x, y, x + width, y + height, labels[y : y + height, x : x + width] == index))
    glyphs = [part for glyph in _rejoin(pieces, ink, reach, spacing, band, 1.3 * size, 0.85 * size if size > spacing else None) for part in _open_circle(glyph, size, ink)]
    glyphs = _distinct([glyph for glyph in glyphs if int(glyph.mask.sum()) >= 4])
    # Parentheses cleanly centered on a string are already complete; extending them into adjacent string lines when spacing is tight
    # would pull in a piece of the next string and double their height. Same for digits in oversized-digit scores.
    glyphs = [
        glyph if (size > spacing or glyph.width < 0.45 * glyph.height) and _on_string(glyph, lines, spacing) is not None else _through_line(glyph, ink, band)
        for glyph in glyphs
    ]
    kept: list[_Glyph] = []
    for glyph in glyphs:
        # Overly wide blobs usually have a digit's bottom edge fused with a string line (e.g. '2' in '12'); trim side stubs lying solely on string lines.
        if glyph.width > 1.1 * size:
            glyph = _trim_line_stubs(glyph, lines, reach, force=True)
        glyph.trimmed = _trim_line_stubs(glyph, lines, reach)
        # Allow up to 1.7x size for tall parentheses, and up to 1.6x width for digits fused with slashes (e.g. "0/"), split later.
        if not 0.40 * size <= glyph.height <= 1.7 * size or glyph.width > 1.6 * size:
            continue
        centre = (glyph.y0 + glyph.y1) / 2.0
        string = int(np.argmin([abs(centre - line) for line in lines]))
        if abs(centre - lines[string]) > 0.42 * spacing:
            continue
        if string == 0 and lines[0] - glyph.y0 >= 0.6 * size and int(glyph.mask[max(0, int(lines[0]) + 2 - glyph.y0) :].sum()) <= 0.1 * int(glyph.mask.sum()):
            continue  # Standing on top of the first string: the measure number of a TAB-only score (the upper half of a slide slash is shorter)
        glyph.string = string
        kept.append(glyph)
    kept = [glyph for glyph in kept if not _stem_link(glyph, kept, size)]
    # A slide slash is centred on its own string. A stroke on one side only is the end of a tie arc drawn over the digits of the next string when it
    # comes down (or up) right onto one of them, and a flag when it runs out of the strip.
    for glyph in kept:
        rows = np.flatnonzero(glyph.mask.any(axis=1))
        line, top, bottom = lines[glyph.string], glyph.y0 + int(rows[0]), glyph.y0 + int(rows[-1])
        if min(line - top, bottom - line) > 0.2 * size:
            continue
        below = bottom - line > line - top
        end = glyph.x0 + float(np.flatnonzero(glyph.mask[rows[-1 if below else 0]]).mean())
        glyph.stray = (bottom >= region.shape[0] - 1 if below else top <= 0) or any(
            other.string == glyph.string + (1 if below else -1)
            and other.height >= 0.7 * size
            and other.x0 - 0.15 * size <= end <= other.x1 + 0.15 * size
            and 0 <= (other.y0 - bottom if below else top - other.y1) <= 0.4 * size
            for other in kept
        )
    return kept


def _part_brackets(ink: np.ndarray, strings: np.ndarray, lines: list[float], size: float) -> None:
    """Part the parentheses of a chord held on neighbouring strings, which touch end to end in large print and would go as a stem: blank `ink` in-place
    midway between the strings. Every part must bulge to the same side, which no stem, rest or digit does."""
    text = cv2.subtract(ink, strings)
    # Without the flat strokes, which belong to tie arcs touching the parentheses.
    text = cv2.subtract(text, cv2.morphologyEx(text, cv2.MORPH_OPEN, np.ones((1, int(round(0.3 * size)) + 1), np.uint8)))
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(text, connectivity=8)
    for index in range(1, count):
        x, y, width, height, _area = (int(value) for value in stats[index])
        if height <= 1.5 * size or not 0.15 * size <= width <= 0.6 * size:
            continue
        mask = labels[y : y + height, x : x + width] == index
        columns = np.array([np.flatnonzero(row).mean() if row.any() else np.nan for row in mask])
        aside = np.nan_to_num(np.abs(columns - np.nanmedian(columns)))
        near = int(round(0.15 * size))
        cuts = [
            cut - near + int(aside[cut - near : cut + near + 1].argmax())  # The tips meet there
            for upper, lower in zip(lines, lines[1:])
            if 0.3 * size < (cut := int(round((upper + lower) / 2.0)) - y) < height - 0.3 * size
        ]
        sides = set()
        for first, last in zip([0, *cuts], [*cuts, height - 1]):
            part = columns[first : last + 1][~np.isnan(columns[first : last + 1])]
            if part.size < 0.7 * size:
                break
            bulge = part[[0, -1]] - part[part.size // 3 : 2 * part.size // 3 + 1].mean()
            if np.abs(bulge).min() < 0.08 * size or bulge[0] * bulge[1] < 0:
                break
            sides.add(bulge[0] > 0)
        else:
            if cuts and len(sides) == 1:
                for cut in cuts:
                    ink[y + cut, x : x + width][mask[cut]] = 0


def _without_rings(ink: np.ndarray, lines: list[float], size: float, stacked: bool = False) -> np.ndarray:
    """Erase thin circular rings around digits (half/whole notes) on the raw ink image so the inner digit survives string erasure.

    A ring is a clean circle centered on a string line with radius 0.65–0.95 glyph sizes:
    >=90% inked along the circumference and mostly blank just outside it.
    `stacked`: digits are small enough to stand on every string, so the parentheses of a held chord make a circle with the digits above and below them;
    their strokes go on outside it, whereas a string line there is thin.
    """
    height, width = ink.shape
    angles = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
    columns = np.arange(width)[:, None]
    near = cv2.dilate(ink, np.ones((3, 3), np.uint8))
    outer = max(3, int(round(0.15 * size)))

    def covered(image: np.ndarray, line: float, radius: float, angles: np.ndarray = angles) -> np.ndarray:
        """Fraction of circumference pixels inked for each column center on `line`; out-of-bounds samples count as blank."""
        ys = np.round(line + radius * np.sin(angles)).astype(int)
        xs = np.round(columns + radius * np.cos(angles)).astype(int)
        inside = (ys >= 0) & (ys < height) & (xs >= 0) & (xs < width)
        return (image[np.clip(ys, 0, height - 1), np.clip(xs, 0, width - 1)].astype(bool) & inside).mean(axis=1)

    result = ink.copy()
    ys, xs = np.mgrid[0:height, 0:width]
    for line in lines:
        radii = np.arange(0.65 * size, 0.95 * size, 1.0)
        # To cover 90% of the circle, at most 7 of the 72 angles may miss, so 17 of any 24 must hit.
        if max(covered(near, line, radius, angles[::3]).max() for radius in radii) < 17 / 24 - 1e-6:
            continue
        cover = np.stack([covered(near, line, radius) for radius in radii])
        cover[np.stack([covered(ink, line, radius + outer) for radius in radii]) > 0.4] = 0.0
        if stacked and cover.max() >= 0.9:
            for arc in (angles[np.sin(angles) > 0.8], angles[np.sin(angles) < -0.8]):
                cover[np.stack([np.minimum(covered(ink, line, radius + outer, arc), covered(ink, line, radius + outer + 2, arc)) for radius in radii]) > 0.1] = 0.0
        while cover.max() >= 0.9:
            index, column = np.unravel_index(int(cover.argmax()), cover.shape)
            # Dilated ink covers several neighbouring circles equally well: the ring is the middle one.
            tied = np.argwhere(cover[:, : column + int(0.5 * size)] >= cover[index, column] - 1e-6)
            radius, centre = np.interp(tied[:, 0].mean(), np.arange(len(radii)), radii), tied[:, 1].mean()
            distance = np.hypot(ys - line, xs - centre)
            inner = outside = max(2.5, 0.1 * size)
            # A bold ring is thicker than that: take in every radius inked most of the way around.
            while inner < 0.5 * radius and ink[np.abs(distance - radius + inner) <= 0.5].mean() > 0.6:
                inner += 0.5
            while outside < 0.5 * radius and ink[np.abs(distance - radius - outside) <= 0.5].mean() > 0.6:
                outside += 0.5
            result[(distance >= radius - inner) & (distance <= radius + outside)] = 0
            cover[:, max(0, column - int(size)) : column + int(size)] = 0.0
    return result


def _without_ovals(ink: np.ndarray, lines: list[float], spacing: float) -> np.ndarray:
    """Erase the upright ovals around the stacked digits of a chord held for a half or whole note (one digit alone: `_open_circle`).

    Halfway between two strings no digit reaches, so an oval shows there as two thin strokes with a blank between them;
    the ellipse through them that encloses the strings it spans must then be inked nearly all around."""
    height, width = ink.shape
    angles = np.linspace(0.0, 2.0 * np.pi, 90, endpoint=False)
    near = cv2.dilate(ink, np.ones((3, 3), np.uint8)).astype(bool)
    result = ink
    for index, (upper, lower) in enumerate(zip(lines, lines[1:])):
        middle = (upper + lower) / 2.0
        row = ink[min(height - 1, int(round(middle)))]
        edges = np.flatnonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))))
        strokes = [(first, end) for first, end in zip(edges[::2], edges[1::2])]
        for (x0, x1), (x2, x3) in zip(strokes, strokes[1:]):
            half = (x3 - 1 - x0) / 2.0 - 0.5 * min(x1 - x0, x3 - x2) + 0.5
            if max(x1 - x0, x3 - x2) > max(3, 0.25 * spacing) or not 0.45 * spacing <= half <= 1.1 * spacing:
                continue
            centre = (x0 + x3 - 1) / 2.0
            best = (0.0, 0.0, 0.0, 0.0)
            # The strokes may belong to any part of an oval over more than two strings; `first` is the one it starts on.
            for first in range(index + 1):
                for last in range(index + 1, len(lines)):
                    cy = (lines[first] + lines[last]) / 2.0
                    for extra in np.arange(0.6, 1.1, 0.05) * spacing:
                        tall = (lines[last] - lines[first]) / 2.0 + extra
                        wide = half / np.sqrt(1.0 - ((middle - cy) / tall) ** 2)
                        ys, xs = np.round(cy + tall * np.sin(angles)).astype(int), np.round(centre + wide * np.cos(angles)).astype(int)
                        inside = (ys >= 0) & (ys < height) & (xs >= 0) & (xs < width)
                        cover = float((near[np.clip(ys, 0, height - 1), np.clip(xs, 0, width - 1)] & inside).mean())
                        if cover > best[0]:
                            best = (cover, cy, tall, wide)
            cover, cy, tall, wide = best
            if cover < 0.9:
                continue
            ys, xs = np.mgrid[0:height, 0:width]
            dy, dx = (ys - cy) / tall, (xs - centre) / wide
            radius = np.maximum(np.hypot(dy, dx), 1e-6)
            slope = np.hypot(dy / tall, dx / wide) / radius  # How fast `radius` grows per pixel
            if result is ink:
                result = ink.copy()
            result[np.abs(radius - 1.0) / np.maximum(slope, 1e-6) <= max(1.6, 0.13 * spacing)] = 0
    return result


def _end_height(cleaned: np.ndarray, band: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> int:
    """Count inked rows in `[y0, y1)` across columns `[x0, x1)`, including the matching half across an erased string band
    (e.g. a slide-out arc after '12' attaches only to the bottom half of '2', which alone is shorter than a full digit)."""
    used = cleaned[:, x0:x1].any(axis=1)
    rows = int(np.count_nonzero(used[y0:y1]))
    for edge, step in ((y0 - 1, -1), (y1, 1)):
        gap = 0
        while 0 <= edge < len(used) and band[edge, 0] and not used[edge]:
            edge, gap = edge + step, gap + 1
        half = 0
        while 0 <= edge < len(used) and used[edge]:
            edge, half = edge + step, half + 1
        rows += gap + half if gap and half else 0
    return rows


def _part_stacked(ink: np.ndarray, stems: np.ndarray, strings: np.ndarray, lines: list[float], size: float, reach: int) -> bool:
    """Split vertically touching chord digits on adjacent strings (e.g. stacked '1'/'4' whose vertical strokes join into a stem-like line).

    True stems extend beyond the digits. If a vertical run stays within the top of the upper digit and
    bottom of the lower digit, with a full digit on each string and blank space outside, cut `ink`
    in-place along the midpoint row between the two strings. Rests, rings, and clef letters do not fit this geometry.
    """
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(stems, connectivity=8)
    if count < 2:
        return False
    text = cv2.subtract(ink, strings)
    _count, blocks, spans, _centroids = cv2.connectedComponentsWithStats(text, connectivity=8)
    parted = False
    for upper, lower in zip(lines, lines[1:]):
        middle = int(np.ceil((upper + lower) / 2.0)) - 1
        for x, y, width, height, _area in stats[1:]:
            if not (upper - 0.65 * size <= y < middle < y + height <= lower + 0.65 * size):
                continue
            left, right = max(0, int(x - 1.3 * size)), int(x + width + 1.3 * size)
            # Only cut components spanning from the upper string to the lower string; parenthesis tips stop before the midpoint.
            touching = [
                block for block in np.unique(blocks[middle, left:right])
                if block and spans[block, 1] <= upper + reach + 2 and spans[block, 1] + spans[block, 3] >= lower - reach - 1
            ]
            if not touching:
                continue
            x0, x1 = min(spans[block, 0] for block in touching), max(spans[block, 0] + spans[block, 2] for block in touching)
            rows = text[:, x0:x1].any(axis=1)

            def inked(first: float, last: float) -> bool:
                return bool(rows[max(0, int(round(first))) : max(0, int(round(last))) + 1].any())

            above, below = upper - 0.35 * size, lower + 0.35 * size
            if inked(above - 0.1 * size, above) and inked(below, below + 0.1 * size) and not inked(upper - 0.72 * size, upper - 0.65 * size) and not inked(lower + 0.65 * size, lower + 0.72 * size):
                ink[middle, np.isin(blocks[middle], touching)] = 0
                parted = True
    return parted


def _keep_brackets(stems: np.ndarray, ink: np.ndarray, spacing: float) -> None:
    """Prevent stem erasure from wiping out tall parentheses (whose straight midsection looks like a stem)
    or vertical strokes of digits like '4' when digits slightly exceed string spacing (1.1x–1.2x)."""
    if not stems.any():
        return
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    # A stem running on past the next string beats a stub of string line beside it that makes the piece as wide as a parenthesis.
    through = cv2.morphologyEx(stems, cv2.MORPH_OPEN, np.ones((int(round(1.6 * spacing)), 1), np.uint8))
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        # Components only 2 px wide are stems with a stray pixel attached.
        bracket = height <= 1.4 * spacing and max(3, 1.8 * area / height) <= width <= 0.5 * spacing and not through[y : y + height, x : x + width].any()
        digit = height <= 1.2 * spacing and 0.5 * spacing < width <= 1.05 * spacing
        # Components flush with the top or bottom border are clipped stems (with string-line pixels widening their foot), not parentheses.
        inside = 0 < y and y + height < ink.shape[0]
        if inside and height >= max(9, int(round(1.1 * spacing))) and (bracket or digit):
            stems[y : y + height, x : x + width][labels[y : y + height, x : x + width] == index] = 0


def _distinct(glyphs: list[_Glyph]) -> list[_Glyph]:
    """Deduplicate nearly identical bounding boxes (e.g. when a circled digit split by a string line opens into the same digit twice)."""
    kept: list[_Glyph] = []
    for glyph in sorted(glyphs, key=lambda item: -item.width * item.height):
        area = glyph.width * glyph.height
        duplicate = False
        for other in kept:
            w = min(glyph.x1, other.x1) - max(glyph.x0, other.x0)
            h = min(glyph.y1, other.y1) - max(glyph.y0, other.y0)
            if w > 0 and h > 0 and w * h >= 0.8 * max(area, other.width * other.height):
                duplicate = True
                break
        if not duplicate:
            kept.append(glyph)
    return kept


def _through_line(glyph: _Glyph, ink: np.ndarray, band: np.ndarray) -> _Glyph:
    """Extend a glyph box across an immediately adjacent string band when that string likely overlaps part of the glyph (e.g. top bar of '7').

    String pixels inside the box are added to the mask so the crossed-line templates can match it.
    """
    rows = band[:, 0].astype(bool)
    y0, y1 = glyph.y0, glyph.y1
    # Allow up to 3 rows for faint anti-aliased transition rows between glyph and string line.
    above = [row for row in range(max(0, y0 - 3), y0) if rows[row]]
    if above:
        y0 = above[0]
        while y0 > 0 and rows[y0 - 1]:
            y0 -= 1
    below = [row for row in range(y1, min(len(rows), y1 + 3)) if rows[row]]
    if below:
        y1 = below[-1] + 1
        while y1 < len(rows) and rows[y1]:
            y1 += 1
    if y0 == glyph.y0 and y1 == glyph.y1:
        return glyph
    mask = np.zeros((y1 - y0, glyph.width), bool)
    mask[glyph.y0 - y0 : glyph.y0 - y0 + glyph.height] = glyph.mask
    lined = ink[y0:y1, glyph.x0 : glyph.x1].astype(bool) & rows[y0:y1, None]
    mask |= lined
    extended = _Glyph(glyph.x0, y0, glyph.x1, y1, mask, glyph.string)
    return extended


def _trim_line_stubs(glyph: _Glyph, lines: list[float], reach: int, force: bool = False) -> _Glyph:
    """Trim left/right columns whose ink falls strictly inside string-line bands (string stubs often attached to parentheses).

    By default only trims narrow glyphs; set `force=True` for oversized-width blobs.
    """
    rows = np.arange(glyph.y0, glyph.y1)
    in_band = np.zeros(len(rows), bool)
    for line in lines:
        in_band |= np.abs(rows - line) <= reach + 1
    if in_band.all() or not in_band.any():
        return glyph
    outside = glyph.mask[~in_band].any(axis=0)
    columns = np.flatnonzero(outside)
    if columns.size == 0:
        return glyph
    left, right = int(columns[0]), int(columns[-1]) + 1
    if left == 0 and right == glyph.width:
        return glyph
    # Only trim narrow glyphs (parentheses, '1'); horizontal strokes of '4' and bottom bars of '2' legitimately extend along the line.
    if not force and right - left >= 0.45 * glyph.height:
        return glyph
    mask = glyph.mask[:, left:right]
    rows_used = np.flatnonzero(mask.any(axis=1))
    top, bottom = int(rows_used[0]), int(rows_used[-1]) + 1
    return _Glyph(glyph.x0 + left, glyph.y0 + top, glyph.x0 + right, glyph.y0 + bottom, mask[top:bottom])


def _open_circle(glyph: _Glyph, spacing: float, ink: np.ndarray | None = None) -> list[_Glyph]:
    """Unwrap circled fret numbers (Guitar Pro half/whole notes like ⑤, ⑫): remove the outer ring and split two-digit numbers into separate glyphs.

    When `ink` is provided, sample the interior from the original ink image so any string line
    crossing the digit is preserved for the crossed-line templates.
    """
    height, width = glyph.mask.shape
    # Rings are larger than digits and roughly circular.
    if not 1.1 * spacing <= height <= 1.8 * spacing or not 0.75 <= width / max(1, height) <= 1.3:
        return [glyph]
    border = max(2, int(round(0.18 * min(height, width))))
    ring = np.zeros_like(glyph.mask)
    ring[:border], ring[-border:], ring[:, :border], ring[:, -border:] = True, True, True, True
    # Require >=40% ink coverage along all four border strips (a '4' has only a tip on top and a stem on bottom).
    sides = [
        glyph.mask[:border].any(axis=0).mean(),
        glyph.mask[-border:].any(axis=0).mean(),
        glyph.mask[:, :border].any(axis=1).mean(),
        glyph.mask[:, -border:].any(axis=1).mean(),
    ]
    if min(sides) < 0.4:
        return [glyph]
    if ink is not None:
        opened = _circle_digit(glyph, ink)
        if opened is not None and opened.height >= 0.4 * height:
            return _columns(opened)
    inner = glyph.mask & ~cv2.dilate(
        (glyph.mask & ring).astype(np.uint8), np.ones((3, 3), np.uint8)
    ).astype(bool)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(inner.astype(np.uint8), connectivity=8)
    if count < 2:
        return [glyph]
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, _area = (int(value) for value in stats[index])
    if h < 0.4 * height:
        return [glyph]
    return [_Glyph(glyph.x0 + x, glyph.y0 + y, glyph.x0 + x + w, glyph.y0 + y + h, labels[y : y + h, x : x + w] == index)]


def _columns(glyph: _Glyph) -> list[_Glyph]:
    """Split on blank vertical columns so a circled two-digit number (e.g. '12') yields separate single-digit glyphs."""
    used = glyph.mask.any(axis=0)
    edges = np.flatnonzero(np.diff(np.concatenate([[False], used, [False]]).astype(int)))
    parts: list[_Glyph] = []
    for left, right in zip(edges[::2], edges[1::2]):
        mask = glyph.mask[:, left:right]
        rows = np.flatnonzero(mask.any(axis=1))
        top, bottom = int(rows[0]), int(rows[-1]) + 1
        parts.append(_Glyph(glyph.x0 + int(left), glyph.y0 + top, glyph.x0 + int(right), glyph.y0 + bottom, mask[top:bottom]))
    return parts


def _circle_digit(glyph: _Glyph, ink: np.ndarray) -> _Glyph | None:
    """Extract the digit inside a circle geometrically when it touches the ring and cannot be separated by connected components.

    Circle diameter is taken from the bounding-box height (trailing tie/slide arcs only add width),
    centered half a diameter right of the left edge. Measure the ring stroke width at the top and
    keep ink strictly inside the inner disk (Guitar Pro masks the interior white, so string lines do not cross).
    """
    height = glyph.height
    radius = height / 2.0
    cy, cx = glyph.y0 + radius, glyph.x0 + radius
    column = int(round(cx))
    if column >= ink.shape[1]:
        return None
    # Ring thickness at top: length of the first vertical ink run along the center column.
    top_run = 0
    for row in range(glyph.y0, glyph.y1):
        if ink[row, column]:
            top_run += 1
        elif top_run:
            break
    if not 1 <= top_run <= 0.25 * height:
        return None
    inner = radius - top_run - 0.3
    y0, y1 = glyph.y0, glyph.y1
    x0, x1 = glyph.x0, min(ink.shape[1], glyph.x0 + height)
    ys, xs = np.mgrid[y0:y1, x0:x1]
    disk = (ys + 0.5 - cy) ** 2 + (xs + 0.5 - cx) ** 2 < inner**2
    interior = ink[y0:y1, x0:x1].astype(bool) & disk
    # Side walls of the ring are thicker than the top, leaving small rim arcs inside the inner disk; drop components hugging the inner boundary.
    distance = np.sqrt((ys + 0.5 - cy) ** 2 + (xs + 0.5 - cx) ** 2)
    count, labels, _stats, _centroids = cv2.connectedComponentsWithStats(interior.astype(np.uint8), connectivity=8)
    body = np.zeros_like(interior)
    for index in range(1, count):
        part = labels == index
        if float(distance[part].min()) < inner - 2.5:
            body |= part
    # Attached ring remnants are 1 px wide whereas digit strokes are >=2 px: 2x2 opening isolates the digit, then dilate to restore stroke edges.
    solid = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if solid.any():
        body &= cv2.dilate(solid, np.ones((3, 3), np.uint8)).astype(bool)
    rows = np.flatnonzero(body.any(axis=1))
    cols = np.flatnonzero(body.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return None
    top, bottom, left, right = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    mask = body[top:bottom, left:right]
    return _Glyph(x0 + left, y0 + top, x0 + right, y0 + bottom, mask)


def _stem_link(glyph: _Glyph, glyphs: list[_Glyph], size: float) -> bool:
    """A bare vertical stroke, shorter than a digit, between digits on both neighboring strings is the stem linking a chord that skips this string, not a '1'."""
    if glyph.width > 0.25 * size or np.ptp(glyph.mask.sum(axis=1)) > 1:
        return False
    middle = (glyph.x0 + glyph.x1) / 2.0

    def linked(string: int) -> bool:
        return any(
            other.string == string
            and other.x0 <= middle <= other.x1
            and glyph.height <= 0.8 * other.height
            and max(other.y0 - glyph.y1, glyph.y0 - other.y1) <= 0.3 * size
            for other in glyphs
        )

    return linked(glyph.string - 1) and linked(glyph.string + 1)


def _rejoin(
    pieces: list[_Glyph],
    ink: np.ndarray,
    reach: int,
    spacing: float,
    band: np.ndarray,
    max_width: float | None = None,
    whole: float | None = None,
) -> list[_Glyph]:
    """Rejoin upper/lower halves of digits split by string-line erasure when they overlap horizontally across a string band.

    Does not merge across non-string gaps (e.g. bottom-string digit and stem fragments below) or blobs wider than `max_width` (rings).
    `whole`: in oversized-digit scores, a full-height digit centered on a string stops merging so it does not absorb stem dots across the adjacent string.
    """
    line_rows = band[:, 0].astype(bool)
    on = np.flatnonzero(line_rows)
    centres = [float(group.mean()) for group in np.split(on, np.flatnonzero(np.diff(on) > 1) + 1)] if on.size else []
    pieces = sorted(pieces, key=lambda piece: piece.y0)
    merged = True
    while merged:
        merged = False
        for i, upper in enumerate(pieces):
            for j in range(i + 1, len(pieces)):
                lower = pieces[j]
                if max_width is not None and max(upper.width, lower.width) > max_width:
                    continue
                if whole is not None and any(piece.height >= whole and _on_string(piece, centres, spacing) is not None for piece in (upper, lower)):
                    continue
                gap = lower.y0 - upper.y1
                # Allow partial vertical overlap: split '9' loops/tails or split circled digits can have interleaved bounding boxes.
                if gap < -0.8 * min(upper.height, lower.height) or gap > 2 * reach + 2:
                    continue
                # The gap (or seam when overlapping) must lie on a string band, or be a tiny 1–2 px anti-aliasing break in a thin font (e.g. short vertical of '5').
                rows = line_rows[min(lower.y0, upper.y1) - 1 : max(lower.y0, upper.y1) + 1]
                if not rows.any() and not 0 < gap <= max(2, reach):
                    continue
                # A rhythm stem starting right below a whole digit and running out of the strip is not the digit's foot.
                if not rows.any() and lower.y1 >= ink.shape[0] and lower.width <= 0.3 * spacing and _on_string(upper, centres, spacing) is not None:
                    continue
                # The end of a tie arc right under (or over) a complete parenthesis is not part of it.
                if not rows.any() and any(piece.width <= 0.35 * piece.height and piece.height >= 0.95 * spacing and _on_string(piece, centres, spacing) is not None for piece in (upper, lower)):
                    continue
                # Vertically stacked chord digits on adjacent strings (e.g. stacked 'X' or '10') are also only 2–3 rows apart, but each sits centered on its own string.
                if not rows.any():
                    up, down = _on_string(upper, centres, spacing), _on_string(lower, centres, spacing)
                    if up is not None and down is not None and up != down:
                        continue
                overlap = min(upper.x1, lower.x1) - max(upper.x0, lower.x0)
                if overlap < 0.4 * min(upper.width, lower.width):
                    continue
                # A slide, tie or bend arrow ending right under (or over) a whole digit: halves of one digit have its strokes running through the gap.
                # Across 1-2 blank rows, which a faint digit may have itself, the whole one must sit right on its string, unless both together are too tall for a digit.
                if not ink[upper.y1 : max(upper.y1, lower.y0), min(upper.x0, lower.x0) : max(upper.x1, lower.x1)].any(axis=1).all() and any(
                    piece.height >= 0.75 * spacing and _on_string(piece, centres, spacing, 0.3 if gap > 2 or lower.y1 - upper.y0 > 1.25 * spacing else 0.1) is not None for piece in (upper, lower)
                ):
                    continue
                pieces[i] = _union(upper, lower, ink)
                pieces.pop(j)
                merged = True
                break
            if merged:
                break
    return pieces


def _on_string(piece: _Glyph, centres: list[float], spacing: float, off: float = 0.3) -> int | None:
    """Return the string index if a piece is at least ~0.6 spacings tall and centered within `off` spacings of a string line, else None."""
    if piece.height < 0.6 * spacing:
        return None
    centre = (piece.y0 + piece.y1) / 2.0
    near = [index for index, line in enumerate(centres) if abs(centre - line) <= off * spacing]
    return near[0] if near else None


def _union(upper: _Glyph, lower: _Glyph, ink: np.ndarray) -> _Glyph:
    x0, y0 = min(upper.x0, lower.x0), min(upper.y0, lower.y0)
    x1, y1 = max(upper.x1, lower.x1), max(upper.y1, lower.y1)
    mask = np.zeros((y1 - y0, x1 - x0), bool)
    mask[upper.y0 - y0 : upper.y1 - y0, upper.x0 - x0 : upper.x1 - x0] |= upper.mask
    mask[lower.y0 - y0 : lower.y1 - y0, lower.x0 - x0 : lower.x1 - x0] |= lower.mask
    # Restore vertical/diagonal stroke pixels inside the erased string gap where both above and below carry ink.
    gap_top, gap_bottom = upper.y1 - y0, lower.y0 - y0
    if gap_bottom > gap_top:
        above = mask[gap_top - 1] if gap_top > 0 else np.zeros(mask.shape[1], bool)
        below = mask[gap_bottom] if gap_bottom < mask.shape[0] else np.zeros(mask.shape[1], bool)
        grown_above = _widen(above)
        grown_below = _widen(below)
        bridge = ink[upper.y1 : lower.y0, x0:x1].astype(bool) & (grown_above & grown_below)[None, :]
        mask[gap_top:gap_bottom] |= bridge
    return _Glyph(x0, y0, x1, y1, mask)


def _widen(row: np.ndarray) -> np.ndarray:
    """Dilate a 1D boolean row by 1 pixel on each side."""
    grown = row.copy()
    grown[1:] |= row[:-1]
    grown[:-1] |= row[1:]
    return grown


def classify(canvas: np.ndarray, bank: Bank, narrow: bool | None = None) -> tuple[str | None, float, float]:
    """Return `(label, best_correlation, margin_over_runner_up_digit)`.

    Margins are computed among digits; letters and parentheses must clearly beat the top digit
    because '1' closely resembles 'T' and ')'. `narrow` restricts candidates by aspect ratio:
    narrow glyphs can only be '1' and wide ones cannot (None = unrestricted; see `_narrow`),
    cleanly separating '1' from '7' when correlations are close.
    """
    scores: dict[str, float] = {}
    for (label, _template), score in zip(bank, corr_all(canvas, bank)):
        if score > scores.get(label, -1.0):
            scores[label] = score
    if narrow is not None:
        for label in list(scores):
            if label.isdigit() and (label == "1") != narrow:
                del scores[label]
    digits = sorted(((label, score) for label, score in scores.items() if label.isdigit()), key=lambda item: -item[1])
    others = sorted(((label, score) for label, score in scores.items() if not label.isdigit()), key=lambda item: -item[1])
    if not digits:
        return None, 0.0, 0.0
    if others and others[0][1] >= digits[0][1] + 0.05:
        return others[0][0], others[0][1], others[0][1] - digits[0][1]
    second = digits[1][1] if len(digits) > 1 else -1.0
    if digits[0][1] - second >= _CLEAR_MARGIN or len(digits) < 2:
        return digits[0][0], digits[0][1], digits[0][1] - second
    return _chamfer_decide(canvas, bank, [label for label, _score in digits[:3]], dict(digits))


# Use correlation directly when margin reaches this threshold; otherwise break ties with chamfer distance.
_CLEAR_MARGIN = 0.08
# Two cluster centroids with correlation >= this value are treated as the same digit.
_TWIN = 0.92
# A cluster below `MIN_SCORE` takes an unclaimed digit from this many glyphs and this correlation on.
_LEFTOVER = 5
_LEFTOVER_SCORE = 0.55


def _chamfer_decide(
    canvas: np.ndarray,
    bank: Bank,
    candidates: list[str],
    scores: dict[str, float],
) -> tuple[str | None, float, float]:
    """Break close correlation ties using symmetric chamfer distance between strokes.

    Correlation is insensitive to an extra stroke segment (e.g. flat-top '3' vs. '8' differ by ~0.04),
    whereas chamfer distance highlights it. Returns a margin scaled to match the correlation threshold.
    """
    ink = canvas >= 0.4
    if not ink.any():
        return None, 0.0, 0.0
    distance_to_ink = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 3)
    best: dict[str, float] = {}
    for label, template in bank:
        if label not in candidates:
            continue
        stroke = template >= 0.4
        if not stroke.any():
            continue
        distance_to_stroke = cv2.distanceTransform((~stroke).astype(np.uint8), cv2.DIST_L2, 3)
        value = 0.5 * (float(distance_to_stroke[ink].mean()) + float(distance_to_ink[stroke].mean()))
        best[label] = min(best.get(label, float("inf")), value)
    ranked = sorted(best.items(), key=lambda item: item[1])
    if len(ranked) < 2:
        return None, 0.0, 0.0
    (label, value), (_second, other) = ranked[0], ranked[1]
    # Relative gap: a 20% lead maps to 0.04 (MIN_MARGIN). Require a larger lead if overriding the top-correlation candidate.
    relative = (other - value) / max(other, 1e-6)
    if label != candidates[0]:
        relative -= 0.15
    return label, scores.get(label, 0.0), relative * 0.2


def adapted_tab_bank(
    measures: list[tuple[np.ndarray, TabStaff, tuple[int, int] | None]],
    bank: Bank | None = None,
) -> Bank:
    """Build a song-specific template bank by clustering all candidate glyphs across the piece and labeling cluster centroids.

    Within one piece, fret digits share the same font and size so instances of the same digit look
    nearly identical. Generic templates can be ambiguous on a specific font (e.g. MuseScore '9' vs. '0'
    differ by 0.01), but exclusivity resolves them: confident clusters claim their digit first, while
    ambiguous clusters take the best unclaimed digit. Also measures song-wide glyph size and records
    it on each measure's `TabStaff.size` for `read_frets`.
    """
    bank = bank or tab_bank()
    canvases: list[np.ndarray] = []
    large = _large_digits(measures)
    for image, staff, bars in measures:
        spacing = staff.spacing
        staff.size = large * spacing
        region, lines, size = _glyph_region(image, staff)
        for glyph in _glyphs(region, lines, spacing, size):
            if bars is not None and any(glyph.x0 - 0.35 * spacing <= bar <= glyph.x1 + 0.35 * spacing for bar in bars):
                continue
            # Skip narrow glyphs ('1', parentheses): they are already easy to distinguish.
            if glyph.width < 0.5 * glyph.height:
                continue
            patch = np.where(glyph.mask, region[glyph.y0 : glyph.y1, glyph.x0 : glyph.x1], 0)
            canvases.append(fit_gray(patch))
    clusters = _cluster(canvases)
    labelled: list[tuple[np.ndarray, str, float, float]] = []
    weights: list[tuple[int, dict[str, float]]] = []  # Per-cluster glyph count and digit correlations.
    for members in clusters:
        if len(members) < 3:
            continue
        centroid = np.mean(np.stack([canvases[index] for index in members]), axis=0).astype(np.float32)
        scores = _digit_scores(centroid, bank)
        label, top, margin = _ranked(scores)
        labelled.append((centroid, label, top, margin))
        weights.append((len(members), scores))
    # Group near-identical clusters via union-find: greedy clustering can split one digit into sub-clusters
    # (sub-pixel rasterization shifts on small upscaled scores, or a 1 px width difference shifting the glyph by 1 column).
    # Vote the digit label per group weighted by cluster size so one weak sub-cluster (e.g. '8' misread as '6') cannot poison its twins.
    group = list(range(len(labelled)))
    def root(index: int) -> int:
        while group[index] != index:
            index = group[index]
        return index
    for i in range(len(labelled)):
        for j in range(i):
            if _shifted_corr(labelled[i][0], labelled[j][0]) >= _TWIN:
                group[root(i)] = root(j)
    members: dict[int, list[int]] = {}
    for index in range(len(labelled)):
        members.setdefault(root(index), []).append(index)
    # Assign most confident groups first, then less confident ones.
    claimed: list[tuple[str, np.ndarray, bool]] = []  # (digit, centroid, confident)
    own: list[tuple[str, np.ndarray]] = []
    unsure: list[tuple[int, dict[str, float], np.ndarray, list[int]]] = []
    for indices in sorted(members.values(), key=lambda indices: -max(labelled[index][3] for index in indices)):
        best = max(indices, key=lambda index: labelled[index][3])
        total = sum(weights[index][0] for index in indices)
        scores = {
            digit: sum(weights[index][0] * weights[index][1].get(digit, 0.0) for index in indices) / total
            for digit in weights[best][1]
        }
        _label, top, margin = _ranked(scores)
        centroid = labelled[best][0]
        allowed = _HOLES.get(_holes(centroid >= 0.5 * float(centroid.max())), "")
        # A closed loop in the averaged shape rules out a digit without one ('5' ahead of '6'), so a small lead is not trusted.
        if margin < (_CLEAR_MARGIN if allowed and _label not in allowed else 0.02):
            # Near-tie at the top (e.g. bold '8' vs '6' within 0.002): use hole count (8 -> 2; 0,4,6,9 -> 1) among close candidates.
            scores = {digit: score for digit, score in scores.items() if digit in allowed and top - score < _CLEAR_MARGIN} or scores
            _label, top, margin = _ranked(scores)
        chosen = _claim(centroid, top, margin, claimed, scores)
        if chosen is None and top >= MIN_SCORE and _label in allowed:
            chosen = _label  # Another rasterization of a digit already claimed: its loops say so, and unlabeled it would be read by the other digits' shapes.
        if chosen is None:
            unsure.append((total, scores, centroid, indices))
            continue
        sure = chosen == _label and margin >= _CLEAR_MARGIN
        for index in indices:
            # Follow the group's label as long as this sub-cluster still reads as a digit, or has the loops of this one.
            if index == best or labelled[index][2] >= MIN_SCORE or chosen in _HOLES.get(_holes(labelled[index][0] >= 0.5 * float(labelled[index][0].max())), ""):
                claimed.append((chosen, labelled[index][0], sure))
                own.append((chosen, labelled[index][0]))
    # A face far from every template (handwriting) scores too low to claim its digits outright, so what is left over is told by elimination: drawn like
    # a labeled cluster it is that digit, otherwise its best match nobody claimed. Its loops must fit, which keeps arcs and slide lines out.
    for total, scores, centroid, indices in sorted(unsure, key=lambda item: -item[0]):
        fitting = _HOLES.get(_holes(centroid >= 0.5 * float(centroid.max())), "2357")
        alike, twin = max(((_shifted_corr(centroid, other), digit) for digit, other in own if digit in fitting), default=(0.0, ""))
        top, digit = max((score, digit) for digit, score in scores.items() if digit in fitting)
        if alike < _TWIN:
            twin = digit if total >= _LEFTOVER and top >= _LEFTOVER_SCORE and all(digit != label for label, _other in own) else ""
        if twin:
            own.extend((twin, labelled[index][0]) for index in indices)
    return tuple(own) + bank


def _shifted_corr(left: np.ndarray, right: np.ndarray) -> float:
    """Best correlation over one-pixel rasterization differences: a 1 px width difference shifts the 12-col canvas by 1 column, and an anti-aliased top or
    bottom row just above the ink threshold makes the box 1 px taller, rescaling the whole glyph (unaligned correlation drops to ~0.6)."""
    best = _glyph_corr(left, right)
    for fixed, other in ((left, right), (right, left)):
        for top, bottom in ((0, 20), (2, 19), (1, 18), (2, 18)):
            posed = other
            if bottom - top < 20:
                columns = np.flatnonzero((other[top:bottom] > 0.1).any(axis=0))
                if not columns.size:
                    continue
                posed = fit_gray(other[top:bottom, columns[0] : columns[-1] + 1])
            for shift in (-1, 0, 1):
                moved = np.zeros_like(posed)
                moved[:, max(0, shift) : 12 + min(0, shift)] = posed[:, max(0, -shift) : 12 + min(0, -shift)]
                best = max(best, _glyph_corr(fixed, moved))
    return best


def _ranked(scores: dict[str, float]) -> tuple[str, float, float]:
    """Return `(best_digit, best_score, margin_over_second)`."""
    ranked = sorted(scores.items(), key=lambda item: -item[1])
    return ranked[0][0], ranked[0][1], ranked[0][1] - ranked[1][1] if len(ranked) > 1 else 1.0


def _claim(
    centroid: np.ndarray, top: float, margin: float, claimed: list[tuple[str, np.ndarray, bool]], scores: dict[str, float]
) -> str | None:
    """Assign a digit to a glyph cluster, falling back to the next candidate if the top digit is already claimed by a distinct shape and margin is small; returns None if unresolved."""
    for label, score in sorted(scores.items(), key=lambda item: -item[1])[:3]:
        # Fall back only when the runner-up is close and the cluster itself is clean (e.g. MuseScore '9' vs '0' differ by 0.01).
        # Avoid cascading fallback on blurry video-overlaid blobs (e.g. a blurry '8' falling past claimed '8' and '6' down to '0').
        if score < MIN_SCORE or top - score >= _CLEAR_MARGIN:
            break
        if score < top and top < 0.8:
            # Do not fall back for inherently unclear clusters (e.g. background-blurred glyphs).
            break
        # Only confident clusters block a digit: when two uncertain clusters share the same top digit (e.g. one crossed by a string, one clean), order should not force the second onto another digit.
        taken = any(
            other_label == label and sure and _glyph_corr(centroid, other) < 0.85 for other_label, other, sure in claimed
        )
        if taken and margin < _CLEAR_MARGIN:
            continue
        return label
    return None



def _digit_scores(canvas: np.ndarray, bank: Bank) -> dict[str, float]:
    scores: dict[str, float] = {}
    for (label, _template), score in zip(bank, corr_all(canvas, bank)):
        if label.isdigit() and score > scores.get(label, -1.0):
            scores[label] = score
    return scores


def _cluster(canvases: list[np.ndarray], threshold: float = 0.9) -> list[list[int]]:
    """Greedy shape clustering followed by k-means-style refinement.

    During greedy assignment, centroids drift so input ordering can merge two variants of a digit
    (string-crossed vs. clean) into a blurred centroid, causing frame-order sensitivity. Reassigning
    against final centroids for a few rounds stabilizes the clusters.
    """
    centroids: list[np.ndarray] = []
    members: list[list[int]] = []
    for index, canvas in enumerate(canvases):
        best, best_score = -1, threshold
        for position, centroid in enumerate(centroids):
            score = _glyph_corr(canvas, centroid)
            if score >= best_score:
                best, best_score = position, score
        if best < 0:
            centroids.append(canvas.copy())
            members.append([index])
            continue
        members[best].append(index)
        count = len(members[best])
        centroids[best] = centroids[best] + (canvas - centroids[best]) / count
    if not canvases:
        return members
    stack = np.stack(canvases).reshape(len(canvases), -1).astype(np.float64)
    for _round in range(5):
        means = np.stack([stack[group].mean(axis=0) for group in members])
        # Zero-mean normalized correlation matching `_glyph_corr`, vectorized across all clusters.
        nearest = np.argmax(_unit_rows(stack) @ _unit_rows(means).T, axis=1)
        regrouped = [group for group in (np.flatnonzero(nearest == position).tolist() for position in range(len(members))) if group]
        if regrouped == members:
            break
        members = regrouped
    return members


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    centred = matrix - matrix.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centred, axis=1, keepdims=True)
    return centred / np.where(norms < 1e-6, 1.0, norms)


def _longest_run(values: np.ndarray) -> int:
    best = current = 0
    for value in values:
        current = current + 1 if value else 0
        best = max(best, current)
    return best

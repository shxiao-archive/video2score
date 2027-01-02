"""Non-fret TAB markings: slide slashes, hammer-on/pull-off and tie arcs, vibrato, bends,
bass slap/pop and H/P letters, staccato dots, and repeat/ending signs.

Re-exported from `tab`.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence
import cv2
import numpy as np
from video2score.numbers import _fit_glyph
from video2score.tab_glyph import _Glyph, Bank, FretNote, TabStaff, _longest_run, bend_hooks, classify
from video2score.tab_segment import _read_glyph, _single_stroke, _slash_direction


def _flat_slash(image: np.ndarray, staff: TabStaff, string: int, x0: int, x1: int) -> str | None:
    """Detect a flat slide slash hugging a string line across `[x0, x1)`: returns "/" or "\\", or None.

    Requires ink within +/-0.6 spacings of the string line (excluding the string rows) to span most
    of the interval with column mean y rising or falling monotonically along x.
    """
    spacing = staff.spacing
    y = staff.lines[string - 1]
    if x1 - x0 < 0.7 * spacing:
        return None
    ink = (255 - image) >= 110
    reach = max(2, int(round(0.1 * spacing)))
    top, bottom = max(0, int(y - 0.6 * spacing)), min(image.shape[0], int(y + 0.6 * spacing) + 1)
    window = ink[top:bottom, x0:x1]
    line = int(round(y)) - top
    near = np.arange(max(0, line - reach), min(window.shape[0], line + reach + 1))
    # Very flat slashes merge with the string line in the middle and lose that section when the band is masked out,
    # so covering >=50% of columns suffices. When spacing is small and frets are far apart, the whole slash stays within
    # 2–3 px of the string line and gets wiped out by `near`: retry masking only rows inked in >=60% of columns (the
    # string itself), requiring 80% coverage, higher linearity, and >=0.2 spacing total rise (string stubs stay <0.12).
    # A clearly rising straight stroke may leave wider gaps to the two numbers.
    whole = near[window[near].mean(axis=1) >= 0.6]
    for rows, cover, straight, rise in ((near, 0.5, 0.8, 0.0), (whole, 0.8, 0.9, 0.2), (whole, 0.6, 0.95, 0.4)):
        rest = window.copy()
        rest[rows] = False
        ys, xs = np.nonzero(rest)
        columns = np.unique(xs)
        if columns.size < max(6, cover * (x1 - x0)):
            continue
        heights = np.array([ys[xs == column].mean() for column in columns])
        if np.std(heights) == 0:
            continue
        slope = float(np.corrcoef(columns, heights)[0, 1])
        if abs(slope) >= straight and abs(np.polyfit(columns, heights, 1)[0]) * (columns[-1] - columns[0]) >= rise * spacing:
            return "/" if slope < 0 else "\\"
    return None


def _between_slide(image: np.ndarray, staff: TabStaff, first: FretNote, second: FretNote) -> None:
    """Detect a very flat slide slash spanning the gap between two adjacent notes on the same string
    (nearly flush with the string line so glyph extraction erased it); legato ("sl." / arc) is checked later."""
    slash = _flat_slash(image, staff, first.string, first.right + 2, second.left - 2)
    if slash is None:
        return
    first.slide = slash
    first.slide_x = (first.right + second.left) / 2.0
    first.slide_next = True
    first.legato = True


def drop_ghost_slides(clean: np.ndarray, staff: TabStaff, notes: list[FretNote], bars: tuple[int, int]) -> None:
    """Drop multi-frame voted slides where the same span is blank on the cleaned (background-removed) image.

    Background illustration strokes or overlaid lyrics can mimic a slash across raw frames but vanish
    or fade after cleaning (string-line rows excluded). Very flat real slides may also be washed out
    with the string line, so keep slides that have "sl." printed above them.
    """
    spacing = staff.spacing
    letters = ((255 - clean) >= 110).astype(np.uint8)
    ink = clean < 100
    reach = max(1, int(round(0.07 * spacing)))
    for line in staff.lines:
        row = int(round(line))
        ink[max(0, row - reach) : row + reach + 1] = False

    def empty(note: FretNote, x0: float, x1: float) -> bool:
        y = staff.lines[note.string - 1]
        window = ink[max(0, int(y - 0.6 * spacing)) : int(y + 0.6 * spacing) + 1, max(0, int(x0)) : max(0, int(x1))]
        # When two digits sit close together, only a narrow gap remains with few slash pixels outside the string line; scale by gap width.
        return window.size > 0 and int(window.sum()) < 0.3 * min(spacing, window.shape[1])

    for note in notes:
        row = [other for other in notes if other.string == note.string]
        if note.slide and note.slide_x is not None:
            end = min((other.left for other in row if other.left > note.right), default=bars[1])
            if empty(note, note.right + 2, min(end - 2, max(note.slide_x + spacing, note.right + 2 * spacing))) and not _legato_text(letters, staff, (note.x, end)):
                note.slide, note.slide_next, note.slide_x, note.legato, note.slur_next = None, False, None, False, False
        if note.slide_in:
            start = max((other.right for other in row if other.right < note.left), default=bars[0])
            if empty(note, max(start + 2, note.left - 2 * spacing), note.left - 2):
                note.slide_in = None


def _exit_slide(image: np.ndarray, staff: TabStaff, note: FretNote, right_bar: int) -> None:
    """Detect a slash from the last note to the right barline (legato slide into the next measure);
    if a thin arc also spans from near the note to the barline in the outer band, mark `slur_next`."""
    spacing = staff.spacing
    y = staff.lines[note.string - 1]
    slash = _flat_slash(image, staff, note.string, note.right + 2, right_bar - 2)
    ink = (255 - image) >= 110
    # A slash running over to the next string is a slide-out that merely ends close to the barline (`loose_exits`).
    if slash is None or _loose_exit(ink, staff, note, int(right_bar - 0.2 * spacing)) is not None:
        return
    reach = max(2, int(round(0.1 * spacing)))
    note.slide = slash
    note.slide_x = (note.right + right_bar) / 2.0
    note.legato = True
    # Outer arc: a thin stroke spanning from near the note to the barline in the 0.6–1.5 spacing band above or below the string.
    for side in (-1, 1):
        b0 = max(0, int(y - 1.5 * spacing if side < 0 else y + 0.6 * spacing))
        b1 = min(image.shape[0], int(y - 0.6 * spacing if side < 0 else y + 1.5 * spacing))
        band = ink[b0:b1, note.left : right_bar - 1].astype(np.uint8)
        if band.size == 0:
            continue
        # The band may include an adjacent string (e.g. string 3 lies in the upper band of string 4); ignore components confined to string rows.
        line_rows = {int(round(other)) - b0 + offset for other in staff.lines for offset in range(-reach, reach + 1)}
        count, labels, stats, _centroids = cv2.connectedComponentsWithStats(band, connectivity=8)
        for index in range(1, count):
            x, y_top, w, h, area = (int(value) for value in stats[index])
            if all(y_top + row in line_rows for row in range(h)):
                continue
            if x <= 0.8 * spacing and x + w >= band.shape[1] - 0.5 * spacing and h <= 1.0 * spacing and area <= 0.3 * spacing * w:
                note.slur_next = True
                return


def _lone_slash(glyph: _Glyph, region: np.ndarray, bank: Bank, typical: float) -> str | None:
    """Classify a standalone slash separated from digits (single stroke, roughly digit height, not a confident digit).
    Strip full-width string-line rows before checking single-stroke topology."""
    if not 0.4 * typical <= glyph.height <= 1.2 * typical or glyph.width > 1.3 * typical:
        return None
    keep = glyph.mask.sum(axis=1) < 0.8 * glyph.width
    stroke = replace(glyph, mask=glyph.mask[keep]) if keep.any() and not keep.all() else glyph
    if not _single_stroke(stroke):
        return None
    label, score, _canvas = _read_glyph(glyph, region, bank)
    if label is not None and label.isdigit() and score >= 0.7:
        return None
    return _slash_direction(glyph)


def _attach_slashes(notes: list[FretNote], lone: list[tuple[_Glyph, str]], typical: float) -> None:
    """Attach standalone slashes to adjacent notes on the same string: right of a note -> slide-out, left -> slide-in, between two -> between-note slide."""
    reach = 1.2 * typical
    for glyph, slash in lone:
        before = max((note for note in notes if 0 <= glyph.x0 - note.right <= reach), key=lambda note: note.right, default=None)
        after = min((note for note in notes if 0 <= note.left - glyph.x1 <= reach), key=lambda note: note.left, default=None)
        if before is not None and before.slide is None:
            before.slide = slash
            before.slide_x = (glyph.x0 + glyph.x1) / 2.0
            before.slide_next = after is not None
        elif after is not None and after.slide_in is None:
            after.slide_in = slash


def mark_arcs(image: np.ndarray, staff: TabStaff, notes: list[FretNote], bars: tuple[int, int] | None = None) -> None:
    """Detect separate thin arcs above or below digits (hammer-on / pull-off) and link covered same-string notes sequentially.

    Searches the 0.55–1.5 spacing band above/below each string (after erasing string lines) for wide,
    low, sparse curved strokes (>=1 spacing wide, <1 spacing tall, arching away from the string).
    An arc often spans 3 notes (grace note + H + P). Notes already linked by a slide get `slur_next`.
    """
    spacing = staff.spacing
    ink = ((255 - image) >= 110).astype(np.uint8)
    length = max(9, int(round(1.2 * spacing)))
    long_runs = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1)))
    band = np.zeros_like(ink)
    reach = max(2, int(round(0.1 * spacing)))
    for line in staff.lines:
        row = int(round(line))
        band[max(0, row - reach) : row + reach + 1] = 1
    left, right = bars if bars is not None else (0, ink.shape[1])
    # String lines are only 1–2 rows thick while `band` is wider; a flat arc apex grazing the band would be split if erased indiscriminately.
    # Only erase rows densely inked across the measure (plus their immediate 1 px anti-aliased neighbors).
    strings = long_runs & band
    solid = strings[:, left:right].mean(axis=1) >= 0.35
    strings[np.convolve(solid, (1, 1, 1), "same") == 0] = 0
    cleaned = cv2.subtract(ink, strings)
    # An arc's apex often crosses the adjacent string line and breaks in two after erasure: vertically close gaps strictly inside string bands
    # (closing outside string bands would fuse arc tips with the digits beneath).
    cleaned |= cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2 * reach + 3))) & band
    for string in range(1, staff.strings + 1):
        row = sorted((note for note in notes if note.string == string), key=lambda note: note.x)
        if not row:
            continue
        y = staff.lines[string - 1]
        for side in (-1, 1):
            y0 = max(0, int(round(y - 1.5 * spacing if side < 0 else y + 0.55 * spacing)))
            y1 = min(cleaned.shape[0], int(round(y - 0.55 * spacing if side < 0 else y + 1.5 * spacing)))
            if y1 - y0 < 3:
                continue
            window = cleaned[y0:y1, left:right].astype(bool)
            found = sorted(_arcs(window, side, spacing, min_width=0.8, stroke=0.28))
            for first_arc, second_arc in zip(found, found[1:]):
                # A long arc whose apex crossed a string line was split into two halves: both broken ends sit at each half's deepest point
                # (unlike two separate arcs whose ends curve back toward the string), so link the pair of notes straddling the gap.
                if second_arc[0] - first_arc[1] > 1.5 * spacing or not (_deepest(window, side, first_arc, -1) and _deepest(window, side, second_arc, 0)):
                    continue
                centre = left + (first_arc[1] + second_arc[0]) / 2.0
                gap = next(((a, b) for a, b in zip(row, row[1:]) if a.x < centre < b.x), None)
                if gap is not None:
                    if gap[0].slide_next:
                        gap[0].slur_next = True
                    else:
                        gap[0].arc_next = True
            for x0, x1 in found:
                # Arc ends often stop beside a digit rather than over its center; test coverage against digit left/right edges.
                covered = [note for note in row if note.right >= left + x0 - 0.6 * spacing and note.left <= left + x1 + 0.6 * spacing]
                # An arc extending to the right barline continues into the next measure on the same string (resolved cross-bar by `_link_arcs`).
                if covered and x1 >= window.shape[1] - 0.5 * spacing:
                    covered.append(covered[-1])
                for first, _second in zip(covered, covered[1:]):
                    # Cross-measure slides have `legato` rather than `slide_next`.
                    if first.slide_next or (first.slide and first.legato):
                        first.slur_next = True
                    else:
                        first.arc_next = True
            # Arc whose apex was clipped off or erased along an adjacent string leaves only two inward-sloping tips; allow up to 4 covered notes.
            # The legs of an "X" on the next string slope like such tips: leave the numbers of the other strings out.
            window = window.copy()
            for note in notes:
                if note.string != string:
                    middle, half = staff.lines[note.string - 1] - y0, 0.5 * max(spacing, staff.size)
                    window[max(0, int(middle - half)) : max(0, int(middle + half) + 1), max(0, int(note.left) - left - 1) : max(0, int(note.right) - left + 2)] = False
            upright = window if side > 0 else window[::-1]
            row[-1].arc_out |= bool(_arc_ends(upright, row[-1].x - left, spacing, 1))
            row[0].arc_in |= bool(_arc_ends(upright, row[0].x - left, spacing, -1))
            for start, first in enumerate(row[:-1]):
                for stop in range(start + 1, min(start + 4, len(row))):
                    if first.slur_next or first.arc_next or not _cut_arc(upright, first.x - left, row[stop].x - left, spacing):
                        continue
                    for note in row[start:stop]:
                        if note.slide_next:
                            note.slur_next = True
                        else:
                            note.arc_next = True
        for first, second in zip(row, row[1:]):
            # A small arc can also lie between the two digits, at the height of their upper halves.
            x0, x1 = int(first.right) + 1, int(second.left)
            if first.arc_next or first.slide or x1 - x0 < 0.5 * spacing:
                continue
            between = cleaned[max(0, int(round(y - 0.7 * spacing))) : int(round(y)), x0:x1].astype(bool)
            if any(b - a >= 0.5 * between.shape[1] for a, b in _arcs(between, -1, spacing, min_width=0.5)):
                first.arc_next = True
        _slung_ties(cleaned, y, row, (left, right), spacing)
    _stem_arcs(ink, staff, notes)
    # Two tightly spaced digits leave no room for a slash: an arc with "sl." centered above them indicates a legato slide, not H/P.
    for string in range(1, staff.strings + 1):
        row = sorted((note for note in notes if note.string == string), key=lambda note: note.x)
        for first, second in zip(row, row[1:]):
            if first.arc_next and first.slide is None and first.fret != second.fret and second.left - first.right < 0.8 * spacing and _legato_text(ink, staff, (first.x, second.x)):
                first.slide = "/" if second.fret > first.fret else "\\"
                first.slide_x, first.slide_next, first.legato = (first.right + second.left) / 2.0, True, True
                first.slur_next, first.arc_next = True, False
    # "sl." printed above the TAB over a slash marks a legato slide (Guitar Pro emits slide only; add a slur only if an arc is also drawn below).
    # Also check the last note's cross-bar slide. "sl." sits over the slash midpoint, which on a long cross-bar slash can be 2–3 spacings away,
    # so search the entire span from this note to the next same-string note or right barline.
    for note in notes:
        if note.slide and note.slide_x is not None:
            end = min((other.left for other in notes if other.string == note.string and other.left > note.right), default=bars[-1] if bars else note.slide_x)
            span = (min(note.slide_x - 1.5 * spacing, note.right), max(note.slide_x + 1.5 * spacing, end))
            note.legato = note.legato or _legato_text(ink, staff, span)


def _slung_ties(cleaned: np.ndarray, y: float, row: list[FretNote], bars: tuple[int, int], spacing: float) -> None:
    """Detect tie arcs slung right below the string line between two digits (not curving underneath them),
    where the main arc band only catches a tiny bottom sliver.

    Checks adjacent same-string, same-fret note pairs and barline gaps for the first/last notes
    (string lines already erased). Final tie confirmation relies on the standard staff (`_link_ties`)
    or the matching end across the barline (`_link_across_bars`).
    """
    top, bottom = int(round(y + max(2, int(round(0.1 * spacing))))) + 1, int(round(y + 0.9 * spacing))
    for first, second in zip(row, row[1:]):
        if (first.fret, first.dead, second.dead) == (second.fret, False, False) and _slung(cleaned[top:bottom, first.right + 1 : second.left], spacing) == "both":
            first.arc_next = True
    row[-1].arc_out |= _slung(cleaned[top:bottom, row[-1].right + 1 : bars[1] - 1], spacing) == "left"
    row[0].arc_in |= _slung(cleaned[top:bottom, bars[0] + 2 : row[0].left], spacing) == "right"


def _slung(window: np.ndarray, spacing: float) -> str | None:
    """Classify which end(s) of a slung arc under a string line rise toward the string: "both", or "left"/"right" when one end dips to the boundary."""
    if window.size == 0:
        return None
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(window.astype(np.uint8), connectivity=8)
    if count < 2:
        return None
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_WIDTH]))
    x, _y, width, _height, area = (int(value) for value in stats[index])
    # A tie arc spans from one digit edge to the next digit or barline; digit edges and slashes fail to fill the span.
    if width < 6 or width < 0.6 * window.shape[1] or area > 0.25 * spacing * width:
        return None
    edge = np.array([np.flatnonzero(column)[-1] for column in (labels[:, x : x + width] == index).T if column.any()], float)
    quarter = max(1, edge.size // 4)
    left, middle, right = edge[:quarter].mean(), edge[quarter:-quarter].mean(), edge[-quarter:].mean()
    if abs(left - right) <= 0.2 * spacing:
        return "both" if middle - (left + right) / 2.0 >= min(0.08 * spacing, 0.05 * width) else None
    # Only half of a cross-bar arc is visible (its apex may lie in the adjacent measure, making this half nearly straight):
    # the lower end reaches the barline edge while the upper end sits right below the string line.
    side, reached = ("left", window.shape[1] - x - width) if left < right else ("right", x)
    return side if min(edge[0], edge[-1]) <= 0.3 * spacing and reached <= 0.2 * spacing else None


def _stem_arcs(ink: np.ndarray, staff: TabStaff, notes: list[FretNote]) -> None:
    """In TAB scores with stems and beams drawn above the TAB, H/P and tie arcs sit above the stem tips:
    an upward-curving thin arc whose ends align with two stemmed notes links consecutive notes on the same string."""
    spacing = staff.spacing
    y0, y1 = max(0, int(staff.top - 5.5 * spacing)), int(staff.top - 0.2 * spacing)
    if y1 - y0 < 2 * spacing:
        return
    window = ink[y0:y1].astype(bool)
    tall = cv2.morphologyEx(ink[y0:y1], cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(round(1.2 * spacing)))))
    reach = max(1, int(round(0.25 * spacing)))

    def stemmed(x: float) -> bool:
        """True if a stem sits directly above `x` with its lower end within 0.6 spacings of the top TAB line."""
        rows = np.flatnonzero(tall[:, max(0, int(x) - reach) : int(x) + reach + 1].any(axis=1))
        return rows.size > 0 and rows[-1] >= window.shape[0] - 0.6 * spacing

    ordered = sorted((note for note in notes if stemmed(note.x)), key=lambda note: note.x)
    if len(ordered) < 2:
        return
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(ink[y0:y1], connectivity=8)
    for index in range(1, count):
        x0, top, width, height, area = (int(value) for value in stats[index])
        x1 = x0 + width
        # When a tuplet numeral overlaps the arc, the tail on that side may be shortened; do not require equal end heights.
        if top == 0 or width < max(6, 0.5 * spacing) or not 0.15 * spacing <= height <= 2.5 * spacing or height > width:
            continue
        edge = np.array([np.flatnonzero(column)[0] for column in (labels[:, x0:x1] == index).T], float)
        apex = int(round(np.flatnonzero(edge == edge.min()).mean()))
        length = float(np.hypot(1.0, np.diff(edge)).sum() + 1.0)
        rising, falling = np.diff(edge[: apex + 1]), np.diff(edge[apex:])
        if area > 0.25 * spacing * length or not 0.2 * width <= apex <= 0.8 * width or rising.max(initial=0) > 0 or falling.min(initial=0) < 0 or max(edge[0], edge[-1]) - edge.min() < 0.15 * spacing:
            continue
        start, stop = (min(ordered, key=lambda note: abs(note.x - x)) for x in (x0, x1))
        if start.x >= stop.x or abs(start.x - x0) > 0.6 * spacing or abs(stop.x - x1) > 0.6 * spacing:
            continue
        covered = [note for note in ordered if start.x <= note.x <= stop.x]
        for first, second in zip(covered, covered[1:]):
            if first.string == second.string and not first.slide_next:
                first.arc_next = True


def loose_exits(frames: list[np.ndarray], clean: np.ndarray | None, staff: TabStaff, notes: list[FretNote], bars: tuple[int, int]) -> None:
    """Detect slide-out slashes (straight or curved) starting slightly past a digit and reaching the adjacent string;
    require detection in over half of the raw frames and confirmation on the cleaned image (filtering persistent background edges)."""
    inks = [(255 - frame) >= 110 for frame in frames]
    for note in notes:
        if note.slide or note.arc_next or note.arc_out:
            continue
        end = int(min((other.left for other in notes if other.left > note.right), default=bars[1]) - 0.2 * staff.spacing)
        seen = [_loose_exit(ink, staff, note, end) for ink in inks]
        found = max((stroke for stroke in seen if stroke), key=seen.count, default=None)
        if found is None or 2 * sum(stroke is not None and stroke[0] == found[0] for stroke in seen) <= len(frames):
            continue
        again = found if clean is None else _loose_exit((255 - clean) >= 110, staff, note, end)
        if again is not None and again[0] == found[0]:
            note.slide, note.slide_x = found


def _loose_exit(ink: np.ndarray, staff: TabStaff, note: FretNote, end: int) -> tuple[str, float] | None:
    """Check for a single-run stroke stepping monotonically right from this note's string toward an adjacent string; returns `(slash, center_x)`.

    Arcs have two runs per row, stems do not move right, and rests reverse direction. Require blank rows
    outside both strings to reject strokes passing through.
    """
    spacing = staff.spacing
    x0, y = note.right + 2, staff.lines[note.string - 1]
    if end - x0 < 0.7 * spacing:
        return None
    for way, slash in ((1, "\\"), (-1, "/")):
        def row(part: float) -> np.ndarray:
            line = int(round(y + way * part * spacing))
            return ink[line, x0:end] if 0 <= line < ink.shape[0] else np.zeros(end - x0, bool)

        # Ignore augmentation dots printed within half a spacing above the string line.
        if any(row(part).any() for part in (-0.9, -0.7, 1.5, 1.7)):
            continue
        centres = []
        for part in np.arange(0.2, 0.81, 0.05):
            columns = np.flatnonzero(row(part))
            if not columns.size or columns[-1] - columns[0] + 1 != columns.size or columns.size > 0.7 * spacing:
                break
            centres.append(float(columns.mean()))
        else:
            if centres[0] <= 1.5 * spacing and centres[-1] - centres[0] >= 0.35 * spacing and min(np.diff(centres)) >= -0.5:
                return slash, x0 + (centres[0] + centres[-1]) / 2.0
    return None


def _deepest(window: np.ndarray, side: int, arc: tuple[int, int], end: int) -> bool:
    """True if the left (`end=0`) or right (`end=-1`) end of an arc fragment lies at its deepest point (within 1 row of the extremum)."""
    pick = (lambda rows: -int(rows.min())) if side < 0 else (lambda rows: int(rows.max()))
    edge = [pick(rows) for rows in (np.flatnonzero(column) for column in window[:, arc[0] : arc[1]].T) if rows.size]
    return edge[end] >= max(edge) - 1


def _cut_arc(window: np.ndarray, xa: float, xb: float, spacing: float) -> bool:
    """Detect a mid-clipped arc (cropped by the valid frame boundary) leaving two inward-sloping tips
    adjacent to the two notes that terminate on the same row (within 0.12 spacings)."""
    if xb - xa < 0.8 * spacing:
        return False
    lefts, rights = _arc_ends(window, xa, spacing, 1), _arc_ends(window, xb, spacing, -1)
    return any(abs(a - b) <= max(1, 0.12 * spacing) for a in lefts for b in rights)


def _arc_ends(window: np.ndarray, note_x: float, spacing: float, way: int) -> list[int]:
    """Return the bottom row of each thin stroke near `note_x` sloping right (`way=1`) or left (`way=-1`) — the end of an arc adjacent to a note."""
    if window.shape[0] < 3:
        return []
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(window.astype(np.uint8), connectivity=8)
    ends: list[int] = []
    for index in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[index])
        if w < 0.3 * spacing or h < 0.25 * spacing or area > 0.3 * spacing * max(w, h):
            continue
        mask = labels[y : y + h, x : x + w] == index
        top = np.flatnonzero(mask[: max(1, h // 3)].any(axis=0)).mean()
        low = np.flatnonzero(mask[-max(1, h // 3) :].any(axis=0)).mean()
        # A long half (a tie cut by the barline) is placed by its near end: its middle lies far out.
        middle = min(w / 2.0, 0.5 * spacing) + (x - note_x if way > 0 else note_x - x - w)
        if way * (low - top) > 0 and -0.3 * spacing <= middle <= 0.9 * spacing:
            ends.append(y + h)
    return ends


def _legato_text(ink: np.ndarray, staff: TabStaff, span: tuple[float, float]) -> bool:
    """Detect "sl." printed above the TAB near a slide slash: a tall narrow 'l' flanked by a shorter 's' on the left or a dot on the right.

    Rejects H/P (single wider component) and stems descending from the standard staff (taller than one spacing).
    """
    spacing = staff.spacing
    y0, y1 = max(0, int(staff.top - 2.5 * spacing)), max(0, int(staff.top - 0.3 * spacing))
    x0, x1 = max(0, int(span[0])), min(ink.shape[1], int(span[1]))
    if y1 <= y0 or x1 <= x0:
        return False
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(ink[y0:y1, x0:x1], connectivity=8)
    pieces = [tuple(int(value) for value in stats[index]) for index in range(1, count) if stats[index][4] >= 2]
    for index in range(1, count):
        # Components touching the top window edge are ledger-line noteheads + stems descending from the standard staff.
        if stats[index][cv2.CC_STAT_TOP] > 0 and _joined_sl(labels == index, tuple(int(value) for value in stats[index]), spacing):
            return True
    for lx, ly, lw, lh, _area in pieces:
        if not (0.4 * spacing <= lh <= 1.0 * spacing and lw <= 0.3 * spacing):
            continue
        bottom = ly + lh
        for px, py, pw, ph, _ in pieces:
            if px == lx and py == ly:
                continue
            near_bottom = abs(py + ph - bottom) <= 0.2 * spacing
            # Italic 'l' extends slightly left at the bottom so its bounding box may touch or slightly overlap 's'.
            s_left = near_bottom and px < lx and -0.1 * spacing <= lx - (px + pw) <= 0.4 * spacing and 0.2 * spacing <= ph <= 0.6 * spacing
            dot_right = near_bottom and 0 <= px - (lx + lw) <= 0.4 * spacing and max(pw, ph) <= 0.25 * spacing
            if s_left or dot_right:
                return True
    return False


def _joined_sl(mask: np.ndarray, box: tuple[int, int, int, int, int], spacing: float) -> bool:
    """Detect fused "sl." (on small upscaled scores where s, l, and dot merge into one blob):
    left columns only have lower ink ('s') while the right side has a full-height vertical stroke ('l').
    Excludes H/P (full-height stroke on the left) and bass ledger-line slide slashes '/' (no full-height column)."""
    x, y, width, height, _area = box
    if not (0.5 * spacing <= height <= 1.1 * spacing and 0.35 * spacing <= width <= 0.9 * spacing):
        return False
    part = mask[y : y + height, x : x + width]
    tops = np.array([np.flatnonzero(column)[0] if column.any() else height for column in part.T])
    low = tops >= 0.35 * height
    left = max(2, int(round(0.3 * width)))
    return bool(low[:left].all() and (part[:, left:].sum(axis=0) >= 0.7 * height).any() and (tops[left:] <= 0.15 * height).any())


def _arcs(window: np.ndarray, side: int, spacing: float, min_width: float = 1.0, along: bool = False, stroke: float = 0.25) -> list[tuple[int, int]]:
    """Return `(x0, x1)` spans of thin curved ink components in `window`.

    `min_width`: minimum width in spacings. `along`: measure average thickness along outer arc length
    (for standard-staff ties) instead of horizontal width (for TAB H/P arcs). `stroke`: maximum mean thickness in spacings.
    """
    out: list[tuple[int, int]] = []
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(window.astype(np.uint8), connectivity=8)
    for index in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[index])
        if w < min_width * spacing or h > 1.0 * spacing:
            continue
        mask = labels[:, x : x + w] == index
        # Guitar Pro arcs are crescent-shaped (thick middle, tapered tips); measure curvature along the outer edge (top row above, bottom row below).
        pick = (lambda rows: rows.min()) if side < 0 else (lambda rows: rows.max())
        centres = np.array([pick(np.flatnonzero(column)) for column in mask.T if column.any()], float)
        if centres.size < 6:
            continue
        # Thinness check: mean thickness < `stroke` (0.25) spacings. Standard-staff ties use outer arc length so short steep ties
        # (between ledger-line noteheads) are not rejected as too thick. TAB arcs use horizontal width so jagged background blobs
        # (arc-length thickness >= 0.18) fail, while true arcs fused at the apex with an H/P letter (~0.13 by arc length) still pass at <= 0.16.
        length = float(np.hypot(1.0, np.diff(centres)).sum() + 1.0)
        if area > stroke * spacing * (length if along else w) and (along or area > 0.16 * spacing * length):
            continue
        quarter = centres.size // 4
        ends = (centres[:quarter].mean() + centres[-quarter:].mean()) / 2.0
        middle = centres[quarter:-quarter].mean()
        # Upper arcs (side = -1) have smaller y in the middle, lower arcs larger y; require >= 0.08 spacing bow (or 5% of width for short grace arcs).
        if (ends - middle) * -side >= min(0.08 * spacing, 0.05 * w):
            out.append((x, x + w))
    return out


def legato_letters(notes: list[FretNote], letters: list[list[tuple[float, str]]], spacing: float) -> None:
    """Use H (hammer-on) and P (pull-off) letters centered between two TAB notes to mark `arc_next`
    when the arc itself is occluded by an adjacent string line.

    Bass pop 'P' sits directly over a note, not between two notes. `letters` holds per-frame `bass_attacks`
    results; require a majority of frames to confirm.
    """
    ordered = sorted(notes, key=lambda note: note.x)
    for first, second in zip(ordered, ordered[1:]):
        if first.string != second.string or first.fret == second.fret or first.dead or second.dead or first.slide_next or first.arc_next:
            continue
        kind, gap = ("H" if second.fret > first.fret else "pop"), second.x - first.x
        middle, reach = (first.x + second.x) / 2.0, min(0.25 * gap, gap / 2.0 - 0.5 * spacing)
        if sum(any(found == kind and abs(x - middle) <= reach for x, found in frame) for frame in letters) * 2 > len(letters):
            first.arc_next = True


def bass_attacks(image: np.ndarray, staff: TabStaff, bars: tuple[int, int] | None = None) -> list[tuple[float, str]]:
    """Detect slap "S", pop "P" (and hammer-on "H", palm mute "P.M.") letters above the TAB: returns `(center_x, label)`.

    Letters sit roughly one spacing above the top TAB line (or stacked higher with "sl." / "H").
    Classifies glyph-sized (~0.65 spacing tall) components by vertical stems: 2 stems -> H;
    1 stem with upper loop -> P; no full stem with top/middle/bottom horizontal ink -> S.
    """
    spacing = staff.spacing
    y0 = max(0, int(staff.top - 3.5 * spacing))
    y1 = max(y0, int(staff.top - 0.2 * spacing))
    x0, x1 = (bars[0], bars[-1]) if bars else (0, image.shape[1])
    ink = (image[y0:y1, x0:x1] < 128).astype(np.uint8)
    if ink.size == 0:  # Staff sits flush with the top edge or empty crop: connectedComponents throws on empty input.
        return []
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    found: list[tuple[float, str]] = []
    scrapes: list[float] = []
    boxes = [tuple(int(value) for value in stats[index, :4]) for index in range(1, count)]
    for index in range(1, count):
        x, y, w, h = boxes[index - 1]
        # Components touching the top border descend from above (stems, flags, beams when the standard staff is close), not floating TAB letters.
        if y == 0:
            continue
        if not (0.5 * spacing <= h <= 0.9 * spacing and 0.3 * spacing <= w <= 0.7 * spacing):
            continue
        letter = _attack_letter(labels[y : y + h, x : x + w] == index)
        if letter == "pop" and any(
            _period(box, x + w, y + h, spacing) for box in boxes
        ):
            # Pick scrape "P.S.": period followed by S; neither letter is pop, slap, or palm mute.
            after = next((k for k, box in enumerate(boxes) if 0 < box[0] - x - w <= 0.8 * spacing and abs(box[1] - y) <= 0.15 * spacing and abs(box[3] - h) <= 0.15 * spacing), None)
            if after is not None:
                ax, ay, aw, ah = boxes[after]
                if _attack_letter(labels[ay : ay + ah, ax : ax + aw] == after + 1) == "slap":
                    scrapes.append(x0 + ax + aw / 2.0)
                    continue
            # Palm mute "P.M.": P followed immediately by a period (standalone pop P has no period). M often clips at the barline, so estimate center at +1 spacing.
            found.append((x0 + x + 1.0 * spacing, "palm"))
            continue
        if letter is not None:
            found.append((x0 + x + w / 2.0, letter))
    return [item for item in found if item[0] not in scrapes]


def staff_attacks(image: np.ndarray, top: float, spacing: float, bars: tuple[int, int]) -> list[tuple[float, str, int, bool]]:
    """Detect standalone "S" and "P" letters above the standard staff (above top line `top`):
    returns `(center_x, "slap" | "pop", height, clipped_at_top)`.

    This region also holds measure numbers, chord symbols, rehearsal marks, fingerings, and tuplet
    numerals (measure number '5' looks like 'S'); piece-level filtering in `_staff_letters` decides
    whether they are slap/pop marks. Rejects letters with another glyph within 0.3 heights ("sl.", "P.M.", chords, multi-digit numbers).
    """
    bottom = int(top - 0.1 * spacing)
    if bottom < spacing:
        return []
    ink = (image[:bottom, bars[0] : bars[1]] < 128).astype(np.uint8)
    if ink.size == 0:
        return []
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    boxes = [tuple(int(value) for value in stats[index, :4]) for index in range(1, count)]
    found: list[tuple[float, str, int, bool]] = []
    for index, (x, y, w, h) in enumerate(boxes, start=1):
        if y + h == bottom or not (0.7 * spacing <= h <= 1.5 * spacing and 0.4 * spacing <= w <= 1.2 * spacing):
            continue
        letter = _attack_letter(labels[y : y + h, x : x + w] == index)
        if letter not in ("slap", "pop"):
            continue
        # Ignore fragments enclosed inside this letter's own bounding box (e.g. a detached hook tip when the top of 'S' is clipped by the image top edge).
        if any(
            other != index and not (x <= ox and ox + ow <= x + w and y <= oy and oy + oh <= y + h) and max(ox - x - w, x - ox - ow) <= 0.3 * h and min(oy + oh, y + h) > max(oy, y) and 0.08 * h <= oh <= 2 * h and ow <= 2 * h and ow * oh >= 4
            for other, (ox, oy, ow, oh) in enumerate(boxes, start=1)
        ):
            continue
        found.append((bars[0] + x + w / 2.0, letter, h, y == 0))
    return found


def _attack_letter(mask: np.ndarray) -> str | None:
    height, width = mask.shape
    # A vertical stem must be one contiguous run (the right column of 'S' has comparable total ink split into upper/lower segments).
    columns = np.array([_longest_run(mask[:, column]) >= 0.75 * height for column in range(width)])
    stems = 0
    previous = False
    for value in columns:
        if value and not previous:
            stems += 1
        previous = bool(value)
    if stems >= 2:
        return "H"
    if stems == 1:
        # 'P': only the upper half right of the stem has ink (the loop); lower half is empty.
        stem = int(np.flatnonzero(columns)[-1])
        right = mask[:, stem + 1 :]
        if right.size == 0:
            return None
        # Check lower region starting at 3/4 height (some fonts drop the loop to 60% height) while excluding the bottom serif (>=2 rows, ~15% height); keep >=1 row on tiny glyphs.
        low = int(0.75 * height)
        upper, lower = right[: height // 2].sum(), right[low : max(low + 1, height - max(2, round(0.15 * height)))].sum()
        # Loop must reach below 35% height ('f' in "full" only hooks at the very top), measured >=1 column past the stem (upper stem can be 1 px wider).
        rows = np.flatnonzero(right[:low, 1:].any(axis=1))
        return "pop" if upper > 0 and lower <= 0.15 * upper and rows.size and rows[-1] >= 0.35 * height else None
    # 'S': ink present in top, middle, and bottom thirds, with strokes in upper-left and lower-right.
    thirds = [mask[int(i * height / 3) : int((i + 1) * height / 3)].any() for i in range(3)]
    if not all(thirds):
        return None
    left_top = mask[: height // 3, : width // 2].sum()
    right_bottom = mask[2 * height // 3 :, width // 2 :].sum()
    middle = mask[height // 3 : 2 * height // 3]
    # Below its top arc an 'S' runs down the left side, a tuplet '3' down the right side.
    beside = np.nonzero(mask[int(0.2 * height) : int(0.42 * height)])[1]
    if beside.size and beside.mean() + 0.5 > 0.6 * width:
        return None
    # Middle section slopes from top-left to bottom-right with ink near the center.
    return "slap" if left_top > 0 and right_bottom > 0 and middle.sum() > 0 else None


def palm_spans(image: np.ndarray, staff: TabStaff, bars: tuple[int, int], held: bool, ceiling: float = 0.0) -> tuple[list[tuple[float, float]], bool]:
    """Read "P.M." labels above the TAB with the dashed lines behind them: returns the `(x0, x1)` spans they cover and whether the last line runs on into the next measure.

    `held`: a line runs in from the previous measure, so dashes starting at the left barline belong to it. Dashes without either are something else ("let ring", "8va", ...).
    A short upright tick ends the line. `ceiling`: bottom y of the standard staff above.
    """
    spacing = staff.spacing
    y0 = max(0, int(staff.top - 3.5 * spacing), int(ceiling))
    ink = (image[y0 : max(y0, int(staff.top - 0.2 * spacing)), bars[0] : bars[-1]] < 128).astype(np.uint8)
    if not ink.size:
        return [], False
    _count, marks, stats, _centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    boxes = sorted((int(x), int(y), int(w), int(h), index) for index, (x, y, w, h, _area) in enumerate(stats[1:], start=1))
    dashes = [box for box in boxes if box[3] <= 0.3 * spacing and 0.15 * spacing <= box[2] <= 0.7 * spacing and box[2] >= 1.3 * box[3]]

    def line_from(start: float, top: float, bottom: float, stop: int = 0) -> tuple[float, bool] | None:
        """Follow dashes from `start` on: returns `(right end, running up to the right barline)`; None for fewer than three. `stop`: the label's closing period, which is no dash."""
        end, middle, count = start, None, 0
        for x, y, w, h, index in dashes:
            if index == stop:
                continue
            centre = y + h / 2.0
            if x < end - 0.2 * spacing or not top <= centre <= bottom or (middle is not None and abs(centre - middle) > 0.12 * spacing):
                continue
            if x - end > (0.7 if count else 1.0) * spacing:
                break
            end, middle, count = float(x + w), centre, count + 1
        if count < 3:
            return None
        tick = any(-0.2 * spacing <= x - end <= 0.5 * spacing and w <= 0.3 * spacing and 0.35 * spacing <= h <= spacing and y <= middle <= y + h for x, y, w, h, _index in boxes)
        return end, not tick and end >= ink.shape[1] - spacing

    spans: list[tuple[float, float]] = []
    runs_on = False
    if held and (line := line_from(0.0, 0.0, float(len(ink)))) is not None:
        spans.append((bars[0], bars[0] + line[0]))
        runs_on = line[1]
    for x, y, w, h, index in boxes:
        if not (0.4 * spacing <= h <= 1.1 * spacing and 0.5 * h <= w <= 1.1 * h and _p_shaped(marks[y : y + h, x : x + w] == index)):
            continue
        # In small print the 'M' may fall into two pieces, and the period before it run into either letter.
        right = float(x + w)
        for box in boxes:
            if box[0] >= x + w - 0.15 * spacing and abs(box[1] - y) <= 0.15 * h + 1 and box[3] >= 0.7 * h and box[0] - right <= (0.6 if right == x + w else 0.2) * spacing:
                start = box[0] if right == x + w else start
                right = float(max(right, box[0] + box[2]))
        wide = right - start if right > x + w else 0.0
        dot = any(_period(box, x + w, y + h, spacing) for box in boxes)
        if not (0.75 if dot else 1.1) * h <= wide <= 1.7 * h or not _m_shaped(ink[y : y + h, start : int(right)] > 0):
            continue
        line = line_from(right, y, y + h, next((box[4] for box in boxes if _period(box, right, y + h, spacing)), 0))
        spans.append((bars[0] + x, bars[0] + (line[0] if line is not None else right)))
        runs_on = line is not None and line[1]
    return spans, runs_on


def _m_shaped(mask: np.ndarray) -> bool:
    """A stem on the right, at least the upper half of one on the left (a hairline in serif print), and between them ink above or below the bar of an 'H'."""
    height, third = mask.shape[0], mask.shape[1] // 3
    left, right, middle = mask[: height // 2, :third], mask[:, -third:], mask[:, third:-third]
    if min(left.size, right.size, middle.size) == 0 or min(left.mean(axis=0).max(), right.mean(axis=0).max()) < 0.7:
        return False
    return bool(middle[int(0.15 * height) : int(0.35 * height)].any() or middle[int(np.ceil(0.62 * height)) : int(0.85 * height)].any())


def _p_shaped(mask: np.ndarray) -> bool:
    """A full-height stem on the left and ink to its right in the upper part only."""
    height, width = mask.shape
    right = mask[:, width // 2 :]
    upper, lower = int(right[: height // 2].sum()), int(right[int(np.ceil(0.75 * height)) : height - max(1, round(0.12 * height))].sum())
    return bool(mask[:, : width // 2 + 1].mean(axis=0).max() >= 0.8) and upper > 0 and lower <= 0.15 * upper


def vibratos(image: np.ndarray, staff: TabStaff, bars: tuple[int, int] | None = None) -> list[tuple[float, float]]:
    """Detect vibrato wavy lines above the TAB (drawn by Guitar Pro above the vibrato note extending right): returns `(x0, x1)` spans.

    Matches flat (<0.6 spacings tall), long (>=1.5 spacings wide) components whose top profile oscillates through at least 3 peaks.
    A thin line on a small score is mostly gray and falls apart at the normal ink level: a second, paler level catches it.
    """
    spacing = staff.spacing
    y0 = max(0, int(staff.top - 3.5 * spacing))
    y1 = max(y0, int(staff.top - 0.2 * spacing))
    x0, x1 = (bars[0], bars[-1]) if bars else (0, image.shape[1])
    window = image[y0:y1, x0:x1]
    if window.size == 0:  # Staff sits flush with the top edge or empty crop: connectedComponents throws on empty input.
        return []
    found: list[tuple[float, float]] = []
    for level in (128, 176):
        found += [(x0 + a, x0 + b) for a, b in _waves(window < level, spacing) if all(x0 + b < c or x0 + a > d for c, d in found)]
    return found


def _waves(region: np.ndarray, spacing: float) -> list[tuple[float, float]]:
    """Spans of the wavy lines among the connected ink of `region`; see `vibratos`."""
    ink = region.astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    found: list[tuple[float, float]] = []
    for index in range(1, count):
        x, y, w, h = (int(value) for value in stats[index, :4])
        if y == 0 or h > 0.6 * spacing or h < 0.2 * spacing or w < 1.5 * spacing:
            continue
        mask = labels[y : y + h, x : x + w] == index
        tops = np.where(mask.any(axis=0), mask.argmax(axis=0), h)
        # Require real valleys (>=40% of height) between peaks so slightly slanted beams whose top row touches y=0 periodically do not trigger.
        peaks = 0
        dropped = True
        for value in tops:
            if value <= 1 and dropped:
                peaks += 1
                dropped = False
            elif value >= 0.4 * h:
                dropped = True
        if peaks >= 3:
            found.append((float(x), float(x + w)))
    return found


def staccato_dots(image: np.ndarray, staff: TabStaff, bars: tuple[int, int] | None = None) -> list[float]:
    """Detect staccato dots on TAB-only scores: isolated solid dots 0.4–2.0 spacings above the top TAB line; returns center x-coordinates."""
    spacing = staff.spacing
    y0 = max(0, int(staff.top - 2.0 * spacing))
    y1 = max(y0, int(staff.top - 0.3 * spacing))
    x0, x1 = (bars[0], bars[-1]) if bars else (0, image.shape[1])
    ink = (image[y0:y1, x0:x1] < 128).astype(np.uint8)
    if ink.size == 0:  # Staff sits flush with the top edge or empty crop: connectedComponents throws on empty input.
        return []
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    letters = [tuple(int(value) for value in stats[index, :4]) for index in range(1, count) if stats[index, 3] >= 0.5 * spacing]
    found: list[float] = []
    for index in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[index])
        if y == 0 or y + h >= ink.shape[0]:
            continue
        # Periods after letters ("P.M.", "sl.") are not staccato dots.
        if any(_period((x, y, w, h), lx + lw, ly + lh, spacing) for lx, ly, lw, lh in letters):
            continue
        # Solid roughly circular dot (0.12–0.4 spacings wide/tall).
        if not (0.12 * spacing <= w <= 0.4 * spacing and 0.12 * spacing <= h <= 0.4 * spacing and 0.6 <= w / h <= 1.6):
            continue
        if area < 0.55 * w * h:
            continue
        found.append(x0 + x + w / 2.0)
    return found



def repeat_signs(image: np.ndarray, staves: list[tuple[tuple[float, ...], float]], bars: tuple[int, ...]) -> tuple[bool, bool]:
    """Detect repeat barlines at both ends of a measure: returns `(left_forward_repeat, right_backward_repeat)`.

    `staves` is a list of `(line_ys, spacing)` pairs (standard staff and TAB). A repeat sign has a
    thick/thin barline plus two solid dots straddling the staff center within 2.5 spacings of the
    barline (spaces 2 & 3 on standard staff; spaces 1 & 3 on 4-line TAB), and must appear on every
    staff (staccato and augmentation dots are single dots). Some renderers use standard-staff dot
    spacing on TAB so the dots land directly on strings 2 & 3; allow on-line dots on subsequent staves.
    """
    left = right = bool(staves)
    for index, (lines, spacing) in enumerate(staves):
        left = left and _dot_pair(image, lines, spacing, bars[0], bars[0] + 2.5 * spacing, index > 0)
        right = right and _dot_pair(image, lines, spacing, bars[-1] - 2.5 * spacing, bars[-1] + 1, index > 0)
    if len(staves) == 1:
        # On TAB-only scores there is no paired standard staff to confirm dots: require a thick+thin double vertical barline.
        lines, spacing = staves[0]
        left = left and _double_bar(image, lines, spacing, bars[0], 1)
        right = right and _double_bar(image, lines, spacing, bars[-1], -1)
    return left, right


def _double_bar(image: np.ndarray, lines: tuple[float, ...], spacing: float, bar: int, side: int) -> bool:
    """True if at least two distinct full-height vertical barline runs sit within 1.2 spacings inward of `bar`."""
    height, width = image.shape[:2]
    top, bottom = max(0, int(lines[0])), min(height, int(lines[-1]) + 1)
    if bottom <= top:
        return False
    reach = int(round(1.2 * spacing))
    margin = max(4, int(round(0.4 * spacing)))
    x0 = max(0, bar - margin) if side > 0 else max(0, bar - reach)
    x1 = min(width, bar + reach) if side > 0 else min(width, bar + margin + 1)
    if x1 <= x0:
        return False
    full = (image[top:bottom, x0:x1] < 128).mean(axis=0) >= 0.85
    runs = int(np.count_nonzero(np.diff(np.concatenate(([0], full.astype(np.int8), [0]))) == 1))
    return runs >= 2


def ending_bracket(image: np.ndarray, top: float, spacing: float, bars: tuple[int, ...]) -> bool:
    """Detect volta / ending brackets ("1.", "2.") above the standard staff: a long horizontal line spanning
    most of the measure with a downward vertical hook on its left end (`top` is the top staff line y).
    Tuplet brackets are much shorter and broken by a numeral; ties/slurs are curved.
    Shortcut: only reports presence; does not OCR the ending number or emit volta markup to MusicXML/GP yet.
    """
    y1 = int(top - 1.5 * spacing)
    region = (image[: max(0, y1), max(0, bars[0]) : bars[-1]] < 128).astype(np.uint8)
    width = bars[-1] - bars[0]
    length = int(0.6 * width)
    if region.shape[0] < 2 * spacing or length < 5 * spacing:
        return False
    lines = cv2.morphologyEx(region, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(lines, connectivity=8)
    for index in range(1, count):
        x, y, _w, h, _area = (int(value) for value in stats[index])
        if h > 0.3 * spacing:
            continue
        hook = region[y : y + int(round(1.5 * spacing)), max(0, x - 1) : x + max(3, int(round(0.3 * spacing)))]
        if hook.shape[0] and (hook.sum(axis=0) >= 0.9 * 1.5 * spacing).any():
            return True
    return False


def _dot_pair(image: np.ndarray, lines: tuple[float, ...], spacing: float, x0: float, x1: float, on_line: bool = False) -> bool:
    height, width = image.shape[:2]
    left, right = max(0, int(x0)), min(width, int(x1))
    top, bottom = max(0, int(lines[0])), min(height, int(lines[-1]) + 1)
    ink = (image[top:bottom, left:right] < 128).astype(np.uint8)
    if ink.size == 0:
        return False
    whole = ink.copy()
    # Erase full-height vertical barlines first so repeat dots touching the thin barline detach into isolated blobs.
    ink[:, whole.mean(axis=0) >= 0.85] = 0
    for y in lines:  # Erase staff lines so dots sitting in spaces become isolated components.
        row = int(round(y)) - top
        ink[max(0, row - 1) : row + 2] = 0
        if on_line and 2 <= row < ink.shape[0] - 2:
            # Columns inked immediately above or below belong to a dot centered on the line; keep those line pixels.
            columns = (whole[row - 2] | whole[row + 2]).astype(bool)
            ink[row - 1 : row + 2, columns] = whole[row - 1 : row + 2, columns]
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    dots = []
    for index in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[index])
        if not (0.2 * spacing <= w <= 0.65 * spacing and 0.2 * spacing <= h <= 0.65 * spacing and 0.6 <= w / h <= 1.6):
            continue
        center = top + y + h / 2.0
        if area >= 0.55 * w * h and (on_line or min(abs(center - line) for line in lines) >= 0.25 * spacing):
            dots.append((left + x + w / 2.0, center))
    middle = (lines[0] + lines[-1]) / 2.0
    return any(
        abs(a[0] - b[0]) < 0.3 * spacing and abs((a[1] + b[1]) / 2.0 - middle) < 0.3 * spacing and 0.7 * spacing < b[1] - a[1] < 2.4 * spacing
        for a in dots
        for b in dots
    )


def _bend_tips(ink: np.ndarray, spacing: float, broad: float = 0.25) -> list[tuple[float, int]]:
    """Find the `(x, y)` tips of solid triangular arrowheads, at least `broad` spacings wide, on top of a shaft (see `bends`) in a 0/1 ink map."""
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    found = []
    for index in range(1, count):
        x, y, w, h = (int(value) for value in stats[index, :4])
        if y == 0 or h < 1.0 * spacing:
            continue
        mask = labels[y : y + h, x : x + w] == index
        head = mask[: max(3, int(round(0.5 * spacing)))]
        widths = head.sum(axis=1)
        if widths[0] > 3 or widths.max() < broad * spacing:
            continue
        # Solid triangle: widens past 2 px within the first 0.2 spacings (unlike long thin upward stems), with a single contiguous ink run per row above the widest row.
        thin = int(np.argmax(widths > 2)) if (widths > 2).any() else len(widths)
        widest = int(np.argmax(widths))
        if thin > 0.2 * spacing + 1 or any(_runs(row) > 1 for row in head[: widest]):
            continue
        found.append((x + float(np.flatnonzero(mask[0]).mean()), y))
    return found


def _bend_arrows(image: np.ndarray, staff: TabStaff, bank: Bank, bars: tuple[int, int] | None, ceiling: float | None) -> list[tuple[float, int, float, bool]]:
    """Detect bend arrows above the TAB: returns `(tip_x, tip_y, semitones, pale)`, `pale` for a broken head.

    `ceiling`: bottom y of the standard staff above (never search above it; when the standard staff
    sits close to the TAB in page view, a solid notehead on the bottom line tapers upward like an arrow).

    Guitar Pro draws an upward curve from a note's right edge topped by a solid triangular arrowhead
    and a whole-step label (1/4, 1/2, 3/4, full). The curve often crosses a barline so the arrow lands
    in the next measure; this function locates arrows and labels, and `tabscore` links them back to notes.
    Arrowhead: solid triangle widening from <=3 px at the tip to >=0.25 spacings within half a spacing.
    Label: two small digits (numerator/denominator) within 1.5 spacings above the tip, or "full" (2.0 semitones).
    MusicXML `bend-alter` is measured in semitones (2x whole steps).
    """
    spacing = staff.spacing
    y0 = max(0, int(staff.top - 4.0 * spacing), int(np.ceil(ceiling)) if ceiling is not None else 0)
    y1 = max(y0, int(staff.top - 0.2 * spacing))
    x0, x1 = (bars[0], bars[-1]) if bars else (0, image.shape[1])
    ink = (image[y0:y1, x0:x1] < 128).astype(np.uint8)
    if ink.size == 0:  # Staff sits flush with the top edge or empty crop: connectedComponents throws on empty input.
        return []
    stats = cv2.connectedComponentsWithStats(ink, connectivity=8)[2]
    boxes = [tuple(int(value) for value in row[:4]) for row in stats[1:]]
    tips = _bend_tips(ink, spacing)
    solid = len(tips)
    # In large print a pale row parts the head from its shaft, and the line of a held or released bend runs on from the tip: bridge the one and take the thin flat line off
    # (and with it the lowest corners of the triangle).
    upright = cv2.morphologyEx(cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8)), cv2.MORPH_OPEN, np.ones((max(3, int(round(0.12 * spacing))), 1), np.uint8))
    tips += [tip for tip in _bend_tips(upright, spacing, 0.2) if all(abs(tip[0] - other[0]) > 0.6 * spacing for other in tips)]
    found: list[tuple[float, int, float, bool]] = []
    for index, (tip_x, tip_y) in enumerate(tips):
        above = [
            box
            for box in boxes
            if 0.25 * spacing <= box[3] <= 0.8 * spacing
            and tip_y - 1.5 * spacing <= box[1] + box[3] <= tip_y
            and abs(box[0] + box[2] / 2.0 - tip_x) <= 1.0 * spacing
        ]
        # Every bend arrow carries an amount label (fraction or "full"); reject unlabeled arrows.
        if not above:
            continue
        digits = [box for box in above if box[3] <= 0.55 * spacing]
        amount = 2.0
        if len(digits) >= 2:
            # Numerator on upper-left, denominator on lower-right: quarters and halves only (the letters of a small "full" stand on one line).
            digits.sort(key=lambda box: box[0])
            read = []
            for (bx, by, bw, bh), allowed in ((digits[0], "13"), (digits[-1], "24")):
                glyph = ink[by : by + bh, bx : bx + bw] > 0
                label, score, _second = classify(_fit_glyph(glyph), tuple(item for item in bank if item[0] in allowed))
                read.append((label, score))
            (top, sure), (bottom, certain) = read
            # Small italics read weakly, but seldom both at once.
            if top and bottom and min(sure, certain) >= 0.5 and sure + certain >= 1.2 and digits[0][1] + digits[0][3] + 0.1 * spacing <= digits[-1][1] + digits[-1][3]:
                amount = 2.0 * int(top) / int(bottom)
                # Mixed-number bend ("1 1/2" = 3 semitones): a taller whole-step digit ("1" or "2") stands immediately left of the fraction numerator.
                whole_bank = tuple(item for item in bank if item[0] in "12")
                left_tall = [
                    box
                    for box in above
                    if box[3] >= 1.2 * digits[0][3]
                    and 0 <= digits[0][0] - (box[0] + box[2]) <= 0.8 * spacing
                    and abs((box[1] + box[3]) - (digits[-1][1] + digits[-1][3])) <= 0.35 * spacing
                ]
                if left_tall and whole_bank:
                    wx, wy, ww, wh = max(left_tall, key=lambda box: box[0])
                    w_label, w_score, _w_second = classify(_fit_glyph(ink[wy : wy + wh, wx : wx + ww] > 0), whole_bank)
                    if w_label and w_score >= 0.5:
                        amount += 2.0 * int(w_label)
        found.append((x0 + tip_x, y0 + tip_y, amount, index >= solid))
    return found


def _trace(ink: np.ndarray, x: float, y: float, dx: float, dy: float, lines: Sequence[float], spacing: float) -> list[tuple[float, float, bool]]:
    """Follow a thin curve that keeps turning one way, pixel by pixel from `(x, y)` in direction `(dx, dy)`, upright or level: returns its `(x, y, steep)` points.
    String lines are crossed straight on, and the blank around a number that cuts a flat stretch too, if the curve goes on behind it.
    The trace ends where the curve does, turns back, or runs into something broader."""
    half, thick = max(3, int(round(0.2 * spacing))), max(3.0, 0.2 * spacing)
    upright, bent, turned = dy > dx, 0.0, 0  # How far it has turned (0-1), and where that was

    def facing(dx: float, dy: float) -> float:
        return float(np.arctan2(dy, dx)) + (2 * np.pi if upright and dy < 0 else 0.0)  # An upright curve ends level to the left, where the sign changes

    path: list[tuple[float, float, bool]] = []
    pieces: list[list[int]] = []  # Of each stretch without a gap: first and last + 1 index in `path`, gap before it
    lost, offsets, heading = 3, np.arange(-half, half + 1), [facing(dx, dy)]
    bow = max(8, int(round(0.6 * spacing)))
    while lost <= (0.6 * spacing if abs(dx) > abs(dy) else 0.8 * spacing if 0.03 < bent and upright else 3 if upright else max(3, 0.25 * spacing)) and len(path) < 20 * spacing:
        if lost and len(heading) > bow:
            # Out of sight it goes on turning as before, until level.
            angle = facing(dx, dy) + (heading[-1] - heading[-1 - bow]) / bow
            dx, dy = (float(np.cos(angle)), float(np.sin(angle))) if not upright or angle < np.pi else (-1.0, 0.0)
        x, y = x + dx, y + dy
        columns, rows = np.floor(x - dy * offsets + 0.5).astype(int), np.floor(y + dx * offsets + 0.5).astype(int)  # Not `np.round`: from a half it skips every other pixel
        if rows.min() < 0 or rows.max() >= ink.shape[0] or columns.min() < 0 or columns.max() >= ink.shape[1]:
            break
        path.append((x, y, abs(dy) >= abs(dx)))
        if min(abs(y - line) for line in lines) <= 2:
            lost += abs(dx) > abs(dy)
            continue  # Ink of the string line says nothing about the curve, which does not run along it for long either
        edges = np.flatnonzero(np.diff(np.concatenate(([0], ink[rows, columns].astype(np.int8), [0]))))
        centers = [((columns[first] + columns[end - 1]) / 2.0, (rows[first] + rows[end - 1]) / 2.0, end - first) for first, end in zip(edges[::2], edges[1::2])]
        runs = [(dx * (row - y) - dy * (column - x), width) for column, row, width in centers]  # From the pixels themselves, which lie up to half a pixel off `(x, y)`
        shift, width = min(runs, key=lambda run: abs(run[0]), default=(0.0, 0))
        # Nothing lies right above a level stretch on a string; a stroke inside a number passes for one, but has more of the number over it.
        first, last = max(0, int(y - 0.45 * spacing)), max(0, int(y - max(2.5, 0.12 * spacing)))
        over = upright and abs(dx) > 2 * abs(dy) and ink[first:last, int(round(x))].any() and not any(first - 2 <= line <= last + 2 for line in lines)
        if not width or width > thick or abs(shift) > 0.5 * half + (lost <= 2) or over:
            lost += 1
            continue
        if lost > (2 if abs(dy) >= abs(dx) else 0):  # Level, it ends at the blank around its number
            pieces.append([len(path) - 1, 0, lost])
        lost, pieces[-1][1] = 0, len(path)
        x, y = x - dy * shift, y + dx * shift
        path[-1] = (x, y, path[-1][2])
        back = path[max(pieces[-1][0], len(path) - 1 - max(5, int(round(0.3 * spacing))))]
        length = float(np.hypot(x - back[0], y - back[1]))
        if length >= 2:
            dx, dy = (x - back[0]) / length, (y - back[1]) / length
        heading.append(facing(dx, dy))
        turn = 1.0 - dy if upright else dy
        if turn >= bent:
            bent, turned = turn, len(path)
        elif turn < bent - 0.35 or upright and dx > 0.2 and length >= 4:  # Over a shorter stretch a single column is a slope
            pieces = [[first, min(end, turned), gap] for first, end, gap in pieces if first < turned]
            break
    # What follows a gap for a moment only is a stroke of the number.
    while len(pieces) > 1 and pieces[-1][1] - pieces[-1][0] < (0.4 if pieces[-1][2] <= 0.35 * spacing else 0.7) * spacing:
        pieces.pop()
    return path[: pieces[-1][1]] if pieces else []


def _paint_over(image: np.ndarray, rows: slice, columns: slice, across: bool) -> None:
    """Lighten a patch to what lies beside it (`across`: left and right, otherwise above and below), in place; string lines running through stay."""
    y0, y1, x0, x1 = max(0, rows.start), min(image.shape[0], rows.stop), max(0, columns.start), min(image.shape[1], columns.stop)
    if y1 <= y0 or x1 <= x0:
        return
    if across:
        beside = np.maximum(image[y0:y1, max(0, x0 - 1)], image[y0:y1, min(image.shape[1] - 1, x1)])[:, None]
    else:
        beside = np.maximum(image[max(0, y0 - 1), x0:x1], image[min(image.shape[0] - 1, y1), x0:x1])[None, :]
    image[y0:y1, x0:x1] = np.maximum(image[y0:y1, x0:x1], beside)


def _number_at(image: np.ndarray, line: float, x: float, reach: int, bars: tuple[int, int]) -> bool:
    """True if the string line is blanked out on both sides of `x`, as it is around a number and not around a curve that crosses it."""
    rows = image[max(0, int(round(line)) - 1) : int(round(line)) + 2].min(axis=0)
    column = int(round(x))
    sides = [rows[max(0, column - reach - 2) : max(0, column - reach)], rows[column + reach + 1 : column + reach + 3]]
    string = float(np.median(rows[bars[0] : bars[1]]))
    return string < 235 and all(side.size and float(side.min()) > (string + 255) / 2 for side in sides)


def _ink_run(row: np.ndarray, x: int) -> int:
    """Length of the run of ink in `row` that holds column `x`."""
    blank = np.flatnonzero(~row)
    return int(min(blank[blank > x], default=len(row)) - max(blank[blank < x], default=-1) - 1) if row[x] else 0


def lift_bends(
    image: np.ndarray, staff: TabStaff, bank: Bank, bars: tuple[int, int], ceiling: float | None = None
) -> tuple[np.ndarray, list[tuple[float, float, float, int]]]:
    """Take the curves of the bend arrows (`_bend_arrows`) off the image, where they pass for slides, arcs, and digits: returns `(image, [(tip_x, semitones, foot_x, string)])`.
    The foot is where the curve starts, beside or on top of the bent number, or at the left barline when it comes from the previous measure
    (half a spacing left of the tip when the curve cannot be followed). `string` is the one it starts on, 0 when it comes straight down on a number."""
    spacing = staff.spacing
    arrows = _bend_arrows(image, staff, bank, bars, ceiling)
    if not arrows:
        return image, []
    out = image.copy()
    ink = image < 145
    reach = max(2, int(round(0.16 * spacing)))
    found = []
    for tip_x, tip_y, amount, pale in arrows:
        # Below the head the shaft is one thin run; the corners of the head may hang down beside it.
        neck = tip_y + int(round(0.6 * spacing))
        side = int(round(0.3 * spacing))
        near = np.flatnonzero(ink[min(neck, len(ink) - 1), max(0, int(tip_x) - side) : int(tip_x) + side + 1])
        if not near.size:
            if pale:
                continue
            found.append((tip_x, amount, tip_x - 0.5 * spacing, 0))
            continue
        # The line of a release may come down beside the shaft already: the shaft is right below the tip.
        near = min((run.mean() for run in np.split(near, np.flatnonzero(np.diff(near) > 1) + 1)), key=lambda x: abs(max(0, int(tip_x) - side) + x - tip_x))
        path = _trace(ink, max(0, int(tip_x) - side) + float(near), neck, 0.0, 1.0, staff.lines, spacing)
        if pale and (not path or path[-1][1] < staff.top - 0.8 * spacing):
            continue  # Lettering above the TAB (a bold "mf"): no shaft comes down from it
        # A released bend runs on from the tip and comes down to a second arrowhead.
        down = _trace(ink, tip_x + 0.3 * spacing, tip_y + 1, 1.0, 0.0, staff.lines, spacing)
        released = down and down[-1][2] and down[-1][1] - tip_y >= 0.8 * spacing
        beside = np.flatnonzero(np.diff(np.concatenate(([0], ink[min(neck, len(ink) - 1), int(tip_x + 0.2 * spacing) : int(tip_x + spacing)].astype(np.int8), [0]))))
        if not released and len(beside):
            # A quick release turns down at once, too sharply to follow from the tip: pick its line up beside the shaft, mirrored, as it leans the other way.
            start = int(tip_x + 0.2 * spacing) + (beside[0] + beside[1] - 1) / 2.0
            down = [(image.shape[1] - 1 - x, y, steep) for x, y, steep in _trace(ink[:, ::-1], image.shape[1] - 1 - start, neck, 0.0, 1.0, staff.lines, spacing)]
            # It ends at its arrowhead, and not in the number that one points at.
            ahead = [(down[-1][0], down[-1][1] + step, True) for step in range(1, int(0.3 * spacing) + 1)] if down else []
            head = next((index for index, (x, y, _steep) in enumerate(down + ahead) if y < len(ink) and min(abs(y - line) for line in staff.lines) > 2 and _ink_run(ink[int(round(y))], int(round(x))) > max(3, 0.2 * spacing) + 1), None)
            down = down[:head]
            released = head is not None and down and down[-1][1] - tip_y >= 0.8 * spacing
            if released:
                _paint_over(out, slice(tip_y - 2, neck + 1), slice(int(tip_x), int(start) + reach + 1), True)
        curve = path + (down if released else [])
        numbers = [line for line in staff.lines if any(steep and abs(y - line) <= (0.5 * spacing if (x, y, steep) == path[-1] else 1) and _number_at(image, line, x, reach, bars) for x, y, steep in curve)]
        for x, y, steep in curve:
            if any(abs(y - line) <= 0.5 * spacing for line in numbers):
                continue  # The curve is hidden behind a number there: what was followed is its '1'
            row, column = int(round(y)), int(round(x))
            if steep:
                _paint_over(out, slice(row, row + 1), slice(column - reach, column + reach + 1), True)
            else:
                _paint_over(out, slice(row - reach, row + reach + 1), slice(column, column + 1), False)
        # Each head, from its tip to its base: a number may stand right beside the one that points down.
        for x, tip, step in [(tip_x, tip_y - 1, 1)] + ([(down[-1][0], int(down[-1][1] + 0.6 * spacing), -1)] if released else []):
            for index in range(neck - tip_y + 1):
                row, wide = tip + step * index, 1 + 0.28 * spacing * index / (neck - tip_y)
                if step < 0 and row > min((line for line in staff.lines if line > down[-1][1] + 0.3 * spacing), default=np.inf) - 0.4 * spacing:
                    continue  # Already in the number it points at
                _paint_over(out, slice(row, row + 1), slice(int(round(x - wide)), int(round(x + wide)) + 1), True)
        string = 1 + int(np.argmin([abs(path[-1][1] - line) for line in staff.lines])) if path and not path[-1][2] else 0
        found.append((tip_x, amount, path[-1][0] if path else tip_x - 0.5 * spacing, string))
    return out, found


def hooked_bends(image: np.ndarray, staff: TabStaff, bank: Bank) -> list[tuple[float, float]]:
    """Read bend arrows that start beside a fret number (`bend_hooks`): `(tip_x, semitones)`, with the amount in whole tones ("1/2", "1") above the tip; 0 when none is printed."""
    spacing = staff.spacing
    top = max(0, int(staff.top - 4.0 * spacing))
    found = []
    for hook in bend_hooks(image[top : int(staff.bottom + spacing)], [line - top for line in staff.lines], spacing):
        tip = hook.y0 + top
        x0, y0 = max(0, int(hook.x - spacing)), max(0, int(tip - spacing))
        ink = (image[y0:tip, x0 : int(hook.x + spacing) + 1] < 145).astype(np.uint8)
        stats = cv2.connectedComponentsWithStats(ink, connectivity=8)[2][1:].tolist()
        digits = [(classify(_fit_glyph(ink[y : y + h, x : x + w] > 0), bank)[0] or "") for x, y, w, h, _area in sorted(stats) if 0.3 * spacing <= h <= 0.8 * spacing]
        digits = [digit for digit in digits if digit.isdigit() and digit != "0"]
        found.append((hook.x, 2.0 * int(digits[0]) / (int(digits[-1]) if len(digits) > 1 else 1) if digits else 0.0))
    return found


def _period(box: tuple[int, ...], right: float, bottom: float, spacing: float) -> bool:
    """True if `box` is a period immediately after a letter (right edge `right`, baseline `bottom`): small, baseline-aligned, hugging `right` (may slightly overlap)."""
    x, y, w, h = box[:4]
    return max(w, h) <= 0.4 * spacing and abs(y + h - bottom) <= 0.15 * spacing + 1 and -0.2 * spacing <= x - right <= 0.5 * spacing


def _runs(row: np.ndarray) -> int:
    return int(np.count_nonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))) == 1))

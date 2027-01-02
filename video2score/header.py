"""System-opening clef and key signature (or the three letters of a TAB clef): extracted from measure 1 and prepended to every row during layout.

Measures that originally opened a system in the video already contain this header; detecting and trimming it prevents duplicate headers in a row.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from video2score.clean import CleanMeasure
from video2score.tidy import geometry


@dataclass
class Header:
    """System-header crop (black-on-white at its source measure's staff spacing) and its staff-top reference."""

    image: np.ndarray
    spacing: float
    staff_top: float


def extract_header(measures: list[CleanMeasure]) -> Header | None:
    """Find the first measure among the opening 3 that carries a clef and extract the clef + key signature (stopping before the time signature)."""
    for measure in measures[:3]:
        end = _header_end(measure)
        if end is not None:
            image = measure.image[:, measure.left_bar : end].copy()
            # Keep only within +-1.5 staff spaces of each staff group, excluding measure numbers and tempo markings above.
            geo = geometry(measure.staff_top, measure.lines, measure.layout, measure.kind, measure.spacing, measure.left_bar, measure.right_bar)
            keep = np.zeros(image.shape[0], bool)
            for ys, _is_tab in geo.groups:
                keep[max(0, int(ys[0] - 1.5 * measure.spacing)) : int(ys[-1] + 1.5 * measure.spacing) + 1] = True
            image[~keep] = 255
            return Header(image=image, spacing=measure.spacing, staff_top=measure.staff_top)
    return None


def content_start(measure: CleanMeasure, header: Header) -> int | None:
    """If the left end of this measure matches `header` (an original system-start measure), return the column where measure content begins after trimming it."""
    if abs(measure.spacing - header.spacing) > 0.08 * header.spacing:
        return None
    width = header.image.shape[1]
    top = int(round(header.staff_top))
    height = header.image.shape[0]
    offset = int(round(measure.staff_top)) - top
    template = _symbols(header.image, header.spacing)
    if template.sum() < 20:
        return None
    left = max(0, measure.left_bar - 3)
    ink = (measure.image[:, left : measure.left_bar + 3 + width] < 128).astype(np.uint8)
    # Horizontal line removal depends only on x-shift and vertical bar removal only on y-shift: run 7 horizontal + 5 vertical passes instead of 35 pairs.
    unlined = {}
    for shift in range(-3, 4):
        x0 = measure.left_bar + shift
        if x0 >= 0 and x0 + width <= measure.image.shape[1]:
            patch = ink[:, x0 - left : x0 - left + width]
            unlined[x0 - left] = cv2.subtract(patch, _long_lines(patch, header.spacing))
    # Staff spacing and vertical position can differ by 1-2 px after rounding across systems, and crop heights may vary slightly: search +-2 px vertically, treating out-of-bounds rows as white.
    # Page layouts vary the gap between staff and TAB from system to system: the clef and key on the staff alone settle it too, if they agree more closely.
    staff_end = min(height, top + int(round(5.5 * header.spacing)))
    for down in range(-2, 3):
        y0 = offset + down
        rows = slice(max(0, -y0), min(height, measure.image.shape[0] - y0))
        whole = rows.stop - rows.start >= height - 4
        if not whole and rows.stop < staff_end:
            continue
        window = slice(y0 + rows.start, y0 + rows.stop)
        bars = _long_bars(ink[window], header.spacing)
        for x0, patch in unlined.items():
            patch = cv2.subtract(patch[window], bars[:, x0 : x0 + width]).astype(np.float32)
            overlap = patch * template[rows]
            if whole and 2 * float(overlap.sum()) / float(patch.sum() + template.sum() + 1e-6) >= 0.6:
                return measure.left_bar + width
            upper = slice(0, staff_end - rows.start)
            clef = float(patch[upper].sum() + template[rows][upper].sum())
            if clef >= 40 and 2 * float(overlap[upper].sum()) / clef >= 0.75:
                return measure.left_bar + width
    return None


def key_fifths(measures: list[CleanMeasure]) -> int | None:
    """Key signature in fifths (positive for sharps, negative for flats), counted from the accidentals following the clef in the first few measures.

    The clef is the first column-projected segment (as in _header_end); between the clef and header end, keep only tall thin vertical strokes (staff lines are horizontal and ignored):
    sharps have closely paired verticals (< 0.6 staff spaces apart), flats have a single vertical. Returns None for TAB-only scores.
    """
    for measure in measures[:3]:
        end = _header_end(measure)
        if end is None:
            continue
        geo = geometry(measure.staff_top, measure.lines, measure.layout, measure.kind, measure.spacing, measure.left_bar, measure.right_bar)
        ys, is_tab = geo.groups[0]
        if is_tab:
            return None
        spacing = measure.spacing
        y0 = max(0, int(ys[0] - 1.5 * spacing))
        y1 = int(ys[-1] + 1.5 * spacing) + 1
        ink = (measure.image[y0:y1] < 128).astype(np.uint8)
        lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(5, int(round(1.5 * spacing)))), np.uint8))
        symbols = cv2.subtract(ink, lines)
        start = measure.left_bar + max(2, int(round(0.25 * spacing)))
        segments = _past_bar(_segments(symbols[:, start:end].sum(axis=0) > 0, max(1, int(round(0.3 * spacing)))), symbols[:, start:end], ys, spacing)
        if not segments:
            return 0
        clef_end = start + segments[0][1]
        # Vertical accidental strokes are 1-2 px wide and can soften under anti-aliasing; use a lighter threshold.
        faint = (measure.image[y0:y1, clef_end:end] < 200).astype(np.uint8)
        strokes = cv2.morphologyEx(faint, cv2.MORPH_OPEN, np.ones((max(5, int(round(1.2 * spacing))), 1), np.uint8))
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(strokes, connectivity=8)
        xs = sorted(float(stats[index, cv2.CC_STAT_LEFT]) for index in range(1, count))
        if not xs:
            return 0
        gaps = [b - a for a, b in zip(xs, xs[1:])]
        paired = sum(1 for gap in gaps if gap < 0.6 * spacing)
        # Sharps: vertical strokes appear in tight pairs.
        if paired and paired * 2 >= len(xs) - 1:
            return (len(xs) + 1) // 2
        return -len(xs)
    return None


def erase_label_after_header(measure: CleanMeasure, start: int) -> None:
    """Erase measure numbers on system-start measures printed after the clef/key/time signature (outside tidy's barline-adjacent window):
    within [-1, +4.5] staff spaces of header end and 3 staff spaces above the staff, erase digit-sized blobs (tempo note icons have stems and are taller)."""
    spacing = measure.spacing
    image = measure.image
    y0 = max(0, int(measure.staff_top - 3.0 * spacing))
    y1 = int(measure.staff_top - 0.2 * spacing)
    x0 = max(0, int(start - 1.0 * spacing))
    x1 = min(image.shape[1], int(start + 4.5 * spacing))
    if y1 <= y0 or x1 <= x0:
        return
    ink = (image[:y1] < 128).astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    for index in range(1, count):
        x, y, w, h, _area = (int(value) for value in stats[index])
        if y < y0 or x < x0 or x + w > x1 or h > 1.1 * spacing or h < 0.4 * spacing or w > 0.9 * spacing:
            continue
        image[:y1][labels == index] = 255


def _symbols(image: np.ndarray, spacing: float) -> np.ndarray:
    """Strip staff lines (long horizontals) and barlines (long verticals) so only clef/key symbols remain for template comparison."""
    ink = (image < 128).astype(np.uint8)
    return cv2.subtract(cv2.subtract(ink, _long_lines(ink, spacing)), _long_bars(ink, spacing)).astype(np.float32)


def _long_lines(ink: np.ndarray, spacing: float) -> np.ndarray:
    return cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(5, int(round(1.5 * spacing)))), np.uint8))


def _long_bars(ink: np.ndarray, spacing: float) -> np.ndarray:
    return cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((int(round(3.5 * spacing)), 1), np.uint8))


def _header_end(measure: CleanMeasure) -> int | None:
    """Return the right column of clef + key signature inside the measure image, segmenting symbols along columns of the first staff group (standard or TAB-only).

    The first tall segment near the left barline is the clef; tightly following narrow segments are the key signature; stop at a time signature or a gap > 1.2 staff spaces.
    Note: `measures` has a parallel column-based header finder for per-frame slicing — keep rules in sync when updating either.
    """
    geo = geometry(measure.staff_top, measure.lines, measure.layout, measure.kind, measure.spacing, measure.left_bar, measure.right_bar)
    spacing = measure.spacing
    ys, is_tab = geo.groups[0]
    y0 = max(0, int(ys[0] - 1.0 * spacing))
    y1 = min(measure.image.shape[0], int(ys[-1] + 1.0 * spacing) + 1)
    ink = (measure.image[y0:y1] < 128).astype(np.uint8)
    # Remove horizontal staff lines and margin near the barline to isolate symbols.
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(5, int(round(1.5 * spacing)))), np.uint8))
    symbols = cv2.subtract(ink, lines)
    start = measure.left_bar + max(2, int(round(0.25 * spacing)))
    columns = symbols[:, start : measure.right_bar].sum(axis=0) > 0
    segments = _past_bar(_segments(columns, max(1, int(round(0.3 * spacing)))), symbols[:, start : measure.right_bar], ys, spacing)
    if not segments:
        return None
    first = segments[0]
    heights = [_height(symbols[:, start + a : start + b]) for a, b in segments]
    # Clef: within 1.5 staff spaces of the left barline and taller than 2 staff spaces (stacked T-A-B letters meet this too).
    if first[0] > 1.5 * spacing or heights[0] < 2.0 * spacing:
        return None
    end = first[1]
    if is_tab:
        # Stacked TAB clef letters often sit right next to a time signature and merge into one segment; split where bold time-signature columns begin.
        size = max(2, int(round(0.2 * spacing)))
        bold_columns = cv2.erode(symbols, np.ones((size, size), np.uint8))[:, start + first[0] : start + first[1]].any(axis=0)
        columns_hit = np.flatnonzero(bold_columns)
        lo = int(round(0.3 * spacing))
        # Guard against empty counts[lo:hi] when the first segment is narrower than `lo`.
        if columns_hit.size and first[1] - first[0] > lo:
            # Split at the sparsest column between TAB letters and time signature (thin left strokes of digits don't survive erosion).
            counts = symbols[:, start + first[0] : start + first[1]].sum(axis=0)
            hi = max(lo + 1, int(columns_hit[0]))
            end = first[0] + lo + int(np.argmin(counts[lo:hi]))
        return start + end + max(2, int(round(0.2 * spacing)))
    for (a, b), height in zip(segments[1:], heights[1:]):
        if a - end > 1.2 * spacing or b - a > 8.0 * spacing:
            break
        # Time signatures are bold digits (surviving erosion well) spanning the full staff height (~4 staff spaces), whereas accidentals are thinner/shorter; stop at time signature.
        if _bold(symbols[:, start + a : start + b], spacing) > 0.3 and height >= 3.3 * spacing:
            break
        end = b
    tail = start + end + max(2, int(round(0.3 * spacing)))
    after = segments[1] if len(segments) > 1 else None
    meter_next = after is not None and _bold(symbols[:, start + after[0] : start + after[1]], spacing) > 0.3 and heights[1] >= 3.3 * spacing
    if end == first[1] and not is_tab and not meter_next:
        # When the gap between clef and key signature exceeds 1.2 staff spaces, re-detect using key_signature pitch-slot rules (try both bass and treble clefs).
        # Skip if a time signature follows immediately, lest its vertical strokes be mistaken for flats under the other clef.
        keys = [key_signature(measure.image, list(ys), spacing, measure.left_bar, measure.right_bar, bass) for bass in (True, False)]
        tail = max([tail] + [key[1] + max(2, int(round(0.3 * spacing))) for key in keys if key is not None])
    return tail


def _past_bar(segments: list[tuple[int, int]], symbols: np.ndarray, ys, spacing: float) -> list[tuple[int, int]]:
    """Skip leading barline remnants (e.g., second line of a double or final barline spanning the staff height) so they are not mistaken for a clef.
    Also discard trailing debris (staff-line stubs, tie tails) attached to the barline, while trimming only the barline columns if a tall symbol (e.g., accidental) follows."""
    span = float(ys[-1] - ys[0])
    segments = list(segments)
    while segments:
        a, b = segments[0]
        patch = symbols[:, a:b]
        if b - a < 0.5 * spacing and _height(patch) >= 0.9 * span:
            segments = segments[1:]
            continue
        cut = _bar_columns(patch, span, spacing)
        if not cut:
            break
        rest = patch[:, cut:]
        inked = np.flatnonzero(rest.any(axis=0))
        if not inked.size or _debris(rest, spacing):
            segments = segments[1:]
            continue
        segments[0] = (a + cut + int(inked[0]), b)
        break
    return segments


def _bar_columns(patch: np.ndarray, span: float, spacing: float) -> int:
    """Return how many leading columns belong to barlines (single or thin+thick pair): after bridging 2-3 px staff-line gaps vertically, runs span >= 0.9 of the staff height.
    Includes 1 column of anti-aliased fringe and gaps <= 0.6 staff spaces between paired lines; bars wider than 0.6 staff spaces are thick clef bodies, not barlines. Returns 0 if no leading barline."""
    if patch.shape[1] == 0:
        return 0
    closed = cv2.morphologyEx((patch > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8))
    solid = [_longest_run(column) >= 0.9 * span for column in closed.T]
    inked = patch.any(axis=0)
    widest = 0.6 * spacing + 2
    index = 1 if not solid[0] and len(solid) > 1 and solid[1] else 0
    cut = 0
    while index < len(solid) and solid[index]:
        run = index
        while index < len(solid) and solid[index]:
            index += 1
        if index - run > widest:
            return 0
        cut = index
        if index < len(solid) and inked[index] and not solid[index]:
            cut = index + 1  # Right-side anti-aliased fringe
            index += 1
        gap = index
        while index < len(solid) and not inked[index] and index - gap <= 0.6 * spacing:
            index += 1
    return cut


def _debris(patch: np.ndarray, spacing: float) -> bool:
    """Check whether only tiny debris remains (every component shorter than 1 staff space: staff-line stubs, tie tails; clefs and accidentals are taller)."""
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats((patch > 0).astype(np.uint8), connectivity=8)
    return all(stats[index][cv2.CC_STAT_HEIGHT] < 1.0 * spacing for index in range(1, count))


def _longest_run(column: np.ndarray) -> int:
    edges = np.diff(np.concatenate(([0], (column > 0).astype(np.int8), [0])))
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return int(lengths.max()) if lengths.size else 0


def _bold(patch: np.ndarray, spacing: float) -> float:
    """Fraction of ink surviving erosion by 0.2 staff spaces."""
    total = int(patch.sum())
    if total == 0:
        return 0.0
    size = max(2, int(round(0.2 * spacing)))
    return float(cv2.erode(patch, np.ones((size, size), np.uint8)).sum()) / total


def _segments(columns: np.ndarray, gap: int) -> list[tuple[int, int]]:
    segments: list[tuple[int, int]] = []
    for index in np.flatnonzero(columns):
        index = int(index)
        if segments and index - segments[-1][1] <= gap:
            segments[-1] = (segments[-1][0], index + 1)
        else:
            segments.append((index, index + 1))
    return segments


def _height(patch: np.ndarray) -> int:
    rows = np.flatnonzero(patch.any(axis=1))
    return int(rows[-1] - rows[0] + 1) if rows.size else 0


# Canonical vertical positions of key-signature sharps and flats (in staff spaces below line 1; half-integers are spaces), keyed by bass=True / treble=False.
_SHARP_STEPS = {True: (1.0, 2.5, 0.5, 2.0, 3.5, 1.5, 3.0), False: (0.0, 1.5, -0.5, 1.0, 2.5, 0.5, 2.0)}
_FLAT_STEPS = {True: (3.0, 1.5, 3.5, 2.0, 4.0, 2.5, 4.5), False: (2.0, 0.5, 2.5, 1.0, 3.0, 1.5, 3.5)}
# Margin (in staff spaces) retained above line 1 when masking out above-staff text (key_signature `bare` retry).
_BARE = 0.3


def key_signature(
    image: np.ndarray, lines: list[float], spacing: float, x0: int, x1: int, bass: bool = True, bare: bool = False
) -> tuple[int, int] | None:
    """Detect a key signature at the start of a measure (left barline at `x0`): returns (fifths, right_column) or None if absent/uncertain.

    Handles both system-opening key signatures (skipping the clef) and mid-system key changes printed directly after a barline (scrolling bands have no system headers).
    Matches only sequences of sharps or flats in standard key-signature order and vertical positions:
    - Sharp: two closely spaced vertical strokes (< 0.6 staff spaces apart) with aligned tops; vertical midpoint gives staff position (naturals have staggered strokes and are excluded).
    - Flat: single vertical stroke with bowl on its lower right; position is 0.8 staff spaces above the bottom tip.
    - Chain of naturals cancels the prior key signature and returns 0 fifths (not recognized if followed by a new key signature).
    - Requires >= 0.5 staff spaces of clear space after the last accidental (unlike in-bar accidentals hugging a notehead), ignoring 1-2 rows of residual staff line.
    Rejoins vertical strokes split by staff-line erasure; falls back to `_tall_flats` for bold handwritten flats, and to a `bare` retry (masking text above line 1 that may touch sharp tops, requiring >= 2 accidentals).
    """
    top = int(max(0, lines[0] - 2.0 * spacing))
    bottom = int(min(image.shape[0], lines[-1] + 2.0 * spacing))
    x1 = min(x1, image.shape[1])
    if x1 - x0 < 2 * spacing:
        return None
    faint = (image[top:bottom, x0:x1] < 200).astype(np.uint8)
    strokes = cv2.morphologyEx(faint, cv2.MORPH_OPEN, np.ones((max(5, int(round(1.2 * spacing))), 1), np.uint8))
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(strokes, connectivity=8)
    found = []
    start = 0.0
    for index in sorted(range(1, count), key=lambda item: stats[item, cv2.CC_STAT_LEFT]):
        x, y, w, h = (int(value) for value in stats[index, :4])
        if h > 3.4 * spacing or w > 0.35 * spacing:
            # Barline or clef: key signature starts after it.
            if x - start <= 2.5 * spacing or not found:
                start = max(start, float(x + w))
            continue
        found.append((x, (y + top - lines[0]) / spacing, (y + h + top - lines[0]) / spacing))
    # Rejoin a single vertical stroke split by staff-line erasure so sharp stroke pairs stay aligned;
    # handle either vertical half appearing first when x-sorted (a lower half shifted 1 px left sorts earlier).
    merged: list[tuple[int, float, float]] = []
    for item in found:
        prev = merged[-1] if merged else None
        if prev and abs(item[0] - prev[0]) <= 1 and -0.1 <= max(prev[1], item[1]) - min(prev[2], item[2]) <= 0.2:
            merged[-1] = (min(prev[0], item[0]), min(prev[1], item[1]), max(prev[2], item[2]))
        else:
            merged.append(item)
    found = merged
    clef = printed_clef = _clef_end(image, lines, spacing, x0, x1)
    ink_full = image[top:bottom, x0:x1] < 200
    if clef is not None and found and found[0][0] - start <= 1.5 * spacing:
        # Tightly packed accidentals or naturals right after a barline (or frame edge when the clef is cropped off) can merge into a wide tall blob resembling a clef.
        chain = _chain(found, spacing)
        accidentals = (_sharps(chain, spacing, bass), _flats(chain, ink_full=ink_full, top=top, lines=lines, spacing=spacing, bass=bass))
        if _naturals(chain, spacing, bass) is not None or any(item and item[0] >= 2 for item in accidentals):
            clef = None
    if clef is not None and clef - x0 > 5.0 * spacing:
        # No clef is that wide, even behind a system bracket: the accidentals stand so close to it that they merged with it. It ends where their strokes begin.
        for index, item in enumerate(found):
            if not 2.0 * spacing <= item[0] < clef - x0:
                continue
            chain = _chain(found[index:], spacing)
            if _sharps(chain, spacing, bass) or _flats(chain, ink_full=ink_full, top=top, lines=lines, spacing=spacing, bass=bass):
                clef = x0 + item[0]
                break
        else:
            return None
    if clef is not None:
        start = max(start, float(clef - x0))
        found = [item for item in found if item[0] >= start]
    symbols = (image[top:bottom, x0:x1] < 128).astype(np.uint8)
    symbols = cv2.subtract(symbols, cv2.morphologyEx(symbols, cv2.MORPH_OPEN, np.ones((1, max(5, int(round(1.5 * spacing)))), np.uint8)))
    ink = symbols[int(lines[0]) - top : int(lines[-1]) + 1 - top].copy()
    for line in lines:
        row = int(round(line)) - int(lines[0])
        ink[max(0, row - 1) : row + 2] = 0

    def clear_after(right: int) -> bool:
        # Dashed staff lines survive erasure, whereas an immediately following note also occupies many rows between the lines.
        window = ink[:, right + 2 : right + 2 + int(round(0.5 * spacing))]
        return window.size > 0 and window.any(axis=1).sum() <= 2

    # Allow a wider gap after a clef (up to 4 staff spaces over blank paper), but require tight proximity after a bare barline so notes are not mistaken for a key signature.
    limit = 1.5
    if clef is not None and found:
        limit = 4.0 if ink[:, int(start) : max(0, found[0][0] - int(round(0.5 * spacing)))].sum() <= 2 else 2.5
    chain = _chain(found, spacing) if found and found[0][0] - start <= limit * spacing else []
    sharps = _sharps(chain, spacing, bass, bare)
    if sharps:
        count_sharps, right = sharps
        # Bold strokes are up to a third of a staff space wide, and the crossbars reach past them.
        reach = right + 0.6 * spacing
        while not clear_after(right) and right < reach and ink[:, right : right + 1].sum() > 2:
            right += 1
        if clear_after(right):
            return count_sharps, x0 + right
    flats = _flats(chain, ink_full=ink_full, top=top, lines=lines, spacing=spacing, bass=bass)
    if flats:
        count_flats, right = flats
        # Some fonts have wide flat bowls (up to 1.2 staff spaces): advance `right` through inked bowl columns near the bottom tip (avoiding downward-stem noteheads higher up).
        last = chain[count_flats - 1]
        foot = int(lines[0] + last[2] * spacing) - top
        bowl = symbols[max(0, foot - int(1.3 * spacing)) : foot]
        while right < last[0] + 1.3 * spacing and right < bowl.shape[1] and bowl[:, right].sum() > 2:
            right += 1
        if clear_after(right):
            return -count_flats, x0 + right
    cancelled = _naturals(chain, spacing, bass)
    if cancelled is not None and clear_after(cancelled):
        return 0, x0 + cancelled
    if printed_clef is not None:
        tall = _tall_flats(sorted(tuple(int(value) for value in item[:4]) for item in stats[1:]), symbols, printed_clef - x0, lines[0] - top, spacing, bass)
        if tall and clear_after(tall[1]):
            return -tall[0], x0 + tall[1]
        if not bare:
            image = image.copy()
            image[: max(0, int(round(lines[0] - _BARE * spacing)))] = 255
            again = key_signature(image, lines, spacing, x0, x1, bass, bare=True)
            return again if again and abs(again[0]) >= 2 else None
    return None


def _tall_flats(strokes: list[tuple[int, int, int, int]], ink: np.ndarray, start: int, first: float, spacing: float, bass: bool) -> tuple[int, int] | None:
    """Detect bold handwritten-style tall flats: vertical stems ~3.5 staff spaces tall (normal flats ~2.5; taller is a barline) with large bowls whose right edge looks like a second stem.
    Measures pitch position from the bowl's vertical midpoint rather than stem tip; requires >= 2 flats so a single tall note stem is not misread.
    `strokes` are (x, y, w, h) verticals, `start` is clef right edge, `first` is top staff line row in `ink`. Returns (count, right_column)."""
    steps = _FLAT_STEPS[bass]
    count = right = 0
    last = start
    for x, y, w, h in strokes:
        if x < start or not 3.2 * spacing <= h <= 3.75 * spacing or w > 0.45 * spacing:
            continue
        if x - last > (1.4 if count else 2.5) * spacing or count >= len(steps):
            break
        # Bowl: continuous vertical ink to the right of the lower portion of the stem.
        low = y + h - int(round(2.4 * spacing))
        rows = np.flatnonzero(ink[max(0, low) : y + h, x + w + 1 : x + w + 1 + int(round(0.4 * spacing))].sum(axis=1) >= 2)
        if rows.size < 1.2 * spacing:
            break
        middle = (max(0, low) + (rows[0] + rows[-1]) / 2.0 - first) / spacing
        if abs(middle - steps[count]) > 0.35:
            break
        count, last, right = count + 1, x, x + w + int(round(0.8 * spacing))
    return (count, right) if count >= 2 else None


def _chain(found: list[tuple[int, float, float]], spacing: float) -> list[tuple[int, float, float]]:
    """Collect consecutive vertical strokes spaced <= 1.3 staff spaces apart starting from the first (loose flat fonts space stems ~1.2 staff spaces apart;
    any trailing note stems included here are filtered out by vertical-position checks in _sharps/_flats/_naturals)."""
    chain = [found[0]]
    for item in found[1:]:
        if item[0] - chain[-1][0] > 1.3 * spacing:
            break
        chain.append(item)
    return chain


def _sharps(chain: list[tuple[int, float, float]], spacing: float, bass: bool, bare: bool = False) -> tuple[int, int] | None:
    """Match a chain of sharps. Under `bare=True`, strokes extending above line 1 were clipped, so infer their top from the bottom tip and standard sharp height (~2.8 staff spaces)."""
    steps = _SHARP_STEPS[bass]
    count = 0
    right = 0
    for index in range(0, len(chain) - 1, 2):
        (xa, ta, ba), (xb, tb, bb) = chain[index], chain[index + 1]
        # The right stroke starts ~0.3 spaces higher in slanted fonts, more after rounding; only the other direction resembles a natural.
        if xb - xa > 0.6 * spacing or not -0.5 <= tb - ta <= 0.4 or count >= len(steps):
            break
        head, foot = min(ta, tb), max(ba, bb)
        if bare and head <= 0.1 - _BARE:
            head = foot - 2.8
        if abs((head + foot) / 2 - steps[count]) > 0.3:
            break
        count += 1
        right = xb + int(round(0.3 * spacing))
    return (count, right) if count else None


def _flats(chain: list[tuple[int, float, float]], ink_full: np.ndarray, top: int, lines: list[float], spacing: float, bass: bool) -> tuple[int, int] | None:
    steps = _FLAT_STEPS[bass]
    count = 0
    right = 0
    for x, stroke_top, stroke_bottom in chain:
        if count >= len(steps) or abs(stroke_bottom - 0.8 - steps[count]) > 0.3:
            break
        # Bowl: ink within 0.6 staff spaces to the right of the lower stem.
        y_bottom = int(lines[0] + stroke_bottom * spacing) - top
        bowl = ink_full[max(0, y_bottom - int(0.8 * spacing)) : y_bottom, x + 2 : x + 2 + int(round(0.6 * spacing))]
        if bowl.size == 0 or bowl.any(axis=0).sum() < 0.3 * spacing:
            break
        count += 1
        right = x + int(round(0.9 * spacing))  # Flat bowl can reach 0.85 staff spaces wide (soft edges when upscaled).
    return (count, right) if count else None


def _naturals(chain: list[tuple[int, float, float]], spacing: float, bass: bool) -> int | None:
    """Return the right column of a cancelling chain of naturals (in sharp or flat key order, resetting key to 0); left stem is ~0.5+ staff space higher than right stem.
    Requires >= 2 naturals so a single in-bar accidental is ignored."""
    for steps in (_SHARP_STEPS[bass], _FLAT_STEPS[bass]):
        count = right = 0
        rest = list(chain)
        while rest and count < len(steps):
            xa, ta, ba = rest.pop(0)
            # Tightly set naturals overlap: the left stroke of the next may come before the right stroke of this one.
            # The thin lower end of a right stroke may be lost, so judge the position by the two ends that meet the bars.
            mate = next(
                (
                    item for item in rest
                    if item[0] - xa <= 0.8 * spacing and 0.4 < item[1] - ta < 1.1 and -0.3 < item[2] - ba < 1.1 and abs((item[1] + ba) / 2 - steps[count]) <= 0.3
                ),
                None,
            )
            if mate is None:
                break
            rest.remove(mate)
            count += 1
            right = mate[0] + int(round(0.3 * spacing))
        if count >= 2:
            return right
    return None


def _clef_end(image: np.ndarray, lines: list[float], spacing: float, x0: int, x1: int) -> int | None:
    """Return the right column of a clef (including bass-clef dots) within 1.5 staff spaces after `x0`, or None if absent.

    Erasing staff lines splits a clef into pieces, so segment by columns (as in _header_end) and require the first segment to be wide and tall.
    When a thick system bracket or a double barline (>= 0.3 staff spaces of solid columns) precedes the clef, measure from the rightmost vertical bar.
    """
    top = int(max(0, lines[0] - 1.0 * spacing))
    bottom = int(min(image.shape[0], lines[-1] + 1.0 * spacing))
    ink = (image[top:bottom, x0 : min(x1, x0 + int(6 * spacing))] < 128).astype(np.uint8)
    # Require vertical bars extending below the staff (note stems do not span from line 1 past the bottom); measure before erasing staff lines breaks them.
    bars = np.flatnonzero(ink[int(lines[0]) - top :].mean(axis=0) >= 0.9)
    origin = 0
    if (bars < int(1.5 * spacing)).sum() >= 0.3 * spacing:
        for column in bars:
            if column - origin > 1.5 * spacing:
                break
            origin = int(column)
    ink = cv2.subtract(ink, cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(5, int(round(1.5 * spacing)))), np.uint8)))
    ink = cv2.subtract(ink, cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((int(round(3.5 * spacing)), 1), np.uint8)))
    segments = _segments(ink.sum(axis=0) > 0, max(1, int(round(0.3 * spacing))))
    # Discard 1-2 px vertical slivers left behind by imperfect barline erasure, and what is left of the bars up to `origin` and of their blurred flank.
    segments = [(a, b) for a, b in segments if b - a >= 0.3 * spacing and b > origin + max(2, 0.5 * spacing)]
    if not segments:
        return None
    a, b = segments[0]
    if a - origin > 1.5 * spacing or b - a < 1.5 * spacing or _height(ink[:, a:b]) < 2.5 * spacing:
        return None
    return x0 + b

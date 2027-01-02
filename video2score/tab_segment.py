"""Process horizontally grouped glyphs while reading TAB: split fused digit runs,
identify parentheses and dead-note X, distinguish slashes and arcs, and classify individual fret digits.

Called by `tab._read_group` and re-exported from `tab`.
"""

from __future__ import annotations

import cv2
import numpy as np
from video2score.numbers import corr_all
from video2score.ocr import fit_gray
from video2score.tab_glyph import MIN_MARGIN, MIN_SCORE, _Glyph, Bank, FretNote, _digit_scores, _longest_run, classify


def _looks_like_rest(glyph: _Glyph) -> bool:
    """Detect eighth/sixteenth rests drawn inside TAB by Guitar Pro: look like '7' but have a solid round head in the top-left.

    A bold '7' has a thick top bar that also fills the upper-left corner, but its topmost rows run
    continuously across the full width, whereas a rest's top rows only occupy the left half (the dot)
    or have a gap between the left dot and right diagonal tip, with the bar sitting below. Blank columns beyond
    the last ink are not a gap: the faint anti-aliased row above the bar of a '7' stops short of both ends,
    and it can break up for up to a fifth of the width, whereas the dot and the tip of a rest stand a third apart.
    """
    height, width = glyph.mask.shape
    corner = glyph.mask[: max(1, height // 3), : max(1, width // 2)]
    third = width // 3 + 1
    # The dot and the bar both start on the left: rows above them hold the end of an arc running into the glyph.
    first = int(glyph.mask[:, :third].any(axis=1).argmax())
    top = glyph.mask[first : first + max(1, round(0.15 * height))]
    filled = float(corner.mean())
    for row in top:
        if _longest_run(row) >= 0.75 * width:
            return False
        if filled >= 0.5 and row[:third].any() and row[-third:].any() and _longest_run(~np.trim_zeros(row)) >= 0.25 * width:
            return True
    return filled >= 0.55


def _mend(glyph: _Glyph, region: np.ndarray, typical: float) -> _Glyph | None:
    """Reconstruct a faint thin digit whose weakest strokes fell below the ink threshold (110) and fragmented.

    Re-threshold at 80: if this piece merges with nearby fragments into a single digit-sized component,
    return that whole component; return None if it was never broken or merges with unrelated ink.
    """
    x0, y0 = max(0, int(glyph.x0 - typical)), max(0, int(glyph.y0 - 0.5 * typical))
    area = region[y0 : int(glyph.y1 + 0.5 * typical), x0 : int(glyph.x1 + typical)]
    _count, labels, stats, _centroids = cv2.connectedComponentsWithStats((area >= 80).astype(np.uint8), connectivity=8)
    own = labels[glyph.y0 - y0 : glyph.y1 - y0, glyph.x0 - x0 : glyph.x1 - x0][glyph.mask]
    own = own[own > 0]
    if own.size == 0:
        return None
    index = int(np.bincount(own).argmax())
    x, y, width, height, _area = (int(value) for value in stats[index])
    # `typical` was measured including broken fragments and may skew slightly low; relax the upper bound. Grace-note digits are about 0.7 as tall.
    if not 0.6 * typical <= height <= 1.25 * typical or not 0.5 * height <= width <= 0.85 * height:
        return None
    mask = labels[y : y + height, x : x + width] == index
    if cv2.connectedComponents((mask & (area[y : y + height, x : x + width] >= 110)).astype(np.uint8), connectivity=8)[0] < 3:
        return None
    return _Glyph(x0 + x, y0 + y, x0 + x + width, y0 + y + height, mask, glyph.string)


def _in_symbol(glyph: _Glyph, region: np.ndarray, typical: float) -> bool:
    """Check whether a low-confidence '1' or '7' is a slice cut by a string line from a taller TAB symbol (rest, slide arc, leftover stem).

    After removing horizontal string lines (keeping intersections with vertical strokes), return True
    if the enclosing component is >=1.6 glyph heights tall (or >=1.2 when the piece itself is <0.8 heights)
    and not overly wide (wide flat blobs are tie arcs touching a digit).
    """
    x0, x1 = max(0, int(glyph.x0 - 3 * typical)), int(glyph.x1 + 3 * typical)
    solid = (region[:, x0:x1] >= 110).astype(np.uint8)
    flat = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((1, max(3, int(round(1.2 * typical)))), np.uint8))
    upright = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((max(4, int(round(0.3 * typical))), 1), np.uint8))
    _count, labels, stats, _centroids = cv2.connectedComponentsWithStats(solid & ~(flat & ~upright), connectivity=8)
    own = labels[glyph.y0 : glyph.y1, glyph.x0 - x0 : glyph.x1 - x0][glyph.mask]
    own = own[own > 0]
    if own.size == 0:
        return False
    _x, _y, width, height, _area = stats[np.bincount(own).argmax()]
    return bool(height >= (1.2 if glyph.height < 0.8 * typical else 1.6) * typical and width <= 1.3 * height)


def _segments(
    read: list[tuple[_Glyph, str | None, float, np.ndarray]],
) -> tuple[list[list[tuple[_Glyph, str | None, float, np.ndarray]]], list[tuple[str, float] | None], str | None]:
    """Partition classified glyphs into per-note segments at slashes and parentheses; returns `(segments, trailing_slides, leading_slide_in)`."""
    segments: list[list[tuple[_Glyph, str | None, float, np.ndarray]]] = [[]]
    slides: list[tuple[str, float] | None] = [None]
    leading: str | None = None
    for item in read:
        # Slide slashes, rests, and unreadable blobs split the group so an unreadable glyph does not invalidate neighbors.
        if item[1] in ("/", "\\", "rest", None):
            if item[1] in ("/", "\\"):
                if any(segments):
                    # Attach to the nearest preceding note (a ')' already opened a fresh empty segment).
                    last = max(index for index, segment in enumerate(segments) if segment)
                    slides[last] = (item[1], (item[0].x0 + item[0].x1) / 2.0)
                else:
                    # No preceding note: slide-in to the following note.
                    leading = item[1]
            segments.append([])
            slides.append(None)
            continue
        # Frets never start with '0' and never exceed 24, and a dead note is a single 'X': a '1' right after "(0", "(6" or "(X" must be ')'.
        if len(segments[-1]) == 2 and segments[-1][0][1] == "(" and segments[-1][1][1] in tuple("03456789xX") and item[1] == "1":
            item = (item[0], ")", item[2], item[3])
        # '(' starts a new note and ')' closes it (e.g. "(11)11" is two notes). Dead-note 'X' stands alone and never merges with digits.
        crossed = any((part[1] in ("x", "X") or item[1] in ("x", "X")) and part[1] != "(" for part in segments[-1]) and item[1] != ")"
        if item[1] == "(" and segments[-1] or crossed:
            segments.append([])
            slides.append(None)
        current = segments[-1]
        # Frets have at most two digits: the 3rd token after '(' must be ')' (often misread as '1').
        if current and current[0][1] == "(" and len(current) == 3 and item[1] != ")":
            item = (item[0], ")", item[2], item[3])
        current.append(item)
        if item[1] == ")":
            # Ends with ')' without a leading '(' and starts with '1': faint left parenthesis reduced to a vertical stroke.
            if len(current) >= 3 and current[0][1] == "1" and not any(part[1] == "(" for part in current):
                current[0] = (current[0][0], "(", current[0][2], current[0][3])
            segments.append([])
            slides.append(None)
    return segments, slides, leading


def _paren_side(glyph: _Glyph, typical: float, least: float = 0.1) -> str | None:
    """Determine parenthesis orientation from curvature: middle band shifted left of top/bottom mean -> "(", right -> ")".

    Uses curvature rather than offset from top so slanted straight strokes (italic '1') are rejected;
    returns None if deflection is under `least` glyph heights or any band is empty.
    """
    height = glyph.mask.shape[0]
    band = max(1, height // 5)
    centers = []
    for start in (0, (height - band) // 2, height - band):
        columns = np.nonzero(glyph.mask[start : start + band])[1]
        if columns.size == 0:
            return None
        centers.append(float(columns.mean()))
    bend = centers[1] - 0.5 * (centers[0] + centers[2])
    if abs(bend) < least * typical:
        return None
    return "(" if bend < 0 else ")"


def _below_arc(glyph: _Glyph, typical: float, upper: bool = False) -> _Glyph | None:
    """Slice the bottom single-digit-height strip from a tall blob (stripping an arc above) and tighten horizontally; `upper=True` keeps the top strip instead."""
    keep = int(round(1.05 * typical))
    if glyph.height <= keep:
        return None
    start = 0 if upper else glyph.height - keep
    part = glyph.mask[start : start + keep]
    # Keep only the largest connected component (the digit itself), dropping detached string stubs or arc tails.
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(part.astype(np.uint8), connectivity=8)
    if count < 2:
        return None
    part = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    columns = np.flatnonzero(part.any(axis=0))
    rows = np.flatnonzero(part.any(axis=1))
    if columns.size == 0 or rows.size == 0:
        return None
    part = part[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
    y0 = glyph.y0 + start + int(rows[0])
    x0 = glyph.x0 + int(columns[0])
    return _Glyph(x0, y0, x0 + part.shape[1], y0 + part.shape[0], part, glyph.string)


def _looks_like_x(glyph: _Glyph) -> bool:
    """Shape check for dead-note 'X' (two crossing diagonals): roughly square, both 16x16 diagonals mostly inked, with midpoints of all four edges mostly blank."""
    if not 0.55 <= glyph.width / max(1, glyph.height) <= 1.6 or glyph.height < 6:
        return False
    small = cv2.resize(glyph.mask.astype(np.uint8), (16, 16), interpolation=cv2.INTER_AREA) > 0
    grown = cv2.dilate(small.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    steps = range(2, 14)
    main = np.mean([grown[i, i] for i in steps])
    anti = np.mean([grown[i, 15 - i] for i in steps])
    edges = [small[0:3, 6:10], small[13:16, 6:10], small[6:10, 0:3], small[6:10, 13:16]]
    # One arm of a small thin X can stray a pixel off its diagonal when the other lies fully on its own and nothing else is drawn.
    clean = max(main, anti) == 1.0 and all(edge.mean() < 0.1 for edge in edges)
    return bool(min(main, anti) >= (0.7 if clean else 0.85) and all(edge.mean() < 0.25 for edge in edges))


def _x_beside(glyph: _Glyph, region: np.ndarray, bank: Bank, typical: float) -> tuple[_Glyph, str, float, np.ndarray] | None:
    """Separate an 'X' fused with a wavy line (pick scrape / vibrato) into a wider blob: require a one-glyph-wide slice on either end to match 'X' by both shape and template."""
    for part in (0.8, 0.9):
        width = int(round(part * typical))
        for crop in (_crop(glyph, 0, width), _crop(glyph, glyph.width - width, glyph.width)):
            if crop is None or crop.height < 0.85 * typical or not _looks_like_x(crop):
                continue
            label, score, canvas = _read_glyph(crop, region, bank)
            if label in ("x", "X") and score >= 0.7:
                return crop, "X", score, canvas
    return None


def _crop(glyph: _Glyph, x0: int, x1: int) -> _Glyph | None:
    """Crop columns `[x0, x1)` of `glyph` and tighten to the inked bounding box."""
    part = glyph.mask[:, x0:x1]
    rows = np.flatnonzero(part.any(axis=1))
    columns = np.flatnonzero(part.any(axis=0))
    if rows.size == 0 or columns.size == 0:
        return None
    part = part[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
    left, top = glyph.x0 + x0 + int(columns[0]), glyph.y0 + int(rows[0])
    return _Glyph(left, top, left + part.shape[1], top + part.shape[0], part, glyph.string)


def _split_slash(glyph: _Glyph, region: np.ndarray, bank: Bank, tall: float = 0.0) -> list[tuple[_Glyph, str | None, float, np.ndarray]] | None:
    """Split a blob vertically into a single-stroke slash and a readable digit (score >= 0.7), testing both left/right orders.

    `tall`: minimum height for the digit half (preventing a half-height slash piece from reading as '1')
    and raises the digit score floor to 0.85; also lets the slash half be a short thin string-erased stub
    (<0.5 * tall, excluding the tall left half of a '4').
    """
    best = None
    for cut in range(int(0.3 * glyph.width), int(0.7 * glyph.width) + 1):
        left, right = _crop(glyph, 0, cut), _crop(glyph, cut, glyph.width)
        if left is None or right is None:
            continue
        for slash_part, digit_part, slash_first in ((left, right, True), (right, left, False)):
            if digit_part.height < tall:
                continue
            stub = slash_part.height < 0.5 * tall and int(slash_part.mask.sum(axis=0).max()) <= 0.35 * tall
            direction = _slash_direction(slash_part) if stub or _single_stroke(slash_part) or tall and _thick_stroke(slash_part, tall) else None
            if direction is None:
                continue
            label, score, canvas = _read_glyph(digit_part, region, bank)
            if label is None or not label.isdigit() or score < (0.85 if tall else 0.7):
                continue
            if best is None or score > best[0]:
                # A tail whose ink sits overwhelmingly (>=80%) in the top or bottom quarter of the digit is an adjacent-string arc tail, not a slide slash.
                ys = np.nonzero(slash_part.mask)[0] + slash_part.y0
                edge_tail = bool(ys.size) and (
                    float(np.percentile(ys, 80)) <= digit_part.y0 + 0.25 * digit_part.height
                    or float(np.percentile(ys, 20)) >= digit_part.y1 - 0.25 * digit_part.height
                )
                digit_item = (digit_part, label, score, canvas)
                if edge_tail:
                    best = (score, [digit_item])
                else:
                    slash_item = (slash_part, direction, 0.0, np.zeros((20, 12), np.float32))
                    best = (score, [slash_item, digit_item] if slash_first else [digit_item, slash_item])
    return best[1] if best else None


def _split_pair(glyph: _Glyph, region: np.ndarray, bank: Bank, typical: float) -> list[tuple[_Glyph, str | None, float, np.ndarray]] | None:
    """Part two digits whose strokes touch, those of a fret number ("12") or a grace note's and the next one's ("68"): cut where both sides read best, as digits about full height (score >= 0.75)."""
    best = None
    for cut in range(int(0.35 * glyph.width), int(0.65 * glyph.width) + 1):
        halves = _crop(glyph, 0, cut), _crop(glyph, cut, glyph.width)
        if any(half is None or half.height < 0.85 * typical for half in halves):
            continue
        read = [(half, *_read_glyph(half, region, bank)) for half in halves]
        if not all((label or "").isdigit() for _half, label, _score, _canvas in read) or read[0][1] == "0":
            continue
        if read[0][1] == read[1][1] == "1" and glyph.mask[glyph.height // 2, cut - 1 : cut + 1].all():
            continue  # The bar of an 'H'; bold ones touch higher up
        score = min(read[0][2], read[1][2])
        if score >= (best[0] if best else 0.75):
            best = (score, read)
    return best[1] if best else None


def _cut_digit(glyph: _Glyph, region: np.ndarray, bank: Bank, typical: float) -> tuple[_Glyph, str, float, np.ndarray] | None:
    """Isolate a digit fused with fragmented slide-slash stubs (too broken by string lines to look like a single stroke).

    Sweeps plausible digit widths (0.5–0.8 glyph heights) across the blob, requiring a short thin stub on either or both sides
    (<0.5 glyph height) and a full-height digit scoring >=0.78 with >=0.05 margin, constrained by hole count
    (a 1 px mis-cut makes '6' look like '5'). Does not emit the slash here; `_between_slide` / `_exit_slide`
    detect the slash once the digit edge is clean.
    """
    from video2score.marks import _HOLES, _holes

    best = None
    for width in range(int(round(0.5 * typical)), min(int(round(0.8 * typical)), glyph.width - 1) + 1):
        for start in range(glyph.width - width + 1):
            digit = _crop(glyph, start, start + width)
            rests = [rest for rest in (_crop(glyph, 0, start), _crop(glyph, start + width, glyph.width)) if rest is not None]
            if digit is None or not rests or not 0.85 * typical <= digit.height <= 1.15 * typical:
                continue
            if any(rest.height > 0.5 * typical or int(rest.mask.sum(axis=0).max()) > 0.35 * typical for rest in rests):
                continue
            canvas = fit_gray(np.where(digit.mask, region[digit.y0 : digit.y1, digit.x0 : digit.x1], 0))
            allowed = _HOLES.get(_holes(digit.mask), "0123456789")
            scores: dict[str, float] = {}
            for (label, _template), score in zip(bank, corr_all(canvas, bank)):
                if label in allowed or not label.isdigit():
                    scores[label] = max(score, scores.get(label, -1.0))
            label = max(scores, key=lambda item: scores[item])
            second = max((score for other, score in scores.items() if other != label and other.isdigit()), default=-1.0)
            # '1' is so narrow that almost any slice matches it; skip here.
            if not label.isdigit() or label == "1" or scores[label] < 0.78 or scores[label] - second < 0.05:
                continue
            if best is None or scores[label] > best[2]:
                best = (digit, label, scores[label], canvas)
    return best


def _slash_prefix(glyph: _Glyph, typical: float) -> tuple[_Glyph, str, float, np.ndarray] | None:
    """Check if the left portion (cut between 30% and 70% width) is a complete single-stroke slash (>=0.6 glyph heights tall with a clear slant)."""
    for cut in range(int(0.7 * glyph.width), int(0.3 * glyph.width) - 1, -1):
        part = _crop(glyph, 0, cut)
        if part is None or part.height < 0.6 * typical or not _single_stroke(part):
            continue
        direction = _slash_direction(part)
        if direction is not None:
            return (part, direction, 0.0, np.zeros((20, 12), np.float32))
    return None


def _largest_part(glyph: _Glyph) -> _Glyph | None:
    """Return the largest connected ink component tightened to its bounds (when the glyph has multiple components)."""
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(glyph.mask.astype(np.uint8), connectivity=8)
    if count < 3:
        return None
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, _area = (int(value) for value in stats[index])
    part = labels[y : y + h, x : x + w] == index
    return _Glyph(glyph.x0 + x, glyph.y0 + y, glyph.x0 + x + w, glyph.y0 + y + h, part, glyph.string)


def _join_slash(group: list[_Glyph], typical: float) -> list[_Glyph]:
    """Rejoin upper and lower halves of a slash split by string-line erasure (each <0.7 glyph heights, same slant, abutting horizontally)."""
    out: list[_Glyph] = []
    for glyph in group:
        before = out[-1] if out else None
        if before is not None and max(before.height, glyph.height) < 0.7 * typical and -0.15 * typical <= glyph.x0 - before.x1 <= 0.15 * typical:
            slash = _slash_direction(glyph)
            top, bottom = min(before.y0, glyph.y0), max(before.y1, glyph.y1)
            rising = glyph.y1 < before.y1 and glyph.y0 < before.y0
            falling = glyph.y1 > before.y1 and glyph.y0 > before.y0
            if slash is not None and slash == _slash_direction(before) and (rising if slash == "/" else falling) and bottom - top <= 1.2 * typical:
                mask = np.zeros((bottom - top, glyph.x1 - before.x0), bool)
                for part in (before, glyph):
                    mask[part.y0 - top : part.y1 - top, part.x0 - before.x0 : part.x1 - before.x0] |= part.mask
                out[-1] = _Glyph(before.x0, top, glyph.x1, bottom, mask, glyph.string)
                continue
        out.append(glyph)
    return out


def _without_tails(glyph: _Glyph, typical: float) -> _Glyph | None:
    """Trim thin trailing tails (e.g. a between-note slide touching a digit) from either end by dropping columns <=0.35 glyph heights tall; returns None if unchanged."""
    rows = np.arange(glyph.height)[:, None]
    tall = np.where(glyph.mask, rows, -1).max(axis=0) - np.where(glyph.mask, rows, glyph.height).min(axis=0) + 1
    columns = np.flatnonzero(tall > 0.35 * typical)
    if columns.size == 0 or (columns[0] == 0 and columns[-1] == glyph.width - 1):
        return None
    return _crop(glyph, int(columns[0]), int(columns[-1]) + 1)


def _arc_side(glyph: _Glyph, digit: _Glyph) -> str:
    """Determine whether the stripped arc above `digit` extends predominantly to the right ("start") or left ("stop")."""
    top = glyph.mask[: digit.y0 - glyph.y0]
    ys, xs = np.nonzero(top)
    centre = (digit.x0 + digit.x1) / 2.0 - glyph.x0
    return "start" if xs.size and float(xs.mean()) > centre else "stop"


def _split_run(
    segment: list[tuple[_Glyph, str | None, float, np.ndarray]],
) -> list[list[tuple[_Glyph, str | None, float, np.ndarray]]]:
    """Split a tightly packed digit run (e.g. "10-10-10", "8-10-8") into individual fret numbers (<=2 digits each).

    Splits at widest center-to-center gaps first (edge gaps inside "12" look deceptively wide because '1'
    is narrow). A 2-digit pair that cannot form a valid fret (leading '0' or >24) is always two single-digit
    notes: neighbors when the centers are >=1 glyph height apart (e.g. "0-6"), otherwise a grace note and its
    main note printed without a gap ("35" -> grace 3 + 5; `_read_group` marks the grace).
    """
    if len(segment) < 2 or not all(label is not None and label.isdigit() for _g, label, _s, _c in segment):
        return [segment]
    if len(segment) == 2:
        return [segment[:1], segment[1:]] if _split_count([label for _g, label, _s, _c in segment]) == 1 else [segment]
    if len(segment) >= 4 and _split_count([label for _g, label, _s, _c in segment]) <= _MAX_SPLITS:
        even = _even_split(segment)
        if even is not None:
            return even
    gaps = [(b[0].x0 + b[0].x1) / 2.0 - (a[0].x0 + a[0].x1) / 2.0 for a, b in zip(segment, segment[1:])]
    cuts: set[int] = set()
    order = sorted(range(len(gaps)), key=lambda i: -gaps[i])
    if len(segment) == 3:
        # When both gaps in a 3-digit run are similar, prefer the split whose 2-digit piece is a valid fret (e.g. "911" -> 9 + 11, not 91 + 1).
        labels = [label for _g, label, _s, _c in segment]
        order.sort(key=lambda i: _split_count(labels[1:] if i == 0 else labels[:2]) == 1)
    for index in order:
        cuts.add(index)
        pieces = [[segment[0]]]
        for position, item in enumerate(segment[1:]):
            if position in cuts:
                pieces.append([])
            pieces[-1].append(item)
        if all(len(piece) <= 2 for piece in pieces):
            return pieces
    return [segment]


# Exhaustive split cap for `_even_split`: 12 digits give at most Fibonacci(13) = 233 splits; longer runs fall back to gap splitting to avoid blowup on long '1' runs.
_MAX_SPLITS = 233


def _split_count(labels: list[str]) -> int:
    """Count valid partitions of a digit string into 1-digit frets or 2-digit frets in 10..24."""
    counts = [1] + [0] * len(labels)
    for end in range(1, len(labels) + 1):
        counts[end] = counts[end - 1]
        if end >= 2 and labels[end - 2] != "0" and int(labels[end - 2] + labels[end - 1]) <= 24:
            counts[end] += counts[end - 2]
    return counts[-1]


def _even_split(segment: list) -> list[list] | None:
    """For 4+ digit runs, choose the valid fret partition with the most uniform inter-note spacing and compact 2-digit pairs.

    In dense 16th-note runs (e.g. "12-12-12-12"), the gap between notes can be smaller than the internal
    gap of "12", defeating gap-based splitting while preserving uniform note-to-note steps.
    """
    centres = [(item[0].x0 + item[0].x1) / 2.0 for item in segment]
    labels = [item[1] for item in segment]
    best: tuple[float, int, list[tuple[int, int]]] | None = None

    def walk(start: int, pieces: list[tuple[int, int]]) -> None:
        nonlocal best
        if start == len(segment):
            middles = [(centres[a] + centres[b - 1]) / 2.0 for a, b in pieces]
            steps = np.diff(middles)
            cost = float(np.std(steps) / max(1e-6, np.mean(steps)))
            # Two digits inside one fret must be noticeably closer together than consecutive notes.
            inner = [centres[b - 1] - centres[a] for a, b in pieces if b - a == 2]
            if inner:
                cost += 2.0 * max(0.0, max(inner) / max(1e-6, float(steps.min())) - 0.65)
            if best is None or (cost, len(pieces)) < (best[0], best[1]):
                best = (cost, len(pieces), list(pieces))
            return
        walk(start + 1, pieces + [(start, start + 1)])
        if start + 2 <= len(segment) and labels[start] != "0" and int(labels[start] + labels[start + 1]) <= 24:
            walk(start + 2, pieces + [(start, start + 2)])

    walk(0, [])
    if best is None:
        return None
    return [segment[a:b] for a, b in best[2]]


def _single_stroke(glyph: _Glyph) -> bool:
    """True if the glyph is a single thin stroke (sparse ink <=35%, <=15% of rows with >1 run); rejects faint '9' or '4' with loops/bars."""
    mask = glyph.mask
    if mask.size == 0 or float(mask.mean()) > 0.35:
        return False
    runs = [int(np.count_nonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))) == 1)) for row in mask]
    busy = sum(1 for count in runs if count > 1)
    return busy <= 0.15 * len(runs)


def _thick_stroke(glyph: _Glyph, tall: float) -> bool:
    """True if the glyph is a single thick diagonal stroke (a cropped heavy slide line with higher density):
    nearly every row has one run <0.5 * tall (shorter than horizontal bars of '2', '5', '7'), after
    filtering out <3 px wide specks (such as a ring rim stuck to a slash after a circled digit)."""
    mask = np.pad(glyph.mask.astype(np.uint8), ((0, 0), (2, 2)))  # Pad edges so horizontal opening filters border specks too.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, 3), np.uint8)).astype(np.int8)
    mask = mask[mask.any(axis=1)]
    if len(mask) < 0.7 * glyph.height:
        return False
    runs = (np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1) == 1).sum(axis=1)
    return bool(((runs > 1) | (mask.sum(axis=1) > 0.5 * tall)).mean() <= 0.15)


def _slash_direction(glyph: _Glyph) -> str | None:
    """Classify slant direction: upper half right of lower half -> "/" (up-slide), left -> "\\", else None."""
    if glyph.stray:
        return None
    # Even steep slashes are at least 0.4x as wide as tall; vertical '1' fails the shift check below.
    if glyph.width < 0.4 * glyph.height:
        return None
    # Slashes often carry a horizontal string-line crossing in the middle; mask full-width middle rows while keeping the top bar of '7'.
    full = glyph.mask.mean(axis=1) >= 0.8
    # An augmentation dot above-right of a digit (stemmed TAB) fused with a string stub below puts a full line at the bottom with a large empty gap above it; reject.
    # The string line's soft edge can leave a broken row right beside the full one; it belongs to the line.
    line = int(full.argmax())
    beside = np.convolve(full, (1, 1, 1))[1:-1] > 0
    if full.any() and glyph.mask[line:][~beside[line:]].sum() <= 2 and (~glyph.mask[:line].any(axis=1)).sum() > 0.25 * glyph.height:
        return None
    rows = np.arange(glyph.height)
    full &= (rows >= 0.25 * glyph.height) & (rows < 0.75 * glyph.height)
    mask = glyph.mask & ~full[:, None]
    ys, xs = np.nonzero(mask)
    middle = glyph.height / 2.0
    upper, lower = xs[ys < middle], xs[ys >= middle]
    if upper.size == 0 or lower.size == 0:
        return None
    shift = float(upper.mean() - lower.mean())
    if abs(shift) < max(1.0, 0.12 * glyph.width):
        return None
    return "/" if shift > 0 else "\\"


def _hole_shapes(mask: np.ndarray) -> list[tuple[float, float]]:
    """`(height, center y)` of every enclosed hole but pinholes, as fractions of the glyph height."""
    height = mask.shape[0]
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(np.pad(~mask, 1, constant_values=True).astype(np.uint8), connectivity=4)
    return [(stats[index, cv2.CC_STAT_HEIGHT] / height, centroids[index][1] / (height + 1)) for index in range(1, count) if index != labels[0, 0] and stats[index, cv2.CC_STAT_HEIGHT] > max(1, 0.1 * height)]


def _by_shape(mask: np.ndarray, scores: dict[str, float]) -> str | None:
    """Resolve close ties (<0.12 margin, or <0.2 below 0.8) of the best digit with the next best of those it is taken for, {0, 9}, {0, 6}, {5, 6}, or {6, 8}, by hole/opening geometry:
    '0' has a tall central hole (>=60% height), '9' an upper hole, '6' a lower hole and a blank upper-right, and an open '5' has a blank lower-left."""
    first = max(scores, key=lambda digit: scores[digit])
    second = max({"0": "69", "5": "6", "6": "058", "8": "6", "9": "0"}.get(first, first), key=lambda digit: scores.get(digit, 0.0))
    top, runner = scores[first], scores.get(second, 0.0)
    pair = {first, second}
    if first == second or top - runner >= (0.12 if top >= 0.8 else 0.2) or runner < MIN_SCORE:
        return None
    height, width = mask.shape
    holes = _hole_shapes(mask)
    if "0" in pair and len(holes) == 1:
        extent, middle = holes[0]
        if extent >= 0.6:
            return "0"
        return (pair - {"0"}).pop() if 0.2 <= extent <= 0.5 and (middle < 0.45 if "9" in pair else middle > 0.55) else None
    if pair == {"5", "6"} and not holes:
        rows = mask[int(0.45 * height) : int(0.75 * height)]
        blank = rows.any(axis=1) & ~rows[:, : max(1, int(0.4 * width))].any(axis=1)
        return "5" if blank.sum() >= 0.15 * height else None
    if pair == {"6", "8"} and len(holes) == 1 and holes[0][1] > 0.55:
        rows = mask[int(0.25 * height) : int(0.55 * height)]
        blank = rows.any(axis=1) & ~rows[:, int(0.6 * width) :].any(axis=1)
        return "6" if blank.any() else None
    return None


def _read_glyph(glyph: _Glyph, region: np.ndarray, bank: Bank) -> tuple[str | None, float, np.ndarray]:
    patch = np.where(glyph.mask, region[glyph.y0 : glyph.y1, glyph.x0 : glyph.x1], 0)
    canvas = fit_gray(patch)
    label, score, margin = classify(canvas, bank, narrow=_narrow(glyph))
    if label in ("/", "\\") and glyph.width < 0.4 * glyph.height and _paren_side(glyph, glyph.height, least=0.05) is not None:
        # Narrow curved strokes (<0.4x height with C-shaped bend) are parted parentheses, not straight slide slashes.
        label, score, margin = classify(canvas, tuple(item for item in bank if item[0] not in ("/", "\\")), narrow=_narrow(glyph))
    if glyph.stray and label in ("/", "\\"):
        return None, score, canvas
    if score < 0.9 and (label in ("0", "5", "6", "8", "9", "B") or label is None) and not _narrow(glyph):
        scores = _digit_scores(canvas, bank)
        shaped = _by_shape(glyph.mask, scores)
        if shaped == "6" and (label != "6" or margin < MIN_MARGIN) and max("0589", key=lambda digit: scores.get(digit, 0.0)) == "8":
            # Only its opening tells it from an 8, the templates do not: not sure, since print so small still gains from enlarging (`survey` counts from 0.8 on).
            return shaped, min(scores[shaped], 0.79), canvas
        if shaped is not None:
            return shaped, scores[shaped], canvas
    if label is None or score < 0.8 or margin < MIN_MARGIN:
        # 1–2 px edge specks (string or background residue) widen the box by a column, shifting strokes after scaling and hurting correlation;
        # retry after trimming sparse side columns and accept if score improves.
        trimmed = _trim_sparse_edges(glyph)
        if trimmed is not None:
            patch2 = np.where(trimmed.mask, region[trimmed.y0 : trimmed.y1, trimmed.x0 : trimmed.x1], 0)
            canvas2 = fit_gray(patch2)
            label2, score2, margin2 = classify(canvas2, bank, narrow=_narrow(trimmed))
            if label2 in ("/", "\\") and trimmed.width < 0.4 * trimmed.height and _paren_side(trimmed, trimmed.height, least=0.05) is not None:
                label2 = None
            if label2 is not None and score2 >= MIN_SCORE and margin2 >= MIN_MARGIN and score2 > score:
                return label2, score2, canvas2
    if label is None or score < MIN_SCORE or margin < MIN_MARGIN:
        # Still unrecognized: an arc tail touching top/bottom adds a spare row and shifts the glyph; trim sparse top/bottom rows and accept only high-confidence digits.
        rows = np.flatnonzero(glyph.mask.sum(axis=1) > max(1, int(0.08 * glyph.height)))
        if rows.size and rows[-1] - rows[0] + 1 < glyph.height:
            y0, y1 = int(rows[0]), int(rows[-1]) + 1
            part = _Glyph(glyph.x0, glyph.y0 + y0, glyph.x1, glyph.y0 + y1, glyph.mask[y0:y1], glyph.string)
            canvas3 = fit_gray(np.where(part.mask, region[part.y0 : part.y1, part.x0 : part.x1], 0))
            label3, score3, margin3 = classify(canvas3, bank, narrow=_narrow(part))
            if label3 is not None and label3.isdigit() and score3 >= 0.85 and margin3 >= MIN_MARGIN:
                return label3, score3, canvas3
        soft = _soft_edged(glyph, region)
        canvas4 = fit_gray(np.where(soft.mask, region[soft.y0 : soft.y1, soft.x0 : soft.x1], 0))
        if _looks_like_x(soft):
            return "X", 0.6, canvas4
        label4, score4, margin4 = classify(canvas4, bank)
        # '1' and '7' are left out: a slash or stem comes close to them.
        if score4 >= 0.8 and margin4 >= 0.1 and label4 in tuple("02345689"):
            return label4, score4, canvas4
        return None, score, canvas
    return label, score, canvas


def _soft_edged(glyph: _Glyph, region: np.ndarray) -> _Glyph:
    """The glyph with the faint rims of its strokes: thin soft print loses whole columns and the tips of an 'X' to the ink threshold, and looks as narrow as a '1'."""
    y0, x0 = max(0, glyph.y0 - 1), max(0, glyph.x0 - 1)
    faint = (region[y0 : glyph.y1 + 1, x0 : glyph.x1 + 1] >= 55).astype(np.uint8)
    _count, parts = cv2.connectedComponents(faint, connectivity=8)
    held = np.unique(parts[glyph.y0 - y0 : glyph.y1 - y0, glyph.x0 - x0 : glyph.x1 - x0][glyph.mask.astype(bool)])
    mask = np.isin(parts, held[held > 0])
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    top, left = int(rows[0]), int(columns[0])
    bottom, right = int(rows[-1]) + 1, int(columns[-1]) + 1
    return _Glyph(x0 + left, y0 + top, x0 + right, y0 + bottom, mask[top:bottom, left:right], glyph.string)


def _trim_sparse_edges(glyph: _Glyph) -> _Glyph | None:
    """Trim left/right columns with <=1–2 ink pixels; returns None if nothing was trimmed."""
    counts = glyph.mask.sum(axis=0)
    left, right = 0, glyph.mask.shape[1]
    limit = max(1, int(0.08 * glyph.height))
    while right - left > 2 and counts[left] <= limit:
        left += 1
    while right - left > 2 and counts[right - 1] <= limit:
        right -= 1
    if left == 0 and right == glyph.mask.shape[1]:
        return None
    return _crop(glyph, left, right)


def _segment_note(
    segment: list[tuple[_Glyph, str | None, float, np.ndarray]],
    string: int,
) -> FretNote | None:
    paren = False
    while segment and segment[0][1] == "(":
        segment = segment[1:]
        paren = True
    while segment and segment[-1][1] == ")":
        segment = segment[:-1]
        paren = True
    if len(segment) == 1 and segment[0][1] in ("x", "X"):
        glyph, _label, score, canvas = segment[0]
        return FretNote(string + 1, 0, (glyph.x0 + glyph.x1) / 2.0, glyph.x0, glyph.x1, score, paren, dead=True, canvases=[canvas])
    if not 1 <= len(segment) <= 2 or not all(label is not None and label.isdigit() for _g, label, _s, _c in segment):
        return None
    fret = int("".join(str(label) for _g, label, _s, _c in segment))
    if fret > 30:
        return None
    left, right = segment[0][0].x0, segment[-1][0].x1
    return FretNote(
        string=string + 1,
        fret=fret,
        x=(left + right) / 2.0,
        left=left,
        right=right,
        score=min(score for _g, _l, score, _c in segment),
        paren=paren,
        canvases=[canvas for _g, _l, _s, canvas in segment],
    )


def _narrow(glyph: _Glyph) -> bool | None:
    """Aspect-ratio gate for '1': width < 0.5*height must be '1', >= 0.6*height cannot be '1'; middle range is unrestricted (bold serif '1' reaches 0.55, narrowest other digits start at 0.56)."""
    if glyph.width < 0.5 * glyph.height:
        return True
    return False if glyph.width >= 0.6 * glyph.height and not _footed(glyph) else None


def _footed(glyph: _Glyph) -> bool:
    """True for a straight thin stem on a wide foot: a '1' drawn with a serif is as wide as the other digits."""
    height = glyph.mask.shape[0]
    stem = np.flatnonzero(glyph.mask[int(0.4 * height) : int(0.8 * height)].any(axis=0))
    foot = np.flatnonzero(glyph.mask[int(0.85 * height) :].any(axis=0))
    return bool(stem.size and foot.size) and np.ptp(stem) + 1 <= 0.35 * height and foot[0] < stem[0] and foot[-1] > stem[-1] and np.ptp(foot) + 1 >= 0.5 * height


def _top_bar(glyph: _Glyph) -> bool:
    """True if the top quarter contains a horizontal bar spanning >=50% of glyph width ('7' has one, slashes do not)."""
    rows = glyph.mask[: max(1, glyph.mask.shape[0] // 4)]
    return any(_longest_run(row) >= 0.5 * glyph.width for row in rows)

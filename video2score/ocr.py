"""Read measure numbers: segment a run of digits above the barline and match each digit against templates.

Three template sources: hand-extracted real-video templates in numbers.py, local font renderings of 0-9,
and video-specific adapted templates averaged from confident first-pass readings (adapt).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from video2score.measures import HEAD_LABEL_LEFT, LABEL_ABOVE, LABEL_LEFT, Measure
from video2score.numbers import _DIGIT_BANKS, _fit_glyph, _glyph_corr, corr_all

# Common score fonts on local systems; missing ones are skipped.
_FONT_DIRS = (
    Path("C:/Windows/Fonts"),
    Path("/usr/share/fonts"),
    Path("/Library/Fonts"),
    Path("/System/Library/Fonts"),
    Path("/System/Library/Fonts/Supplemental"),
)
_FONT_FILES = (
    "times.ttf", "timesbd.ttf", "georgia.ttf", "cambria.ttc", "arial.ttf", "arialbd.ttf",
    "segoeui.ttf", "calibri.ttf", "tahoma.ttf", "verdana.ttf",
    "DejaVuSerif.ttf", "DejaVuSans.ttf", "LiberationSerif-Regular.ttf", "LiberationSans-Regular.ttf",
)
# Minimum correlation score and margin over the runner-up required to accept a digit.
MIN_SCORE = 0.55
MIN_MARGIN = 0.04


@dataclass
class Reading:
    number: int
    score: float
    canvases: list[np.ndarray] = field(repr=False, default_factory=list)


Bank = tuple[tuple[int, np.ndarray], ...]


@lru_cache(maxsize=1)
def generic_bank() -> Bank:
    """Hand-extracted plus font-rendered templates: use frozen templates (resources/glyphs.npz), falling back to local fonts."""
    from video2score.glyphs import frozen_bank

    return frozen_bank("generic", numeric=True) or _generic_bank_from_fonts()


def _generic_bank_from_fonts() -> Bank:
    banks: list[tuple[int, np.ndarray]] = list(_DIGIT_BANKS)
    for path in _font_paths():
        banks.extend(_render_font(path))
    return tuple(banks)


def _font_paths() -> list[Path]:
    found: list[Path] = []
    for name in _FONT_FILES:
        for directory in _FONT_DIRS:
            if not directory.is_dir():
                continue
            direct = directory / name
            # Linux fonts live in nested subdirectories, so search recursively.
            hit = direct if direct.is_file() else next(directory.rglob(name), None)
            if hit is not None:
                found.append(hit)
                break
    return found


def _render_font(path: Path) -> list[tuple[int, np.ndarray]]:
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype(str(path), 64)
    except OSError:
        return []
    rendered: list[tuple[int, np.ndarray]] = []
    for digit in range(10):
        canvas = Image.new("L", (96, 96), 0)
        ImageDraw.Draw(canvas).text((16, 8), str(digit), fill=255, font=font)
        ink = np.array(canvas) > 127
        rows = np.flatnonzero(ink.any(axis=1))
        cols = np.flatnonzero(ink.any(axis=0))
        if rows.size == 0:
            continue
        rendered.append((digit, _fit_glyph(ink[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1])))
    return rendered


def stroke_mask(label: np.ndarray, valid: np.ndarray | None, spacing: float, refill: bool = False) -> np.ndarray:
    """Extract thin dark strokes relative to surroundings, adapting the threshold to local contrast (GP measure numbers are very light gray).

    refill: when pitch-black text or noteheads sit next to a light-gray number, a threshold anchored to the darkest ink breaks thin strokes (e.g., '0' splits into two bars read as '11').
    For strokes already partially above threshold, re-threshold each connected component against its own peak; faint background shadows below threshold everywhere remain excluded.
    """
    size = max(7, int(round(spacing * 0.6)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    strokes = cv2.subtract(label, cv2.morphologyEx(label, cv2.MORPH_OPEN, kernel))
    usable = strokes[valid] if valid is not None and valid.any() else strokes.ravel()
    peak = float(np.percentile(usable, 99.7)) if usable.size else 0.0
    least = max(28.0, peak * 0.42)
    mask = strokes >= least
    if refill:
        count, blocks = cv2.connectedComponents((strokes >= 28).astype(np.uint8), connectivity=8)
        darkest = np.zeros(count, np.float32)
        np.maximum.at(darkest, blocks.ravel(), strokes.ravel().astype(np.float32))
        darkest[0] = np.inf
        mask |= (darkest[blocks] >= least) & (strokes >= np.maximum(28.0, 0.42 * darkest[blocks]))
    if valid is not None:
        mask &= valid
    return mask


def read_label(
    label: np.ndarray | None,
    valid: np.ndarray | None,
    spacing: float,
    bank: Bank | None = None,
    bar_x: float | None = None,
) -> Reading | None:
    """Read a measure-number crop, returning None if unreadable or non-numeric. `bar_x` is the expected anchor column (default: barline).

    Re-reads with refilled light strokes (`stroke_mask(..., refill=True)`) to fix broken digits (e.g., '411' -> '40', '11' -> '115');
    keeps the original reading if refilling pulls in background shadow (unreadable, score < 0.65, or unchanged number).
    """
    if label is None:
        return None
    plain, filled = stroke_mask(label, valid, spacing), stroke_mask(label, valid, spacing, refill=True)
    reading = _read_strokes(label, plain, valid, spacing, bank, bar_x)
    if np.array_equal(plain, filled):
        return reading
    again = _read_strokes(label, filled, valid, spacing, bank, bar_x)
    if again is None or again.score < 0.65 or (reading is not None and again.number == reading.number):
        return reading
    return again


def _read_strokes(label: np.ndarray, mask: np.ndarray, valid: np.ndarray | None, spacing: float, bank: Bank | None, bar_x: float | None) -> Reading | None:
    bank = bank or generic_bank()
    seen_columns = np.flatnonzero(valid.any(axis=0)) if valid is not None else np.arange(label.shape[1])
    if seen_columns.size == 0:
        return None
    edges = (int(seen_columns[0]), int(seen_columns[-1]))
    found = _pick_blob(mask, spacing, bar_x=LABEL_LEFT * spacing if bar_x is None else bar_x, edges=edges)
    if found is None:
        return None
    blob, bx, by = found
    # Touching digits are split at the thinnest column near expected digit width; being off by 1-2 px can slice a '4' crossbar onto the previous digit and leave a '1'.
    # Try shifting split points by +-1..2 px and pick the reading with the highest minimum digit score.
    best: Reading | None = None
    tried: list[list[tuple[int, int, int, int]]] = []
    for shift in (0, -1, 1, -2, 2):
        boxes = _split_digits(blob, shift)
        if boxes in tried:
            continue
        tried.append(boxes)
        reading = _read_boxes(label, boxes, bx, by, bank)
        if reading is not None and (best is None or reading.score > best.score):
            best = reading
    return best


def _read_boxes(label: np.ndarray, boxes: list[tuple[int, int, int, int]], bx: int, by: int, bank: Bank) -> Reading | None:
    if not 1 <= len(boxes) <= 3:
        return None
    digits: list[int] = []
    scores: list[float] = []
    canvases: list[np.ndarray] = []
    for y0, y1, x0, x1 in boxes:
        # Segment using the binary stroke mask, but classify on grayscale: thin diagonals break when binarized yet remain intact in grayscale.
        canvas = fit_gray(label[by + y0 : by + y1, bx + x0 : bx + x1])
        digit, score, margin = classify(canvas, bank)
        if digit is None or score < MIN_SCORE or margin < MIN_MARGIN:
            return None
        digits.append(digit)
        scores.append(score)
        canvases.append(canvas)
    if digits[0] == 0:
        return None
    number = int("".join(str(digit) for digit in digits))
    return Reading(number=number, score=min(scores), canvases=canvases)


def fit_gray(patch: np.ndarray) -> np.ndarray:
    """Resize a grayscale glyph to 20x12 (fixed 18 px height, horizontally centered, normalized to peak=1), matching numbers._fit_glyph."""
    height, width = patch.shape
    values = patch.astype(np.float32)
    peak = float(values.max())
    if peak <= 0 or height < 1 or width < 1:
        return np.zeros((20, 12), np.float32)
    values /= peak
    resized_w = max(1, min(12, int(round(width * 18.0 / height))))
    small = cv2.resize(values, (resized_w, 18), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((20, 12), np.float32)
    left = (12 - resized_w) // 2
    canvas[1:19, left : left + resized_w] = small
    return canvas


def _pick_blob(
    mask: np.ndarray,
    spacing: float,
    bar_x: float,
    edges: tuple[int, int] | None = None,
) -> tuple[np.ndarray, int, int] | None:
    """Locate the whole measure number as one dilated blob matching single-line digit height and up to 3 digits wide.

    Picks the candidate closest to the barline and nearest the staff top, returning (stroke_mask, x, y).
    Sans-serif '1' is a single vertical stroke with wide side bearings in monospaced fonts and may not bridge via dilation ('12' leaving only '2'); re-attach level neighbors of matching height.
    """
    # Dilate horizontally by character spacing to bridge digits of one number; vertically just enough to mend broken strokes.
    reach = max(5, int(round(0.45 * spacing)) | 1)
    grown = cv2.dilate(mask.astype(np.uint8), np.ones((3, reach), np.uint8))
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(grown, connectivity=8)
    # Each entry: (cost, label_id, stroke_x0, stroke_x1, stroke_y0, stroke_y1).
    kept: list[tuple[float, int, int, int, int, int]] = []
    bottom = mask.shape[0]
    for index in range(1, count):
        x, y, width, height, _area = (int(value) for value in stats[index])
        # Dilation expands height by 2 px and width by reach - 1.
        if not 0.45 * spacing <= height - 2 <= 1.45 * spacing:
            continue
        if width - reach > 3.3 * spacing:
            continue
        strokes = mask[y : y + height, x : x + width] & (labels[y : y + height, x : x + width] == index)
        if int(strokes.sum()) < 8:
            continue
        # Numbers touching left/right crop or frame edges may be truncated (half a '2' misread as '1'); skip them.
        first, last = edges if edges is not None else (0, mask.shape[1] - 1)
        columns = np.flatnonzero(strokes.any(axis=0))
        if x + columns[0] <= first or x + columns[-1] >= last:
            continue
        # A thin vertical stroke reaching the bottom edge is a note stem poking above the staff, not a standalone '1' (only allowed if attached beside another digit).
        stem = columns[-1] - columns[0] + 1 <= 0.3 * spacing and strokes[bottom - y - 2 :].any()
        horizontal = 0.0 if x <= bar_x <= x + width else min(abs(x - bar_x), abs(x + width - bar_x))
        rows = np.flatnonzero(strokes.any(axis=1))
        kept.append((np.inf if stem else horizontal + 0.5 * (bottom - (y + height)), index, x + int(columns[0]), x + int(columns[-1]) + 1, y + int(rows[0]), y + int(rows[-1]) + 1))
    # Tempo digits ("♩ = 120") also appear above measure 1; exclude them from measure-number candidates.
    equals = _equals_signs(mask, spacing)
    kept = [item for item in kept if not any(item[4] <= middle <= item[5] and item[2] - 1.5 * spacing <= right < item[3] for right, middle in equals)]
    if not kept or min(kept)[0] == np.inf:
        # An accidental or stem close behind the number is bridged to it by the dilation: retry without strokes too tall to be digits.
        # A digit nearly touching such a stroke may be cut by it, so that number stays unread.
        _count, pieces, sizes, _centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        tall = [index for index in range(1, len(sizes)) if sizes[index, cv2.CC_STAT_HEIGHT] > 1.45 * spacing]
        found = _pick_blob(mask & ~np.isin(pieces, tall), spacing, bar_x, edges) if tall else None
        if found is None:
            return None
        columns = found[1] + np.flatnonzero(found[0].any(axis=0))
        near = 0.25 * spacing
        return None if any(sizes[i, 0] - near < columns[-1] + 1 and columns[0] < sizes[i, 0] + sizes[i, 2] + near for i in tall) else found

    def beside(a: tuple, b: tuple) -> bool:
        (_, _, x0, x1, y0, y1), (_, _, u0, u1, v0, v1) = a, b
        apart = max(u0 - x1, x0 - u1)
        level = max(abs(v0 - y0), abs(v1 - y1)) <= max(1.0, 0.1 * spacing)
        return level and 0 <= apart <= 0.65 * spacing and min(x1 - x0, u1 - u0) <= 0.3 * spacing

    whole = [min(kept)]
    for item in whole:
        whole += [other for other in kept if other not in whole and beside(item, other)]
    indexes = [item[1] for item in whole]
    x, y = (int(stats[indexes, at].min()) for at in (0, 1))
    x1, y1 = (int((stats[indexes, at] + stats[indexes, at + 2]).max()) for at in (0, 1))
    return mask[y:y1, x:x1] & np.isin(labels[y:y1, x:x1], indexes), x, y


def _equals_signs(mask: np.ndarray, spacing: float) -> list[tuple[int, float]]:
    """Find equals signs as (right_column, middle_row): two stacked short horizontal bars of equal width."""
    _count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    flat = [
        (int(x), int(y), int(w), int(h))
        for x, y, w, h, _area in stats[1:]
        if 0.4 * spacing <= w <= 1.6 * spacing and h <= 0.25 * spacing + 2 and w >= 2 * h
    ]
    near = max(1.0, 0.1 * spacing)
    return [
        (x + w, (y + v + k) / 2.0)
        for x, y, w, _h in flat
        for u, v, n, k in flat
        if abs(x - u) <= near and abs(w - n) <= near and 0.15 * spacing <= v - y <= 0.6 * spacing
    ]


def _split_digits(blob: np.ndarray, shift: int = 0) -> list[tuple[int, int, int, int]]:
    """Split digits at blank column gaps, subdividing touching runs at the thinnest column near expected digit width (shifted right by `shift` px).

    Returns tight bounding boxes (y0, y1, x0, x1) for each digit's strokes.
    """
    columns = blob.any(axis=0)
    pieces: list[tuple[int, int]] = []
    start: int | None = None
    for index, filled in enumerate(list(columns) + [False]):
        if filled and start is None:
            start = index
        elif not filled and start is not None:
            pieces.append((start, index))
            start = None
    filled_rows = np.flatnonzero(blob.any(axis=1))
    height = int(filled_rows[-1] - filled_rows[0]) + 1 if filled_rows.size else 1
    digit_width = max(3.0, 0.62 * height)
    split: list[tuple[int, int]] = []
    for left, right in pieces:
        if int(blob[:, left:right].sum()) < 4:
            continue
        parts = max(1, int(round((right - left) / digit_width)))
        if parts == 1 or (right - left) < 1.3 * digit_width:
            split.append((left, right))
            continue
        profile = blob[:, left:right].sum(axis=0)
        cuts = [left]
        for part in range(1, parts):
            centre = int(round((right - left) * part / parts))
            lo, hi = max(1, centre - 2), min(right - left - 1, centre + 3)
            cuts.append(left + min(right - left - 1, max(1, lo + int(np.argmin(profile[lo:hi])) + shift)))
        cuts.append(right)
        split.extend(zip(cuts, cuts[1:]))
    boxes: list[tuple[int, int, int, int]] = []
    for left, right in split:
        piece = blob[:, left:right]
        rows = np.flatnonzero(piece.any(axis=1))
        cols = np.flatnonzero(piece.any(axis=0))
        if rows.size == 0:
            continue
        # Discard tiny fragments (< half the digit height) as noise rather than digits.
        if rows[-1] - rows[0] + 1 < 0.5 * height:
            continue
        boxes.append((int(rows[0]), int(rows[-1]) + 1, left + int(cols[0]), left + int(cols[-1]) + 1))
    return boxes


def classify(canvas: np.ndarray, bank: Bank) -> tuple[int | None, float, float]:
    """Return (best_digit, best_correlation, margin_over_second).

    Page-view frames contain a dozen measures compared against 100+ templates each; use vectorized corr_all.
    """
    scores: dict[int, float] = {}
    for (digit, _template), score in zip(bank, corr_all(canvas, bank)):
        if score > scores.get(digit, -1.0):
            scores[digit] = score
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if not ranked:
        return None, 0.0, 0.0
    second = ranked[1][1] if len(ranked) > 1 else -1.0
    return ranked[0][0], ranked[0][1], ranked[0][1] - second


def above_label(measure: Measure) -> tuple[np.ndarray, int]:
    """Return the strip 1.5 staff spaces directly above the label box (slightly taller than max digit height) from the measure crop, plus its left column offset in label coordinates."""
    left, top = measure.origin
    x0, y0 = int(round(measure.left - LABEL_LEFT * measure.spacing)) - left, int(round(measure.top - LABEL_ABOVE * measure.spacing)) - top
    width = measure.label.shape[1] if measure.label is not None else 0
    rows = slice(max(0, measure.valid[0], y0 - int(round(1.5 * measure.spacing))), max(0, y0))
    return measure.darkness[rows, max(0, x0) : x0 + width], max(0, -x0)


def _whole_label(measure: Measure) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return the label crop, stitching back the strip above if a high-printed measure number touches the top edge and got clipped (restricted to the number's columns to avoid adjacent chord names).
    If the stitched height becomes too tall (rehearsal boxes or chord names), _pick_blob naturally rejects it."""
    label, valid, spacing = measure.label, measure.label_valid, measure.spacing
    if label is None or valid is None or not valid[0].any():
        return label, valid
    columns = np.flatnonzero(valid.any(axis=0))
    found = _pick_blob(stroke_mask(label, valid, spacing, refill=True), spacing, LABEL_LEFT * spacing, (int(columns[0]), int(columns[-1])))
    if found is None or found[2] > 0:
        return label, valid
    strokes, x, _y = found
    above, offset = above_label(measure)
    pad = int(round(0.3 * spacing))
    x0, x1 = max(offset, x - pad), min(offset + above.shape[1], x + strokes.shape[1] + pad)
    if not above.shape[0] or x1 <= x0:
        return label, valid
    taller = np.zeros((above.shape[0], label.shape[1]), np.uint8)
    shown = np.zeros(taller.shape, bool)
    taller[:, x0:x1] = above[:, x0 - offset : x1 - offset]
    shown[:, x0:x1] = True
    return np.vstack([taller, label]), np.vstack([shown, valid])


def read_measure(measure: Measure, bank: Bank | None = None) -> Reading | None:
    """Read a measure's number. System-opening measures print their number after the clef/key/time signature; fall back to `head_label` if the barline label yields nothing."""
    label, valid = _whole_label(measure)
    reading = read_label(label, valid, measure.spacing, bank)
    if reading is not None or measure.head_label is None:
        return reading
    return read_label(measure.head_label, measure.head_label_valid, measure.spacing, bank, bar_x=HEAD_LABEL_LEFT * measure.spacing)


@lru_cache(maxsize=1)
def _hash_template() -> np.ndarray:
    """Synthetic '#' template aligned like fit_gray: two slightly slanted verticals and two horizontals (consistent across fonts)."""
    canvas = np.zeros((180, 120), np.uint8)
    for x in (42, 86):
        cv2.line(canvas, (x + 12, 8), (x - 12, 172), 255, 13)
    for y in (62, 118):
        cv2.line(canvas, (6, y), (114, y), 255, 13)
    return cv2.resize(canvas, (12, 20), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def read_pinned(patch: np.ndarray, spacing: float) -> int | None:
    """Read a pinned measure indicator like "#29" above the system header in horizontal-scrolling notation software (showing the leftmost visible bar).
    Expects '#' followed by 1-3 digits of matching height; ignores separated text to the right (chord names), splits '#' if fused with the first digit (e.g., "#39"),
    and retries with capped ink intensity if adjacent pitch-black chord names raise the threshold enough to erase a light-gray number."""
    peak = int(patch.max(initial=0))
    readings = (_read_pinned(np.minimum(patch, int(cap * peak)).astype(np.uint8), spacing) for cap in (1.0, 0.75, 0.5))
    return next((number for number in readings if number is not None), None)


def _read_pinned(patch: np.ndarray, spacing: float) -> int | None:
    mask = stroke_mask(patch, None, spacing, refill=True)
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    boxes = sorted(tuple(int(value) for value in stats[index][:4]) for index in range(1, count) if spacing <= stats[index][3] <= 2.2 * spacing)
    if not boxes:
        return None

    def canvas(box: tuple[int, int, int, int]) -> np.ndarray:
        x, y, width, height = box
        return fit_gray(patch[y : y + height, x : x + width])

    def hashed(box: tuple[int, int, int, int]) -> bool:
        # A true '#' scores around 0.6, whereas digits and chord letters stay below 0.45 ('4' is closest).
        return _glyph_corr(canvas(box), _hash_template()) >= 0.5

    x, y, width, height = boxes[0]
    if width > 1.15 * height:
        cuts = [((x, y, at, height), (x + at, y, width - at, height)) for at in range(width // 3, width - width // 3)]
        cuts = [pair for pair in cuts if hashed(pair[0])]
        if not cuts:
            return None
        boxes[:1] = max(cuts, key=lambda pair: classify(canvas(pair[1]), generic_bank())[1])
    end = 1
    while end < len(boxes):
        (x0, y0, w0, h0), (x1, y1, w1, h1) = boxes[end - 1], boxes[end]
        # Monospaced sans-serif '1' has wider side bearings (e.g., between the two 1s in "#116").
        apart = 0.9 if min(w0 / h0, w1 / h1) <= 0.4 else 0.6
        if x1 - x0 - w0 > apart * spacing or abs(y1 - y0) > 0.3 * spacing or abs(h1 - h0) > 0.3 * spacing:
            break
        end += 1
    if not 2 <= end <= 4 or not hashed(boxes[0]):
        return None
    digits: list[int] = []
    for box in boxes[1:end]:
        digit, score, _margin = classify(canvas(box), generic_bank())
        if box[2] <= 0.4 * box[3]:
            # A sans-serif '1' is just a thin vertical bar that loses distinctiveness when scaled to template width; only '1' is this narrow.
            digit, score = 1, 1.0
        if digit is None or score < 0.65:
            return None
        digits.append(digit)
    return int("".join(str(digit) for digit in digits)) if digits[0] else None


def adapted_bank(samples: dict[int, list[np.ndarray]], minimum: int = 3) -> Bank:
    """Average confident digit glyphs from this video into per-digit adapted templates placed ahead of the generic bank."""
    own: list[tuple[int, np.ndarray]] = []
    for digit, canvases in samples.items():
        if len(canvases) >= minimum:
            own.append((digit, np.mean(np.stack(canvases), axis=0).astype(np.float32)))
    return tuple(own) + generic_bank()

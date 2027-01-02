"""Non-note score markings read from cleaned images (black ink on white): tuning letters left of TAB and tempo above measure 1.

- Tuning: in the opening prefix crop (`measures/prefix.png`), take the rightmost letter at each TAB line's y-coordinate (vertical text further left is the instrument name).
  Letters are matched against font-rendered templates, restricted to within 2 semitones of standard tuning (e.g., Drop D puts the lowest string at D1).
- Capo: "Capo. fret 2" / "Capo 2" above measure 1: the word is matched as a whole (its small letters touch), then the number behind it is read.
- Tempo: "♩ = 140" above measure 1: locate the equals sign (two stacked short horizontal bars) and read the digits to its right, skipping "c." / "ca." in "♩ = c. 100".
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from video2score.numbers import _HOLES, _fit_glyph, _glyph_corr, _holes
from video2score.tab import _font_paths, _hole_shapes, _render, tab_bank

_LETTERS = "CDEFGAB"
_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
# Minimum correlation margin required to choose a non-standard tuning letter over the standard one.
_SWITCH = 0.1


@lru_cache(maxsize=1)
def _letter_bank() -> tuple[tuple[str, np.ndarray], ...]:
    """Tuning-letter templates: use frozen templates (resources/glyphs.npz), falling back to local fonts."""
    from video2score.glyphs import frozen_bank

    return frozen_bank("letters") or _letter_bank_from_fonts()


def _letter_bank_from_fonts() -> tuple[tuple[str, np.ndarray], ...]:
    bank: list[tuple[str, np.ndarray]] = []
    for path in _font_paths():
        bank.extend(_render(path, _LETTERS))
    return tuple(bank)


def read_tuning(prefix: np.ndarray, tab_lines: list[float], standard: tuple[int, ...]) -> tuple[int, ...] | None:
    """Read open-string MIDI pitches from string 1 (top line) downward. `tab_lines` are TAB line y-coordinates in `prefix`.

    Returns None if any single string cannot be read reliably.
    """
    if len(tab_lines) != len(standard):
        return None
    ink = prefix < 128
    gap = (tab_lines[-1] - tab_lines[0]) / max(1, len(tab_lines) - 1)
    tuning: list[int] = []
    for y, open_string in zip(tab_lines, standard):
        found = _letter_at(ink, y, gap)
        if found is None:
            return None
        crop, alter = found
        canvas = _fit_glyph(crop)
        scores: dict[str, float] = {}
        for label, template in _letter_bank():
            scores[label] = max(scores.get(label, -1.0), _glyph_corr(canvas, template))
        # For ~10 px tall letters, E, B, and D correlate very closely: restrict candidates to within 2 semitones of standard tuning (detuned, Drop D),
        # preferring the standard pitch unless another is clearly a better match.
        options = {}
        for label, score in scores.items():
            pitch = min((12 * octave + _SEMITONES[label] + alter for octave in range(0, 9)), key=lambda value: abs(value - open_string))
            if abs(pitch - open_string) <= 2:
                options[pitch] = max(options.get(pitch, -1.0), score)
        # When an accidental is present (e.g., half-step down), the altered standard letter is the primary candidate.
        expected = open_string + alter
        if expected not in options or options[expected] < 0.4:
            return None
        pitch = max(options, key=lambda value: options[value] - (0.0 if value == expected else _SWITCH))
        # Distinguish D vs E (the key difference in Drop D) by aspect ratio: D's round bowl makes it nearly as wide as tall, whereas E is much narrower.
        names = {value % 12 for value in (pitch, open_string)}
        if not alter and names == {_SEMITONES["D"], _SEMITONES["E"]}:
            wide = crop.shape[1] >= 0.95 * crop.shape[0]
            pitch = next(value for value in (pitch, open_string) if (value % 12 == _SEMITONES["D"]) == wide)
        tuning.append(pitch)
    return tuple(tuning)


# Grid (width, height) the whole word "Capo" is scaled to. The printed word correlates 0.76 or more with it, any other text on the page below 0.3.
_CAPO_GRID = (40, 20)


@lru_cache(maxsize=1)
def _capo_bank() -> tuple[tuple[str, np.ndarray], ...]:
    """Templates of the word "Capo": frozen templates (resources/glyphs.npz), falling back to local fonts."""
    from video2score.glyphs import frozen_bank

    return frozen_bank("capo") or _capo_bank_from_fonts()


def _capo_bank_from_fonts() -> tuple[tuple[str, np.ndarray], ...]:
    from PIL import Image, ImageDraw, ImageFont

    bank = []
    for path in _font_paths():
        try:
            font = ImageFont.truetype(str(path), 64)
        except OSError:
            continue
        canvas = Image.new("L", (420, 110), 0)
        ImageDraw.Draw(canvas).text((20, 10), "Capo", fill=255, font=font)
        word = np.array(canvas)
        rows, columns = np.flatnonzero((word > 127).any(axis=1)), np.flatnonzero((word > 127).any(axis=0))
        bank.append(("Capo", _fit_word(word[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1])))
    return tuple(bank)


def _fit_word(darkness: np.ndarray) -> np.ndarray:
    return cv2.resize(darkness.astype(np.float32), _CAPO_GRID, interpolation=cv2.INTER_AREA)


def read_capo(region: np.ndarray) -> int | None:
    """Read the capo fret from the text above the first measure ("Capo. fret 2", "Capo 2"); None if no capo is printed or its number is unreadable."""
    ink = region < 128
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    words: list[list] = []  # [left, top, right, bottom, pieces (x, y, width, height)]
    for x, y, w, h in sorted(tuple(int(value) for value in stats[index][:4]) for index in range(1, count) if stats[index][cv2.CC_STAT_AREA] >= 3):
        for word in words:
            if x - word[2] <= max(1.0, 0.22 * max(h, word[3] - word[1])) and y < word[3] and y + h > word[1]:
                word[:4] = [word[0], min(word[1], y), max(word[2], x + w), max(word[3], y + h)]
                word[4].append((x, y, w, h))
                break
        else:
            words.append([x, y, x + w, y + h, [(x, y, w, h)]])
    for left, top, right, bottom, pieces in words:
        if len(pieces) > 1 and pieces[-1][3] <= 0.35 * (bottom - top):
            right = max(x + w for x, _y, w, _h in pieces[:-1])  # Period of the abbreviation
        if bottom - top < 8 or not 1.4 <= (right - left) / (bottom - top) <= 2.9:
            continue
        shape = _fit_word(255 - region[top:bottom, left:right])
        if max(_glyph_corr(shape, template) for _label, template in _capo_bank()) < 0.6:
            continue
        # 'p' hangs below the baseline by about a fifth of the word; digits stand on the baseline, as tall as the 'C'.
        base = bottom - 0.22 * (bottom - top)
        tall = base - top
        standing = [word for word in sorted(words) if right <= word[0] <= right + 8 * tall and abs(word[3] - base) <= 0.18 * tall + 1]
        for index, (x0, _y0, x1, _y1, digits) in enumerate(standing):
            if index + 1 < len(standing) and standing[index + 1][0] - x1 <= 0.5 * tall:  # "11" stands wider apart than letters do
                x1, digits = standing[index + 1][2], digits + standing[index + 1][4]
            if len(digits) <= 2 and x1 - x0 <= 1.6 * tall and all(h >= 0.8 * tall for _x, _y, _w, h in digits):
                text = _digit_text([ink[y : y + h, x : x + w] for x, y, w, h in digits])
                if text is not None and 1 <= int(text) <= 12:
                    return int(text)
    return None


def _letter_at(ink: np.ndarray, y: float, gap: float) -> tuple[np.ndarray, int] | None:
    """Extract the rightmost letter on TAB line `y` (skipping vertical instrument text further left) and any trailing accidental (e.g. "G♭"): -1, 0, or +1.
    Excludes the 2-3 rows containing the staff line itself when segmenting columns."""
    top, bottom = max(0, int(y - 0.45 * gap)), min(ink.shape[0], int(y + 0.45 * gap) + 1)
    window = ink[top:bottom]
    if window.size == 0:
        return None
    rows = np.ones(window.shape[0], bool)
    line = int(round(y)) - top
    rows[max(0, line - 1) : line + 2] = False
    columns = np.flatnonzero(window[rows].any(axis=0))
    if columns.size == 0:
        return None
    # Group inked columns into pieces (bridging 1-3 px gaps), scanning right-to-left.
    pieces: list[tuple[int, int]] = []
    for column in columns[::-1]:
        column = int(column)
        if pieces and pieces[-1][0] - column <= 3:
            pieces[-1] = (column, pieces[-1][1])
        else:
            pieces.append((column, column))
    alter = 0
    start, end = pieces[0]
    # An accidental's vertical stem rises higher than letters and touches the top two rows of the window: split at this stem (letter serifs may touch it).
    tall = [column for column in range(start, end + 1) if window[:2, column].any()]
    if tall and tall[0] > start + 0.4 * (end - start):
        sign = _accidental(window[:, tall[0] : end + 1], tall[0] - start)
        if sign:
            alter = sign
            end = tall[0] - 1
            while end > start and not window[rows, end].any():
                end -= 1
    elif tall and len(pieces) >= 2:
        sign = _accidental(window[:, start : end + 1], pieces[1][1] - pieces[1][0] + 1)
        if sign:
            alter = sign
            start, end = pieces[1]
    piece = window[:, start : end + 1]
    used = np.flatnonzero(piece.any(axis=1))
    if used.size == 0 or used[-1] - used[0] < 0.3 * gap:
        return None
    return piece[used[0] : used[-1] + 1], alter


def _accidental(piece: np.ndarray, letter_width: int) -> int:
    """Check whether a piece to the right of a letter is an accidental: much narrower than the letter with a stem reaching the top edge (letters never reach the top).
    Detunings are almost always flat (-1); treat as sharp (+1) only when two vertical strokes span nearly the full window height. Returns 0 if not an accidental."""
    height, width = piece.shape
    if width > 0.6 * letter_width or not piece[:2].any():
        return 0
    strokes = np.flatnonzero(piece.sum(axis=0) >= 0.8 * height)
    groups = 1 + int(np.count_nonzero(np.diff(strokes) > 1)) if strokes.size else 0
    return 1 if groups >= 2 else -1


def read_tempo(image: np.ndarray, staff_top: float, spacing: float, bars: tuple[int, int], reach: float = 6.5) -> int | None:
    """Read "♩ = <BPM>" above measure 1 by finding the equals sign (two stacked short horizontal bars) and reading the digits at the same height to its right.
    reach: how many staff spaces above the staff to search (some scores print tempo ~6 staff spaces up)."""
    y0 = max(0, int(staff_top - reach * spacing))
    y1 = max(y0, int(staff_top - 0.3 * spacing))
    region = (image[y0:y1, bars[0] : bars[1]] < 128).astype(np.uint8)
    if region.size == 0:
        return None
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(region, connectivity=8)
    bars_found = [
        (int(x), int(y), int(w), int(h))
        for x, y, w, h, _area in stats[1:]
        if 0.25 * spacing <= w <= 1.6 * spacing and h <= 0.25 * spacing + 2
    ]
    equals = None
    # Prefer two whole bars; a watermark may have cut one of them down to its left end.
    for shorter, longer in ((0.4, 0.4), (0.25, 0.8)):
        for a, b in ((a, b) for a in bars_found for b in bars_found):
            if b is a or abs(a[0] - b[0]) > 3 or not 0.15 * spacing <= b[1] - a[1] <= 0.6 * spacing:
                continue
            if min(a[2], b[2]) < shorter * spacing or max(a[2], b[2]) < longer * spacing:
                continue
            equals = (a[0] + max(a[2], b[2]), (a[1] + b[1] + b[3]) / 2.0)
            break
        if equals:
            break
    tallest = 2.0
    if equals is None:
        # Handwritten bars run into each other at one end: a single blob right of the note, full across its top and bottom but not in between. The digits are larger, too.
        for index in range(1, count):
            x, y, w, h, _area = (int(value) for value in stats[index])
            if not 0.8 * spacing <= w <= 1.8 * spacing or not 0.5 * spacing <= h <= 1.1 * spacing:
                continue
            if not any(0 <= x - left - width <= 2.5 * spacing and height >= 2.0 * spacing for left, _top, width, height, _size in stats[1:]):
                continue
            full = (labels[y : y + h, x : x + w] == index).mean(axis=1)
            third = max(1, h // 3)
            if min(full[:third].max(), full[-third:].max()) >= 0.8 and full[third : h - third].min(initial=1.0) <= 0.5:
                equals, tallest = (x + w, y + h / 2.0), 3.0
                break
    if equals is None:
        return None
    right, middle = equals
    right = _after_circa(stats[1:], right, middle, spacing)
    digits = []
    for index in range(1, count):
        x, y, w, h, _area = (int(value) for value in stats[index])
        if x < right or x > right + 5.0 * spacing or abs(y + h / 2 - middle) > 0.6 * spacing:
            continue
        if not 0.5 * spacing <= h <= tallest * spacing:
            continue
        digits.append((x, x + w, index))
    if not digits:
        return None
    # A digit can split into two components (e.g., loop and tail of '9'): merge horizontally overlapping blobs. Bold serif '0' has hairline top/bottom strokes and splits left/right:
    # also merge narrow halves (<0.5 height each, combined <=0.85 height) that connect at a lighter threshold.
    faint = cv2.connectedComponents((image[y0:y1, bars[0] : bars[1]] < 200).astype(np.uint8), connectivity=8)[1]

    def halves(left: list[int], x: int, end: int, index: int) -> bool:
        tall = int(stats[index][cv2.CC_STAT_HEIGHT])
        if max(left[1] - left[0], end - x) > 0.5 * tall or end - left[0] > 0.85 * tall:
            return False
        return bool(np.intersect1d(faint[labels == left[-1]], faint[labels == index]).size)

    merged: list[list[int]] = []
    for x, end, index in sorted(digits):
        if merged and (x < merged[-1][1] or halves(merged[-1], x, end, index)):
            merged[-1][1] = max(merged[-1][1], end)
            merged[-1].append(index)
        else:
            merged.append([x, end, index])
    # Digits share a uniform height: a shorter piece means a broken stroke (e.g. faint vertical stroke in '5'); merge any fragments in the same slot within [top, bottom].
    # Reject if still too short after merging rather than guessing.
    top = min(int(stats[index][cv2.CC_STAT_TOP]) for _x, _end, *indices in merged for index in indices)
    bottom = max(int(stats[index][cv2.CC_STAT_TOP] + stats[index][cv2.CC_STAT_HEIGHT]) for _x, _end, *indices in merged for index in indices)
    # The equals sign aligns with the vertical center of the digits (observed 0.41-0.56); if it sits near the top (0.31-0.37), the top half of the digits was clipped by the image edge.
    if middle - top < 0.39 * (bottom - top):
        return None
    pieces = []
    for x, end, *indices in merged:
        if sum(int(stats[index][cv2.CC_STAT_HEIGHT]) for index in indices) < 0.8 * (bottom - top):
            for index in range(1, count):
                left, y, w, h, _area = (int(value) for value in stats[index])
                if index not in indices and left < end + 0.2 * spacing and left + w > x and y >= top - 1 and y + h <= bottom + 1:
                    indices.append(index)
        mask = np.isin(labels, indices)
        columns, rows = np.flatnonzero(mask.any(axis=0)), np.flatnonzero(mask.any(axis=1))
        if rows[-1] + 1 - rows[0] < 0.8 * (bottom - top):
            return None
        pieces.append(mask[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1])
    text = _digit_text(pieces)
    value = int(text) if text is not None else 0
    if 20 <= value <= 400:
        return value
    # Bold or tight tempo digits (such as "00" in "100") can touch by 1-2 px: only when unsplit reading fails,
    # split wide blobs at their thinnest middle column and retry.
    split_pieces = []
    for piece in pieces:
        h, w = piece.shape
        if w >= 1.15 * h:
            lo, hi = max(1, int(0.3 * w)), min(w - 1, int(0.7 * w))
            col_ink = piece[:, lo:hi].sum(axis=0)
            cut = lo + int(np.argmin(col_ink))
            if col_ink[cut - lo] <= 0.35 * h:
                halves_ok = []
                for part in (piece[:, :cut], piece[:, cut + 1 :]):
                    rs, cs = np.flatnonzero(part.any(axis=1)), np.flatnonzero(part.any(axis=0))
                    if rs.size and cs.size and rs[-1] + 1 - rs[0] >= 0.8 * (bottom - top):
                        halves_ok.append(part[rs[0] : rs[-1] + 1, cs[0] : cs[-1] + 1])
                if len(halves_ok) == 2:
                    split_pieces.extend(halves_ok)
                    continue
        split_pieces.append(piece)
    if len(split_pieces) == len(pieces):
        return None
    text = _digit_text(split_pieces)
    if text is None:
        return None
    value = int(text)
    return value if 20 <= value <= 400 else None


def _after_circa(stats: np.ndarray, right: int, middle: float, spacing: float) -> int:
    """If "c." or "ca." appears between '=' and the digits, return the right edge of the period so digit reading starts after it; otherwise return `right`.
    Detect the period as a small dot on the same baseline as the following digit, preceded exclusively by shorter lowercase letters back to '=' (distinguishing it from a decimal point)."""
    line = sorted((int(x), int(y), int(w), int(h)) for x, y, w, h, _area in stats if right <= x <= right + 5.0 * spacing and abs(y + h / 2 - middle) <= 1.2 * spacing)
    for index, (x, y, w, h) in enumerate(line[:4]):
        if index == 0 or index + 1 == len(line) or max(w, h) > 0.5 * spacing:
            continue
        tall = line[index + 1][3]
        level = abs((y + h) - (line[index + 1][1] + tall)) <= 0.15 * spacing
        if level and h <= 0.4 * tall and all(0.4 * tall < height <= 0.85 * tall for _x, _y, _w, height in line[:index]):
            return x + w
    return right


def read_repeat_times(left: np.ndarray, right: np.ndarray, tops: tuple[float, float], spacing: float, bars: tuple[int, int]) -> tuple[int, bool] | None:
    """Read repeat counts like "3x" or "17x" printed above a repeat barline (bold digits followed by a shorter, roughly square 'x').
    Returns (count, confident), None if nothing is printed, or count=0 if a mark appears present but unreadable. If the leftmost digit starts right at the seam, it was likely clipped by the cursor (low confidence).

    Because the label straddles the repeat barline and gets split across two measure crops, `left` (barline at `bars[0]`) and `right` (next measure, left barline at `bars[1]`)
    are stitched at the barline aligned by their staff tops (`tops`). Both crops include a few margin columns beyond the barline; taking the darker pixel across the overlap recovers ink erased by a cursor parked at the barline.
    """
    reach = int(round(4 * spacing))
    y0, y1 = int(round(-4.5 * spacing)), int(round(-0.3 * spacing))
    region = np.full((y1 - y0, 2 * reach), 255, np.uint8)
    for image, top, bar in ((left, tops[0], bars[0]), (right, tops[1], bars[1])):
        upper = int(round(top))
        # The opening measure may be narrower than 4 staff spaces; stitch whatever width is available.
        x0, x1 = max(0, bar - reach), min(image.shape[1], bar + reach)
        if upper + y0 < 0 or upper + y1 > image.shape[0] or x1 <= x0:
            return None
        if image is left:
            x1 = min(x1, bar + _OVERLAP)
        else:
            x0 = max(x0, bar - _OVERLAP)
        part = region[:, x0 - bar + reach : x1 - bar + reach]
        np.minimum(part, image[upper + y0 : upper + y1, x0:x1], out=part)
    region = (region < 128).astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(region, connectivity=8)
    pieces: list[list] = []  # [left, right, top, bottom, component_ids]
    for x, y, w, h, index in sorted((int(x), int(y), int(w), int(h), index) for index, (x, y, w, h, area) in enumerate(stats) if index and area >= 3):
        last = pieces[-1] if pieces else None
        # Merge a single digit split vertically into two pieces (e.g., top piece partially obscured by the cursor).
        if last and x < last[1] - 0.5 * min(w, last[1] - last[0]) and max(y, last[2]) - min(y + h, last[3]) <= 0.3 * spacing:
            last[:4] = [last[0], max(last[1], x + w), min(last[2], y), max(last[3], y + h)]
            last[4].append(index)
        else:
            pieces.append([x, x + w, y, y + h, [index]])
    pieces = [(x, x_end, bottom, bottom - upper, parts) for x, x_end, upper, bottom, parts in pieces if 0.4 * spacing <= bottom - upper <= 2.2 * spacing]
    if not pieces:
        return None
    # Anchor on the tallest piece (bold digit): adjacent pieces sharing its baseline form the label; measure numbers are smaller and sit near the staff line, so their baselines don't match.
    tallest = max(pieces, key=lambda piece: piece[3])
    row = sorted(piece for piece in pieces if abs(piece[2] - tallest[2]) <= 0.3 * spacing)
    start = row.index(tallest)
    while start > 0 and tallest[0] - row[start - 1][1] < spacing and row[start][0] - row[start - 1][1] < spacing:
        start -= 1
    end = start
    while end + 1 < len(row) and row[end + 1][0] - row[end][1] < spacing:
        end += 1
    row = row[start : end + 1]
    digits = []
    if len(row) == 1:
        # Bold or tight repeat counts ("6x") can touch at one pixel across the stitch seam: split off a shorter, square trailing 'x'.
        x0, x1, bot, tall, parts = row[0]
        mask = np.isin(labels[max(0, bot - tall) : bot, x0:x1], parts)
        h, w = mask.shape
        if w >= 1.1 * h:
            best = None
            for cut in range(max(1, int(0.35 * w)), min(w - 1, int(0.75 * w))):
                seam_ink = int(mask[:, cut].sum())
                if seam_ink > 0.35 * h:
                    continue
                left_m, right_m = mask[:, :cut], mask[:, cut + 1 :]
                lr, lc = np.flatnonzero(left_m.any(axis=1)), np.flatnonzero(left_m.any(axis=0))
                rr, rc = np.flatnonzero(right_m.any(axis=1)), np.flatnonzero(right_m.any(axis=0))
                if not (lr.size and lc.size and rr.size and rc.size):
                    continue
                lh, rh, rw = int(lr[-1] + 1 - lr[0]), int(rr[-1] + 1 - rr[0]), int(rc[-1] + 1 - rc[0])
                if lh >= 0.85 * h and rh <= 0.8 * h and 0.6 * rh <= rw <= 1.5 * rh and abs(int(rr[-1]) - int(lr[-1])) <= max(1, int(round(0.15 * spacing))):
                    score = (seam_ink, abs(rw - rh))
                    if best is None or score < best[0]:
                        best = (score, left_m[lr[0] : lr[-1] + 1, lc[0] : lc[-1] + 1])
            if best is None:
                return None
            digits = [best[1]]
        else:
            return None
    else:
        cross = row[-1]
        if cross[3] > 0.8 * tallest[3] or not 0.6 * cross[3] <= cross[1] - cross[0] <= 1.5 * cross[3]:
            return None
        for x, x_end, _bottom, _height, parts in row[:-1]:
            mask = np.isin(labels[:, x:x_end], parts)
            rows = np.flatnonzero(mask.any(axis=1))
            digits.append(mask[rows[0] : rows[-1] + 1])
    text = _digit_text(digits)
    times = int(text) if text is not None and 2 <= int(text) <= 99 else 0
    return times, times > 0 and abs(row[0][0] - (reach - _OVERLAP)) > 1


def _digit_text(pieces: list[np.ndarray]) -> str | None:
    """Decode a left-to-right list of single-digit glyphs into a string; return None if any digit has low confidence."""
    # Compare against both sans-serif TAB digits and serif measure-number digits: some videos use serif tempo markings where sans-serif templates alone confuse 8 and 2.
    from video2score.numbers import _DIGIT_BANKS

    bank = [(label, template) for label, template in tab_bank() if label.isdigit()] + [(str(digit), template) for digit, template in _DIGIT_BANKS]
    text = ""
    for piece in pieces:
        canvas = _fit_glyph(piece)
        # Filter candidates by enclosed hole count when present: 8 has 2 holes, 0/4/6/9 have 1 (8 and 2 often correlate closely); 0 holes imposes no filter in case a loop broke open.
        allowed = _HOLES.get(_holes(piece), "0123456789")
        # A wide bold serif digit correlates poorly (~0.4) with every template, leaving 0, 6 and 9 to chance, but its single hole still tells them apart:
        # tall in '0' (or an '8' with a broken waist), short and high in '9', short and low in '6'. '4' varies by font.
        holes = _hole_shapes(piece)
        if len(holes) == 1:
            extent, middle = holes[0]
            if extent >= 0.6:
                allowed = "08"
            elif 0.2 <= extent <= 0.5 and not 0.45 <= middle <= 0.55:
                # Blur can close the upper pocket of '3' or lower pocket of '5' into a small hole.
                allowed = "3489" if middle < 0.45 else "4568"
        # '4' is always wider than half its height; a narrow glyph with no holes is '1' (serifed '1' and '4' often tie in correlation).
        if 2 * piece.shape[1] < piece.shape[0]:
            allowed = allowed.replace("4", "")
        scores = [(label, _glyph_corr(canvas, template)) for label, template in bank]
        label, score = max((item for item in scores if item[0] in allowed), key=lambda item: item[1])
        plain = max(scores, key=lambda item: item[1])
        if plain[1] >= 0.6 and plain[1] - score >= 0.15:
            label, score = plain
        if score < 0.4:
            return None
        text += label
    return text or None


# Margin columns captured beyond the barline on each side of adjacent measure crops (measures._MARGIN).
_OVERLAP = 3

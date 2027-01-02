"""Read rhythm for TAB-only scores (Guitar Pro style), where rhythmic notation sits below the TAB.

Guitar Pro conventions:
- Each note drops a stem from below its fret digit down to a common baseline beneath the TAB.
- Beams and flags sit at the baseline end: 0 = quarter, 1 = eighth, 2 = sixteenth.
- Half notes have shortened stems (starting ~1.5 spacings below the TAB); whole notes have no stem.
- Augmentation dots sit above the baseline to the right of the stem.
- Tied continuation notes omit the fret number and keep only a stem starting at the bottom of the TAB.
- A slash on top of a stem inside the TAB strikes the previous chord again.
- Rests are printed inside the TAB: eighth/sixteenth rests look like round-headed '7's; quarter rests are vertical zigzags.
- Tuplets: a bracket below the baseline broken by '3' (or 5, 6), scaling the notes beneath it.
- Time signature: two stacked bold digits at the start of the measure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache

import cv2
import numpy as np

from video2score.numbers import _fit_glyph, _glyph_corr
from video2score.ocr import _FONT_DIRS
from video2score.rhythm import BASE, Event, _runs
from video2score.tab import Bank, Onset, TabStaff, _render, classify, tab_bank

# Common time signatures: single-digit numerators (only 12/8 for two-digit), denominators 2, 4, 8; other readings are usually background noise.
_NUMERATORS = (2, 3, 4, 5, 6, 7, 9)
_DENOMINATORS = (2, 4, 8)
# Time-signature digit correlation below this is considered weak (clean digits score >0.6).
_SURE_NUMBER = 0.5


class Meter(Fraction):
    """Time signature: behaves like a `Fraction` for value, comparison, and arithmetic while preserving printed beats and beat_type (e.g. 6/8 stays 6/8, not 3/4)."""

    def __new__(cls, beats: int, beat_type: int) -> "Meter":
        self = super().__new__(cls, beats, beat_type)
        self.beats, self.beat_type = beats, beat_type
        return self

    def __reduce__(self):
        return (Meter, (self.beats, self.beat_type))

    # `Fraction`'s copy/deepcopy reconstructs from reduced numerator/denominator (turning 4/4 into 1/1); Meter is immutable like Fraction, so return self.
    def __copy__(self) -> "Meter":
        return self

    def __deepcopy__(self, memo) -> "Meter":
        return self

    def __repr__(self) -> str:
        return f"Meter({self.beats}, {self.beat_type})"


@dataclass
class TabRhythm:
    events: list[Event]
    # Printed time signature at measure start (None if absent); `signature_seen` is True if detected even when unreadable.
    meter: Fraction | None = None
    signature_seen: bool = False
    issues: list[str] = field(default_factory=list)


@dataclass
class _Stem:
    x: int
    top: int
    bottom: int


def read_tab_rhythm(
    image: np.ndarray,
    staff: TabStaff,
    bars: tuple[int, int],
    groups: list[Onset],
) -> TabRhythm:
    """Read one TAB-only measure: pair stems with TAB onsets, count beams/flags for durations, and add rests and tuplets.

    `image` is a grayscale black-on-white measure image. Returned note events hold that onset's
    frets in `notes`; non-rest events with empty `notes` represent tied continuations.
    """
    spacing = staff.spacing
    ink = ((255 - image) >= 110).astype(np.uint8)
    issues: list[str] = []
    meter, signature = time_signature(ink, staff, bars)
    if signature is not None:
        # Drop the two bold time-signature digits that get misread as fret numbers.
        groups = [group for group in groups if not signature[0] - 0.3 * spacing <= group.x <= signature[1] + 0.3 * spacing]
    stems = _stems(ink, staff, bars)
    # Quarter rests (vertical zigzags spanning 3 strings) get split by string erasure into fragments misread as '1' or '11';
    # detect them first without fret masking and discard overlapping false digits. Other digits are real: numbers stacked in a chord look like a zigzag too.
    for rest in _rests(ink, staff, bars, [], stems, signature):
        if rest.duration == Fraction(1, 4):
            groups = [group for group in groups if abs(group.x - rest.x) > 0.6 * spacing or any(not set(str(note.fret)) <= {"1", "7"} for note in group.notes)]
    horizontal = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, int(round(0.5 * spacing))), 1))
    )
    events: list[Event] = []
    remaining = list(groups)
    for index, stem in enumerate(stems):
        match = min(remaining, key=lambda group: abs(group.x - stem.x), default=None)
        if match is not None and abs(match.x - stem.x) > 0.7 * spacing:
            match = None
        if match is not None:
            remaining.remove(match)
        beams = _count_beams(horizontal, stem, spacing) or _count_flags(ink, stem, spacing)
        if beams:
            base = BASE[min(beams, 3)]
        else:
            # Half notes have shortened stems starting >1.15 spacings below the bottom TAB line.
            base = Fraction(1, 2) if stem.top > staff.bottom + 1.15 * spacing else Fraction(1, 4)
        dots = _dots(ink, horizontal, stem, spacing) or (_dot_before(ink, horizontal, stems[index - 1], stem, spacing) if index else 0)
        duration = base * (Fraction(3, 2) if dots == 1 else Fraction(7, 4) if dots >= 2 else 1)
        notes = list(match.notes) if match is not None else []
        strum = match is None and _slashed(ink, staff, stem)
        if match is None and not strum and stem.top < staff.bottom - 0.3 * spacing:
            # Stem extends out of the TAB interior, so a fret digit should be present but went unread.
            issues.append(f"x={stem.x} 有符干、TAB 数字没读到")
        events.append(Event(x=float(stem.x), duration=duration, dots=dots, beams=beams, notes=notes, strum=strum))
    graces: list[Event] = []
    for group in remaining:
        if group.x <= bars[0] + 1.2 * spacing:
            continue  # Letters of the TAB clef
        if all(note.small for note in group.notes) and any(0 < other.x - group.x <= 3.0 * spacing and not all(note.small for note in other.notes) for other in groups):
            # A small number without a stem right before another note: a grace note.
            graces.append(Event(x=group.x, duration=Fraction(0), notes=list(group.notes), small=True))
            continue
        if not stems:
            # Unstemmed onset: whole note.
            events.append(Event(x=group.x, duration=Fraction(1, 1), notes=list(group.notes)))
            continue
        issues.append(f"x={group.x:.0f} TAB 有音、没找到符干：" + "+".join(f"{n.string}弦{n.fret}品" for n in group.notes))
    events.extend(_rests(ink, staff, bars, groups, stems, signature))
    events.sort(key=lambda event: event.x)
    baseline = int(np.median([stem.bottom for stem in stems])) if stems else int(staff.bottom + 2.5 * spacing)
    _apply_tuplets(ink, events, baseline, bars, spacing)
    events = sorted(events + graces, key=lambda event: event.x)
    return TabRhythm(events=events, meter=meter, signature_seen=signature is not None, issues=issues)


def _stems(ink: np.ndarray, staff: TabStaff, bars: tuple[int, int]) -> list[_Stem]:
    """Detect vertical stems below the TAB whose bottom ends align on a common baseline."""
    spacing = staff.spacing
    tall = max(5, int(round(0.6 * spacing)))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, tall)))
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(vertical, connectivity=8)
    candidates: list[_Stem] = []
    for index in range(1, count):
        x, y, width, height, _area = (int(value) for value in stats[index])
        if width > max(4, 0.35 * spacing):
            continue
        centre = x + width // 2
        if any(abs(centre - bar) < 0.6 * spacing for bar in bars):
            continue
        # Bottom end must extend >1 spacing below the TAB (circled digits and parentheses stay inside the TAB).
        if y + height < staff.bottom + 1.0 * spacing:
            continue
        candidates.append(_Stem(centre, y, y + height))
    if not candidates:
        return []
    # Most stems end there; the free tip of a flag may count as one more, but ends higher.
    baseline = max((stem.bottom for stem in candidates), key=lambda bottom: (sum(abs(stem.bottom - bottom) <= 0.45 * spacing for stem in candidates), bottom))
    stems = [stem for stem in candidates if abs(stem.bottom - baseline) <= 0.45 * spacing]
    # Flags can leave a short vertical stub close to the stem; keep only the taller of very close pairs.
    stems.sort(key=lambda stem: stem.x)
    kept: list[_Stem] = []
    for stem in stems:
        if kept and stem.x - kept[-1].x < 0.4 * spacing:
            if stem.bottom - stem.top > kept[-1].bottom - kept[-1].top:
                kept[-1] = stem
            continue
        kept.append(stem)
    return kept


def _count_beams(horizontal: np.ndarray, stem: _Stem, spacing: float) -> int:
    """Count horizontal beams near the bottom of `stem` by probing one column on each side.

    Each beam is ~0.32 spacings thick with ~0.15 spacing gaps; merged beams are split by run length.
    """
    rows = slice(max(0, stem.bottom - int(round(1.6 * spacing))), min(horizontal.shape[0], stem.bottom + 2))
    offset = max(3, int(round(0.25 * spacing)))
    unit = 0.47 * spacing
    best = 0
    for column in (stem.x - offset, stem.x + offset):
        if not 0 <= column < horizontal.shape[1]:
            continue
        profile = horizontal[rows, column].astype(bool)
        count = 0
        for length in _runs(profile):
            if length < max(2, 0.15 * spacing):
                continue
            count += max(1, int(round((length + 0.15 * spacing) / unit)))
        best = max(best, count)
    return best


def _count_flags(ink: np.ndarray, stem: _Stem, spacing: float) -> int:
    """Count flags on an unbeamed note: short strokes curving up-right from the bottom of the stem and connected to it.

    Detached augmentation dots to the right of the stem are excluded.
    """
    reach = int(round(1.2 * spacing))
    y0, y1 = max(0, stem.bottom - int(round(1.6 * spacing))), min(ink.shape[0], stem.bottom + 2)
    x0, x1 = max(0, stem.x - 1), min(ink.shape[1], stem.x + reach)
    # No beam reaches this stem: rows as wide as one belong to the foot of a flag, which hangs on the stem by them.
    window = ink[y0:y1, x0:x1].astype(np.uint8)
    count, labels, _stats, _centroids = cv2.connectedComponentsWithStats(window, connectivity=8)
    stem_labels = set(np.unique(labels[:, 1 : min(3, window.shape[1])])) - {0}
    attached = np.isin(labels, list(stem_labels))
    column = max(3, int(round(0.3 * spacing))) + 1
    if column >= window.shape[1]:
        return 0
    edges = np.flatnonzero(np.diff(np.concatenate(([0], window[:, column].astype(np.int8), [0]))))
    return min(sum(int(attached[first:end, column].sum()) >= 2 for first, end in zip(edges[::2], edges[1::2])), 3)


def _slashed(ink: np.ndarray, staff: TabStaff, stem: _Stem) -> bool:
    """Whether a slash about one string space wide and tall rises to the right from the top of a stem that ends inside the TAB."""
    spacing = staff.spacing
    if stem.top > staff.bottom - 0.3 * spacing:
        return False
    steps = np.linspace(0.15, 0.85, 12) * spacing
    for start in range(-int(round(0.3 * spacing)), int(round(0.3 * spacing)) + 1):
        for slope in (0.9, 1.1, 1.3, 1.5):
            rows, columns = np.round(stem.top + start - slope * steps).astype(int), np.round(stem.x + steps).astype(int)
            if rows.min() < 0 or columns.max() + 3 >= ink.shape[1]:
                continue
            # The stroke stands alone: paper on both sides, except where it crosses a string line.
            clear = [min(abs(row - line) for line in staff.lines) > 2 for row in rows]
            sides = ink[rows, np.maximum(0, columns - int(round(0.3 * spacing)))] | ink[rows, np.minimum(ink.shape[1] - 1, columns + int(round(0.3 * spacing)))]
            if ink[rows, columns].mean() >= 0.9 and sides[clear].mean() <= 0.2:
                return True
    return False


def _dot_before(ink: np.ndarray, horizontal: np.ndarray, previous: _Stem, stem: _Stem, spacing: float) -> int:
    """Some engravers print the dot of the last beamed note on its left, inside the beam: next to `stem`, with the previous note's own dot further left."""
    if stem.x - previous.x < 1.4 * spacing or not _dots(ink, horizontal, previous, spacing):
        return 0
    return _dots(ink, horizontal, _Stem(stem.x - int(round(0.9 * spacing)), stem.top, stem.bottom), spacing, 0.75)


def _dots(ink: np.ndarray, horizontal: np.ndarray, stem: _Stem, spacing: float, reach: float = 1.0) -> int:
    """Count augmentation dots to the right of `stem` above the baseline."""
    x0 = stem.x + max(2, int(round(0.15 * spacing)))
    near = int(round(reach * spacing)) - max(2, int(round(0.15 * spacing)))
    x1 = x0 + near + int(round(0.5 * spacing))  # Room for a second dot, which stands right behind the first
    y0 = stem.bottom - int(round(1.6 * spacing))
    y1 = stem.bottom + int(round(0.3 * spacing))
    patch = (ink & ~horizontal)[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)]
    if patch.size == 0:
        return 0
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(patch.astype(np.uint8), connectivity=8)
    dots: list[tuple[int, int]] = []
    for x, y, width, height, area in sorted(stats[1:].tolist()):
        if x == 0 or y == 0 or x + width >= patch.shape[1] or y + height >= patch.shape[0]:
            continue
        if not 0.12 * spacing <= max(width, height) <= 0.45 * spacing:
            continue
        if x + width >= near and not any(x - right <= 0.35 * spacing and abs(y - top) <= 1 for right, top in dots):
            continue
        if 0.6 <= width / max(1, height) <= 1.6 and area >= 0.5 * width * height:
            dots.append((x + width, y))
    return min(len(dots), 2)


def _rests(
    ink: np.ndarray,
    staff: TabStaff,
    bars: tuple[int, int],
    groups: list[Onset],
    stems: list[_Stem],
    signature: tuple[int, int] | None,
) -> list[Event]:
    """Detect rests inside the TAB away from fret digits and stems, classifying by component geometry."""
    spacing = staff.spacing
    y0 = max(0, int(staff.top - 0.6 * spacing))
    y1 = min(ink.shape[0], int(staff.bottom + 0.6 * spacing) + 1)
    region = ink[y0:y1].copy()
    # Erase horizontal string lines only inside string bands; split rest fragments are rejoined by horizontal overlap below.
    length = max(9, int(round(1.2 * spacing)))
    long_runs = cv2.morphologyEx(region, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1)))
    band = np.zeros_like(region)
    reach = max(2, int(round(0.1 * spacing)))
    for line in staff.lines:
        row = int(round(line - y0))
        band[max(0, row - reach) : row + reach + 1] = 1
    region = cv2.subtract(region, long_runs & band)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(region, connectivity=8)
    boxes: list[list[int]] = []
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        if area < 3:
            continue
        boxes.append([x, y, x + width, y + height, index])
    # Rejoin fragments split by string erasure when they overlap horizontally across a string-band gap.
    boxes.sort(key=lambda box: box[1])
    clusters: list[list[list[int]]] = [[box] for box in boxes]
    merged = True
    while merged:
        merged = False
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                if _touching(clusters[i], clusters[j], 2 * reach + 2):
                    clusters[i].extend(clusters.pop(j))
                    merged = True
                    break
            if merged:
                break
    taken: list[tuple[float, float]] = []
    for group in groups:
        for note in group.notes:
            taken.append((note.left - 0.3 * spacing, note.right + 0.3 * spacing))
    for stem in stems:
        taken.append((stem.x - 0.3 * spacing, stem.x + 0.3 * spacing))
    if signature is not None:
        taken.append((signature[0] - 0.3 * spacing, signature[1] + 0.3 * spacing))
    left_bar, right_bar = bars
    rests: list[Event] = []
    for cluster in clusters:
        x0 = min(item[0] for item in cluster)
        x1 = max(item[2] for item in cluster)
        top = min(item[1] for item in cluster)
        bottom = max(item[3] for item in cluster)
        width, height = x1 - x0, bottom - top
        centre = (x0 + x1) / 2.0
        # Skip the three stacked TAB clef letters hugging the left barline.
        if centre <= left_bar + 1.2 * spacing or centre >= right_bar - 0.5 * spacing:
            continue
        if any(a <= centre <= b for a, b in taken):
            continue
        mask = np.zeros((height, width), bool)
        for item in cluster:
            index = item[4]
            mask[item[1] - top : item[3] - top, item[0] - x0 : item[2] - x0] |= (
                labels[item[1] : item[3], item[0] : item[2]] == index
            )
        fill = float(mask.mean())
        duration: Fraction | None = None
        # Quarter rest: thick zigzag 2–3 spacings tall, denser than a thin-stemmed 16th rest (~1.8 spacings, fill ~0.32).
        tall_zigzag = 1.7 * spacing <= height and fill >= 0.39 and width <= 0.8 * spacing
        if (2.2 * spacing <= height <= 3.6 * spacing or tall_zigzag) and 0.3 * spacing <= width <= 1.2 * spacing:
            duration = Fraction(1, 4)
        elif 0.85 * spacing <= height < 2.2 * spacing and 0.45 * spacing <= width <= 1.2 * spacing and fill < 0.6:
            # Eighth rest is ~1.1 spacings tall; sixteenth rest is 1.4–1.8 (stem slightly clipped by string lines).
            duration = BASE[1] if height < 1.35 * spacing else BASE[2]
            # A sixteenth rest ends in its thin stem, a smaller quarter rest in a hook.
            tail = [np.flatnonzero(row) for y, row in enumerate(mask) if y >= int(0.7 * height) and row.any() and not band[top + y, 0]]  # Stubs of string lines aside
            if duration == BASE[2] and fill >= 0.28 and max((float(np.ptp(columns)) + 1 for columns in tail), default=0.0) >= 0.35 * spacing:
                duration = Fraction(1, 4)
        if duration is not None:
            dots = _rest_dots(ink, x1, top + y0, spacing, taken)
            duration *= Fraction(7, 4) if dots > 1 else Fraction(3, 2) if dots else 1
            rests.append(Event(x=centre, duration=duration, rest=True, dots=dots))
            continue
        if 0.5 * spacing <= width <= 1.1 * spacing and 0.2 * spacing <= height <= 0.55 * spacing and fill >= 0.75:
            # Solid small rectangle: whole rest hangs below a line, half rest sits on a line.
            below_line = any(0 <= top + y0 - line <= 0.2 * spacing for line in staff.lines)
            rests.append(Event(x=centre, duration=Fraction(1, 1) if below_line else Fraction(1, 2), rest=True))
    return rests


def _touching(a: list[list[int]], b: list[list[int]], gap: int) -> bool:
    ax0, ay0 = min(item[0] for item in a), min(item[1] for item in a)
    ax1, ay1 = max(item[2] for item in a), max(item[3] for item in a)
    bx0, by0 = min(item[0] for item in b), min(item[1] for item in b)
    bx1, by1 = max(item[2] for item in b), max(item[3] for item in b)
    overlap = min(ax1, bx1) - max(ax0, bx0)
    if overlap < 0.3 * min(ax1 - ax0, bx1 - bx0):
        return False
    return max(ay0, by0) - min(ay1, by1) <= gap


def _rest_dots(ink: np.ndarray, right: int, top: int, spacing: float, taken: list[tuple[float, float]]) -> int:
    """Count augmentation dots to the upper-right of a rest."""
    near = int(round(0.8 * spacing))
    x0, x1 = right, right + near + int(round(0.5 * spacing))  # Room for a second dot, which stands right behind the first
    y0, y1 = max(0, top - int(round(0.3 * spacing))), top + int(round(0.9 * spacing))
    patch = ink[y0:y1, x0:x1]
    if patch.size == 0:
        return 0
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(patch, connectivity=8)
    dots: list[tuple[int, int]] = []
    for x, y, width, height, _area in sorted(stats[1:].tolist()):
        if x == 0 or x + width >= patch.shape[1] or y + height >= patch.shape[0]:
            continue
        if any(a <= x0 + x <= b for a, b in taken):
            continue
        if dots and not (x - dots[-1][0] <= 0.35 * spacing and abs(y - dots[-1][1]) <= 1) or not dots and x + width >= near:
            continue
        if 0.12 * spacing <= max(width, height) <= 0.4 * spacing and 0.6 <= width / max(1, height) <= 1.6:
            dots.append((x + width, y))
    return min(len(dots), 2)


def time_signature(
    ink: np.ndarray,
    staff,
    bars: tuple[int, int],
    reach: float = 5.0,
    tall: float = 0.4,
    start: int | None = None,
) -> tuple[Fraction | None, tuple[int, int] | None]:
    """Detect two stacked bold time-signature digits near the measure start; returns `(meter, x_span)`. Works on both TAB and standard staves.

    Bold strokes are 4–5 px thick, so a 2–3 px erosion wipes out staff lines, stems, and ordinary digits,
    leaving time signatures, solid noteheads, beams, and thick clef strokes. Cluster horizontally and pick
    a cluster with tall bold ink in both upper and lower halves within one-digit width.
    `tall`: minimum height per half in spacings (set higher on standard staves to reject solid noteheads).
    `start`: x after leading clef/key signature (so signatures after 4 sharps stay within reach).
    """
    spacing = staff.spacing
    left_bar = bars[0] if start is None else max(bars[0], start)
    y0 = max(0, int(staff.lines[0] - 0.8 * spacing))
    y1 = min(ink.shape[0], int(staff.lines[-1] + 0.8 * spacing) + 1)
    x0 = max(0, left_bar)
    x1 = min(ink.shape[1], int(left_bar + reach * spacing))
    region = ink[y0:y1, x0:x1]
    if region.size == 0:
        return None, None
    meter, span, score = _signature_in(region, staff, x0, y0, tall, x1 < ink.shape[1])
    if (bare := _without_ties(region, [line - y0 for line in staff.lines], spacing)) is not None:
        again = _signature_in(bare, staff, x0, y0, tall, x1 < ink.shape[1])
        # Only a different meter replaces the first reading, whose span may also cover the parentheses of a cautionary signature.
        if again[0] != meter and again[2] >= (_SURE_NUMBER if meter is None else score):
            meter, span = again[:2]
    return meter, span


def _signature_in(region: np.ndarray, staff, x0: int, y0: int, tall: float, cut: bool) -> tuple[Fraction | None, tuple[int, int] | None, float]:
    """Read the signature in `region` (top-left corner at `x0`, `y0`; `cut` when the image goes on to its right); returns `(meter, x_span, correlation of the weaker digit)`."""
    spacing = staff.spacing
    size = max(3, int(round(0.2 * spacing)))
    eroded = cv2.erode(region, cv2.getStructuringElement(cv2.MORPH_RECT, (size, size)))
    middle = (staff.lines[0] + staff.lines[-1]) / 2.0 - y0
    found = _signature_span(eroded, staff, y0, middle, size, tall)

    def upright() -> np.ndarray:
        return cv2.morphologyEx(eroded, cv2.MORPH_OPEN, np.ones((size, 1), np.uint8))

    # Erosion keeps only the thickest verticals, losing thin diagonals (left half of '4'); widen left/right when reading digits and take the largest blob per half.
    widen = (int(round(1.0 * spacing)), int(round(0.8 * spacing)))
    if found is None:
        # A thick flat tie from the previous measure crossing a cautionary (parenthesized) time signature survives erosion
        # and fuses parentheses, digits, and barline: retry after vertical opening to strip flat horizontals (first pass stays untouched).
        # Because parentheses hug both sides here, only expand by the erosion radius so parentheses are not read in.
        found = _signature_span(upright(), staff, y0, middle, size, tall, parens=True)
        widen = (size, size)

    def halves(left: int, right: int, fuller: bool = False) -> tuple[np.ndarray, np.ndarray]:
        columns = region[:, max(0, left - widen[0]) : min(region.shape[1], right + widen[1])].astype(bool)
        # Staff/string lines: erase only line pixels with no ink above or below, preserving crossing digit strokes.
        cleaned = columns.copy()
        reach = max(2, int(round(0.12 * spacing)))
        for line in staff.lines:
            row = int(round(line - y0))
            for r in range(max(0, row - 1), min(columns.shape[0], row + 2)):
                # `fuller`: keep rows beside a thin line, which hold only digit ink, e.g. the flat top of a '3' touching the first line.
                if fuller and columns[r].mean() < 0.6:
                    continue
                above = columns[max(0, row - reach - 1)]
                below = columns[min(columns.shape[0] - 1, row + reach + 1)]
                cleaned[r] &= above | below
        return cleaned[: int(middle)], cleaned[int(middle) :]

    def span(left: int, right: int) -> tuple[int, int]:
        return x0 + max(0, left - size), x0 + min(region.shape[1], right + size)

    # If the right edge of `reach` slices through the digit, the half-digit would be misread (e.g. 12/8 cut into 4/4); return None so callers can widen `reach`.
    if found is not None and found[1] >= region.shape[1] - 1 and cut:
        return None, None, 0.0
    if found is not None:
        upper, lower = halves(*found)
        if _stem_half(upper, spacing) or _stem_half(lower, spacing) or _stem_through(region[:, max(size, found[0] - size) : found[1] + size], middle):
            return None, None, 0.0
        beats, beat_type = _scored_number(upper, _NUMERATORS), _scored_number(lower, _DENOMINATORS)
        if beats is not None and beat_type is not None:
            # A digit whose top was erased along with the line resembles a '4', the only one without a top stroke: let the fuller cut correct it.
            again = (_scored_number(half, allowed) for half, allowed in zip(halves(*found, fuller=True), (_NUMERATORS, _DENOMINATORS)))
            beats, beat_type = (new if old[0] == 4 and new is not None and new[1] >= _SURE_NUMBER else old for old, new in zip((beats, beat_type), again))
        if widen != (size, size) and (beats is None or beat_type is None or min(beats[1], beat_type[1]) < _SURE_NUMBER):
            # A tie from the previous measure crossing the numerator can keep the span detectable while making OCR fail or score weakly ('2' -> '4'):
            # retry after stripping flat horizontals with a tighter crop and accept only if both digits read clearly.
            again = _signature_span(upright(), staff, y0, middle, size, tall, parens=True)
            if again is not None:
                widen = (size, size)
                upper, lower = halves(*again)
                clearer = _scored_number(upper, _NUMERATORS), _scored_number(lower, _DENOMINATORS)
                if None not in clearer and min(clearer[0][1], clearer[1][1]) >= _SURE_NUMBER:
                    beats, beat_type = clearer
        if beats is not None and beat_type is not None:
            return Meter(beats[0], beat_type[0]), span(*found), min(beats[1], beat_type[1])
    twelve = _signature_span(eroded, staff, y0, middle, size, tall, wide=True)
    if twelve is not None:
        upper, lower = halves(*twelve)
        # The wider numerator's bottom foot can bleed into the top rows of the lower half; skip `size` rows when reading the denominator.
        if _is_twelve(upper[max(0, int(staff.lines[0]) - y0) :]) and _read_number(lower[size:], _DENOMINATORS) == 8:
            return Meter(12, 8), span(*twelve), 1.0
    return None, span(*found) if found is not None else None, 0.0


def _without_ties(region: np.ndarray, lines: list[float], spacing: float) -> np.ndarray | None:
    """Erase tie arcs that enter from the left edge (the barline), following each one column by column across whatever it crosses;
    returns None when no arc comes in.

    Where the arc runs on its own the ink under its path is one thin vertical run: erase it. Where it crosses a digit stroke or a stem the
    run is longer: leave it alone and carry the path on in a straight line until the arc shows again.

    shortcut: an arc lying right on the crossbar of a '4' takes the crossbar with it and the signature stays unread; tell the two apart if such scores turn up.
    """
    ink = region.astype(bool).copy()
    height, width = ink.shape
    for line in lines:
        # Staff lines alone are not arcs; an arc riding on one sticks out of it.
        row = int(round(line))
        top, bottom = max(0, row - 1), min(height, row + 2)
        beside = ink[max(0, top - 1)] | ink[min(height - 1, bottom)]
        ink[top:bottom] &= beside
    thick, reach = 0.45 * spacing, int(round(spacing))
    # Start right after the barline (possibly thick or double).
    whole = np.flatnonzero(region[int(lines[0]) : int(lines[-1]) + 1, : reach].mean(axis=0) >= 0.9)
    first = int(whole[-1]) + 2 if whole.size else 0
    if first >= width:
        return None
    out = region.copy()
    crossed = False
    for start in _column_runs(ink[:, first]):
        if start[1] - start[0] > thick:
            continue
        xs, ys, runs = [first], [(start[0] + start[1] - 1) / 2.0], [start]
        for x in range(first + 1, width):
            if x - xs[-1] > 2 * reach:
                break
            recent = [index for index in range(len(xs)) if xs[index] >= xs[-1] - reach]
            slope = float(np.polyfit([xs[index] for index in recent], [ys[index] for index in recent], 1)[0]) if len(recent) >= 0.3 * spacing else 0.0
            expected = ys[-1] + slope * (x - xs[-1])
            found = min(_column_runs(ink[:, x]), key=lambda run: abs((run[0] + run[1] - 1) / 2.0 - expected), default=None)
            if found is None or found[1] - found[0] > thick or abs((found[0] + found[1] - 1) / 2.0 - expected) > 0.15 * spacing + 0.1 * (x - xs[-1]):
                continue
            xs.append(x)
            ys.append((found[0] + found[1] - 1) / 2.0)
            runs.append(found)
        if xs[-1] - first < 1.5 * spacing:
            continue
        crossed = True
        for x, (top, bottom) in zip(xs, runs):
            out[top:bottom, x] = 0
    return out if crossed else None


def _column_runs(column: np.ndarray) -> list[tuple[int, int]]:
    """Return the `(start, stop)` rows of each run of ink in one column."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], column.astype(np.int8), [0]))))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def _signature_span(bold: np.ndarray, staff, y0: int, middle: float, size: int, tall: float, parens: bool = False, wide: bool = False) -> tuple[int, int] | None:
    """Locate the time-signature cluster in the eroded image and return its horizontal span.

    `parens`: second-pass mode where parentheses may flank the signature (reject parenthesis clusters).
    `wide`: search only for wider two-digit numerators (e.g. 12/8).
    """
    spacing = staff.spacing
    bold = bold.copy()
    # Split numerator and denominator along the staff midline so digits touching a thick double barline do not fuse into one blob.
    row = int(round(middle))
    bold[max(0, row - 1) : row + 2] = 0
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(bold, connectivity=8)
    pieces = sorted(
        (int(x), int(y), int(x + w), int(y + h))
        for x, y, w, h, area in stats[1:]
        # Exclude tall narrow barlines.
        if area >= 3 and x > 1 and not (w <= 0.4 * spacing and h >= 1.6 * spacing)
    )
    clusters: list[list[tuple[int, int, int, int]]] = []
    for piece in pieces:
        if clusters and piece[0] <= max(item[2] for item in clusters[-1]) + size:
            clusters[-1].append(piece)
        else:
            clusters.append([piece])
    for cluster in clusters:
        left = min(item[0] for item in cluster)
        right = max(item[2] for item in cluster)
        upper = [item for item in cluster if (item[1] + item[3]) / 2.0 < middle]
        lower = [item for item in cluster if (item[1] + item[3]) / 2.0 >= middle]
        # Reject ultra-narrow clusters (fragmented barlines left 1–2 px wide after erosion).
        narrowest, widest = (1.2, 3.4) if wide else (0.3, 2.2)
        if not upper or not lower or not narrowest * spacing <= right - left <= widest * spacing:
            continue
        height = min(
            max(item[3] for item in half) - min(item[1] for item in half) for half in (upper, lower)
        )
        # The denominator fills the lower half down to the bottom staff line; an eighth note right after the barline (flag above, notehead below) falls short.
        reaches = max(item[3] for item in lower) >= staff.lines[-1] - y0 - 0.5 * spacing
        # On six strings the digits are no larger and stand in the middle; the numbers of a chord spread wider.
        if len(staff.lines) >= 6 and not reaches:
            reaches = all(1.2 * spacing <= abs(edge - middle) <= 1.7 * spacing for edge in (min(item[1] for item in upper), max(item[3] for item in lower)))
        # Numerator and denominator align vertically; an eighth note's flag sits >0.5 spacings right of its notehead.
        centre = [(min(item[0] for item in half) + max(item[2] for item in half)) / 2.0 for half in (upper, lower)]
        aligned = abs(centre[0] - centre[1]) <= 0.35 * spacing
        # Parentheses are thin (<0.6 spacings wide in the lower half); only check on the second pass because eroded TAB signatures can also leave thin stems.
        narrow = parens and max(item[2] for item in lower) - min(item[0] for item in lower) < 0.6 * spacing
        if height >= tall * spacing and reaches and aligned and not narrow:
            return left, right
    return None


def multirest_digits(image: np.ndarray, top: float, spacing: float, bars: tuple[int, int]) -> list[np.ndarray]:
    """Extract normalized glyph canvases for each bold digit of a multi-measure rest count above the staff (`top` = top staff line y)."""
    return [_fit_glyph(mask) for mask in _rest_digit_masks(image, top, spacing, bars)]


def _rest_digit_masks(image: np.ndarray, top: float, spacing: float, bars: tuple[int, int]) -> list[np.ndarray]:
    """Extract tightly cropped ink masks for each digit of a bold multirest count above the staff.

    In the band 0.3–6.0 spacings above `top`, components tall enough, not too wide, and retaining >=30%
    ink after eroding thin strokes are bold numerals (filtering thin measure numbers and tempo text).
    Ornamental '2'/'3' glyphs whose thin bridges break into two blobs are merged by horizontal overlap.
    """
    y0 = max(0, int(top - 6.0 * spacing))
    y1 = max(y0, int(top - 0.3 * spacing))
    region = (image[y0:y1, bars[0] : bars[1]] < 128).astype(np.uint8)
    if region.size == 0:
        return []
    size = max(2, int(round(0.15 * spacing)))
    bold = cv2.erode(region, np.ones((size, size), np.uint8))
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(region, connectivity=8)
    digits: list[tuple[int, int, list[int]]] = []
    for index in sorted(range(1, count), key=lambda index: int(stats[index][cv2.CC_STAT_LEFT])):
        x, y, w, h, _area = (int(value) for value in stats[index])
        piece = labels[y : y + h, x : x + w] == index
        if h < 0.8 * spacing or w > 2.5 * spacing:
            continue
        if bold[y : y + h, x : x + w][piece].sum() < 0.3 * piece.sum():
            continue
        if digits and min(x + w, digits[-1][1]) - x >= 0.5 * min(w, digits[-1][1] - digits[-1][0]):
            digits[-1] = (digits[-1][0], max(digits[-1][1], x + w), digits[-1][2] + [index])
        else:
            digits.append((x, x + w, [index]))
    masks = []
    for _x, _end, indices in digits:
        mask = np.isin(labels, indices)
        rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        masks.append(mask[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1])
    return masks


def rest_digits_cut(clean: np.ndarray, images: list[np.ndarray], top: float, spacing: float, bars: tuple[int, int]) -> bool:
    """Check whether the top of bold multirest digits was clipped by the score frame border:
    cleaned-image digits are <2.3 spacings tall (complete digits are ~2.5) and in over half of the raw
    frames (pure white outside the frame), the first non-white row already starts with a solid dark run
    (unclipped digits start softly anti-aliased)."""
    if max((mask.shape[0] for mask in _rest_digit_masks(clean, top, spacing, bars)), default=9 * spacing) >= 2.3 * spacing:
        return False
    y1 = max(0, int(top - 0.3 * spacing))
    hard = 0
    for image in images:
        region = image[:y1, bars[0] : bars[1]]
        rows = np.flatnonzero((region < 250).any(axis=1))
        hard += bool(rows.size and rows[0] > 0 and (region[rows[0]] < 128).sum() >= 0.5 * spacing)
    return 2 * hard > len(images)


@lru_cache(maxsize=1)
def _cut_bank() -> Bank:
    """Bold digit templates cropped by 0–35% from the top for matching top-clipped multirest numerals."""
    bank = []
    for label, template in _signature_bank():
        rows, columns = np.flatnonzero((template > 0).any(axis=1)), np.flatnonzero((template > 0).any(axis=0))
        glyph = template[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1] > 0
        bank.extend((label, _fit_glyph(glyph[cut:])) for cut in range(int(0.35 * len(glyph)) + 1))
    return tuple(bank)


def read_multirest(canvases: list[np.ndarray], learned: dict[str, np.ndarray] | None = None, cut: bool = False) -> int | None:
    """Read the measure count of a multi-measure rest from digit canvases.

    `learned`: per-digit averaged glyphs learned from known multirests in this piece (tried first).
    `cut`: top of digits was clipped, so hole counts are unreliable — match against `_cut_bank()` instead.
    """
    if not canvases:
        return None
    text = ""
    for canvas in canvases:
        # Learned glyphs only cover digits already seen in this piece; require a high score so unseen digits are not forced onto them.
        label, score = _best(canvas, list((learned or {}).items()))
        if score < 0.8:
            allowed = _by_holes(canvas)
            label, score = _best(canvas, list(_cut_bank()) if cut else [item for item in _signature_bank() if item[0] in allowed])
        if score < 0.4:
            return None
        text += label
    value = int(text)
    return value if 2 <= value <= 200 else None


def _by_holes(canvas: np.ndarray) -> str:
    """Pre-filter bold digit candidates by hole count and vertical position (ornamental 6/0/8/9 have close template correlations but distinct holes):
    2 holes -> 8; 1 tall hole -> 0, lower -> 6, upper -> 9, middle -> 4; 0 holes -> excludes 0, 6, 8."""
    padded = np.pad(~(canvas[1:19] > 0), 1, constant_values=True).astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(padded, connectivity=4)
    holes = [stats[index] for index in range(1, count) if index != labels[0, 0] and stats[index][cv2.CC_STAT_AREA] >= 10]
    if len(holes) != 1:
        return "8" if holes else "1234579"
    tall = holes[0][cv2.CC_STAT_HEIGHT] / 18.0
    middle = (holes[0][cv2.CC_STAT_TOP] - 1) / 18.0 + tall / 2.0
    return "0" if tall > 0.6 else "6" if middle > 0.6 else "9" if middle < 0.4 else "4"


def _best(canvas: np.ndarray, bank: list[tuple[str, np.ndarray]]) -> tuple[str, float]:
    best = ("", -1.0)
    for label, template in bank:
        score = _glyph_corr(canvas, template)
        if score > best[1]:
            best = (label, score)
    return best


def _stem_half(mask: np.ndarray, spacing: float) -> bool:
    """True if half of a candidate time signature is actually a stem: >=1.2 spacings of consecutive rows each containing one thin run (<=0.3 spacings).
    An eighth note on the middle line with a staccato dot mimics a stacked numerator/denominator, whereas bold digits have no long isolated thin stroke."""
    thin = [np.count_nonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))) == 1) == 1 and row.sum() <= 0.3 * spacing for row in mask]
    return max(_runs(np.array(thin)), default=0) >= 1.2 * spacing


def _stem_through(ink: np.ndarray, middle: float) -> bool:
    """True if a column of ink runs continuously from the midline to the top or bottom border (0.8 spacings outside the staff):
    indicates a stem with notehead/dot/flag, whereas time-signature digits stay inside the staff halves."""
    row = int(round(middle))
    return bool(ink[row:].all(axis=0).any() or ink[: row + 1].all(axis=0).any())


def _read_number(mask: np.ndarray, allowed) -> int | None:
    found = _scored_number(mask, allowed)
    return found[0] if found is not None else None


def _scored_number(mask: np.ndarray, allowed) -> tuple[int, float] | None:
    """Recognize one bold time-signature digit (single-digit values in `allowed`) and return `(value, correlation)`."""
    # The digit is the largest component (ignoring string stubs and stray letters); bridge 1–2 px erased line gaps vertically first.
    # Because the upper-right hook of '6' can detach from its body, also test the largest component plus comparably sized pieces and take the higher score.
    joined = cv2.dilate(mask.astype(np.uint8), np.ones((3, 1), np.uint8))
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(joined, connectivity=8)
    if count < 2:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = 1 + int(np.argmax(areas))
    pieces = [index + 1 for index, area in enumerate(areas) if area >= 0.15 * areas.max()]
    wanted = {str(value) for value in allowed if value < 10}
    bank = tuple(item for item in _signature_bank() if item[0] in wanted)
    best: tuple[str, float] | None = None
    for keep in ([largest], pieces):
        found = _best_digit(mask & np.isin(labels, keep), bank)
        if found is not None and (best is None or found[1] > best[1]):
            best = found
        if len(pieces) == 1:
            break
    if best is None or best[1] < 0.4:
        return None
    return int(best[0]), best[1]


def _is_twelve(mask: np.ndarray) -> bool:
    """Check if the numerator half (from the top staff line down) is a side-by-side bold '1' and '2'.

    Splits by columns because the thin top stroke of '2' overlaps the staff line and breaks after line erasure.
    Two-digit numerators in practice are 10, 11, 12, 13, 15, so restrict the second digit to "01235".
    """
    columns = mask.sum(axis=0) > 1
    edges = np.flatnonzero(np.diff(np.concatenate(([0], columns.astype(np.int8), [0]))))
    # A real digit spans at least half the height; shorter spans are staff-line stubs or stray fragments.
    spans = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if mask[:, a:b].any(axis=1).sum() >= 0.5 * mask.shape[0]]
    if len(spans) != 2:
        return False
    bank = tuple(item for item in _signature_bank() if item[0] in "01235")
    first, second = (_best_digit(mask[:, a:b], bank) for a, b in spans)
    return first is not None and second is not None and first[0] == "1" and second[0] == "2" and min(first[1], second[1]) >= 0.35


def _best_digit(mask: np.ndarray, bank) -> tuple[str, float] | None:
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or not bank:
        return None
    # Picking among a few allowed digits, take peak correlation directly (chamfer tie-breaking is tuned for thin '3'/'8' and hurts bold serif digits).
    canvas = _fit_glyph(mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1])
    scores: dict[str, float] = {}
    for label, template in bank:
        scores[label] = max(scores.get(label, -1.0), _glyph_corr(canvas, template))
    return max(scores.items(), key=lambda item: item[1])


@lru_cache(maxsize=1)
def _signature_bank() -> Bank:
    """Bold serif digit bank for time signatures (base digit bank plus bold serif fonts): load frozen `resources/glyphs.npz` when present, else render locally."""
    from video2score.glyphs import frozen_bank

    return frozen_bank("signature") or _signature_bank_from_fonts()


def _signature_bank_from_fonts() -> Bank:
    from video2score.tab import _tab_bank_from_fonts

    bank = [item for item in _tab_bank_from_fonts() if item[0].isdigit()]
    for name in ("timesbd.ttf", "georgiab.ttf", "cambriab.ttf", "BOOKOSB.TTF", "constanb.ttf", "DejaVuSerif-Bold.ttf"):
        for directory in _FONT_DIRS:
            path = directory / name
            if path.is_file():
                bank.extend(item for item in _render(path, "0123456789") if item[0].isdigit())
                break
    return tuple(bank)


def _apply_tuplets(ink: np.ndarray, events: list[Event], baseline: int, bars: tuple[int, int], spacing: float) -> None:
    """Detect tuplet brackets below the stem baseline (two aligned horizontal segments broken by a numeral) and scale enclosed events."""
    y0 = baseline + int(round(0.3 * spacing))
    y1 = min(ink.shape[0], baseline + int(round(2.6 * spacing)))
    if y1 <= y0:
        return
    region = ink[y0:y1]
    long = max(5, int(round(0.8 * spacing)))
    thin = cv2.morphologyEx(region, cv2.MORPH_OPEN, np.ones((1, max(5, int(round(0.35 * spacing)))), np.uint8))
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(thin, connectivity=8)
    segments = sorted(
        (int(x), int(y), int(x + w))
        for x, y, w, h, _a in stats[1:]
        if h <= max(3, 0.25 * spacing)
    )
    used = [False] * len(segments)
    for i, (ax0, ay, ax1) in enumerate(segments):
        if used[i]:
            continue
        for j in range(i + 1, len(segments)):
            bx0, by, bx1 = segments[j]
            gap = bx0 - ax1
            if used[j] or abs(by - ay) > max(2, 0.2 * spacing) or not 0.4 * spacing <= gap <= 2.5 * spacing:
                continue
            if min(ax1 - ax0, bx1 - bx0) < long and not all(_ticked(region, x, y, spacing) for x, y in ((ax0, ay), (bx1 - 1, by))):
                continue
            number = _tuplet_number(region, ax1, bx0, ay, spacing)
            if number is None:
                continue
            used[i] = used[j] = True
            _scale(events, ax0 - 0.4 * spacing, bx1 + 0.4 * spacing, number)
            break


def _ticked(region: np.ndarray, x: int, y: int, spacing: float) -> bool:
    """True if a bracket line ending at `x` turns up (or down) there: the stubs left beside the numeral of a narrow bracket are no longer than a stroke of it."""
    reach = max(3, int(round(0.2 * spacing)))
    return any(0 <= first and bool(region[first : first + reach, max(0, x - 1) : x + 2].any(axis=1).all()) for first in (y - reach, y + 1) if first + reach <= len(region))


def _tuplet_number(region: np.ndarray, x0: int, x1: int, y: int, spacing: float) -> int | None:
    """Read the numeral inside a tuplet bracket gap (defaults to 3 if unreadable); returns None if no digit-tall ink sits in the gap."""
    top = max(0, y - int(round(0.8 * spacing)))
    bottom = min(region.shape[0], y + int(round(0.8 * spacing)))
    patch = region[top:bottom, x0:x1].astype(bool)
    rows = np.flatnonzero(patch.any(axis=1))
    cols = np.flatnonzero(patch.any(axis=0))
    if rows.size == 0 or rows[-1] - rows[0] + 1 < 0.45 * spacing:
        return None
    crop = patch[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    digits = tuple(item for item in tab_bank() if item[0] in "35679")
    label, score, _margin = classify(_fit_glyph(crop), digits, narrow=False)
    if label is None or score < 0.45:
        return 3
    return int(label)


def _scale(events: list[Event], x0: float, x1: float, number: int) -> None:
    """Scale events inside `[x0, x1]` for an n-tuplet occupying `m` normal notes, where `m` is the largest power of 2 less than `n` (3->2, 5/6->4)."""
    normal = 1
    while normal * 2 < number:
        normal *= 2
    ratio = Fraction(normal, number)
    inside = [event for event in events if x0 <= event.x <= x1 and event.tuplet is None]
    for event in inside:
        event.tuplet = ratio
        event.duration *= ratio
    if inside:
        inside[0].tuplet_mark = "start"
        inside[-1].tuplet_mark = "stop" if len(inside) > 1 else "single"

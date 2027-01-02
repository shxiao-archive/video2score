"""Rhythm reader: extract note and rest durations from the standard 5-line staff (in staff+TAB scores).

Pipeline:
1. Detect stems: thin vertical lines longer than 1.8 Sp around the staff (excluding barlines).
2. Identify the notehead end vs. free end of each stem.
3. Classify solid vs. hollow noteheads: solid = quarter or shorter, hollow = half (unflagged stemless hollow = whole).
4. Count beams/flags at the free end along columns adjacent to the stem: 0 = quarter, 1 = eighth, 2 = 16th.
5. Detect augmentation dots to the right of each notehead.
6. Classify remaining isolated shapes as rests by geometry.

Durations use `Fraction` relative to a whole note (1): a quarter note is `1/4`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache

import cv2
import numpy as np

# Helpers moved to `rhythm_heads`; re-exported here to preserve existing import paths.
from video2score.rhythm_heads import (  # noqa: F401
    _RING_ANGLES, _RING_COS, _RING_SIN, _TILT, _TILT_COS, _TILT_SIN, _X_ARMS, _X_BEYOND, _X_GAPS, _accent, _accidental_box,
    _check_whole_heads, _crosses, _slit, _dot_past_flag, _dots, _fill_holes, _hollow_heads_on_stems, _join_flanks, _ledger_dot, _ledgered, _line_rows, _longest_true_run,
    _noteheads, _ring_score, _runs, _slashed_dot, _small_head, _staccato, _tip_dot, _touching_dot, _wedge, _without_foreign_dots,
    _x_head_center, _x_shaped,
)

from video2score.tidy import clusters

# Very dark ink threshold (out of 255), used when counting solid black beams.
_SOLID = 135
BASE = {0: Fraction(1, 4), 1: Fraction(1, 8), 2: Fraction(1, 16), 3: Fraction(1, 32)}
# Small X-heads cannot be sized directly, so check stem length: flagged normal notes have >= 3 Sp stems (~2.5 Sp for X-heads); shorter stems indicate grace notes.
_GRACE_STEM = 2.3


@dataclass
class Staff5:
    """Five lines of a standard staff (absolute y in the measure image)."""

    lines: tuple[float, ...]
    spacing: float

    @property
    def top(self) -> float:
        return self.lines[0]

    @property
    def bottom(self) -> float:
        return self.lines[-1]


@dataclass
class Event:
    """One rhythmic event: a note (with notehead position) or a rest."""

    x: float
    duration: Fraction
    rest: bool = False
    dots: int = 0
    beams: int = 0
    head_y: float | None = None
    hollow: bool = False
    tuplet: Fraction | None = None
    # Tuplet bracket endpoints: "start" or "stop".
    tuplet_mark: str | None = None
    # Staccato: small round dot on the notehead side opposite the stem.
    staccato: bool = False
    # Accent articulation on the side opposite the stem: "strong-accent" ("^"), "accent" (">"), or None.
    accent: str | None = None
    # Stem direction: True = up, False = down, None = unknown (stemless or TAB-only).
    stem_up: bool | None = None
    # Number of noteheads recognized on this stem (chord size), and their heights, top first (empty for a single notehead: see head_y).
    heads: int = 1
    head_ys: tuple[float, ...] = ()
    # Whether beamed to the next note; None if unknown (fallback to beat grouping when writing the score).
    beam_next: bool | None = None
    # Grace note with a small notehead and downward stem (upward grace notes are detected by `stem_event` and small TAB frets).
    small: bool = False
    # X dead-note head initially detected as hollow: the stem attaches to an X tip, so the true center lies 0.5 Sp further outward.
    crossed: bool = False
    # X-shaped notehead (dead note on the standard staff; TAB may still print a fret digit).
    x_head: bool = False
    # Slash printed in place of the frets (TAB-only scores): strike the previous chord again.
    strum: bool = False
    # Stem `(x, y0, y1)` converted to full-image coordinates after reading; used by `link_added` to test beaming with newly added notes.
    stem: tuple[int, int, int] | None = field(default=None, repr=False)
    notes: list = field(default_factory=list)

    @property
    def kind(self) -> str:
        return {
            Fraction(1, 1): "whole",
            Fraction(1, 2): "half",
            Fraction(1, 4): "quarter",
            Fraction(1, 8): "eighth",
            Fraction(1, 16): "16th",
            Fraction(1, 32): "32nd",
        }.get(self.base, "quarter")

    @property
    def base(self) -> Fraction:
        value = self.duration
        if self.tuplet:
            value /= self.tuplet
        return value / (Fraction(3, 2) if self.dots == 1 else Fraction(7, 4) if self.dots == 2 else 1)


def staff5(record: dict) -> Staff5 | None:
    top = float(record["staff_top"])
    lines = [top + float(value) for value in record["lines"]]
    start = 0
    for item in record["layout"]:
        count = int(item[0])
        group = lines[start : start + count]
        start += count
        is_staff = item[2] == "staff" if len(item) > 2 else count == 5
        if is_staff and count == 5:
            return Staff5(lines=tuple(group), spacing=(group[-1] - group[0]) / 4.0)
    return None


def read_staff_rhythm(
    image: np.ndarray,
    staff: Staff5,
    bars: tuple[int, int],
    limit: tuple[float, float] | None = None,
    thick: bool = False,
    reach: tuple[float, float] | None = None,
) -> list[Event]:
    """Read rhythm events from one measure of a 5-line staff. `limit` restricts vertical bounds (to avoid overlapping TAB).

    thick: True for originally tiny staves upscaled for recognition (small-staff survey mode), where 1 px strokes become 2–3 px relative to spacing.
    reach: maximum vertical bounds when expanding the default crop (+-4 Sp clipped by `limit`) if stems hit the border.
    When a stem's free end touches the top/bottom edge (clipped slanted beam on high notes, or tight page-view staff/TAB gap),
    expand that side by 1.5 Sp (clamped to `reach`) and re-read; also expand upward when nothing was found (stemless whole notes on 4 ledger lines),
    and downward when `limit` leaves < 2 Sp below the staff and stems extend downward or no events were found.
    """
    spacing = staff.spacing
    top = int(max(0, staff.top - 4.0 * spacing))
    bottom = int(min(image.shape[0], staff.bottom + 4.0 * spacing))
    if limit is not None:
        top = max(top, int(limit[0]))
        bottom = min(bottom, int(limit[1]))
    events, stems = _read_window(image, staff, bars, top, bottom, thick)
    if reach is None:
        return events
    edge = 0.3 * spacing
    upper, lower = top, bottom
    if (stems and min(y0 for _x, y0, _y1 in stems) <= edge) or not events:
        upper = int(max(0, reach[0], top - 1.5 * spacing))
    lowest = max((y1 for _x, _y0, y1 in stems), default=0)
    tight = bottom < staff.bottom + 2.0 * spacing and (lowest > staff.bottom + 0.5 * spacing - top or not events)
    if tight or (stems and lowest >= bottom - top - 1 - edge):
        lower = int(min(image.shape[0], reach[1], bottom + 1.5 * spacing))
    if upper < top or lower > bottom:
        top, bottom = min(upper, top), max(lower, bottom)
        if upper < staff.top - 5.0 * spacing and _ledger_stack(image, staff, bars):
            top = int(max(0, reach[0]))  # Heads above the 5th ledger line still stick out
        events, stems = _read_window(image, staff, bars, top, bottom, thick)
        # The stem of a big chord reaches down even further: its outer beam is still cut off.
        while (lower := int(min(image.shape[0], reach[1], bottom + 1.5 * spacing))) > bottom and max((y1 for _x, _y0, y1 in stems), default=0) >= bottom - top - 1 - edge:
            bottom = lower
            events, stems = _read_window(image, staff, bars, top, bottom, thick)
    return events


def _ledger_stack(image: np.ndarray, staff: Staff5, bars: tuple[int, int]) -> bool:
    """Return True if five ledger lines are stacked above the staff somewhere: the note on top of them is at least that high."""
    spacing = staff.spacing
    y, reach = staff.top - 5.0 * spacing, max(1, int(round(0.15 * spacing)))
    if y < reach:
        return False
    ink = (255 - image) >= 70
    for line in ink[int(round(y)) - reach : int(round(y)) + reach + 1, bars[0] : bars[1]]:
        edges = np.flatnonzero(np.diff(np.concatenate(([False], line, [False])).astype(np.int8)))
        for start, end in zip(edges[::2], edges[1::2]):
            if spacing <= end - start <= 2.5 * spacing and _ledgered(ink, (bars[0] + (start + end) / 2.0, y, False), list(staff.lines), spacing):
                return True
    return False


def _read_window(
    image: np.ndarray, staff: Staff5, bars: tuple[int, int], top: int, bottom: int, thick: bool
) -> tuple[list[Event], list[tuple[int, int, int]]]:
    """Read rhythm within the vertical window `[top, bottom)`. Returns events (with `head_y` in full-image coordinates) and stems (in window coordinates)."""
    spacing = staff.spacing
    darkness = (255 - image[top:bottom]).astype(np.int16)
    ink = _without_shadows(darkness, spacing)
    # Count beams on very dark ink only: beams are solid black, whereas gray background art could thicken one beam into two or three.
    solid = (255 - image[top:bottom]) >= _SOLID
    lines = [line - top for line in staff.lines]
    no_lines = _without_staff_lines(ink, lines, spacing)
    crisp = _without_soft_lines(ink, darkness, lines, spacing)
    left_bar, right_bar = bars
    stems = _stems(no_lines, spacing, left_bar, right_bar) if crisp is ink else _soft_stems(no_lines, spacing, left_bar, right_bar)
    # Fallback faint-stem pass for solid heads missing a stem: lower threshold on crisp staves, or vertical morphological closing on fuzzy staves.
    # Require >= 2.2 Sp length so diagonal rest strokes are not picked up.
    used = np.zeros_like(no_lines)
    if crisp is ink:
        legs: list[tuple[int, int, int]] = []
        faint_stems = _stems(_without_staff_lines(darkness >= 70, lines, spacing), spacing, left_bar, right_bar, legs)
        # One leg of a thin sharp or natural may break up at the normal threshold: the other one alone is not a stem, nor its bars a rest or dot.
        for (xa, ya0, ya1), (xb, yb0, yb1) in zip(legs[::2], legs[1::2]):
            alone = [stem for stem in stems if min(abs(stem[0] - xa), abs(stem[0] - xb)) <= 1 and stem[1] < max(ya1, yb1) and min(ya0, yb0) < stem[2]]
            if alone:
                stems = [stem for stem in stems if stem not in alone]
                side = int(round(0.4 * spacing))
                used[min(ya0, yb0) : max(ya1, yb1), max(0, xa - side) : xb + side + 1] = True
    else:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(round(0.3 * spacing)) | 1))
        faint_stems = _soft_stems(cv2.morphologyEx(no_lines.astype(np.uint8), cv2.MORPH_CLOSE, kernel), spacing, left_bar, right_bar)
        if thick:
            fainter = _soft_stems(_without_staff_lines(darkness >= 70, lines, spacing), spacing, left_bar, right_bar)
            faint_stems = sorted(faint_stems + [stem for stem in fainter if all(abs(stem[0] - x) > 0.25 * spacing for x, _y0, _y1 in faint_stems)])
    faint_stems = [stem for stem in faint_stems if stem[2] - stem[1] >= 2.2 * spacing]
    events: list[Event] = []
    # Detect noteheads on the raw ink image (with staff lines): erasing lines splits noteheads centered on a line, while disk opening strips thin lines automatically.
    # On clear staves a small head with a stroke on it is a grace note, which has a reading of its own; blurry strokes nibble at full-size heads too.
    heads = _noteheads(ink, spacing, left_bar, right_bar, soft=True, least=1.1 if crisp is ink else 0.8)
    if thick:
        # The thin stems of an enlarged small score fade before they reach their beam: the lower threshold follows them there, but not past the head at the other end,
        # where it would run on into a tie or a number.
        beams = cv2.erode(ink.astype(np.uint8), np.ones((max(2, int(round(0.3 * spacing))), 1), np.uint8)).astype(bool)

        def beamed(x: int, end: int, far: int) -> int:
            head = any(abs(hx - x) <= spacing and abs(hy - end) <= spacing for hx, hy, _hollow in heads)
            return far if not head and _beam_from(beams, x, far, spacing) else end

        for index, (x, y0, y1) in enumerate(stems):
            far = next((faint for faint in faint_stems if abs(faint[0] - x) <= 0.15 * spacing and faint[1] <= y0 and y1 <= faint[2]), None)
            if far is not None:
                stems[index] = (x, beamed(x, y0, far[1]), beamed(x, y1, far[2]))
    heads, stems = _drop_flag_heads(heads, _drop_flag_edges(ink, stems, lines, spacing), spacing)
    heads = _drop_beam_heads(ink, heads, stems, spacing, lines)
    if thick:
        faint_stems = _drop_sweeps(beams, heads, faint_stems, spacing)[1]
        heads, stems = _drop_sweeps(beams, heads, stems, spacing)
    heads = _join_flanks(darkness, _check_whole_heads(ink, heads, stems, lines, spacing), stems, spacing)
    # A stem with no head at either end may be cut off from it by something drawn over the stem: the lower threshold bridges the cut.
    for index, (x, y0, y1) in enumerate(stems):
        whole = next((faint for faint in faint_stems if abs(faint[0] - x) <= 0.15 * spacing and faint[1] <= y0 - spacing and y1 <= faint[2]), None)
        if whole is not None and not any(abs(hx - x) <= spacing and y0 - spacing <= hy <= y1 + spacing for hx, hy, _hollow in heads):
            stems[index] = (x, whole[1], y1)
    heads = sorted(heads + _hollow_heads_on_stems(ink, stems, heads, lines, spacing, thick))
    # Ledger lines are as pale as the staff lines: where those are lighter than ink, look for them at their own shade.
    pale = [float(np.median(darkness[max(0, int(round(line)) - 1) : int(round(line)) + 2].max(axis=0))) for line in lines if 0 <= line < darkness.shape[0]]
    light = max(pale, default=255.0) < 65
    ruled = darkness >= min(110.0, max(30.0, 0.6 * min(pale, default=255.0)))
    heads = [head for head in heads if _ledgered(ink, head, lines, spacing, hidden=True) or _ledgered(ruled, head, lines, spacing)]
    dot_ink = _without_foreign_dots(crisp, heads, lines, right_bar, spacing)
    for head in heads:
        event = _head_event(no_lines, crisp, head, stems, spacing, used, solid, lines, dot_ink, light) or _head_event(no_lines, crisp, head, faint_stems, spacing, used, solid, lines, dot_ink, light)
        if event is not None:
            events.append(event)
    if not events:
        # No noteheads found: check for a lone whole note whose thin top/bottom arcs broke at the standard threshold, verified with the ring check.
        faint_heads = [head for head in _noteheads(darkness >= 70, spacing, left_bar, right_bar) if head[2] and not any(abs(head[0] - x) <= 0.9 * spacing for x, _y0, _y1 in stems)]
        for head in _check_whole_heads(ink, faint_heads, stems, lines, spacing):
            if _ledgered(ink, head, lines, spacing):
                events.append(_head_event(no_lines, crisp, head, [], spacing, used, solid, lines))
    events = _without_accidentals(_merge_chords(events, spacing), spacing)
    line_rows = _line_rows(ink.shape[0], lines, spacing)
    for event in events:
        if event.stem is not None:
            # X-heads initially detected as hollow have their true center 0.5 Sp further outward.
            outward = (0.0, 0.5 if event.stem_up else -0.5) if event.crossed or event.hollow else (0.0,)
            event.x_head = any(_x_shaped(ink, line_rows, event.x, event.head_y + shift * spacing, spacing) for shift in outward)
            if not (event.hollow or event.x_head or event.beams) and _slit(darkness, event.x, event.head_y, spacing):
                event.hollow, event.duration = True, 2 * event.duration
    _link_beams(solid, events, spacing)
    graces = [stem for stem in stems if _small_head(ink, stem, spacing)]
    height, width = ink.shape
    linked = {id(second) for first, second in zip(events, events[1:]) if first.beam_next}
    for event in events:
        if event.stem is not None and event.x_head and event.beams and not event.beam_next and id(event) not in linked and 0 < event.stem[1] and event.stem[2] < height:
            event.small = event.stem[2] - event.stem[1] <= _GRACE_STEM * spacing
        if event.stem is not None and event.stem_up is False and event.beams and not event.x_head:
            # Downward-stemmed grace notes: rotating 180 degrees reduces them to the upward-stem `_small_head` check.
            x, y0, y1 = event.stem
            event.small = _small_head(ink[::-1, ::-1], (width - 1 - x, height - 1 - y1, height - 1 - y0), spacing, widest=1.05)
    rests = _rests(_without_staff_lines(ink, lines, spacing, spill=True) & crisp, lines, spacing, used, left_bar, right_bar, events, graces)
    if light:
        # Between pale staff lines the thin tail of a rest can be followed further down without picking up the lines; only a dot may run into its rest there.
        fuller = _rests(darkness >= 80, lines, spacing, used, left_bar, right_bar, events, graces)
        dotted = [rest for rest in rests if rest.dots]
        rests = dotted + [rest for rest in fuller if all(abs(rest.x - other.x) > 0.8 * spacing for other in dotted)]
    events.extend(rests)
    events.sort(key=lambda event: event.x)
    events = _drop_crowded_wholes(events, spacing)
    # Accent marks have faint thin strokes: detect with a lower darkness threshold; inside the staff, where only ">" is ever written, they stand free without its lines.
    faint = (255 - image[top:bottom]) >= 60
    bare = _without_staff_lines(faint, lines, spacing)
    for event in events:
        if not event.rest and event.head_y is not None and event.stem_up is not None:
            place = event.x, event.head_y, event.stem_up, spacing
            event.accent = _accent(faint, *place) or ("accent" if _accent(bare, *place) == "accent" else None)
    for event in events:
        if event.head_y is not None:
            event.head_y += top
            event.head_ys = tuple(y + top for y in event.head_ys)
    _apply_tuplets(no_lines, events, spacing, top, bars, lines, _without_staff_lines(ink, lines, spacing, ledgers=False))
    _bracketed_tuplets(image, staff, events, bars, bottom)
    for event in events:
        if event.stem is not None:
            x, y0, y1 = event.stem
            event.stem = (x, y0 + top, y1 + top)
    return events, stems


def _drop_crowded_wholes(events: list[Event], spacing: float) -> list[Event]:
    """Drop stemless whole notes sitting within 1 Sp horizontally of another sounding note (without merging into a chord):
    these are hollow artifacts from accidentals or grace notes, whereas genuine whole notes next to eighth notes or key signatures sit further apart."""
    sounding = [event for event in events if not event.rest]
    return [
        event
        for event in events
        if event.rest
        or event.duration != 1
        or event.stem is not None
        or not any(other is not event and abs(other.x - event.x) < spacing for other in sounding)
    ]


def _without_shadows(darkness: np.ndarray, spacing: float) -> np.ndarray:
    """Threshold ink (darkness >= 110) while stripping large mid-gray shadow blobs from video overlays
    (e.g., a hand shadow darkening half a measure whose edges mimic beams or noteheads). Pure black notes and staff lines survive intact.
    Large blobs are mid-gray regions surviving morphological opening with a 1.5 Sp disk (far larger than a notehead)."""
    ink = darkness >= 110
    middle = (ink & (darkness < 170)).astype(np.uint8)
    size = max(5, int(round(1.5 * spacing)) | 1)
    # Fast pre-check with the inscribed square kernel (much faster than an ellipse): most images have no shadows and exit immediately.
    inside = 2 * int(0.7 * (size // 2)) + 1
    if not cv2.erode(middle, np.ones((inside, inside), np.uint8)).any():
        return ink
    broad = cv2.morphologyEx(middle, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    if not broad.any():
        return ink
    # Include the 1–2 px fringe eroded by opening as part of the shadow.
    broad = cv2.dilate(broad, np.ones((3, 3), np.uint8)).astype(bool)
    return ink & ~(broad & (darkness < 170))


def _without_staff_lines(ink: np.ndarray, lines: list[float], spacing: float, spill: bool = False, ledgers: bool = True) -> np.ndarray:
    """Erase horizontal staff lines (only within narrow bands around line rows) and, with `ledgers`, ledger lines.
    `spill`: also the row beside a band when a soft line fills nearly its whole width, except where a stroke goes on."""
    mask = ink.astype(np.uint8)
    length = max(9, int(round(1.5 * spacing)))
    long_runs = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1)))
    band = np.zeros_like(mask)
    reach = max(1, int(round(0.08 * spacing)))
    for line in lines:
        row = int(round(line))
        band[max(0, row - reach) : row + reach + 1] = 1
        for beside, beyond in ((row - reach - 1, row - reach - 2), (row + reach + 1, row + reach + 2)) if spill else ():
            if 0 <= min(beside, beyond) and max(beside, beyond) < mask.shape[0] and long_runs[beside].mean() >= 0.8:
                band[beside] = 1 - mask[beyond]
    # Ledger lines: shorter horizontal runs at 1 Sp intervals outside the staff, erased only on those rows.
    ledger = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, int(round(1.1 * spacing))), 1))
    )
    for step in range(1, 5 if ledgers else 1):
        for row in (lines[0] - step * spacing, lines[-1] + step * spacing):
            row = int(round(row))
            if 0 <= row < mask.shape[0]:
                band[max(0, row - reach) : row + reach + 1] = 1
    cleaned = cv2.subtract(mask, (long_runs | ledger) & band)
    # Restore long vertical stems broken where they crossed erased staff lines.
    tall = max(9, int(round(1.2 * spacing)))
    vertical = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, tall)))
    return (cleaned | vertical).astype(bool)


def _without_soft_lines(ink: np.ndarray, darkness: np.ndarray, lines: Sequence[float], spacing: float) -> np.ndarray:
    """Clean thick, fuzzy staff lines (from upscaled small staves) whose 3–4 gray rows hover around the ink threshold and mimic flags or dots.
    On such rows, drop pixels not significantly darker than the row median while keeping black noteheads, beams, and flags crossing the line."""
    out = ink
    reach = max(1, int(round(0.15 * spacing)))
    for line in lines:
        rows = slice(max(0, int(round(line)) - reach), int(round(line)) + reach + 1)
        usual = np.median(darkness[rows], axis=1, keepdims=True) if darkness[rows].size else np.zeros((1, 1))
        if (usual >= 80).sum() < 3 or usual.max() >= 200:
            continue
        out = out.copy() if out is ink else out
        out[rows] &= darkness[rows] >= usual + 40
    return out


def _stems(ink: np.ndarray, spacing: float, left_bar: int, right_bar: int, legs: list[tuple[int, int, int]] | None = None) -> list[tuple[int, int, int]]:
    """Detect thin vertical stems as `(x, y0, y1)`, excluding barlines, playback cursors, and accidental verticals (collected in `legs`)."""
    tall = max(9, int(round(1.8 * spacing)))
    vertical = cv2.morphologyEx(
        ink.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, tall))
    )
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(vertical, connectivity=8)
    stems: list[tuple[int, int, int]] = []
    for index in range(1, count):
        x, y, width, height, _area = (int(value) for value in stats[index])
        if width > max(4, 0.35 * spacing):
            # An accidental vertical touching a stem can widen the component up to 0.5 Sp: keep the full-height columns as the stem
            # if at least one-third of rows are stem-only (rejects clef curves or thick background bars that stay wide top to bottom).
            # Chord heads stacked in thirds form one tall blob beside the stem, up to a head wide.
            shape = labels[y : y + height, x : x + width] == index
            full = np.flatnonzero(shape.sum(axis=0) >= 0.9 * height)
            if not full.size or full[-1] - full[0] + 1 > max(3, 0.25 * spacing):
                continue
            stack = 0.9 * spacing <= width <= 1.7 * spacing and min(full[0], width - 1 - full[-1]) <= 0.15 * spacing
            if width > 0.5 * spacing and not stack or 3 * int((shape.sum(axis=1) <= full.size + stack).sum()) < height:
                continue
            x, width = x + int(full[0]), int(full[-1] - full[0] + 1)
        centre = x + width // 2
        if abs(centre - left_bar) < 0.5 * spacing or abs(centre - right_bar) < 0.5 * spacing:
            continue
        stems.append((centre, y, y + height))
    stems.sort()
    # Playback cursor: multiple long collinear segments (>= 2.5 Sp each) covering >= 60% of the window height (interrupted by noteheads/lines).
    cursor: set[int] = set()
    for index, (x, _y0, _y1) in enumerate(stems):
        column = [other for other, (ox, _a, _b) in enumerate(stems) if abs(ox - x) <= 2 and stems[other][2] - stems[other][1] >= 2.5 * spacing]
        covered = sum(stems[other][2] - stems[other][1] for other in column)
        if len(column) >= 2 and covered >= 0.6 * ink.shape[0]:
            cursor.update(column)
    stems = [stem for index, stem in enumerate(stems) if index not in cursor]
    # Sharps and naturals: pairs of closely spaced (< 0.6 Sp) moderate-height verticals.
    pairs: list[tuple[int, int]] = []
    for i in range(len(stems) - 1):
        (xa, ya0, ya1), (xb, yb0, yb1) = stems[i], stems[i + 1]
        # Bold natural signs can space verticals 0.6–0.72 Sp apart, shifted consistently (left higher, right lower).
        slips = sorted((yb0 - ya0, yb1 - ya1))
        wide = xb - xa <= 0.72 * spacing and 0.35 * spacing <= slips[0] and slips[1] <= 0.9 * spacing
        if (xb - xa < 0.6 * spacing or wide) and max(ya1 - ya0, yb1 - yb0) < 3.2 * spacing:
            overlap = min(ya1, yb1) - max(ya0, yb0)
            if overlap > 0.5 * min(ya1 - ya0, yb1 - yb0):
                pairs.append((abs(ya0 - yb0) + abs(ya1 - yb1), i))
    # A stem right next to a sharp can be equally close: greedily pair the most vertically aligned adjacent verticals first,
    # and reject mismatches > 2.0 Sp total endpoint offset (e.g., one surviving accidental leg next to a much taller stem).
    pairs = [pair for pair in pairs if pair[0] <= 2.0 * spacing]
    accidental: set[int] = set()
    for _apart, i in sorted(pairs):
        if accidental.isdisjoint((i, i + 1)):
            accidental.update((i, i + 1))
    if legs is not None:
        legs.extend(stems[index] for index in sorted(accidental))
    return [stem for index, stem in enumerate(stems) if index not in accidental]


def _soft_stems(ink: np.ndarray, spacing: float, left_bar: int, right_bar: int) -> list[tuple[int, int, int]]:
    """Merge split double-edge stems on fuzzy staves (<= 0.25 Sp apart, closer than accidental verticals) back into a single stem."""
    stems = _stems(ink, spacing, left_bar, right_bar)
    for index in range(len(stems) - 1, 0, -1):
        (xa, ya0, ya1), (xb, yb0, yb1) = stems[index - 1 : index + 1]
        if xb - xa <= 0.25 * spacing and min(ya1, yb1) - max(ya0, yb0) > 0.5 * min(ya1 - ya0, yb1 - yb0):
            stems[index - 1 : index + 1] = [((xa + xb) // 2, min(ya0, yb0), max(ya1, yb1))]
    return stems


def _beam_from(thick: np.ndarray, x: int, end: int, spacing: float, drift: float = 0.6) -> bool:
    """Return True if continuous thick ink extends 0.3–1.6 Sp left or right from stem end `(x, end)` (long beam, unlike flags or neighboring noteheads).
    `drift`: maximum vertical rise/fall of a slanted beam across that span in Sp."""
    y0, y1 = max(0, int(end - drift * spacing)), int(end + drift * spacing) + 1
    near, far = int(round(0.3 * spacing)), int(round(1.6 * spacing))
    return any(
        0 <= side.start and side.stop <= thick.shape[1] and bool(thick[y0:y1, side].any(axis=0).all())
        for side in (slice(x + near, x + far), slice(x - far, x - near))
    )


def _drop_flag_heads(
    heads: list[tuple[float, float, bool]], stems: list[tuple[int, int, int]], spacing: float
) -> tuple[list[tuple[float, float, bool]], list[tuple[int, int, int]]]:
    """Remove false noteheads and false stems caused by thick double flags on bold downward stems:
    when a true head sits at the top-right of a downward stem, blobs within 2.2 Sp of the free end on the same side are flags
    (real chord heads stay >= 2.5 Sp from the free end), and vertical strokes 0.8–1.5 Sp to the right within the stem span are flag outer edges."""
    fake_heads: set[tuple[float, float, bool]] = set()
    fake_stems: set[tuple[int, int, int]] = set()
    for x, y0, y1 in stems:
        beside = [head for head in heads if 0.2 * spacing <= head[0] - x <= spacing]
        flags = [head for head in beside if head[1] >= y0 + 1.5 * spacing and 0 <= y1 - head[1] <= 2.2 * spacing]
        # A head at the bottom-left indicates an upward stem (where a top blob is a beam and blobs to the right belong to the next note).
        upward = any(0.2 * spacing <= x - head[0] <= spacing and abs(head[1] - y1) <= 0.6 * spacing for head in heads)
        if flags and not upward and any(abs(head[1] - y0) <= 0.6 * spacing for head in beside):
            fake_heads.update(flags)
            fake_stems.update(stem for stem in stems if 0.8 * spacing <= stem[0] - x <= 1.5 * spacing and y0 <= stem[1] and stem[2] <= y1)
        elif upward:
            # The flag of an upward stem hangs inside the stem's span as well; unlike a neighbor's stem it carries no head at either end.
            fake_stems.update(
                (sx, s0, s1) for sx, s0, s1 in stems
                if 0.8 * spacing <= sx - x <= 1.5 * spacing and y0 + spacing <= s0 and s1 <= y1
                and not any(abs(hx - sx) <= spacing and min(abs(hy - s0), abs(hy - s1)) <= 0.6 * spacing for hx, hy, _hollow in heads)
            )
    return [head for head in heads if head not in fake_heads], [stem for stem in stems if stem not in fake_stems]


def _drop_flag_edges(ink: np.ndarray, stems: list[tuple[int, int, int]], lines: Sequence[float], spacing: float) -> list[tuple[int, int, int]]:
    """Remove the outer edge of the flags on a downward stem with an X head, which `_drop_flag_heads` cannot see: a vertical stroke 0.8-1.5 Sp to the right
    that curls up toward the X and ends at least 1 Sp above the stem's tip."""
    edges = {
        (x, y0, other)
        for x, y0, y1 in stems
        for other in stems
        if 0.8 * spacing <= other[0] - x <= 1.5 * spacing and y0 - 0.5 * spacing <= other[1] and other[2] <= y1 - spacing
    }
    rows = _line_rows(ink.shape[0], list(lines), spacing) if edges else None
    fake = {other for x, y0, other in edges if _x_shaped(ink, rows, x + 0.6 * spacing, y0 - 0.25 * spacing, spacing)}
    return [stem for stem in stems if stem not in fake]


def _drop_sweeps(
    beams: np.ndarray, heads: list[tuple[float, float, bool]], stems: list[tuple[int, int, int]], spacing: float
) -> tuple[list[tuple[float, float, bool]], list[tuple[int, int, int]]]:
    """In an enlarged small score a thin stem can fade and leave its bold flag: replace a flag's sweep that passes for an upward stem, with the flag's foot as its head, by the downward stem it belongs to.
    An upward stem rises far above its top head and a downward one hangs on the head's left: a stroke starting beside the right of a head is that head's flag,
    ending where the real stem ends. The end of a beam beside the top of an upward stem can look the same: `beams` (thick ink, see `_beam_from`) tells them apart."""
    fake_heads: set[tuple[float, float, bool]] = set()
    fake_stems: set[tuple[int, int, int]] = set()
    real: list[tuple[int, int, int]] = []
    for x, y0, y1 in stems:
        left = [head for head in heads if 0.3 * spacing <= x - head[0] <= 0.9 * spacing]
        top = next((head for head in left if abs(head[1] - y0) <= 0.7 * spacing), None)
        foot = next((head for head in left if y1 - 0.6 * spacing <= head[1] <= y1 + spacing), None)
        if top is None or foot is None or foot[1] - top[1] < 1.8 * spacing or _beam_from(beams, x, y0, spacing):
            continue
        fake_heads.add(foot)
        fake_stems.add((x, y0, y1))
        if not any(0 < top[0] - stem[0] <= 0.8 * spacing and stem[1] <= top[1] + 0.6 * spacing and stem[2] >= foot[1] for stem in stems):
            real.append((int(round(top[0] - 0.4 * spacing)), int(top[1]), int(round(foot[1] + 0.5 * spacing))))
    return [head for head in heads if head not in fake_heads], sorted([stem for stem in stems if stem not in fake_stems] + real)


def _drop_beam_heads(
    ink: np.ndarray,
    heads: list[tuple[float, float, bool]],
    stems: list[tuple[int, int, int]],
    spacing: float,
    lines: Sequence[float] = (),
) -> list[tuple[float, float, bool]]:
    """Filter out thick beam segments and fractional (secondary) beams mistaken for noteheads.
    When both ends of a stem carry candidate heads >= 2.5 Sp apart, drop the one connected horizontally to thick beam ink."""
    thick = cv2.erode(ink.astype(np.uint8), np.ones((max(2, int(round(0.3 * spacing))), 1), np.uint8)).astype(bool)

    def on_beam(cx: float, cy: float) -> bool:
        y0, y1 = max(0, int(cy - 0.5 * spacing)), int(cy + 0.5 * spacing) + 1
        for sign in (-1, 1):
            # A beam runs on without a gap, or well past one left by something light drawn over it; an accidental stands clear of the head and is soon over.
            for reach in ((0.7, 1.6), (1.0, 3.0)):
                ends = sorted(int(round(cx + sign * step * spacing)) for step in reach)
                columns = [c for c in range(ends[0], ends[1] + 1) if 0 <= c < ink.shape[1]]
                if columns and all(thick[y0:y1, c].any() for c in columns):
                    return True
        return False

    drop: set[int] = set()
    for x, y0, y1 in stems:
        mine = [i for i, (hx, hy, _h) in enumerate(heads) if abs(hx - x) <= 0.9 * spacing and y0 - 0.6 * spacing <= hy <= y1 + 0.6 * spacing]
        if len(mine) == 1 and y0 <= 0.3 * spacing and heads[mine[0]][1] > y0 + 2.5 * spacing and on_beam(*heads[mine[0]][:2]):
            # Stem extends past the top edge (very high notehead cropped out) with only a beam at the bottom: drop the beam blob.
            drop.add(mine[0])
        if len(mine) < 2:
            continue
        ys = [heads[i][1] for i in mine]
        span = max(ys) - min(ys)
        if span < 1.5 * spacing:
            continue
        for i in mine:
            hx, hy, _hollow = heads[i]
            if any(_a_second(heads[i], heads[j], x, spacing) for j in mine):
                continue  # The thick ink beside it is the other note of the second
            # On downward stems, a fractional secondary beam sits on the same side as the notehead near the primary beam: check its nearest stem end.
            end = min((y0, y1), key=lambda y: abs(y - hy))
            free = y0 + y1 - end
            if min(abs(y - free) for y in ys) > 2.5 * spacing and _beam_from(thick, x, free, spacing, drift=1.0):
                # The far end carries a beam and no head, so this end holds the chord: thick ink here is the head itself plus an adjoining tie or ledger line.
                continue
            # X-notehead stems are shorter (~2 Sp between ends), so only drop blobs tightly hugging the beamed end.
            near = abs(end - hy) <= (1.9 if span >= 2.5 * spacing else 1.3) * spacing
            if (span >= 2.5 * spacing and on_beam(hx, hy)) or (near and _beam_from(thick, x, end, spacing)):
                drop.add(i)
        if len(drop & set(mine)) == len(mine):
            drop -= set(mine)
    # Fractional 16th-note beams in mixed 8th/16th groups sit mid-stem on the opposite side of the stem and mimic noteheads
    # (real noteheads sit at a stem end, and chord heads sit on the same side of the stem).
    for x, y0, y1 in stems:
        mine = [i for i, (hx, hy, _h) in enumerate(heads) if i not in drop and abs(hx - x) <= 0.9 * spacing and y0 - 0.6 * spacing <= hy <= y1 + 0.6 * spacing]
        # Thick staff lines touching a head can extend the stem measurement up to ~0.7 Sp past the head center; fractional beams stay >= 0.9 Sp from both ends.
        ends = [i for i in mine if min(abs(heads[i][1] - y0), abs(heads[i][1] - y1)) <= 0.75 * spacing]
        for i in mine:
            if i in ends:
                continue
            hx, hy, hollow = heads[i]
            if any(_a_second(heads[i], heads[j], x, spacing) for j in mine):
                continue
            # Preserve heads cleanly attached to an adjacent stem (e.g., when a preceding note's double-flag edge looks like a nearby stem).
            if any(0.3 * spacing <= abs(ox - hx) <= 0.9 * spacing and abs(hy - (oy1 if ox > hx else oy0)) <= 0.6 * spacing for ox, oy0, oy1 in stems if ox != x):
                continue
            if any((hx - x) * (heads[j][0] - x) < 0 and abs(hy - heads[j][1]) >= 1.0 * spacing for j in ends) and not any((hx - x) * (heads[j][0] - x) > 0 for j in ends):
                drop.add(i)
            elif not ends and not hollow and y1 - y0 <= 5.0 * spacing:
                # No end heads yet (true head is an undetected X dead note): a mid-stem solid blob can only be a fractional beam.
                drop.add(i)
        # When the true head is an undetected X, drop blobs near the beamed end if the opposite end matches an X-head.
        for end, other, side in ((y0, y1, -1), (y1, y0, 1)):
            # Chord notes above an X keep a stem's length from the beam.
            fake = [i for i in mine if i not in drop and abs(heads[i][1] - end) < min(abs(heads[i][1] - other), 2.0 * spacing)]
            if fake and _beam_from(thick, x, end, spacing):
                if _x_shaped(ink, _line_rows(ink.shape[0], list(lines), spacing), x + side * 0.6 * spacing, other - side * 0.25 * spacing, spacing):
                    drop.update(fake)
    return [head for i, head in enumerate(heads) if i not in drop]


def _head_event(
    ink: np.ndarray,
    original: np.ndarray,
    head: tuple[float, float, bool],
    stems: list[tuple[int, int, int]],
    spacing: float,
    used: np.ndarray,
    solid: np.ndarray | None = None,
    lines: Sequence[float] = (),
    dot_ink: np.ndarray | None = None,
    light: bool = False,
) -> Event | None:
    """Build an Event from one notehead: match its stem, count beams/flags, and detect dots/staccato.
    `lines`: y-coordinates of the 5 staff lines; `light`: they are too pale to leave ink, so a dot may lie on one. `dot_ink`: ink mask with foreign dots erased, used only for augmentation dots."""
    head_x, head_y, hollow = head
    middle = lines[2] if lines else None
    crossed = False
    stem = None
    # When two stems are adjacent, prefer standard side placement (stem-up on right, stem-down on left):
    # thick double flags on upscaled small staves can form a vertical edge slightly closer to the head center than the true stem.
    def rank(candidate: tuple[int, int, int]) -> tuple[bool, float]:
        x, y0, y1 = candidate
        up = abs(head_y - y1) < abs(head_y - y0)
        return ((x >= head_x) != up, abs(x - head_x))

    for x, y0, y1 in stems:
        if abs(x - head_x) > 0.9 * spacing:
            continue
        if y0 - 0.6 * spacing <= head_y <= y1 + 0.6 * spacing:
            if stem is None or rank((x, y0, y1)) < rank(stem):
                stem = (x, y0, y1)
    # Solid noteheads must have a stem; stemless solid blobs are sharp crossings or thick slur segments.
    if stem is None and not hollow:
        return None
    # Detect dots on `original`/`dot_ink` (with staff lines): erasing lines can sever flag tips into false isolated dots.
    dots = _dots(original if dot_ink is None else dot_ink, head_x, head_y, spacing, () if light else lines) or _slashed_dot(ink, head_x, head_y, spacing)
    half_w = int(round(0.8 * spacing))
    used[
        max(0, int(head_y - 0.7 * spacing)) : int(head_y + 0.7 * spacing),
        max(0, int(head_x - half_w)) : int(head_x + half_w),
    ] = True
    if stem is None:
        base = Fraction(1, 1) if hollow else Fraction(1, 4)
        beams = 0
    else:
        x, y0, y1 = stem
        used[y0:y1, max(0, x - 2) : x + 3] = True
        # Notehead near the bottom of the stem -> stem-up (free end at top).
        stem_up = abs(head_y - y1) < abs(head_y - y0)
        if middle is not None and y1 - y0 > 5.0 * spacing and min(abs(head_y - y0), abs(head_y - y1)) > 1.5 * spacing:
            # Overlong vertical with notehead mid-stem: stem merged with a full-height playback cursor; infer direction from staff position (middle line and above = down).
            stem_up = head_y > middle + 0.1 * spacing
        beam_ink = solid if solid is not None else original
        free_end = y0 if stem_up else y1
        beams = _count_beams(beam_ink, x, free_end, stem_up, spacing, flags_ink=original, head_y=head_y)
        if not beams and not hollow and lines:
            # A dead voice's X at that end of the stem: the chord hangs the other way round.
            side = 1 if stem_up else -1
            if _x_shaped(original, _line_rows(original.shape[0], list(lines), spacing), x + side * 0.6 * spacing, free_end - side * 0.25 * spacing, spacing):
                stem_up, free_end = not stem_up, y0 + y1 - free_end
                beams = _count_beams(beam_ink, x, free_end, stem_up, spacing, flags_ink=original, head_y=head_y)
        if beams and not dots and stem_up and lines:
            # A standalone upward flag curves down-right, pushing an augmentation dot ~0.5 Sp further right.
            dots = _dot_past_flag(original if dot_ink is None else dot_ink, x, head_x, head_y, spacing, lines)
        if beams == 1 and not hollow and (outer := _past_beam_gap(original, x, free_end, -1 if stem_up else 1, spacing)) != free_end:
            # Accept the extended stem end only if recounting reveals a second beam (avoids background bars).
            if _count_beams(beam_ink, x, outer, stem_up, spacing, flags_ink=original, head_y=head_y) == 2:
                beams = 2
                stem = (x, outer, y1) if stem_up else (x, y0, outer)
        if beams <= 1 and not hollow:
            # Handle a 1–2 row white gap between stem tip and beam (interior notes of a beamed group).
            beam = _beam_beyond(beam_ink, x, free_end, stem_up, spacing)
            count = _count_beams(beam_ink, x, beam, stem_up, spacing, flags_ink=original, head_y=head_y) if beam is not None else 0
            # Even when count == 1, extending the stem to the beam's outer edge keeps `_link_beams` aligned; or it may uncover an outer beam.
            if beam is not None and count >= beams:
                stem = (x, beam, y1) if stem_up else (x, y0, beam)
                beams = count
        # Hollow noteheads never carry beams or flags: such hits are X dead-note heads mistaken for hollow rings.
        if hollow and beams >= 1:
            hollow = False
            crossed = True
        base = Fraction(1, 2) if hollow else BASE.get(min(beams, 3), Fraction(1, 4))
    duration = base * (Fraction(3, 2) if dots == 1 else Fraction(7, 4) if dots >= 2 else 1)
    staccato = stem is not None and (_staccato(ink, head_x, head_y, stem_up, spacing) or _tip_dot(ink, stem[0], stem[1] if stem_up else stem[2], stem_up, spacing))
    return Event(
        x=head_x,
        duration=duration,
        dots=dots,
        beams=beams,
        head_y=head_y,
        hollow=hollow,
        staccato=staccato,
        stem_up=stem_up if stem is not None else None,
        stem=stem,
        crossed=crossed,
    )


def _link_beams(solid: np.ndarray, events: list[Event], spacing: float) -> None:
    """Detect beaming between adjacent same-direction stemmed notes by checking for continuous thick black ink along the line joining their free stem ends."""
    notes = sorted((event for event in events if not event.rest), key=lambda event: event.x)
    for event in notes:
        event.beam_next = False if event.stem is not None else None
    # Require vertically thick ink (~0.3 Sp) so thin staff lines running alongside a beam are not mistaken for a beam.
    thick = max(2, int(round(0.3 * spacing)))
    heavy = cv2.erode(solid.astype(np.uint8), np.ones((thick, 1), np.uint8)).astype(bool)
    # Steeply slanted beam starts can be only 3–4 rows thick at one stem tip (missed by `_count_beams`); use a lighter erosion when one end has 0 beams.
    light = cv2.erode(solid.astype(np.uint8), np.ones((3, 1), np.uint8)).astype(bool)
    arrival = None  # Where a beam found by `_beam_runs` meets the stem of `first`, whose own tip is hidden
    for first, second in zip(notes, notes[1:]):
        tip, arrival = arrival, None
        if first.stem is None or second.stem is None or first.stem_up != second.stem_up:
            continue
        if first.beams < 1 and second.beams < 1:
            continue
        if (first.beams < 1 or second.beams < 1) and (first.hollow or second.hollow):
            continue
        solid = heavy if first.beams >= 1 and second.beams >= 1 else light
        # Primary beam centerline sits ~0.25 Sp inward from the stem's free end.
        inward = 0.25 * spacing
        (xa, ya0, ya1), (xb, yb0, yb1) = first.stem, second.stem
        ya = tip if tip is not None else ya0 + inward if first.stem_up else ya1 - inward
        yb = yb0 + inward if second.stem_up else yb1 - inward
        reach = max(1, int(round(0.3 * spacing)))
        hits = total = 0
        for t in np.linspace(0.15, 0.85, 12):
            x = int(round(xa + t * (xb - xa)))
            y = int(round(ya + t * (yb - ya)))
            if not 0 <= x < solid.shape[1]:
                continue
            total += 1
            hits += bool(solid[max(0, y - reach) : y + reach + 1, x].any())
        first.beam_next = total > 0 and hits >= 0.8 * total
        if not first.beam_next and second.beams < 1 <= first.beams:
            arrival = _beam_runs(light, xa, ya, xb, spacing)
            first.beam_next = arrival is not None
        if first.beam_next:
            # Any beamed note is at least an eighth note: upgrade an endpoint whose beam count read as 0.
            for event in (first, second):
                if event.beams < 1:
                    event.beams = 1
                    event.duration = Fraction(1, 8) * (Fraction(3, 2) if event.dots == 1 else Fraction(7, 4) if event.dots >= 2 else 1)


def _beam_runs(ink: np.ndarray, x: int, y: float, end: int, spacing: float) -> float | None:
    """Follow a straight beam from the stem end `(x, y)` to the right: if it runs at least half way to the next note's stem at `end`
    (and at least 1.6 Sp: a flag ends after ~1.1 Sp), return its height at that stem. Something drawn over the far end of a beam hides it together with the tip of that stem.
    A stem in between belongs to a head not read yet (an X), where the beam may end."""
    near = int(round(0.3 * spacing))
    between = ink[:, x + near : max(x + near, end - near)].astype(np.uint8)
    if not between.size or cv2.erode(between, np.ones((int(round(1.5 * spacing)), 1), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0).any():
        return None
    ink = ink & (ink.mean(axis=1, keepdims=True) < 0.5)  # no staff lines
    band = cv2.dilate(ink.astype(np.uint8), np.ones((2 * near + 1, 1), np.uint8))
    columns = np.arange(x + near, min(ink.shape[1], x + int(round(max(1.6 * spacing, 0.5 * (end - x))))))
    if not columns.size:
        return None
    slopes = np.linspace(-0.5, 0.5, 11)
    filled = np.array([band[np.clip(np.round(y + slope * (columns - x)).astype(int), 0, len(ink) - 1), columns].mean() for slope in slopes])
    return y + float(np.median(slopes[filled == filled.max()])) * (end - x) if filled.max() >= 0.85 else None


def link_added(image: np.ndarray, events: list[Event], added: list[Event], spacing: float) -> None:
    """Test beaming between TAB-supplemented notes (X dead-note heads from `stem_event`) and their immediate neighbors, leaving existing beam links untouched."""
    notes = sorted((event for event in [*events, *added] if not event.rest), key=lambda event: event.x)
    solid = (255 - image) >= _SOLID
    for first, second in zip(notes, notes[1:]):
        if any(event is first or event is second for event in added) and first.stem is not None and second.stem is not None and first.stem_up == second.stem_up:
            kept = second.beam_next
            _link_beams(solid, [first, second], spacing)
            second.beam_next = kept
            # Failing to observe a beam does not prove unlinked (occluded/cropped heads can invert stem direction): leave None for beat-based grouping.
            first.beam_next = first.beam_next or None


def _a_second(first: tuple[float, float], second: tuple[float, float], x: float, spacing: float) -> bool:
    """Return True if two heads lie half a space apart on opposite sides of the stem at `x`: the two notes of a second."""
    return (first[0] < x) != (second[0] < x) and 0.35 * spacing <= abs(first[1] - second[1]) <= 0.65 * spacing and abs(first[0] - second[0]) <= 1.5 * spacing


def _displaced(events: list[Event], spacing: float) -> list[Event]:
    """Chord heads moved to the far side of their stem because a neighbor a second away holds the normal side."""
    aside = []
    for event in events:
        chord = [other for other in events if event.stem and other.stem == event.stem]
        if any(_a_second((event.x, event.head_y), (other.x, other.head_y), event.stem[0], spacing) for other in chord):
            _x, y0, y1 = event.stem
            up = min(other.head_y for other in chord) - y0 > y1 - max(other.head_y for other in chord)
            if (event.x > event.stem[0]) == up:
                aside.append(event)
    return aside


def _merge_chords(events: list[Event], spacing: float) -> list[Event]:
    """Merge noteheads sharing a stem (within 0.5 Sp horizontally, or a second apart on either side of it) into a single chord Event."""
    aside = _displaced(events, spacing)
    merged = _merge_columns([event for event in events if not any(event is other for other in aside)], spacing)
    for head in aside:
        chord = next((event for event in merged if event.stem == head.stem), None)
        if chord is None:
            merged = sorted((*merged, head), key=lambda item: item.x)
            continue
        chord.head_ys = tuple(sorted((*(chord.head_ys or (chord.head_y,)), head.head_y)))
        chord.heads += 1
    return merged


def _merge_columns(events: list[Event], spacing: float) -> list[Event]:
    """Merge noteheads standing above one another on one stem."""
    merged: list[Event] = []
    for event in sorted(events, key=lambda item: item.x):
        if merged and abs(event.x - merged[-1].x) < 0.5 * spacing:
            mine, other = event.stem, merged[-1].stem
            if mine and other and (mine[1] > other[2] or other[1] > mine[2]) and mine[2] - mine[1] > other[2] - other[1]:
                # Disjoint stacked stems: the shorter one is a vertical stroke from a chord symbol above the staff.
                merged[-1] = event
            elif mine and mine == other and _on_free_end(merged[-1], event, spacing):
                merged[-1] = event
            elif mine and mine == other and ((event.duration, event.stem_up) == (merged[-1].duration, merged[-1].stem_up) or _wide_chord(merged[-1], event, spacing)):
                # Record chord height using the head at the stem root (matching how hollow chords are measured) so tied chords compare consistently.
                up = event.stem_up if event.stem_up == merged[-1].stem_up else event.x < mine[0]
                foot = max(merged[-1], event, key=lambda head: head.head_y if up else -head.head_y)
                foot.heads = merged[-1].heads + 1
                foot.head_ys = tuple(sorted((*(merged[-1].head_ys or (merged[-1].head_y,)), event.head_y)))
                merged[-1] = foot
            continue
        if merged and _on_flag(merged[-1], event, spacing):
            if not merged[-1].beams and not merged[-1].hollow:
                # Stem broke at the flag root so `_count_beams` missed it: that blob is the flag.
                merged[-1].beams, merged[-1].duration = 1, merged[-1].duration / 2
            continue
        merged.append(event)
    return merged


def _without_accidentals(events: list[Event], spacing: float) -> list[Event]:
    """Drop the lone "head" with a stroke of an accidental's length (<= 2.7 Sp) that stands closer to a chord than any note could (< 1.3 Sp), its stroke beside the chord's long stem."""
    def beside(event: Event, chord: Event) -> bool:
        if event.stem is None or chord.stem is None or event.heads > 1 or chord.heads < 2 or not 0 < chord.x - event.x < 1.3 * spacing:
            return False
        length, stem = event.stem[2] - event.stem[1], chord.stem[2] - chord.stem[1]
        return length <= 2.7 * spacing and stem >= 2 * length and chord.stem[1] <= event.stem[1] and event.stem[2] <= chord.stem[2]

    return [event for index, event in enumerate(events) if not any(beside(event, chord) for chord in events[index + 1 : index + 3])]


def _wide_chord(first: Event, second: Event, spacing: float) -> bool:
    """Return True if two heads on one stem form a chord so wide that the inner head sits past mid-stem and was read with the opposite stem direction:
    aligned in one column, equally hollow, the root head in standard placement, and over 2 Sp of stem beyond the inner head (a stacked beam stub sits closer to the free end)."""
    x, y0, y1 = first.stem
    up = first.x < x
    inner, root = sorted((first, second), key=lambda head: head.head_y if up else -head.head_y)
    return (
        abs(first.x - second.x) < 0.2 * spacing
        and first.hollow == second.hollow
        and root.stem_up == up != inner.stem_up
        and abs(inner.head_y - (y0 if up else y1)) > 2.0 * spacing
    )


def _on_free_end(blob: Event, note: Event, spacing: float) -> bool:
    """Return True if two heads share one stem and `blob` is a flag-root artifact: `note` has standard stem placement and `blob` sits within 1.5 Sp of its free end (real chord heads stay > 2 Sp away)."""
    x, y0, y1 = note.stem
    return (x >= note.x) == note.stem_up and abs(blob.head_y - (y0 if note.stem_up else y1)) <= 1.5 * spacing


def _on_flag(note: Event, other: Event, spacing: float) -> bool:
    """Return True if `other` is a false head on `note`'s flag or beam tip: `note` has an upward stem with its head at bottom-left,
    and `other` sits either at the top of the same stem or on a flag stroke ~1 Sp to the right (too close horizontally for a distinct notehead)."""
    if note.stem is None or other.stem is None or note.head_y is None or other.head_y is None:
        return False
    (x, y0, y1), (other_x, other_y0, other_y1) = note.stem, other.stem
    if note.x >= x or abs(y1 - note.head_y) > 0.7 * spacing:
        return False
    if abs(other_x - x) <= 2:
        return y1 - other.head_y > 1.5 * spacing
    return other.x - note.x < 1.2 * spacing and other_x - x <= 1.1 * spacing and other_y0 - y0 >= 0.8 * spacing and other_y1 <= y1 + 0.3 * spacing


def _beam_beyond(ink: np.ndarray, x: int, free_end: int, stem_up: bool, spacing: float) -> int | None:
    """Find a beam separated from `free_end` by a <= 0.25 Sp white gap (0.3–0.7 Sp thick on both sides of the stem) and return its outer edge row.
    For one-sided beams (group endpoints), verify it extends continuously for 1.5 Sp so flags or nearby text are not matched."""
    offset = max(3, int(round(0.35 * spacing)))
    gap, thick = max(2, int(round(0.25 * spacing))), 0.7 * spacing
    edges = []
    for column in (x - offset, x + offset):
        if not 1 <= column < ink.shape[1] - 1:
            continue
        rows = range(free_end, -1, -1) if stem_up else range(free_end, ink.shape[0])
        profile = [bool(ink[row, column - 1 : column + 2].all()) for row in rows[: gap + int(thick) + 3]]
        start = next((index for index, value in enumerate(profile[: gap + 1]) if value), None)
        if start is None:
            continue
        length = next((index for index, value in enumerate(profile[start:]) if not value), None)
        if length is not None and length < max(3, 0.3 * spacing):
            continue  # Staff line
        if length is None or length > thick:
            return None
        edges.append(rows[start + length - 1])
    if not edges or max(edges) - min(edges) > 0.5 * spacing:
        return None
    if len(edges) == 1:
        heavy = cv2.erode(ink.astype(np.uint8), np.ones((max(2, int(round(0.3 * spacing))), 1), np.uint8)).astype(bool)
        if not _beam_from(heavy, x, edges[0], spacing, drift=1.2):
            return None
    return min(edges) if stem_up else max(edges) + 1


def _count_beams(
    ink: np.ndarray,
    x: int,
    free_end: int,
    stem_up: bool,
    spacing: float,
    flags_ink: np.ndarray | None = None,
    head_y: float | None = None,
) -> int:
    """Count beams or flags near the free end of a stem by probing columns on both sides.

    Uses raw ink (with staff lines) because beams overlapping a staff line get split by line removal.
    Each beam is ~0.45 Sp thick with a ~0.25 Sp gap; merged runs bridged by a staff line are converted by length, while 1–2 px staff lines are ignored.
    `head_y`: notehead center, used to cap search depth on short stems under slanted beams (unless stem < 1.2 Sp, which indicates a stem broken by background).
    """
    # Thin flags can start up to 1.9 Sp from the free end in some fonts, so extend the search window when one flag is already found.
    span, flag_span = int(round(1.8 * spacing)), int(round(2.2 * spacing))
    if head_y is not None and abs(head_y - free_end) >= 1.2 * spacing:
        clear = int(abs(head_y - free_end) - 0.6 * spacing)
        span, flag_span = min(span, clear), min(flag_span, clear)
    if stem_up:
        rows = slice(max(0, free_end - 2), min(ink.shape[0], free_end + span))
        flag_rows = slice(rows.start, min(ink.shape[0], free_end + flag_span))
    else:
        rows = slice(max(0, free_end - span), min(ink.shape[0], free_end + 3))
        flag_rows = slice(max(0, free_end - flag_span), rows.stop)
    offset = max(3, int(round(0.35 * spacing)))
    unit = 0.7 * spacing
    extra = int(round(0.6 * spacing))
    if head_y is not None:
        extra = max(0, min(extra, int(abs(head_y - free_end) - 0.6 * spacing) - span))
    tail = slice(rows.start, min(ink.shape[0], rows.stop + extra)) if stem_up else slice(max(0, rows.start - extra), rows.stop)

    def beams_in(profile: np.ndarray) -> int:
        return sum(max(1, int(round((length + 0.25 * spacing) / unit))) for length in _runs(profile) if length >= max(3, 0.3 * spacing))

    thick = cv2.erode(ink.astype(np.uint8), np.ones((max(2, int(round(0.3 * spacing))), 1), np.uint8))
    beamed = False
    best = 0
    # At the endpoints of a slanted beam group, the column closest to the stem can be thin: probe one step further out if 0 beams were found.
    for columns in ((x - offset, x + offset), (x - 2 * offset, x + 2 * offset)):
        for column in columns:
            if not 0 <= column < ink.shape[1]:
                continue
            profile = ink[rows, max(0, column - 1) : column + 2].all(axis=1)
            count = beams_in(profile)
            if count:
                # Background ink can lengthen the stem past its beam: look for the beam at the first ink of this column, not at the stem tip.
                first = rows.start + int(np.flatnonzero(profile)[0 if stem_up else -1])
                if _beam_from(thick, x, first, spacing):
                    beamed = True
                elif column < x and not beams_in(profile[: int(spacing) + 2] if stem_up else profile[-int(spacing) - 3 :]):
                    continue  # Flags hang to the right of their stem: with nothing at the stem's end this is the tail of the previous note's flag
            if count == 2 and profile[-1 if stem_up else 0]:
                # A slanted 3rd beam (32nd note) can clip the window edge: follow the run to its end before counting.
                longer = ink[tail, max(0, column - 1) : column + 2].all(axis=1)
                longer = longer if stem_up else longer[::-1]
                blank = np.flatnonzero(~longer[len(profile) :])
                count = min(3, beams_in(longer[: len(profile) + int(blank[0])])) if blank.size else count
            if count > 1 and beamed:
                # Inner beams meet the stem at full thickness; the upright of an accidental beside it is joined by a thin staff line at most.
                beside = x + (offset // 2 if column > x else -(offset // 2))
                count = max(1, min(count, beams_in(ink[tail, max(0, beside - 1) : beside + 2].all(axis=1))))
            best = max(best, count)
        if best:
            break
    # A beamed stem carries no flags either.
    if best > 1 or best and beamed:
        return best
    # Closely spaced thin double flags may register as a single thick run: recount using stem-connected thin flag strokes and take the max.
    fine = flags_ink if flags_ink is not None else ink
    flags = _flag_count(fine, x, rows, offset, spacing, stem_up)
    if flags == 1 and not beamed:
        flags = max(flags, _flag_count(fine, x, flag_rows, offset, spacing, stem_up))
    return max(best, flags) if best else flags


def _flag_count(ink: np.ndarray, x: int, rows: slice, offset: int, spacing: float, stem_up: bool) -> int:
    # Standalone flags curve thin to the right of the stem (rarely 3 columns thick), so count vertical runs in one column to the right
    # restricted to components connected to the stem (excluding nearby slide slashes or accidentals), using standard-threshold `flags_ink` for anti-aliased strokes.
    column = x + offset
    if not 0 <= column < ink.shape[1]:
        return 0
    window = ink[rows, max(0, x - 1) : column + 2].astype(np.uint8)
    count, labels, _stats, _centroids = cv2.connectedComponentsWithStats(window, connectivity=8)
    stem = set(np.unique(labels[:, : min(3, labels.shape[1])])) - {0}
    attached = np.isin(labels[:, column - max(0, x - 1)], list(stem))
    runs = [length for length in _runs(attached) if length >= max(3, 0.2 * spacing)]
    if stem_up and len(runs) >= 2:
        tops = rows.start + np.flatnonzero(attached & ~np.append(False, attached[:-1]))
        if _slash_from_tip(ink, column, int(tops[0]), rows.start, spacing) or _slash_across(ink, column, int(tops[-1]), spacing):
            runs.pop()
    return min(len(runs), 3)


def _slash_from_tip(ink: np.ndarray, column: int, row: int, tip: int, spacing: float) -> bool:
    """Detect an upward-right slide-in slash touching the top of an upward stem:
    tracing 0.5 Sp rightward from `(row, column)`, the upper ink edge rises above the stem tip `tip` (flags only curve downward)."""
    start = row
    for x in range(column + 1, min(ink.shape[1], column + 1 + int(round(0.5 * spacing)))):
        near = np.flatnonzero(ink[max(0, row - 2) : row + 1, x])
        if not near.size:
            return False
        row = max(0, row - 2) + int(near[0])
    return row < tip and start - row >= 0.3 * spacing


def _slash_across(ink: np.ndarray, column: int, row: int, spacing: float) -> bool:
    """Detect an upward-right slide-in slash that crosses the flag of an upward stem below its tip:
    tracing 0.3 Sp rightward from `(row, column)`, the upper ink edge of the lowest stroke climbs (that of a second flag only curves downward)."""
    start = row
    for x in range(column + 1, min(ink.shape[1], column + 1 + int(round(0.3 * spacing)))):
        near = np.flatnonzero(ink[max(0, row - 2) : row + 2, x])
        if not near.size:
            return False
        row = max(0, row - 2) + int(near[0])
    return start - row >= 0.2 * spacing


def _rests(
    ink: np.ndarray,
    lines: list[float],
    spacing: float,
    used: np.ndarray,
    left_bar: int,
    right_bar: int,
    events: list[Event],
    graces: Sequence[tuple[int, int, int]] = (),
) -> list[Event]:
    """Classify unattached ink blobs as rests by shape. `graces` lists grace-note stems (small head + slashed flag mimics a 16th rest).

    - Whole / half rest: solid rectangle (~1 Sp wide × 0.5 Sp tall); hanging below line 4 = whole, sitting on line 3 = half.
    - Quarter rest: vertical zigzag ~2.5–3 Sp tall.
    - 8th / 16th / 32nd rest: diagonal slash with 1, 2, or 3 knobs (~1.5–2.5 Sp for 8th/16th, ~3.6 Sp for 32nd).
    """
    linked = {id(second) for first, second in zip(events, events[1:]) if first.beam_next}
    flagged = [event.stem for event in events if event.stem is not None and event.beams and not event.beam_next and id(event) not in linked]
    free = _without_flags(ink & ~used, flagged, spacing)
    # The slash through a grace note's flag goes with the note: its loose end is no dot of the rest before it.
    for x, y0, y1 in graces:
        free[y0:y1, max(0, x - int(round(spacing))) : x] = False
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=8)
    # Strip 1–2 px leftover staff-line slivers before joining vertically split rest pieces so they do not widen a rest.
    thin = max(2, int(round(0.12 * spacing)))
    flat = [index for index in range(1, count) if stats[index][cv2.CC_STAT_HEIGHT] <= thin and stats[index][cv2.CC_STAT_WIDTH] >= 3 * stats[index][cv2.CC_STAT_HEIGHT]]
    if flat:
        free = free & ~np.isin(labels, flat)
        count, labels, stats, _centroids = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=8)
    count, labels, stats = _join_cut_pieces(count, labels, stats, max(3, int(round(0.2 * spacing))))
    top, bottom = lines[0], lines[-1]
    rests: list[Event] = []
    line_rows = {int(round(line)) + offset for line in lines for offset in (-1, 0, 1)}
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        # Measure width excluding staff-line rows so residual line stubs touching a rest do not inflate its width.
        mask = labels[y : y + height, x : x + width] == index
        keep = [row for row in range(height) if y + row not in line_rows]
        columns = np.flatnonzero(mask[keep].any(axis=0)) if keep else np.array([], int)
        # Nor does a one-row whisker of background sticking out sideways.
        body = np.flatnonzero(mask[keep].sum(axis=0) > 1) if keep else columns
        if body.size and columns.size and columns[-1] - columns[0] - body[-1] + body[0] >= 0.25 * spacing:
            columns = body
        if columns.size and columns[-1] - columns[0] + 1 < width:
            x, width = x + int(columns[0]), int(columns[-1] - columns[0] + 1)
        centre_x = x + width / 2.0
        if centre_x <= left_bar + 0.8 * spacing or centre_x >= right_bar - 0.3 * spacing:
            continue
        # Exclude blobs adjacent to notes: dots/slur fragments, accidentals within 1.8 Sp left, and line-severed flags within 1.6 Sp right.
        gaps = [(centre_x - event.x) / spacing for event in events]
        # A grace note and its accidental are smaller and stand closer: a rest right before one is told from the accidental by its slash.
        near = [-1.1 if event.stem in graces and _leans_left(mask) else -1.5 for event in events]
        if any(least < gap < 1.6 for least, gap in zip(near, gaps)):
            continue
        # Bold standalone flags can extend > 1.6 Sp past the notehead when severed by line removal: reject blobs within 1 Sp right of a flagged stem inside its y-span.
        if any(0 < x - stem_x <= spacing and y0 <= y and y + height <= y1 for stem_x, y0, y1 in flagged):
            continue
        # 16th rests are wider than accidentals and show 2 knobs, allowing slightly tighter spacing (-1.8 to -1.5 Sp) before the next note.
        crowded = any(-1.8 < gap <= -1.5 for gap in gaps)
        if y + height < top - 0.5 * spacing or y > bottom + 0.5 * spacing:
            continue
        if any(x <= stem_x < x + width and y <= y1 and y0 <= y + height for stem_x, y0, y1 in graces):
            continue
        fill = area / max(1, width * height)
        sixteenth = 2.2 * spacing <= height < 3.1 * spacing and 1.2 * spacing <= width <= 1.75 * spacing and fill < 0.42
        zigzag = False
        # Narrow-font 16th rests (1.0–1.2 Sp wide): require sparse fill, >= 2 knobs, and a monotonically left-leaning right edge to separate from quarter rests.
        if 2.2 * spacing <= height < 3.1 * spacing and 1.0 * spacing <= width < 1.2 * spacing and fill < 0.4:
            shape = labels[y : y + height, x : x + width] == index
            sixteenth = _knobs(shape, spacing) >= 2 and _leans_left(shape)
        elif sixteenth:
            # Bold quarter rests can also be wide and sparse with zigzag peaks mimicking knobs: check if the right edge zigzags outward instead of leaning left.
            shape = labels[y : y + height, x : x + width] == index
            zigzag = _zigzag(shape) and not _leans_left(shape)
            sixteenth = not zigzag
        # 32nd rest: one extra knob and ~1 Sp taller than a 16th rest; often sits tightly inside a beamed group.
        body = np.array([row for row in range(height) if y + row not in line_rows and mask[row].any()], int)
        thirty_second = 3.2 * spacing <= height <= 4.2 * spacing and 1.1 * spacing <= width <= 1.9 * spacing and fill < 0.42
        thirty_second = thirty_second and _three_knobs(labels[y + body, x : x + width] == index, body, spacing)
        if crowded and not thirty_second and not (sixteenth and _knobs(labels[y : y + height, x : x + width] == index, spacing) >= 2):
            continue
        if thirty_second:
            rests.append(_rest(free, x, y, width, height, spacing, centre_x, Fraction(1, 32)))
            continue
        if 0.8 * spacing <= width <= 1.6 * spacing and 0.3 * spacing <= height <= 0.7 * spacing and fill >= 0.7:
            centre_y = y + height / 2.0
            # Hanging below line 4 (2nd from top) = whole rest; sitting on line 3 = half rest.
            whole = centre_y < lines[1] + 0.5 * spacing
            rests.append(_rest(free, x, y, width, height, spacing, centre_x, Fraction(1, 1) if whole else Fraction(1, 2)))
            continue
        # 16th rests reach ~2.5 Sp tall (up to 1.65 × 3 Sp in MuseScore) with lower fill (< 0.42 vs. >= 0.45 for quarter rests): classify by knob count.
        if sixteenth:
            knobs = _knobs(labels[y : y + height, x : x + width] == index, spacing)
            # Oversized blobs without 2 knobs are grace notes merged with background lines.
            if knobs >= 2 or (height < 2.85 * spacing and width <= 1.5 * spacing):
                duration = Fraction(1, 16) if knobs >= 2 else Fraction(1, 8)
                rests.append(_rest(free, x, y, width, height, spacing, centre_x, duration))
                continue
        if 2.2 * spacing <= height <= 3.4 * spacing and 0.5 * spacing <= width <= (1.45 if zigzag else 1.3) * spacing:
            # Reject naturals/sharps (long verticals on both left and right sides) that sit > 1.5 Sp from the next note (e.g., before an undetected X-head).
            # A flat stands on its left edge alone.
            box, side = labels[y : y + height, x : x + width] == index, max(1, width // 3)
            runs = [max(_longest_true_run(column) for column in part.T) for part in (box[:, :side], box[:, -side:])]
            if min(runs) >= 0.6 * height or runs[0] >= 0.9 * height:
                continue
            rests.append(_rest(free, x, y, width, height, spacing, centre_x, Fraction(1, 4)))
            continue
        # Some scores print rests at ~65% normal font size (quarter ~1.75 Sp, eighth ~1.2 Sp, width ~0.65 Sp): require exact staff-center placement to avoid false hits.
        shape = labels[y : y + height, x : x + width] == index
        small = 0.5 * spacing <= width <= 0.9 * spacing and fill < 0.55 and abs(y + height / 2.0 - lines[2]) <= 0.4 * spacing
        if small and 1.5 * spacing <= height < 2.2 * spacing and _zigzag(shape):
            rests.append(_rest(free, x, y, width, height, spacing, centre_x, Fraction(1, 4)))
            continue
        if small and 1.0 * spacing <= height < 1.3 * spacing and _hooked_slash(shape, spacing):
            rests.append(_rest(free, x, y, width, height, spacing, centre_x, Fraction(1, 8)))
            continue
        # Bold rests are slightly wider and denser; equally wide sparse blobs are slide slashes merged with text.
        if 1.3 * spacing <= height <= 2.6 * spacing and 0.5 * spacing <= width <= (1.5 if fill >= 0.3 else 1.4) * spacing and fill < 0.55:
            knobs = _knobs(shape, spacing)
            if knobs >= 1:
                rests.append(_rest(free, x, y, width, height, spacing, centre_x, BASE[min(knobs, 3)]))
    # Beams join notes shorter than a quarter: what looks like a longer rest under one is a stack of accidentals before a chord.
    return [rest for rest in rests if rest.duration < Fraction(1, 4) or not _beam_across(ink, rest.x, spacing)]


def _beam_across(ink: np.ndarray, x: float, spacing: float) -> bool:
    """True if a beam runs past the column `x` for at least 1 Sp on both sides."""
    left, right = int(round(x - spacing)), int(round(x + spacing)) + 1
    if left < 0 or right > ink.shape[1]:
        return False
    heavy = cv2.erode(ink[:, left:right].astype(np.uint8), np.ones((max(2, int(round(0.3 * spacing))), 1), np.uint8))
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(heavy, connectivity=8)
    return any(
        stats[index][cv2.CC_STAT_WIDTH] == right - left and (labels == index).sum(axis=0).max() <= 0.5 * spacing for index in range(1, count)
    )


def _without_flags(ink: np.ndarray, flagged: Sequence[tuple[int, int, int]], spacing: float) -> np.ndarray:
    """Part a rest from the lone flag it touches: a blob starting at a flagged stem and reaching farther right than a flag does (~1.1 Sp)
    is cut where its left part joins the rest over the fewest rows, and the flag is dropped."""
    out = ink
    for x, y0, y1 in flagged:
        _count, labels, stats, _centroids = cv2.connectedComponentsWithStats(out.astype(np.uint8), connectivity=8)
        for index in np.unique(labels[y0:y1, x + 1 : x + 2 + int(round(0.4 * spacing))]):
            left, _top, width, _height, _area = stats[index]
            if index == 0 or left <= x or left + width - x <= 1.6 * spacing:
                continue
            blob = np.pad(labels == index, ((1, 1), (0, 0)))
            beside = blob[:-2] | blob[1:-1] | blob[2:]
            columns = range(x + int(round(0.7 * spacing)), x + int(round(1.4 * spacing)))
            joint = {column: int((blob[1:-1, column] & beside[:, column + 1]).sum()) for column in columns}
            cut = min(columns, key=lambda column: joint[column])
            if joint[cut] <= 0.5 * spacing:
                out = out.copy() if out is ink else out
                out[:, : cut + 1] &= ~blob[1:-1, : cut + 1]
    return out


def _rest(
    ink: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    spacing: float,
    centre_x: float,
    duration: Fraction,
) -> Event:
    """Build a rest Event and check for 1 or 2 augmentation dots within 1.5 Sp to the right in the upper half (or mid-height for quarter rests; GP dots reach 1.3 Sp)."""
    x0, x1 = x + width, x + width + int(round(1.5 * spacing))
    y0, y1 = max(0, y - int(round(0.4 * spacing))), y + max(int(round(0.8 * spacing)), height // 2 + int(round(0.35 * spacing)))

    def points(x1: int) -> list[tuple[int, int, int, int]]:
        patch = ink[y0:y1, x0:x1].astype(np.uint8)
        if not patch.size:
            return []
        found = [tuple(int(value) for value in item) for item in cv2.connectedComponentsWithStats(patch, connectivity=8)[2][1:]]
        return [
            (px, py, pw, ph)
            for px, py, pw, ph, area in found
            if px + pw < patch.shape[1] and py > 0 and py + ph < patch.shape[0]
            and 0.15 * spacing <= max(pw, ph) <= 0.65 * spacing and 0.6 <= pw / max(1, ph) <= 1.6 and area >= 0.5 * pw * ph
        ]

    dots = 0
    if points(x1):
        px, py, pw, ph = min(points(x1))
        beside = points(x0 + px + pw + int(round(1.2 * spacing)))
        double = any(0 < qx - px - pw <= 0.6 * spacing and max(abs(qy - py), abs(qw - pw), abs(qh - ph)) <= max(1, 0.1 * spacing) for qx, qy, qw, qh in beside)
        dots = 2 if double else 1
    return Event(x=centre_x, duration=duration * (1, Fraction(3, 2), Fraction(7, 4))[dots], rest=True, dots=dots)


def _join_cut_pieces(
    count: int,
    labels: np.ndarray,
    stats: np.ndarray,
    gap: int,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Rejoin rest components split vertically by staff-line removal: merge horizontally overlapping blobs separated vertically by <= `gap`."""
    parent = list(range(count))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    boxes = [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, _a in stats]
    # Exclude tiny 1–3 px specks so they do not bridge unrelated components together.
    tiny = {index for index in range(1, count) if int(stats[index][4]) < 4}
    for i in range(1, count):
        for j in range(i + 1, count):
            if i in tiny or j in tiny:
                continue
            ax0, ay0, ax1, ay1 = boxes[i]
            bx0, by0, bx1, by1 = boxes[j]
            overlap = min(ax1, bx1) - max(ax0, bx0)
            if overlap < 0.3 * min(ax1 - ax0, bx1 - bx0):
                continue
            # Merge only vertically disjoint pieces separated by one staff-line gap; do not merge vertically overlapping blocks (beams/stems).
            if -1 <= max(ay0, by0) - min(ay1, by1) <= gap:
                parent[find(j)] = find(i)
    roots = sorted({find(index) for index in range(1, count)})
    if len(roots) == count - 1:
        return count, labels, stats
    renumber = np.zeros(count, np.int32)
    for new, root in enumerate(roots, start=1):
        renumber[root] = new
    for index in range(1, count):
        renumber[index] = renumber[find(index)]
    merged = renumber[labels]
    joined = np.zeros((len(roots) + 1, 5), np.int32)
    for new in range(1, len(roots) + 1):
        members = [index for index in range(1, count) if renumber[index] == new]
        x0 = min(boxes[index][0] for index in members)
        y0 = min(boxes[index][1] for index in members)
        x1 = max(boxes[index][2] for index in members)
        y1 = max(boxes[index][3] for index in members)
        joined[new] = (x0, y0, x1 - x0, y1 - y0, sum(int(stats[index][4]) for index in members))
    return len(roots) + 1, merged, joined


def _knobs(mask: np.ndarray, spacing: float) -> int:
    """Count left-side knobs on 8th/16th rests by counting thick ink bands vertically down the left half."""
    left = mask[:, : max(1, mask.shape[1] // 2)]
    profile = left.sum(axis=1) >= max(2, 0.25 * spacing)
    # Knobs sit in the upper two-thirds; a run starting in the bottom third is the bold diagonal stem foot, not a knob.
    foot = 2 * len(profile) // 3
    if foot and profile[foot - 1]:
        foot += int(np.argmin(np.append(profile[foot:], False)))
    profile[foot:] = False
    count = len([length for length in _runs(profile) if length >= max(2, 0.2 * spacing)])
    if count < 2:
        # On steeply slanted rests a knob can shift into the right half: compare full-row widths against the stem width (bottom third), skipping blank erased-line rows so split knobs rejoin.
        rows = mask.sum(axis=1)
        rows = rows[rows > 0]
        wide = rows - np.median(rows[-max(1, len(rows) // 3) :]) >= 0.25 * spacing
        lengths = _runs(wide)
        # Two knobs corroborate each other at rounded height; a single knob needs stricter height to reject subtitle strokes.
        pair = sum(length >= max(2, round(0.2 * spacing)) for length in lengths)
        count = max(count, pair if pair >= 2 else sum(length >= max(2, 0.2 * spacing) for length in lengths))
    return count


def _three_knobs(shape: np.ndarray, rows: np.ndarray, spacing: float) -> bool:
    """Verify a 32nd rest: right edge slopes top-right to bottom-left, with 3 knobs spaced ~1 Sp apart vertically. `shape` excludes staff-line rows; `rows` holds their indices."""
    ink = shape.sum(axis=1)
    # Bottom fifth contains only the stem: rows >= 0.25 Sp wider than the stem belong to knobs.
    wide = rows[ink >= np.median(ink[-max(1, len(ink) // 5) :]) + 0.25 * spacing]
    groups = np.split(wide, np.flatnonzero(np.diff(wide) > 0.35 * spacing) + 1)
    knobs = [float(group.mean()) for group in groups if len(group) >= 0.2 * spacing]
    edges = _right_edges(shape)
    # Use medians of top and bottom quarters to ignore isolated edge specks.
    upper, lower = float(np.median(edges[: len(edges) // 4])), float(np.median(edges[-(len(edges) // 4) :]))
    return len(knobs) == 3 and all(0.7 * spacing <= gap <= 1.3 * spacing for gap in np.diff(knobs)) and upper - lower >= 0.3 * spacing


def _right_edges(mask: np.ndarray) -> np.ndarray:
    """Rightmost ink column index for every non-empty row."""
    return np.array([np.flatnonzero(row)[-1] for row in mask if row.any()])


def _zigzag(mask: np.ndarray) -> bool:
    """Quarter-rest zigzag: right edge initially juts rightward from the top, whereas 8th/16th rest slashes recede leftward."""
    edges = _right_edges(mask)
    return bool(edges[int(0.3 * len(edges))] - edges[int(0.1 * len(edges))] >= 0.2 * mask.shape[1])


def _leans_left(mask: np.ndarray) -> bool:
    """Right edge recedes monotonically down-left from the top-right corner (16th-rest slash), unlike quarter-rest zigzags or sharp crossbars."""
    edges = _right_edges(mask)
    edges = edges[int(np.argmax(edges[: len(edges) // 4 + 1])) :]
    return bool((edges - np.minimum.accumulate(edges)).max() <= 0.1 * mask.shape[1] and edges[0] - edges[-1] >= 0.3 * mask.shape[1])


def _hooked_slash(mask: np.ndarray, spacing: float) -> bool:
    """Eighth rest: top-right to bottom-left diagonal slash with one left knob in the upper half and a thin stem alone in the lower half (unlike plain slide slashes)."""
    half = mask.shape[0] // 2
    if not mask[:half, : max(1, int(round(0.2 * mask.shape[1])))].any():
        return False
    edges = _right_edges(mask)
    # The very tip of the slash can be faint so the top 1–2 rows show only the knob: start from the rightmost row in the top half.
    edges = edges[int(np.argmax(edges[:half])) :]
    slanted = edges[0] - edges[-1] >= 0.3 * mask.shape[1] and bool((np.diff(edges) <= 0).all())
    thin = mask[half + 1 :].sum(axis=1).max(initial=0) <= max(3, 0.25 * spacing)
    return slanted and bool(thin) and _knobs(mask, spacing) == 1


def _apply_tuplets(
    ink: np.ndarray,
    events: list[Event],
    spacing: float,
    top: int,
    bars: tuple[int, int],
    lines: list[float],
    ruled: np.ndarray | None = None,
) -> None:
    """Detect tuplets: an isolated italic digit 3 (or 5, 6) outside beams/noteheads, often flanked by a hooked bracket. `ruled`: `ink` with its ledger lines left in.

    When bracketed, events under the bracket form the group; otherwise take the `n` events closest horizontally to the digit.
    The digit sits outside the staff, 1.5–5.5 Sp from noteheads (past stem ends), excluding measure numbers near barlines.
    """
    notes = [event for event in events if not event.rest and event.head_y is not None]
    if len(notes) < 2:
        return
    from video2score.numbers import _fit_glyph, _glyph_corr

    mask = ink.astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    thin = _flat_strokes(mask, spacing)
    for index in range(1, count):
        x, y, width, height, _area = (int(value) for value in stats[index])
        # Handwritten faces draw them larger, which only a bracket with both its hooks can vouch for.
        tall = height > 1.6 * spacing
        if not 0.6 * spacing <= height <= 2.1 * spacing or not 0.35 * spacing <= width <= 1.2 * spacing:
            continue
        # Tuplet digits are taller than wide; roughly square shapes are slide slashes or other symbols.
        if width > 0.9 * height:
            continue
        cx, cy = x + width / 2.0, y + height / 2.0 + top
        # Tuplet digits sit outside the staff; bold digits inside the staff are time signatures.
        if lines[0] - 0.3 * spacing < y + height / 2.0 < lines[-1] + 0.3 * spacing:
            continue
        # Exclude measure numbers printed above the staff near either barline (up to 5.5 Sp past the left barline, or peeking from the next bar near the right barline).
        above = y + height / 2.0 < lines[0]
        if above and (cx < bars[0] + 5.5 * spacing or cx > bars[1] - 2.5 * spacing):
            continue
        # Line-start measure numbers after clef/key sit further right; reject single digits flanked closely by same-height digits or dense section-name letters (brackets are wider and sparser).
        if above and any(
            other != index
            and 0.6 * spacing <= stats[other, 3] <= 1.8 * spacing
            and (stats[other, 2] <= 1.2 * spacing or (stats[other, 2] <= 1.8 * spacing and stats[other, 4] >= 0.4 * stats[other, 2] * stats[other, 3]))
            and abs(stats[other, 1] + stats[other, 3] / 2.0 - (y + height / 2.0)) < 0.3 * spacing
            and min(abs(int(stats[other, 0]) - (x + width)), abs(x - int(stats[other, 0] + stats[other, 2]))) < 0.6 * spacing
            for other in range(1, count)
        ):
            continue
        # Require a note within 3 Sp horizontally at 1.5–5.5 Sp vertical distance, while rejecting symbols sitting directly (< 1.5 Sp) over/under a notehead.
        around = [(abs(note.x - cx), abs(cy - (note.head_y or cy))) for note in notes if abs(note.x - cx) < 3 * spacing]
        # Notes with long stems place the digit past the stem end (0.5–4.0 Sp beyond the free end, since GP lifts brackets outside the staff).
        ends = [_stem_end(note, top) for note in notes if abs(note.x - cx) < 3 * spacing and note.stem is not None]
        beyond = any((cy < end if up else cy > end) and 0.5 * spacing <= abs(cy - end) <= 4.0 * spacing for end, up in ends)
        if not beyond and not any(1.5 * spacing <= distance <= 5.5 * spacing for _dx, distance in around):
            continue
        if any(dx < 1.0 * spacing and distance < 1.5 * spacing for dx, distance in around):
            continue
        canvas = _fit_glyph(labels[y : y + height, x : x + width] == index)
        scores: dict[str, float] = {}
        for label, template in _tuplet_bank():
            scores[label] = max(scores.get(label, -1.0), _glyph_corr(canvas, template))
        ranked = sorted(scores.items(), key=lambda item: -item[1])
        label, score = ranked[0]
        span = _bracket(mask, thin, x, x + width, y, height, spacing)
        if span is None and ruled is not None:
            # A bracket level with a ledger line was erased as one: its hooks tell it from the ledger lines of the notes beside.
            level = _bracket(ruled.astype(np.uint8), _flat_strokes(ruled, spacing), x, x + width, y, height, spacing)
            if level is not None and all(_hooked(ruled, end, y, height, above, spacing) for end in level):
                span = level
        if tall and (span is None or not all(_hooked(mask, end, y, height, above, spacing) for end in span)):
            continue
        clear = label in "356" and score >= 0.6 and score - ranked[1][1] >= 0.05
        # Bold italic "3" scores lower against templates: relax threshold to 0.5 when centered directly over an isolated equal-duration beamed triple.
        clear = clear or (label == "3" and score >= 0.5 and score - ranked[1][1] >= 0.05 and _beamed_triple(events, cx, spacing))
        # Reject H/P letters over slur arcs (which mimic brackets): H and P have a full-height vertical stem on the left, unlike 3, 5, or 6.
        if not clear and (span is None or (labels[y : y + height, x : x + max(2, int(0.35 * width))] == index).mean(axis=0).max() >= 0.9):
            continue
        if span is None and above and _number_like(mask, notes, x, y, width, height, spacing):
            continue
        # When flanked by a bracket, default to 3 if OCR is ambiguous (italic 3 diverges most from templates).
        number = int(label) if clear else 3
        if span is not None:
            group = [event for event in events if span[0] - 0.4 * spacing <= event.x <= span[1] + 0.4 * spacing]
        else:
            group = _nearest_run(events, cx, number)
            pair = _nearest_run(events, cx, 2)
            # Triplets can consist of 2 events (e.g., quarter + eighth): if 3 events do not sum to a 3-unit ratio and the centered pair is 2:1, use the pair.
            if number == 3 and sum(event.duration for event in group).numerator != 3 and _two_to_one(pair):
                group = pair
        group = [event for event in group if event.tuplet is None]
        if len(group) < 2:
            continue
        _mark_tuplet(group, number)


def _bracketed_tuplets(image: np.ndarray, staff: Staff5, events: list[Event], bars: tuple[int, int], bottom: int) -> None:
    """Second pass for bracketed tuplets missed by `_apply_tuplets`: GP lifts brackets containing rests up to 5–6 Sp above the staff (outside the 4 Sp window),
    and small italic digits can break into multiple connected components. Requires brackets with staff-facing hooks at both ends; skips already-tupleted events."""
    if len(events) < 2 or all(event.rest for event in events):
        return
    from video2score.numbers import _fit_glyph, _glyph_corr

    spacing = staff.spacing
    roof = max(0, int(staff.top - 6.5 * spacing))
    ink = _without_shadows((255 - image[roof:bottom]).astype(np.int16), spacing)
    lines = [line - roof for line in staff.lines]
    mask = _without_staff_lines(ink, lines, spacing, ledgers=False).astype(np.uint8)
    thin = _flat_strokes(mask, spacing)
    count, labels, stats = clusters(mask, gap=max(1, int(round(0.07 * spacing))))
    for index in range(1, count):
        # Tighten the bounding box because `clusters` includes morphological dilation padding.
        x, y, width, height = (int(value) for value in stats[index][:4])
        left, up, width, height = cv2.boundingRect((labels[y : y + height, x : x + width] == index).astype(np.uint8))
        x, y = x + left, y + up
        if not 0.6 * spacing <= height <= 1.7 * spacing or not 0.35 * spacing <= width <= min(1.2 * spacing, 0.9 * height):
            continue
        middle = y + height / 2.0
        above = middle < lines[0] - 0.3 * spacing
        if not above and middle < lines[-1] + 0.3 * spacing:
            continue
        span = _bracket(mask, thin, x, x + width, y, height, spacing)
        if span is None or not bars[0] < span[0] < span[1] < bars[1] or not all(_hooked(mask, end, y, height, above, spacing) for end in span):
            continue
        # Right bracket end aligns with the last note's stem; downward-stemmed noteheads center ~0.6 Sp further right.
        group = [event for event in events if span[0] - 0.4 * spacing <= event.x <= span[1] + 0.7 * spacing]
        if len(group) < 2 or all(event.rest for event in group) or any(event.tuplet for event in group):
            continue
        canvas = _fit_glyph(labels[y : y + height, x : x + width] == index)
        scores: dict[str, float] = {}
        for label, template in _tuplet_bank():
            scores[label] = max(scores.get(label, -1.0), _glyph_corr(canvas, template))
        (label, score), (second, runner) = sorted(scores.items(), key=lambda item: -item[1])[:2]
        # Background graphics or text above the staff can form bracket-like shapes: require clear digit recognition,
        # or (when top-clipped) "3" in the top two candidates AND the bracketed durations summing to numerator 3.
        if label in "356" and score >= 0.6 and score - runner >= 0.05:
            _mark_tuplet(group, int(label))
        elif "3" in (label, second) and sum((event.duration for event in group), Fraction(0)).numerator == 3:
            _mark_tuplet(group, 3)


def _flat_strokes(mask: np.ndarray, spacing: float) -> np.ndarray:
    """Horizontal strokes of at least 0.8 Sp."""
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, int(round(0.8 * spacing))), 1)))


def _hooked(mask: np.ndarray, x: int, y: int, height: int, above: bool, spacing: float) -> bool:
    """Return True if the bracket end at `x` has a short vertical hook (0.3–1.2 Sp) pointing toward the staff."""
    reach = max(1, int(round(0.15 * spacing)))
    rows = slice(max(0, y - int(round(0.6 * spacing))), y + height + int(round(1.2 * spacing)))
    if not above:
        rows = slice(max(0, y - int(round(1.2 * spacing))), y + height + int(round(0.6 * spacing)))
    columns = mask[rows, max(0, x - reach) : x + reach + 1]
    longest = max((length for column in columns.T for length in _runs(column > 0)), default=0)
    return 0.3 * spacing <= longest <= 1.2 * spacing


def _mark_tuplet(group: list[Event], number: int) -> None:
    normal = 1
    while normal * 2 < number:
        normal *= 2
    ratio = Fraction(normal, number)
    for event in group:
        event.tuplet = ratio
        event.duration *= ratio
    group[0].tuplet_mark = "start"
    group[-1].tuplet_mark = "stop"


def _number_like(
    mask: np.ndarray, notes: list[Event], x: int, y: int, width: int, height: int, spacing: float
) -> bool:
    """Return True if an unbracketed digit above the staff resembles a line-start measure number (past the clef/key):
    either adjacent ink >= 0.5 * height within 0.6 Sp left/right (a neighboring digit broken into fragments),
    or > 1.2 Sp horizontally from the nearest stemmed note (unbracketed tuplet digits center over a middle stem or a 2:1 pair midpoint)."""
    band = mask[max(0, y - int(round(0.3 * spacing))) : y + height + int(round(0.3 * spacing))]
    reach = int(round(0.6 * spacing))
    for x0, x1 in ((max(0, x - reach), max(0, x - 1)), (x + width + 1, x + width + 1 + reach)):
        rows = np.flatnonzero(band[:, x0:x1].any(axis=1))
        if rows.size and rows[-1] - rows[0] + 1 >= 0.5 * height:
            return True
    cx = x + width / 2.0
    if any(_two_to_one([a, b]) and abs((a.x + b.x) / 2.0 - cx) < 0.5 * spacing for a, b in zip(notes, notes[1:])):
        return False
    return min((abs(note.x - cx) for note in notes if note.stem is not None), default=np.inf) > 1.2 * spacing


def _beamed_triple(events: list[Event], x: float, spacing: float) -> bool:
    """Return True if `x` is centered over an isolated group of 3 equal-duration beamed notes."""
    group = _nearest_run(events, x, 3)
    if not group or any(event.rest or not event.beams or event.stem is None for event in group) or len({event.duration for event in group}) > 1:
        return False
    first = next(index for index, event in enumerate(events) if event is group[0])
    alone = (first == 0 or not events[first - 1].beam_next) and not group[2].beam_next
    return alone and bool(group[0].beam_next and group[1].beam_next) and abs((group[0].stem[0] + group[2].stem[0]) / 2.0 - x) <= 0.6 * spacing


def _two_to_one(pair: list[Event]) -> bool:
    """Return True if two undotted events have an exact 2:1 duration ratio (e.g., quarter + eighth forming a triplet)."""
    durations = sorted(event.duration for event in pair)
    return len(pair) == 2 and durations[1] == 2 * durations[0] and durations[0].numerator == 1


def _stem_end(note: Event, top: int) -> tuple[float, bool]:
    """Return `(free_end_y, stem_up)` in full-image coordinates."""
    _x, y0, y1 = note.stem
    return (y0 if note.stem_up else y1) + top, bool(note.stem_up)


def _bracket(mask: np.ndarray, thin: np.ndarray, x0: int, x1: int, y: int, height: int, spacing: float) -> tuple[int, int] | None:
    """Trace thin horizontal/slanted tuplet bracket lines flanking a digit and return `(left_x, right_x)`.
    When a bracket slants across ascending/descending notes, horizontal opening (`thin`) breaks it into segments, so `_along` traces the remainder on `mask`."""
    rows = slice(max(0, y - int(round(0.3 * spacing))), min(thin.shape[0], y + height + int(round(0.3 * spacing))))
    band = thin[rows].any(axis=0)
    reach = int(round(1.0 * spacing))
    left_side = band[max(0, x0 - reach) : x0]
    right_side = band[x1 : x1 + reach]
    if not left_side.any() or not right_side.any():
        return None
    left = x0 - reach + int(np.flatnonzero(left_side)[0]) if x0 - reach >= 0 else int(np.flatnonzero(left_side)[0])
    while left > 0 and band[left - 1]:
        left -= 1
    right = x1 + int(np.flatnonzero(right_side)[-1])
    while right + 1 < len(band) and band[right + 1]:
        right += 1
    return _along(mask, thin[rows], rows.start, left, -1, spacing), _along(mask, thin[rows], rows.start, right, 1, spacing)


def _along(mask: np.ndarray, band: np.ndarray, top: int, x: int, step: int, spacing: float) -> int:
    """Trace a thin bracket line starting at column `x` in direction `step` until it ends or hits a vertical stroke (end hook or stem).
    Steps at most 1 row per column, bridging gaps < 1 Sp wide and < 0.25 Sp tall where a flat bracket segment was erased with a staff line."""
    row = top + int(np.flatnonzero(band[:, x])[0])
    limit = max(2, int(round(0.3 * spacing)))
    corner = mask[max(0, row - limit) : row + limit + 1, max(0, min(x, x - 2 * step)) : max(x, x - 2 * step) + 1]
    if corner.sum(axis=0).max() > limit:
        # Already at the corner hook: stop so we do not jump into an adjacent bracket.
        return x
    while True:
        for ahead in range(1, int(round(spacing)) + 1):
            column = x + step * ahead
            if not 0 <= column < mask.shape[1]:
                return x
            slack = 1 if ahead == 1 else max(2, int(round(0.25 * spacing)))
            y0 = max(0, row - slack)
            near = np.flatnonzero(mask[y0 : row + slack + 1, column])
            if near.size:
                break
        else:
            return x
        row = y0 + int(near[np.argmin(np.abs(near + y0 - row))])
        x = column
        if mask[max(0, row - limit) : row + limit + 1, x].sum() > limit:
            return x


def _nearest_run(events: list[Event], x: float, number: int) -> list[Event]:
    """Return the `number` consecutive events whose mean x-coordinate is closest to `x`."""
    if len(events) < number:
        return []
    best = min(range(len(events) - number + 1), key=lambda start: abs(np.mean([e.x for e in events[start : start + number]]) - x))
    return events[best : best + number]


@lru_cache(maxsize=1)
def _tuplet_bank() -> tuple[tuple[str, np.ndarray], ...]:
    """Digit template bank for tuplet numerals (upright + italic fonts). Loads frozen `resources/glyphs.npz` when available, falling back to local system fonts."""
    from video2score.glyphs import frozen_bank

    return frozen_bank("tuplet") or _tuplet_bank_from_fonts()


def _tuplet_bank_from_fonts() -> tuple[tuple[str, np.ndarray], ...]:
    from video2score.ocr import _FONT_DIRS
    from video2score.tab import _render, _tab_bank_from_fonts

    bank = [item for item in _tab_bank_from_fonts() if item[0].isdigit()]
    for name in ("timesi.ttf", "georgiai.ttf", "cambriai.ttf", "BOOKOSI.TTF", "constani.ttf", "DejaVuSerif-Italic.ttf"):
        for directory in _FONT_DIRS:
            path = directory / name
            if path.is_file():
                bank.extend(item for item in _render(path, "0123456789") if item[0].isdigit())
                break
    return tuple(bank)


def stem_event(
    image: np.ndarray,
    staff: Staff5,
    bars: tuple[int, int],
    x: float,
    limit: tuple[float, float] | None = None,
    below: float = 4.0,
) -> Event | None:
    """Fallback when TAB has a note whose standard-staff notehead was missed (X dead-note head or background-occluded head): look for a stem at `x`.

    Infers duration from beams/flags at either end (taking the larger count when orientation is unknown); small noteheads return a 0-duration grace event.
    """
    spacing = staff.spacing
    top = int(max(0, staff.top - 4.0 * spacing))
    bottom = int(min(image.shape[0], staff.bottom + below * spacing))
    if limit is not None:
        top = max(top, int(limit[0]))
        bottom = min(bottom, int(limit[1]))
    ink = (255 - image[top:bottom]) >= 110
    lines = [line - top for line in staff.lines]
    no_lines = _without_staff_lines(ink, lines, spacing)
    crisp = _without_soft_lines(ink, (255 - image[top:bottom]).astype(np.int16), lines, spacing)
    all_stems = _stems(no_lines, spacing, *bars) if crisp is ink else _soft_stems(no_lines, spacing, *bars)
    all_stems = _drop_flag_edges(ink, all_stems, lines, spacing)
    # TAB digits and stems normally align within 0.8 Sp; bold X-heads can reach 1.0 Sp.
    stems = [stem for stem in all_stems if abs(stem[0] - x) <= 0.8 * spacing] or [stem for stem in all_stems if abs(stem[0] - x) <= spacing]
    # Prefer stems overlapping the staff over stems wholly above it (vertical strokes from chord/section labels).
    stems = [stem for stem in stems if stem[2] > lines[0]] or stems
    if not stems:
        return None
    stem_x, y0, y1 = min(stems, key=lambda stem: abs(stem[0] - x))
    if below < 5.5 and y1 >= bottom - top - 1 - 0.3 * spacing and bottom < min(image.shape[0], int(limit[1]) if limit is not None else image.shape[0]):
        # Long downward stem clipped at the bottom edge could cut off a secondary beam: expand downward by 1.5 Sp (matching `read_staff_rhythm`).
        return stem_event(image, staff, bars, x, limit, below=5.5)
    y0, y1 = _past_beam_gap(ink, stem_x, y0, -1, spacing), _past_beam_gap(ink, stem_x, y1, 1, spacing)
    up, down = _count_beams(crisp, stem_x, y0, True, spacing), _count_beams(crisp, stem_x, y1, False, spacing)
    if y0 == 0 and down and _beam_to_neighbor(no_lines, all_stems, (stem_x, y0, y1), spacing):
        # Stem exits top edge with a beam to a neighbor at the bottom: high notehead is off-crop, so leave `head_y=None` instead of using the window border.
        return Event(x=float(stem_x), duration=BASE.get(min(down, 3), Fraction(1, 4)), beams=down, stem_up=False, stem=(stem_x, top, y1 + top))
    line_rows = _line_rows(ink.shape[0], lines, spacing)
    low_x, high_x = (_x_shaped(ink, line_rows, stem_x + side * 0.6 * spacing, end - side * 0.25 * spacing, spacing) for side, end in ((-1, y1), (1, y0)))
    if low_x != high_x:
        # Unambiguous X-head at one end: locate its center and count beams only at the opposite end.
        head_y = _x_head_center(no_lines, stem_x, y1 if low_x else y0, low_x, spacing)
        if head_y is None:
            head_y = float(y1 + 0.5 * spacing if low_x else y0 - 0.5 * spacing)
        beams = _count_beams(crisp, stem_x, y0 if low_x else y1, low_x, spacing, head_y=head_y)
        dots = _dots(ink, stem_x + (-0.55 if low_x else 0.55) * spacing, head_y, spacing, lines)
        # Check that the free end is not beamed to a neighbor before classifying a short stem as a flagged grace note.
        tips = [(x, b, a) if low_x else (x, a, b) for x, a, b in [(stem_x, y0, y1), *all_stems]]
        if beams and 0 < y0 and y1 < len(ink) and y1 - y0 <= _GRACE_STEM * spacing and not _beam_to_neighbor(no_lines, tips[1:], tips[0], spacing):
            return Event(x=float(stem_x), duration=Fraction(0), beams=beams, stem_up=low_x, x_head=True, stem=(stem_x, y0 + top, y1 + top))
        return Event(
            x=float(stem_x), duration=BASE[min(beams, 3)] * Fraction(2 ** (dots + 1) - 1, 2**dots), dots=dots, beams=beams,
            head_y=head_y + top, stem_up=low_x, x_head=True, stem=(stem_x, y0 + top, y1 + top),
        )
    beams = max(up, down)
    if up and _small_head(ink, (stem_x, y0, y1), spacing):
        return Event(x=float(stem_x), duration=Fraction(0), beams=up, stem_up=True, stem=(stem_x, y0 + top, y1 + top))
    # Notehead sits opposite the beamed end (X-head center is ~0.5 Sp beyond the stem tip).
    reach = 0.5 * spacing
    # If only the bottom counts as 1 beam while the bottom-left has an X-sized head and the top does not (and no beam connects the bottom to a neighbor),
    # that single bottom count is the X-head's diagonal arm, making this a stem-up quarter note.
    if up == 0 and down == 1 and not _beam_to_neighbor(no_lines, all_stems, (stem_x, y0, y1), spacing):
        low_head = _x_head_center(no_lines, stem_x, y1, True, spacing)
        if low_head is not None and _x_head_center(no_lines, stem_x, y0, False, spacing) is None:
            return Event(x=float(stem_x), duration=Fraction(1, 4), beams=0, head_y=low_head + top, stem_up=True)
    # Both ends show beam counts (bold X arms can mimic beams): if only one end measures an X-sized head (and bottom is not beamed to a neighbor), keep only the opposite end's count.
    if up and down:
        low_head = _x_head_center(no_lines, stem_x, y1, True, spacing)
        high_head = _x_head_center(no_lines, stem_x, y0, False, spacing)
        if low_head is not None and _beam_to_neighbor(no_lines, all_stems, (stem_x, y0, y1), spacing):
            low_head = None
        if (low_head is None) != (high_head is None):
            up, down = (up, 0) if high_head is None else (0, down)
            beams = max(up, down)
    if (up == 0) != (down == 0) and y1 - y0 >= 3.0 * spacing:
        # Only one end has a beam count while the opposite end is blank: the counted blob is an ordinary solid notehead (software prints X on TAB only), so this is a quarter note.
        # Skip stems < 3 Sp (may be clipped at the frame edge with a beam outside).
        empty, end, side = (y1, y0, 1) if up else (y0, y1, -1)
        near, wide = int(round(0.7 * spacing)), int(round(1.2 * spacing))
        left = max(0, stem_x - wide)
        box = no_lines[max(0, empty - near) : empty + near, left : stem_x + wide + 1].copy()
        box[:, max(0, stem_x - 2 - left) : stem_x + 3 - left] = False
        heads = [
            head_y for head_x, head_y, hollow in _noteheads(ink, spacing, *bars)
            if not hollow and 0.2 * spacing <= (head_x - stem_x) * side <= 0.9 * spacing and abs(head_y - end) <= 0.7 * spacing
        ]
        heavy = cv2.erode(ink.astype(np.uint8), np.ones((max(2, int(round(0.3 * spacing))), 1), np.uint8)).astype(bool)
        if near <= empty < len(ink) - near and heads and box.sum() <= 0.05 * spacing**2 and not _beam_from(heavy, stem_x, end, spacing):
            return Event(x=float(stem_x), duration=Fraction(1, 4), beams=0, head_y=heads[0] + top, stem_up=not up, stem=(stem_x, y0 + top, y1 + top))
    if up > down:
        head_y, stem_up = float(y1 + top + reach), True
    elif down > up:
        head_y, stem_up = float(y0 + top - reach), False
    else:
        # No beams/flags (quarter note): the X-head end has much more adjacent ink around the stem than the free end.
        def side_ink(end: int) -> int:
            box = ink[max(0, end - int(spacing)) : end + int(spacing), max(0, stem_x - int(1.2 * spacing)) : stem_x + int(1.2 * spacing) + 1].copy()
            box[:, max(0, int(1.2 * spacing) - 1) : int(1.2 * spacing) + 2] = False
            return int(box.sum())
        low, high = side_ink(y1), side_ink(y0)
        if low > 2 * high and low >= 0.5 * spacing * spacing:
            head_y, stem_up = float(y1 + top + reach), True
        elif high > 2 * low and high >= 0.5 * spacing * spacing:
            head_y, stem_up = float(y0 + top - reach), False
        else:
            # Thin-stroke X-heads have less total ink: if the darker end measures an X-sized head and the other does not, place the head there.
            low_head = _x_head_center(no_lines, stem_x, y1, True, spacing)
            high_head = _x_head_center(no_lines, stem_x, y0, False, spacing)
            head_y, stem_up = None, None
            if not beams and low > high and low_head is not None and high_head is None:
                head_y, stem_up = low_head + top, True
            elif not beams and high > low and high_head is not None and low_head is None:
                head_y, stem_up = high_head + top, False
    if stem_up is not None:
        # Stems often trace partway into an X arm, biasing `end +- 0.5 Sp`; prefer the directly measured X midpoint when available.
        measured = _x_head_center(no_lines, stem_x, y1 if stem_up else y0, stem_up, spacing)
        if measured is not None:
            head_y = measured + top
    return Event(x=float(stem_x), duration=BASE.get(min(beams, 3), Fraction(1, 4)), beams=beams, head_y=head_y, stem_up=stem_up, stem=(stem_x, y0 + top, y1 + top))


def _past_beam_gap(ink: np.ndarray, x: int, end: int, step: int, spacing: float) -> int:
    """When a stem fades for 1–2 rows in the white gap between two beams so `end` stops at the inner beam,
    advance `end` to the outer edge of the outer beam if beam-thick ink (0.3–0.7 Sp) exists on both sides within 0.35 Sp. `step`: +1 downward, -1 upward."""
    # Stems often straddle two pixel columns at half intensity: check +-1 column.
    near = max(1, int(0.15 * spacing)) + 1
    gap_rows = slice(end, end + near) if step > 0 else slice(max(0, end - near), end)
    if not ink[gap_rows, max(0, x - 1) : x + 2].any():
        return end
    offset = max(3, int(round(0.35 * spacing)))
    for column in (x - offset, x + offset):
        if not 0 <= column < ink.shape[1]:
            continue
        edges = np.flatnonzero(np.diff(np.concatenate(([0], ink[:, column].astype(np.int8), [0]))))
        bars = [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if 0.3 * spacing <= b - a <= 0.7 * spacing]
        inner = next((bar for bar in bars if bar[0] - 2 <= end <= bar[1] + 2), None)
        if inner is None:
            continue
        for a, b in bars:
            gap = a - inner[1] if step > 0 else inner[0] - b
            if 0 < gap <= 0.35 * spacing:
                return b if step > 0 else a
    return end


def _beam_to_neighbor(no_lines: np.ndarray, stems: list[tuple[int, int, int]], stem: tuple[int, int, int], spacing: float) -> bool:
    """Return True if the bottom of `stem` connects to the bottom of a nearby stem (within 8 Sp) via ink along >= 85% of intervening columns."""
    x, _, end = stem
    pad = max(1, int(round(0.4 * spacing)))
    for other_x, _, other_end in stems:
        if other_x == x or abs(other_x - x) > 8 * spacing:
            continue
        columns = range(min(x, other_x) + 1, max(x, other_x))
        if not columns:
            continue
        hits = 0
        for column in columns:
            y = end + (other_end - end) * (column - x) / (other_x - x)
            hits += bool(no_lines[max(0, int(y) - pad) : int(y) + pad + 1, column].any())
        if hits >= 0.85 * len(columns):
            return True
    return False


def _beside_stem(ink: np.ndarray, x: float, y: float, spacing: float) -> bool:
    """Return True if a vertical stem (>= 2 Sp long) exists within +-1 Sp horizontally of `(x, y)`."""
    patch = ink[max(0, int(y - 3.0 * spacing)) : int(y + 3.0 * spacing), max(0, int(x - spacing)) : int(x + spacing) + 1]
    return any(_longest_true_run(column) >= 2.0 * spacing for column in patch.T)


def whole_event(
    image: np.ndarray,
    staff: Staff5,
    x: float,
    limit: tuple[float, float] | None = None,
) -> Event | None:
    """Fallback when TAB has a note with no detected stem: search for a stemless hollow oval whole note (or stemless X for a dead whole note).

    Staff lines passing through a whole note break closed-hole detection, so we score an elliptical ring like `_hollow_heads_on_stems`
    (solid noteheads have filled interiors and score only ~0.6–0.7).
    """
    spacing = staff.spacing
    top = int(max(0, staff.top - 4.0 * spacing))
    bottom = int(min(image.shape[0], staff.bottom + 5.5 * spacing))
    if limit is not None:
        top = max(top, int(limit[0]))
        bottom = min(bottom, int(limit[1]))
    if bottom <= top:
        return None
    ink = (255 - image[top:bottom]) >= 110
    if any(not hollow and abs(head_x - x) <= 0.5 * spacing for head_x, _y, hollow in _noteheads(ink, spacing, 0, ink.shape[1])):
        # Solid notehead present (stem was simply too faint): not a whole note.
        return None
    # Sample interior darkness at a near-black threshold: video overlays show mid-gray background through a hollow whole note while the notehead ring is black.
    black = (255 - image[top:bottom]) >= 170
    lines = [line - top for line in staff.lines]
    # Remove fuzzy staff lines so two thick lines plus a vertical stroke do not mimic a ring.
    ink = _without_soft_lines(ink, (255 - image[top:bottom]).astype(np.int16), lines, spacing)
    grown = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    line_rows = _line_rows(ink.shape[0], lines, spacing)
    best: tuple[float, float, float] | None = None
    # Notehead centers sit on lines or spaces (0.5 Sp steps, covering 3 ledger lines above and 4 below, as low as a detuned guitar goes); TAB frets can offset horizontally by > 0.5 Sp.
    for step in range(-7, 18):
        cy = staff.top + 0.5 * step * spacing - top
        for dx in np.arange(-0.9, 0.91, 0.1):
            score = _ring_score(ink, grown, line_rows, x + dx * spacing, cy, spacing, black, floor=0.85)
            if score is None or (best is not None and score <= best[0]):
                continue
            # Beyond 2.5 ledger lines, require complete ledger lines (rejecting text/circles above the staff) and no nearby stem (rejecting cropped stemmed heads).
            if -5 < step < 13 or _ledgered(ink, (x + dx * spacing, cy, True), lines, spacing) and not _beside_stem(ink, x + dx * spacing, cy, spacing):
                best = (score, x + dx * spacing, cy)
    if best is None or best[0] < 0.85:
        # Stemless X (circled X on TAB): dead whole note. Thin and faint, so require matching X-shape at both low and medium darkness thresholds to reject background texture.
        faint = [(255 - image[top:bottom]) >= level for level in (45, 75)]
        for step in range(-6, 15):
            cy = staff.top + 0.5 * step * spacing - top
            if all(_x_shaped(mask, line_rows, x, cy, spacing) for mask in faint):
                return Event(x=float(x), duration=Fraction(1), head_y=float(cy + top), x_head=True)
        return None
    _score, head_x, head_y = best
    dots = _dots(ink, head_x, head_y, spacing)
    duration = Fraction(1) * (Fraction(3, 2) if dots == 1 else Fraction(7, 4) if dots == 2 else 1)
    return Event(x=float(head_x), duration=duration, dots=dots, head_y=float(head_y + top), hollow=True)



def dashed_stem_event(
    image: np.ndarray,
    staff: Staff5,
    bars: tuple[int, int],
    x: float,
    limit: tuple[float, float] | None = None,
) -> Event | None:
    """Fallback when neither a stem nor a whole note was found: check for a dashed stem (commonly used for secondary voices in overlays).

    Within +-1.2 Sp of `x`, remove staff lines, vertically close gaps up to 0.8 Sp, composite the bridged ink back into the image, and re-run `stem_event`.
    """
    spacing = staff.spacing
    pad = int(round(1.2 * spacing))
    x0, x1 = max(0, int(x) - pad), min(image.shape[1], int(x) + pad + 1)
    if x1 <= x0:
        return None
    ink = (255 - image[:, x0:x1]) >= 110
    no_lines = _without_staff_lines(ink, list(staff.lines), spacing).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, int(round(0.8 * spacing)))))
    bridged = cv2.morphologyEx(no_lines, cv2.MORPH_CLOSE, kernel) > 0
    closed = image.copy()
    closed[:, x0:x1][bridged & ~ink] = 0
    return stem_event(closed, staff, bars, x, limit)


def has_accidental(image: np.ndarray, staff: Staff5, x: float, y: float) -> bool:
    """Check whether an accidental sits immediately left of notehead `(x, y)`:
    after removing staff lines, look for a component centered 1.0–2.2 Sp left of `x` aligned with `y`, 1.4–3.2 Sp tall and 0.4–1.2 Sp wide.
    When faint vertical strokes fall below threshold, also accept a vertically aligned pair of thick crossbars straddling `y`."""
    spacing = staff.spacing
    x0, x1 = max(0, int(x - 3.0 * spacing)), max(0, int(x - 0.45 * spacing))
    y0, y1 = max(0, int(y - 2.5 * spacing)), int(y + 2.5 * spacing)
    ink = (255 - image[y0:y1, x0:x1]) >= 110
    if ink.size == 0:
        return False
    strokes = _without_staff_lines(ink, [line - y0 for line in staff.lines], spacing).astype(np.uint8)
    strokes = cv2.morphologyEx(strokes, cv2.MORPH_CLOSE, np.ones((max(3, int(round(0.25 * spacing))), 1), np.uint8))
    # The note's own stem may touch the accidental and make one tall shape of both: drop what runs on to the edge of the window, which no accidental reaches.
    for side in (strokes, strokes[::-1]):
        leaving = np.cumprod(side, axis=0)
        side[(leaving > 0) & (leaving.sum(axis=0) >= 0.9 * spacing)] = 0
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(strokes, connectivity=8)
    bars = []
    for index in range(1, count):
        left, top, width, height = (int(value) for value in stats[index][:4])
        middle, centre = x0 + left + width / 2.0, y0 + top + height / 2.0
        if not (0.4 * spacing <= width <= 1.2 * spacing and 1.0 * spacing <= x - middle <= 2.2 * spacing):
            continue
        if 1.4 * spacing <= height <= 3.2 * spacing and abs(centre - y) <= 0.5 * spacing:
            return True
        if 0.25 * spacing <= height <= 0.6 * spacing:
            bars.append((middle, centre))
    return any(
        abs(a[0] - b[0]) <= 0.2 * spacing and 0.6 * spacing <= b[1] - a[1] <= 1.2 * spacing and abs((a[1] + b[1]) / 2 - y) <= 0.3 * spacing
        for a in bars for b in bars
    )


def fermatas(image: np.ndarray, staff: Staff5, bars: tuple[int, int]) -> list[float]:
    """Detect fermatas above the staff: a hollow arch (1.5–2.8 Sp wide, 0.8–1.6 Sp tall) with a small round dot centered beneath it. Returns x-coordinates."""
    spacing = staff.spacing
    y0 = max(0, int(staff.top - 3.0 * spacing))
    y1 = max(y0, int(staff.top - 0.1 * spacing))
    region = (image[y0:y1, bars[0] : bars[-1]] < 128).astype(np.uint8)
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(region, connectivity=8)
    boxes = [tuple(int(value) for value in stats[index]) for index in range(1, count)]
    found: list[float] = []
    for x, y, w, h, area in boxes:
        if not (1.5 * spacing <= w <= 2.8 * spacing and 0.8 * spacing <= h <= 1.6 * spacing) or area > 0.45 * w * h:
            continue
        for dx, dy, dw, dh, _darea in boxes:
            centre = dx + dw / 2.0
            if (
                0.15 * spacing <= max(dw, dh) <= 0.45 * spacing
                and x + w / 3.0 <= centre <= x + 2 * w / 3.0
                and y + h / 3.0 <= dy + dh / 2.0 <= y + h + 0.2 * spacing
            ):
                found.append(bars[0] + x + w / 2.0)
                break
    return found

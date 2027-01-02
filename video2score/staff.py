"""Detect score systems: evenly spaced horizontal staff lines, notation kind, horizontal extent, and barlines."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


# Max gap (in standard staff spaces) from the bottom line of a standard staff to the top line of its paired TAB (which has wider spacing): horizontal scrolling scores often place the TAB far below.
_TAB_APART = 12.0


@dataclass(frozen=True)
class Staff:
    """A group of evenly spaced staff lines. `lines` holds each line's y-coordinate from top to bottom."""

    lines: tuple[float, ...]
    spacing: float
    left: int
    right: int
    # A 5-string bass TAB also has 5 lines; find_systems marks it when paired with a standard staff.
    tab_hint: bool = False

    @property
    def top(self) -> float:
        return self.lines[0]

    @property
    def bottom(self) -> float:
        return self.lines[-1]

    @property
    def count(self) -> int:
        return len(self.lines)

    @property
    def kind(self) -> str:
        """Five lines represent a standard staff (5-string TAB is flagged separately); 4, 6, or 7 lines represent TAB."""
        return "staff" if self.count == 5 and not self.tab_hint else "tab"


@dataclass(frozen=True)
class System:
    """A single score system. A standard staff and its adjacent TAB belong to the same system, and barlines are sliced using the TAB."""

    staves: tuple[Staff, ...]
    bars: tuple[int, ...]
    # Right edge of the score box used as a boundary when the system continues beyond the box; the measure touching it is truncated (see _with_line_ends).
    edge: int | None = None
    # Only the upper portion of this system is visible at the bottom edge of the frame: staves are completed from a full system, with lower lines lying outside the frame (measures._cut_row).
    clipped: bool = False

    @property
    def top(self) -> float:
        return min(staff.top for staff in self.staves)

    @property
    def bottom(self) -> float:
        return max(staff.bottom for staff in self.staves)

    @property
    def spacing(self) -> float:
        return min(staff.spacing for staff in self.staves)

    @property
    def left(self) -> int:
        return min(staff.left for staff in self.staves)

    @property
    def right(self) -> int:
        return max(staff.right for staff in self.staves)

    @property
    def kind(self) -> str:
        """'staff', 'tab', or 'staff+tab'."""
        kinds = sorted({staff.kind for staff in self.staves}, key=("staff", "tab").index)
        return "+".join(kinds)

    @property
    def layout(self) -> tuple[tuple[int, float], ...]:
        """Line count, offset relative to the top line (in staff spaces), and kind for each staff group. Consistent across systems in the same score."""
        base = self.top
        spacing = self.spacing
        return tuple(
            (staff.count, round((staff.top - base) / spacing, 1), staff.kind) for staff in self.staves
        )


def find_staves(gray: np.ndarray, cover: float = 0.40, scale: float = 1.0) -> list[Staff]:
    """Collect evenly spaced long horizontal lines in order of 6, then 5, then 4 lines. See `line_centers` for `cover`.
    `scale`: how much `gray` was enlarged from the video frame (see `_add_soft_lines`)."""
    height, width = gray.shape
    # line_centers also needs this mask, so compute it once and pass it in. Too-small images return empty immediately in line_centers.
    thin = _thin_dark(gray) if width >= 16 and height >= 16 else None
    if thin is not None and scale > 1.0:
        _add_soft_lines(gray, thin, cover, scale)
    centers = line_centers(gray, cover, thin)
    if len(centers) < 4:
        return []
    # Coverage fraction and longest continuous run of thin horizontal strokes along each candidate line (checking ±1 row).
    extents = [_row_extent(thin, y) for y in centers]
    kept = [index for index in range(len(centers)) if not _wedged(centers, extents, index)]
    centers, extents = [centers[index] for index in kept], [extents[index] for index in kept]
    used = [False] * len(centers)
    found: list[tuple[float, ...]] = []

    def accept(count: int) -> None:
        candidates: list[tuple[bool, float, int]] = []
        for start in range(len(centers) - count + 1):
            if any(used[start : start + count]):
                continue
            group = centers[start : start + count]
            gaps = [group[index + 1] - group[index] for index in range(count - 1)]
            median = sum(gaps) / len(gaps)
            if median < 4 or median > max(80.0, height * 0.08):
                continue
            if max(abs(gap - median) for gap in gaps) > max(2.0, median * 0.30):
                continue
            # Reject 6-line groups whose outer line looks like a row of ledger lines (which would swallow a 5-line staff as a 6-string TAB);
            # for 5- or 4-line groups, deprioritize them so the shifted group without ledger lines is chosen first
            # (genuine TAB strings heavily broken by fret numbers still get accepted when no competing group exists).
            # At lower cover thresholds (page view), a row of level beams above/below a staff can also form a fake line
            # one staff space away with much sparser coverage (< 40% of the fullest line); deprioritize it the same way to avoid ties.
            # Not the median: several ledger rows of a high passage outnumber the staff lines grouped with them.
            group_extents = extents[start : start + count]
            fullest = max(fraction for fraction, _longest in group_extents)
            doubtful = _ledger_end(group_extents, median) or min(group_extents[0][0], group_extents[-1][0]) < 0.4 * fullest
            if doubtful and count == 6:
                continue
            tightness = sum((gap - median) ** 2 for gap in gaps)
            candidates.append((doubtful, tightness, start))
        candidates.sort()
        for _doubtful, _tightness, start in candidates:
            if any(used[start : start + count]):
                continue
            for index in range(start, start + count):
                used[index] = True
            found.append(tuple(centers[start : start + count]))

    accept(6)
    accept(5)
    accept(4)
    # If an inner line of a 5-line staff is heavily occluded by dense noteheads/beams and drops below `cover`,
    # leaving 4 lines with a 2-space gap in the middle, search that midpoint at a lower threshold and restore it.
    # Only interior lines are restored, never outer lines (which are ledger-line positions).
    faint: list[float] | None = None
    for start in range(len(centers) - 3):
        if any(used[start : start + 4]):
            continue
        group = list(centers[start : start + 4])
        gaps = [group[index + 1] - group[index] for index in range(3)]
        big = max(range(3), key=gaps.__getitem__)
        small = [gap for index, gap in enumerate(gaps) if index != big]
        spacing = sum(small) / 2.0
        if not 4 <= spacing <= max(80.0, height * 0.08):
            continue
        tolerance = max(2.0, spacing * 0.20)
        if abs(small[0] - small[1]) > tolerance or abs(gaps[big] - 2.0 * spacing) > tolerance:
            continue
        if faint is None:
            faint = line_centers(gray, cover * 0.75, thin)
        middle = (group[big] + group[big + 1]) / 2.0
        restored = [y for y in faint if abs(y - middle) <= tolerance]
        if not restored:
            continue
        lines = sorted(group + [min(restored, key=lambda y: abs(y - middle))])
        if _ledger_end([_row_extent(thin, y) for y in lines], spacing):
            continue
        for index in range(start, start + 4):
            used[index] = True
        found.append(tuple(lines))
    found.sort(key=lambda lines: lines[0])
    for index, upper in enumerate(found):
        spacing = (upper[-1] - upper[0]) / (len(upper) - 1)
        if len(upper) != 4 or not _beside_tab(found, index):
            continue
        # Paired with a wider-spaced TAB right below or above, this group must be a 5-line standard staff: if its top or bottom line
        # was obscured by ties/notes slightly below `cover` (common near the end of horizontal scrolling scores where lines
        # span only ~40% of frame width), recover it at a lower threshold. Ledger lines are much sparser and excluded.
        if faint is None:
            faint = line_centers(gray, cover * 0.75, thin)
        dense = 0.75 * float(np.median([_row_extent(thin, y)[0] for y in upper]))

        def at_end(y: float) -> bool:
            return min(abs(y - (upper[0] - spacing)), abs(y - (upper[-1] + spacing))) <= max(2.0, 0.2 * spacing)

        ends = [(_row_extent(thin, y)[0], y) for y in faint if at_end(y) and _row_extent(thin, y)[0] >= dense]
        if not ends:
            # In a full screen of dense beamed notes, beams can run along the top/bottom staff line leaving only 20-30% thin-line visibility,
            # so the row is nearly solid with thin lines and beam ink. Ledger-line rows have plenty of whitespace and won't match.
            ends = [(filled, y) for y in line_centers(gray, cover * 0.5, thin) if at_end(y) and (filled := _row_filled(gray, thin, y)) >= 0.9]
        if ends:
            found[index] = tuple(sorted(upper + (max(ends)[1],)))
    for index, upper in enumerate(found):
        # Paired directly with a noticeably wider-spaced group (TAB, same ratio as _mark_five_string_tab), this group
        # must be a 5-line standard staff: one outer line of the 6 is a row of beams one staff space away; drop the sparser outer line.
        if len(upper) == 6 and _beside_tab(found, index):
            found[index] = upper[1:] if _row_extent(thin, upper[0])[0] < _row_extent(thin, upper[-1])[0] else upper[:-1]
    staves: list[Staff] = []
    for lines in found:
        spacing = (lines[-1] - lines[0]) / (len(lines) - 1)
        left, right = _line_extent(thin, lines, spacing)
        staves.append(Staff(lines=lines, spacing=spacing, left=left, right=right))
    return staves


# A line can only get lost by enlarging when it differs from paper by less than this (gray levels); beams and other ink are much darker.
_SOFT_LINE = 40


def _add_soft_lines(gray: np.ndarray, thin: np.ndarray, cover: float, scale: float) -> None:
    """Add to `thin` in-place the faint lines that enlarging blurred away: a pale line that fell between two pixel rows of the video
    becomes a soft stroke still shaded 3 px from its center, so compare it with paper as far away as in the video (3 px times `scale`).
    No darker ink may lie within that reach, as the strip between two beams also has darker rows on both sides.
    Only rows without a line nearby are added, leaving every line already found as it is."""
    reach = int(round(3 * scale))
    window = np.ones((2 * reach + 1, 1), np.uint8)
    ends = np.zeros_like(window)
    ends[[0, -1]] = 1
    surround = cv2.erode(gray, ends, borderType=cv2.BORDER_REPLICATE)
    contrast = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, window, borderType=cv2.BORDER_REPLICATE)
    soft = (cv2.subtract(surround, gray) >= 12) & (contrast < _SOFT_LINE)
    lines = (thin.mean(axis=1) >= cover).astype(np.uint8)[:, None]
    rows = (soft.mean(axis=1) >= cover) & (cv2.dilate(lines, window)[:, 0] == 0)
    thin[rows] |= soft[rows]


def _beside_tab(found: list[tuple[float, ...]], index: int) -> bool:
    """Return True if the next group below or above this one is close and noticeably wider-spaced, i.e. its TAB."""
    lines = found[index]
    spacing = (lines[-1] - lines[0]) / (len(lines) - 1)
    return any(
        max(other[0] - lines[-1], lines[0] - other[-1]) <= _TAB_APART * spacing and (other[-1] - other[0]) / (len(other) - 1) >= 1.15 * spacing
        for other in found[max(0, index - 1) : index] + found[index + 1 : index + 2]
    )


def _row_extent(thin: np.ndarray, y: float) -> tuple[float, int]:
    """Return the fraction of row `y` covered by thin horizontal strokes and the longest contiguous run (ignoring 1-2 px gaps)."""
    row = int(round(y))
    line = thin[max(0, row - 1) : row + 2].any(axis=0).astype(np.uint8)
    line = cv2.morphologyEx(line[None, :], cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))[0]
    edges = np.diff(np.concatenate(([0], line.astype(np.int8), [0])))
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return float(line.mean()), int(lengths.max()) if lengths.size else 0


def _row_filled(gray: np.ndarray, thin: np.ndarray, y: float) -> float:
    """Fraction of row `y` occupied by either thin horizontal strokes or dark ink (e.g., beams)."""
    rows = slice(max(0, int(round(y)) - 1), int(round(y)) + 2)
    return float((thin[rows].any(axis=0) | (gray[rows].min(axis=0) < 110)).mean())


def _wedged(centers: list[float], extents: list[tuple[float, int]], index: int) -> bool:
    """Detect a spurious line wedged between two staff lines (e.g., a row of level beams): sparser than both neighbors,
    while skipping it yields at least 4 evenly spaced lines. Keeping it would split the staff and leave only 4 lines."""
    if not 0 < index < len(centers) - 1 or extents[index][0] >= min(extents[index - 1][0], extents[index + 1][0]):
        return False
    gap = centers[index + 1] - centers[index - 1]
    count = 2
    for step in (-1, 1):
        near = index + step
        while 0 <= near + step < len(centers) and abs(abs(centers[near + step] - centers[near]) - gap) <= max(2.0, 0.2 * gap):
            near += step
            count += 1
    return count >= 4


def _ledger_end(cover: list[tuple[float, int]], spacing: float) -> bool:
    """Return True if the top or bottom line resembles a row of ledger lines: dense low notes each add a short ledger
    segment (~2 Sp wide) under the notehead that together can exceed 40% coverage, though sparser than interior lines.
    Genuine TAB strings heavily broken by fret numbers can also be sparse and short, so this is only a hint used by find_staves."""
    middle = float(np.median([fraction for fraction, _longest in cover[1:-1]]))
    return any(fraction < 0.75 * middle and longest < 2.5 * spacing for fraction, longest in (cover[0], cover[-1]))


def find_systems(
    rgb: np.ndarray,
    cover: float = 0.40,
    gray: np.ndarray | None = None,
    color: np.ndarray | None = None,
    open_end: bool = False,
    scale: float = 1.0,
) -> list[System]:
    """Group detected staves into systems and locate each system's barlines. See `line_centers` for `cover`.
    `gray` and `color` accept precomputed grayscale and chroma arrays (computed on demand if omitted).
    `open_end`: when staff lines extend all the way to the right image edge, treat the right edge as a truncated boundary (see `_with_line_ends`).
    `scale`: see `find_staves`."""
    if gray is None:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    staves = _mark_five_string_tab(find_staves(gray, cover, scale))
    if not staves:
        return []
    # Thin vertical stroke mask: reused by barline ink, dashed barline detection, and playhead filtering; compute once per image.
    columns3 = _thin_dark(gray, axis=1)
    ink = bar_ink(rgb, gray, staves, columns3, color)

    def staff_bars(staff: Staff) -> tuple[list[int], list[int]]:
        """Return 85%-span and 50%-span barline candidates. Darkness and hue are evaluated per line, so filter their union once before splitting."""
        dark = _dark_share(gray, staff)
        full = strong_bars(ink, staff.top, staff.bottom, 0.85, dark)
        part = strong_bars(ink, staff.top, staff.bottom, 0.5, dark)
        kept = set(_line_coloured(rgb, gray, staff, _dark_bars(gray, staff, sorted(set(full) | set(part)))))
        return [x for x in full if x in kept], [x for x in part if x in kept]

    found_bars = [staff_bars(staff) for staff in staves]
    bars = [full for full, _part in found_bars]
    # When the paired staff has a full barline, 50% coverage on the other staff suffices (a fixed corner watermark can occlude part of a barline).
    partial = [part for _full, part in found_bars]
    systems: list[System] = []
    for members in _system_groups(staves, bars, ink):
        chosen = [staves[index] for index in members]
        tab = [index for index in members if staves[index].kind == "tab"]
        bar_index = tab[0] if tab else members[0]
        # Barlines may break in the gap between standard staff and TAB, but must appear on every staff in the system
        # (excluding stems that only cross the standard staff or only the TAB).
        # Don't rely on TAB alone: if a watermark occludes the top 1-2 TAB strings, a full barline on the paired staff plus 50% on TAB is accepted.
        def crosses_all(x: int, lines: list[list[int]]) -> bool:
            return all(any(abs(x - other) <= 5 for other in lines[index]) for index in members)

        loose = [full + part for full, part in zip(bars, partial)]
        found = [x for x in bars[bar_index] if crosses_all(x, loose)]
        if len(members) >= 2:
            # Watermark occluding top 1-2 TAB strings: full barline on the other staff(s) and continuous across the lower 60% of TAB
            # (fading into live footage breaks lines sporadically and won't pass).
            base = staves[bar_index]
            lower = strong_bars(ink, base.bottom - 0.6 * (base.bottom - base.top), base.bottom, 0.95)
            others = [index for index in members if index != bar_index]
            found += [
                x
                for x in partial[bar_index]
                if all(abs(x - other) > 5 for other in found)
                and any(abs(x - other) <= 5 for other in lower)
                and all(any(abs(x - other) <= 5 for other in bars[index]) for index in others)
            ]
            # Multi-line repeat/final barlines may stay separate on wider-spaced TAB and miss the merged center on the standard staff: test their midpoint.
            found += [
                (a + b) // 2
                for a, b in zip(bars[bar_index], bars[bar_index][1:])
                if b - a <= base.spacing
                and a not in found
                and b not in found
                and all(any(abs((a + b) // 2 - other) <= 5 for other in loose[index]) for index in others)
            ]
            found.sort()
        if len(members) >= 2:
            # Dashed barlines (GP free-time sections): require matching columns on both standard staff and TAB (stems don't cross into TAB).
            # A colored playhead cursor over a background can also appear broken, so filter by hue like solid barlines.
            dashed = [_line_coloured(rgb, gray, staves[index], _dashed_bars(gray, staves[index], columns3)) for index in members]
            # A thin vertical line continuing through the gap between standard staff and TAB is a full-band playhead cursor, not a dashed barline.
            ordered = sorted((staves[index] for index in members), key=lambda staff: staff.top)
            gap_top = int(ordered[0].bottom + ordered[0].spacing)
            gap_bottom = int(ordered[-1].top - ordered[0].spacing)
            thin = columns3 if gap_bottom > gap_top else None
            for x in dashed[0]:
                if not all(any(abs(x - other) <= 3 for other in column) for column in dashed[1:]) or not all(abs(x - bar) > 8 for bar in found):
                    continue
                if thin is not None and float(thin[gap_top:gap_bottom, max(0, x - 1) : x + 2].any(axis=1).mean()) > 0.3:
                    continue
                found.append(x)
            # A score fading in or out has no barlines of full strength.
            if len(found) >= 2:
                found += _hairline_bars(rgb, gray, ordered, columns3, found)
            found.sort()
        if tab:
            found = [x for x in found if not strum_arrow(ink, staves[bar_index].top, staves[bar_index].bottom, staves[bar_index].spacing, x)]
        if found:
            found = [_beside_outline(ink, chosen, x) for x in found]
            # Playhead cursors span the entire band top-to-bottom whereas barlines stay within the staves: drop lines extending above and below.
            found = [x for x in found if not _through_band(columns3, gray, chosen, x)]
            if len(chosen) == 1 and chosen[0].kind == "tab":
                found = [x for x in found if _fills_spaces(ink, chosen[0], x) and not _stem_through(columns3, gray, chosen[0], x)]
            found = [bar for x in found if (bar := _beside_box(rgb, gray, chosen, x)) is not None]
        system = System(staves=tuple(chosen), bars=tuple(found))
        systems.append(_with_line_ends(system, gray, open_end))
    return systems


def _through_band(thin: np.ndarray, gray: np.ndarray, staves: list[Staff], x: int) -> bool:
    """Return True if the vertical line at `x` extends ~2 Sp both above (measure-number zone) and below (stem zone) the staves.
    If cropped by frame edges, check only the visible part and stay inconclusive below 0.9 Sp.
    When the band bottom is < 2 Sp below the staves, the cursor stops at the band edge: if the top extension is full,
    a continuous 0.9 Sp extension from the bottom staff line downward suffices.
    Rows occluded by noteheads/ledger lines still count as connected, provided >= 30% show the thin line itself.
    If the segment inside the staves is much darker than outside, a cursor is overlapping a real barline (keep it; check ±7 px
    for merged double barlines). Large background luminance differences across `x` indicate a box/page edge rather than a cursor."""
    first = min(staves, key=lambda staff: staff.top)
    last = max(staves, key=lambda staff: staff.bottom)
    # Cursors reach out by standard staff spaces, also above a wider-spaced TAB on top.
    unit = next((staff.spacing for staff in staves if staff.kind == "staff"), first.spacing)
    spans = (
        (first.top - 2.5 * unit, first.top - 0.5 * unit),
        (last.bottom + 0.5 * last.spacing, last.bottom + 2.5 * last.spacing),
    )
    columns = slice(max(0, x - 7), x + 8)
    outside = []
    for below, (low, high) in enumerate(spans):
        y0, y1 = max(0, int(round(low))), min(thin.shape[0], int(round(high)))
        if y1 - y0 < 0.9 * unit:
            return False
        line = thin[y0:y1, max(0, x - 2) : x + 3].any(axis=1)
        covered = gray[y0:y1, max(0, x - 1) : x + 2].max(axis=1) < 140
        if line.mean() < 0.3 or (line | covered).mean() < 0.8:
            if not below:
                return False
            # Count downward from 3 rows below the bottom staff line (clearing the line itself) until the first break.
            y0 = int(round(last.bottom)) + 3
            line = thin[y0:y1, max(0, x - 2) : x + 3].any(axis=1)
            y1 = y0 + (len(line) if line.all() else int(np.argmin(line)))
            if y1 - y0 < 0.9 * unit:
                return False
            line = line[: y1 - y0]
        # Inspect only rows where the thin line is visible (rows covered by noteheads have ink on both sides).
        shown = gray[y0:y1][line]
        left, right = shown[:, max(0, x - 12) : max(1, x - 5)], shown[:, x + 6 : x + 13]
        # Above the staves, a number printed on one side of the cursor darkens that side but leaves some of its paper.
        if right.size and all(abs(float(np.percentile(left, part)) - float(np.percentile(right, part))) > 40 for part in ((50,) if below else (50, 90))):
            return False
        outside.append(shown[:, columns].min(axis=1))
    rows = [row for staff in staves for row in range(int(staff.top) + 1, int(staff.bottom)) if all(abs(row - line) > 2 for line in staff.lines)]
    return not rows or float(np.median(gray[rows, columns].min(axis=1))) >= float(np.median(np.concatenate(outside))) - 40


def _fills_spaces(ink: np.ndarray, tab: Staff, x: int) -> bool:
    """A barline fills every space between the strings; the parentheses of a held chord line up into a column too, but leave gaps."""
    # `x` may be the middle of a double barline.
    around = cv2.dilate((ink[:, max(0, x - 8) : x + 9] > 0).astype(np.uint8), np.ones((1, 3), np.uint8))
    spaces = [around[int(upper) + 2 : int(lower) - 1].mean(axis=0) for upper, lower in zip(tab.lines, tab.lines[1:])]
    return bool((np.min(spaces, axis=0) >= 0.9).any())


def _stem_through(thin: np.ndarray, gray: np.ndarray, tab: Staff, x: int) -> bool:
    """In a TAB-only score the rhythm stem of a top-string note crosses all the strings: it runs on below the last one just as dark, where a barline ends."""
    y0, y1 = int(round(tab.bottom)) + 3, int(round(tab.bottom + tab.spacing))
    if y1 > thin.shape[0] or not thin[y0:y1, max(0, x - 2) : x + 3].any(axis=1).all():
        return False
    columns = slice(max(0, x - 2), x + 3)
    inside = [row for row in range(int(tab.lines[-2]) + 3, int(tab.bottom) - 2)]
    return abs(float(np.median(gray[y0:y1, columns].min(axis=1))) - float(np.median(gray[inside][:, columns].min(axis=1)))) <= 40


def strum_arrow(ink: np.ndarray, top: float, bottom: float, spacing: float, x: int) -> bool:
    """True if the vertical line at `x` is a strum-direction arrow on a TAB (outer strings at `top` and `bottom`): next to an outer string
    it widens on both sides into a head narrower than a string space. A tie arc crossing a barline there is wider."""
    near, far, wide = max(2, int(round(0.15 * spacing))), int(round(spacing)), int(round(0.6 * spacing))
    y0, y1 = int(round(top)), int(round(bottom))
    x = min(range(max(0, x - 5), min(ink.shape[1], x + 6)), key=lambda column: (-int((ink[y0:y1, column] > 0).sum()), abs(column - x)))  # The caller's centre may be off
    if x - wide < 0 or x + wide >= ink.shape[1]:
        return False
    window = np.pad(ink[max(0, y0 - far) : y1 + far + 1, x - wide : x + wide + 1] > 0, ((max(0, far - y0), 0), (0, 0)))
    window = np.pad(window, ((0, 2 * far + y1 - y0 + 1 - len(window)), (0, 0)))
    left, right = (np.cumprod(side, axis=1).sum(axis=1) for side in (window[:, wide::-1], window[:, wide:]))
    shaft = slice(far + near + 1, len(window) - 2 * far)
    solid = window[:, wide - 1 : wide + 2].any(axis=1)
    left[:far] *= np.cumprod(solid[:far][::-1])[::-1]
    left[-far:] *= np.cumprod(solid[-far:])
    head = (left >= np.median(left[shaft]) + 2) & (right >= np.median(right[shaft]) + 2) & (left + right <= spacing)
    ends = (slice(0, far - near), slice(len(window) - far - int(round(0.7 * spacing)) - 1, len(window) - far - near - 1), slice(len(window) - far + near, None))
    if any(int(head[rows].sum()) >= 2 for rows in ends):
        return True
    # Wavy vertical arpeggio arrow: a single contiguous narrow shaft whose left edge, right edge, AND center ALL oscillate
    # periodically by >=1.2 px across >=6 half-cycles, whereas real barlines (single, double, hollow-thick, one-sided noisy,
    # or bicubic-flared symmetrically at string crossings) keep their center or at least one edge straight.
    rad = max(3, int(round(0.35 * spacing)))
    bx0, bx1 = max(0, x - rad), min(ink.shape[1], x + rad + 1)
    max_w = max(4, int(round(0.30 * spacing)))
    rows_ok: list[int] = []
    lefts: list[float] = []
    rights: list[float] = []
    centers: list[float] = []
    for row in range(max(0, y0), min(ink.shape[0], y1 + 1)):
        cols = np.flatnonzero(ink[row, bx0:bx1] > 0)
        if not cols.size or int(cols[-1] - cols[0] + 1) > max_w or np.any(np.diff(cols) > 1):
            continue
        rows_ok.append(row)
        left_x, right_x = float(cols[0] + bx0), float(cols[-1] + bx0)
        lefts.append(left_x)
        rights.append(right_x)
        centers.append(0.5 * (left_x + right_x))
    if len(rows_ok) < max(12, int(0.4 * (y1 - y0))):
        return False
    step = max(2, int(round(0.15 * spacing)))

    def _oscillates(values: list[float]) -> bool:
        arr = np.array(values)
        med = float(np.median(arr))
        if float(np.percentile(arr, 95) - np.percentile(arr, 5)) < 1.2:
            return False
        state = flips = 0
        last_row = -999
        for row, value in zip(rows_ok, values):
            if value >= med + 0.35 and state <= 0 and row - last_row >= step:
                if state < 0:
                    flips += 1
                state, last_row = 1, row
            elif value <= med - 0.35 and state >= 0 and row - last_row >= step:
                if state > 0:
                    flips += 1
                state, last_row = -1, row
        return flips >= 6

    return _oscillates(centers) and _oscillates(lefts) and _oscillates(rights)


def _beside_outline(ink: np.ndarray, staves: list[Staff], x: int) -> int:
    """Exclude the playback measure outline box from merged vertical lines around `x` and return the barline column.
    Barlines stay within the staves whereas outline borders extend above and below right inside the barlines;
    averaging the two would shift measures by a few pixels on every step, mimicking a page turn.
    If none or all lines extend beyond the staves (e.g., playhead overlapping a barline), return `x` unchanged."""
    first, last = min(staves, key=lambda staff: staff.top), max(staves, key=lambda staff: staff.bottom)
    x0 = max(0, x - 14)
    window = ink[:, x0 : x + 15] > 0
    spans = [window[int(round(staff.top)) : int(round(staff.bottom)) + 1].mean(axis=0) >= 0.85 for staff in staves]
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.all(spans, axis=0).astype(np.int8), [0]])))
    lines = list(zip(edges[::2], edges[1::2]))
    above = slice(max(0, int(round(first.top - 0.7 * first.spacing))), max(0, int(round(first.top - 0.2 * first.spacing))))
    below = slice(int(round(last.bottom + 0.2 * last.spacing)), int(round(last.bottom + 0.7 * last.spacing)))
    if above.stop <= above.start or below.stop > ink.shape[0]:
        return x
    kept = [(a, b) for a, b in lines if not all(window[rows, a:b].any(axis=1).mean() >= 0.9 for rows in (above, below))]
    return x if len(kept) in (0, len(lines)) else x0 + int(round((kept[0][0] + kept[-1][1] - 1) / 2))


def _beside_box(rgb: np.ndarray, gray: np.ndarray, staves: list[Staff], x: int) -> int | None:
    """Remove the border of a semi-transparent active-beat highlight box around `x`, returning the barline column or None if only a box border.
    A box border separates a tinted side from an untinted side and is much lighter than staff lines (full-measure highlights end on a true barline
    as dark as the tinted staff lines). If a border merged with an adjacent barline, keep the dark line. Must look like a border on all staves to reject."""
    if x < 9 or x + 9 > gray.shape[1]:
        return x
    for staff in staves:
        lines = [int(round(y)) for y in staff.lines]
        rows = np.asarray([row for row in range(lines[0], lines[-1] + 1) if all(abs(row - line) > 2 for line in lines)])
        if not rows.size:
            return x
        sides = (slice(x - 9, x - 5), slice(x + 6, x + 10))
        left, right = (np.median(rgb[rows, side].reshape(-1, 3).astype(np.float32), axis=0) for side in sides)
        if np.abs(_tint(left) - _tint(right)).max() < 30:
            return x
        tinted = sides[int(np.abs(_tint(right)).max() > np.abs(_tint(left)).max())]
        line = float(np.median([gray[y - 1 : y + 2, tinted].min(axis=0) for y in lines]))
        dark = np.flatnonzero(np.median(gray[rows, x - 8 : x + 9], axis=0) < line + 30)
        if dark.size:
            # Keep x unchanged if it is already dark (an adjacent cursor can also be dark).
            return x if np.abs(dark - 8).min() <= 1 else x - 8 + int(round((dark[0] + dark[-1]) / 2))
    return None


def _dashed_bars(gray: np.ndarray, staff: Staff, columns3: np.ndarray | None = None) -> list[int]:
    """Detect thin dashed vertical barlines crossing `staff`: inspect only rows between staff lines (staff-line rows are dark horizontally),
    requiring 25-80% ink coverage broken into >= 3 runs (solid barlines and stems form a single run).
    `columns3`: precomputed `_thin_dark(gray, axis=1)` to avoid recomputation."""
    top, bottom = int(round(staff.top)), int(round(staff.bottom))
    if bottom - top < 8:
        return []
    rows = [row for row in range(top, bottom + 1) if all(abs(row - line) > 2 for line in staff.lines)]
    if not rows:
        return []
    thin = _thin_dark(gray, axis=1) if columns3 is None else columns3
    band = thin[rows, staff.left : staff.right] & (gray[rows, staff.left : staff.right] < 160)
    dark = _dark_share(gray, staff)
    fraction = band.mean(axis=0)
    starts = np.diff(np.vstack([np.zeros((1, band.shape[1]), bool), band]).astype(np.int8), axis=0) == 1
    runs = starts.sum(axis=0)
    columns = np.flatnonzero((fraction >= 0.25) & (fraction <= 0.8) & (runs >= 3)).tolist()
    groups: list[list[int]] = []
    for column in columns:
        if groups and column - groups[-1][-1] <= 2:
            groups[-1].append(column)
        else:
            groups.append([column])
    # Measure each staff space individually: dashed lines are intermittent in every space, whereas stems and TAB '1's fill 1-2 spaces and leave others empty.
    spaces = [
        [index for index, row in enumerate(rows) if upper < row < lower]
        for upper, lower in zip(staff.lines, staff.lines[1:])
    ]
    found = []
    for group in groups:
        if len(group) > 4:
            continue
        column = band[:, group].any(axis=1)
        partial = sum(1 for space in spaces if space and 0.15 <= float(column[space].mean()) <= 0.85)
        if partial * 3 < 2 * len([space for space in spaces if space]):
            continue
        # A dashed barline spans every space: reject if any space is completely full (flagged stem) or completely empty (TAB '1').
        if any(space and not 0.05 < float(column[space].mean()) < 0.95 for space in spaces):
            continue
        # A dashed barline is an isolated thin line with empty flanks a few pixels away (unlike clefs or vertical strokes of 'T'/'A'/'B').
        # Count thick strokes too: the stacked "4"s of a meter printed on both staves are otherwise broken stems with thin flanks.
        side = [staff.left + column for offset in range(3, 7) for column in (group[0] - offset, group[-1] + offset) if 0 <= column < band.shape[1]]
        if side and float(dark[side].mean()) > 0.08:
            continue
        found.append(staff.left + int(round(sum(group) / len(group))))
    return found


def _dark_share(gray: np.ndarray, staff: Staff) -> np.ndarray:
    """Per image column, the share of the rows between the staff lines that is ink of any thickness."""
    lines = [int(round(y)) for y in staff.lines]
    between = [row for row in range(max(0, lines[0]), min(gray.shape[0], lines[-1] + 1)) if all(abs(row - line) > 2 for line in lines)]
    if not between:
        return np.zeros(gray.shape[1])
    paper = float(np.percentile(gray[lines[0] : lines[-1] + 1, staff.left : staff.right], 75))
    level = float(np.median(gray[lines, staff.left : staff.right]))
    return (gray[between] < min(160.0, (level + paper) / 2.0)).mean(axis=0)


def _mark_five_string_tab(staves: list[Staff]) -> list[Staff]:
    """When two 5-line staves are stacked closely and one has noticeably wider spacing, mark that one as a 5-string bass TAB (GP TAB spacing is ~1.5x standard staff)."""
    from dataclasses import replace

    marked = list(staves)
    ordered = sorted(range(len(marked)), key=lambda index: marked[index].top)
    for upper, lower in zip(ordered, ordered[1:]):
        a, b = marked[upper], marked[lower]
        if a.count != 5 or b.count != 5 or a.tab_hint:
            continue
        close = b.top - a.bottom <= _TAB_APART * min(a.spacing, b.spacing)
        if close and b.spacing >= 1.15 * a.spacing:
            marked[lower] = replace(b, tab_hint=True)
        elif close and a.spacing >= 1.15 * b.spacing:
            marked[upper] = replace(a, tab_hint=True)
    return marked


def _dark_bars(gray: np.ndarray, staff: Staff, bars: list[int]) -> list[int]:
    """Keep barline candidates that are as dark as the staff lines; playheads and artwork outlines are thin but noticeably lighter."""
    if not bars:
        return bars
    y0 = int(round(staff.top))
    y1 = int(round(staff.bottom)) + 1
    line_rows = [int(round(y)) for y in staff.lines]
    line_level = float(np.median(gray[line_rows, staff.left : staff.right]))
    paper = float(np.percentile(gray[y0:y1, staff.left : staff.right], 75))
    limit = (line_level + paper) / 2.0
    between = [row for row in range(y0, y1) if all(abs(row - line) > 2 for line in line_rows)]
    if not between:
        return bars
    # After merging double barlines, the center falls in the gap between the two lines; take the darkest nearby column.
    darkest = _window_medians(gray, between, bars).min(axis=1)
    return [x for x, level in zip(bars, darkest) if level <= limit]


def _window_medians(gray: np.ndarray, between: list[int], bars: list[int]) -> np.ndarray:
    """Median grayscale across `between` rows for columns `x-6..x+6` of each barline, shape (num_bars, 13), with out-of-bounds as inf.
    Vectorized across all barlines because per-bar np.median call overhead dominates (called every frame per system)."""
    width = gray.shape[1]
    xs = np.asarray(bars)[:, None] + np.arange(-6, 7)
    medians = np.median(gray[np.asarray(between)[:, None, None], np.clip(xs, 0, width - 1)], axis=0)
    medians[(xs < 0) | (xs >= width)] = np.inf
    return medians


def _line_coloured(rgb: np.ndarray, gray: np.ndarray, staff: Staff, bars: list[int]) -> list[int]:
    """Keep barline candidates matching the hue of the staff lines. A playhead cursor (e.g., light green over a purple highlight)
    can be low-chroma and dark enough, yet differ in hue.

    Compare against immediately adjacent staff lines so both share any semi-transparent highlight tint. Compare hue only
    (subtracting the 3-channel mean), not lightness: GP staff lines are gray while barlines are black.
    """
    if not bars:
        return bars
    y0 = int(round(staff.top))
    y1 = int(round(staff.bottom)) + 1
    line_rows = [int(round(y)) for y in staff.lines]
    between = [row for row in range(y0, y1) if all(abs(row - line) > 2 for line in line_rows)]
    if not between:
        return bars
    if not line_rows:
        return []
    width = gray.shape[1]
    medians = _window_medians(gray, between, bars)
    shown = np.isfinite(medians).any(axis=1)
    # Barline color: median RGB over `between` rows at the darkest nearby column (merged double barlines center on the gap).
    # Convert only the sampled pixels to float: casting the whole frame is slower than this entire function.
    columns = np.asarray(bars)[shown] - 6 + np.argmin(medians[shown], axis=1)
    bar = np.median(rgb[np.asarray(between)[:, None], columns].astype(np.float32), axis=0)
    matched = np.zeros(len(columns), bool)
    # Check left and right sides separately; either matching is enough since system-start/end barlines have staff lines on only one side.
    for offsets in (np.arange(-12, -7), np.arange(8, 13)):
        sides = columns[:, None] + offsets
        whole = ((sides >= 0) & (sides < width)).all(axis=1)
        line = np.zeros_like(bar)
        found = whole.copy()
        if whole.any():
            line[whole] = _line_colours(rgb, gray, line_rows, sides[whole])
        for index in np.flatnonzero(~whole):
            # Fewer than 5 columns available near frame edges: compute individually.
            part = _line_colour(rgb, gray, line_rows, [int(c) for c in sides[index] if 0 <= c < width])
            if part is not None:
                line[index], found[index] = part, True
        matched |= found & (np.abs(_tint(bar) - _tint(line)).max(axis=1) <= 30)
    return [x for x, keep in zip([x for x, seen in zip(bars, shown) if seen], matched) if keep]


def _tint(colour: np.ndarray) -> np.ndarray:
    """Hue/tint vector: subtract the mean across RGB channels (grays become 0). Operates on the last axis for batched colors."""
    return colour - colour.mean(axis=-1, keepdims=True)


def _line_colour(colour: np.ndarray, gray: np.ndarray, line_rows: list[int], columns: list[int]) -> np.ndarray | None:
    """Median RGB color of staff lines across `columns`. Staff lines are 1-2 px thick, so pick the darkest pixel within ±1 row per line."""
    if not line_rows or not columns:
        return None
    cols = np.asarray(columns)
    samples = []
    for row in line_rows:
        rows = np.asarray([r for r in (row - 1, row, row + 1) if 0 <= r < gray.shape[0]])
        # Darkest row per column in the ±1 band (ties favor the upper row, matching argmin).
        darkest = rows[np.argmin(gray[rows[:, None], cols], axis=0)]
        samples.append(colour[darkest, cols])
    return np.median(np.concatenate(samples).astype(np.float32), axis=0)


def _line_colours(colour: np.ndarray, gray: np.ndarray, line_rows: list[int], columns: np.ndarray) -> np.ndarray:
    """Batched `_line_colour`: `columns` has shape (num_groups, num_cols), all in bounds; returns shape (num_groups, 3)."""
    samples = []
    for row in line_rows:
        rows = np.asarray([r for r in (row - 1, row, row + 1) if 0 <= r < gray.shape[0]])
        darkest = rows[np.argmin(gray[rows[:, None, None], columns], axis=0)]
        samples.append(colour[darkest, columns])
    return np.median(np.concatenate(samples, axis=1).astype(np.float32), axis=1)


def _with_line_ends(system: System, gray: np.ndarray, open_end: bool = False) -> System:
    """When staff lines terminate inside the frame, use both ends as system boundaries alongside barlines.
    A system closes with a barline. If its lines stop without one, or background luminance changes outside the right end, it is the score box edge and the system
    continues past it: still include it as a boundary (so the clipped cell aids tracking), but record it in `edge` so full observations take priority during synthesis.
    `open_end`: when staff lines run all the way to the right image edge (e.g., final measure cut off before video ends), also mark the right edge as truncated."""
    bars = list(system.bars)
    reach = max(6.0, system.spacing)
    ends = []
    if system.left > 3:
        ends.append(system.left)
    edge = None
    if system.right < gray.shape[1] - 3:
        ends.append(system.right - 1)
        if _frame_edge(gray, system, system.right - 1) or not _closing_stroke(gray, system, system.right - 1):
            edge = system.right - 1
    elif bars and system.right - bars[-1] <= reach and _box_frame(gray, system, bars[-1]):
        edge = bars[-1]
    elif open_end:
        ends.append(system.right - 1)
        edge = system.right - 1
    for x in ends:
        if all(abs(x - bar) > reach for bar in bars):
            bars.append(x)
        elif x == edge:
            edge = None
    return System(staves=system.staves, bars=tuple(sorted(bars)), edge=edge)


# Grayscale median difference (between rows within 1 Sp inside vs. outside the right line end) indicating a score-box edge rather than the end of the system.
_EDGE_STEP = 10.0


def _box_frame(gray: np.ndarray, system: System, x: int) -> bool:
    """Return True if the "barline" at `x` next to the image border is the dark frame of the score box: unlike a closing barline it also runs on above and below the staves."""
    reach = int(round(system.spacing))
    if x - reach < 0 or x + 5 > gray.shape[1]:
        return False
    for first, last in ((system.top - 2 * reach, system.top - 0.5 * reach), (system.bottom + 0.5 * reach, system.bottom + 2 * reach)):
        rows = slice(max(0, int(first)), max(0, int(last)))
        beside, beyond = gray[rows, x - reach : x - 1], gray[rows, x + 1 : x + 5]
        if not beside.size or float(np.median(np.median(beside, axis=1) - beyond.max(axis=1))) <= 3 * _EDGE_STEP:
            return False
    return True


def _closing_stroke(gray: np.ndarray, system: System, x: int) -> bool:
    """Return True if something upright runs down every staff at the right line end `x`, however faint, and stops with the staves: an undetected barline.
    One staff is enough if it runs all the way down it a little before `x`: a picture over the other hides the barline there and draws the line ends out."""
    reach = int(round(0.5 * system.spacing))

    def upright(staff: Staff, left: int) -> float:
        rows = [y for y in range(int(staff.top) + 1, int(staff.bottom)) if min(abs(y - line) for line in staff.lines) > 2]
        inner = np.median(gray[rows, max(0, left - 2 * reach) : max(1, left)], axis=1)
        return float((inner[:, None] - gray[rows, max(0, left) : x + reach + 1] > 12).mean(axis=0).max())

    return min(upright(staff, x - reach) for staff in system.staves) >= 0.7 or max(upright(staff, x - 4 * reach) for staff in system.staves) >= 0.98


def _frame_edge(gray: np.ndarray, system: System, x: int) -> bool:
    reach = int(round(system.spacing))
    if x - reach < 0 or x + reach > gray.shape[1]:
        return False
    rows = np.arange(int(system.top), int(system.bottom) + 1)
    lines = np.concatenate([np.asarray(staff.lines, float) for staff in system.staves])
    rows = rows[np.abs(rows[:, None] - lines[None, :]).min(axis=1) > 2]
    if rows.size == 0:
        return False
    inside = np.median(gray[rows, x - reach : x - 1], axis=1)
    outside = np.median(gray[rows, x + 2 : x + reach], axis=1)
    return float(np.median(np.abs(inside.astype(np.float32) - outside))) > _EDGE_STEP


def bar_ink(
    rgb: np.ndarray,
    gray: np.ndarray,
    staves: list[Staff],
    columns3: np.ndarray | None = None,
    color: np.ndarray | None = None,
) -> np.ndarray:
    """Mask of candidate barline pixels: dark, uncolored, and brighter on both left and right sides.

    Vertical edges of gray background artwork are bright on only one side; playheads and highlight boxes are colored;
    all are excluded. Rows on staff lines are dark horizontally and cannot be measured as thin vertical strokes, so treat dark pixels there as ink.
    `columns3` and `color` accept precomputed `_thin_dark(gray, axis=1)` and `chroma(rgb)`.
    """
    vertical = (_thin_dark(gray, axis=1) if columns3 is None else columns3) | _thin_dark(gray, 7, axis=1)
    # Use chroma instead of HSV saturation: black lines under a green highlight have high saturation but low chroma.
    # Measure excess chroma over the horizontal neighborhood: a semi-transparent highlight tints the entire region (including barlines),
    # whereas a playhead cursor is a thin colored line with much higher chroma than its flanks.
    color = chroma(rgb) if color is None else color
    around = cv2.morphologyEx(color, cv2.MORPH_OPEN, np.ones((1, 9), np.uint8))
    coloured = (cv2.subtract(color, around) >= 60).astype(np.uint8)
    ink = vertical & (gray < 140) & (coloured == 0)
    # Video compression smears color into adjacent fringe columns that stay dark; true barlines are much darker (< 100) and survive next to a cursor.
    ink &= (cv2.dilate(coloured, np.ones((1, 3), np.uint8)) == 0) | (gray < 100)
    for staff in staves:
        for y in staff.lines:
            row = int(round(y))
            band = slice(max(0, row - 2), row + 3)
            # Check luminance only on staff-line rows, since vertical barlines remain dark where they cross staff lines.
            ink[band] |= gray[band] < 140
    return np.where(ink, np.uint8(255), np.uint8(0))


def _hairline_bars(rgb: np.ndarray, gray: np.ndarray, staves: list[Staff], columns3: np.ndarray, found: list[int]) -> list[int]:
    """Barlines no darker than the staff lines, besides those `found`: low-resolution scores print both as a gray hairline, whose shade depends on
    where it falls between pixels. `staves`: standard staff and TAB of one system, from top to bottom."""
    lines = [[int(round(y)) for y in staff.lines] for staff in staves]
    level = max(140.0, *(float(np.median(gray[rows, staff.left : staff.right])) + 8.0 for rows, staff in zip(lines, staves)))
    faint = columns3 & (gray < level)
    gap = faint[int(staves[0].bottom + staves[0].spacing) : int(staves[-1].top - staves[0].spacing)]
    columns = []
    for rows, staff in zip(lines, staves):
        ink = faint.copy()
        for row in rows:
            ink[max(0, row - 2) : row + 3] |= gray[max(0, row - 2) : row + 3] < 140
        # As with darker barlines, half of the closer-spaced standard staff is enough when the line crosses all of TAB.
        cover = 0.85 if staff.kind == "tab" else 0.5
        bars = strong_bars(np.where(ink, np.uint8(255), np.uint8(0)), staff.top, staff.bottom, cover, _dark_share(gray, staff))
        columns.append(_line_coloured(rgb, gray, staff, bars))
    # Within 2 Sp of a barline it is another stroke or the rim of that barline.
    apart = 2.0 * min(staff.spacing for staff in staves)
    between = [row for staff in staves for row in range(int(staff.top) + 1, int(staff.bottom)) if all(abs(row - line) > 2 for line in staff.lines)]

    def shade(x: int) -> float:
        return float(np.median(gray[between, max(0, x - 2) : x + 3].min(axis=1)))

    # Such a score has light barlines throughout: a single light one among black ones lies under an overlay fading in or out.
    lightest = float(np.median([shade(bar) for bar in found])) + 50.0
    return [
        x
        for x in columns[0]
        if all(any(abs(x - other) <= 3 for other in column) for column in columns[1:])
        and all(abs(x - bar) > apart for bar in found)
        and shade(x) <= lightest
        # A cursor is as dark between the staves as on them; next to a stem, the center found lies a few pixels off the cursor.
        and not (len(gap) and float(gap[:, max(0, x - 6) : x + 7].any(axis=1).mean()) > 0.3)
    ]


def chroma(rgb: np.ndarray) -> np.ndarray:
    """Max RGB channel minus min RGB channel: near 0 for neutrals/grays, high for colored highlights and playheads."""
    red, green, blue = cv2.split(rgb)
    return cv2.subtract(cv2.max(cv2.max(red, green), blue), cv2.min(cv2.min(red, green), blue))


def level_steps(strip: np.ndarray, reach: int) -> np.ndarray:
    """Detect full-width horizontal luminance transitions: entry `i` flags a step between row `i` and row `i+1`.
    Requires most columns to brighten or darken in the same direction (ruling out notes, digits, and artwork strokes),
    and requires luminance to remain different `reach` rows away on each side (ruling out thin lines like volta brackets or borders)."""
    strip = strip.astype(np.int16)
    if len(strip) < 2:
        return np.zeros(0, bool)
    step = np.diff(strip, axis=0)
    edge = np.maximum((step > 6).mean(axis=1), (step < -6).mean(axis=1)) >= 0.5
    for index in np.flatnonzero(edge):
        outside, inside = strip[max(0, index - reach)], strip[min(len(strip) - 1, index + 1 + reach)]
        edge[index] = (np.abs(inside - outside) > 6).mean() >= 0.5
    return edge


def line_centers(gray: np.ndarray, cover: float = 0.40, thin: np.ndarray | None = None) -> list[float]:
    """Detect thin horizontal lines brighter on both top and bottom (excluding solid-block edges, which are bright on only one side).

    Staff lines are often broken into short segments by notes, so continuity isn't required—reaching `cover` fraction of row width suffices.
    """
    height, width = gray.shape
    if width < 16 or height < 16:
        return []
    fraction = (_thin_dark(gray) if thin is None else thin).mean(axis=1)
    rows = [index for index, value in enumerate(fraction) if value >= cover]
    if not rows:
        return []
    clusters: list[list[int]] = [[rows[0]]]
    for row in rows[1:]:
        if row - clusters[-1][-1] <= 3:
            clusters[-1].append(row)
        else:
            clusters.append([row])
    centers: list[float] = []
    for cluster in clusters:
        if len(cluster) <= 6:
            centers.append(sum(cluster) / len(cluster))
    return centers


def _thin_dark(gray: np.ndarray, radius: int = 3, axis: int = 0) -> np.ndarray:
    """Pixels at least 12 levels darker than both `radius` rows above and below (thin horizontal lines).
    With `axis=1`, compares `radius` columns left and right (thin vertical lines), equivalent to `_thin_dark(gray.T).T` without transposing."""
    gray = np.ascontiguousarray(gray)
    # Kernel has 1s only at its two endpoints, so erosion takes the darker of the two flanks without extra full-size temporaries.
    kernel = np.zeros((1, 2 * radius + 1) if axis == 1 else (2 * radius + 1, 1), np.uint8)
    kernel.flat[[0, -1]] = 1
    surround = cv2.erode(gray, kernel, borderType=cv2.BORDER_REPLICATE)
    return cv2.subtract(surround, gray, dst=surround) >= 12


def _line_extent(thin: np.ndarray, lines: tuple[float, ...], spacing: float) -> tuple[int, int]:
    """Horizontal column span [left, right) of the staff lines in this system, requiring a majority of lines to be present."""
    width = thin.shape[1]
    votes = np.zeros(width, np.int32)
    for y in lines:
        row = int(round(y))
        votes += thin[max(0, row - 1) : row + 2].any(axis=0).astype(np.int32)
    present = votes >= max(2, int(np.ceil(len(lines) * 0.6)))
    # Noteheads and digits break staff lines for a few pixels; bridge those gaps with morphological closing.
    gap = max(9, int(round(spacing * 2.5)))
    closed = cv2.morphologyEx(
        present.astype(np.uint8)[None, :],
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (gap, 1)),
    )[0].astype(bool)
    columns = np.flatnonzero(closed)
    if columns.size == 0:
        return 0, width
    # Take the longest contiguous segment so stray margin lines do not inflate the span.
    breaks = np.flatnonzero(np.diff(columns) > 1)
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [columns.size - 1]))
    best = int(np.argmax(columns[ends] - columns[starts]))
    return int(columns[starts[best]]), int(columns[ends[best]]) + 1


def _system_groups(staves: list[Staff], bars: list[list[int]], ink: np.ndarray) -> list[list[int]]:
    """Pair each standard staff with the TAB sharing its system line, else with its nearest TAB below or above.
    Standalone TAB staves are never merged with each other."""
    partner: dict[int, int] = {}
    # In page view the TAB of the next system can be nearer than a staff's own TAB, so settle pairs proven by the system line first.
    for index in range(len(staves) - 1):
        if {staves[index].kind, staves[index + 1].kind} == {"staff", "tab"} and _linked(ink, staves[index], staves[index + 1]):
            tab, staff = sorted((index, index + 1), key=lambda item: staves[item].kind == "staff")
            if tab not in partner and staff not in partner.values() and len(bars[tab]) >= 2:
                partner[tab] = staff
    for index, staff in enumerate(staves):
        if staff.kind != "staff" or index in partner.values():
            continue
        best: int | None = None
        best_distance: float | None = None
        for other, candidate in enumerate(staves):
            if candidate.kind != "tab" or other in partner:
                continue
            if len(bars[other]) < 2:
                continue
            distance = max(0.0, max(staff.top, candidate.top) - min(staff.bottom, candidate.bottom))
            limit = max((staff.bottom - staff.top) * 2.2, staff.spacing * 8.0)
            if candidate.spacing >= 1.15 * staff.spacing:
                limit = max(limit, staff.spacing * _TAB_APART)
            if distance <= limit and (best_distance is None or distance < best_distance):
                best = other
                best_distance = distance
        if best is not None:
            partner[best] = index
    groups: list[list[int]] = []
    for index, staff in enumerate(staves):
        if staff.kind == "tab" and index in partner:
            continue
        tabs = [tab for tab, owner in partner.items() if owner == index]
        groups.append([index, *tabs])
    groups.sort(key=lambda members: min(staves[item].top for item in members))
    return groups


def _linked(ink: np.ndarray, upper: Staff, lower: Staff) -> bool:
    """Return True if a vertical line at the left end of both staves runs on through the gap between them: the system line."""
    reach = max(3, int(round(0.3 * min(upper.spacing, lower.spacing))))
    if abs(upper.left - lower.left) > 2 * reach:
        return False
    left = min(upper.left, lower.left)
    gap = ink[int(upper.bottom) + 3 : int(lower.top) - 2, max(0, left - reach) : max(upper.left, lower.left) + reach + 1] > 0
    return bool(gap.size and gap.any(axis=1).mean() >= 0.9)


def strong_bars(ink: np.ndarray, top: float, bottom: float, cover: float = 0.85, dark: np.ndarray | None = None) -> list[int]:
    """Detect thin vertical lines spanning at least `cover` of the staff height; on TAB these are barlines, as stems rarely span the full height.
    `dark` (`_dark_share`): keeps the strokes of a meter printed right after a barline from being averaged into it."""
    y0 = int(round(top))
    y1 = int(round(bottom))
    if y1 - y0 < 8 or ink.shape[1] < 8:
        return []
    fraction = ink[y0 : y1 + 1].mean(axis=0) / 255.0
    columns = np.flatnonzero(fraction >= cover).tolist()
    if not columns:
        return []
    groups: list[list[int]] = [[columns[0]]]
    for column in columns[1:]:
        if column - groups[-1][-1] <= 4:
            groups[-1].append(column)
        else:
            groups.append([column])
    # Solid filled blocks span many columns; even a thick final barline is narrower than 25% of the staff height.
    widest = max(4, int((y1 - y0) * 0.25))
    groups = [group for group in groups if len(group) <= widest]
    centers = [int(round(sum(group) / len(group))) for group in groups]
    if dark is not None:
        # A digit's stem stops short of the outer lines and has the rest of the digit beside it (ink from top to bottom there is another barline stroke or a dark background).
        full = [float(fraction[group].max()) >= 0.95 for group in groups]
        bars = [center for center, whole in zip(centers, full) if whole]

        def is_glyph(group: list[int]) -> bool:
            sides = [side for side in (dark[max(0, group[0] - 6) : max(0, group[0] - 2)], dark[group[-1] + 3 : group[-1] + 7]) if side.size]
            return any(side.mean() > 0.25 for side in sides) and all(side.max() < 0.95 for side in sides)

        centers = [
            center for center, whole, group in zip(centers, full, groups)
            if whole or not any(abs(center - bar) <= 32 for bar in bars) or not is_glyph(group)
        ]
    merged: list[int] = []
    for center in centers:
        if merged and center - merged[-1] <= 14:
            merged[-1] = (merged[-1] + center) // 2
            continue
        merged.append(center)
    return merged


def legacy_systems(gray: np.ndarray) -> list[tuple[float, float, float, int]]:
    """Return `(top, bottom, spacing, line_count)` tuples for legacy measure-number OCR and cropping helpers."""
    return [(staff.top, staff.bottom, staff.spacing, staff.count) for staff in find_staves(gray)]

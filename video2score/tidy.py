"""Clean up a voted measure image: redraw full staff lines, remove background residue, and erase video-printed measure numbers.

Takes an ink map (0..1, 1 = pure black) and staff geometry, modifying it in place.
- Staff lines: redraw standard staves continuously; break TAB lines where digits sit on them (sufficient vertical ink within half a staff space).
- Residue: drop components outside 5 staff spaces above / 3 below the staff, border-touching out-of-staff fragments, and large faint gray blobs.
- Measure numbers: erase small digit blobs above the staff near left/right barlines (re-engraved with verified numbers during layout).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Target ink darkness for redrawn staff lines and barlines.
_LINE = 0.9


@dataclass
class Geometry:
    """Staff line positions (absolute y) and barline columns inside a measure image."""

    spacing: float
    groups: list[tuple[list[float], bool]]  # (y-coordinates of this staff group, is_tab), standard staff first even if TAB is printed above it
    left: int
    right: int

    @property
    def top(self) -> float:
        return min(ys[0] for ys, _is_tab in self.groups)

    @property
    def bottom(self) -> float:
        return max(ys[-1] for ys, _is_tab in self.groups)


def geometry(staff_top: float, lines: tuple[float, ...], layout, kind: str, spacing: float, left: int, right: int) -> Geometry:
    """Build Geometry from a measure record's staff-relative lines, layout, and kind.

    TAB classification uses explicit layout tags when present; otherwise, the second group of staff+tab, any tab-only score, or any group with count != 5 is TAB.
    """
    groups: list[tuple[list[float], bool]] = []
    start = 0
    for position, item in enumerate(layout):
        count = int(item[0])
        ys = [staff_top + float(value) for value in lines[start : start + count]]
        start += count
        marked = item[2] if len(item) > 2 else None
        if marked is not None:
            is_tab = marked == "tab"
        else:
            is_tab = count != 5 or kind == "tab" or (kind == "staff+tab" and position > 0)
        groups.append((ys, is_tab))
    return Geometry(spacing, groups, left, right)


def tidy(ink: np.ndarray, geo: Geometry) -> np.ndarray:
    geo = _snap_lines(ink, geo)
    ink = _drop_residue(ink, geo)
    ink = _drop_faint(ink)
    # Determine which columns hold TAB digits before erasing old lines, since erasing can remove strokes touching the line.
    occupied = {
        int(round(y)): _occupied(ink, int(round(y)), geo.left, geo.right, geo.spacing, _thickness(geo.spacing))
        for ys, is_tab in geo.groups
        if is_tab
        for y in ys
    }
    _erase_old_lines(ink, geo, occupied)
    # Erase measure numbers after erasing old lines so numbers touching the top line detach from it first.
    _erase_labels(ink, geo)
    _redraw_lines(ink, geo, occupied)
    return ink


def _snap_lines(ink: np.ndarray, geo: Geometry) -> Geometry:
    """Snap fractional detected staff-line positions to the actual row of the old line so rounding off by 1 px does not shift redrawn lines onto adjacent noteheads; keep original if the old line is faint."""
    groups: list[tuple[list[float], bool]] = []
    solid = ink[:, geo.left : geo.right + 1] >= 0.35
    need = 0.3 * solid.shape[1]
    for ys, is_tab in geo.groups:
        snapped = []
        for y in ys:
            row = int(round(y))
            if not 1 <= row < ink.shape[0] - 1:
                snapped.append(y)
                continue
            counts = {r: int(solid[r].sum()) for r in (row - 1, row, row + 1)}
            best = max(counts, key=lambda r: (counts[r], r == row))
            snapped.append(float(best) if counts[best] >= need and counts[best] > counts[row] else y)
        groups.append((snapped, is_tab))
    return Geometry(geo.spacing, groups, geo.left, geo.right)


def _crossing_arc(ink: np.ndarray, labels: np.ndarray, index: int, box: np.ndarray, spacing: float) -> bool:
    """Thin black arc crossing a barline (tie/slur): wider than 1 staff space, shorter than 1 staff space, sparse stroke ink, and solid black (not residual gray illustration)."""
    x, y, w, h, area = (int(value) for value in box)
    if w < 1.0 * spacing or h > 1.0 * spacing or area > 0.35 * spacing * w:
        return False
    part = labels[y : y + h, x : x + w] == index
    return float(ink[y : y + h, x : x + w][part].mean()) >= 0.8


def _thickness(spacing: float) -> int:
    return max(1, int(round(spacing * 0.09)))


def clusters(solid: np.ndarray, gap: int = 1) -> tuple[int, np.ndarray, np.ndarray]:
    """Connected components where dots within `gap` pixels merge into one cluster (keeping dotted/broken hollow noteheads intact), evaluated on a dilated mask.
    Returns (count, labels, stats) with stats areas counting only original `solid` pixels."""
    solid = solid.astype(np.uint8)
    size = 2 * gap + 1
    grown = cv2.dilate(solid, np.ones((size, size), np.uint8))
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(grown, connectivity=8)
    labels = np.where(solid > 0, labels, 0)
    stats[:, cv2.CC_STAT_AREA] = np.bincount(labels.ravel(), minlength=count)
    return count, labels, stats


def _drop_faint(ink: np.ndarray) -> np.ndarray:
    """Remove faint gray clusters whose darkest pixel never reaches 0.6 (residual background left after voting)."""
    faint = (ink >= 0.12).astype(np.uint8)
    count, labels, _stats = clusters(faint)
    if count < 2:
        return ink
    darkest = np.zeros(count, np.float32)
    np.maximum.at(darkest, labels.ravel(), ink.ravel())
    cleaned = ink.copy()
    cleaned[(darkest < 0.6)[labels] & (labels > 0)] = 0.0
    return cleaned


def _erase_old_lines(ink: np.ndarray, geo: Geometry, occupied: dict[int, np.ndarray]) -> None:
    """Erase original staff lines (broken segments or lines shifted by 1-2 px) before redrawing.

    Only removes vertically thin ink near each staff line belonging to long horizontal runs (> 1 staff space). Short digit/letter strokes and
    vertically thick noteheads, beams, and stems are preserved; TAB columns occupied by digits are untouched.
    """
    spacing = geo.spacing
    thickness = _thickness(spacing)
    reach = thickness + 2
    long = max(5, int(round(1.0 * spacing)))
    solid = (ink >= 0.35).astype(np.uint8)
    thin = solid & ~cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((thickness + 3, 1), np.uint8)).astype(bool)
    horizontal = cv2.morphologyEx(thin.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, long), np.uint8)).astype(bool)
    for ys, is_tab in geo.groups:
        for y in ys:
            row = int(round(y))
            y0, y1 = max(0, row - reach), min(ink.shape[0], row + reach + 1)
            erase = horizontal[y0:y1, geo.left : geo.right + 1].copy()
            if is_tab and row in occupied:
                erase[:, occupied[row][: erase.shape[1]]] = False
            band = ink[y0:y1, geo.left : geo.right + 1]
            band[erase] = 0.0


def _redraw_lines(ink: np.ndarray, geo: Geometry, occupied: dict[int, np.ndarray]) -> None:
    """Redraw straight staff lines at standard thickness (breaking TAB lines at digit columns) and redraw left/right barlines."""
    spacing = geo.spacing
    thickness = _thickness(spacing)
    width = geo.right - geo.left + 1
    for ys, is_tab in geo.groups:
        for y in ys:
            row = int(round(y))
            y0 = max(0, row - thickness // 2)
            draw = np.ones(width, bool)
            if is_tab and row in occupied:
                draw = ~occupied[row]
            segment = ink[y0 : y0 + thickness, geo.left : geo.right + 1]
            segment[:, draw[: segment.shape[1]]] = np.maximum(segment[:, draw[: segment.shape[1]]], _LINE)
        y0 = int(round(ys[0]))
        y1 = int(round(ys[-1])) + 1
        for x in (geo.left, geo.right):
            x0 = max(0, x - thickness // 2)
            ink[y0:y1, x0 : x0 + thickness] = np.maximum(ink[y0:y1, x0 : x0 + thickness], _LINE)


def _occupied(ink: np.ndarray, row: int, left: int, right: int, spacing: float, thickness: int) -> np.ndarray:
    """Locate TAB columns occupied by digits: columns with multiple inked rows within half a staff space above and below the line.

    Stems (1-2 px wide) and ties (1-2 rows tall) do not qualify, so the line is drawn continuously beneath them.
    """
    reach = int(round(0.5 * spacing))
    above = ink[max(0, row - reach) : max(0, row - thickness), left : right + 1] >= 0.5
    below = ink[row + thickness + 1 : row + reach + 1, left : right + 1] >= 0.5
    rows = above.sum(axis=0) + below.sum(axis=0)
    tall = (rows >= max(3, int(round(0.2 * spacing)))).astype(np.uint8)[None, :]
    # Exclude narrow features (stems) and pad remaining runs by 2 px on each side.
    tall = cv2.morphologyEx(tall, cv2.MORPH_OPEN, np.ones((1, max(2, int(round(0.2 * spacing)))), np.uint8))
    tall = cv2.dilate(tall, np.ones((1, 5), np.uint8))[0] > 0
    _join_wide_digits(ink[:, left : right + 1], row, tall, spacing)
    return tall


def _join_wide_digits(ink: np.ndarray, row: int, tall: np.ndarray, spacing: float) -> None:
    """Keep the gap inside wide-kerned two-digit frets (e.g., monospaced '17') blank when no string line exists between them, so redrawing does not make it look like '1-7'.
    Uses the same geometry criteria as tab._groups: narrow leading '1' (< 0.35 height) with center spacing <= 1.15 height. Gaps with a visible string line belong to separate notes and stay drawn."""
    lined = (ink[max(0, row - 2) : row + 3] >= 0.2).any(axis=0)
    if lined[~tall].mean() < 0.5:
        return  # String line is too faint to tell where it is absent.
    edges = np.flatnonzero(np.diff(np.concatenate(([False], tall, [False])).astype(np.int8)))
    runs = [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]
    reach = int(round(0.9 * spacing))
    top = max(0, row - reach)
    # Exclude the string-line rows so the line does not bridge adjacent digits.
    solid = (ink[top : row + reach + 1] >= 0.5).astype(np.uint8)
    solid[max(0, row - top - 2) : row - top + 3] = 0
    _count, labels, stats, _centroids = cv2.connectedComponentsWithStats(solid, connectivity=8)

    def box(x0: int, x1: int) -> tuple[int, int]:
        """Measure combined width and height of the digit spanning these columns (rejoining halves split by the string line, or left/right strokes of '0')."""
        near = [index for index in np.unique(labels[:, x0:x1]) if index]
        left, up, width, height = stats[near, 0], stats[near, 1], stats[near, 2], stats[near, 3]
        return int((left + width).max() - left.min()), int((up + height).max() - up.min())

    joined = False
    for (a0, a1), (b0, b1) in zip(runs, runs[1:]):
        (width, height), (_other, size) = box(a0, a1), box(b0, b1)
        # Must match the right digit's height to be a leading '1' (barlines and stems reach top/bottom edges); cap at two digits per fret.
        near = not joined and width <= 0.35 * size and (b0 + b1 - a0 - a1) / 2.0 <= 1.15 * size and 0.8 * size <= height <= 1.2 * size < 2.4 * reach
        half = size // 2
        joined = bool(near and (ink[max(0, row - half) : row + half + 1, a1:b0] >= 0.2).any(axis=0).mean() < 0.3)
        if joined:
            tall[a1:b0] = True


def _drop_residue(ink: np.ndarray, geo: Geometry) -> np.ndarray:
    """Remove background residue by connected component."""
    spacing = geo.spacing
    solid = (ink >= 0.35).astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(solid, connectivity=8)
    height, width = ink.shape
    # Keep everything within 3 staff spaces above the staff (tempo, slide marks, tuplet digits); higher up, only keep bold components (multirest counts).
    zone_top = geo.top - 3.0 * spacing
    bold_top = geo.top - 5.5 * spacing
    zone_bottom = geo.bottom + 3.0 * spacing
    staff_top = geo.top - 0.5 * spacing
    staff_bottom = geo.bottom + 0.5 * spacing
    # High bold numbers above the staff only belong on multirest measures.
    multirest = has_multirest(ink, geo)
    drop = np.zeros(count, bool)
    for index in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[index])
        y1 = y + h
        # Completely beyond 3 staff spaces below or 5.5 above; between 3 and 5.5 above, keep only bold multirest counts or high ledger dots.
        if y > zone_bottom or y1 < bold_top:
            drop[index] = True
            continue
        if y1 < zone_top and not (multirest and _is_bold(labels[y:y1, x : x + w] == index, spacing)) and not _high_dot(solid, stats[index], spacing):
            drop[index] = True
            continue
        outside = y1 < staff_top or y > staff_bottom
        # Out-of-staff blobs touching the image border are neighbor-measure fragments or intruding illustrations.
        # Preserve pure-black thin arcs extending > 1 staff space inward (cross-barline ties/slurs).
        if outside and (x <= 0 or x + w >= width or y <= 0 or y1 >= height) and not (
            y > 0 and y1 < height and _crossing_arc(ink, labels, index, stats[index], spacing)
        ):
            drop[index] = True
            continue
        # Large light-gray blobs: residual background art.
        if area > 4 * spacing * spacing:
            part = labels[y:y1, x : x + w] == index
            if float(ink[y:y1, x : x + w][part].mean()) < 0.55:
                drop[index] = True
    cleaned = ink.copy()
    cleaned[drop[labels]] = 0.0
    return cleaned


def _high_dot(solid: np.ndarray, box: np.ndarray, spacing: float) -> bool:
    """Augmentation dot on a high ledger-line note: compact solid circle under 0.55 staff spaces wide with notehead-sized ink within 2 staff spaces to its left."""
    x, y, w, h, area = (int(value) for value in box)
    if not (0.2 * spacing <= min(w, h) and max(w, h) <= 0.55 * spacing and area >= 0.5 * w * h):
        return False
    reach = int(round(0.5 * spacing))
    head = solid[max(0, y - reach) : y + h + reach, max(0, x - int(round(2.0 * spacing))) : x]
    return int(head.sum()) >= 0.45 * spacing * spacing


def rest_bar(dark: np.ndarray, top: int, bottom: int, need: float, thick: float, spacing: float) -> bool:
    """Check whether rows [top, bottom) of `dark` (boolean measure ink) contain a thick multirest bar: at least `thick` rows with a continuous ink run >= `need` pixels.
    Rejects horizontal mid-staff beams (whose stems extend asymmetrically on one side, whereas multirest end-caps are symmetric or absent) and
    ties hugging the middle line (whose row widths taper toward the apex, whereas a multirest bar is rectangular with aligned ends)."""
    longest: list[tuple[int, int, int]] = []
    for row in range(max(0, top), min(dark.shape[0], bottom)):
        edges = np.flatnonzero(np.diff(np.concatenate(([0], dark[row].astype(np.int8), [0]))))
        runs = edges[1::2] - edges[::2]
        if runs.size and runs.max() >= need:
            index = int(runs.argmax())
            longest.append((row, int(edges[2 * index]), int(edges[2 * index + 1])))
    if len(longest) < thick:
        return False
    # Rows overlapping a staff line or background have varying endpoints; check alignment via median absolute deviation.
    edges = np.array(longest)[:, 1:]
    if (np.median(np.abs(edges - np.median(edges, axis=0)), axis=0) > 0.2 * spacing).any():
        return False
    _row, start, end = min(longest, key=lambda item: item[2] - item[1])  # Staff-line rows extend all the way to the barlines.
    # Measure how far vertical ink extends above and below the two ends of the bar.
    side = max(2, int(round(0.3 * spacing)))
    ends = np.concatenate((dark[:, max(0, start - 1) : start + side], dark[:, end - side : end + 1]), axis=1).any(axis=1)

    def reach(rows: range) -> int:
        return next((step for step, row in enumerate(rows) if not ends[row]), len(rows))

    above, below = reach(range(longest[0][0] - 1, -1, -1)), reach(range(longest[-1][0] + 1, dark.shape[0]))
    return not (max(above, below) >= 1.2 * spacing and min(above, below) <= 0.5 * max(above, below))


def has_multirest(ink: np.ndarray, geo: Geometry) -> bool:
    """Detect a thick multirest bar on the middle staff line: within +-0.4 staff spaces of the middle line, several rows have continuous ink spanning over a quarter of the measure width."""
    ys, _is_tab = geo.groups[0]
    middle = int(round((ys[0] + ys[-1]) / 2))
    reach = int(round(0.4 * geo.spacing))
    # The staff line itself is 1-2 rows thick; a multirest bar is much thicker.
    thick = max(4, int(round(0.35 * geo.spacing)))
    return rest_bar(ink[:, geo.left : geo.right + 1] >= 0.5, middle - reach, middle + reach + 1, 0.25 * (geo.right - geo.left), thick, geo.spacing)


def simile_mark(ink: np.ndarray, geo: Geometry) -> int:
    """Detect measure-repeat (simile) marks: returns 1 for '%' (repeat previous bar), 2 for half of '//' straddling a barline (repeat previous 2 bars), or 0 otherwise.

    The mark is a thick diagonal slash from bottom-left to top-right (with two dots) centered in every staff group (standard and TAB) at the same horizontal position.
    After eroding by 0.2 staff spaces (removing staff lines, barlines, stems, and thin slides), look for components >= 1.5 staff spaces tall angled at 35°-65°;
    slashes hugging a barline are '//' (with the other half in the adjacent bar), otherwise '%'.
    """
    size = max(2, int(round(0.2 * geo.spacing)))
    solid = cv2.erode((ink >= 0.5).astype(np.uint8), np.ones((size, size), np.uint8))
    width = geo.right - geo.left
    centers: list[float] = []
    for ys, _is_tab in geo.groups:
        band = solid[max(0, int(ys[0])) : int(ys[-1]) + 1, geo.left : geo.right + 1]
        count, labels, stats, _centroids = cv2.connectedComponentsWithStats(band)
        found = None
        for label in range(1, count):
            x, _y, w, h, _area = stats[label]
            if h < 1.5 * geo.spacing or w < geo.spacing:
                continue
            rows, cols = np.nonzero(labels == label)
            dx, dy = cols - cols.mean(), rows - rows.mean()
            angle = np.degrees(0.5 * np.arctan2(2 * (dx * dy).mean(), (dx * dx).mean() - (dy * dy).mean()))
            if -65 <= angle <= -35:
                found = x + w / 2
                break
        if found is None:
            return 0
        centers.append(found)
    if not centers or max(centers) - min(centers) > geo.spacing:
        return 0
    edge = 1.5 * geo.spacing
    return 2 if min(centers) < edge or max(centers) > width - edge else 1


def _is_bold(mask: np.ndarray, spacing: float) -> bool:
    """Check if a component is bold: sufficiently tall, retaining >= 30% of its ink after eroding by 0.15 staff spaces (thin text and illustration strokes erode away)."""
    if mask.shape[0] < 0.8 * spacing:
        return False
    size = max(2, int(round(0.15 * spacing)))
    total = int(mask.sum())
    return total > 0 and cv2.erode(mask.astype(np.uint8), np.ones((size, size), np.uint8)).sum() >= 0.3 * total


def _on_ledger(region: np.ndarray, y: int, geo: Geometry) -> bool:
    """Detect a whole note on upper ledger lines (no stem, similar size to a measure number): a full-width ledger line crosses the component at an integer staff-space step above line 1. `y` is the top row of `region`."""
    reach = max(1, int(round(0.12 * geo.spacing)))
    whole = region.mean(axis=1) >= 0.95
    rows = (int(round(geo.top - step * geo.spacing)) - y for step in (1, 2, 3))
    return any(whole[max(0, row - reach) : max(0, row + reach + 1)].any() for row in rows)


def _erase_labels(ink: np.ndarray, geo: Geometry) -> None:
    """Erase video-printed measure numbers: small components (<= 1.1 staff spaces tall, detached from staff lines) within 3 staff spaces above the top line,
    located from 2.5 staff spaces left to 5.5 right of the left barline (or left of the right barline where the next measure's number peeks in)."""
    spacing = geo.spacing
    top = geo.top
    y0 = max(0, int(top - 3.0 * spacing))
    # The bottom of a measure number may touch the top staff line (detached once old lines are erased).
    y1 = int(top + 0.3 * spacing)
    if y1 <= y0:
        return
    boxes = [
        (max(0, int(geo.left - 2.5 * spacing)), int(geo.left + 5.5 * spacing)),
        (max(0, int(geo.right - 2.5 * spacing)), ink.shape[1]),
    ]
    solid = (ink >= 0.35).astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(solid, connectivity=8)
    frames = [
        (int(x), int(y), int(x + w), int(y + h))
        for x, y, w, h, _area in stats[1:]
        if h > 1.1 * spacing or w > 2.5 * spacing
    ]
    for index in range(1, count):
        x, y, w, h, _area = (int(value) for value in stats[index])
        if y < y0 - 2 or y + h > y1 or h > 1.1 * spacing or w > 2.5 * spacing:
            continue
        # A character enclosed inside another component (e.g., a boxed rehearsal letter) is not a measure number.
        if any(fx0 <= x and x + w <= fx1 and fy0 <= y and y + h <= fy1 for fx0, fy0, fx1, fy1 in frames):
            continue
        if any(a <= x and x + w <= b for a, b in boxes):
            region = labels[y : y + h, x : x + w] == index
            if w >= 1.6 * spacing and _on_ledger(region, y, geo):
                continue
            ink[y : y + h, x : x + w][region] = 0.0

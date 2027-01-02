"""Noteheads and adjacent notation marks for rhythm reading: locating noteheads, distinguishing hollow/solid heads, ledger lines, dots, accents, staccato, and X-notehead centers.

Depends only on images, not on rhythm data structures; called and re-exported by rhythm.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np


def _noteheads(ink: np.ndarray, spacing: float, left_bar: int, right_bar: int, soft: bool = False, least: float = 0.8) -> list[tuple[float, float, bool]]:
    """Noteheads: oval blobs remaining after vertical strokes are removed, roughly 1.1–1.6 Sp wide and 0.6–1.1 Sp tall. Returns (x, y, hollow).

    Sharps and naturals lack such solid ovals; beams are much longer than noteheads; both are excluded.
    soft: also recover heads that lost columns to a stroke standing on them (thick flags of upscaled small staves, something drawn over the head).
    least: minimum width of such a recovered head in Sp.
    """
    tall = max(9, int(round(1.5 * spacing)))
    # Treat out-of-bounds pixels as white; otherwise default border handling treats them as ink and erases high ledger-line noteheads touching the top edge as vertical lines.
    vertical = cv2.morphologyEx(
        ink.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, tall)), borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    rest = cv2.subtract(ink.astype(np.uint8), vertical)
    # Solid noteheads: morphological opening with a 0.45 Sp disk removes thin strokes (flags, sharp crossbars, ties/slurs) and keeps solid blobs.
    disk = max(3, int(round(0.45 * spacing)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (disk, disk))
    heads: list[tuple[float, float, bool]] = []
    # A stroke standing on the notehead (a flag tip reaching under it, an outline drawn over it) turns those columns into long vertical strokes, so only part of the notehead remains after removal; scan the unsubtracted ink to recover them.
    for source in (rest, ink.astype(np.uint8)) if soft else (rest,):
        solid = cv2.morphologyEx(source, cv2.MORPH_OPEN, kernel)
        count, _labels, stats, centroids = cv2.connectedComponentsWithStats(solid, connectivity=8)
        for index in range(1, count):
            x, y, width, height, area = (int(value) for value in stats[index])
            stacked = int(round((height - 0.05 * spacing) / spacing))
            if 2 <= stacked <= (2 if source is rest else 5) and -0.2 * spacing <= height - stacked * spacing <= 0.3 * spacing and 0.9 * spacing <= width <= 1.6 * spacing and area >= 0.68 * width * height:
                # Chord noteheads stacked in thirds merge into one blob: split it into its heads. Those tall enough to be erased as strokes are left on the raw ink only.
                cx = x + width / 2.0
                rows = [y + (place + 0.5) / stacked * height for place in range(stacked)]
                if left_bar + 0.5 * spacing < cx < right_bar - 0.3 * spacing:
                    heads += [(cx, cy, False) for cy in rows if source is rest or not any(abs(cx - hx) < spacing and abs(cy - hy) < 0.5 * spacing for hx, hy, _h in heads)]
                continue
            if source is rest and 1.35 * spacing < height <= 1.6 * spacing and 0.9 * spacing <= width <= 1.3 * spacing and area >= 0.72 * width * height:
                # The two notes of a second, drawn half over one another instead of side by side.
                cx = x + width / 2.0
                if left_bar + 0.5 * spacing < cx < right_bar - 0.3 * spacing:
                    heads += [(cx, y + 0.48 * spacing, False), (cx, y + height - 0.48 * spacing, False)]
                continue
            # Ledger-line noteheads can touch a ledger line (adding one line thickness); space noteheads can touch fuzzy staff lines above and below (up to ~1.33 Sp tall).
            if not 0.8 * spacing <= width <= 1.7 * spacing or not 0.5 * spacing <= height <= 1.35 * spacing:
                continue
            cx, cy = float(centroids[index][0]), float(centroids[index][1])
            if cx <= left_bar + 0.5 * spacing or cx >= right_bar - 0.3 * spacing:
                continue
            if _accidental_box(ink, cx, cy, spacing):
                continue
            # Recovered blobs must be full ovals (a flag's root widens the box of a full-width head); flag-base blobs are triangular and fill only ~60% of their bounding box.
            if source is rest or (width >= least * spacing and area >= (0.65 if width >= 1.3 * spacing else 0.68) * width * height and not any(abs(cx - hx) < spacing and abs(cy - hy) < spacing for hx, hy, _h in heads)):
                heads.append((cx, cy, False))
    # Hollow noteheads (half/whole notes): closed oval rings that match notehead dimensions once filled and were hollow inside.
    filled = _fill_holes(rest)
    ring = cv2.morphologyEx(filled, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (disk, disk)))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(ring, connectivity=8)
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        # Some fonts draw whole-note heads up to 1.83 Sp wide.
        if not 0.8 * spacing <= width <= 1.9 * spacing or not 0.5 * spacing <= height <= 1.2 * spacing:
            continue
        cx, cy = float(centroids[index][0]), float(centroids[index][1])
        if any(abs(cx - hx) < 0.5 * spacing and abs(cy - hy) < 0.5 * spacing for hx, hy, _h in heads):
            continue
        region = labels[y : y + height, x : x + width] == index
        original = rest[y : y + height, x : x + width].astype(bool)
        if float((region & ~original).mean()) < 0.15:
            continue
        if cx <= left_bar + 0.5 * spacing or cx >= right_bar - 0.3 * spacing:
            continue
        if _accidental_box(ink, cx, cy, spacing):
            continue
        heads.append((cx, cy, True))
    return sorted(heads)


def _slit(darkness: np.ndarray, x: float, y: float, spacing: float) -> bool:
    """Whether a head that passes for solid holds a small enclosed opening: a half or whole note drawn with a broad pen.
    A ledger line through the middle parts the opening and fills it with gray, so it is judged against the black of the head itself."""
    x0, y0 = max(0, int(x - 0.9 * spacing)), max(0, int(y - 0.6 * spacing))
    box = darkness[y0 : int(y + 0.6 * spacing) + 1, x0 : int(x + 0.9 * spacing) + 1]
    if not box.size:
        return False
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats((box < 0.6 * np.percentile(box, 90)).astype(np.uint8), connectivity=4)
    height, width = box.shape
    area = 0
    for index in range(1, count):
        left, top, wide, high, size = (int(value) for value in stats[index])
        rows, columns = np.nonzero(labels == index)
        if left > 0 and top > 0 and left + wide < width and top + high < height and np.hypot(columns + x0 - x, rows + y0 - y).mean() <= 0.53 * spacing:  # The space beside a head, shut in by an accidental, lies farther out
            area += size
    return area >= max(4.0, 0.05 * spacing**2)


def _join_flanks(
    darkness: np.ndarray, heads: list[tuple[float, float, bool]], stems: list[tuple[int, int, int]], spacing: float
) -> list[tuple[float, float, bool]]:
    """Join the two flanks of a whole note drawn with a broad pen, which pass for two solid heads around its opening. The heads of a second have their stem between them."""
    joined: list[tuple[float, float, bool]] = []
    for head in heads:
        last = joined[-1] if joined else None
        if last is not None and not (last[2] or head[2]) and 0.7 * spacing <= head[0] - last[0] <= 1.3 * spacing and abs(head[1] - last[1]) <= 0.5 * spacing:
            x, y = (last[0] + head[0]) / 2.0, (last[1] + head[1]) / 2.0
            if not any(last[0] - 0.5 * spacing <= stem[0] <= head[0] + 0.5 * spacing and stem[1] - spacing <= y <= stem[2] + spacing for stem in stems) and _slit(darkness, x, y, spacing):
                joined[-1] = (x, y, True)
                continue
        joined.append(head)
    return joined


def _accidental_box(ink: np.ndarray, cx: float, cy: float, spacing: float) -> bool:
    """Reject natural-sign boxes whose filled hole mimics a hollow notehead (or whose thick bars adjacent to a staff line mimic a solid head):
    the left vertical extends upward and the right vertical extends downward as thin strokes totaling >= 2 Sp.
    A real notehead has only one stem (up on the right, down on the left—the opposite geometry), and thick background strokes are not thin."""
    row, x = int(round(cy)), int(round(cx))
    near, far = int(round(0.15 * spacing)), int(round(0.6 * spacing))
    if x < far or not 0 <= row < ink.shape[0]:
        return False

    def run(line: np.ndarray) -> int:
        return int(np.argmin(np.append(line, 0)))

    def reach(half: np.ndarray, columns: range) -> int:
        """Scan outward from the notehead center row in `half`: return the longest continuous ink run in `columns`;
        require at least one thin horizontal cross-section between 0.5 and 0.9 Sp out."""
        best = 0
        for column in columns:
            beyond = half[int(0.5 * spacing) : int(0.9 * spacing) + 1]
            if min((run(line[column::-1]) + run(line[column:]) - 1 for line in beyond if line[column]), default=spacing) <= 0.35 * spacing:
                best = max(best, run(half[:, column]))
        return best

    up = reach(ink[: row + 1][::-1], range(x - far, x - near + 1))
    down = reach(ink[row:], range(x + near, min(ink.shape[1], x + far + 1)))
    return min(up, down) >= 0.7 * spacing and up + down >= 2.0 * spacing


def _without_foreign_dots(ink: np.ndarray, heads: list[tuple[float, float, bool]], lines: Sequence[float], right_bar: int, spacing: float) -> np.ndarray:
    """Erase small dots that are not augmentation dots so neighboring notes do not count them:
    dots directly above or below a notehead are staccato dots; a vertically symmetric pair straddling the middle line next to the right barline are repeat-sign dots."""
    _count, labels, stats, centroids = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    small = [
        index
        for index in range(1, len(stats))
        if 0.15 * spacing <= max(stats[index, cv2.CC_STAT_WIDTH], stats[index, cv2.CC_STAT_HEIGHT]) <= 0.55 * spacing
    ]

    def foreign(index: int) -> bool:
        x, y = centroids[index]
        if any(abs(x - hx) <= 0.3 * spacing and 0.7 * spacing <= abs(y - hy) <= 1.6 * spacing for hx, hy, _hollow in heads):
            return True
        return 0 <= right_bar - x <= 1.5 * spacing and any(
            abs(centroids[other][0] - x) <= 0.15 * spacing
            and 0.7 * spacing <= abs(centroids[other][1] - y) <= 1.3 * spacing
            and abs((centroids[other][1] + y) / 2.0 - lines[2]) <= 0.2 * spacing
            for other in small
        )

    unwanted = [index for index in small if foreign(index)]
    return ink & ~np.isin(labels, unwanted) if unwanted else ink


def _small_head(ink: np.ndarray, stem: tuple[int, int, int], spacing: float, widest: float = 1.0) -> bool:
    """Check whether a smaller solid notehead (< 1.0 Sp wide, < 0.8 Sp tall vs. normal ~1.3 × 1.0 Sp) hangs on the lower-left of a stem: grace note.
    The stem must be a thin vertical stroke for 0.5 Sp directly above the head (quarter-rest bottom hooks are similar in size, but connect to a thick zigzag above).
    The head must touch the stem and fill >= 70% of its bounding box (oval); an X dead-note head on a ledger line can blur into a similar blob, but fills only ~60% and leaves a gap to the stem.
    `ink` is the raw image with staff lines intact (removing lines splits heads sitting on a line). Grace stems are usually up; rotate the image 180 degrees to test downward stems. `widest`: max width in Sp."""
    x, _y0, y1 = stem
    left, top = max(0, int(x - 1.8 * spacing)), max(0, int(y1 - 1.2 * spacing))
    patch = ink[top : int(y1 + 0.8 * spacing) + 1, left : int(x + 0.6 * spacing) + 1].astype(np.uint8)
    disk = max(3, int(round(0.3 * spacing)) | 1)
    solid = cv2.morphologyEx(patch, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (disk, disk)))
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(solid, connectivity=8)
    for index in range(1, count):
        px, py, width, height, area = (int(value) for value in stats[index])
        # A single pixel left in the corner between head and stem does not count toward the height.
        rows = np.flatnonzero((labels[py : py + height] == index).sum(axis=1) > 1)
        above_head = py
        if rows.size:
            py, height = py + int(rows[0]), int(rows[-1] - rows[0]) + 1
        if (
            0.55 * spacing <= width <= widest * spacing
            and 0.4 * spacing <= height <= 0.8 * spacing
            and area >= 0.7 * width * height
            and -0.25 * spacing <= x - (left + px + width) <= max(1, 0.1 * spacing)
            and abs(top + py + height / 2.0 - y1) <= 0.5 * spacing
        ):
            above = patch[max(0, above_head - int(round(0.5 * spacing))) : above_head, max(0, x - left - int(round(0.4 * spacing))) : x - left + int(round(0.4 * spacing)) + 1]
            thin = [0 < _longest_true_run(row > 0) <= max(3, 0.25 * spacing) for row in above]
            return 2 * sum(thin) > len(thin)
    return False


def _ledgered(ink: np.ndarray, head: tuple[float, float, bool], lines: list[float], spacing: float, hidden: bool = False) -> bool:
    """A notehead more than ~1 Sp outside the staff must have ledger lines between it and the staff (first ledger line at 1 Sp outside the outer staff line).
    Objects without ledger lines are non-notehead artifacts outside the staff: tempo-mark notes ("♩ = 156"), text, or small circles above the staff.
    `hidden`: something drawn over a stack of four or more may hide one line."""
    hx, hy, _hollow = head
    if lines[0] - 0.75 * spacing <= hy <= lines[-1] + 0.75 * spacing:
        return True
    above = hy < lines[0]
    away = (lines[0] - hy) if above else (hy - lines[-1])
    reach = max(1, int(round(0.15 * spacing)))
    left = max(0, int(hx - 1.2 * spacing))
    # Ledger lines are slightly wider than a notehead: require a continuous horizontal ink run >= 1 Sp crossing the center of the head (ignoring nearby noteheads' ledger lines or horizontal strokes).
    middle = (hx - 0.3 * spacing - left, hx + 0.3 * spacing - left)
    # Every ledger line between the staff and the notehead must be present so a distant artifact cannot borrow a neighbor's first ledger line.
    count = max(1, int(away / spacing + 0.25))
    missing = 0
    for step in range(1, count + 1):
        row = int(round(lines[0] - step * spacing if above else lines[-1] + step * spacing))
        band = ink[max(0, row - reach) : row + reach + 1, left : int(hx + 1.2 * spacing) + 1]
        missing += not any(_crosses(line, middle, spacing) for line in band.astype(bool))
    return missing <= (count // 4 if hidden else 0)


def _crosses(line: np.ndarray, middle: tuple[float, float], spacing: float) -> bool:
    """Return True if a row contains a continuous ink run >= 1 Sp spanning the `middle` column interval."""
    edges = np.flatnonzero(np.diff(np.concatenate(([False], line, [False])).astype(np.int8)))
    return any(end - start >= spacing and start <= middle[1] and end - 1 >= middle[0] for start, end in zip(edges[::2], edges[1::2]))


def _line_rows(height: int, lines: list[float], spacing: float, drift: int = 3) -> np.ndarray:
    """Boolean mask of rows belonging to staff lines and 4 ledger lines above/below (ignored when measuring hollow notehead interiors).
    `drift`: the first ledger line to be given one more row on either side."""
    rows = np.zeros(height, bool)
    reach = max(1, int(round(0.1 * spacing)))
    positions = [(line, reach) for line in lines]
    for k in range(1, 5):
        # Ledger line positions are extrapolated by spacing and can drift by ~1 row from the 3rd ledger line onward.
        positions += [(line, reach + (k >= drift)) for line in (lines[0] - k * spacing, lines[-1] + k * spacing)]
    for line, around in positions:
        row = int(round(line))
        if 0 <= row < height:
            rows[max(0, row - around) : row + around + 1] = True
    return rows


def _check_whole_heads(
    ink: np.ndarray,
    heads: list[tuple[float, float, bool]],
    stems: list[tuple[int, int, int]],
    lines: list[float],
    spacing: float,
) -> list[tuple[float, float, bool]]:
    """Verify hollow noteheads resemble oval rings: loops enclosed by slurs, stems, beams, or double flags can also fill as holes and must be filtered out."""
    grown = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    # The soft edge of a ledger line fills the narrow inside of a ring centered on it.
    line_rows = _line_rows(ink.shape[0], lines, spacing, drift=2)
    kept = []
    for hx, hy, hollow in heads:
        # Also score hollow heads adjacent to stems: double flags plus a stem can enclose a false hole.
        if hollow:
            scores = [
                _ring_score(ink, grown, line_rows, hx + dx * spacing, hy + dy * spacing, spacing, floor=0.8)
                for dx in (-0.2, 0.0, 0.2)
                for dy in (-0.2, 0.0, 0.2)
            ]
            if max((score for score in scores if score is not None), default=-1.0) < 0.8:
                continue
        kept.append((hx, hy, hollow))
    return kept


def _hollow_heads_on_stems(
    ink: np.ndarray,
    stems: list[tuple[int, int, int]],
    heads: list[tuple[float, float, bool]],
    lines: list[float],
    spacing: float,
    thick: bool = False,
) -> list[tuple[float, float, bool]]:
    """Check unmatched stems for hollow noteheads (half notes) at either end.

    Vertical stroke removal breaks the stem-side edge of the ring, and staff lines passing through the ring prevent closed-hole detection.
    Score an elliptical ring directly instead: top-right for downward stems, bottom-left for upward stems, requiring dense ink on the ring and an empty interior (ignoring staff-line rows).
    """
    found: list[tuple[float, float, bool]] = []
    grown = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    line_rows = _line_rows(ink.shape[0], lines, spacing)
    for x, y0, y1 in stems:
        if any(abs(hx - x) < 1.0 * spacing and y0 - 0.8 * spacing <= hy <= y1 + 0.8 * spacing for hx, hy, _h in heads + found):
            continue
        best: tuple[float, float, float] | None = None
        # Stems attach near the vertical center of the head (slightly inward).
        # For upscaled small staves (`thick`), the stem tip can reach 0.4 Sp past center and the ring is 2–3 px thick, so step by 0.05 Sp instead of 0.1 Sp to avoid skipping the best fit (kept tight on normal staves to avoid false positives on noisy backgrounds).
        # Upward stems also allow 0.3 Sp on normal staves because the stem can merge with the ring's right vertical stroke (e.g., half notes hanging below the bottom line).
        # Downward stems are not relaxed further because background illustration strokes below the staff can form false rings.
        inward, step = (0.4, 0.05) if thick else (0.2, 0.1)
        below = max(inward, 0.3)
        for side, end, shifts in ((1, y0, np.arange(-0.3, inward + 0.01, step)), (-1, y1, np.arange(-below, 0.31, step))):
            # Narrow-head fonts place the center as close as 0.3 Sp from the stem; require a longer stem and higher score so other strokes (time-signature digits) do not trigger false rings.
            for dx in np.arange(0.3 if y1 - y0 >= 2.5 * spacing else 0.4, 0.8, step):
                for dy in shifts:
                    cx, cy = x + side * dx * spacing, end + dy * spacing
                    score = _ring_score(ink, grown, line_rows, cx, cy, spacing, floor=0.85)
                    if score is not None and score >= (0.85 if dx > 0.39 else 0.92) and (best is None or score > best[0]):
                        best = (score, cx, cy)
        if best is not None:
            found.append((best[1], best[2], True))
    return found


# Precomputed cos/sin for 36 sample points on an elliptical ring tilted by -20 degrees.
_RING_ANGLES = np.linspace(0, 2 * np.pi, 36, endpoint=False)
_RING_COS, _RING_SIN = np.cos(_RING_ANGLES), np.sin(_RING_ANGLES)
_TILT = np.radians(-20.0)
_TILT_COS, _TILT_SIN = np.cos(_TILT), np.sin(_TILT)


def _ring_score(
    ink: np.ndarray,
    grown: np.ndarray,
    line_rows: np.ndarray,
    cx: float,
    cy: float,
    spacing: float,
    inner_ink: np.ndarray | None = None,
    floor: float | None = None,
) -> float | None:
    """Similarity of (cx, cy) to a slightly tilted hollow notehead: ring ink ratio minus interior ink ratio (`inner_ink` overrides interior sampling).
    `floor`: minimum score needed by the caller; if ring coverage is already below `floor`, skip interior sampling and return None."""
    a, b = 0.58 * spacing, 0.4 * spacing
    xs = cx + a * _RING_COS * _TILT_COS - b * _RING_SIN * _TILT_SIN
    ys = cy + a * _RING_COS * _TILT_SIN + b * _RING_SIN * _TILT_COS
    xi, yi = np.round(xs).astype(int), np.round(ys).astype(int)
    if xi.min() < 0 or yi.min() < 0 or xi.max() >= ink.shape[1] or yi.max() >= ink.shape[0]:
        return None
    ring = float(grown[yi, xi].mean())
    if floor is not None and ring < floor:
        return None
    # Include the center patch in the interior sample: X dead-note heads also have ink on the ring, but cross right at the center.
    radius = max(1, int(round(0.12 * spacing)))
    inside = ink if inner_ink is None else inner_ink
    centre = inside[int(round(cy)) - radius : int(round(cy)) + radius + 1, int(round(cx)) - radius : int(round(cx)) + radius + 1]
    inner = [centre[~line_rows[int(round(cy)) - radius : int(round(cy)) + radius + 1]].ravel()] if centre.size else []
    for scale in (0.2, 0.4):
        px, py = np.round(cx + scale * (xs - cx)).astype(int), np.round(cy + scale * (ys - cy)).astype(int)
        keep = ~line_rows[py]
        inner.append(inside[py[keep], px[keep]])
    samples = np.concatenate(inner)
    fill = float(samples.mean()) if samples.size else 0.0
    return ring - fill


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill holes enclosed by ink strokes (flood-fill background from the border; unreached background pixels are holes)."""
    padded = np.pad(mask.astype(np.uint8), 1)
    flood = padded.copy()
    cv2.floodFill(flood, None, (0, 0), 1)
    holes = (flood == 0).astype(np.uint8)
    return (padded | holes)[1:-1, 1:-1]


def _accent(ink: np.ndarray, head_x: float, head_y: float, stem_up: bool, spacing: float) -> str | None:
    """Detect an accent articulation 0.75–4.5 Sp on the notehead side opposite the stem (~1 Sp isolated mark):
    - "strong-accent" (marcato): apex pointing outward ("^" above, "v" below)—outer third centered, open end split into left/right segments;
    - "accent": horizontal wedge (">")—apex on the right centered vertically, open left side split into top/bottom segments."""
    x0, x1 = int(head_x - 1.0 * spacing), int(head_x + 1.0 * spacing)
    if stem_up:
        y0, y1 = int(head_y + 0.75 * spacing), int(head_y + 4.5 * spacing)
    else:
        y0, y1 = int(head_y - 4.5 * spacing), int(head_y - 0.75 * spacing)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(ink.shape[1], x1), min(ink.shape[0], y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    # Dilate slightly to reconnect thin strokes that often break into dots.
    patch = cv2.dilate(ink[y0:y1, x0:x1].astype(np.uint8), np.ones((3, 3), np.uint8))
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(patch, connectivity=8)
    for index in range(1, count):
        px, py, pw, ph, _area = (int(value) for value in stats[index])
        if px == 0 or py == 0 or px + pw >= patch.shape[1] or py + ph >= patch.shape[0]:
            continue
        mask = labels[py : py + ph, px : px + pw] == index
        # ">" is wider than "^" (~1.5 Sp).
        if 0.8 * spacing <= pw <= 1.9 * spacing and 0.5 * spacing <= ph <= 1.3 * spacing and _wedge(mask):
            return "accent"
        if not (0.6 * spacing <= pw <= 1.4 * spacing and 0.6 * spacing <= ph <= 1.4 * spacing):
            continue
        third = max(1, ph // 3)
        tip, base = (mask[:third], mask[-third:]) if not stem_up else (mask[-third:], mask[:third])
        columns = np.arange(pw)
        tip_x = columns[tip.any(axis=0)]
        if tip_x.size == 0 or abs(float(tip_x.mean()) - pw / 2.0) > 0.2 * pw:
            continue
        # Check rows within 15% of the open end (the thicker arm may protrude by 1–2 rows) for a left/right split with a gap between.
        start = int(round(0.85 * (ph - 1)))
        rows = mask[start:] if not stem_up else mask[: ph - start]
        quarter = max(1, pw // 4)
        if any(len(_runs(row)) >= 2 and row[:quarter].any() and row[-quarter:].any() for row in rows):
            return "strong-accent"
    return None


def _wedge(mask: np.ndarray) -> bool:
    """Horizontal accent wedge ">": wider than tall, ink in the rightmost fifth centered vertically, and at least one column in the leftmost fifth split into top and bottom segments near the edges."""
    height, width = mask.shape
    if width < 1.1 * height:
        return False
    fifth = max(1, width // 5)
    tip_rows = np.flatnonzero(mask[:, -fifth:].any(axis=1))
    if tip_rows.size == 0 or tip_rows[0] < 0.25 * height or tip_rows[-1] > 0.75 * height:
        return False
    quarter = max(1, height // 4)
    return any(
        len(_runs(column)) >= 2 and column[:quarter].any() and column[-quarter:].any() for column in mask[:, :fifth].T
    )


def _staccato(ink: np.ndarray, head_x: float, head_y: float, stem_up: bool, spacing: float) -> bool:
    """Detect an isolated small round dot aligned horizontally with the notehead, 0.5–2.0 Sp on the side opposite the stem."""
    x0, x1 = int(head_x - 0.6 * spacing), int(head_x + 0.6 * spacing)
    if stem_up:
        y0, y1 = int(head_y + 0.5 * spacing), int(head_y + 2.0 * spacing)
    else:
        y0, y1 = int(head_y - 2.0 * spacing), int(head_y - 0.5 * spacing)
    # Expand by 0.5 Sp so slur tips or background fragments touching the outer box are no longer seen as isolated dots.
    margin = int(round(0.5 * spacing))
    # Low ledger-line notes near the TAB can push the bottom past the crop window, high ones the top; clip the overflow while still rejecting border-touching blobs.
    y0 = max(y0, margin)
    if x0 - margin < 0 or x1 + margin > ink.shape[1]:
        return False
    patch = ink[y0 - margin : y1 + margin, x0 - margin : x1 + margin].astype(np.uint8)
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(patch, connectivity=8)
    for index in range(1, count):
        px, py, pw, ph, area = (int(value) for value in stats[index])
        # Center must fall inside the inner box; components touching the outer border belong to longer strokes (stems, slurs, staff lines).
        cx, cy = px + pw / 2.0 - margin, py + ph / 2.0 - margin
        if not (0 <= cx < x1 - x0 and 0 <= cy < y1 - y0):
            continue
        if px == 0 or py == 0 or px + pw >= patch.shape[1] or py + ph >= patch.shape[0]:
            continue
        # Staccato dots are ~0.3–0.4 Sp across; exclude 2–3 px specks (e.g., slur tails cut by a staff line).
        if 0.25 * spacing <= max(pw, ph) <= 0.5 * spacing and 0.6 <= pw / max(1, ph) <= 1.6 and area >= 0.5 * pw * ph:
            return True
    return False


def _tip_dot(ink: np.ndarray, stem_x: float, tip: float, stem_up: bool, spacing: float) -> bool:
    """Detect a staccato dot printed beyond the free end of the stem (or the beam there), centered on the stem and at most 1 Sp away.

    Read from the outside inward, a dot is a run up to 0.5 Sp wide and equally tall that rounds off at once, followed by blank paper or, when blurred together, by a narrower neck and the beam.
    A flag only widens towards the stem, and the stem's own end or staff-line residue on it has plain stem on one side and no beam on the other.
    """
    half, back, reach = (int(round(share * spacing)) for share in (0.5, 0.8, 1.3))
    x0 = int(round(stem_x)) - half
    # The measured stem can run on through a dot close to the beam: start looking a little before its end.
    y0 = max(0, int(tip) - (reach if stem_up else back))
    patch = ink[y0 : int(tip) + (back if stem_up else reach), max(0, x0) : x0 + 2 * half + 1]
    if x0 < 0 or patch.shape[1] != 2 * half + 1:
        return False
    widths, beam = [], []  # Per row: width of the ink on the stem (0 if blank, -1 if too wide, off center or in pieces), and whether it runs on sideways
    for row in patch if stem_up else patch[::-1]:
        near = np.flatnonzero(row[half - half // 2 : half + half // 2 + 1]) + half - half // 2
        if not near.size:
            widths.append(0)
            beam.append(False)
            continue
        blank = np.flatnonzero(~row)
        left, right = max(blank[blank < near[0]], default=-1), min(blank[blank > near[0]], default=row.size)
        width = int(right - left - 1)
        fits = near[-1] < right and width <= 0.5 * spacing and abs((left + right) / 2.0 - half) <= 0.15 * spacing
        widths.append(width if fits else -1)
        beam.append(left < 0 or right == row.size)
    start = next((index for index, width in enumerate(widths) if width), len(widths))
    end = next((index for index in range(start, len(widths)) if widths[index] <= 0), len(widths))
    dot, thin = widths[start:end], 0.25 * spacing
    if not dot or start == 0 or end == len(widths) or max(dot) < 0.3 * spacing:
        return False  # Nothing there, or something reaching in from further out
    inner = next((index for index in range(end, len(widths)) if widths[index]), end)
    if sum(beam[inner : inner + 3]) < 2 and (inner == end or end > reach + 1):
        return False  # Neither at the beam nor wholly beyond the stem: a broken stem, thicker where it crosses a staff line
    if inner == end:  # Runs into the beam: past a neck or a piece of the stem it narrows again, or its full width turns into the beam at once
        while dot[-1] < thin:
            dot.pop()
        if dot[-1] >= max(dot) and dot.count(max(dot)) < 3:
            return False
    cap = next(index for index, width in enumerate(dot) if width >= thin)
    return cap <= 0.2 * spacing and max(dot) / 1.5 <= len(dot) <= 0.5 * spacing + 1


def _runs(profile: np.ndarray) -> list[int]:
    padded = np.concatenate(([0], profile.astype(np.int8), [0]))
    diff = np.diff(padded)
    starts, ends = np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)
    return list(ends - starts)


def _dots(ink: np.ndarray, head_x: float, head_y: float, spacing: float, lines: Sequence[float] = ()) -> int:
    """Count augmentation dots to the right of a notehead: small, round, solid, and isolated from other strokes."""
    # Space noteheads have dots at the same height; line noteheads shift dots up into the space above (~0.6 Sp), never below.
    # Accept dot centers within [-0.95, +0.4] Sp vertically while padding the patch to +-1.3 Sp so high dots do not touch the border.
    # Double-dot second dots sit beyond 2 Sp.
    x0 = int(round(head_x + 0.6 * spacing))
    x1 = int(round(head_x + 2.5 * spacing))
    y0 = int(round(head_y - 1.3 * spacing))
    y1 = int(round(head_y + 1.3 * spacing))
    patch = ink[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)].astype(np.uint8)
    if patch.size == 0:
        return 0
    centre_y = head_y - max(0, y0)
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(patch, connectivity=8)
    dots = 0
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        # Components touching the border are intruding strokes (next note's accidental, beam), not dots.
        if x == 0 or y == 0 or x + width >= patch.shape[1] or y + height >= patch.shape[0]:
            continue
        if not -0.95 * spacing <= centroids[index][1] - centre_y <= 0.4 * spacing:
            continue
        # Dots sit in spaces (~0.5 Sp from staff lines); blobs centered on a staff line are line fragments.
        if any(abs(centroids[index][1] + max(0, y0) - line) < 0.2 * spacing for line in lines):
            continue
        round_enough = 0.6 <= width / max(1, height) <= 1.6
        if 0.2 * spacing <= max(width, height) <= 0.6 * spacing and round_enough and area >= 0.55 * width * height:
            dots += 1
    if not dots and lines:
        dots = _ledger_dot(patch, [line - max(0, y0) for line in lines], spacing)
    if not dots:
        # Restrict touching-dot search to +-0.95 Sp vertically; a taller window lets thick horizontal strokes of naturals/sharps look like round blobs after opening.
        near = ink[max(0, int(round(head_y - 0.95 * spacing))) : max(0, int(round(head_y + 0.95 * spacing))), max(0, x0) : max(0, x1)]
        dots = _touching_dot(near.astype(np.uint8), head_x - max(0, x0), spacing) if near.size else 0
    return min(dots, 2)


def _dot_past_flag(ink: np.ndarray, stem_x: int, head_x: float, head_y: float, spacing: float, lines: Sequence[float]) -> int:
    """Detect an augmentation dot pushed past a downward-curving flag (beyond _dots's 2.5 Sp right boundary).
    Extends 0.9 Sp further right and requires a thin flag stroke from the stem terminating to the left/upper-left of the dot."""
    y0, y1 = max(0, int(round(head_y - 1.3 * spacing))), int(round(head_y + 1.3 * spacing))
    x0, x1 = int(round(head_x + 1.5 * spacing)), int(round(head_x + 3.4 * spacing))
    patch = ink[y0:y1, x0:x1].astype(np.uint8)
    if not patch.size:
        return 0
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(patch, connectivity=8)
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        middle = centroids[index][1] + y0
        if x == 0 or y == 0 or x + width >= patch.shape[1] or y + height >= patch.shape[0] or not -0.95 * spacing <= middle - head_y <= 0.4 * spacing:
            continue
        if any(abs(middle - line) < 0.2 * spacing for line in lines):
            continue
        if not (0.25 * spacing <= max(width, height) <= 0.6 * spacing and 0.6 <= width / max(1, height) <= 1.6 and area >= 0.55 * width * height):
            continue
        # Within 0.5 Sp above the dot, the flag should be a thin stroke: > half of rows have ink <= 0.4 Sp wide (excluding staff/ledger lines).
        above = ink[max(0, y0 + y - int(round(0.5 * spacing))) : y0 + y, stem_x + max(2, int(round(0.2 * spacing))) : x0 + x - 1].sum(axis=1)
        if above.size and 2 * int(((above > 0) & (above <= 0.4 * spacing)).sum()) >= above.size:
            return 1
    return 0


def _ledger_dot(patch: np.ndarray, lines: list[float], spacing: float) -> int:
    """Detect a dot fused to the right end of a ledger line: erase the ledger-line segment entering from the left border (preserving pixels with ink both above and below) and check for a residual round dot straddling that row. `lines`: staff line rows in `patch`."""
    rows = np.concatenate(([0], patch[:, : max(2, int(0.2 * spacing))].all(axis=1).astype(np.int8), [0]))
    for first, last in zip(*(np.flatnonzero(np.diff(rows) == step) for step in (1, -1))):
        middle = (first + last - 1) / 2.0
        beyond = max(lines[0] - middle, middle - lines[-1]) / spacing
        if beyond < 0.8 or abs(beyond - round(beyond)) > 0.2 or last - first > 0.25 * spacing or first == 0 or last == patch.shape[0]:
            continue
        cleared = patch.copy()
        cleared[first:last] &= patch[first - 1] & patch[last]
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(cleared, connectivity=8)
        for x, y, width, height, area in stats[1:].tolist():
            if x == 0 or y == 0 or x + width >= patch.shape[1] or y + height >= patch.shape[0] or not y < first or not last < y + height:
                continue
            if 0.2 * spacing <= max(width, height) <= 0.55 * spacing and 0.6 <= width / height <= 1.6 and area >= 0.55 * width * height:
                return 1
    return 0


def _touching_dot(patch: np.ndarray, head_x: float, spacing: float) -> int:
    """Detect a dot touching the vertical stroke of the next note's natural or sharp (in tight GP spacing), which merges into a border-touching component.
    Morphological opening with a disk wider than thin strokes strips 1–2 px verticals and staff lines, leaving a dot-sized solid circle within 1.5 Sp of the head;
    require empty space on its left and a long vertical stroke immediately on its right (excluding flag/slide intersections)."""
    size = max(3, 2 * int(round(0.15 * spacing)) + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    opened = cv2.morphologyEx(patch, cv2.MORPH_OPEN, kernel)
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(opened, connectivity=8)
    ink = patch > 0
    reach = max(2, int(round(0.4 * spacing)))
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        if x == 0 or y == 0 or x + width >= patch.shape[1] or y + height >= patch.shape[0]:
            continue
        if centroids[index][0] - head_x > 1.5 * spacing:
            continue
        if not (0.25 * spacing <= max(width, height) <= 0.55 * spacing and 0.7 <= width / max(1, height) <= 1.4 and area >= 0.6 * width * height):
            continue
        # Opening shrinks the blob slightly, so leave a 1-column gap before checking the left side.
        if ink[y : y + height, max(0, x - 4) : max(0, x - 1)].sum() > 1:
            continue
        # A long vertical along the blob's left edge indicates the top-left corner of a natural sign.
        if max(_longest_true_run(column) for column in ink[:, x : x + max(1, width // 3)].T) >= 1.0 * spacing:
            continue
        # The vertical stroke may overlap the right half of the blob, so scan rightward from its center.
        columns = ink[:, x + width // 2 : x + width + reach]
        if columns.size and max(_longest_true_run(column) for column in columns.T) >= 1.0 * spacing:
            return 1
    return 0


def _slashed_dot(no_lines: np.ndarray, head_x: float, head_y: float, spacing: float) -> int:
    """Detect a dot merged with an adjacent slide slash ("7.\\") that misses isolated-dot detection.
    `no_lines` has staff lines removed: open with a disk thicker than the slash to isolate a dot-sized blob, and verify the remainder of that component is a single thin diagonal stroke."""
    x0, x1 = max(0, int(round(head_x + 0.75 * spacing))), max(0, int(round(head_x + 3.0 * spacing)))
    y0, y1 = max(0, int(round(head_y - 1.3 * spacing))), max(0, int(round(head_y + 1.8 * spacing)))
    patch = no_lines[y0:y1, x0:x1].astype(np.uint8)
    if patch.size == 0:
        return 0
    size = max(3, 2 * int(round(0.13 * spacing)) + 1)
    opened = cv2.morphologyEx(patch, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    # Reconnect diagonal segments split across a removed staff line.
    gap = max(3, int(round(0.3 * spacing)))
    _count, labels = cv2.connectedComponents(cv2.dilate(patch, np.ones((gap, gap), np.uint8)), connectivity=8)
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(opened, connectivity=8)
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        # Require at least one clean column to the left (accounting for opening shrinkage) so blobs detached from a head or stem are rejected.
        if no_lines[y0 + y : y0 + y + height, max(0, x0 + x - 4) : x0 + x].any(axis=0).all():
            continue
        if not 0.9 * spacing <= centroids[index][0] + x0 - head_x <= 1.7 * spacing or not -0.95 * spacing <= centroids[index][1] + y0 - head_y <= 0.4 * spacing:
            continue
        if not (0.2 * spacing <= max(width, height) <= 0.65 * spacing and 0.6 <= width / height <= 1.6 and area >= 0.6 * width * height):
            continue
        rows, columns = np.nonzero((labels == labels[y + height // 2, x + width // 2]) & (patch > 0))
        rest = (columns < x - 1) | (columns > x + width) | (rows < y - 1) | (rows > y + height)
        if rest.sum() < 4:
            continue
        span = int(columns[rest].max() - columns[rest].min()) + 1
        if span >= 0.6 * spacing and rest.sum() <= 0.4 * spacing * span and abs(np.corrcoef(columns[rest], rows[rest])[0, 1]) >= 0.85:
            return 1
    return 0


def _longest_true_run(values: np.ndarray) -> int:
    runs = _runs(values)
    return max(runs) if runs else 0


# Sample points for X-noteheads in normalized half-width/half-height coordinates:
# 4 points along each diagonal arm (must have ink), 4 points in each cardinal notch (must be empty),
# and 3 points extending vertically beyond each arm tip (at most one tip may connect to a stem).
_X_ARMS = np.array([[(sx * t, sy * t) for t in (0.3, 0.45, 0.65, 0.9)] for sx in (-1, 1) for sy in (-1, 1)])
_X_GAPS = np.array(
    [[(0, sy * 0.65), (0, sy * 0.95), (-0.3, sy * 0.9), (0.3, sy * 0.9)] for sy in (-1, 1)]
    + [[(sx * 0.7, 0), (sx, 0), (sx * 0.85, -0.3), (sx * 0.85, 0.3)] for sx in (-1, 1)]
)
_X_BEYOND = np.array([[(sx * 0.9, sy * t) for t in (1.4, 1.7, 2.0)] for sx in (-1, 1) for sy in (-1, 1)])


def _x_shaped(ink: np.ndarray, line_rows: np.ndarray, x: float, y: float, spacing: float) -> bool:
    """Check for an X-shaped dead-note head within +-0.3 Sp of (x, y): ink at center and along all four diagonal arms, empty in all four cardinal notches (ignoring staff-line rows).
    Oval heads fill the notches, beam crossings lack full arms, and sharps/naturals have >= 2 vertical extensions vs. at most 1 stem on an X
    (below an X on a downward stem, the curl of its flags may meet the other arm)."""
    pad = int(2 * spacing)
    height, width = ink.shape
    if not (0 <= x < width and 0 <= y < height):
        return False
    y0, y1, x0, x1 = int(y) - pad, int(y) + pad + 1, int(x) - pad, int(x) + pad + 1
    patch = np.zeros((y1 - y0, x1 - x0), bool)
    rows = np.ones(y1 - y0, bool)
    inside = (slice(max(0, -y0), min(height, y1) - y0), slice(max(0, -x0), min(width, x1) - x0))
    patch[inside] = ink[max(0, y0) : y1, max(0, x0) : x1]
    rows[inside[0]] = line_rows[max(0, y0) : y1]
    grown = cv2.dilate(patch.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    steps = np.arange(-0.3, 0.31, 0.1) * spacing
    xs, ys = (values.ravel()[:, None, None] for values in np.meshgrid(x - x0 + steps, y - y0 + steps))

    def filled(mask: np.ndarray, points: np.ndarray, half_w: float, half_h: float) -> np.ndarray:
        row = np.round(ys + points[..., 1] * half_h * spacing).astype(int)
        column = np.round(xs + points[..., 0] * half_w * spacing).astype(int)
        seen = ~rows[row]
        return (mask[row, column] & seen).sum(axis=2) / np.maximum(1, seen.sum(axis=2))

    # Natural-sign vertical spacing varies, so dilate horizontally by 0.3 Sp when checking vertical extensions.
    tall = cv2.dilate(patch.astype(np.uint8), np.ones((1, 2 * int(round(0.3 * spacing)) + 1), np.uint8)) > 0
    middle = grown[np.round(ys[:, 0, 0]).astype(int), np.round(xs[:, 0, 0]).astype(int)]

    def tipped(half_w: float, half_h: float) -> np.ndarray:
        beyond = filled(tall, _X_BEYOND, half_w, half_h) >= 0.9
        return (beyond.sum(axis=1) <= 1) | ~beyond[:, ::2].any(axis=1)  # Even entries lie above the head

    return any(
        bool((
            middle
            & (filled(grown, _X_ARMS, half_w, half_h).min(axis=1) - filled(patch, _X_GAPS, half_w, half_h).max(axis=1) >= 0.9)
            & tipped(half_w, half_h)
        ).any())
        for half_w, half_h in ((0.5, 0.4), (0.6, 0.45), (0.6, 0.55))
    )


def _x_head_center(no_lines: np.ndarray, stem_x: int, end: int, stem_up: bool, spacing: float) -> float | None:
    """Find the vertical center of an X-notehead at a stem end (with staff lines removed): left of the stem for stem-up, right for stem-down.
    Locates the ink run closest to `end` within +-1.5 Sp and returns its vertical midpoint if its height matches a notehead (0.6–1.4 Sp)."""
    width = int(round(1.3 * spacing))
    # Exclude the stem columns themselves (stem_x is the centerline of a 2–3 px stem) so we do not measure the stem.
    trim = max(2, int(round(0.2 * spacing)))
    left, right = (max(0, stem_x - width), max(0, stem_x - trim)) if stem_up else (stem_x + trim, stem_x + width + 1)
    if left >= right:
        return None
    y0, y1 = max(0, int(end - 1.5 * spacing)), min(no_lines.shape[0], int(end + 1.5 * spacing) + 1)
    rows = np.flatnonzero(no_lines[y0:y1, left:right].any(axis=1))
    if not len(rows):
        return None
    # Keep only the continuous ink run closest to the stem end (bridging 1–2 row gaps from erased staff/ledger lines).
    gap = max(3, int(round(0.2 * spacing)))
    runs = np.split(rows, np.flatnonzero(np.diff(rows) > gap) + 1)
    run = min(runs, key=lambda r: 0 if r[0] <= end - y0 <= r[-1] else min(abs(r[0] - (end - y0)), abs(r[-1] - (end - y0))))
    height = run[-1] - run[0] + 1
    if not 0.6 * spacing <= height <= 1.4 * spacing:
        return None
    return float(y0 + (run[0] + run[-1]) / 2)

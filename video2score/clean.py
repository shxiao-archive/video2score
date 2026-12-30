"""Composite multiple observations of a slot into a single clean measure image: align, pixel-vote, denoise, and redraw staff lines."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from video2score.measures import PAD_ABOVE, Measure
from video2score.tidy import clusters, geometry, tidy
from video2score.track import Slot

# Darkness below _PAPER is treated as white paper; above _FULL as solid black; linearly interpolated in between to preserve light anti-aliasing.
_PAPER = 70.0
_FULL = 170.0


@dataclass
class CleanMeasure:
    """A cleaned measure image: grayscale black-on-white, with all coordinates relative to the image's top-left corner."""

    image: np.ndarray
    spacing: float
    staff_top: float
    lines: tuple[float, ...]
    layout: tuple[tuple[int, float], ...]
    kind: str
    left_bar: int
    right_bar: int
    # Grayscale image of the reference raw frame (black-on-white, unvoted, unbinarized). Recognition reads this because thin strokes can fade or drop out in the cleaned image.
    raw: np.ndarray | None = None
    # Additional temporally spaced raw frames aligned to the reference showing the full measure; per-frame recognition voting compensates for single-frame missing strokes or background clutter.
    extra_raws: list[np.ndarray] = field(default_factory=list)


# Maximum number of extra raw frames kept beyond the primary raw frame for recognition voting.
EXTRA_RAWS = 4


def render_slot(slot: Slot) -> CleanMeasure:
    observations = _same_width(slot)
    # Observations that read this slot's measure number serve as anchors: prefer anchors over majority when a look-alike measure leaks into the slot.
    anchors = [item for item in observations if slot.number is not None and item.number == slot.number]
    reference = max(anchors or observations, key=lambda item: item.valid[1] - item.valid[0])
    stack, seen, used, tinted = _aligned_stack(reference, observations)
    # Tinted ink (active playback notes, cursor) does not count as observed in this frame and is deferred to other frames; persistently tinted pixels are filled at the end.
    valid = seen & (tinted == 0)
    # Filter out stray observations from another measure (page flips, cross-fades): keep only frames coherent with the anchor (or majority if no anchor).
    keep = coherent(stack, valid, [index for index, item in enumerate(used) if any(item is anchor for anchor in anchors)])
    stack, valid, seen, tinted = stack[keep], valid[keep], seen[keep], tinted[keep]
    used = [used[index] for index in keep]
    everything = _vote(stack, valid)
    # Vote using only the cleanest frames: washed-out frames, cursors, or dark backgrounds can hollow out noteheads/staff lines or darken paper.
    ranked = _cleanliness(stack, valid, everything, reference.spacing)
    keep = ranked[: max(3, min(5, len(ranked) // 2))] if len(ranked) >= 3 else list(range(len(stack)))
    darkness = np.minimum(_vote(stack[keep], valid[keep]), _floor(stack[keep], valid[keep]))
    # If a pixel is tinted in all of the cleanest frames (actively playing note), fall back to voting across all frames.
    darkness = np.where(valid[keep].any(axis=0), darkness, everything)
    darkness = _restore_thin(darkness, stack[keep], valid[keep])
    darkness = _fill_tinted(darkness, valid, seen, tinted)
    darkness = lift_faint(darkness, reference.spacing)
    ink = np.clip((darkness - _PAPER) / (_FULL - _PAPER), 0.0, 1.0)
    ink = _drop_specks(ink, reference.spacing)
    ink = _drop_gray_blobs(ink, reference.spacing)
    staff_top = PAD_ABOVE * reference.spacing
    margin = reference.left - reference.origin[0]
    right_bar = margin + reference.width
    geo = geometry(staff_top, reference.lines, reference.layout, reference.kind, reference.spacing, margin, right_bar)
    ink = tidy(ink, geo)
    image = (255.0 - ink * 255.0).round().astype(np.uint8)
    return CleanMeasure(
        image=image,
        spacing=reference.spacing,
        staff_top=staff_top,
        lines=reference.lines,
        layout=reference.layout,
        kind=reference.kind,
        left_bar=margin,
        right_bar=right_bar,
        # Use single frames for recognition: multi-frame voting can erase 1-2 px strokes when frames jitter by a pixel.
        **_raws(reference, used, stack, valid, everything, tinted, darkness > _PAPER),
    )


def render_prefix(slots: list[Slot]) -> np.ndarray | None:
    """Render the opening prefix left of measure 1 (vertical instrument name, TAB tuning letters) by voting across observations of the first slot that captured it.

    Returns a black-on-white grayscale image row-aligned with that measure (top staff line at PAD_ABOVE staff spaces), or None if no ink is present.
    """
    for slot in slots[:3]:
        patches = [item.prefix for item in slot.observations if item.prefix is not None]
        patches = [patch for patch in patches if patch.shape == patches[0].shape] if patches else []
        if not patches:
            continue
        spacing = slot.latest.spacing
        darkness = np.median(np.stack(patches).astype(np.float32), axis=0)
        ink = np.clip((darkness - _PAPER) / (_FULL - _PAPER), 0.0, 1.0)
        ink = _drop_gray_blobs(_drop_specks(ink, spacing), spacing)
        # Keep only components near the staff (within 1.5 staff spaces above and 0.7 below) that do not touch the left edge (discarding neighbor numbers and intruding artwork).
        top = PAD_ABOVE * spacing - 1.5 * spacing
        bottom = PAD_ABOVE * spacing + (slot.latest.lines[-1] if slot.latest.lines else 0) + 0.7 * spacing
        count, labels, stats, _centroids = cv2.connectedComponentsWithStats((ink >= 0.35).astype(np.uint8), connectivity=8)
        drop = np.zeros(count, bool)
        for index in range(1, count):
            x, y, w, h, _area = (int(value) for value in stats[index])
            drop[index] = x <= 0 or y + h < top or y > bottom
        ink[drop[labels]] = 0.0
        if float((ink >= 0.5).sum()) < spacing * spacing:
            return None
        # Crop leading left whitespace while preserving the right edge flush against measure 1.
        columns = np.flatnonzero((ink >= 0.35).any(axis=0))
        ink = ink[:, max(0, int(columns[0] - 0.5 * spacing)) :]
        return (255.0 - ink * 255.0).round().astype(np.uint8)
    return None


def render_above(slots: list[Slot]) -> np.ndarray | None:
    """Render the extra strip captured above slot 0 (`Measure.above`, for high tempo markings) by median voting; returns grayscale black-on-white or None if blank."""
    if not slots:
        return None
    patches = [item.above for item in slots[0].observations if item.above is not None]
    patches = [patch for patch in patches if patch.shape == patches[0].shape] if patches else []
    if not patches:
        return None
    spacing = slots[0].latest.spacing
    darkness = np.median(np.stack(patches).astype(np.float32), axis=0)
    ink = np.clip((darkness - _PAPER) / (_FULL - _PAPER), 0.0, 1.0)
    ink = _drop_gray_blobs(_drop_specks(ink, spacing), spacing)
    if not (ink >= 0.5).any():
        return None
    return (255.0 - ink * 255.0).round().astype(np.uint8)


def _same_width(slot: Slot) -> list[Measure]:
    """Filter observations to a consistent measure width: a measure always has the same width (barlines vary by only 1-2 px), whereas mismatched widths come from
    another measure merged via a clipped measure number (e.g., 157 read as 57). Group by width and pick the group with the most matching measure numbers and observations."""
    # Prefer unclipped observations over frame-cut ones whenever available.
    observations = [item for item in slot.observations if not item.cut] or slot.observations
    groups: list[list[Measure]] = []
    for item in observations:
        tol = max(4.0, 0.015 * item.width)
        group = next((members for members in groups if abs(members[0].width - item.width) <= tol), None)
        if group is None:
            groups.append([item])
        else:
            group.append(item)
    if len(groups) == 1:
        return observations

    def weight(members: list[Measure]) -> tuple[int, int]:
        return sum(1 for item in members if slot.number is not None and item.number == slot.number), len(members)

    return max(groups, key=weight)


# Stroke overlap (Dice) between two observations below this indicates different measures.
_SAME_INK = 0.8


def coherent(stack: np.ndarray, valid: np.ndarray, anchors: list[int] | None = None) -> list[int]:
    """Return indices of observations whose stroke overlap with the medoid observation is high enough. When `anchors` are provided, pick the medoid only from `anchors`.

    Compares only thin dark strokes (notes, digits, staff lines): background art varies every frame, so whole-image or broad-darkness comparison cannot reliably distinguish measures.
    """
    count = len(stack)
    if count <= 2 and not anchors:
        return list(range(count))
    solid = np.stack([_strokes(layer) for layer in stack])
    grown = np.stack([cv2.dilate(layer.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0 for layer in solid])
    similarity = np.eye(count)
    for i in range(count):
        for j in range(i + 1, count):
            mask = valid[i] & valid[j]
            a, b = solid[i] & mask, solid[j] & mask
            total = int(a.sum() + b.sum())
            value = float((a & grown[j]).sum() + (b & grown[i]).sum()) / total if total else 1.0
            similarity[i, j] = similarity[j, i] = value
    candidates = anchors or list(range(count))
    centre = max(candidates, key=lambda index: float(similarity[index].sum()))
    return [index for index in range(count) if similarity[centre, index] >= _SAME_INK]


def _strokes(darkness: np.ndarray) -> np.ndarray:
    """Extract thin dark strokes via morphological top-hat, subtracting dark background regions wider than 9 px so only notes, digits, and staff lines remain."""
    image = np.clip(darkness, 0, 255).astype(np.uint8)
    background = cv2.morphologyEx(image, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return cv2.subtract(image, background) >= 90


def _cleanliness(stack: np.ndarray, valid: np.ndarray, voted: np.ndarray, spacing: float) -> list[int]:
    """Rank frames by cleanliness: residual darkness on voted paper pixels plus missing darkness on voted ink pixels.
    Exclude rows more than 2 staff spaces above the top line if they are mostly non-paper (e.g., translucent score bands showing video behind the top margin)."""
    top = int((PAD_ABOVE - 2.0) * spacing)
    above = stack[:, :top][valid[:, :top]]
    if above.size and np.median(above) >= _PAPER:
        stack, valid, voted = stack[:, top:], valid[:, top:], voted[top:]
    paper = voted < _PAPER
    ink = voted >= _FULL
    scored: list[tuple[float, int]] = []
    for index in range(len(stack)):
        mask = valid[index]
        on_paper, on_ink = paper & mask, ink & mask
        if not on_paper.any():
            continue
        noise = float(np.mean(stack[index][on_paper]))
        missing = float(np.mean(np.clip(voted[on_ink] - stack[index][on_ink], 0, None))) if on_ink.any() else 0.0
        scored.append((noise + missing, index))
    return [index for _score, index in sorted(scored)]


def _raws(
    reference: Measure,
    used: list[Measure],
    stack: np.ndarray,
    valid: np.ndarray,
    voted: np.ndarray,
    tinted: np.ndarray,
    ink: np.ndarray,
) -> dict[str, object]:
    """Select the cleanest single frames showing the full measure for recognition.

    Cleanliness sums noise on voted paper pixels (background art, cursor) and missing ink on voted ink pixels (occlusion); lower is cleaner.
    The cleanest frame becomes `raw` and the next few become `extra_raws` for recognition voting, all aligned to the reference.

    "Full measure" only checks rows needed for recognition (from 3 staff spaces above line 1 to the bottom), since the score crop's top edge can jump
    by dozens of pixels across frames above the measure-number/tempo area, which would otherwise discard half the valid frames.
    """
    top = max(reference.valid[0], int(PAD_ABOVE * reference.spacing - 3.0 * reference.spacing))
    needed = np.zeros(stack.shape[1], bool)
    needed[top : reference.valid[1]] = True
    rows = valid.any(axis=2)
    ranked = [index for index in _cleanliness(stack, valid, voted, reference.spacing) if (rows[index] & needed).sum() >= 0.95 * needed.sum()]
    if not ranked:
        return {"raw": (255 - lift_faint(reference.darkness, reference.spacing)).astype(np.uint8), "extra_raws": []}
    picks = ranked[: 1 + EXTRA_RAWS]
    # Tinted pixels are recorded as paper in `stack`. Video compression can add chroma fringes around black text that break thin strokes (e.g., '6' breaking into '5').
    # Restore original darkness on pixels confirmed as ink by voting, while keeping cursor/highlight areas on paper clean.
    layers = [np.clip(np.where(ink, np.maximum(stack[index], tinted[index]), stack[index]), 0, 255) for index in picks]
    images = [(255 - lift_faint(layer, reference.spacing)).astype(np.uint8) for layer in layers]
    return {"raw": images[0], "extra_raws": images[1:]}


def _aligned_stack(
    reference: Measure,
    observations: list[Measure],
) -> tuple[np.ndarray, np.ndarray, list[Measure], np.ndarray]:
    """Align all observations to `reference` (within a few pixels) and stack them. Returns (stack, valid_mask, used_observations, aligned_tinted_darkness)."""
    height, width = reference.darkness.shape
    layers: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    tints: list[np.ndarray] = []
    used: list[Measure] = []
    for item in observations:
        patch, rows = item.darkness, item.valid
        dx, dy = (0, 0) if item is reference else _best_shift(reference, item)
        layer = np.zeros((height, width), np.float32)
        mask = np.zeros((height, width), bool)
        src = patch.astype(np.float32)
        # Destination [y, x] samples source [y - dy, x - dx]; out-of-bounds areas stay unseen.
        ys0, ys1 = max(0, dy), min(height, patch.shape[0] + dy)
        xs0, xs1 = max(0, dx), min(width, patch.shape[1] + dx)
        if ys1 <= ys0 or xs1 <= xs0:
            continue
        layer[ys0:ys1, xs0:xs1] = src[ys0 - dy : ys1 - dy, xs0 - dx : xs1 - dx]
        tint = np.zeros((height, width), np.float32)
        if item.tinted is not None:
            tint[ys0:ys1, xs0:xs1] = item.tinted[ys0 - dy : ys1 - dy, xs0 - dx : xs1 - dx]
        lo = max(ys0, rows[0] + dy)
        hi = min(ys1, rows[1] + dy)
        if hi > lo:
            mask[lo:hi, xs0:xs1] = True
        layers.append(layer)
        masks.append(mask)
        tints.append(tint)
        used.append(item)
    return np.stack(layers), np.stack(masks), used, np.stack(tints)


def _best_shift(reference: Measure, item: Measure) -> tuple[int, int]:
    """Barlines and staff lines are already roughly aligned; search within +-3 px for the shift with best ink overlap."""
    base = _plain(reference)
    other = _plain(item)
    rows = (max(reference.valid[0], item.valid[0]) + 3, min(reference.valid[1], item.valid[1]) - 3)
    if rows[1] - rows[0] < 8:
        return 0, 0
    height = min(base.shape[0], other.shape[0])
    width = min(base.shape[1], other.shape[1])
    best = (float("inf"), 0, 0)
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            y0, y1 = rows[0], min(rows[1], height)
            a = base[y0:y1, 3 : width - 3]
            b = other[y0 - dy : y1 - dy, 3 - dx : width - 3 - dx]
            if a.shape != b.shape or a.size == 0:
                continue
            score = float(np.mean(np.abs(a - b)))
            if score < best[0]:
                best = (score, dx, dy)
    return best[1], best[2]


def _plain(measure: Measure) -> np.ndarray:
    """Color-agnostic darkness that keeps tinted notes as ink so frames with highlighted notes align accurately."""
    darkness = measure.darkness.astype(np.float32)
    return darkness if measure.tinted is None else np.maximum(darkness, measure.tinted.astype(np.float32))


def _sorted_median(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute masked median along axis=0 without NaNs or runtime warnings (thread-safe and faster than np.nanmedian)."""
    ordered = np.sort(np.where(mask, values, np.inf), axis=0)
    count = mask.sum(axis=0)
    safe = np.maximum(count, 1)
    lo = np.take_along_axis(ordered, ((safe - 1) // 2)[None], axis=0)[0]
    hi = np.take_along_axis(ordered, (safe // 2)[None], axis=0)[0]
    return np.where(count > 0, (lo + hi) * np.float32(0.5), np.float32(0.0)).astype(np.float32)


def _fill_tinted(voted: np.ndarray, valid: np.ndarray, seen: np.ndarray, tinted: np.ndarray) -> np.ndarray:
    """Fill pixels that were tinted in every single frame (e.g., notes only visible while highlighted) using the median of their raw tinted darkness."""
    lost = seen.any(axis=0) & ~valid.any(axis=0)
    if not lost.any():
        return voted
    result = voted.copy()
    result[lost] = _sorted_median(tinted[:, lost], seen[:, lost])
    return result


def _vote(stack: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per-pixel voting: median for 3+ observations, lighter pixel for 2, direct value for 1.

    Background illustrations behind a scrolling band change across frames and get voted out, while persistent notation survives.
    """
    ordered = np.sort(np.where(valid, stack, np.inf), axis=0)
    count = valid.sum(axis=0)
    safe = np.maximum(count, 1)
    lo = np.take_along_axis(ordered, ((safe - 1) // 2)[None], axis=0)[0]
    hi = np.take_along_axis(ordered, (safe // 2)[None], axis=0)[0]
    median = (lo + hi) * np.float32(0.5)
    # Pixels never observed in any frame (clipped by frame edge) have count == 0 and default to paper.
    return np.where(count >= 3, median, np.where(count > 0, ordered[0], np.float32(0.0))).astype(np.float32)


def _floor(stack: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Require ink to persist in nearly every frame (within 1 px): take the second-lightest value of 1-px dilated frames, allowing one outlier frame.

    Scrolling background art can occasionally coincide in 3 of the cleanest frames and survive the median, whereas true notation appears in every frame.
    Unseen frames are ignored; with 1-3 observations, take the lightest value.
    """
    grown = np.stack([cv2.dilate(layer, np.ones((3, 3), np.uint8)) for layer in stack])
    masked = np.where(valid, grown, np.inf)
    ordered = np.sort(masked, axis=0)
    count = valid.sum(axis=0)
    pick = np.where(count >= 4, 1, 0)
    floor = np.take_along_axis(ordered, pick[None], axis=0)[0]
    return np.where(np.isfinite(floor), floor, 0.0).astype(np.float32)


def _restore_thin(voted: np.ndarray, stack: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Restore thin strokes dropped by median voting: 1-2 px stems or hollow notehead rims shift by 1 px across frames and can vanish in the median.

    Any stroke in the cleanest frame (stack[0]) supported within +-1 px horizontally in at least half of the other frames is real and restored.
    """
    count = len(stack)
    if count < 3:
        return voted
    kernel = np.ones((1, 3), np.uint8)
    marks = [(stack[index] >= _PAPER) & valid[index] for index in range(count)]
    support = sum(cv2.dilate(mark.astype(np.uint8), kernel) for mark in marks[1:])
    real = marks[0] & (support * 2 >= count - 1)
    return np.where(real, np.maximum(voted, stack[0]), voted)


# Stems darker than surroundings by less than this mark a measure as having faint thin strokes: ~90% of faint-score frames fall below this,
# vs. <1% (at most 7% under motion blur/compression) for dark scores, where slight thickening does not affect readings.
_FAINT_STEM = 140.0
# Minimum local contrast to count as a thin stroke in faint scores; doubling darkness pushes it past cleaning/recognition thresholds (110, 128) while keeping smooth transitions.
_FAINT_LOW = 60


def lift_faint(darkness: np.ndarray, spacing: float) -> np.ndarray:
    """Double darkness of thin strokes on faint scores (gray stems, broken thin digit strokes); leave measures with dark stems unchanged.

    Ignores disconnected light marks (watermarks, cursor ghosts), staff lines (long horizontal runs), and heavy ink (noteheads, beams, and gaps between beams)
    so boosting does not thicken or merge beams.
    """
    dark = np.clip(darkness, 0, 255).astype(np.uint8)
    solid = (dark >= 110).astype(np.uint8)
    # Local contrast above background: subtract gray background wider than strokes (illustrations, paper shading).
    contrast = cv2.subtract(dark, cv2.morphologyEx(dark, cv2.MORPH_OPEN, _disk(0.7 * spacing)))
    if not _faint_stems(contrast, solid, spacing):
        return darkness
    low = ((contrast >= _FAINT_LOW) | (solid > 0)).astype(np.uint8)
    count, labels = cv2.connectedComponents(low, connectivity=8)
    seeded = np.zeros(count, bool)
    seeded[np.unique(labels[solid > 0])] = True
    heavy = cv2.morphologyEx(low, cv2.MORPH_OPEN, _disk(0.45 * spacing))
    heavy |= cv2.morphologyEx(low, cv2.MORPH_OPEN, np.ones((1, max(5, int(round(1.2 * spacing)))), np.uint8))
    thin = (low > 0) & (heavy == 0) & seeded[labels]
    return np.where(thin, np.minimum(255.0, darkness * 2.0), darkness).astype(darkness.dtype)


def _faint_stems(contrast: np.ndarray, solid: np.ndarray, spacing: float) -> bool:
    """Check whether most stems (thin vertical strokes >= 1.6 staff spaces tall touching solid noteheads/beams) are faint. Ignores background vertical lines not touching solid blobs.
    Uses the 20th percentile per stem (staff-line crossings are darker); requires at least 2 stems to judge."""
    tall = max(9, int(round(1.6 * spacing)))
    strokes = cv2.morphologyEx((contrast >= 50).astype(np.uint8), cv2.MORPH_OPEN, np.ones((tall, 1), np.uint8))
    strokes &= ~cv2.morphologyEx(strokes, cv2.MORPH_OPEN, np.ones((1, max(4, int(0.4 * spacing))), np.uint8))
    blobs = cv2.dilate(cv2.morphologyEx(solid, cv2.MORPH_OPEN, _disk(0.55 * spacing)), np.ones((5, 5), np.uint8))
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(strokes, connectivity=8)
    depths = []
    for index in range(1, count):
        x, y, w, h, _area = (int(value) for value in stats[index])
        if h >= tall and ((labels[y : y + h, x : x + w] == index) & (blobs[y : y + h, x : x + w] > 0)).any():
            depths.append(float(np.percentile(contrast[y : y + h, max(0, x - 2) : x + w + 2].max(axis=1), 20)))
    return len(depths) >= 2 and float(np.percentile(depths, 40)) < _FAINT_STEM


def _disk(size: float) -> np.ndarray:
    side = max(3, int(round(size)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))


def _drop_gray_blobs(ink: np.ndarray, spacing: float) -> np.ndarray:
    """Remove residual gray background blobs inside the staff: sizable gray patches >= 3 px thick located > 2 px away from solid black strokes.

    Notes and digits have solid black cores with only thin gray anti-aliased edges; thin gray strokes (1-2 px stems, hollow notehead rims) are thinner and preserved.
    Because background blobs often touch staff lines, connected-component filtering on full ink misses them; operate directly on the non-core gray mask.
    """
    core = cv2.dilate((ink >= 0.85).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    gray = ((ink >= 0.2) & ~core).astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(gray, connectivity=8)
    if count < 2:
        return ink
    thick = cv2.erode(gray, np.ones((3, 3), np.uint8))
    thick_count = np.bincount(labels[thick > 0], minlength=count)
    blob = (stats[:, cv2.CC_STAT_AREA] >= (0.5 * spacing) ** 2) & (thick_count >= 10)
    blob[0] = False
    cleaned = ink.copy()
    cleaned[blob[labels]] = 0.0
    return cleaned


def _drop_specks(ink: np.ndarray, spacing: float) -> np.ndarray:
    """Remove isolated specks (compression noise, unvoted illustration crumbs) much smaller than an augmentation dot."""
    solid = (ink >= 0.5).astype(np.uint8)
    # Anti-aliased edges of hollow noteheads and thin arcs often break into dotted strings 1-2 px apart; cluster before checking area.
    count, labels, stats = clusters(solid, gap=2)
    limit = max(4, int(round((spacing * 0.18) ** 2)))
    small = np.zeros(count, bool)
    for label in range(1, count):
        if int(stats[label, cv2.CC_STAT_AREA]) < limit:
            small[label] = True
    cleaned = ink.copy()
    cleaned[small[labels]] = 0.0
    # Also wipe faint gray haze (< 0.5 ink) left after voting that does not border any kept stroke.
    kept = ((solid > 0) & ~small[labels]).astype(np.uint8)
    near = cv2.dilate(kept, np.ones((5, 5), np.uint8)) > 0
    cleaned[(cleaned < 0.5) & ~near] = 0.0
    return cleaned

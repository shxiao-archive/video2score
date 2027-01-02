"""Slice a video frame into complete measures, keeping only measures bounded by barlines on both sides (clipped edge measures wait until they appear whole)."""

from __future__ import annotations

import sys
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from video2score.frames import Frame, inverted, score_box
from video2score.staff import Staff, System, chroma, find_systems, level_steps

# Two process-wide settings placed here: CLI, UI, and packaged builds all import this module when converting, while UI startup skips it (avoiding startup overhead).
# Default 5 ms switch interval leaves the main thread waiting on worker threads (MeasureFinder.scan, run._clean_slots) to release the GIL.
sys.setswitchinterval(0.0005)
# OpenCV defaults to spawning all threads, wasting cycles on small patches and contending with worker threads; it ignores OPENCV_FOR_THREADS_NUM so set it after import.
cv2.setNumThreads(1)

# Vertical padding (in staff spaces) above/below the staves: above for measure numbers, high notes, and articulations; below for TAB rhythm stems.
PAD_ABOVE = 6.0
# Extra tempo strip cropped above the system-start measure: spans from ABOVE_EXTRA Sp above the measure top to ABOVE_OVERLAP Sp below it
# (tempo markings can sit up to 9 Sp above the staff, straddling or clearing the measure crop top).
ABOVE_EXTRA = 4.0
ABOVE_OVERLAP = 2.0
PAD_BELOW = 4.5
# Measure-number label region relative to the left barline (in staff spaces).
LABEL_LEFT = 2.5
LABEL_RIGHT = 5.5
LABEL_ABOVE = 3.0
# Stop slightly above the top staff line (GP measure numbers nearly touch it).
LABEL_BELOW = 0.15
# System-start measure-number region relative to the right end of the clef/key/time-signature header (in staff spaces).
HEAD_LABEL_LEFT = 1.0
HEAD_LABEL_RIGHT = 4.5
# Search width (in staff spaces) from the left edge for a pinned "#129" badge above the header.
_PINNED_WIDTH = 11.0
# Minimum horizontal staff-line coverage ratio in page view.
_PAGE_COVER = 0.2
# Final system often has only 1-2 measures; search below the last detected system with this lower threshold (see `_short_last_row`).
_SHORT_ROW_COVER = 0.1
# Staff spacing (px) used for normalized measure signatures: fine enough to distinguish TAB '3' vs '5' and half-space notehead shifts without amplifying compression noise.
_SIGNATURE_SPACING = 8.0
# Max ink mismatch distance in the overlap region when stitching a split measure across a page turn (same threshold as `same_measure`).
_JOIN_DISTANCE = 0.16
# Ink (in square staff spaces, both screens together) an overlap needs before it can place a measure without help from measure numbers: about two notes.
_JOIN_INK = 6.0


@dataclass
class Measure:
    """A single complete measure detected in one frame (all coordinates in full-frame pixels)."""

    frame: int
    seconds: float
    row: int
    left: int
    right: int
    top: float
    spacing: float
    kind: str
    layout: tuple[tuple[int, float], ...]
    lines: tuple[float, ...]
    darkness: np.ndarray = field(repr=False)
    valid: tuple[int, int] = (0, 0)
    signature: np.ndarray = field(repr=False, default_factory=lambda: np.zeros((1, 1), bool))
    sig_rows: tuple[int, int] = (0, 0)
    head: np.ndarray | None = field(repr=False, default=None)
    label: np.ndarray | None = field(repr=False, default=None)
    label_valid: np.ndarray | None = field(repr=False, default=None)
    # Valid mask when comparing label strokes: pixels inside the frame (`label_valid`) and not covered by an active-beat highlight box (`_beat_box`).
    head_valid: np.ndarray | None = field(repr=False, default=None)
    # System-start measure only: region after the clef/key/time-signature header where system-start measure numbers are printed.
    head_label: np.ndarray | None = field(repr=False, default=None)
    head_label_valid: np.ndarray | None = field(repr=False, default=None)
    # Colored pixels (cursors, active colored notes) are zeroed out as paper in `darkness`; store their luminance-based darkness (>= 1) here, 0 elsewhere.
    # During synthesis, colored pixels defer to other frames unless every frame is colored at that pixel.
    tinted: np.ndarray | None = field(repr=False, default=None)
    # System-start measure only: strip immediately to its left (vertical instrument name, TAB tuning letters).
    # Shares rows with `darkness`, spans `PREFIX_WIDTH` (or `PREFIX_WIDTH_CUT`) Sp wide, abutting `darkness` on the right; None for other measures.
    prefix: np.ndarray | None = field(repr=False, default=None)
    # System-start measure only: strip straddling the top edge of the measure crop (see `ABOVE_EXTRA`) so high tempo markings stay intact. Same width as `darkness`.
    above: np.ndarray | None = field(repr=False, default=None)
    # Right boundary is the score-box right edge rather than a barline (measure is truncated).
    cut: bool = False
    # System is clipped by the bottom frame edge so only the upper standard staff is visible (`_cut_row`): used as a tracking anchor only (`cut` is also True).
    clipped: bool = False
    # Currently playing measure highlighted in scrolling-band view (`_mark_playing`).
    playing: bool = False
    # Measure number and confidence read during tracking (populated by `track.Tracker`; None if unreadable).
    number: int | None = None
    number_score: float = 0.0
    # Id of the slot `track.Tracker` assigned this detection to.
    slot: int | None = None

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def origin(self) -> tuple[int, int]:
        """Top-left `(x, y)` of `darkness` in full-frame coordinates."""
        return self.left - _MARGIN, int(round(self.top - PAD_ABOVE * self.spacing))


# Extra columns kept on each side of barlines so barlines aren't clipped during typesetting.
_MARGIN = 3
# Width (in staff spaces) cropped to the left of a system start for instrument names and tuning letters.
PREFIX_WIDTH = 10.0
# Wider prefix crop when staff lines run to the left frame edge (clef cropped off, leaving up to 7 sharps + 2-digit time signature).
PREFIX_WIDTH_CUT = 16.0


@dataclass
class FrameMeasures:
    """Systems and complete measures detected in one frame. `rows` stores the top staff-line y of each system."""

    frame: Frame
    box: tuple[int, int, int, int]
    rows: list[float]
    spacing: float
    measures: list[Measure]
    # Pinned "#29" badge above the header (`ocr.read_pinned`): number of the leftmost visible measure, or None.
    pinned: int | None = None
    # True when the first full measure immediately follows a dimmed header's right edge (`_dim_header`, `_name_end`) with no partial measure in between, so `pinned` labels it directly.
    pinned_whole: bool = False
    # Key (fifths) and time signature `(beats, beat_type)` in force where a dimmed header ends (`_header_state`); None where absent or unreadable.
    pinned_key: int | None = None
    pinned_meter: tuple[int, int] | None = None
    # Fixed header panel covering the left edge (`_panel_edge`).
    panel: bool = False
    # Full-frame x-coordinate of that panel's drop-shadow edge in single-system mode, or None (also None for dimmed headers).
    panel_edge: int | None = None
    # Left x-coordinate of the active-beat highlight box (`_beat_box`) in single-system panel mode, or None.
    beat: float | None = None
    # Column centers of thin colored vertical lines spanning the staves (`_tinted_lines`) in single-system mode (playhead or colored header line).
    tinted_lines: tuple[float, ...] = ()
    # The stretch left of the first complete measure in a single-system band is tinted unlike the other measures (`_mark_playing`):
    # the highlighted measure is cut off by the left edge, or a tinted header is pinned there.
    tinted_start: bool = False
    # Count of complete systems in page view that were detected or left uncollected (used only for song-level warnings; does not alter recognition).
    uncollected_rows: int = 0
    # Paper level behind the band (`still_paper`) this frame was read with, in full-frame pixels, or None.
    paper: np.ndarray | None = field(repr=False, default=None)


def frame_measures(
    frame: Frame,
    ratios: tuple[float | None, float | None, float | None, float | None] = (None, None, None, None),
    scale: float = 1.0,
    page: bool = False,
    open_end: bool = False,
    paper: np.ndarray | None = None,
) -> FrameMeasures | None:
    """Detect systems and slice measures in `frame`.
    `scale > 1`: upscale the detected score box when staff spacing is too small (see `survey`); all returned coordinates are in upscaled full-frame space.
    `page`: page view where the score box spans the full sheet. See `staff.find_systems` for `open_end`.
    `paper`: known full-frame paper level behind the band (`still_paper`)."""
    box = score_box(frame.rgb, ratios, page)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    crop = np.ascontiguousarray(frame.rgb[y0:y1, x0:x1])
    level = None if paper is None else np.ascontiguousarray(paper[y0:y1, x0:x1])
    if scale != 1.0:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        level = None if level is None else cv2.resize(level, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_CUBIC)
        x0, y0 = int(round(x0 * scale)), int(round(y0 * scale))
        x1, y1 = x0 + crop.shape[1], y0 + crop.shape[0]
        box = (x0, y0, x1, y1)
    # In page view the score box covers the full page; the final system often spans only 30-40% of page width.
    # Grayscale and chroma are reused by system detection, darkness mapping, and band-edge detection, so compute once per crop.
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    color = chroma(crop)
    systems = find_systems(crop, _PAGE_COVER if page else 0.40, gray, color, open_end, scale)
    if page and len(systems) > 1:
        # Every system in page view shares the same staff layout (e.g., staff+tab). Top/bottom systems with fewer lines
        # are vertically clipped by the viewport (only staff or only TAB showing, where stems mimic barlines); trim from both ends until complete.
        lines = [sum(staff.count for staff in system.staves) for system in systems]
        whole = [index for index, count in enumerate(lines) if count == max(lines)]
        systems = systems[whole[0] : whole[-1] + 1]
    elif len(systems) > 1:
        systems[-1] = _cut_row(systems, gray.shape[0])
    if not systems:
        return None
    if page:
        systems += _short_last_row(crop, gray, color, systems[-1])
    darkness, tinted = darkness_map(crop, with_tinted=True, gray=gray, color=color, veiled=max(system.spacing for system in systems), level=level)
    measures: list[Measure] = []
    pinned = beat = pinned_key = pinned_meter = None
    dim = _dim_header(darkness, tinted, systems[0]) if len(systems) == 1 else None
    if dim is not None:
        # Restore the dimmed header to normal ink darkness and treat it as a fixed header panel: skip the partial cell underneath and add its left staff end.
        start, edge, gain = dim
        under = max(edge + 0.3 * systems[0].spacing, _name_end(darkness, systems[0], dim) + systems[0].spacing)
        darkness[:, :edge] = np.minimum(255.0, darkness[:, :edge] * gain).astype(np.uint8)
        pinned_key, pinned_meter = _header_state(darkness, systems[0], start, edge)
        systems[0] = replace(systems[0], bars=(start, *systems[0].bars))
        panels = [edge]
    else:
        panels = [_panel_edge(gray, system) for system in systems]
    for row, system in enumerate(systems):
        upper = (systems[row - 1].bottom + system.top) / 2.0 if row > 0 else 0.0
        lower = (system.bottom + systems[row + 1].top) / 2.0 if row + 1 < len(systems) else float(y1 - y0)
        upper, lower = _band_edges(gray, system, upper, lower)
        measures.extend(
            _system_measures(frame, system, box, upper + y0, lower + y0, darkness, row, tinted, scale, panels[row], dim is not None)
        )
    spacing = float(np.median([system.spacing for system in systems]))
    pinned_whole = dim is not None and bool(measures) and measures[0].left - box[0] <= under
    if len(systems) == 1 and panels[0] is not None and (veil := _beat_box(tinted, systems[0])) is not None:
        beat = float(np.flatnonzero(veil)[0] + box[0])
    if len(systems) == 1:
        from video2score.ocr import read_pinned

        top = systems[0].top
        rows = slice(max(0, int(top - 6.5 * spacing)), max(0, int(top - 2.4 * spacing)))
        if rows.stop - rows.start >= 2 * spacing:
            pinned = read_pinned(darkness[rows, : int(round(_PINNED_WIDTH * spacing))], spacing)
    uncollected_rows = _uncollected_page_rows(crop, gray, color, systems, measures) if page else 0
    tinted_start = False if page else _mark_playing(crop, box, measures)
    return FrameMeasures(
        frame=frame,
        box=box,
        rows=[system.top + y0 for system in systems],
        spacing=spacing,
        measures=measures,
        pinned=pinned,
        pinned_whole=pinned_whole,
        pinned_key=pinned_key,
        pinned_meter=pinned_meter,
        panel=any(edge is not None for edge in panels),
        panel_edge=panels[0] + box[0] if len(systems) == 1 and dim is None and panels[0] is not None else None,
        beat=beat,
        tinted_lines=tuple(x + box[0] for x in _tinted_lines(tinted, systems[0])) if len(systems) == 1 else (),
        tinted_start=tinted_start and len(systems) == 1,
        uncollected_rows=uncollected_rows,
        paper=paper,
    )


def _cut_row(systems: list[System], height: int) -> System:
    """When the bottom system in a scrolling band only shows its upper staff (possibly missing its bottom line, with the lower staff outside the frame), extrapolate its full staves from an upper complete system and mark it `clipped`.
    Capturing it standalone would produce TAB-less duplicates before the full system scrolls in; completing it lets the tracker recognize it."""
    last = systems[-1]
    whole = max(systems[:-1], key=lambda system: sum(staff.count for staff in system.staves))
    first, model = (min(system.staves, key=lambda staff: staff.top) for system in (last, whole))
    if (
        whole.kind != "staff+tab"
        or sum(staff.count for staff in last.staves) >= sum(staff.count for staff in whole.staves)
        or last.top + whole.bottom - whole.top < height
        or abs(first.spacing - model.spacing) > 0.1 * model.spacing
    ):
        return last
    down = first.top - model.top
    staves = tuple(replace(staff, lines=tuple(y + down for y in staff.lines)) for staff in whole.staves)
    return replace(last, staves=staves, edge=None, clipped=True)


def _mark_playing(rgb: np.ndarray, box: tuple[int, int, int, int], measures: list[Measure]) -> bool:
    """Detect a single full-measure active highlight tint (background color distinct from all other measures) and set `Measure.playing`.
    Return True if the stretch left of the first measure stands out the same way (`FrameMeasures.tinted_start`)."""
    if len(measures) < 3:
        return False
    paper = []
    for measure in measures:
        # Sample only the upper standard-staff rows, which are visible even on clipped systems.
        top, bottom = int(measure.top) - box[1], int(measure.top + 3 * measure.spacing) - box[1]
        paper.append(np.median(rgb[top:bottom, measure.left - box[0] : measure.right - box[0] : 6].reshape(-1, 3), axis=0))
    plain = np.median(np.stack(paper), axis=0)
    apart = np.abs(np.stack(paper) - plain).max(axis=1)
    index = int(np.argmax(apart))
    others = np.delete(apart, index)
    measures[index].playing = bool(apart[index] >= 12 and others.max() <= 6)
    first = measures[0]
    top, start = int(first.top) - box[1], first.left - box[0]
    if start < 2 * first.spacing or others.max() > 6:
        return False
    shade = np.median(rgb[top : top + int(3 * first.spacing), : start - 3 : 2].reshape(-1, 3), axis=0)
    return bool(np.abs(shade - plain).max() >= 12)


class MeasureFinder:
    """Detect measures frame by frame while remembering whether the score is dark-on-light or light-on-dark.

    Tries the last successful polarity first and falls back to the opposite polarity only on misses (e.g., intros or transitions).
    """

    def __init__(
        self,
        ratios: tuple[float | None, float | None, float | None, float | None] = (None, None, None, None),
        scale: float = 1.0,
        page: bool = False,
    ) -> None:
        self.ratios = ratios
        self.scale = scale
        self.page = page
        self._order = [False, True]
        self.found = {False: 0, True: 0}
        # Paper level behind the band per polarity (`learn_paper`); empty unless the band lies over a still picture.
        self.papers: dict[bool, np.ndarray] = {}

    def learn_paper(self, frames: Iterable[Frame]) -> None:
        """Learn the paper level (`still_paper`) from frames spread over the video when a semi-transparent band lies over a bright picture.
        Stops after `_PROBES` frames unless most of them have such a ground (`_veiled_ground`), so ordinary scores are read exactly as before."""
        trial = MeasureFinder(self.ratios, self.scale, self.page)
        seen: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
        veiled = 0
        spacing = 0.0
        for count, frame in enumerate(frames, start=1):
            found = trial(frame)
            if found is not None:
                gray = cv2.cvtColor(found.frame.rgb, cv2.COLOR_RGB2GRAY)
                box = tuple(int(round(value / self.scale)) for value in found.box)
                spacing = found.spacing / self.scale
                seen.append((gray, box))
                if count <= _PROBES:
                    crop = gray[box[1] : box[3], box[0] : box[2]]
                    veiled += _veiled_ground(crop, cv2.dilate(crop, np.ones((31, 31), np.uint8)), spacing) is not None
            if count == _PROBES and 2 * veiled <= _PROBES:
                return
        paper = still_paper(seen, spacing)
        if paper is not None:
            self.papers[trial._order[0]] = paper

    def __call__(self, frame: Frame, open_end: bool = False, first: tuple[bool, FrameMeasures | None] | None = None) -> FrameMeasures | None:
        """`first`: optional `(invert, result)` precomputed by `scan` in a worker thread; reused if it matches the current primary polarity."""
        for invert in self._order:
            if first is not None and first[0] == invert:
                found = first[1]
            else:
                found = frame_measures(inverted(frame) if invert else frame, self.ratios, self.scale, self.page, open_end, self.papers.get(invert))
            if found is not None and found.measures:
                if invert != self._order[0]:
                    self._order.reverse()
                self.found[invert] += 1
                return found
        return None

    def scan(self, frames: Iterable[Frame], ahead: int = 4, workers: int = 2) -> Iterator[tuple[Frame, FrameMeasures | None]]:
        """Yield `(frame, self(frame))` while speculatively precomputing upcoming frames in worker threads using the current polarity
        (cv2/numpy release the GIL, giving ~2x throughput with 2 workers). Results pass through `__call__` on consumption,
        recomputing synchronously if polarity flipped or missed, so output is identical to sequential calls."""
        with ThreadPoolExecutor(workers) as pool:
            queue: deque[tuple[Frame, bool, Future]] = deque()
            source = iter(frames)
            try:
                while True:
                    while len(queue) < ahead and (frame := next(source, None)) is not None:
                        invert = self._order[0]
                        image = inverted(frame) if invert else frame
                        queue.append((frame, invert, pool.submit(frame_measures, image, self.ratios, self.scale, self.page, paper=self.papers.get(invert))))
                    if not queue:
                        return
                    frame, invert, future = queue.popleft()
                    yield frame, self(frame, first=(invert, future.result()))
            finally:
                for _, _, future in queue:
                    future.cancel()

    @property
    def polarity(self) -> str:
        return "dark" if self.found[True] > self.found[False] else "light"


def join_turn(before: FrameMeasures, after: FrameMeasures, finder: MeasureFinder) -> Measure | None:
    """Stitch the one measure split across a full-screen page turn (see `join_screens`)."""
    return next(iter(join_screens(before, [], after, finder)[0]), None)


def join_screens(before: FrameMeasures, between: list[Frame], after: FrameMeasures, finder: MeasureFinder) -> tuple[list[Measure], bool]:
    """Stitch what lies between the last whole measure of `before` and the first whole measure of `after`: a measure split by a page turn or wider than the screen.

    `before` shows only its left half and `after` only its right half, so neither counts as complete. When the screens overlap, find the
    horizontal shift, concatenate them into one wide image, and slice normally. `between`: frames in the same place showing no whole measure
    at all, chained in order when the measure (or several in a row) takes more than two screens.
    Returns the measures left to right (empty if the screens don't connect) and whether the overlap alone proves the shift (`_proven_shift`);
    otherwise repeated notes could match shifted by a beat, so the caller needs measure numbers as evidence.
    """
    if finder.page or any(value is not None for value in finder.ratios):
        # Shortcut: skip stitching in page view or with manual crop ratios (box/coordinate transforms would need separate handling).
        return [], False
    if len(before.rows) != 1 or len(after.rows) != 1 or not before.measures or not after.measures:
        return [], False
    if abs(after.spacing - before.spacing) > 0.06 * before.spacing or abs(after.rows[0] - before.rows[0]) > 0.3 * before.spacing:
        return [], False
    # Measure coordinates are upscaled while frame pixels are not: convert back to native frame pixels to match/stitch, then slice at `scale`.
    scale = finder.scale
    spacing = before.spacing / scale
    lines = sorted((before.measures[0].top + line) / scale for line in before.measures[0].lines)
    last = int(round(max(measure.right for measure in before.measures) / scale))
    first = int(round(min(measure.left for measure in after.measures) / scale))
    end = int(round(before.box[2] / scale))
    start = _faded_until(after.frame.rgb, lines, spacing, int(round(after.box[0] / scale)), first)
    if after.panel_edge is not None:
        # Music scrolls underneath the panel, whose shadow returns to paper within 1.5 Sp (`_panel_edge`).
        start = max(start, int(round(after.panel_edge / scale + 1.5 * spacing)))
    need = int(round(2.0 * spacing))
    if first - start < need:
        # The dimmed header's left vertical edge was treated as a barline, turning the header + exposed remnant into a single "measure":
        # its right barline is the split measure's right barline. Require the faded header to span at least a clef width (a few pixels is just a fade edge).
        remnant = int(round(min(measure.right for measure in after.measures) / scale))
        faded = _faded_until(after.frame.rgb, lines, spacing, int(round(after.box[0] / scale)), remnant)
        if faded - first >= need:
            first, start = remnant, faded
    if end - last < need or first - start < need:
        return [], False
    # Compare only the staff-line rows: measure numbers above and stems below may be cropped differently across pages.
    rows = slice(max(0, int(round(lines[0] - 0.5 * spacing))), int(round(lines[-1] + 0.5 * spacing)))
    frames = [before.frame, *(inverted(frame) if finder._order[0] else frame for frame in between), after.frame]
    glyphs = _glyph_layers(before.frame.rgb[rows], spacing, start, end)
    images, places, seams = [before.frame.rgb], [0], []
    proven = True
    for index, frame in enumerate(frames[1:], start=1):
        following = _glyph_layers(frame.rgb[rows], spacing, start, end)
        distance, ink = _overlaps(glyphs, following)
        distance, ink = distance[: max(0, end - start - need) + 1], ink[: max(0, end - start - need) + 1]
        shift = _proven_shift(distance, ink, spacing)
        if index < len(frames) - 1:
            if shift is None:
                return [], False
            if shift == 0:
                continue  # Same screen still showing
        elif shift is None or first + shift <= end:
            # The first whole measure starts on the previous screen already, or nothing is proven: fall back to the longest overlap that hides it.
            shift = None if between else _longest_overlap(distance, ink, spacing, max(last - start, end - first) + 1)
            proven = False
        if shift is None:
            return [], False
        seams.append(max([_seam(glyphs[2], following[2], shift, start, end) + places[-1], *seams[-1:]]))
        images.append(frame.rgb)
        places.append(places[-1] + shift)
        glyphs = following
    right = first + places[-1]

    def strip(layers: list[np.ndarray]) -> np.ndarray:
        cuts = zip(layers, places, [0, *seams], [*seams, None])
        return np.concatenate([layer[:, lo - place : None if hi is None else hi - place] for layer, place, lo, hi in cuts], axis=1)

    paper = None if before.paper is None else strip([before.paper] * len(images))
    found = frame_measures(Frame(before.frame.index, before.frame.seconds, strip(images)), scale=scale, paper=paper)
    tolerance = max(3.0, 0.3 * spacing)
    bars = [measure for measure in (found.measures if found is not None else []) if measure.left / scale >= last - tolerance and measure.right / scale <= right + tolerance]
    whole = bars and abs(bars[0].left / scale - last) <= tolerance and abs(bars[-1].right / scale - right) <= tolerance
    if not whole or any(a.right != b.left for a, b in zip(bars, bars[1:])) or (len(bars) > 1 and not between):
        return [], False
    return bars, proven


def _glyph_layers(rgb: np.ndarray, spacing: float, start: int, end: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boolean `(ink, ink grown by 1 px, comparable)` layers of the notation glyphs within columns `start`..`end`. Horizontal lines longer than 1 Sp are
    removed: uniform staff lines hinder shift alignment, and uneven background artwork prevents whole-row removal.
    Colored pixels (cursor, highlight box) are not comparable: they differ between screens whatever lies underneath."""
    darkness, tinted = darkness_map(rgb, with_tinted=True)
    ink = (darkness > 128).astype(np.uint8)
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, int(round(spacing))), np.uint8))
    ink = cv2.subtract(ink, lines)
    comparable = tinted == 0
    ink[:, :start] = ink[:, end:] = 0
    comparable[:, :start] = comparable[:, end:] = False
    return ink > 0, (cv2.dilate(ink, np.ones((3, 3), np.uint8)) > 0) & comparable, comparable


def _overlaps(before: tuple[np.ndarray, ...], after: tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Compare two `_glyph_layers` at every shift at once: `after` drawn `s` columns further right on `before`, for s = 0, 1, ...
    Returns `(distance, ink)` per shift: the share of ink not covered by the other screen (as in `signature_distance`) and the ink pixels compared."""
    width = before[0].shape[1]
    size = 2 * width
    # Counting coinciding pixels at every shift is a cross-correlation, summed over rows; a few rows at a time keeps the spectra small.
    hits, total = np.zeros(width + 1, np.complex128), np.zeros(width + 1, np.complex128)
    for y in range(0, len(before[0]), 64):
        (ink_a, grown_a, seen_a), (ink_b, grown_b, seen_b) = (
            [np.fft.rfft(layer[y : y + 64].astype(np.float32), size) for layer in layers] for layers in (before, after)
        )
        hits += (ink_a * grown_b.conj() + grown_a * ink_b.conj()).sum(axis=0)
        total += (ink_a * seen_b.conj() + seen_a * ink_b.conj()).sum(axis=0)
    ink = np.rint(np.fft.irfft(total, size)[:width])
    return 1.0 - np.rint(np.fft.irfft(hits, size)[:width]) / np.maximum(ink, 1.0), ink


def _proven_shift(distance: np.ndarray, ink: np.ndarray, spacing: float) -> int | None:
    """The shift whose overlap holds the most matching ink, or None when it holds too little or another shift matches at least half as much:
    evenly repeated notes match shifted by a note, and a lone note matches any other."""
    good = np.flatnonzero((distance <= _JOIN_DISTANCE) & (ink >= _JOIN_INK * spacing * spacing))
    if not good.size:
        return None
    peaks = [run[np.argmin(distance[run])] for run in np.split(good, np.flatnonzero(np.diff(good) > 0.5 * spacing) + 1)]
    best, *others = sorted(peaks, key=lambda shift: -ink[shift])
    return None if others and ink[others[0]] >= 0.5 * ink[best] else int(best)


def _longest_overlap(distance: np.ndarray, ink: np.ndarray, spacing: float, first: int) -> int | None:
    """First matching local minimum from shift `first` on (longest overlap first): repeated chords per beat could match shifted by a beat,
    whereas page turns usually resume near the start of the split measure."""
    best: int | None = None
    for shift in range(first, len(distance)):
        if ink[shift] < 0.5 * spacing * spacing:  # Require at least 1-2 glyphs in the overlap
            continue
        if best is not None and distance[shift] >= distance[best]:
            break
        if distance[shift] <= _JOIN_DISTANCE:
            best = shift
    return best


def _seam(before: np.ndarray, after: np.ndarray, shift: int, start: int, end: int) -> int:
    """Column (on the earlier screen) where the picture switches to the later one: leaves out as much cursor and highlight box
    (columns mostly not comparable) as possible, otherwise the middle of the overlap."""
    lo = start + shift
    kept = np.concatenate([[0], np.cumsum(before[:, lo:end].mean(axis=0) < 0.5)])
    dropped = np.concatenate([[0], np.cumsum(after[:, start : end - shift].mean(axis=0) < 0.5)])
    covered = kept + dropped[-1] - dropped
    return lo + int(min(np.flatnonzero(covered == covered.min()), key=lambda column: abs(2 * column - (end - lo))))


def _faded_until(rgb: np.ndarray, lines: list[float], spacing: float, left: int, first: int) -> int:
    """Detect a dimmed fixed header on the left after a page turn: staff lines stay faint from `left` across the header
    and return to normal darkness afterward. Return the column where the dimmed region ends (or `left` if none).
    `first` is the first barline; staff lines to its right establish normal darkness."""
    y0 = max(0, int(lines[0] - spacing))
    ink = darkness_map(rgb[y0 : int(lines[-1] + spacing) + 1])
    rows = [int(round(line)) - y0 for line in lines]
    profile = np.median([ink[max(0, row - 1) : row + 2].max(axis=0) for row in rows], axis=0).astype(np.uint8)
    # Smooth over ~0.5 Sp with a median filter to ignore local darkness spikes from clefs and notes.
    profile = cv2.medianBlur(profile[None, :], 2 * max(1, int(round(0.25 * spacing))) + 1)[0]
    faint = np.flatnonzero(profile[left:first] < 0.7 * np.median(profile[first:]))
    if not faint.size or len(faint) < 0.7 * (faint[-1] + 1):
        return left
    return left + int(faint[-1]) + 1


def _short_last_row(crop: np.ndarray, gray: np.ndarray, color: np.ndarray, last: System) -> list[System]:
    """Detect an underfilled final system below `last` in page view (only 1-2 measures at song end), requiring matching
    staff structure, spacing, and left margin. Lowering the threshold page-wide would let beams mimic lines and disrupt full systems."""
    top = int(last.bottom + last.spacing)
    if gray.shape[0] - top < 0.5 * (last.bottom - last.top):
        return []
    found = [
        replace(system, staves=tuple(replace(staff, lines=tuple(y + top for y in staff.lines)) for staff in system.staves))
        for system in find_systems(crop[top:], _SHORT_ROW_COVER, gray[top:], color[top:])
    ]
    return [
        system
        for system in (_finish_tab(system, last, gray.shape[0]) for system in found)
        if len(system.bars) >= 2
        and abs(system.left - last.left) <= last.spacing
        and [staff.count for staff in system.staves] == [staff.count for staff in last.staves]
        and all(abs(a.spacing - b.spacing) <= 0.1 * b.spacing for a, b in zip(system.staves, last.staves))
    ]


def _finish_tab(system: System, model: System, height: int) -> System:
    """Complete the TAB of an underfilled final system that runs off the bottom of the page after four lines or more: nothing scrolls it into view,
    so what shows is all there will ever be. The missing lines are laid outside the frame at the spacing of the visible ones."""
    *upper, tab = system.staves
    missing = model.staves[-1].count - tab.count
    if (
        not upper
        or len(system.staves) != len(model.staves)
        or not 0 < missing <= model.staves[-1].count - 4
        or tab.bottom + tab.spacing < height - 0.3 * tab.spacing
        or system.right - system.left > 0.5 * (model.right - model.left)
    ):
        return system
    lines = tab.lines + tuple(tab.bottom + step * tab.spacing for step in range(1, missing + 1))
    return replace(system, staves=(*upper, replace(tab, lines=lines)))


def _uncollected_page_rows(
    crop: np.ndarray,
    gray: np.ndarray,
    color: np.ndarray,
    systems: list[System],
    measures: list[Measure],
) -> int:
    """Count complete staff+tab systems on a page-view frame that were not collected into measures (diagnostic warning only)."""
    ref = next((system for system in systems if len(system.staves) >= 2), None)
    if ref is None:
        return 0
    ref_counts = [staff.count for staff in ref.staves]
    ref_height = ref.bottom - ref.top
    margin = ref.spacing
    height = gray.shape[0]
    collected_rows = {measure.row for measure in measures}

    def matches_ref(system: System, y_offset: float = 0.0) -> bool:
        top = system.top + y_offset
        bottom = system.bottom + y_offset
        return (
            len(system.staves) >= 2
            and top >= margin
            and bottom <= height - margin
            and abs(system.left - ref.left) <= ref.spacing
            and [staff.count for staff in system.staves] == ref_counts
            and all(abs(a.spacing - b.spacing) <= 0.1 * b.spacing for a, b in zip(system.staves, ref.staves))
        )

    missed = sum(1 for row, system in enumerate(systems) if row not in collected_rows and matches_ref(system))
    # Scan only uncovered vertical bands tall enough to hold a full system, avoiding redundant full-page scans.
    covered = sorted((system.top - margin, system.bottom + margin) for row, system in enumerate(systems) if row in collected_rows)
    if not covered:
        return missed
    gaps: list[tuple[int, int]] = []
    cursor = 0
    for top, bottom in covered:
        hi = max(0, int(top))
        if hi - cursor >= ref_height:
            gaps.append((cursor, hi))
        cursor = max(cursor, min(height, int(bottom)))
    if height - cursor >= ref_height:
        gaps.append((cursor, height))
    for y0, y1 in gaps:
        for cand in find_systems(crop[y0:y1], _SHORT_ROW_COVER, gray[y0:y1], color[y0:y1]):
            if matches_ref(cand, y0):
                missed += 1
    return missed


def _band_edges(gray: np.ndarray, system: System, upper: float, lower: float) -> tuple[float, float]:
    """Clamp measure crops at the top/bottom edges of a scrolling band: the first full-width luminance step outside the staves.

    A scrolling band is a light semi-transparent strip overlaid on background artwork. Artwork captured beyond the band
    edge stays fixed at the same coordinates on stepped scrolls, so multi-frame voting cannot remove it—clip it here.
    """
    spacing = system.spacing
    left, right = max(0, system.left), min(gray.shape[1], system.right)
    if right - left < 64:
        return upper, lower
    # Compute steps only between `upper` and `lower` (full-frame diffs every frame per system would be slow); `edge[i]` is row `r0+i` -> `r0+i+1`.
    r0 = max(0, int(upper) - 1)
    r1 = min(gray.shape[0], int(lower) + 2)
    edge = level_steps(gray[r0:r1, left:right], max(4, int(round(0.3 * spacing))))
    rows = gray.shape[0] - 1
    start = int(round(system.top - 1.2 * spacing)) - 1
    stop = max(int(upper), 0)
    for y in range(start, stop, -1):
        if 0 <= y < rows and 0 <= y - r0 < len(edge) and edge[y - r0]:
            upper = float(y + 1)
            break
    if system.kind == "tab":
        # Beams under a TAB-only score may span most of the width: below them the paper comes back, below a real edge it does not.
        reach = int(round(1.5 * spacing))
        edge = level_steps(gray[r0:r1, left:right], reach)
        paper = np.median(gray[int(system.bottom + 0.3 * spacing) : int(system.bottom + 1.2 * spacing), left:right], axis=0)
        other = (np.abs(gray[r0:r1, left:right] - paper) > 6).mean(axis=1) >= 0.5
        edge &= [other[index + 1 : index + 1 + reach].mean() >= 0.9 for index in range(len(edge))]
    start = int(round(system.bottom + 1.2 * spacing))
    stop = min(int(lower), rows)
    for y in range(max(start, 0), stop):
        if 0 <= y - r0 < len(edge) and edge[y - r0]:
            lower = float(y)
            break
    return upper, lower


def _panel_edge(gray: np.ndarray, system: System) -> int | None:
    """Detect the drop-shadow edge of a fixed left header panel (instrument name, clef, key, time signature) in horizontal-scrolling
    notation players: >= 70% of non-staff rows drop sharply at the same column then gradually brighten back to paper.
    Returns that column (score-box x) or None. Barlines, stems, and cursors return to paper within 2-3 px and won't match."""
    spacing = system.spacing
    lines = np.concatenate([np.asarray(staff.lines, float) for staff in system.staves])
    rows = np.arange(max(0, int(system.top - spacing)), min(gray.shape[0], int(system.bottom + 0.5 * spacing)))
    rows = rows[np.abs(rows[:, None] - lines[None, :]).min(axis=1) > 2]
    start, width = max(0, int(system.left + 4 * spacing)), int(round(1.5 * spacing))
    stop = min(int(system.left + 30 * spacing), gray.shape[1] - width - 2)
    if not rows.size or stop <= start:
        return None
    band = gray[rows, start : stop + width + 2].astype(np.int16)
    drop = band[:, :-2] - band[:, 2:]
    near = max(4, int(round(0.2 * spacing)))
    for x in np.flatnonzero(((drop >= 30) & (drop <= 140)).mean(axis=0) >= 0.7):
        profile = np.median(band[:, x : x + 2 + width], axis=0)
        # Sharp left edge: a few columns left must still be flat paper (rules out soft vignettes or a barline beside a cursor).
        if x < 4 or abs(np.median(band[:, x - 4]) - profile[0]) > 6:
            continue
        if len(profile) == 2 + width and profile[2 + near] < profile[0] - 20 and profile[-1] >= profile[0] - 10 and (np.diff(profile[3:]) >= -4).all():
            return start + int(x)
    return None


def _dim_header(darkness: np.ndarray, tinted: np.ndarray, system: System) -> tuple[int, int, float] | None:
    """Detect a dimmed fixed header on the left in horizontal page-turning players: staff lines and symbols are roughly
    half-strength from the staff start to the header edge, then jump to normal darkness. Returns `(start, edge, gain)` or None.
    Requires a clef left of the first barline; excludes gradual edge vignettes, dimmed played regions, and colored headers
    (colored pixels are zeroed in `darkness` and cannot be restored by scaling)."""
    from video2score.header import _clef_end

    spacing, staff = system.spacing, system.staves[0]
    if staff.count != 5 or not system.bars or system.bars[0] < 5 * spacing:
        return None
    lines = [int(round(line)) for item in system.staves for line in item.lines]
    profile = np.median([darkness[max(0, row - 1) : row + 2].max(axis=0) for row in lines], axis=0)
    normal = float(np.median(profile[system.bars[0] :]))
    drawn = np.flatnonzero(profile[: system.bars[0]] >= 0.25 * normal)
    if normal < 40 or not drawn.size:
        return None
    start = int(drawn[0])
    # Smooth over ~0.5 Sp to ignore local ink spikes from clefs/meters/notes, then locate the last faint column.
    smooth = cv2.medianBlur(profile[None, :].astype(np.uint8), 2 * max(1, int(round(0.25 * spacing))) + 1)[0]
    faint = start + np.flatnonzero(smooth[start : system.bars[0]] < 0.7 * normal)
    if not faint.size or len(faint) < 0.7 * (faint[-1] + 1 - start):
        return None
    edge = int(faint[-1]) + 1
    near = profile[edge + 2 : edge + 2 + int(round(0.5 * spacing))]
    if not 5 * spacing <= edge - start <= 30 * spacing or not near.size or float(np.median(near)) < 0.85 * normal:
        return None
    header = slice(int(system.top), int(system.bottom) + 1), slice(start, edge)
    coloured, plain = int((tinted[header] > 0).sum()), int((darkness[header] > 40).sum())
    if coloured > 0.2 * (coloured + plain):
        return None
    shade = float(np.median(profile[faint]))
    if shade < 0.25 * normal:
        return None  # Mostly missing staff lines rather than dimmed
    gain = normal / shade
    whole = np.minimum(255.0, darkness[:, :edge] * gain).astype(np.uint8)
    if _clef_end(255 - whole, list(staff.lines), staff.spacing, start, edge) is None:
        return None
    return start, edge, gain


def _name_end(darkness: np.ndarray, system: System, dim: tuple[int, int, float]) -> int:
    """Right end of the half-strength instrument name printed right above a dimmed header (`_dim_header`), or 0 without one.
    The panel is as wide as its widest row and its number names the measure at the panel's right end, so a name longer than
    the clef and signatures below it moves that end past the staff's `edge`."""
    from video2score.header import _segments

    start, edge, gain = dim
    spacing, shade = system.spacing, 255.0 / gain
    rows = darkness[max(0, int(system.top - 2.3 * spacing)) : max(0, int(system.top - 0.15 * spacing)), start:]
    if not rows.size:
        return 0
    # Page ink is full strength; skip it with its soft rim, which is as faint as the name.
    page = cv2.dilate((rows > 1.3 * shade).astype(np.uint8), np.ones((5, 5), np.uint8))
    name = ((rows >= 0.5 * shade) & (page == 0)).astype(np.uint8)
    name = cv2.morphologyEx(name, cv2.MORPH_OPEN, np.ones((3, 1), np.uint8))
    ends = [start + b for a, b in _segments(name.any(axis=0), int(round(spacing))) if start + a < edge]
    return ends[-1] if ends else 0


def _header_state(darkness: np.ndarray, system: System, start: int, edge: int) -> tuple[int | None, tuple[int, int] | None]:
    """Read key (fifths) and time signature from a restored dimmed header spanning `start`..`edge` (see `_dim_header`).
    No accidentals means key 0 only when a readable time signature follows the clef over blank paper; anything else unread is None."""
    from video2score.header import _clef_end, _segments, key_signature
    from video2score.tabrhythm import time_signature

    staff, spacing = system.staves[0], system.spacing
    lines, image = list(staff.lines), 255 - darkness[:, :edge]
    clef = _clef_end(image, lines, spacing, start, edge)
    if clef is None:
        return None, None
    keys = {found for bass in (True, False) if (found := key_signature(image, lines, spacing, start, edge, bass)) is not None}
    key, after = keys.pop() if len(keys) == 1 else (None, clef)
    # Digits fill the staff exactly, while the instrument name right above it would grow onto the upper one.
    inside = darkness[:, :edge].copy()
    inside[: int(round(lines[0] - 0.1 * spacing))] = 0
    meter, span = time_signature((inside >= 110).astype(np.uint8), staff, (start, edge), reach=(edge - after) / spacing, tall=1.0, start=after)
    if meter is None:
        return key, None
    if key is None and not keys:
        ink = (inside[: int(lines[-1] + spacing) + 1, start : span[0]] >= 60).astype(np.uint8)
        for line in lines:
            ink[max(0, int(round(line - 0.2 * spacing))) : int(round(line + 0.2 * spacing)) + 1] = 0
        columns = ink.any(axis=0)
        # An accidental set close to the clef merges with it, so the paper must be blank from where a clef (2.8 spaces wide) ends.
        left = max(_segments(columns[: clef - start], max(1, int(round(0.2 * spacing)))), key=lambda item: item[1] - item[0], default=(0, 0))[0]
        if columns[left + int(round(3.3 * spacing)) :].sum() <= 0.2 * spacing:
            key = 0
    return key, (meter.beats, meter.beat_type)


def _rest_left(darkness: np.ndarray, system: System, panel: int, right: int) -> int | None:
    """Detect a complete whole-measure rest between a pinned header edge `panel` and the first barline `right`, returning
    its inferred left boundary or None. Because a whole rest sits centered in the measure, reflecting its distance from
    `right` gives the left edge; if it stays clear of `panel` with no barline, it is measure 1 (whose header is the pinned panel).
    Notes in measure 1 can't prove nothing is covered on the left, so they aren't matched. Matching echoed rests on TAB are allowed."""
    staff, spacing = system.staves[0], system.spacing
    x0 = panel + int(round(0.5 * spacing))
    if staff.count != 5 or right - x0 < 2 * spacing:
        return None
    top = max(0, int(system.top - spacing))
    ink = (darkness[top : int(system.bottom + spacing) + 1, x0 : right - int(round(0.3 * spacing))] >= 128).astype(np.uint8)
    ink = cv2.subtract(ink, cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, int(round(2 * spacing))), np.uint8)))
    ys, xs = np.nonzero(ink)
    lower = (ys + top > staff.bottom + spacing) | (ys + top < staff.top - spacing)
    if lower.any() and not lower.all():
        echo = xs[lower].min(), xs[lower].max(), np.ptp(ys[lower])
        ys, xs = ys[~lower], xs[~lower]
        if np.abs(np.subtract(echo, (xs.min(), xs.max(), np.ptp(ys)))).max() > max(2.0, 0.2 * spacing):
            return None
    if not ys.size:
        return None
    width, height = int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1
    hangs = staff.lines[1] - 0.2 * spacing <= top + ys.min() and top + ys.max() < staff.lines[1] + 0.75 * spacing
    if not (hangs and 0.8 * spacing <= width <= 1.7 * spacing and height >= 0.25 * spacing and len(ys) >= 0.7 * width * height):
        return None
    left = 2 * (x0 + int(xs.min()) + width // 2) - right
    return left if left >= panel - 0.2 * spacing else None


def _meter_left(darkness: np.ndarray, system: System, panel: int, right: int) -> int | None:
    """If a time signature immediately follows the dimmed header right edge `panel`, this measure is visible from its start
    (only its left barline sits under the header). Return `panel` as its left boundary, or None."""
    from video2score.tabrhythm import time_signature

    staff = system.staves[0]
    meter, span = time_signature((darkness >= 110).astype(np.uint8), staff, (panel, right), reach=3.0, tall=1.0)
    return panel if meter is not None and span[0] - panel <= 1.2 * staff.spacing else None


def _system_measures(
    frame: Frame,
    system: System,
    box: tuple[int, int, int, int],
    upper: float,
    lower: float,
    darkness: np.ndarray,
    row: int,
    tinted: np.ndarray | None = None,
    scale: float = 1.0,
    panel: int | None = None,
    dim: bool = False,
) -> list[Measure]:
    """Slice measures for one system. `darkness` covers only `box`, so subtract box origin. See `_panel_edge` for `panel` and `_dim_header` for `dim`."""
    dx, dy, box_right, box_bottom = box
    spacing = system.spacing
    min_width = max(48, int(round(spacing * 4.0)))
    top = system.top + dy
    lines = tuple(line + dy for staff in system.staves for line in staff.lines)
    height = int(round((PAD_ABOVE + PAD_BELOW) * spacing + (system.bottom - system.top)))
    found: list[Measure] = []
    # A header-only segment (clef/key/time signature immediately followed by a repeat barline) is merged into measure 1's prefix rather than emitted as a measure.
    head_left: int | None = None
    header_left: int | None = None  # Left edge of a header-only segment (some scores print the system-start measure number here instead of over the repeat barline)
    bars = _clef_edge(system, darkness) + list(system.bars)
    _erase_outline(darkness, system, bars)
    label_plain = _washed_label(darkness, tinted, system)
    label_ink = _label_ink(label_plain, tinted, system)
    labels: list = []
    for left, right in zip(bars, bars[1:]):
        if panel is not None and left < panel:
            # Fixed header panel and any exposed partial cell to its right: absorb into measure 1's prefix.
            head_left = left if head_left is None else head_left
            whole_left = _rest_left(darkness, system, panel, right)
            if whole_left is None and dim:
                whole_left = _meter_left(darkness, system, panel, right)
            if whole_left is None:
                continue
            left = whole_left
        if right - left < min_width:
            continue
        measure = Measure(
            frame=frame.index,
            seconds=frame.seconds,
            row=row,
            left=left + dx,
            right=right + dx,
            top=top,
            spacing=spacing,
            kind=system.kind,
            layout=system.layout,
            lines=tuple(line - top for line in lines),
            darkness=np.zeros((1, 1), np.uint8),
            cut=right == system.edge or system.clipped or system.bottom > len(darkness),
            clipped=system.clipped,
        )
        ox, oy = measure.origin
        width = measure.width + 2 * _MARGIN + 1
        patch = np.zeros((height, width), np.uint8)
        # Exclude rows outside the frame or overlapping adjacent systems; record valid bounds so synthesis skips them.
        lo = max(oy, int(np.ceil(upper)), dy)
        hi = min(oy + height, int(np.floor(lower)), box_bottom)
        cx0 = max(ox, dx)
        cx1 = min(ox + width, box_right)
        # Accept a measure truncated right at the right edge (`staff.find_systems` with `open_end`) even without right margin.
        at_edge = right == system.edge and right + 4 >= box_right - dx
        if hi - lo < spacing * 3 or (cx1 - cx0 < width - 2 and not at_edge):
            continue
        patch[lo - oy : hi - oy, cx0 - ox : cx1 - ox] = darkness[lo - dy : hi - dy, cx0 - dx : cx1 - dx]
        measure.darkness = patch
        if not found:
            # Left of the system's first measure: instrument name, tuning letters (plus any header-only segment).
            reach = PREFIX_WIDTH if head_left is not None or _lines_start_at(darkness, measure, box) else PREFIX_WIDTH_CUT
            measure.prefix = _prefix_patch(darkness, box, (ox, oy), (lo, hi), height, spacing, head_left, reach)
            measure.above = _above_patch(darkness, box, (ox, oy), upper, (cx0, cx1), width, spacing, frame.rgb if scale == 1.0 else None)
        colored = None if tinted is None else tinted[lo - dy : hi - dy, cx0 - dx : cx1 - dx]
        # Omit `tinted` when completely zero (identical to None during synthesis) to save memory across accumulated tracker observations.
        if colored is not None and colored.any():
            measure.tinted = np.zeros((height, width), np.uint8)
            measure.tinted[lo - oy : hi - oy, cx0 - ox : cx1 - ox] = colored
        measure.valid = (lo - oy, hi - oy)
        measure.signature, measure.sig_rows = _signature(patch, measure)
        labels.append((measure, "label", _label_patch(label_plain, measure, box), _label_patch(label_ink, measure, box)))
        if not found and head_left is None and _lines_start_at(darkness, measure, box):
            end = _header_end(patch, measure)
            # TAB-only systems start with "TAB" + meter and look header-only when followed by an empty bar, so require a standard staff.
            if end is not None and measure.layout and measure.layout[0][2] == "staff" and _header_only(patch, measure, end):
                head_left = header_left = left
                continue
            # A number printed past the header dodges the clef; a TAB on top has nothing to dodge, and only a tempo mark's stem ("1") would be read there.
            if end is not None and not (measure.layout and measure.layout[0][1]):
                # Keep the right bound clear of the next measure's number.
                right_edge = min(end + HEAD_LABEL_RIGHT * spacing, measure.right - 1.0 * spacing)
                span = (int(round(end - HEAD_LABEL_LEFT * spacing)), int(round(right_edge)))
                if span[1] - span[0] >= 2.0 * spacing:
                    labels.append((measure, "head_label", _label_patch(label_plain, measure, box, span), _label_patch(label_ink, measure, box, span)))
        if not found and header_left is not None:
            span = (int(round(header_left + dx - HEAD_LABEL_LEFT * spacing)), int(round(header_left + dx + HEAD_LABEL_RIGHT * spacing)))
            labels.append((measure, "head_label", _label_patch(label_plain, measure, box, span), _label_patch(label_ink, measure, box, span)))
        found.append(measure)
    _pick_labels(labels)
    veil = _beat_box(tinted, system)
    for measure in found:
        measure.head = _head(measure)
        measure.head_valid = measure.label_valid
        if veil is not None and measure.label_valid is not None:
            left = int(round(measure.left - LABEL_LEFT * spacing)) - dx
            columns = np.clip(np.arange(left, left + measure.label_valid.shape[1]), 0, len(veil) - 1)
            measure.head_valid = measure.label_valid & ~veil[columns]
    return found


def _erase_outline(darkness: np.ndarray, system: System, bars: list) -> None:
    """Erase in-place the rectangular playback outline box around the active measure.
    The outline adds two horizontal and two vertical lines to whichever measure is playing, distorting sparse measures
    and cutting through measure numbers. Its vertical edges hug the barlines, extend above and below the staves, and connect via top/bottom horizontal borders."""
    spacing, reach = system.spacing, int(round(1.5 * system.spacing))
    above = slice(int(round(system.top - 0.7 * spacing)), int(round(system.top - 0.2 * spacing)))
    below = slice(int(round(system.bottom + 0.2 * spacing)), int(round(system.bottom + 0.7 * spacing)))
    if above.start < 0 or below.stop > darkness.shape[0]:
        return
    out = (darkness[above] >= 100).all(axis=0) & (darkness[below] >= 100).all(axis=0)
    out[out] = (darkness[above.start : below.stop, out] >= 100).mean(axis=0) >= 0.9
    columns = np.flatnonzero(out)
    for left, right in zip(bars, bars[1:]):
        starts = columns[(columns > left - reach // 2) & (columns < left + reach)]
        stops = columns[(columns > right - reach) & (columns < right + reach // 2)]
        if right - left < 4 * reach or not starts.size or not stops.size:
            continue
        x0, x1 = int(starts[0]), int(stops[-1])
        # Find where the vertical borders end; a measure number aligned with one border can extend it, so take the shorter side.
        paper = darkness[:, [x0, x1]] < 100
        y0 = max(int(np.flatnonzero(up)[-1]) + 1 if up.any() else 0 for up in paper[: above.start].T)
        y1 = below.stop - 1 + min(int(np.flatnonzero(down)[0]) if down.any() else len(down) for down in paper[below.stop :].T)
        inner = np.median(darkness[:, int(starts[-1]) + 1 : int(stops[0])], axis=1)
        if max(inner[max(0, y0 - 2) : y0 + 3].max(), inner[y1 - 2 : y1 + 3].max()) < 100:
            continue
        for y in (y0, y1):
            _wipe_line(darkness[:, max(0, x0 - 2) : x1 + 3], inner, y)
        beside = np.minimum(np.median(darkness[above], axis=0), np.median(darkness[below], axis=0))
        for x in (x0, x1):
            _wipe_line(darkness[y0 : y1 + 1].T, beside, x)


def _wipe_line(view: np.ndarray, profile: np.ndarray, at: int) -> None:
    """Erase in-place the thin line within ±2 rows of `at` in `view` (including anti-aliased fringes) using `profile`.
    Preserve columns that have ink immediately above or below the line (crossing notes, digits, or staff lines)."""
    near = range(max(0, at - 2), min(len(profile), at + 3))
    first = last = max(near, key=lambda row: profile[row])
    if profile[first] < 100:
        return
    while first > 0 and profile[first - 1] >= 100:
        first -= 1
    while last + 1 < len(profile) and profile[last + 1] >= 100:
        last += 1
    clear = np.ones(view.shape[1], bool)
    for row in (first - 1, last + 1):
        if 0 <= row < len(view):
            clear &= view[row] < 128
    while first > 0 and profile[first - 1] >= 20:
        first -= 1
    while last + 1 < len(profile) and profile[last + 1] >= 20:
        last += 1
    view[first : last + 1, clear] = 0


def _beat_box(tinted: np.ndarray | None, system: System) -> np.ndarray | None:
    """Return a boolean column mask of any semi-transparent active-beat highlight box (including border): colored pixels
    spanning the staves vertically with width 1-4 Sp, or None. Its low-chroma border leaves faint lines in the label zone
    that make numbers appear different. Wider regions are full-measure highlights and narrower ones are cursors."""
    if tinted is None or not tinted.any():
        return None
    rows = (tinted[int(system.top) : int(np.ceil(system.bottom)) + 1] > 0).mean(axis=0) >= 0.5
    edges = np.flatnonzero(np.diff(np.concatenate([[0], rows.astype(np.int8), [0]])))
    veil = np.zeros(len(rows), bool)
    for start, stop in zip(edges[::2], edges[1::2]):
        if system.spacing <= stop - start <= 4.0 * system.spacing:
            veil[max(0, start - 3) : stop + 3] = True
    return veil if veil.any() else None


def under_cursor(measure: Measure) -> bool:
    """Return True if a colored cursor or highlight box stands on this measure: some column is colored over at least half of the staves' height."""
    if measure.tinted is None:
        return False
    top = int(measure.top) - measure.origin[1]
    return bool(((measure.tinted[top : top + int(np.ceil(max(measure.lines))) + 1] > 0).mean(axis=0) >= 0.5).any())


def _tinted_lines(tinted: np.ndarray | None, system: System) -> list[float]:
    """Column centers of thin (< 0.5 Sp wide) colored vertical lines spanning the staves."""
    if tinted is None or not tinted.any():
        return []
    rows = (tinted[int(system.top) : int(np.ceil(system.bottom)) + 1] > 0).mean(axis=0) >= 0.9
    edges = np.flatnonzero(np.diff(np.concatenate([[0], rows.astype(np.int8), [0]])))
    return [(int(start) + int(stop)) / 2.0 for start, stop in zip(edges[::2], edges[1::2]) if stop - start <= 0.5 * system.spacing]


def _pick_labels(labels: list) -> None:
    """Choose between plain and color-restored label patches. Colored measure numbers leave only a dark outline in `plain`, and dark-red ones
    sitting right on the chroma threshold leave pits in their strokes, so switch to `coloured` when the restored ink exceeds the existing dark ink
    or is about as dark as the ink it hugs. At least half of the added pixels must hug the dark ink within 0.2 Sp (ruling out distant colored artwork)."""
    for measure, name, plain, coloured in labels:
        found = plain
        if plain is not None and coloured is not None and (added := coloured[0] != plain[0]).any():
            ink = plain[0] > _LABEL_TINT
            kernel = np.ones((2 * max(1, int(round(_LABEL_HUG * measure.spacing))) + 1,) * 2, np.uint8)
            hug = cv2.dilate(ink.astype(np.uint8), kernel).astype(bool)
            if 2 * int((added & hug).sum()) >= int(added.sum()):
                hugged = plain[0][ink & cv2.dilate(added.astype(np.uint8), kernel).astype(bool)]
                if int(added.sum()) > int(ink.sum()) or np.median(coloured[0][added]) >= np.median(hugged) - _LABEL_PALER:
                    found = coloured
        if found is not None:
            setattr(measure, name, found[0])
            setattr(measure, name + "_valid", found[1])


# Minimum darkness (on `darkness` scale) for colored measure-number pixels; lighter colors are background.
_LABEL_TINT = 80
# Max distance (in staff spaces) from colored number fill to its dark outline.
_LABEL_HUG = 0.2
# How much paler than the ink around them refilled pits may be (color fringes and colored patches beside black text are paler still).
_LABEL_PALER = 40


def _washed_label(darkness: np.ndarray, tinted: np.ndarray | None, system: System) -> np.ndarray:
    """Restore luminance darkness over broad colored background patches (>= 1 Sp square) in the label band:
    semi-transparent bands over colorful video footage or full-measure highlights tint gray measure numbers as well.
    Thin colored strokes are left untouched for `_label_ink`. Populates only `_label_patch` rows; returns `darkness` unchanged if no broad patches exist."""
    if tinted is None or not tinted.any():
        return darkness
    label = _label_rows(system)
    side = max(3, int(round(system.spacing)))
    # Digit strokes have lower chroma and leave thin cracks in solid colored backgrounds: close first before measuring patch size, then include ragged edges.
    colour = cv2.morphologyEx((tinted[label] > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    whole = cv2.morphologyEx(colour, cv2.MORPH_OPEN, np.ones((side, side), np.uint8))
    washed = (cv2.dilate(whole, np.ones((side, side), np.uint8)) > 0) & (colour > 0)
    if not washed.any():
        return darkness
    ink = np.zeros(darkness.shape, np.uint8)
    ink[label] = np.where(washed, np.maximum(darkness[label], tinted[label]), darkness[label])
    return ink


def _label_rows(system: System) -> slice:
    """Row slice covering the measure-number zone (padded by ±1 row to account for full-frame rounding in `_label_patch`)."""
    return slice(max(0, int(system.top - LABEL_ABOVE * system.spacing) - 1), max(0, int(system.top - LABEL_BELOW * system.spacing) + 2))


def _label_ink(darkness: np.ndarray, tinted: np.ndarray | None, system: System) -> np.ndarray:
    """Build a darkness map for reading colored measure numbers: restore dark colored pixels (excluding pale background bleed)
    while keeping full-height vertical colored cursor columns zeroed out. `_pick_labels` decides per patch whether to use this.
    Populates only `_label_patch` rows (zeros elsewhere)."""
    if tinted is None or not tinted.any():
        return darkness
    rows = (tinted[int(system.top) : int(np.ceil(system.bottom)) + 1] > 0).mean(axis=0)
    cursor = cv2.dilate((rows >= 0.5).astype(np.uint8)[None, :], np.ones((1, 5), np.uint8))[0].astype(bool)
    label = _label_rows(system)
    keep = tinted[label] > _LABEL_TINT
    keep[:, cursor] = False
    if not keep.any():
        return darkness
    ink = np.zeros(darkness.shape, np.uint8)
    ink[label] = np.where(keep, tinted[label], darkness[label])
    return ink


def _clef_edge(system: System, darkness: np.ndarray) -> list[int]:
    """When staff lines reach the left frame edge and a clef sits right against it (system-start barline cropped off-screen),
    treat the left edge as a virtual barline and return `[col]`, else `[]`. In horizontal scrolling scores only measure 1
    prints a clef. Because clipped beamed notes or decorative borders can mimic a clef, also verify stacked "TAB" letters
    (narrow and tall) when a TAB staff is present. Falls back to `_key_edge` if the clef itself was cropped off."""
    from video2score.header import _clef_end, _height, _segments

    if system.left > 3 or not system.bars or len(system.staves) not in (1, 2):
        return []
    left = max(system.left, _MARGIN)
    if system.bars[0] - left < 4.0 * system.spacing:
        return []
    image = 255 - darkness
    staff, *tab = system.staves
    if _clef_end(image, list(staff.lines), staff.spacing, left, system.bars[0]) is None:
        return _key_edge(image, staff, left, system.bars[0])
    if tab:
        sp = tab[0].spacing
        top, bottom = int(max(0, tab[0].lines[0] - 0.5 * sp)), int(tab[0].lines[-1] + 0.5 * sp)
        ink = (image[top:bottom, left : left + int(4 * sp)] < 128).astype(np.uint8)
        ink = cv2.subtract(ink, cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(5, int(round(1.5 * sp)))), np.uint8)))
        segments = _segments(ink.sum(axis=0) > 0, max(1, int(round(0.3 * sp))))
        a, b = segments[0] if segments else (0, 0)
        if not segments or a > 1.5 * sp or b - a > 1.3 * sp or _height(ink[:, a:b]) < 2.0 * sp:
            return _key_edge(image, staff, left, system.bars[0])
    return [left]


def _key_edge(image: np.ndarray, staff: Staff, left: int, right: int) -> list[int]:
    """Handle a clef cropped off-screen leaving a key signature plus time signature directly at the left edge (require both,
    as mid-system simultaneous key+meter changes are rare): anchor 0.5 Sp left of the first accidental so measure width stays
    stable while scrolling. Leave header-only segments (< 1.5 Sp after the time signature, e.g. before a repeat barline) to the prefix."""
    from video2score.header import key_signature
    from video2score.tabrhythm import time_signature

    spacing, lines = staff.spacing, list(staff.lines)
    ink = (image <= 145).astype(np.uint8)
    rows = ink[max(0, int(lines[0] - spacing)) : int(lines[-1] + spacing) + 1, left:right]
    symbols = cv2.subtract(rows, cv2.morphologyEx(rows, cv2.MORPH_OPEN, np.ones((1, max(5, int(round(1.5 * spacing)))), np.uint8)))
    tall = np.flatnonzero(symbols.sum(axis=0) >= spacing)
    if not tall.size:
        return []
    if tall[0] == 0:
        return []  # Possibly cut by the frame edge
    edge = max(left, left + int(tall[0]) - int(round(0.5 * spacing)))
    key = next((found for bass in (True, False) if (found := key_signature(image, lines, spacing, edge, right, bass)) is not None), None)
    if key is None or key[0] == 0:
        return []
    meter, span = time_signature(ink, staff, (key[1], right), reach=6.0, tall=1.0)
    return [edge] if meter is not None and right - span[1] >= 1.5 * spacing else []


def _above_patch(
    darkness: np.ndarray,
    box: tuple[int, int, int, int],
    origin: tuple[int, int],
    upper: float,
    columns: tuple[int, int],
    width: int,
    spacing: float,
    rgb: np.ndarray | None = None,
) -> np.ndarray | None:
    """Crop a strip spanning `ABOVE_EXTRA` Sp above to `ABOVE_OVERLAP` Sp below the measure top (`origin[1]`), without entering the previous system.
    Because the score box only pads ~7 Sp above the staff and can slice through high tempo digits, extend upward into white rows
    of full-frame `rgb` when unscaled (`rgb` is None when upscaled). Return None if no rows exist above `origin[1]`."""
    dx, dy = box[0], box[1]
    ox, oy = origin
    extra = int(round(ABOVE_EXTRA * spacing))
    bottom = min(oy + int(round(ABOVE_OVERLAP * spacing)), box[3])
    lo = max(oy - extra, int(np.ceil(upper)), dy)
    cx0, cx1 = columns
    white = lo
    if rgb is not None and lo == dy:
        while white > max(0, oy - extra) and np.median(rgb[white - 1]) >= 190:
            white -= 1
    if white >= oy:
        return None
    lo = min(lo, bottom)  # Score-box top sits below this strip's bottom: entire strip lies above the box
    patch = np.zeros((bottom - (oy - extra), width), np.uint8)
    patch[lo - (oy - extra) :, cx0 - ox : cx1 - ox] = darkness[lo - dy : bottom - dy, cx0 - dx : cx1 - dx]
    if white < lo:
        # Include a few lower rows when computing darkness so local paper estimation has enough area.
        outside = darkness_map(np.ascontiguousarray(rgb[white:bottom, cx0:cx1]))
        patch[white - (oy - extra) : lo - (oy - extra), cx0 - ox : cx1 - ox] = outside[: lo - white]
    return patch


def _prefix_patch(
    darkness: np.ndarray,
    box: tuple[int, int, int, int],
    origin: tuple[int, int],
    rows: tuple[int, int],
    height: int,
    spacing: float,
    head_left: int | None = None,
    reach: float = PREFIX_WIDTH,
) -> np.ndarray:
    """Crop the prefix strip immediately left of the system-start measure (`reach` Sp wide, row-aligned with `darkness`, clamped to `box`).
    When `head_left` is given (left barline of a header-only segment), extend `reach` Sp left of `head_left`."""
    dx, dy = box[0], box[1]
    ox, oy = origin
    lo, hi = rows
    width = int(round(reach * spacing)) + (ox - head_left if head_left is not None else 0)
    patch = np.zeros((height, width), np.uint8)
    x0, x1 = max(ox - width, dx), ox
    if x1 > x0:
        patch[lo - oy : hi - oy, width - (x1 - x0) :] = darkness[lo - dy : hi - dy, x0 - dx : x1 - dx]
    return patch


# Thresholds for detecting non-uniform semi-transparent backgrounds: `_UNEVEN` triggers local ground adjustment in `darkness_map`; `_DEEP` indicates false ink in `_veiled_ground`.
_UNEVEN = 24
_DEEP = 64
# Minimum luminance for true background (darker regions are dense ink clusters like multirest bars or stacked beams; compressed ink sits around 20-80).
_GROUND = 95


def _veiled_ground(gray: np.ndarray, paper: np.ndarray, spacing: float) -> np.ndarray | None:
    """Estimate local background behind a semi-transparent band when bright background strokes/highlights inflate `paper`,
    making normal paper look like gray ink. Removes bright lines < 5 px wide then morphologically closes over dark ink
    (3 Sp window covers stacked beams + staff lines + noteheads) while preserving luminance step edges.
    Only activates if >= 20% of the frame is deeply darker than `paper`; otherwise returns None so faint shadows are left
    to multi-frame voting without thinning delicate strokes (sharp verticals, notehead edges)."""
    # Fast path: skip if even ink + background combined don't have >= 20% dark pixels (true for all white-paper scores).
    if (cv2.subtract(paper, gray) > _DEEP).mean() < 0.2:
        return None
    ground = _closed_ground(gray, spacing)
    deep = (cv2.subtract(paper, ground) > _DEEP) & (ground >= _GROUND)
    return ground if deep.mean() >= 0.2 else None


# Frames checked for a veiled ground before sampling the whole video, and brightness (gray levels) and share of pixels that prove the picture behind the band moves.
_PROBES = 3
_STIRRED = 20
_STIRRED_SHARE = 0.01


def still_paper(seen: list[tuple[np.ndarray, tuple[int, int, int, int]]], spacing: float) -> np.ndarray | None:
    """Per-pixel paper level behind a semi-transparent band laid over a picture that never changes, from `(gray, score_box)` frames
    spread over the video, or None if the picture moves. Bright hairlines of the picture crossing stems, rests, and staff lines cannot be
    told from paper gaps within one frame, but notes change page by page while the picture stays: take the upper quartile over time.
    Ink drawn in the same place all along (staff lines, clef) is still there, so close over it like `_veiled_ground`; ink only darkens,
    so a still picture never gets much brighter than its median."""
    if len(seen) < 8:
        return None
    ordered = np.sort(np.stack([gray for gray, _box in seen]), axis=0)
    bright = ordered[len(ordered) // 2].astype(np.int16) + _STIRRED
    stirred = [(gray[y0:y1, x0:x1] > bright[y0:y1, x0:x1]).mean() for gray, (x0, y0, x1, y1) in seen]
    if np.mean(np.array(stirred) > _STIRRED_SHARE) > 0.2:
        return None
    level = ordered[(3 * len(ordered)) // 4]
    return np.maximum(level, _closed_ground(level, spacing))


def _closed_ground(gray: np.ndarray, spacing: float) -> np.ndarray:
    """Remove bright lines < 5 px wide, then close over dark ink within 3 staff spaces."""
    side = 2 * int(round(1.5 * spacing)) + 1
    closing = np.ones((side, side), np.uint8)
    return cv2.erode(cv2.dilate(cv2.morphologyEx(gray, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), closing), closing)


def darkness_map(
    rgb: np.ndarray,
    with_tinted: bool = False,
    gray: np.ndarray | None = None,
    color: np.ndarray | None = None,
    veiled: float = 0.0,
    level: np.ndarray | None = None,
):
    """Map each pixel to ink darkness: 0 = paper, 255 = staff-line black. Colored pixels (cursors, highlights) map to 0.

    Stretched between local paper brightness and nominal ink black; darker background artwork behind a band falls in the
    midrange and is later removed by multi-frame voting and thresholding.

    When `with_tinted=True`, also return the luminance darkness of colored pixels (0 elsewhere) so active notes that turn
    colored during playback aren't lost if colored on every frame.
    `gray`, `color`: optional precomputed grayscale and chroma maps.
    `veiled`: staff spacing (px) to enable semi-transparent background correction (`0` disables).
    `level`: known paper level (`still_paper`), used as is.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if gray is None else gray
    # Paper level: local bright envelope; ink level: fixed near black (video-compressed lines sit around 20-70).
    # Run dilation on uint8 (equivalent to float) and reuse arrays in-place to avoid costly full-frame allocations.
    paper = cv2.dilate(gray, np.ones((31, 31), np.uint8)) if level is None else level.astype(np.float32)
    ground = _veiled_ground(gray, paper, veiled) if veiled and level is None else None
    if level is None and ground is None:
        paper = cv2.blur(paper.astype(np.float32), (61, 61))
    elif level is None:
        uneven = (cv2.subtract(paper, ground) > _UNEVEN) & (ground >= _GROUND)
        paper = cv2.blur(np.where(uneven, ground, paper).astype(np.float32), (61, 61))
        np.minimum(paper, ground, out=paper, where=uneven)
    ink_level = 40.0
    value = np.subtract(paper, gray, dtype=np.float32)
    paper -= ink_level
    np.maximum(paper, 40.0, out=paper)
    cv2.divide(value, paper, dst=value)
    value *= 255.0
    value = np.clip(value, 0.0, 255.0, out=value).astype(np.uint8)
    colored = (chroma(rgb) if color is None else color) > 70
    # Store at least 1 for colored pixels to distinguish colored paper (highlight fill) from uncolored pixels (0) during synthesis.
    tinted = np.where(colored, np.maximum(value, 1), 0).astype(np.uint8)
    value[colored] = 0
    return (value, tinted) if with_tinted else value


def _signature(patch: np.ndarray, measure: Measure) -> tuple[np.ndarray, tuple[int, int]]:
    """Build a downscaled boolean ink thumbnail of the measure interior (with staff lines and barlines stripped) for cross-frame matching.

    Always covers 3 Sp above to 3 Sp below the staves; rows clipped by the frame edge fall outside the returned valid row span and are skipped when comparing.
    """
    spacing = measure.spacing
    top = int(round(PAD_ABOVE * spacing))
    lo = int(round(top - 3.0 * spacing))
    bottom = top + max(measure.lines, default=0)
    hi = int(round(bottom + 3.0 * spacing))
    ink = patch[lo:hi] >= 150
    band = max(1, int(round(spacing * 0.12)))
    for line in measure.lines:
        row = int(round(top + line)) - lo
        ink[max(0, row - band) : row + band + 1] = False
    edge = _MARGIN + max(3, int(round(spacing * 0.3)))
    ink = ink[:, edge : ink.shape[1] - edge]
    if ink.size == 0:
        return np.zeros((1, 1), bool), (0, 0)
    scale = _SIGNATURE_SPACING / spacing
    size = (max(1, int(round(ink.shape[1] * scale))), max(1, int(round(ink.shape[0] * scale))))
    small = cv2.resize(ink.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.2
    first = int(np.ceil(max(0, measure.valid[0] - lo) * scale))
    last = int(np.floor(max(0, min(hi, measure.valid[1]) - lo) * scale))
    return small, (min(first, small.shape[0]), min(last, small.shape[0]))


def _label_patch(
    darkness: np.ndarray,
    measure: Measure,
    box: tuple[int, int, int, int],
    span: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Crop the measure-number region above the left barline (or custom full-frame horizontal `span`).

    Returns `(patch, valid_mask)`, or None if clipped too heavily by the score box.
    """
    spacing = measure.spacing
    x0 = int(round(measure.left - LABEL_LEFT * spacing)) if span is None else span[0]
    x1 = int(round(measure.left + LABEL_RIGHT * spacing)) if span is None else span[1]
    y0 = int(round(measure.top - LABEL_ABOVE * spacing))
    y1 = int(round(measure.top - LABEL_BELOW * spacing))
    bx0, by0, bx1, by1 = box
    if y1 > by1:
        return None
    # Zero-pad areas outside `box` and track them in `label_valid` so patch sizes stay uniform for pixel-wise comparison.
    cy0, cx0, cx1 = max(y0, by0), max(x0, bx0), min(x1, bx1)
    if y1 - cy0 < 1.6 * spacing or cx1 - cx0 < 1.5 * spacing:
        return None
    label = np.zeros((y1 - y0, x1 - x0), np.uint8)
    label[cy0 - y0 :, cx0 - x0 : cx1 - x0] = darkness[cy0 - by0 : y1 - by0, cx0 - bx0 : cx1 - bx0]
    valid = np.zeros(label.shape, bool)
    valid[cy0 - y0 :, cx0 - x0 : cx1 - x0] = True
    return label, valid


def _lines_start_at(darkness: np.ndarray, measure: Measure, box: tuple[int, int, int, int]) -> bool:
    """Return True if staff lines begin at this measure's left barline (system start), i.e., staff rows 0.5-2 Sp to the left
    are mostly ink-free. In horizontal scrolling scores, lines continue left of the leftmost visible measure (not a system start)."""
    dx, dy, _box_right, _box_bottom = box
    spacing = measure.spacing
    x0 = int(round(measure.left - 2.0 * spacing)) - dx
    x1 = int(round(measure.left - 0.5 * spacing)) - dx
    if x1 <= 0:
        return True
    x0 = max(0, x0)
    rows = [int(round(measure.top + line)) - dy for line in measure.lines]
    rows = [row for row in rows if 0 <= row < darkness.shape[0]]
    # Nothing to look at (staff rows or barline outside the crop): not evidence of a system start.
    if not rows or x0 >= min(x1, darkness.shape[1]):
        return False
    covered = np.mean([(darkness[max(0, row - 1) : row + 2, x0:x1] >= 128).any(axis=0) for row in rows], axis=0)
    # A solid vertical system bracket spanning standard staff + TAB is not staff lines.
    bracket = (darkness[min(rows) : max(rows) + 1, x0:x1] >= 128).mean(axis=0) >= 0.95
    return bool(np.where(bracket, 0.0, covered).mean() < 0.3)


def _header_end(patch: np.ndarray, measure: Measure) -> int | None:
    """Return the full-frame right x-coordinate of the clef/key/time-signature header in a system's first measure, or None if no clef.

    Mirrors `header._header_end` column segmentation: first tall (> 2 Sp) segment hugging the left barline is the clef;
    adjacent narrow segments are key-signature accidentals; stop after including a tall bold time signature.
    """
    from video2score.header import _bold, _height, _segments

    spacing = measure.spacing
    ox, _oy = measure.origin
    symbols = _staff_symbols(patch, measure)
    if symbols is None:
        return None
    start = measure.left - ox + max(2, int(round(0.25 * spacing)))
    stop = _right_bar(symbols, measure)
    if stop - start < 4:
        return None
    segments = _segments(symbols[:, start:stop].sum(axis=0) > 0, max(1, int(round(0.3 * spacing))))
    if not segments:
        return None
    heights = [_height(symbols[:, start + a : start + b]) for a, b in segments]
    if segments[0][0] > 1.5 * spacing or heights[0] < 2.0 * spacing:
        return None
    end = segments[0][1]
    for (a, b), height in zip(segments[1:], heights[1:]):
        # Tightly spaced key + time signatures can merge into one segment (e.g., 6 sharps + meter ~10 Sp wide).
        if a - end > 1.5 * spacing or b - a > 12.0 * spacing:
            break
        end = b
        if _bold(symbols[:, start + a : start + b], spacing) > 0.3 and height >= 3.3 * spacing:
            break
    return ox + start + end


def _staff_symbols(patch: np.ndarray, measure: Measure, group: int = 0) -> np.ndarray | None:
    """Extract non-staff-line ink within ±1 Sp of staff `group` (patch column coordinates), or None if absent."""
    spacing = measure.spacing
    _ox, oy = measure.origin
    counts = [int(item[0]) for item in measure.layout] if measure.layout else [5]
    if group >= len(counts):
        return None
    first = sum(counts[:group])
    ys = [measure.top + line - oy for line in measure.lines[first : first + counts[group]]]
    if not ys:
        return None
    y0 = max(0, int(ys[0] - 1.0 * spacing))
    y1 = min(patch.shape[0], int(ys[-1] + 1.0 * spacing) + 1)
    if y1 - y0 < 3:
        return None
    ink = (patch[y0:y1] >= 128).astype(np.uint8)
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(5, int(round(1.5 * spacing)))), np.uint8))
    symbols = cv2.subtract(ink, lines)
    # Uneven staff lines can fragment into 1-2 px horizontal remnants that survive opening and falsely bridge adjacent symbols.
    solid = cv2.morphologyEx(symbols, cv2.MORPH_OPEN, np.ones((3, 1), np.uint8))
    for y in ys:
        rows = slice(max(0, int(round(y)) - y0 - 1), int(round(y)) - y0 + 2)
        symbols[rows] = solid[rows]
    return symbols


def _right_bar(symbols: np.ndarray, measure: Measure) -> int:
    """Left edge (column in `symbols`, see `_staff_symbols`) of the right barline. Repeat barlines merge thick + thin lines
    so `measure.right` sits between them; trimming the thick line's left edge (~1 Sp left) keeps it from looking like a bold meter."""
    spacing, lines = measure.spacing, measure.lines[: int(measure.layout[0][0]) if measure.layout else 5]
    stop = measure.right - measure.origin[0]
    first = max(0, stop - int(round(1.2 * spacing)))
    whole = np.flatnonzero(symbols[:, first:stop].sum(axis=0) >= 0.7 * (lines[-1] - lines[0]))
    return first + int(whole[0]) - max(2, int(round(0.1 * spacing))) if whole.size else stop


def _header_only(patch: np.ndarray, measure: Measure, end: int) -> bool:
    """Return True if no notes exist between header right edge `end` (full-frame x) and the right barline—meaning this
    segment holds only clef/key/time signature before a repeat barline.

    Since `_header_end` can stop early on a dense stack of sharps, allow one remaining tall bold time-signature segment
    (falling back to `_reads_meter` for thin/hollow '4' glyphs), no other staff symbols, and no TAB ink.
    """
    from video2score.header import _bold, _height, _segments

    spacing = measure.spacing
    ox, _oy = measure.origin
    x0 = end - ox + int(round(0.3 * spacing))
    staff = _staff_symbols(patch, measure)
    if staff is None:
        return False
    # Thick repeat barlines are wider than single barlines, with anti-aliased fringes reaching further left.
    x1 = min(measure.right - ox - int(round(0.7 * spacing)), _right_bar(staff, measure))
    if x1 <= x0:
        return False
    segments = _segments(staff[:, x0:x1].sum(axis=0) > 0, max(1, int(round(0.3 * spacing))))
    for a, b in segments:
        piece = staff[:, x0 + a : x0 + b]
        if len(segments) > 1 or b - a > 2.5 * spacing or _height(piece) < 3.3 * spacing:
            return False
        if _bold(piece, spacing) < 0.5 and not _reads_meter(patch, measure, (x0, x1)):
            return False
    # A header-only segment ends right at the barline; a large gap means a real measure (e.g., tie + faint note merged into sharps).
    if x1 - x0 - (segments[0][1] if segments else 0) > 4 * spacing:
        return False
    tab = _staff_symbols(patch, measure, 1)
    return tab is None or not tab[:, x0:x1].any()


def _reads_meter(patch: np.ndarray, measure: Measure, span: tuple[int, int]) -> bool:
    """Return True if a valid time signature is readable in columns `span` of the first staff in `patch`."""
    from video2score.tabrhythm import time_signature

    count = int(measure.layout[0][0]) if measure.layout else 5
    lines = tuple(measure.top + line - measure.origin[1] for line in measure.lines[:count])
    staff = Staff(lines, measure.spacing, *span)
    return time_signature((patch >= 110).astype(np.uint8), staff, span, reach=(span[1] - span[0]) / measure.spacing, tall=1.0)[0] is not None


def _head(measure: Measure) -> np.ndarray | None:
    """Extract thin strokes of the measure-number label.

    Many scores repeat identical measures in a row, differing only in measure number; comparing this region separates them.
    Uses morphological top-hat to pull out thin light-gray digits while ignoring broad background shading.
    """
    if measure.label is None:
        return None
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    strokes = cv2.subtract(measure.label, cv2.morphologyEx(measure.label, cv2.MORPH_OPEN, kernel))
    return (strokes >= 60) & measure.label_valid


def labels_agree(left: Measure, right: Measure) -> bool:
    """Return True if the measure-number regions have no clear stroke conflict (used as a tiebreaker since artwork lines can intrude)."""
    return not _heads_differ(left, right)


def _heads_differ(left: Measure, right: Measure) -> bool:
    """Return True if both measure-number regions contain text whose strokes clearly disagree; inconclusive if either is blank/cropped."""
    found = _heads_distance(left, right)
    # Numbers like 22 and 26 share half their strokes, whereas the same number across frames overlaps nearly 100%.
    return found is not None and found[2] >= 8 and found[0] > 0.08


def labels_strain(left: Measure, right: Measure) -> bool:
    """Return True if the strokes differ more than redrawing the same number explains (large digits such as 81 and 85 share nearly all of theirs).
    Artwork can do as much to one label, so this only counts when every measure on a screen shows it."""
    found = _heads_distance(left, right)
    return found is not None and found[2] >= 8 and found[0] > 0.04


def _shifted(mask: np.ndarray, shift: int) -> np.ndarray:
    """Shift a boolean mask horizontally by `shift` columns (positive = right, negative = left), zero-filling exposed edges."""
    moved = np.zeros_like(mask)
    if shift > 0:
        moved[:, shift:] = mask[:, :-shift]
    elif shift < 0:
        moved[:, :shift] = mask[:, -shift:]
    else:
        moved[:] = mask
    return moved


def _heads_distance(
    left: Measure,
    right: Measure,
    reach: int | None = None,
) -> tuple[float, int, int] | None:
    """Return `(mismatch_ratio, total_stroke_pixels, mismatched_pixels)` at the best horizontal shift, or None if incomparable."""
    a, b = left.head, right.head
    if a is None or b is None or left.head_valid is None or right.head_valid is None:
        return None
    # Sub-pixel spacing differences can shift patch dimensions by 1 px; crop to common size.
    height = min(a.shape[0], b.shape[0])
    width = min(a.shape[1], b.shape[1])
    valid_a = left.head_valid[:height, :width]
    valid_b = right.head_valid[:height, :width]
    a = a[:height, :width]
    b = b[:height, :width]
    # Barlines can jitter by a few pixels (animations, double barlines); try small horizontal shifts.
    if reach is None:
        reach = max(2, int(round(left.spacing * 0.5)))
    # Restrict to the bounding box of ink (+ shift reach + 1 px dilation margin) to speed up shift search.
    rows = np.flatnonzero((a | b).any(axis=1))
    columns = np.flatnonzero((a | b).any(axis=0))
    if rows.size and columns.size:
        r0, r1 = max(0, int(rows[0]) - 1), int(rows[-1]) + 2
        c0, c1 = max(0, int(columns[0]) - reach - 1), int(columns[-1]) + reach + 2
        a, b = a[r0:r1, c0:c1], b[r0:r1, c0:c1]
        valid_a, valid_b = valid_a[r0:r1, c0:c1], valid_b[r0:r1, c0:c1]
    kernel = np.ones((3, 3), np.uint8)
    best: tuple[float, int, int] | None = None
    # Fast path when both patches are fully valid and ink clears the edges by > `reach`: dilate each once before shifting.
    ink = np.flatnonzero((a | b).any(axis=0))
    if ink.size and ink[0] > reach and ink[-1] < a.shape[1] - reach - 1 and valid_a.all() and valid_b.all():
        one_count, two_count = int(np.count_nonzero(a)), int(np.count_nonzero(b))
        if one_count < 15 or two_count < 15:
            return None
        total = one_count + two_count
        grown_b = cv2.dilate(b.astype(np.uint8), kernel) > 0
        outside_a = ~(cv2.dilate(a.astype(np.uint8), kernel) > 0)
        for shift in range(-reach, reach + 1):
            missing = int(np.count_nonzero(a & ~_shifted(grown_b, shift))) + int(np.count_nonzero(_shifted(b, shift) & outside_a))
            found = (missing / total, total, missing)
            if best is None or found < best:
                best = found
        return best
    for shift in range(-reach, reach + 1):
        moved_b = _shifted(b, shift)
        common = valid_a & _shifted(valid_b, shift)
        one = a & common
        two = moved_b & common
        one_count, two_count = int(one.sum()), int(two.sum())
        total = one_count + two_count
        if one_count < 15 or two_count < 15:
            return None
        # Digits are only ~10 px tall, so allow only 1 px dilation (wider dilation lets '5' and '6' cover each other).
        grown_one = cv2.dilate(one.astype(np.uint8), kernel) > 0
        grown_two = cv2.dilate(two.astype(np.uint8), kernel) > 0
        missing = int((one & ~grown_two).sum()) + int((two & ~grown_one).sum())
        found = (missing / total, total, missing)
        if best is None or found < best:
            best = found
    return best


def same_layout(left: tuple, right: tuple) -> bool:
    """Return True if two system layouts share identical staff counts and kinds with relative vertical offsets within 0.3 Sp.
    Offsets are rounded to 0.1 Sp, so values near a midpoint can oscillate across frames (e.g., TAB 10.8 vs 10.9),
    which would reject an entire screen as ghosts if exact equality were required."""
    return len(left) == len(right) and all(
        a[0] == b[0] and a[2:] == b[2:] and abs(a[1] - b[1]) < 0.3 for a, b in zip(left, right)
    )


def same_measure(left: Measure, right: Measure, cache: dict | None = None) -> bool:
    """Return True if two observations depict the same measure: matching layout, similar width/spacing, and matching ink signature.

    Identical consecutive measures must be further separated with `labels_agree`. See `_distance` for `cache`.
    """
    if not same_layout(left.layout, right.layout):
        return False
    if abs(left.width - right.width) > max(6.0, 0.05 * max(left.width, right.width)):
        return False
    if abs(left.spacing - right.spacing) > max(0.8, 0.06 * left.spacing):
        return False
    distance = _distance(left, right, cache)
    return distance is not None and distance <= 0.16


def loosely_same(left: Measure, right: Measure, cache: dict | None = None) -> bool:
    """Looser visual match used when spatial position already aligns."""
    if not same_layout(left.layout, right.layout):
        return False
    if abs(left.spacing - right.spacing) > max(0.8, 0.06 * left.spacing):
        return False
    distance = _distance(left, right, cache)
    return distance is not None and distance <= 0.40


def _distance(left: Measure, right: Measure, cache: dict | None) -> float | None:
    """Compute `signature_distance(*_common_rows(left, right))`, or None if incomparable.

    When comparing every measure in one frame against every measure in another, passing a batch-local `cache` dict
    dilates each measure's row slice only once with identical results."""
    if cache is None or left.signature.shape != right.signature.shape:
        a, b = _common_rows(left, right)
        return None if a is None or b is None else signature_distance(a, b)
    span = _row_span(left, right)
    if span is None:
        return None
    rows_a, outside_a, count_a = _grown_rows(left, span, cache)
    rows_b, outside_b, count_b = _grown_rows(right, span, cache)
    total = count_a + count_b
    if total < 12:
        return 0.0
    return (np.count_nonzero(rows_a & outside_b) + np.count_nonzero(rows_b & outside_a)) / total


def _grown_rows(measure: Measure, span: tuple[int, int], cache: dict) -> tuple[np.ndarray, np.ndarray, int]:
    """Return `(rows, inverted_1px_dilation, ink_count)` for `measure.signature[span[0]:span[1]]`, cached by `(id, span)`."""
    key = (id(measure), span)
    found = cache.get(key)
    if found is None:
        rows = measure.signature[span[0] : span[1]]
        outside = ~(cv2.dilate(rows.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) if rows.size else rows
        found = cache[key] = (rows, outside, int(np.count_nonzero(rows)))
    return found


def _common_rows(left: Measure, right: Measure) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return the signature rows visible in both observations, provided they cover at least the staff lines."""
    a, b = left.signature, right.signature
    if a.shape != b.shape:
        b = cv2.resize(b.astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    span = _row_span(left, right)
    if span is None:
        return None, None
    return a[span[0] : span[1]], b[span[0] : span[1]]


def _row_span(left: Measure, right: Measure) -> tuple[int, int] | None:
    """Common valid row interval `[first, last)` for `_common_rows`, or None if staff lines aren't adequately covered."""
    height = left.signature.shape[0]
    first = max(left.sig_rows[0], right.sig_rows[0])
    last = min(left.sig_rows[1], right.sig_rows[1], height)
    needed = int(round(_SIGNATURE_SPACING * 3.0))
    # Systems running off the bottom of the frame may expose only the upper standard staff: compare once visible through the 4th line.
    clipped = any(getattr(item, "cut", False) and item.valid[1] < PAD_ABOVE * item.spacing + item.lines[-1] for item in (left, right))
    if first > needed or last < (2 * needed if clipped else height - needed):
        return None
    return first, last


def signature_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of ink pixels in two thumbnails not covered by a 1 px dilation of the other (tolerating 1 px jitter)."""
    if a.shape != b.shape:
        b = cv2.resize(b.astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    total = int(a.sum()) + int(b.sum())
    if total < 12:
        # Both measures are nearly empty (whole-measure rests); an empty vs. populated pair won't have `total < 12`.
        return 0.0
    kernel = np.ones((3, 3), np.uint8)
    grown_a = cv2.dilate(a.astype(np.uint8), kernel) > 0
    grown_b = cv2.dilate(b.astype(np.uint8), kernel) > 0
    missing = int((a & ~grown_b).sum()) + int((b & ~grown_a).sum())
    return missing / total

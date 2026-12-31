"""Before frame-by-frame measure extraction, uniformly sample frames across the video to determine the score layout and processing mode.

Two score layouts:
- Scrolling band (`band`): a single score system spanning the frame, scrolling horizontally or stepping bar by bar. Used by most dynamic-score videos.
- Page view (`page`): screen recording of notation software in page view, showing multiple systems on a white sheet that scrolls vertically or flips pages.
  Detected by the white page bounding the staves with software UI on the left/right (not spanning the full frame) — not by system count per frame, since band crops can occasionally catch 2–3 systems.
  When the page fills the full frame width (only the page is visible in the notation-software window), fall back to inspecting systems: if over half of sampled frames contain 2+ structurally identical full systems that shift vertically between frames, treat it as page view.

Also decides whether to upscale: when the score is small, digits, slide lines, and ties crowd into 2–3 pixels and staff-space-based thresholds lose accuracy, so upscaling to ~_TARGET px staff space before measure detection often reads much better.
However, some small scores actually read worse when upscaled (already crisp originals just blur). Staff space alone cannot tell them apart, so we empirically test a few frames at native and upscaled resolution by reading TAB frets and measure numbers, upscaling only when confident readings increase substantially.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from video2score.frames import Frame, inverted, page_box, score_box
from video2score.measures import MeasureFinder
from video2score.ocr import read_measure
from video2score.staff import find_systems
from video2score.tab import read_frets, tab_staff

# Number of frames to sample for layout type and staff spacing.
_SAMPLES = 24
# Number of sampled frames used to trial upscaling.
_TRIALS = 8
# Target staff spacing for upscaling. 1080p band videos typically have ~15 px spacing, which downstream thresholds are tuned for.
_TARGET = 15.0
# Skip upscaling trials if the scale factor is below this (score is already large enough).
_MIN_SCALE = 1.05
# Require at least this multiplier in confident readings (frets + measure numbers) to upscale, since upscaling multiplies pixel workload.
_GAIN = 1.15
# Minimum confidence score for a reading to count.
_SURE = 0.8
# If neither resolution reaches this many confident readings, the font differs too much from generic templates to compare; upscale to the tuned spacing.
_FEW = 20
# Vertically scrolling page view: minimum number of structurally identical full systems per frame.
_PAGE_ROWS = 2
# A system must shift by more than this many staff spaces between consecutive sampled frames to count as scrolling (ignoring 1-2 px jitter), at least _SCROLLS times.
_SCROLL = 1.5
_SCROLLS = 2


@dataclass(frozen=True)
class Mode:
    layout: str = "band"
    # Native staff spacing in the video (pixels); 0 if no score was sampled.
    spacing: float = 0.0
    # Upscale factor applied after reading frames (1.0 = no scaling).
    scale: float = 1.0
    # Median number of systems per sampled frame.
    rows: float = 1.0
    # Trial scale factors and their confident reading counts, e.g. ((1.0, 66), (1.94, 138)); empty if skipped.
    trials: tuple[tuple[float, int], ...] = ()

    def describe(self) -> str:
        kind = "整页视图" if self.layout == "page" else "谱带"
        text = f"{kind}，线距 {self.spacing:.1f} 像素"
        if len(self.trials) == 2:
            (_one, plain), (larger, enlarged) = self.trials
            verdict = f"放大 {self.scale:.2f} 倍识别" if self.scale > 1 else "按原尺寸识别"
            return text + f"；试读有把握的：原尺寸 {plain} 个，放大 {larger:.2f} 倍 {enlarged} 个，{verdict}"
        return text

    def to_json(self) -> dict:
        def tidy(value):
            if isinstance(value, float):
                return round(value, 3)
            if isinstance(value, (tuple, list)):
                return [tidy(item) for item in value]
            return value

        return {key: tidy(value) for key, value in asdict(self).items()}


def survey(
    video_path,
    *,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    ratios: tuple[float | None, float | None, float | None, float | None] = (None, None, None, None),
) -> Mode:
    """Uniformly sample _SAMPLES frames in [start_sec, end_sec]: use page view if over half show a white page; take median spacing across all systems.
    When staff spacing is smaller than _TARGET, run a reading trial on _TRIALS frames to decide whether to upscale."""
    capture = cv2.VideoCapture(str(video_path))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0) or 10.0
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        first = int(start_sec * fps)
        last = count if end_sec is None else min(count, int(end_sec * fps))
        rows: list[int] = []
        pages = 0
        spacings: list[float] = []
        seen: list[Frame] = []
        for k in range(_SAMPLES):
            index = first + int((last - first) * (k + 0.5) / _SAMPLES)
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, bgr = capture.read()
            if not ok:
                continue
            frame = Frame(index, index / fps, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            found, page = _systems(frame, ratios)
            if found:
                rows.append(len(found))
                pages += page
                spacings.extend(system.spacing for system in found)
                seen.append(frame)
    finally:
        capture.release()
    if not rows:
        return Mode()
    spacing = float(np.median(spacings))
    layout = "page" if pages * 2 > len(rows) else "band"
    if layout == "band" and not any(value is not None for value in ratios) and _scrolling_page(seen):
        layout = "page"
    scale = 1.0
    trials: tuple[tuple[float, int], ...] = ()
    larger = _TARGET / spacing
    if larger >= _MIN_SCALE:
        picked = [seen[int(len(seen) * (k + 0.5) / _TRIALS)] for k in range(min(_TRIALS, len(seen)))]
        plain = _confident(picked, ratios, 1.0, layout == "page")
        enlarged = _confident(picked, ratios, larger, layout == "page")
        trials = ((1.0, plain), (larger, enlarged))
        if enlarged > _GAIN * plain or max(plain, enlarged) < _FEW:
            scale = larger
    return Mode(layout=layout, spacing=spacing, scale=scale, rows=float(np.median(rows)), trials=trials)


def _systems(frame: Frame, ratios) -> tuple[list, bool]:
    """Return the systems in this frame and whether they sit on a page-view sheet. When manual crop `ratios` are given, use only that crop."""
    manual = any(value is not None for value in ratios)
    for candidate in (frame, inverted(frame)):
        page = None if manual else page_box(candidate.rgb)
        box = page or score_box(candidate.rgb, ratios)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        found = find_systems(np.ascontiguousarray(candidate.rgb[y0:y1, x0:x1]))
        if found:
            return found, page is not None
    return [], False


def _page_rows(frame: Frame) -> list:
    """Return top-to-bottom systems in the full frame with matching structure (staves and line counts) and similar spacing; much smaller spacings are UI artifacts."""
    for candidate in (frame, inverted(frame)):
        systems = find_systems(np.ascontiguousarray(candidate.rgb))
        if systems:
            break
    if not systems:
        return []
    biggest = max(system.spacing for system in systems)
    systems = [system for system in systems if system.spacing >= 0.8 * biggest]
    shape = Counter(tuple(staff.count for staff in system.staves) for system in systems).most_common(1)[0][0]
    return [system for system in systems if tuple(staff.count for staff in system.staves) == shape]


def _scrolling_page(frames: list[Frame]) -> bool:
    """Detect full-width vertically scrolling page view: over half the frames have at least _PAGE_ROWS structurally identical systems, shifting vertically at least _SCROLLS times.
    Horizontally scrolling bands have one system per frame (even 5-string bass pairs its 5-line staff and 5-line TAB into one system); multi-row bands stay stationary."""
    layouts = [_page_rows(frame) for frame in frames]
    multi = [rows for rows in layouts if len(rows) >= _PAGE_ROWS]
    if not frames or len(multi) * 2 <= len(frames):
        return False
    moves = sum(
        1
        for before, after in zip(multi, multi[1:])
        if len(before) != len(after) or any(abs(a.top - b.top) >= _SCROLL * min(a.spacing, b.spacing) for a, b in zip(before, after))
    )
    return moves >= _SCROLLS


def _confident(frames: list[Frame], ratios, scale: float, page: bool) -> int:
    """Segment measures at this scale factor and count confident TAB fret and measure-number readings using generic templates."""
    finder = MeasureFinder(ratios, scale, page)
    total = 0
    for frame in frames:
        found = finder(frame)
        if found is None:
            continue
        for measure in found.measures:
            ox, oy = measure.origin
            staff = tab_staff({"staff_top": measure.top - oy, "lines": list(measure.lines), "layout": measure.layout})
            # Skip fret reading if the bottom of the measure is clipped by the frame edge (darkness is too short).
            if staff is not None and staff.bottom + 0.8 * staff.spacing < measure.darkness.shape[0]:
                image = (255 - measure.darkness).astype(np.uint8)
                total += sum(note.score >= _SURE for note in read_frets(image, staff, bars=(measure.left - ox, measure.right - ox)))
            reading = read_measure(measure)
            total += reading is not None and reading.score >= _SURE
    return total

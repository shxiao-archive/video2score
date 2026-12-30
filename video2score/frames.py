"""Sample frames from a video at fixed intervals and locate the score region within each frame."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from video2score.staff import legacy_systems, level_steps


@dataclass(frozen=True)
class Frame:
    index: int
    seconds: float
    rgb: np.ndarray


def _grab(capture: cv2.VideoCapture, fps: float, expected: int) -> int | None:
    """Advance one frame and return its frame index, or None at EOF.

    Frame index is derived from the timestamp. For constant-frame-rate video this matches the sequential count (within 1 frame rounding, keep the count);
    for variable-frame-rate phone/screen recordings, dividing frame count by average FPS gives the wrong time. Formats without timestamps (always 0) fall back to the sequential count."""
    if not capture.grab():
        return None
    stamp = int(round(capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 * fps))
    return stamp if stamp > 0 and abs(stamp - expected) > 1 else expected


def iter_frames(
    video_path: Path,
    *,
    sample_every: float,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> Iterator[Frame]:
    """Yield frames at fixed intervals, only calling grab() without decoding skipped frames to cut decoding time in half."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0) or 10.0
    step = max(1, int(round(sample_every * fps)))
    start_frame = max(0, int(start_sec * fps))
    end_frame = None if end_sec is None else int(end_sec * fps)
    due = start_frame
    yielded = False
    try:
        index = _grab(capture, fps, 0)
        while index is not None and (end_frame is None or index < end_frame):
            if index >= due:
                ok, bgr = capture.retrieve()
                if not ok:
                    break
                yielded = True
                yield Frame(index, index / fps, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                due = index + step - (index - start_frame) % step
            index = _grab(capture, fps, index + 1)
    finally:
        capture.release()
    if not yielded:
        raise RuntimeError("没有读到视频帧。")


def frames_between(video_path: Path, first: int, stop: int) -> Iterator[Frame]:
    """Yield every frame from `first` to `stop - 1` (seeking to `first` instead of grabbing from frame 0)."""
    capture = cv2.VideoCapture(str(video_path))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0) or 10.0
    try:
        # OpenCV seeks to a keyframe and counts frames forward, which can overshoot on VFR video; back up further if we overshoot.
        target = first
        for _ in range(6):
            capture.set(cv2.CAP_PROP_POS_FRAMES, target)
            index = _grab(capture, fps, target)
            if target == 0 or (index is not None and index <= first):
                break
            target = max(0, target - 2 * (index - first if index is not None else 300))
        while index is not None and index < stop:
            if index >= first:
                ok, bgr = capture.retrieve()
                if not ok:
                    break
                yield Frame(index, index / fps, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            index = _grab(capture, fps, index + 1) if index + 1 < stop else None
    finally:
        capture.release()


def spread_frames(video_path: Path, count: int, start_sec: float = 0.0, end_sec: float | None = None) -> Iterator[Frame]:
    """Yield `count` frames spread evenly over the video, a sparse handful from all over it first (callers may stop after those)."""
    fps, total = video_info(video_path)
    first = int(start_sec * fps)
    last = total if end_sec is None else min(total, int(end_sec * fps))
    capture = cv2.VideoCapture(str(video_path))
    try:
        for k in sorted(range(count), key=lambda k: k % 8 != 4):
            index = first + int((last - first) * (k + 0.5) / count)
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, bgr = capture.read()
            if ok:
                yield Frame(index, index / fps, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()


def inverted(frame: Frame) -> Frame:
    """Invert dark-background/white-ink scores into black-on-white so downstream detection, color removal, and layout work uniformly.

    Inversion preserves chroma spread (max channel minus min channel), so colored highlights are still treated as paper.
    """
    return Frame(frame.index, frame.seconds, 255 - frame.rgb)


def video_info(video_path: Path) -> tuple[float, int]:
    capture = cv2.VideoCapture(str(video_path))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0) or 10.0
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        capture.release()
    return fps, count


def score_box(
    rgb: np.ndarray,
    ratios: tuple[float | None, float | None, float | None, float | None] = (None, None, None, None),
    page: bool = False,
) -> tuple[int, int, int, int] | None:
    """Return the score bounding box (x0, y0, x1, y1) in the frame, using manual `ratios` if given or locating staves otherwise. Returns None if not found.

    page: already identified as page view by survey; accept any white sheet enclosing staves without requiring dark UI chrome at the corners
    (notation-software corners may contain bright icons or buttons).
    """
    height, width = rgb.shape[:2]
    if any(value is not None for value in ratios):
        x0, y0, x1, y1 = ratios
        return (
            int(round(width * (0.0 if x0 is None else x0))),
            int(round(height * (0.0 if y0 is None else y0))),
            int(round(width * (1.0 if x1 is None else x1))),
            int(round(height * (1.0 if y1 is None else y1))),
        )
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    systems = legacy_systems(gray)
    if not systems:
        return None
    page_box = _white_page_box(gray, systems, chrome=not page, full_width=page)
    box = page_box if page_box is not None else _band_box(gray, _best_cluster(systems))
    if box[2] - box[0] < 20 or box[3] - box[1] < 20:
        return None
    return box


def page_box(rgb: np.ndarray) -> tuple[int, int, int, int] | None:
    """Detect a white page enclosing staves that does not span the full frame width (page view in notation software). Returns None if absent."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    systems = legacy_systems(gray)
    return _white_page_box(gray, systems, chrome=False) if systems else None


def _best_cluster(
    systems: list[tuple[float, float, float, int]],
) -> list[tuple[float, float, float, int]]:
    """Group vertically adjacent staves into scrolling bands and return the cluster with the most lines."""
    ordered = sorted(systems, key=lambda item: item[0])
    clusters: list[list[tuple[float, float, float, int]]] = [[ordered[0]]]
    for system in ordered[1:]:
        top, _bottom, _spacing, _count = system
        prev_top, prev_bottom, prev_spacing, _prev_count = clusters[-1][-1]
        gap = top - prev_bottom
        height = max(1.0, prev_bottom - prev_top)
        limit = max(height * 1.8, prev_spacing * 7.0)
        if _prev_count == 5 and system[2] >= 1.15 * prev_spacing or len(clusters[-1]) == 1 and _count == 5 and prev_spacing >= 1.15 * _spacing:
            # A wider-spaced group below a 5-line staff (or above it, on top of the cluster) is its paired TAB: some horizontal scrolling scores place TAB far away (9-11 staff spaces);
            # match the relaxed pairing limit in staff._system_groups so the crop includes both staves.
            limit = max(limit, height * 2.2, min(prev_spacing, _spacing) * 12.0)
        if gap <= limit:
            clusters[-1].append(system)
        else:
            clusters.append([system])

    def rank(cluster: list[tuple[float, float, float, int]]) -> tuple[int, float]:
        lines = sum(item[3] for item in cluster)
        span = cluster[-1][1] - cluster[0][0]
        return (lines, span)

    return max(clusters, key=rank)


# Maximum height (in staff spaces) to keep above a translucent score band: measure crop top margin (6) plus extra tempo strip (4, measures.ABOVE_EXTRA).
_PANEL_ABOVE = 10.0


def _band_box(
    gray: np.ndarray,
    cluster: list[tuple[float, float, float, int]],
) -> tuple[int, int, int, int]:
    """Extend above the staff to capture ledger lines, measure numbers, and markings, stopping at dark video content.
    For translucent bands over video backgrounds, extend up to the detected panel top edge (capped at _PANEL_ABOVE staff spaces), or keep 2 staff spaces if no edge is found."""
    height, width = gray.shape
    top = min(item[0] for item in cluster)
    bottom = max(item[1] for item in cluster)
    spacing = cluster[0][2]
    top_pad = max(8, int(round(spacing * 2.0)))
    extra = max(top_pad, int(round(spacing * 7.0)))
    # For single-staff TAB-only scores, stems, beams, and flags hang below the TAB down to ~3.5 staff spaces; low notes hang as far below a standard staff printed under its TAB.
    below = 4.0 if len(cluster) == 1 or cluster[-1][3] == 5 and cluster[0][2] >= 1.15 * cluster[-1][2] else 1.15
    bottom_pad = max(8, int(round(cluster[-1][2] * below)))
    y0 = max(0, int(top - top_pad))
    limit = max(0, int(top - extra))
    # Volta bracket lines are thin horizontal rules with identical white paper above them; stopping there would clip tempo markings above.
    thin = max(4, int(round(spacing * 0.3)))
    while y0 > limit:
        if float(np.median(gray[y0 - 1])) >= 190:
            y0 -= 1
            continue
        outside, inside = float(np.median(gray[max(limit, y0 - 1 - thin)])), float(np.median(gray[y0 : y0 + thin]))
        if outside < 190 or abs(outside - inside) > 6:
            break
        y0 = max(limit, y0 - 1 - thin)
    if y0 > limit:
        # Also search above the capped range: seeing the panel's top edge confirms the region below is still inside the band; skip right next to y0 where the scan already stopped.
        first = max(0, int(top - 2.0 * _PANEL_ABOVE * spacing))
        edges = np.flatnonzero(level_steps(gray[first : max(first, y0 - thin)], thin))
        if edges.size:
            y0 = max(int(top - _PANEL_ABOVE * spacing), first + int(edges[-1]) + 1)
    y1 = min(height, int(bottom + bottom_pad) + 1)
    return (0, y0, width, y1)


def _white_page_box(
    gray: np.ndarray,
    systems: list[tuple[float, float, float, int]],
    chrome: bool = True,
    full_width: bool = False,
) -> tuple[int, int, int, int] | None:
    """Find a white sheet enclosing staves against dark UI chrome, ignoring full-frame bright backgrounds or small bright patches.

    chrome=False (page view): skip the dark-chrome corner check; allow the sheet to touch top/bottom frame edges (partially visible page while scrolling/flipping)
    or merge with a light scrollbar on one side (trimmed by _trim_white_page), and include two vertically stacked pages when visible (the gray gap between them is excluded by measures._band_edges).
    full_width (survey confirmed page view from systems): allow the page to touch both left and right frame edges while still trimming top/bottom UI bars.
    """
    if chrome and not _dark_chrome(gray):
        return None
    height, width = gray.shape
    mask = np.where(gray >= 200, np.uint8(255), np.uint8(0))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    found = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = found[0] if len(found) == 2 else found[1]
    best: tuple[int, int, int, int] | None = None
    best_count = 0
    best_area = 0
    pages: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, box_w, box_h = (int(value) for value in cv2.boundingRect(contour))
        if box_w < width * 0.4 or box_h < 20:
            continue
        if chrome and (x <= 8 or y <= 8 or x + box_w >= width - 8 or y + box_h >= height - 8):
            continue
        # Page view: one edge may touch a light UI scrollbar (re-checked after trimming), but spanning both left and right edges indicates a full-width scrolling band.
        if not chrome and not full_width and x <= 8 and x + box_w >= width - 8:
            continue
        count = sum(
            1
            for top, bottom, _spacing, _count in systems
            if y <= (top + bottom) / 2.0 <= y + box_h and x <= width / 2 <= x + box_w
        )
        area = box_w * box_h
        if count:
            pages.append((x, y, x + box_w, y + box_h))
        if count > best_count or (count == best_count and count and area > best_area):
            best = (x, y, x + box_w, y + box_h)
            best_count = count
            best_area = area
    if best_count == 0 or best is None:
        return None
    if not chrome:
        stacked = [box for box in pages if min(box[2], best[2]) - max(box[0], best[0]) >= 0.8 * (best[2] - best[0])]
        best = (min(box[0] for box in stacked), min(box[1] for box in stacked), max(box[2] for box in stacked), max(box[3] for box in stacked))
    trimmed = _trim_white_page(gray, best, systems)
    if not chrome and not full_width and (trimmed[0] <= 8 or trimmed[2] >= width - 8):
        # Still touching a horizontal frame edge after trimming non-white columns: this is a flush-edge white panel (e.g. side strip next to a band), not a page in UI chrome.
        return None
    return trimmed


def _trim_white_page(
    gray: np.ndarray,
    box: tuple[int, int, int, int],
    systems: list[tuple[float, float, float, int]],
) -> tuple[int, int, int, int]:
    """Trim non-white rows (title bars, timelines) from top/bottom and non-white columns (watermarks, buttons) from left/right of the page box."""
    x0, y0, x1, y1 = box
    if y1 - y0 < 16:
        return box
    bright = (gray[y0:y1, x0:x1] >= 200).mean(axis=1)
    mids = [
        (top + bottom) / 2.0
        for top, bottom, _spacing, _count in systems
        if y0 <= (top + bottom) / 2.0 <= y1
    ]
    if not mids:
        return box
    first = int(min(mids) - y0)
    last = int(max(mids) - y0)
    top = 0
    while top < first and float(bright[top]) < 0.55:
        top += 1
    bottom = len(bright)
    while bottom - 1 > last and float(bright[bottom - 1]) < 0.75:
        bottom -= 1
    if bottom - top < 20:
        return box
    columns = (gray[y0 + top : y0 + bottom, x0:x1] >= 200).mean(axis=0)
    left, right = 0, len(columns)
    while left < right and float(columns[left]) < 0.5:
        left += 1
    while right > left and float(columns[right - 1]) < 0.5:
        right -= 1
    if right - left < 20:
        return (x0, y0 + top, x1, y0 + bottom)
    return (x0 + left, y0 + top, x0 + right, y0 + bottom)


def _dark_chrome(gray: np.ndarray) -> bool:
    height, width = gray.shape
    if height < 16 or width < 16:
        return False
    patches = (
        gray[:8, :8],
        gray[:8, width - 8 :],
        gray[height - 8 :, :8],
        gray[height - 8 :, width - 8 :],
    )
    return all(float(patch.mean()) < 90 for patch in patches)

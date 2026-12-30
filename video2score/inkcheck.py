"""Check whether cleaned images dropped notes or mixed in a different measure. Uses only saved job-directory images, for bench-pdf.

- Lost ink: strokes present in the cleanest raw frame (and in most other raw frames) that are nearly absent in the cleaned image.
  Printed measure numbers (re-engraved during layout) and regions right next to barlines are excluded.
- Mixed measure: stroke overlap between the cleaned image and the raw frame is too low, indicating another measure leaked in during compositing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from video2score.clean import _strokes as strokes
from video2score.images import read_gray
from video2score.tidy import geometry

# A stroke with less than this coverage in the cleaned image is counted as lost.
_COVERED = 0.3
# Stroke overlap (Dice) between cleaned and raw below this threshold is counted as a mixed measure.
_SAME = 0.6


@dataclass
class InkReport:
    lost: dict[int, int] = field(default_factory=dict)  # slot index -> number of lost strokes
    mixed: list[int] = field(default_factory=list)  # slot indices with mixed measures

    def summary(self) -> str:
        lost = ",".join(str(index) for index in self.lost) or "无"
        mixed = ",".join(str(index) for index in self.mixed) or "无"
        return f"丢墨 {len(self.lost)} 格：{lost}；串格 {len(self.mixed)} 格：{mixed}"


def check_job(job_dir: Path) -> InkReport:
    report = InkReport()
    for record in json.loads((job_dir / "measures.json").read_text(encoding="utf-8")):
        clean = read_gray(job_dir / record["image"])
        paths = [record.get("raw")] + list(record.get("raws") or [])
        frames = [read_gray(job_dir / path) for path in paths if path]
        frames = [frame for frame in frames if frame is not None and clean is not None and frame.shape == clean.shape]
        if clean is None or not frames:
            continue
        lost, dice = check_measure(clean, frames, record)
        if lost:
            report.lost[record["index"]] = lost
        if dice < _SAME:
            report.mixed.append(record["index"])
    return report


def check_measure(clean: np.ndarray, frames: list[np.ndarray], record: dict) -> tuple[int, float]:
    """Return (number of lost strokes, stroke overlap between cleaned image and raw frame). frames[0] is the primary raw frame; the rest are additional raw frames."""
    spacing = float(record["spacing"])
    bars = record["bars"]
    geo = geometry(record["staff_top"], tuple(record["lines"]), record["layout"], record["kind"], spacing, bars[0], bars[-1])
    mask = _region(clean.shape, geo)
    # Only check sufficiently dark strokes: gray illustration outlines behind the staff are also thin lines, but lighter than notes.
    raw = strokes(255.0 - frames[0].astype(np.float32)) & (frames[0] < 105) & mask
    if len(frames) >= 3:
        # Only count strokes present in most other frames; strokes appearing in a single frame are background art.
        support = sum(cv2.dilate(strokes(255.0 - frame.astype(np.float32)).astype(np.uint8), np.ones((3, 3), np.uint8)) for frame in frames[1:])
        raw &= support * 2 >= len(frames) - 1
    raw = _without_lines(raw, spacing)
    ink = clean < 128
    near = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(raw.astype(np.uint8), connectivity=8)
    lost = 0
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] < (0.35 * spacing) ** 2:
            continue
        if float(near[labels == index].mean()) < _COVERED:
            lost += 1
    mine = _without_lines(ink & mask, spacing)
    grown_raw = cv2.dilate(raw.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    grown_mine = cv2.dilate(mine.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    total = int(raw.sum() + mine.sum())
    # Fewer strokes than one notehead combined (empty measure with only stray specks): both are empty, not mixed.
    dice = float((raw & grown_mine).sum() + (mine & grown_raw).sum()) / total if total >= 0.5 * spacing**2 else 1.0
    return lost, dice


def _region(shape: tuple[int, ...], geo) -> np.ndarray:
    """Region to check: within 3 staff spaces above and below the staff, excluding barline margins and the video's measure-number area."""
    spacing = geo.spacing
    mask = np.zeros(shape, bool)
    mask[max(0, int(geo.top - 3 * spacing)) : int(geo.bottom + 3 * spacing), int(geo.left + spacing) : max(0, int(geo.right - spacing))] = True
    label_y0, label_y1 = max(0, int(geo.top - 3.0 * spacing)), int(geo.top + 0.3 * spacing)
    mask[label_y0:label_y1, : int(geo.left + 5.5 * spacing)] = False
    mask[label_y0:label_y1, max(0, int(geo.right - 2.5 * spacing)) :] = False
    return mask


def _without_lines(mask: np.ndarray, spacing: float) -> np.ndarray:
    solid = mask.astype(np.uint8)
    lines = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((1, max(5, int(round(1.5 * spacing)))), np.uint8))
    return cv2.subtract(solid, lines) > 0


def tab_digit_ink(clean: np.ndarray, geo, start: int | None = None, repeats: tuple[bool, bool] = (False, False)) -> int:
    """Count digit-like ink blobs between TAB lines (excluding staff lines; counting only after `start` to skip line-start clefs, key signatures, and time signatures). Returns 0 if there is no TAB.

    Used for the "whole-measure rest with ink on TAB" alert: across 48 benchmark songs, 2 out of 3 such measures truly missed notes.
    repeats: whether the left/right barline is a repeat sign; its dots also sit on the TAB and are digit-sized, so add one extra staff space of margin on that side.
    """
    tabs = [ys for ys, is_tab in geo.groups if is_tab]
    if not tabs:
        return 0
    spacing, ys = geo.spacing, tabs[-1]
    y0, y1 = max(0, int(ys[0] - 0.6 * spacing)), min(clean.shape[0], int(ys[-1] + 0.6 * spacing) + 1)
    near_left, near_right = (1.6 if repeat else 0.6 for repeat in repeats)
    x0, x1 = int(max(geo.left + near_left * spacing, (start or 0) + 0.6 * spacing)), int(geo.right - near_right * spacing)
    if x1 <= x0 or y1 <= y0:
        return 0
    mask = np.zeros(clean.shape, bool)
    mask[y0:y1, x0:x1] = True
    ink = _without_lines((clean < 128) & mask, spacing).astype(np.uint8)
    # Staff lines passing through a digit split it vertically into two halves; bridge vertically.
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((max(3, int(round(0.25 * spacing))), 1), np.uint8))
    count, _labels, stats, _centers = cv2.connectedComponentsWithStats(ink, connectivity=8)
    # Some notation software also draws a whole rest on TAB as a solid flat rectangle, not a digit.
    return sum(
        1
        for _x, _y, w, h, area in stats[1:count]
        if not (w >= 1.4 * h and area >= 0.85 * w * h)
        and 0.45 * spacing <= h <= 1.6 * spacing and 0.15 * spacing <= w <= 1.6 * spacing and area >= (0.25 * spacing) ** 2
    )

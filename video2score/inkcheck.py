"""检查干净图有没有把音符弄丢、有没有和原帧不是同一个小节。只用作业目录里存下的图，给 bench-pdf 用。

- 丢墨：原帧（最干净的那一帧）里有、另外几帧大多也有的笔画，干净图里几乎没有。
  视频里印的小节号（排版时重印）、两侧小节线附近不算。
- 串格：干净图和原帧的笔画重合度太低，合成时混进了别的小节。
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

# 笔画在干净图里覆盖不到这么多，算丢了。
_COVERED = 0.3
# 干净图和原帧笔画的重合度（Dice）低于这个，算串格。
_SAME = 0.6


@dataclass
class InkReport:
    lost: dict[int, int] = field(default_factory=dict)  # 格号 → 丢了几处笔画
    mixed: list[int] = field(default_factory=list)  # 串格的格号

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
    """返回（丢了几处笔画，干净图和原帧的笔画重合度）。frames[0] 是原帧，其余是另外几帧。"""
    spacing = float(record["spacing"])
    bars = record["bars"]
    geo = geometry(record["staff_top"], tuple(record["lines"]), record["layout"], record["kind"], spacing, bars[0], bars[-1])
    mask = _region(clean.shape, geo)
    # 只查够黑的笔画：谱表后面的灰色插画轮廓也是细线，但没有音符那么黑。
    raw = strokes(255.0 - frames[0].astype(np.float32)) & (frames[0] < 105) & mask
    if len(frames) >= 3:
        # 另外几帧大多也有的才算：只在一帧里有的是背景画。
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
    # 两边加起来不到一个符头的笔画（空小节只剩几个残点）：都是空的，不算串格。
    dice = float((raw & grown_mine).sum() + (mine & grown_raw).sum()) / total if total >= 0.5 * spacing**2 else 1.0
    return lost, dice


def _region(shape: tuple[int, ...], geo) -> np.ndarray:
    """要查的地方：谱表上下 3 个线距以内，去掉两侧小节线附近和视频里的小节号区域。"""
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
    """TAB 线之间像数字的墨迹有几块（去掉谱线；行首谱号、调号、拍号从 start 往后才算）。没有 TAB 就是 0。

    给“整小节休止但 TAB 上有墨迹”的提醒用：48 首统计里，这样的小节 3 个有 2 个真漏了音。
    repeats：左、右小节线是不是反复记号。它的圆点也印在 TAB 上，有数字那么大：那一头多让开一个线距。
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
    # 谱线穿过数字会把它切成上下两截，竖着合一下。
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((max(3, int(round(0.25 * spacing))), 1), np.uint8))
    count, _labels, stats, _centers = cv2.connectedComponentsWithStats(ink, connectivity=8)
    # 有的软件在 TAB 上也画一个全休止：实心的扁方块，不是数字。
    return sum(
        1
        for _x, _y, w, h, area in stats[1:count]
        if not (w >= 1.4 * h and area >= 0.85 * w * h)
        and 0.45 * spacing <= h <= 1.6 * spacing and 0.15 * spacing <= w <= 1.6 * spacing and area >= (0.25 * spacing) ** 2
    )

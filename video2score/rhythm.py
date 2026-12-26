"""读节奏：从五线谱（五线谱+TAB 的谱）读出每个音的时值。

做法：
1. 找符干：谱行上下一带里比 1.8 个线距长的细竖线（小节线除外）。
2. 符干两端哪一头有符头（一团墨），哪一头就是符头端；另一头是自由端。
3. 符头实心还是空心：实心是四分及更短，空心是二分（没有符干的空心头是全音符）。
4. 自由端数符杠 / 符尾：沿符干旁边一列往里数有几道横向的粗墨，0 道是四分，1 道八分，2 道十六分。
5. 符头右边的小圆点是附点。
6. 不挨着任何符干、又像休止符的块，按大小认成各种休止符。

时值用 Fraction，以全音符为 1：四分音符是 1/4。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache

import cv2
import numpy as np

# 下面这些名字搬到了子模块；这里照样导出，原来的导入路径都还能用。
from video2score.rhythm_heads import (  # noqa: F401
    _RING_ANGLES, _RING_COS, _RING_SIN, _TILT, _TILT_COS, _TILT_SIN, _X_ARMS, _X_BEYOND, _X_GAPS, _accent, _accidental_box,
    _check_whole_heads, _crosses, _dot_past_flag, _dots, _fill_holes, _hollow_heads_on_stems, _ledger_dot, _ledgered, _line_rows, _longest_true_run,
    _noteheads, _ring_score, _runs, _slashed_dot, _small_head, _staccato, _touching_dot, _wedge, _without_foreign_dots,
    _x_head_center, _x_shaped,
)

from video2score.tidy import clusters

# 很黑的墨（255 里的深度）：数符杠时只看它。
_SOLID = 135
BASE = {0: Fraction(1, 4), 1: Fraction(1, 8), 2: Fraction(1, 16), 3: Fraction(1, 32)}
# 小一号的 X 量不出大小，看符干：带符尾的音符干总有三个线距长（X 的符干接在尖上，短半个），不超过这么长的是装饰音。
_GRACE_STEM = 2.3


@dataclass
class Staff5:
    """五线谱的五条线（小节图里的绝对 y）。"""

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
    """一个时值单位：音符（带符头位置）或休止符。"""

    x: float
    duration: Fraction
    rest: bool = False
    dots: int = 0
    beams: int = 0
    head_y: float | None = None
    hollow: bool = False
    tuplet: Fraction | None = None
    # 连音括号的头尾："start"、"stop"。
    tuplet_mark: str | None = None
    # 跳音：符头另一侧（和符干相反的方向）的小圆点。
    staccato: bool = False
    # 重音记号（符头另一侧）："strong-accent"（"^"）或 "accent"（">"），没有是 None。
    accent: str | None = None
    # 符干朝上（True）、朝下（False），不知道（没有符干、纯 TAB）是 None。
    stem_up: bool | None = None
    # 这根符干上认出几个符头（和弦）。
    heads: int = 1
    # 和后面一个音之间有没有符杠连着；不知道是 None（写谱时按拍子分组）。
    beam_next: bool | None = None
    # 符头小一号、符干朝下的装饰音（朝上的由 stem_event、TAB 的小号数字认）。
    small: bool = False
    # 被当成空心符头找出来的 X 形闷音符头：符干接在 X 的尖上，符头中心比找到的位置再往外半个线距。
    crossed: bool = False
    # 符头画成 X（五线谱上的闷音；TAB 上可能照样印着品位数字）。
    x_head: bool = False
    # 符干（x, 上端, 下端），读完换成整图坐标：后来补上的音要靠它看和旁边连没连着符杠（link_added）。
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
    """读五线谱一小节的节奏。limit 是可用的上下范围（不要伸进 TAB）。

    thick：谱面原本很小、放大过才识别的（survey 的小谱面模式）。原图一个像素的笔画放大后有两三个像素，相对线距比一般的谱粗。
    reach：读图窗口（谱表上下 4 个线距，再按 limit 截）切到符干时最多能扩到的上下界。有符干的自由端贴着窗口上沿（下沿），
    符杠多半被切掉了（高音的斜符杠伸出 4 个线距；整页视图五线谱和 TAB 挨得近，limit 切到朝下的符杠）：
    那一边外扩 1.5 个线距（不超过 reach）重读一次；什么都没读到时上面也外扩（没符干的全音符，可能在四条加线上）。TAB 挨得很近、limit 在五线谱下面留不到 2 个线距时，谱下加线的符头也放不下：
    有符干伸到五线谱下面（符头挂在它下端），或者一个音、一个休止都没读到（没符干的全音符），下面同样外扩重读。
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
        events, _stems_again = _read_window(image, staff, bars, min(upper, top), max(lower, bottom), thick)
    return events


def _read_window(
    image: np.ndarray, staff: Staff5, bars: tuple[int, int], top: int, bottom: int, thick: bool
) -> tuple[list[Event], list[tuple[int, int, int]]]:
    """在 top~bottom 这段读图窗口里读节奏。返回事件（head_y 已换成整图坐标）和找到的符干（窗口坐标）。"""
    spacing = staff.spacing
    darkness = (255 - image[top:bottom]).astype(np.int16)
    ink = _without_shadows(darkness, spacing)
    # 数符杠只看很黑的墨：符杠是实心的纯黑横条，背后灰色的背景画会把它"加粗"成两三道。
    solid = (255 - image[top:bottom]) >= _SOLID
    lines = [line - top for line in staff.lines]
    no_lines = _without_staff_lines(ink, lines, spacing)
    crisp = _without_soft_lines(ink, darkness, lines, spacing)
    left_bar, right_bar = bars
    stems = _stems(no_lines, spacing, left_bar, right_bar) if crisp is ink else _soft_stems(no_lines, spacing, left_bar, right_bar)
    events: list[Event] = []
    used = np.zeros_like(no_lines)
    # 符头用没抹线的原图找：压在线上的符头会被抹线从中间切开。谱线很细，开运算自己会去掉。
    heads = _noteheads(ink, spacing, left_bar, right_bar, soft=crisp is not ink)
    heads, stems = _drop_flag_heads(heads, stems, spacing)
    heads = _drop_beam_heads(ink, heads, stems, spacing, lines)
    heads = _check_whole_heads(ink, heads, stems, lines, spacing)
    heads = sorted(heads + _hollow_heads_on_stems(ink, stems, heads, lines, spacing, thick))
    heads = [head for head in heads if _ledgered(ink, head, lines, spacing)]
    dot_ink = _without_foreign_dots(crisp, heads, lines, right_bar, spacing)
    # 没找到符干的实心符头，再找一遍淡的符干：谱线清楚的谱用浅一些的门槛；谱线发虚的谱，符干深一行浅一行，按列断成几截，竖着接上。
    # 不到 2.5 个线距长的可能是休止符的斜杆。
    if crisp is ink:
        faint_stems = _stems(_without_staff_lines(darkness >= 70, lines, spacing), spacing, left_bar, right_bar)
    else:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(round(0.3 * spacing)) | 1))
        faint_stems = _soft_stems(cv2.morphologyEx(no_lines.astype(np.uint8), cv2.MORPH_CLOSE, kernel), spacing, left_bar, right_bar)
    faint_stems = [stem for stem in faint_stems if stem[2] - stem[1] >= 2.5 * spacing]
    for head in heads:
        event = _head_event(no_lines, crisp, head, stems, spacing, used, solid, lines, dot_ink) or _head_event(no_lines, crisp, head, faint_stems, spacing, used, solid, lines, dot_ink)
        if event is not None:
            events.append(event)
    if not events:
        # 一个符头都没有：可能是孤零零一个全音符，环的上下两头太细太淡、按普通门槛断开了。用浅一些的门槛找环，照样按椭圆环验。
        faint_heads = [head for head in _noteheads(darkness >= 70, spacing, left_bar, right_bar) if head[2] and not any(abs(head[0] - x) <= 0.9 * spacing for x, _y0, _y1 in stems)]
        for head in _check_whole_heads(ink, faint_heads, stems, lines, spacing):
            if _ledgered(ink, head, lines, spacing):
                events.append(_head_event(no_lines, crisp, head, [], spacing, used, solid, lines))
    events = _merge_chords(events, spacing)
    line_rows = _line_rows(ink.shape[0], lines, spacing)
    for event in events:
        if event.stem is not None:
            # 被当成空心符头找出来的 X，中心再往外半个线距。
            outward = (0.0, 0.5 if event.stem_up else -0.5) if event.crossed or event.hollow else (0.0,)
            event.x_head = any(_x_shaped(ink, line_rows, event.x, event.head_y + shift * spacing, spacing) for shift in outward)
    _link_beams(solid, events, spacing)
    graces = [stem for stem in stems if _small_head(ink, stem, spacing)]
    height, width = ink.shape
    linked = {id(second) for first, second in zip(events, events[1:]) if first.beam_next}
    for event in events:
        if event.stem is not None and event.x_head and event.beams and not event.beam_next and id(event) not in linked and 0 < event.stem[1] and event.stem[2] < height:
            event.small = event.stem[2] - event.stem[1] <= _GRACE_STEM * spacing
        if event.stem is not None and event.stem_up is False and event.beams and not event.x_head:
            # 符干朝下的装饰音：转半圈就和朝上的一样，符头小一号、贴在符干上。
            x, y0, y1 = event.stem
            event.small = _small_head(ink[::-1, ::-1], (width - 1 - x, height - 1 - y1, height - 1 - y0), spacing, widest=1.05)
    events.extend(_rests(no_lines & crisp, lines, spacing, used, left_bar, right_bar, events, graces))
    events.sort(key=lambda event: event.x)
    events = _drop_crowded_wholes(events, spacing)
    # 重音记号的细笔画很淡：用浅一些的门槛找。
    faint = (255 - image[top:bottom]) >= 60
    for event in events:
        if not event.rest and event.head_y is not None and event.stem_up is not None:
            event.accent = _accent(faint, event.x, event.head_y, event.stem_up, spacing)
    for event in events:
        if event.head_y is not None:
            event.head_y += top
    _apply_tuplets(no_lines, events, spacing, top, bars, lines)
    _bracketed_tuplets(image, staff, events, bars, bottom)
    for event in events:
        if event.stem is not None:
            x, y0, y1 = event.stem
            event.stem = (x, y0 + top, y1 + top)
    return events, stems


def _drop_crowded_wholes(events: list[Event], spacing: float) -> list[Event]:
    """没符干的全音符和别的音横向挨得不到一个线距（又没并成和弦）：是临时记号、装饰音旁边的空心笔画，不是全音符。
    离得远的不动：全音符连八分音符、前面是调号的全音符都是真的。"""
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
    """墨（深浅 110 以上），去掉成大片的中灰：谱带压在视频画面上时，画面里的暗影、色块透过来是中灰的一大片
    （比如一只手的影子盖住半个小节，影子边缘被当成符杠、符头）。音符、谱线是纯黑的，压在影子上也留得住。
    大片 = 用一个半线距的圆盘开运算后还在的中灰；只有比一个符头大得多的块才去，符头、符杠都留着。"""
    ink = darkness >= 110
    middle = (ink & (darkness < 170)).astype(np.uint8)
    size = max(5, int(round(1.5 * spacing)) | 1)
    # 圆盘里装得下的方块都放不进去，圆盘更放不进去：多数图没有影子，到这里就完（方块核比圆盘核快得多）。
    inside = 2 * int(0.7 * (size // 2)) + 1
    if not cv2.erode(middle, np.ones((inside, inside), np.uint8)).any():
        return ink
    broad = cv2.morphologyEx(middle, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    if not broad.any():
        return ink
    # 大片中灰的边缘一圈（开运算削掉的那一两像素）也是影子。
    broad = cv2.dilate(broad, np.ones((3, 3), np.uint8)).astype(bool)
    return ink & ~(broad & (darkness < 170))


def _without_staff_lines(ink: np.ndarray, lines: list[float], spacing: float) -> np.ndarray:
    """抹掉谱线（只在线那一两行里抹长横线），加线也抹掉。"""
    mask = ink.astype(np.uint8)
    length = max(9, int(round(1.5 * spacing)))
    long_runs = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1)))
    band = np.zeros_like(mask)
    reach = max(1, int(round(0.08 * spacing)))
    for line in lines:
        row = int(round(line))
        band[max(0, row - reach) : row + reach + 1] = 1
    # 加线：谱线外、间距一个线距的短横线，也只抹这些行里的横线。
    ledger = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, int(round(1.1 * spacing))), 1))
    )
    for step in range(1, 5):
        for row in (lines[0] - step * spacing, lines[-1] + step * spacing):
            row = int(round(row))
            if 0 <= row < mask.shape[0]:
                band[max(0, row - reach) : row + reach + 1] = 1
    cleaned = cv2.subtract(mask, (long_runs | ledger) & band)
    # 符干穿过谱线的那一点在抹线时被抹掉了，符干会断成几截。原图里的长竖线补回去。
    tall = max(9, int(round(1.2 * spacing)))
    vertical = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, tall)))
    return (cleaned | vertical).astype(bool)


def _without_soft_lines(ink: np.ndarray, darkness: np.ndarray, lines: Sequence[float], spacing: float) -> np.ndarray:
    """谱线又粗又虚的谱（小谱面放大过）：一条线三四行都是灰的，深浅就在认墨的门槛上下，会被数成符尾、附点。
    这种线的每一行，不比这一行平常（中位数）深多少的墨都是谱线，去掉；压在线上的符头、符杠、符尾是黑的，留着。"""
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


def _stems(ink: np.ndarray, spacing: float, left_bar: int, right_bar: int) -> list[tuple[int, int, int]]:
    """细长竖线：(x, 上端, 下端)。紧贴小节线的不算。"""
    tall = max(9, int(round(1.8 * spacing)))
    vertical = cv2.morphologyEx(
        ink.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, tall))
    )
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(vertical, connectivity=8)
    stems: list[tuple[int, int, int]] = []
    for index in range(1, count):
        x, y, width, height, _area = (int(value) for value in stats[index])
        if width > max(4, 0.35 * spacing):
            # 临时升降号的竖笔贴在符干边上，连成一条粗的（不到半个线距，再宽的是背景里的色块）：从头到尾都有墨的那几列才是符干。
            # 升降号没有符干长，至少三分之一的行只剩符干；一路粗到底的是谱号的弧、背景。
            shape = labels[y : y + height, x : x + width] == index
            full = np.flatnonzero(shape.sum(axis=0) >= 0.9 * height)
            if not full.size or width > 0.5 * spacing or full[-1] - full[0] + 1 > max(3, 0.25 * spacing) or 3 * int((shape.sum(axis=1) <= full.size).sum()) < height:
                continue
            x, width = x + int(full[0]), int(full[-1] - full[0] + 1)
        centre = x + width // 2
        if abs(centre - left_bar) < 0.5 * spacing or abs(centre - right_bar) < 0.5 * spacing:
            continue
        stems.append((centre, y, y + height))
    stems.sort()
    # 播放光标：同一列上几截都很长的竖线（各 2.5 个线距以上），合起来占了截图六成以上的高度（中间被符头、谱线挡住），不是符干。
    cursor: set[int] = set()
    for index, (x, _y0, _y1) in enumerate(stems):
        column = [other for other, (ox, _a, _b) in enumerate(stems) if abs(ox - x) <= 2 and stems[other][2] - stems[other][1] >= 2.5 * spacing]
        covered = sum(stems[other][2] - stems[other][1] for other in column)
        if len(column) >= 2 and covered >= 0.6 * ink.shape[0]:
            cursor.update(column)
    stems = [stem for index, stem in enumerate(stems) if index not in cursor]
    # 升号、还原号：两根挨得很近（不到 0.6 个线距）、又不太长的竖线。都不是符干。
    pairs: list[tuple[int, int]] = []
    for i in range(len(stems) - 1):
        (xa, ya0, ya1), (xb, yb0, yb1) = stems[i], stems[i + 1]
        # 粗体字的还原号两竖隔 0.6~0.7 个线距：两头朝同一边错开得差不多多（左竖高、右竖低）才算。
        slips = sorted((yb0 - ya0, yb1 - ya1))
        wide = xb - xa <= 0.72 * spacing and 0.35 * spacing <= slips[0] and slips[1] <= 0.9 * spacing
        if (xb - xa < 0.6 * spacing or wide) and max(ya1 - ya0, yb1 - yb0) < 3.2 * spacing:
            overlap = min(ya1, yb1) - max(ya0, yb0)
            if overlap > 0.5 * min(ya1 - ya0, yb1 - yb0):
                pairs.append((abs(ya0 - yb0) + abs(ya1 - yb1), i))
    # 紧挨着升号的符干和升号的竖笔也只隔这么远：升号只有两根竖笔，上下两头最齐的一对先算；
    # 左边那根太淡没认出来时，剩下的一根和符干两头错开得远（还原号两头合起来也只错开一个半线距）。
    pairs = [pair for pair in pairs if pair[0] <= 2.0 * spacing]
    accidental: set[int] = set()
    for _apart, i in sorted(pairs):
        if accidental.isdisjoint((i, i + 1)):
            accidental.update((i, i + 1))
    return [stem for index, stem in enumerate(stems) if index not in accidental]


def _soft_stems(ink: np.ndarray, spacing: float, left_bar: int, right_bar: int) -> list[tuple[int, int, int]]:
    """谱线发虚的谱，符干也虚：中间比两边淡，会成两道差不多齐、挨着的细线（不到四分之一个线距；升号、还原号的两竖比这开），合成一根。"""
    stems = _stems(ink, spacing, left_bar, right_bar)
    for index in range(len(stems) - 1, 0, -1):
        (xa, ya0, ya1), (xb, yb0, yb1) = stems[index - 1 : index + 1]
        if xb - xa <= 0.25 * spacing and min(ya1, yb1) - max(ya0, yb0) > 0.5 * min(ya1 - ya0, yb1 - yb0):
            stems[index - 1 : index + 1] = [((xa + xb) // 2, min(ya0, yb0), max(ya1, yb1))]
    return stems


def _beam_from(thick: np.ndarray, x: int, end: int, spacing: float, drift: float = 0.6) -> bool:
    """从符干这一头起，往左或往右 0.3~1.6 个线距一直连着厚墨：长符杠。旁边音的符头隔着空、符尾没这么长，不算。
    drift：这一段里斜符杠最多升降几个线距。"""
    y0, y1 = max(0, int(end - drift * spacing)), int(end + drift * spacing) + 1
    near, far = int(round(0.3 * spacing)), int(round(1.6 * spacing))
    return any(
        0 <= side.start and side.stop <= thick.shape[1] and bool(thick[y0:y1, side].any(axis=0).all())
        for side in (slice(x + near, x + far), slice(x - far, x - near))
    )


def _drop_flag_heads(
    heads: list[tuple[float, float, bool]], stems: list[tuple[int, int, int]], spacing: float
) -> tuple[list[tuple[float, float, bool]], list[tuple[int, int, int]]]:
    """粗体字朝下的符干，两道符尾又宽又厚：中间那几坨像符头，外沿像另一根符干。符头已经正正挂在符干上端右边时，
    同一侧离自由端不到 2.2 个线距的“符头”是符尾（和弦里的符头离自由端总有两个半线距），右边 0.8~1.5 个线距处、上下不超出它的竖线是符尾外沿。"""
    fake_heads: set[tuple[float, float, bool]] = set()
    fake_stems: set[tuple[int, int, int]] = set()
    for x, y0, y1 in stems:
        beside = [head for head in heads if 0.2 * spacing <= head[0] - x <= spacing]
        flags = [head for head in beside if head[1] >= y0 + 1.5 * spacing and 0 <= y1 - head[1] <= 2.2 * spacing]
        # 左下端挂着符头的是朝上的符干：上端那一坨是符杠，右边的是后一个音的符头。
        upward = any(0.2 * spacing <= x - head[0] <= spacing and abs(head[1] - y1) <= 0.6 * spacing for head in heads)
        if flags and not upward and any(abs(head[1] - y0) <= 0.6 * spacing for head in beside):
            fake_heads.update(flags)
            fake_stems.update(stem for stem in stems if 0.8 * spacing <= stem[0] - x <= 1.5 * spacing and y0 <= stem[1] and stem[2] <= y1)
    return [head for head in heads if head not in fake_heads], [stem for stem in stems if stem not in fake_stems]


def _drop_beam_heads(
    ink: np.ndarray,
    heads: list[tuple[float, float, bool]],
    stems: list[tuple[int, int, int]],
    spacing: float,
    lines: Sequence[float] = (),
) -> list[tuple[float, float, bool]]:
    """符杠粗的那一段会被当成符头。同一根符干两头各有一个"符头"、相距 2.5 个线距以上时，
    横着连着厚墨（符杠，左边或右边 1.0~1.6 个线距处同一高度都有竖着够厚的墨）的那个是假的。"""
    thick = cv2.erode(ink.astype(np.uint8), np.ones((max(2, int(round(0.3 * spacing))), 1), np.uint8)).astype(bool)

    def on_beam(cx: float, cy: float) -> bool:
        y0, y1 = max(0, int(cy - 0.5 * spacing)), int(cy + 0.5 * spacing) + 1
        for sign in (-1, 1):
            columns = [int(round(cx + sign * step * spacing)) for step in np.linspace(1.0, 1.6, 4)]
            columns = [c for c in columns if 0 <= c < ink.shape[1]]
            if columns and sum(thick[y0:y1, c].any() for c in columns) >= len(columns):
                return True
        return False

    drop: set[int] = set()
    for x, y0, y1 in stems:
        mine = [i for i, (hx, hy, _h) in enumerate(heads) if abs(hx - x) <= 0.9 * spacing and y0 - 0.6 * spacing <= hy <= y1 + 0.6 * spacing]
        if len(mine) == 1 and y0 <= 0.3 * spacing and heads[mine[0]][1] > y0 + 2.5 * spacing and on_beam(*heads[mine[0]][:2]):
            # 符干伸出窗口上沿（很高的音，符头在画面外），下头只有符杠：这个"符头"是符杠那一段。
            drop.add(mine[0])
        if len(mine) < 2:
            continue
        ys = [heads[i][1] for i in mine]
        span = max(ys) - min(ys)
        if span < 1.5 * spacing:
            continue
        for i in mine:
            hx, hy, _hollow = heads[i]
            # 符干朝下时半截的第二道符杠和符头在同一侧，紧挨着外面那道长的：看它靠着的那一头是不是符杠。
            end = min((y0, y1), key=lambda y: abs(y - hy))
            # X 形符头的符干短，两头只隔两个线距：只去紧挨着符杠那头的。
            near = abs(end - hy) <= (1.9 if span >= 2.5 * spacing else 1.3) * spacing
            if (span >= 2.5 * spacing and on_beam(hx, hy)) or (near and _beam_from(thick, x, end, spacing)):
                drop.add(i)
        if len(drop & set(mine)) == len(mine):
            drop -= set(mine)
    # 十六分音符和八分音符连在一组时，十六分那个音的第二道符杠只有短短一截（"半截符杠"），贴在符干另一侧、
    # 符干中段，也会被当成符头（低音区密集的十六分音符，一小节能多出三四个）。真符头在符干一头；和弦的几个符头都在符干同一侧。
    for x, y0, y1 in stems:
        mine = [i for i, (hx, hy, _h) in enumerate(heads) if i not in drop and abs(hx - x) <= 0.9 * spacing and y0 - 0.6 * spacing <= hy <= y1 + 0.6 * spacing]
        # 粗谱线贴着符头时，符干顺着符头边多量出一截，末端离符头中心能到 0.7 个线距；半截符杠离两头都有 0.9 个以上。
        ends = [i for i in mine if min(abs(heads[i][1] - y0), abs(heads[i][1] - y1)) <= 0.75 * spacing]
        for i in mine:
            if i in ends:
                continue
            hx, hy, hollow = heads[i]
            # 正正挂在另一根符干上的是那个音的符头：前一个音两道符尾的外沿也像一根短竖线，紧挨着它。
            if any(0.3 * spacing <= abs(ox - hx) <= 0.9 * spacing and abs(hy - (oy1 if ox > hx else oy0)) <= 0.6 * spacing for ox, oy0, oy1 in stems if ox != x):
                continue
            if any((hx - x) * (heads[j][0] - x) < 0 and abs(hy - heads[j][1]) >= 1.0 * spacing for j in ends):
                drop.add(i)
            elif not ends and not hollow and y1 - y0 <= 5.0 * spacing:
                # 两头都没有符头（真符头是空心的 X 形闷音符头，这时还没找）：符干中段的实心块只能是半截符杠。
                drop.add(i)
        # 真符头是 X、没当成符头找出来时，符杠头上那一坨、紧挨着它的半截符杠就没有别的符头比着：符杠那头对面看得出是 X，就都不是符头。
        for end, other, side in ((y0, y1, -1), (y1, y0, 1)):
            fake = [i for i in mine if i not in drop and abs(heads[i][1] - end) < abs(heads[i][1] - other)]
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
) -> Event | None:
    """一个符头：找紧贴它的符干，数符杠，看附点。lines 是五线谱五条线的 y。dot_ink 是抹掉别人的小圆点以后的图，只用来找附点。"""
    head_x, head_y, hollow = head
    middle = lines[2] if lines else None
    crossed = False
    stem = None
    # 两根都挨着时，先要摆法对的：符干朝上画在符头右边，朝下画在左边。两道符尾挨得近、笔画粗（放大过的小谱面）时
    # 右端会连成一道竖笔，离符头中心可能比真符干还近一点。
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
    # 实心符头一定有符干。没有符干的实心块是升号的交叉处、连线的粗段，不是音符。
    if stem is None and not hollow:
        return None
    # 附点用原图找：抹线后符尾的尖会断成一个小点，原图里它还连着符干，碰到框边就被排除。
    dots = _dots(original if dot_ink is None else dot_ink, head_x, head_y, spacing, lines) or _slashed_dot(ink, head_x, head_y, spacing)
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
        # 符头在符干下端附近是符干朝上，自由端在上面。
        stem_up = abs(head_y - y1) < abs(head_y - y0)
        if middle is not None and y1 - y0 > 5.0 * spacing and min(abs(head_y - y0), abs(head_y - y1)) > 1.5 * spacing:
            # 竖线比符干长得多、符头在它中段：符干和播放光标（贯穿上下的竖线）连在一起了。按符头高度定：中线及以上朝下。
            stem_up = head_y > middle + 0.1 * spacing
        beam_ink = solid if solid is not None else original
        free_end = y0 if stem_up else y1
        beams = _count_beams(beam_ink, x, free_end, stem_up, spacing, flags_ink=original, head_y=head_y)
        if beams and not dots and stem_up and lines:
            # 单独一个朝上的符尾往右下弯，附点让到它外面，比平常远半个线距。
            dots = _dot_past_flag(original if dot_ink is None else dot_ink, x, head_x, head_y, spacing, lines)
        if beams == 1 and not hollow and (outer := _past_beam_gap(original, x, free_end, -1 if stem_up else 1, spacing)) != free_end:
            # 移过去正好多数到一道才算，不然多半是背景里的横条。
            if _count_beams(beam_ink, x, outer, stem_up, spacing, flags_ink=original, head_y=head_y) == 2:
                beams = 2
                stem = (x, outer, y1) if stem_up else (x, y0, outer)
        if beams <= 1 and not hollow:
            # 符干和符杠之间有一两行白缝（一组中间的音）：符干量到缝为止，外面那道才是符杠。
            beam = _beam_beyond(beam_ink, x, free_end, stem_up, spacing)
            count = _count_beams(beam_ink, x, beam, stem_up, spacing, flags_ink=original, head_y=head_y) if beam is not None else 0
            # 已经数到一道的，缝开在这一道的内沿（符干量到外沿，看连没连着旁边时才不会找偏），或者外面还有一道。
            if beam is not None and count >= beams:
                stem = (x, beam, y1) if stem_up else (x, y0, beam)
                beams = count
        # 空心符头不会带符杠、符尾：带了的是被当成空心的 X 形闷音符头，按符杠数算。
        if hollow and beams >= 1:
            hollow = False
            crossed = True
        base = Fraction(1, 2) if hollow else BASE.get(min(beams, 3), Fraction(1, 4))
    duration = base * (Fraction(3, 2) if dots == 1 else Fraction(7, 4) if dots >= 2 else 1)
    staccato = stem is not None and _staccato(ink, head_x, head_y, stem_up, spacing)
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
    """相邻两个带符杠的音（符干同向）之间，两根符干的自由端连成的那条线上一路都是很黑的墨，就是一根符杠连着。"""
    notes = sorted((event for event in events if not event.rest), key=lambda event: event.x)
    for event in notes:
        event.beam_next = False if event.stem is not None else None
    # 只认竖着够厚的墨（符杠约半个线距厚）：谱线很细，符杠贴着谱线走时不能把谱线当成符杠。
    thick = max(2, int(round(0.3 * spacing)))
    heavy = cv2.erode(solid.astype(np.uint8), np.ones((thick, 1), np.uint8)).astype(bool)
    # 一组符杠斜着起头的那一段只有三四行厚，在符干那头数不出符杠：这种音按"三行以上的墨"再看一遍连没连着。
    light = cv2.erode(solid.astype(np.uint8), np.ones((3, 1), np.uint8)).astype(bool)
    for first, second in zip(notes, notes[1:]):
        if first.stem is None or second.stem is None or first.stem_up != second.stem_up:
            continue
        if first.beams < 1 and second.beams < 1:
            continue
        if (first.beams < 1 or second.beams < 1) and (first.hollow or second.hollow):
            continue
        solid = heavy if first.beams >= 1 and second.beams >= 1 else light
        # 第一道符杠贴着符干自由端，往里四分之一个线距是它的中线。
        inward = 0.25 * spacing
        (xa, ya0, ya1), (xb, yb0, yb1) = first.stem, second.stem
        ya = ya0 + inward if first.stem_up else ya1 - inward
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
        if first.beam_next:
            # 符杠连着的音至少是八分：数不出符杠的那个按一道算。
            for event in (first, second):
                if event.beams < 1:
                    event.beams = 1
                    event.duration = Fraction(1, 8) * (Fraction(3, 2) if event.dots == 1 else Fraction(7, 4) if event.dots >= 2 else 1)


def link_added(image: np.ndarray, events: list[Event], added: list[Event], spacing: float) -> None:
    """按 TAB 位置补上的音（X 形闷音符头，stem_event）和左右邻音之间连没连着符杠。原来那些音之间的读法不动。"""
    notes = sorted((event for event in [*events, *added] if not event.rest), key=lambda event: event.x)
    solid = (255 - image) >= _SOLID
    for first, second in zip(notes, notes[1:]):
        if any(event is first or event is second for event in added) and first.stem is not None and second.stem is not None and first.stem_up == second.stem_up:
            kept = second.beam_next
            _link_beams(solid, [first, second], spacing)
            second.beam_next = kept
            # 没看到连着不等于没连（符头截在图外、被挡住时朝向会认反）：留给按拍子分组。
            first.beam_next = first.beam_next or None


def _merge_chords(events: list[Event], spacing: float) -> list[Event]:
    """同一根符干上的几个符头是一个和弦：横坐标差不到半个线距的合成一个事件。"""
    merged: list[Event] = []
    for event in sorted(events, key=lambda item: item.x):
        if merged and abs(event.x - merged[-1].x) < 0.5 * spacing:
            mine, other = event.stem, merged[-1].stem
            if mine and other and (mine[1] > other[2] or other[1] > mine[2]) and mine[2] - mine[1] > other[2] - other[1]:
                # 两根符干一上一下不挨着：短的那根是谱上方和弦名的竖笔。
                merged[-1] = event
            elif mine and mine == other and _on_free_end(merged[-1], event, spacing):
                merged[-1] = event
            elif mine and mine == other and (event.duration, event.stem_up) == (merged[-1].duration, merged[-1].stem_up):
                # 和弦的高度按符干根上那个符头算（空心的也只量那一个），延音前后两个和弦才比得上。
                foot = max(merged[-1], event, key=lambda head: head.head_y if event.stem_up else -head.head_y)
                foot.heads = merged[-1].heads + 1
                merged[-1] = foot
            continue
        if merged and _on_flag(merged[-1], event, spacing):
            if not merged[-1].beams and not merged[-1].hollow:
                # 符干在符尾根上断开，没数到：那一坨就是符尾。
                merged[-1].beams, merged[-1].duration = 1, merged[-1].duration / 2
            continue
        merged.append(event)
    return merged


def _on_free_end(blob: Event, note: Event, spacing: float) -> bool:
    """同一根符干两头各认出一个符头，blob 是符尾根上那一坨：note 摆法对（符干朝上符头在左、朝下在右），blob 贴着它的自由端
    （1.5 个线距内）。和弦里另外的符头离自由端总有两个多线距。"""
    x, y0, y1 = note.stem
    return (x >= note.x) == note.stem_up and abs(blob.head_y - (y0 if note.stem_up else y1)) <= 1.5 * spacing


def _on_flag(note: Event, other: Event, spacing: float) -> bool:
    """other 是不是 note 的符尾、符杠头上那一坨，被当成了符头。note 的符干朝上、符头在下端左边，other 挂在同一根符干的上头，
    或者挂在右边一个线距处的符尾那一笔上（上端比符干低、下端不比符头低；两个符头这么近会叠在一起）。"""
    if note.stem is None or other.stem is None or note.head_y is None or other.head_y is None:
        return False
    (x, y0, y1), (other_x, other_y0, other_y1) = note.stem, other.stem
    if note.x >= x or abs(y1 - note.head_y) > 0.7 * spacing:
        return False
    if abs(other_x - x) <= 2:
        return y1 - other.head_y > 1.5 * spacing
    return other.x - note.x < 1.2 * spacing and other_x - x <= 1.1 * spacing and other_y0 - y0 >= 0.8 * spacing and other_y1 <= y1 + 0.3 * spacing


def _beam_beyond(ink: np.ndarray, x: int, free_end: int, stem_up: bool, spacing: float) -> int | None:
    """符干自由端外面隔着 0.25 个线距以内的白缝，左右两侧都是符杠那么厚（0.3~0.7 个线距）的一道：返回它外沿的行。
    只有一侧有的（一组头尾的音），这一侧要一直连出去一个半线距：是长符杠，不是旁边的字、符尾。"""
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
            continue  # 谱线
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
    """在符干自由端附近，符干左右两侧各看一列，数有几道符杠或符尾。

    用没抹谱线的原图：符杠常压在谱线上，抹线会把它切成两条细线。
    按每段墨的长度折算：一道符杠约 0.45 个线距厚，两道之间空 0.25 个线距；
    谱线穿过两道符杠的空当时，两道会连成一段，也按长度拆开。只有一两像素厚的是谱线，不算。
    head_y：符头中心。斜符杠底下的符干可以很短，只看到符头边上为止，别把符头也数成一道
    （不到 1.2 个线距的是被背景盖断的半截符干，不收窄）。
    """
    # 细符尾有的字体画得长，第二道离自由端 1.9 个线距才从符干上长出来：已经有一道时多看一截。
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

    best = 0
    # 一组符杠的头一个、最后一个音，符杠斜着起头，紧挨符干那一列只有薄薄一层：数不到再往外看一列。
    for columns in ((x - offset, x + offset), (x - 2 * offset, x + 2 * offset)):
        for column in columns:
            if not 0 <= column < ink.shape[1]:
                continue
            profile = ink[rows, max(0, column - 1) : column + 2].all(axis=1)
            count = beams_in(profile)
            if count == 2 and profile[-1 if stem_up else 0]:
                # 斜着的第三道（三十二分）常压在窗口边上，只露一两行：起头在窗口里的这一道量到底再数。
                longer = ink[tail, max(0, column - 1) : column + 2].all(axis=1)
                longer = longer if stem_up else longer[::-1]
                blank = np.flatnonzero(~longer[len(profile) :])
                count = min(3, beams_in(longer[: len(profile) + int(blank[0])])) if blank.size else count
            best = max(best, count)
        if best:
            break
    if best > 1:
        return best
    # 两道细符尾挨在一起时粗墨段只数得出一段：按连着符干的细笔段再数一遍，取多的。
    fine = flags_ink if flags_ink is not None else ink
    flags = _flag_count(fine, x, rows, offset, spacing, stem_up)
    if flags == 1:
        thick = cv2.erode(ink.astype(np.uint8), np.ones((max(2, int(round(0.3 * spacing))), 1), np.uint8))
        if not _beam_from(thick, x, free_end, spacing):
            flags = max(flags, _flag_count(fine, x, flag_rows, offset, spacing, stem_up))
    return max(best, flags) if best else flags


def _flag_count(ink: np.ndarray, x: int, rows: slice, offset: int, spacing: float, stem_up: bool) -> int:
    # 单独一个音的符尾：细细的一道弯，挂在符干右边，三列同时有墨的行很少。只看右边一列，数有几段。
    # 符尾是从符干上长出来的；不连着符干的（旁边的滑音线、下一个音的升号）不算。
    # 符尾细，抗锯齿后偏灰：用普通门槛的墨（flags_ink）数。
    column = x + offset
    if not 0 <= column < ink.shape[1]:
        return 0
    window = ink[rows, max(0, x - 1) : column + 2].astype(np.uint8)
    count, labels, _stats, _centroids = cv2.connectedComponentsWithStats(window, connectivity=8)
    stem = set(np.unique(labels[:, : min(3, labels.shape[1])])) - {0}
    attached = np.isin(labels[:, column - max(0, x - 1)], list(stem))
    runs = [length for length in _runs(attached) if length >= max(3, 0.2 * spacing)]
    if stem_up and len(runs) >= 2 and _slash_from_tip(ink, column, rows.start + int(np.flatnonzero(attached)[0]), rows.start, spacing):
        runs.pop()
    return min(len(runs), 3)


def _slash_from_tip(ink: np.ndarray, column: int, row: int, tip: int, spacing: float) -> bool:
    """朝上的符干顶上挨着一道往右上走的细斜线（后一个音的滑入）：从 (row, column) 起往右看半个线距，
    墨的上沿一列列往上抬、最后高过符干顶 tip。符尾只往下弯，不会高过符干顶。"""
    start = row
    for x in range(column + 1, min(ink.shape[1], column + 1 + int(round(0.5 * spacing)))):
        near = np.flatnonzero(ink[max(0, row - 2) : row + 1, x])
        if not near.size:
            return False
        row = max(0, row - 2) + int(near[0])
    return row < tip and start - row >= 0.3 * spacing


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
    """不挨着符干的块，按形状认休止符。graces 是装饰音的符干：小符头连着带斜杠的符尾，外形像十六分休止，不是休止符。

    - 全休止 / 二分休止：线上的实心小矩形（宽约 1 个线距、高约半个）。挂在第四线下是全休止，坐在第三线上是二分休止。
    - 四分休止：竖着的锯齿，高约 2.5~3 个线距。
    - 八分、十六分休止：一根斜杆加一、两个圆头，高约 1.5~2.5 个线距；三十二分休止三个圆头，高约 3.6 个线距。
    """
    free = ink & ~used
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=8)
    # 没抹干净的一两像素高的谱线残渣不要：拼休止符的上下两截时会把它也并进来，把休止符撑宽。
    thin = max(2, int(round(0.12 * spacing)))
    flat = [index for index in range(1, count) if stats[index][cv2.CC_STAT_HEIGHT] <= thin and stats[index][cv2.CC_STAT_WIDTH] >= 3 * stats[index][cv2.CC_STAT_HEIGHT]]
    if flat:
        free = free & ~np.isin(labels, flat)
        count, labels, stats, _centroids = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=8)
    count, labels, stats = _join_cut_pieces(count, labels, stats, max(3, int(round(0.2 * spacing))))
    top, bottom = lines[0], lines[-1]
    rests: list[Event] = []
    line_rows = {int(round(line)) + offset for line in lines for offset in (-1, 0, 1)}
    linked = {id(second) for first, second in zip(events, events[1:]) if first.beam_next}
    flagged = [event.stem for event in events if event.stem is not None and event.beams and not event.beam_next and id(event) not in linked]
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        # 谱线没抹干净的一截粘在休止符旁边，把它撑宽：宽度只按不在谱线上的那些行量。
        mask = labels[y : y + height, x : x + width] == index
        keep = [row for row in range(height) if y + row not in line_rows]
        columns = np.flatnonzero(mask[keep].any(axis=0)) if keep else np.array([], int)
        if columns.size and columns[-1] - columns[0] + 1 < width:
            x, width = x + int(columns[0]), int(columns[-1] - columns[0] + 1)
        centre_x = x + width / 2.0
        if centre_x <= left_bar + 0.8 * spacing or centre_x >= right_bar - 0.3 * spacing:
            continue
        # 紧挨着音符的块是它的附点、连线碎块；音符左边 1.8 个线距内是写升降号的地方。都不是休止符。
        # 音符右边 1.6 个线距内常有抹线后和符干断开的符尾，也不是休止符。
        gaps = [(centre_x - event.x) / spacing for event in events]
        if any(-1.5 < gap < 1.6 for gap in gaps):
            continue
        # 粗体字的单个符尾又宽又长，抹线切下来的下半截离符头超过 1.6 个线距：左边沿离符干不到一个线距、上下没超出符干的是符尾。
        if any(0 < x - stem_x <= spacing and y0 <= y and y + height <= y1 for stem_x, y0, y1 in flagged):
            continue
        # 十六分休止比升降号宽，看得出两个圆头：排得挤时离后一个音只有一个半线距多一点。
        crowded = any(-1.8 < gap <= -1.5 for gap in gaps)
        if y + height < top - 0.5 * spacing or y > bottom + 0.5 * spacing:
            continue
        if any(x <= stem_x < x + width and y <= y1 and y0 <= y + height for stem_x, y0, y1 in graces):
            continue
        fill = area / max(1, width * height)
        sixteenth = 2.2 * spacing <= height < 3.1 * spacing and 1.2 * spacing <= width <= 1.75 * spacing and fill < 0.42
        zigzag = False
        # 有的字体十六分休止窄一点（1.1 个线距）：墨更稀、看得出两个圆头、右边沿一路往左收才算，不然是四分休止。
        if 2.2 * spacing <= height < 3.1 * spacing and 1.0 * spacing <= width < 1.2 * spacing and fill < 0.4:
            shape = labels[y : y + height, x : x + width] == index
            sixteenth = _knobs(shape, spacing) >= 2 and _leans_left(shape)
        elif sixteenth:
            # 粗体的四分休止也有这么宽、墨也稀，锯齿像几个圆头：看右边沿，锯齿先往右伸、后面还往右拐，斜杆只往左收。
            shape = labels[y : y + height, x : x + width] == index
            zigzag = _zigzag(shape) and not _leans_left(shape)
            sixteenth = not zigzag
        # 三十二分休止：比十六分再多一个圆头、再高一个线距。常夹在一组符杠中间，和十六分一样挤。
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
            # 挂在第四线（从上数第二条）下面是全休止，坐在第三线上是二分休止。
            whole = centre_y < lines[1] + 0.5 * spacing
            rests.append(_rest(free, x, y, width, height, spacing, centre_x, Fraction(1, 1) if whole else Fraction(1, 2)))
            continue
        # 十六分休止也有两个半线距高，但比四分休止宽（1.2 个线距以上）、矮一点、墨稀：按圆头数。
        # 墨占外框三成多（谱面小、放大后笔画糊开一点能到 0.37），四分休止在 0.45 以上。MuseScore 的字体大一圈（1.65 宽、3 高）。
        if sixteenth:
            knobs = _knobs(labels[y : y + height, x : x + width] == index, spacing)
            # 大一圈的又数不出两个圆头，是装饰音连着背景线条。
            if knobs >= 2 or (height < 2.85 * spacing and width <= 1.5 * spacing):
                duration = Fraction(1, 16) if knobs >= 2 else Fraction(1, 8)
                rests.append(_rest(free, x, y, width, height, spacing, centre_x, duration))
                continue
        if 2.2 * spacing <= height <= 3.4 * spacing and 0.5 * spacing <= width <= (1.45 if zigzag else 1.3) * spacing:
            # 左右两边各有一道长竖笔的是还原号、升号：贴着 X 形符头（没认成符头）时离后面的音不止一个半线距。
            box, side = labels[y : y + height, x : x + width] == index, max(1, width // 3)
            if all(max(_longest_true_run(column) for column in part.T) >= 0.6 * height for part in (box[:, :side], box[:, -side:])):
                continue
            rests.append(_rest(free, x, y, width, height, spacing, centre_x, Fraction(1, 4)))
            continue
        # 有的谱休止符字号只有一般的六成多（音符照旧）：四分 1.75 高，八分 1.2 高，都约 0.65 宽。小了容易和别的记号混，要正好在谱表正中。
        shape = labels[y : y + height, x : x + width] == index
        small = 0.5 * spacing <= width <= 0.9 * spacing and fill < 0.55 and abs(y + height / 2.0 - lines[2]) <= 0.4 * spacing
        if small and 1.5 * spacing <= height < 2.2 * spacing and _zigzag(shape):
            rests.append(_rest(free, x, y, width, height, spacing, centre_x, Fraction(1, 4)))
            continue
        if small and 1.0 * spacing <= height < 1.3 * spacing and _hooked_slash(shape, spacing):
            rests.append(_rest(free, x, y, width, height, spacing, centre_x, Fraction(1, 8)))
            continue
        # 粗体的宽一点，墨也浓；一样宽、墨却稀的是滑音斜线粘着别的字。
        if 1.3 * spacing <= height <= 2.6 * spacing and 0.5 * spacing <= width <= (1.5 if fill >= 0.3 else 1.4) * spacing and fill < 0.55:
            knobs = _knobs(shape, spacing)
            if knobs >= 1:
                rests.append(_rest(free, x, y, width, height, spacing, centre_x, BASE[min(knobs, 3)]))
    return rests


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
    """休止符，右边一个半线距内、上半截高度上（四分休止的点印在正中间）有个小圆点就是附点休止。GP 的附点离得远，右缘到 1.3 个线距；
    紧跟着（隔不到一个线距）还有一个同高、同大的是复附点。"""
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
    """抹谱线把休止符切成上下几截：左右重叠、上下只隔着一条谱线的块并成一个。"""
    parent = list(range(count))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    boxes = [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, _a in stats]
    # 一两个像素的碎点不参与拼接：它会同时"挨着"好几块，把不相干的块串到一起。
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
            # 上下分开、中间只隔着一条谱线的才拼；上下叠在一起的大块（符杠、符干）不拼。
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
    """八分、十六分休止左边的圆头个数：左半边从上往下，粗的墨段有几段。"""
    left = mask[:, : max(1, mask.shape[1] // 2)]
    profile = left.sum(axis=1) >= max(2, 0.25 * spacing)
    # 圆头都在上面三分之二：最下面三分之一里才起头的那一段，是粗体字斜到左半边的斜杆脚，不是圆头。
    foot = 2 * len(profile) // 3
    if foot and profile[foot - 1]:
        foot += int(np.argmin(np.append(profile[foot:], False)))
    profile[foot:] = False
    count = len([length for length in _runs(profile) if length >= max(2, 0.2 * spacing)])
    if count < 2:
        # 斜杆很斜时圆头偏到右半边去了：改看整行，比斜杆（最下面三分之一只剩它）多出 0.25 个线距以上的几段是圆头。
        # 字号小的圆头只有四五行高，压着谱线的那个被抹线切成两截：抹空的行不算，上下两截就接上了。
        rows = mask.sum(axis=1)
        rows = rows[rows > 0]
        wide = rows - np.median(rows[-max(1, len(rows) // 3) :]) >= 0.25 * spacing
        lengths = _runs(wide)
        # 两个圆头互相作证，各矮不到一行也认；只有一个的要够高（字幕的一笔也会鼓出一小块）。
        pair = sum(length >= max(2, round(0.2 * spacing)) for length in lengths)
        count = max(count, pair if pair >= 2 else sum(length >= max(2, 0.2 * spacing) for length in lengths))
    return count


def _three_knobs(shape: np.ndarray, rows: np.ndarray, spacing: float) -> bool:
    """三十二分休止：右边沿从右上往左下收，左边三个圆头上下隔一个线距。shape 只有不在谱线上的那些行，rows 是它们在外框里的行号。"""
    ink = shape.sum(axis=1)
    # 最下面五分之一只剩斜杆：比它多出 0.25 个线距以上的那几段是圆头。
    wide = rows[ink >= np.median(ink[-max(1, len(ink) // 5) :]) + 0.25 * spacing]
    groups = np.split(wide, np.flatnonzero(np.diff(wide) > 0.35 * spacing) + 1)
    knobs = [float(group.mean()) for group in groups if len(group) >= 0.2 * spacing]
    edges = _right_edges(shape)
    # 每段先取中间那几行：左右边沿上零星的碎点不看。
    upper, lower = float(np.median(edges[: len(edges) // 4])), float(np.median(edges[-(len(edges) // 4) :]))
    return len(knobs) == 3 and all(0.7 * spacing <= gap <= 1.3 * spacing for gap in np.diff(knobs)) and upper - lower >= 0.3 * spacing


def _right_edges(mask: np.ndarray) -> np.ndarray:
    """有墨的各行最右一列墨的位置。"""
    return np.array([np.flatnonzero(row)[-1] for row in mask if row.any()])


def _zigzag(mask: np.ndarray) -> bool:
    """四分休止的锯齿：从顶上往右下走，右边沿先往右伸。八分、十六分休止的斜杆从右上角往左下走，右边沿一路往左收。"""
    edges = _right_edges(mask)
    return bool(edges[int(0.3 * len(edges))] - edges[int(0.1 * len(edges))] >= 0.2 * mask.shape[1])


def _leans_left(mask: np.ndarray) -> bool:
    """右边沿从右上角起一路往左下收，不再伸出来：十六分休止的斜杆。四分休止的锯齿、升号的横杠下面会再往右伸一次。"""
    edges = _right_edges(mask)
    edges = edges[int(np.argmax(edges[: len(edges) // 4 + 1])) :]
    return bool((edges - np.minimum.accumulate(edges)).max() <= 0.1 * mask.shape[1] and edges[0] - edges[-1] >= 0.3 * mask.shape[1])


def _hooked_slash(mask: np.ndarray, spacing: float) -> bool:
    """八分休止：右上角起一道斜杆往左下走，上半截左边挂一个圆头，下半截只剩斜杆。滑音斜线上半截左边是空的。"""
    half = mask.shape[0] // 2
    if not mask[:half, : max(1, int(round(0.2 * mask.shape[1])))].any():
        return False
    edges = _right_edges(mask)
    # 斜杆的尖很淡，头一两行常只看得到圆头：从最靠右的那一行起往下看。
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
) -> None:
    """连音：符杠（或符头）外侧单独的一个斜体数字 3（5、6），常带一道两头下弯的括号。

    有括号时括号底下的音是一组；没有括号时取横坐标最靠近数字的 n 个音。
    数字在谱表外、离符头 1.5~5.5 个线距（在符干外头）；两边小节线旁边的小节号不算。
    """
    notes = [event for event in events if not event.rest and event.head_y is not None]
    if len(notes) < 2:
        return
    from video2score.numbers import _fit_glyph, _glyph_corr

    mask = ink.astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    thin = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, int(round(0.8 * spacing))), 1))
    )
    for index in range(1, count):
        x, y, width, height, _area = (int(value) for value in stats[index])
        if not 0.6 * spacing <= height <= 1.6 * spacing or not 0.35 * spacing <= width <= 1.2 * spacing:
            continue
        # 连音数字是瘦高的（宽不到高的八成）；和高一样宽的多是滑音斜线、别的记号。
        if width > 0.9 * height:
            continue
        cx, cy = x + width / 2.0, y + height / 2.0 + top
        # 连音数字写在谱表外；谱表里面的粗体数字是拍号。
        if lines[0] - 0.3 * spacing < y + height / 2.0 < lines[-1] + 0.3 * spacing:
            continue
        # 小节号印在谱表上方、小节线旁边（左边是本小节的号，可能往右排到 5.5 个线距；右边露出下一小节的号）。
        above = y + height / 2.0 < lines[0]
        if above and (cx < bars[0] + 5.5 * spacing or cx > bars[1] - 2.5 * spacing):
            continue
        # 行首小节的号排在谱号、调号后面，离小节线可能十来个线距。连音数字只有一位：左右紧挨着一样高、不比数字宽的块，是小节号的一位（连音括号也一样高，但宽得多）；
        # 段落名里的字母大一号、宽到 1.8 个线距，墨占外框四成以上（括号只有细细的一横一竖）。
        if above and any(
            other != index
            and 0.6 * spacing <= stats[other, 3] <= 1.8 * spacing
            and (stats[other, 2] <= 1.2 * spacing or (stats[other, 2] <= 1.8 * spacing and stats[other, 4] >= 0.4 * stats[other, 2] * stats[other, 3]))
            and abs(stats[other, 1] + stats[other, 3] / 2.0 - (y + height / 2.0)) < 0.3 * spacing
            and min(abs(int(stats[other, 0]) - (x + width)), abs(x - int(stats[other, 0] + stats[other, 2]))) < 0.6 * spacing
            for other in range(1, count)
        ):
            continue
        # 左右 3 个线距内有一个音的符头离它 1.5~5.5 个线距就行；但正底下（1 个线距内）有符头贴着它的不算
        # （那是别的记号）。旁边一组符干朝下的音，符头可能就在数字斜下方，不能拿最近的那个一票否决。
        around = [(abs(note.x - cx), abs(cy - (note.head_y or cy))) for note in notes if abs(note.x - cx) < 3 * spacing]
        # 很低（或很高）的音符干长，数字在符干头外面、离符头远：这时按符干头量，0.5~4 个线距（符干头在谱表里时，GP 把括号抬到谱表外）。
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
        clear = label in "356" and score >= 0.6 and score - ranked[1][1] >= 0.05
        # 粗斜体的 3 和模板差得远：正对着三个只互相连着符杠、一样长的音的正中时，分数放低一点。
        clear = clear or (label == "3" and score >= 0.5 and score - ranked[1][1] >= 0.05 and _beamed_triple(events, cx, spacing))
        # 弧线上方的 H、P：弧线像括号，字母左边有一道贯通字高的竖笔，3、5、6 都没有。
        if not clear and (span is None or (labels[y : y + height, x : x + max(2, int(0.35 * width))] == index).mean(axis=0).max() >= 0.9):
            continue
        if span is None and above and _number_like(mask, notes, x, y, width, height, spacing):
            continue
        # 两边有括号时，数字认不清也当 3（斜体的 3 和模板差得远）。
        number = int(label) if clear else 3
        if span is not None:
            group = [event for event in events if span[0] - 0.4 * spacing <= event.x <= span[1] + 0.4 * spacing]
        else:
            group = _nearest_run(events, cx, number)
            pair = _nearest_run(events, cx, 2)
            # 三连音不一定是三个音（四分加八分）：凑出来的三个加起来不是三份、正对着数字的两个是，就取这两个。
            if number == 3 and sum(event.duration for event in group).numerator != 3 and _two_to_one(pair):
                group = pair
        group = [event for event in group if event.tuplet is None]
        if len(group) < 2:
            continue
        _mark_tuplet(group, number)


def _bracketed_tuplets(image: np.ndarray, staff: Staff5, events: list[Event], bars: tuple[int, int], bottom: int) -> None:
    """带括号的连音再找一遍，补 _apply_tuplets 漏的：括号管着休止符时 GP 把它抬到谱表上方五六个线距（读图窗口只到 4 个）；
    字号小时斜体数字的细笔画断成几截，按连通块凑不成一个数字。只认两头都有弯钩、钩子朝谱表的括号；已经算进连音的不动。"""
    if len(events) < 2 or all(event.rest for event in events):
        return
    from video2score.numbers import _fit_glyph, _glyph_corr

    spacing = staff.spacing
    roof = max(0, int(staff.top - 6.5 * spacing))
    ink = _without_shadows((255 - image[roof:bottom]).astype(np.int16), spacing)
    lines = [line - roof for line in staff.lines]
    mask = _without_staff_lines(ink, lines, spacing).astype(np.uint8)
    thin = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, int(round(0.8 * spacing))), 1)))
    count, labels, stats = clusters(mask, gap=max(1, int(round(0.07 * spacing))))
    for index in range(1, count):
        # clusters 的外框连膨胀的那一圈也算在内，量准要重新收紧。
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
        # 右端对着最后一个音的符干：符干朝下时符头中心还要往右半个多线距。
        group = [event for event in events if span[0] - 0.4 * spacing <= event.x <= span[1] + 0.7 * spacing]
        if len(group) < 2 or all(event.rest for event in group) or any(event.tuplet for event in group):
            continue
        canvas = _fit_glyph(labels[y : y + height, x : x + width] == index)
        scores: dict[str, float] = {}
        for label, template in _tuplet_bank():
            scores[label] = max(scores.get(label, -1.0), _glyph_corr(canvas, template))
        (label, score), (second, runner) = sorted(scores.items(), key=lambda item: -item[1])[:2]
        # 谱表上面的背景画、文字也凑得出两截横线加弯钩：数字要认得清；认不清（顶上被图边切掉一点）时，
        # 3 排在前两名、括号底下的时值加起来又正好是三份，才当 3。
        if label in "356" and score >= 0.6 and score - runner >= 0.05:
            _mark_tuplet(group, int(label))
        elif "3" in (label, second) and sum((event.duration for event in group), Fraction(0)).numerator == 3:
            _mark_tuplet(group, 3)


def _hooked(mask: np.ndarray, x: int, y: int, height: int, above: bool, spacing: float) -> bool:
    """括号的这一头有没有朝谱表弯的短钩（0.3~1.2 个线距长）。"""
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
    """谱表上方、没括号的数字像不像行首的小节号（排在谱号、调号后面，小节线旁的排除管不到）：
    左右 0.6 个线距内有半个字高以上的墨（多位号的另一位，抹线、去阴影常把它拆成几块，按连通块认不出来）；
    或者离最近的有符干的音超过 1.2 个线距（没括号的连音数字正对着一组音的中间那根符干；一组只有四分加八分两个音时，对着两个音的正中）。"""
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
    """x 正对着三个一样长、只互相连着符杠的音的正中。"""
    group = _nearest_run(events, x, 3)
    if not group or any(event.rest or not event.beams or event.stem is None for event in group) or len({event.duration for event in group}) > 1:
        return False
    first = next(index for index, event in enumerate(events) if event is group[0])
    alone = (first == 0 or not events[first - 1].beam_next) and not group[2].beam_next
    return alone and bool(group[0].beam_next and group[1].beam_next) and abs((group[0].stem[0] + group[2].stem[0]) / 2.0 - x) <= 0.6 * spacing


def _two_to_one(pair: list[Event]) -> bool:
    """两个音正好一长一短、二比一（都不带附点）：凑成一组三连音的四分加八分。"""
    durations = sorted(event.duration for event in pair)
    return len(pair) == 2 and durations[1] == 2 * durations[0] and durations[0].numerator == 1


def _stem_end(note: Event, top: int) -> tuple[float, bool]:
    """符干不连符头的那一头的 y（整图坐标），以及符干是不是朝上。"""
    _x, y0, y1 = note.stem
    return (y0 if note.stem_up else y1) + top, bool(note.stem_up)


def _bracket(mask: np.ndarray, thin: np.ndarray, x0: int, x1: int, y: int, height: int, spacing: float) -> tuple[int, int] | None:
    """数字左右同一高度上的细横线：连音括号。返回括号的左右端。
    音一个比一个高时括号画成斜的，每行只剩短短一截，thin（只留长横线的图）里断开：到头以后在 mask（原来的墨）上顺着细线接着走。"""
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
    """从括号线上的第 x 列起，朝 step 方向顺着细线走，走到断开或碰上竖笔（括号的弯头、符干）为止。
    每列最多上下移一行；平的那一小截会跟着谱线一起抹掉，断开不到一个线距、高低差不到四分之一个线距的接着走。"""
    row = top + int(np.flatnonzero(band[:, x])[0])
    limit = max(2, int(round(0.3 * spacing)))
    corner = mask[max(0, row - limit) : row + limit + 1, max(0, min(x, x - 2 * step)) : max(x, x - 2 * step) + 1]
    if corner.sum(axis=0).max() > limit:
        # 起点已经到弯头了：别跳到紧挨着的下一个括号上去。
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
    """横坐标以 x 为中心的连续 number 个事件。"""
    if len(events) < number:
        return []
    best = min(range(len(events) - number + 1), key=lambda start: abs(np.mean([e.x for e in events[start : start + number]]) - x))
    return events[best : best + number]


@lru_cache(maxsize=1)
def _tuplet_bank() -> tuple[tuple[str, np.ndarray], ...]:
    """连音数字多用斜体：普通数字模板加上几种斜体字体。用冻结的（resources/glyphs.npz），没有才用本机字体现画。"""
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
    """TAB 上有音、五线谱上没认出符头时（X 形的闷音符头、被背景盖住的符头），看同一位置有没有符干。

    有就按符干两头数到的符杠、符尾定时值（不知道符头在哪头，两头都数，取多的）。符头小一号的是装饰音，时值 0。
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
    # TAB 数字和符干一般错开不到 0.8 个线距；粗体的 X 宽，能到 1 个。
    stems = [stem for stem in all_stems if abs(stem[0] - x) <= 0.8 * spacing] or [stem for stem in all_stems if abs(stem[0] - x) <= spacing]
    # 有碰着谱表的，就不看整根在谱表上方的：那是和弦名、段落名的竖笔。
    stems = [stem for stem in stems if stem[2] > lines[0]] or stems
    if not stems:
        return None
    stem_x, y0, y1 = min(stems, key=lambda stem: abs(stem[0] - x))
    if below < 5.5 and y1 >= bottom - top - 1 - 0.3 * spacing and bottom < min(image.shape[0], int(limit[1]) if limit is not None else image.shape[0]):
        # 朝下的长符干伸出了窗口，两道符杠会被切掉一道：下面放宽 1.5 个线距再看（和 read_staff_rhythm 一样）。
        return stem_event(image, staff, bars, x, limit, below=5.5)
    y0, y1 = _past_beam_gap(ink, stem_x, y0, -1, spacing), _past_beam_gap(ink, stem_x, y1, 1, spacing)
    up, down = _count_beams(crisp, stem_x, y0, True, spacing), _count_beams(crisp, stem_x, y1, False, spacing)
    if y0 == 0 and down and _beam_to_neighbor(no_lines, all_stems, (stem_x, y0, y1), spacing):
        # 符干伸出窗口上沿、下头有符杠连着旁边：符头在画面外（很高的音）。高度不知道，不拿窗口边当符头去和品位核对。
        return Event(x=float(stem_x), duration=BASE.get(min(down, 3), Fraction(1, 4)), beams=down, stem_up=False, stem=(stem_x, top, y1 + top))
    line_rows = _line_rows(ink.shape[0], lines, spacing)
    low_x, high_x = (_x_shaped(ink, line_rows, stem_x + side * 0.6 * spacing, end - side * 0.25 * spacing, spacing) for side, end in ((-1, y1), (1, y0)))
    if low_x != high_x:
        # 看得清哪头是 X，符头就在那头，符杠只数另一头。
        head_y = _x_head_center(no_lines, stem_x, y1 if low_x else y0, low_x, spacing)
        if head_y is None:
            head_y = float(y1 + 0.5 * spacing if low_x else y0 - 0.5 * spacing)
        beams = _count_beams(crisp, stem_x, y0 if low_x else y1, low_x, spacing, head_y=head_y)
        dots = _dots(ink, stem_x + (-0.55 if low_x else 0.55) * spacing, head_y, spacing, lines)
        # 自由端连着旁边符干的是符杠，不是单独一道符尾。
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
    # 符杠在哪一头，符头就在另一头（X 形闷音符头的高度要用来推品位）。X 的符干接在它的尖上，离中心还有半个线距。
    reach = 0.5 * spacing
    # 上头一道符尾都没有、下头只数到一道，而下头符干左边量得出 X 大小的符头、上头量不出：这一道是 X 的斜臂，
    # 是四分音符、符头在下头。别的情况不归这条管（上头右边可能是符尾，下头左边可能是小节号）。
    # 下头那一道连到旁边另一根符干的下头，是斜符杠（符头在上头、可能被截在图外），也不归这条管。
    if up == 0 and down == 1 and not _beam_to_neighbor(no_lines, all_stems, (stem_x, y0, y1), spacing):
        low_head = _x_head_center(no_lines, stem_x, y1, True, spacing)
        if low_head is not None and _x_head_center(no_lines, stem_x, y0, False, spacing) is None:
            return Event(x=float(stem_x), duration=Fraction(1, 4), beams=0, head_y=low_head + top, stem_up=True)
    # 两头都数到了：粗体的 X 两条斜臂也像符杠。只有一头量得出 X 大小的符头时，符头就在那头，只数另一头。
    # 下头连着旁边符干的是符杠，符头不会在下头（同上）。
    if up and down:
        low_head = _x_head_center(no_lines, stem_x, y1, True, spacing)
        high_head = _x_head_center(no_lines, stem_x, y0, False, spacing)
        if low_head is not None and _beam_to_neighbor(no_lines, all_stems, (stem_x, y0, y1), spacing):
            low_head = None
        if (low_head is None) != (high_head is None):
            up, down = (up, 0) if high_head is None else (0, down)
            beams = max(up, down)
    if (up == 0) != (down == 0) and y1 - y0 >= 3.0 * spacing:
        # 只有一头数到符杠，另一头却什么都没画：数到的那一坨是普通的实心符头（有的软件只在 TAB 上画 X），是四分音符。
        # 符干不到 3 个线距长的，可能是在画面边上切断了，符杠在外面，不下结论。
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
        # 没有符杠符尾（四分音符）：X 符头那头，符干两侧的墨比另一头多得多。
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
            # 细笔画的 X 墨不够多：墨多的那头恰好量得出 X 大小的符头、另一头量不出，符头就在那头。
            low_head = _x_head_center(no_lines, stem_x, y1, True, spacing)
            high_head = _x_head_center(no_lines, stem_x, y0, False, spacing)
            head_y, stem_up = None, None
            if not beams and low > high and low_head is not None and high_head is None:
                head_y, stem_up = low_head + top, True
            elif not beams and high > low and high_head is not None and low_head is None:
                head_y, stem_up = high_head + top, False
    if stem_up is not None:
        # 符干常顺着 X 的一条斜臂多走一截，"末端 + 半个线距"会偏低（偏高）小半格：能量到 X 本身就用它上下两端的中点。
        measured = _x_head_center(no_lines, stem_x, y1 if stem_up else y0, stem_up, spacing)
        if measured is not None:
            head_y = measured + top
    return Event(x=float(stem_x), duration=BASE.get(min(beams, 3), Fraction(1, 4)), beams=beams, head_y=head_y, stem_up=stem_up, stem=(stem_x, y0 + top, y1 + top))


def _past_beam_gap(ink: np.ndarray, x: int, end: int, step: int, spacing: float) -> int:
    """符干在两道符杠中间的白缝里淡掉一两行时，找到的末端停在里面那道上：末端里外两边都是符杠（左右各 0.35 个线距
    那两列至少一列是 0.3～0.7 个线距厚的墨）、中间只隔 0.35 个线距以内，就移到外面那道的外沿。step：1 往下，-1 往上。"""
    # 符干常落在两列像素之间，各淡一半：左右各看一列。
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
    """符干下头和旁边（8 个线距内）另一根符干的下头之间，几乎每一列都有墨贴着两端连线：一道符杠把它们连着。"""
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
    """(x, y) 这个符头左右一个线距内有没有符干：从它往上或往下、两个线距长的竖笔。"""
    patch = ink[max(0, int(y - 3.0 * spacing)) : int(y + 3.0 * spacing), max(0, int(x - spacing)) : int(x + spacing) + 1]
    return any(_longest_true_run(column) >= 2.0 * spacing for column in patch.T)


def whole_event(
    image: np.ndarray,
    staff: Staff5,
    x: float,
    limit: tuple[float, float] | None = None,
) -> Event | None:
    """TAB 上有音、同一位置也没有符干时，找没有符干的空心椭圆：全音符（闷音的全音符是没有符干的 X）。

    全音符两侧粗、中间有洞，谱线常从洞里穿过，按洞找不到；和 _hollow_heads_on_stems 一样按椭圆环量。
    实心符头环里是满的，只有 0.6~0.7 分。
    """
    spacing = staff.spacing
    top = int(max(0, staff.top - 4.0 * spacing))
    bottom = int(min(image.shape[0], staff.bottom + 4.0 * spacing))
    if limit is not None:
        top = max(top, int(limit[0]))
        bottom = min(bottom, int(limit[1]))
    if bottom <= top:
        return None
    ink = (255 - image[top:bottom]) >= 110
    if any(not hollow and abs(head_x - x) <= 0.5 * spacing for head_x, _y, hollow in _noteheads(ink, spacing, 0, ink.shape[1])):
        # 这儿有个实心符头：符干太虚没找到，不是全音符。
        return None
    # 环里只算接近纯黑的墨：谱带压在视频画面上时，全音符的空心里透出来的是中灰的背景，符头本身是黑的。
    black = (255 - image[top:bottom]) >= 170
    lines = [line - top for line in staff.lines]
    # 谱线发虚时上下两道粗谱线夹着一截竖笔也像个环：先把谱线去掉。
    ink = _without_soft_lines(ink, (255 - image[top:bottom]).astype(np.int16), lines, spacing)
    grown = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    line_rows = _line_rows(ink.shape[0], lines, spacing)
    best: tuple[float, float, float] | None = None
    # 符头中心落在线上或间里：每半个线距一档，上下各留三条加线。TAB 数字和符头可能错开大半个线距。
    for step in range(-7, 16):
        cy = staff.top + 0.5 * step * spacing - top
        for dx in np.arange(-0.9, 0.91, 0.1):
            score = _ring_score(ink, grown, line_rows, x + dx * spacing, cy, spacing, black, floor=0.85)
            if score is None or (best is not None and score <= best[0]):
                continue
            # 离谱两条半加线以外的，加线要一条不缺（谱上方的字母、小圈也像个环），旁边也没有符干（顶在图边上、切掉一截的符头）。
            if -5 < step < 13 or _ledgered(ink, (x + dx * spacing, cy, True), lines, spacing) and not _beside_stem(ink, x + dx * spacing, cy, spacing):
                best = (score, x + dx * spacing, cy)
    if best is None or best[0] < 0.85:
        # 没有符干的 X（TAB 上是 ⊗）：闷音的全音符。这种 X 笔画细，画得淡；深浅两个门槛下都是 X 才算，不然是背景里的纹路。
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
    """符干、全音符都没找到时，看是不是虚线符干（覆盖层里另一声部的音常这样画）。

    只把 x 左右 1.2 个线距内的列、去掉谱线后竖着闭合（补上不到 0.8 个线距的缺口；带着谱线闭合会把线和旁边的墨连成一片），
    补出来的墨加回原图，再按 stem_event 找一次。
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
    """符头（中心 x、y）左边紧挨着有没有临时升降号：抹掉谱线后，中心在符头左边 1~2.2 个线距、上下和符头对齐的一块，
    高 1.4~3.2 个线距、宽 0.4~1.2 个线距。休止符、别的音的符头和符干不和它一样高，或者宽窄不对。
    竖笔细得发灰没过门槛时，剩下两道粗横笔：左右对齐、一上一下隔着符头中心。"""
    spacing = staff.spacing
    x0, x1 = max(0, int(x - 3.0 * spacing)), max(0, int(x - 0.45 * spacing))
    y0, y1 = max(0, int(y - 2.5 * spacing)), int(y + 2.5 * spacing)
    ink = (255 - image[y0:y1, x0:x1]) >= 110
    if ink.size == 0:
        return False
    strokes = _without_staff_lines(ink, [line - y0 for line in staff.lines], spacing).astype(np.uint8)
    strokes = cv2.morphologyEx(strokes, cv2.MORPH_CLOSE, np.ones((max(3, int(round(0.25 * spacing))), 1), np.uint8))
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
    """五线谱上方的延长记号：一道拱形（宽 1.5~2.8、高 0.8~1.6 个线距、里面是空的）底下正中一个小圆点。返回横坐标。"""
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

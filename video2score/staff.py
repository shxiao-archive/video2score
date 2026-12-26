"""找谱行：等距长横线、谱类、横向起止和小节线。"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


# 五线谱最下一条线到它下面 TAB（线距更大的那组）最上一条线，最远这么多个五线谱线距：横向滚动谱常把 TAB 放得很远。
_TAB_APART = 12.0


@dataclass(frozen=True)
class Staff:
    """一组等距谱线。lines 是每条线的 y，按从上到下。"""

    lines: tuple[float, ...]
    spacing: float
    left: int
    right: int
    # 五弦贝斯的 TAB 也是 5 条线：和五线谱配成一行时由 find_systems 标出来。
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
        """五条线是五线谱（五弦 TAB 另外标出），四条、六条、七条是 TAB。"""
        return "staff" if self.count == 5 and not self.tab_hint else "tab"


@dataclass(frozen=True)
class System:
    """一行谱。五线谱和紧贴着的 TAB 算同一行，小节线按 TAB 那组切。"""

    staves: tuple[Staff, ...]
    bars: tuple[int, ...]
    # 当边界用的谱面框右沿（谱行在框外接着）。贴着它的那一格是截断的，见 _with_line_ends。
    edge: int | None = None
    # 画面下沿只露出这一行的上半截：staves 是按完整的行补齐的，下面几条线在画面外（measures._cut_row）。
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
        """staff、tab 或 staff+tab。"""
        kinds = sorted({staff.kind for staff in self.staves}, key=("staff", "tab").index)
        return "+".join(kinds)

    @property
    def layout(self) -> tuple[tuple[int, float], ...]:
        """每组谱线的线数和相对第一条线的偏移（按线距计）。同一首谱的行都一样。"""
        base = self.top
        spacing = self.spacing
        return tuple(
            (staff.count, round((staff.top - base) / spacing, 1), staff.kind) for staff in self.staves
        )


def find_staves(gray: np.ndarray, cover: float = 0.40) -> list[Staff]:
    """先收六条，再收五条、四条等距长线。cover 见 line_centers。"""
    height, width = gray.shape
    # line_centers 也要这张图：算一次传进去。太小的图 line_centers 直接返回空，不用算。
    thin = _thin_dark(gray) if width >= 16 and height >= 16 else None
    centers = line_centers(gray, cover, thin)
    if len(centers) < 4:
        return []
    # 每条线这一行（上下各多看一行）里细横线占多少、最长的一段有多长。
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
            # 一头是一排加线的：六条的不要（会把五线谱吃掉，当成六弦 TAB），五条、四条的排到后面，
            # 让错开一条、不带这排加线的那组先挑（真的弦线被品位数字截得很碎时，没有别的组和它抢，照样收）。
            # 门槛放低时（整页视图），五线谱上下一排高度一样的符杠也能凑成一"条线"，刚好离它一个线距，
            # 比别的线稀得多（不到中间几条的四成）：同样处理，不然和真的五条一样匀，平手时会选错开一条的。
            group_extents = extents[start : start + count]
            middle = float(np.median([fraction for fraction, _longest in group_extents[1:-1]]))
            doubtful = _ledger_end(group_extents, median) or min(group_extents[0][0], group_extents[-1][0]) < 0.4 * middle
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
    # 五线谱中间一条线被一排密集的符头、符杠压住，细线不够 cover，只剩四条、中间空出两个线距：
    # 放低门槛在空当正中找到这条线，就补成五条。只补夹在中间的，不补两头（那是加线的位置）。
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
    for index, (upper, lower) in enumerate(zip(found, found[1:])):
        spacing = (upper[-1] - upper[0]) / (len(upper) - 1)
        if len(upper) != 4 or lower[0] - upper[-1] > _TAB_APART * spacing or (lower[-1] - lower[0]) / (len(lower) - 1) < 1.15 * spacing:
            continue
        # 下面紧挨着线距更大的 TAB，上面只能是五线谱：最上或最下那条被延音弧、音符压得稍低于 cover（横向滚动谱滚到结尾，
        # 谱线只剩画面宽的四成时常见），放低门槛在两头找回来。加线比真谱线稀得多，不算。
        if faint is None:
            faint = line_centers(gray, cover * 0.75, thin)
        dense = 0.75 * float(np.median([_row_extent(thin, y)[0] for y in upper]))

        def at_end(y: float) -> bool:
            return min(abs(y - (upper[0] - spacing)), abs(y - (upper[-1] + spacing))) <= max(2.0, 0.2 * spacing)

        ends = [(_row_extent(thin, y)[0], y) for y in faint if at_end(y) and _row_extent(thin, y)[0] >= dense]
        if not ends:
            # 满屏一样的密集音，符杠一路压在最下（最上）那条线上，细线只露出两三成：这一行不是细线就是符杠的黑墨，几乎没有空白。
            # 加线那一行中间全是空白，不会混进来。
            ends = [(filled, y) for y in line_centers(gray, cover * 0.5, thin) if at_end(y) and (filled := _row_filled(gray, thin, y)) >= 0.9]
        if ends:
            found[index] = tuple(sorted(upper + (max(ends)[1],)))
    for index, (upper, lower) in enumerate(zip(found, found[1:])):
        # 下面紧挨着一组线距明显更大的（TAB，尺度同 _mark_five_string_tab），上面这组只能是五线谱：
        # 六条里有一头是离它正好一个线距的一排符杠，去掉稀的那一头。
        spacing = (upper[-1] - upper[0]) / (len(upper) - 1)
        if len(upper) == 6 and lower[0] - upper[-1] <= _TAB_APART * spacing and (lower[-1] - lower[0]) / (len(lower) - 1) >= 1.15 * spacing:
            found[index] = upper[1:] if _row_extent(thin, upper[0])[0] < _row_extent(thin, upper[-1])[0] else upper[:-1]
    staves: list[Staff] = []
    for lines in found:
        spacing = (lines[-1] - lines[0]) / (len(lines) - 1)
        left, right = _line_extent(thin, lines, spacing)
        staves.append(Staff(lines=lines, spacing=spacing, left=left, right=right))
    return staves


def _row_extent(thin: np.ndarray, y: float) -> tuple[float, int]:
    """这一行细横线占的比例，和最长的一段（隔一两个像素的缺口不算断）。"""
    row = int(round(y))
    line = thin[max(0, row - 1) : row + 2].any(axis=0).astype(np.uint8)
    line = cv2.morphologyEx(line[None, :], cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))[0]
    edges = np.diff(np.concatenate(([0], line.astype(np.int8), [0])))
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return float(line.mean()), int(lengths.max()) if lengths.size else 0


def _row_filled(gray: np.ndarray, thin: np.ndarray, y: float) -> float:
    """这一行里细横线和黑墨（符杠）一共占多少。"""
    rows = slice(max(0, int(round(y)) - 1), int(round(y)) + 2)
    return float((thin[rows].any(axis=0) | (gray[rows].min(axis=0) < 110)).mean())


def _wedged(centers: list[float], extents: list[tuple[float, int]], index: int) -> bool:
    """夹在两条谱线之间的假线（一排同高的符杠）：比上下两条都稀，而且不算它时，跨过它前后至少四条线等距。
    留着它，等距的一组就被隔断，五线谱只剩四条。"""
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
    """最上或最下那条"线"像一排加线：低音区密集的音，每个符头底下一小段加线，连起来也能占一行的四成多。
    加线一段只有符头那么宽（两个线距上下），这一行也比中间几条线稀。真的弦线被一排品位数字截断时也稀、段也可能短，
    所以这只是个嫌疑，由 find_staves 决定怎么用。"""
    middle = float(np.median([fraction for fraction, _longest in cover[1:-1]]))
    return any(fraction < 0.75 * middle and longest < 2.5 * spacing for fraction, longest in (cover[0], cover[-1]))


def find_systems(
    rgb: np.ndarray,
    cover: float = 0.40,
    gray: np.ndarray | None = None,
    color: np.ndarray | None = None,
    open_end: bool = False,
) -> list[System]:
    """把谱线组配成谱行，并找每行的小节线。cover 见 line_centers。
    gray、color：调用方已经算好的这张图的灰度和 chroma（不给就自己算）。
    open_end：谱线一直延到图的右边时，右沿也当边界（截断的一格），见 _with_line_ends。"""
    if gray is None:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    staves = _mark_five_string_tab(find_staves(gray, cover))
    if not staves:
        return []
    # 细竖线图：小节线墨迹、虚线小节线、光标判断都用它，整张只算一次。
    columns3 = _thin_dark(gray, axis=1)
    ink = bar_ink(rgb, gray, staves, columns3, color)

    def staff_bars(staff: Staff) -> tuple[list[int], list[int]]:
        """贯穿八成半和贯穿一半的两份候选。深浅、色调是一根一根线单独判断的，两份的并集判断一次再分开。"""
        full = strong_bars(ink, staff.top, staff.bottom, 0.85)
        part = strong_bars(ink, staff.top, staff.bottom, 0.5)
        kept = set(_line_coloured(rgb, gray, staff, _dark_bars(gray, staff, sorted(set(full) | set(part)))))
        return [x for x in full if x in kept], [x for x in part if x in kept]

    found_bars = [staff_bars(staff) for staff in staves]
    bars = [full for full, _part in found_bars]
    # 配对那一组上已经有整根的线时，别的组上贯穿一半就够：画面角上固定的半透明水印会盖掉五线谱上的一截小节线。
    partial = [part for _full, part in found_bars]
    systems: list[System] = []
    for members in _system_groups(staves, bars):
        chosen = [staves[index] for index in members]
        tab = [index for index in members if staves[index].kind == "tab"]
        bar_index = tab[0] if tab else members[0]
        # 五线谱和 TAB 之间的空当里，小节线可以断开。每组谱线上都有线才算。
        # 只穿过五线谱的符干、只穿过 TAB 的符干都不算。
        # 候选不只看 TAB：水印盖掉 TAB 顶上一两格时 TAB 上没有整根的线，这时靠别的组上整根的线，TAB 上贯穿一半就够。
        def crosses_all(x: int, lines: list[list[int]]) -> bool:
            return all(any(abs(x - other) <= 5 for other in lines[index]) for index in members)

        loose = [full + part for full, part in zip(bars, partial)]
        found = [x for x in bars[bar_index] if crosses_all(x, loose)]
        if len(members) >= 2:
            # 水印盖掉 TAB 顶上一两格：别的组上整根都在，TAB 上下面六成连着。谱渐隐成实拍画面时，线是东断一截西断一截，不算。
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
            # 粗细几条线的反复线、终止线在线距大的 TAB 上隔得开，没并成一条，哪条都对不上五线谱上并好的那条：取正中再对一次。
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
            # 虚线小节线（GP 的自由节拍段落）：五线谱和 TAB 上都在同一列才算，符干不会伸进 TAB。
            # 播放光标是一道彩色细竖线，压在背景上看着也是断断续续的：和实线小节线一样按色调筛掉。
            dashed = [_line_coloured(rgb, gray, staves[index], _dashed_bars(gray, staves[index], columns3)) for index in members]
            # 五线谱和 TAB 中间那段空当里也有这道细线的，是从上到下贯穿谱带的播放光标，不是虚线小节线。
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
            found.sort()
        if found:
            found = [_beside_outline(ink, chosen, x) for x in found]
            # 播放光标从上到下贯穿整条谱带，小节线只画在谱线之间：最上面一条线往上、最下面一条线往下都还连着的是光标。
            found = [x for x in found if not _through_band(columns3, gray, chosen, x)]
            found = [bar for x in found if (bar := _beside_box(rgb, gray, chosen, x)) is not None]
        system = System(staves=tuple(chosen), bars=tuple(found))
        systems.append(_with_line_ends(system, gray, open_end))
    return systems


def _through_band(thin: np.ndarray, gray: np.ndarray, staves: list[Staff], x: int) -> bool:
    """x 处的竖线伸出谱线组上下各两个线距（上面是小节号那一带，下面是符干那一带）。
    被画面边切掉一截的只看露出来的，露不到 0.9 个线距的不下结论。
    谱带下沿离谱线不到两个线距时，光标到带边就停：上面伸足了的，下面从谱线起连着伸出 0.9 个线距就算。
    伸出去的那段被符头、加线盖住几行的照样算连着，但至少三成的行要看得见细线本身。
    谱线之间那段比伸在外面的黑得多：光标正压在小节线上，小节线还在；双小节线合并后 x 在两条线中间，所以看到左右 7 像素。
    左右两边底色差得多的是谱面框、纸的边，不是光标。"""
    first = min(staves, key=lambda staff: staff.top)
    last = max(staves, key=lambda staff: staff.bottom)
    spans = (
        (first.top - 2.5 * first.spacing, first.top - 0.5 * first.spacing),
        (last.bottom + 0.5 * last.spacing, last.bottom + 2.5 * last.spacing),
    )
    columns = slice(max(0, x - 7), x + 8)
    outside = []
    for below, (low, high) in enumerate(spans):
        y0, y1 = max(0, int(round(low))), min(thin.shape[0], int(round(high)))
        if y1 - y0 < 0.9 * first.spacing:
            return False
        line = thin[y0:y1, max(0, x - 2) : x + 3].any(axis=1)
        covered = gray[y0:y1, max(0, x - 1) : x + 2].max(axis=1) < 140
        if line.mean() < 0.3 or (line | covered).mean() < 0.8:
            if not below:
                return False
            # 从最下面一条线下面 3 行（躲开线本身）数到第一处断开。
            y0 = int(round(last.bottom)) + 3
            line = thin[y0:y1, max(0, x - 2) : x + 3].any(axis=1)
            y1 = y0 + (len(line) if line.all() else int(np.argmin(line)))
            if y1 - y0 < 0.9 * first.spacing:
                return False
            line = line[: y1 - y0]
        # 只看露出细线的那几行：符头盖住的几行两边、线上都是符头的墨。
        shown = gray[y0:y1][line]
        left, right = shown[:, max(0, x - 12) : max(1, x - 5)], shown[:, x + 6 : x + 13]
        if right.size and abs(float(np.median(left)) - float(np.median(right))) > 40:
            return False
        outside.append(shown[:, columns].min(axis=1))
    rows = [row for staff in staves for row in range(int(staff.top) + 1, int(staff.bottom)) if all(abs(row - line) > 2 for line in staff.lines)]
    return not rows or float(np.median(gray[rows, columns].min(axis=1))) >= float(np.median(np.concatenate(outside))) - 40


def _beside_outline(ink: np.ndarray, staves: list[Staff], x: int) -> int:
    """x 处并成一条的几道竖线里去掉播放位置的描边框（框住正在弹的那一小节），返回小节线的位置。
    小节线只画在谱线之间；框边上下都伸出谱线，紧贴在小节线里侧。两条取了中间，框每走一格小节就挪几像素，
    画面没动也像换了一页。没有伸出去的、或者全都伸出去的（光标正压在小节线上），x 不变。"""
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
    """x 处的竖线去掉播放位置的半透明色框（罩住正在弹的那个音）的描边以后，小节线在哪；只是描边就返回 None。
    描边：竖线一侧染了色、另一侧没有，竖线本身比谱线浅得多。罩住整小节的高亮，边上就是小节线，和染了色的那一侧的谱线一样黑。
    描边紧挨着小节线时，两条会当成双小节线并在一起、取了中间：留下黑的那条。每组谱线上都是描边才算。"""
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
            # x 自己就是黑线的不挪：旁边挨着的光标也可能够黑。
            return x if np.abs(dark - 8).min() <= 1 else x - 8 + int(round((dark[0] + dark[-1]) / 2))
    return None


def _dashed_bars(gray: np.ndarray, staff: Staff, columns3: np.ndarray | None = None) -> list[int]:
    """贯穿这组谱线的细虚线：只看谱线之间的那些行（谱线行左右都是黑的，量不出竖线），
    墨占两成半到八成、断成三段以上（实线的小节线、符干都是一整段）。columns3：整张的 _thin_dark(gray, axis=1)，给了就不重算。"""
    top, bottom = int(round(staff.top)), int(round(staff.bottom))
    if bottom - top < 8:
        return []
    rows = [row for row in range(top, bottom + 1) if all(abs(row - line) > 2 for line in staff.lines)]
    if not rows:
        return []
    thin = _thin_dark(gray, axis=1) if columns3 is None else columns3
    band = thin[rows, staff.left : staff.right] & (gray[rows, staff.left : staff.right] < 160)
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
    # 每个间里各量一遍：虚线在每个间里都是断断续续的；符干、TAB 上的 1 在它占的那一两个间里是满的、别的间里没有。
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
        # 虚线贯穿每个间：哪个间整个是满的（带符尾的符干）或一点没有（TAB 上的 1 只占一两个间）都不是。
        if any(space and not 0.05 < float(column[space].mean()) < 0.95 for space in spaces):
            continue
        # 虚线小节线是孤零零的一道细线：左右隔几个像素就是空的。谱号、TAB 谱号字母（T、A、B 的竖笔）旁边都有墨。
        side = [column for offset in range(3, 7) for column in (group[0] - offset, group[-1] + offset) if 0 <= column < band.shape[1]]
        if side and float(band[:, side].mean()) > 0.08:
            continue
        found.append(staff.left + int(round(sum(group) / len(group))))
    return found


def _mark_five_string_tab(staves: list[Staff]) -> list[Staff]:
    """上下紧挨着两组 5 条线、下面那组线距明显更大：下面那组是五弦贝斯的 TAB（GP 的 TAB 线距比五线谱大一半）。"""
    from dataclasses import replace

    marked = list(staves)
    ordered = sorted(range(len(marked)), key=lambda index: marked[index].top)
    for upper, lower in zip(ordered, ordered[1:]):
        a, b = marked[upper], marked[lower]
        if a.count != 5 or b.count != 5 or a.tab_hint:
            continue
        close = b.top - a.bottom <= _TAB_APART * a.spacing
        if close and b.spacing >= 1.15 * a.spacing:
            marked[lower] = replace(b, tab_hint=True)
    return marked


def _dark_bars(gray: np.ndarray, staff: Staff, bars: list[int]) -> list[int]:
    """小节线和谱线一样黑。播放光标、插画描边虽然也细，但明显更浅。"""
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
    # 双小节线合并后，中心落在两条线之间的空隙上。取附近最黑的一列。
    darkest = _window_medians(gray, between, bars).min(axis=1)
    return [x for x, level in zip(bars, darkest) if level <= limit]


def _window_medians(gray: np.ndarray, between: list[int], bars: list[int]) -> np.ndarray:
    """每条竖线 x-6..x+6 这 13 列在 between 那些行里的中位灰度，(条数, 13)，画面外的列记 inf。
    所有竖线一次算：逐条调 np.median 时小调用的开销比算本身还大（每帧每行谱都调）。"""
    width = gray.shape[1]
    xs = np.asarray(bars)[:, None] + np.arange(-6, 7)
    medians = np.median(gray[np.asarray(between)[:, None, None], np.clip(xs, 0, width - 1)], axis=0)
    medians[(xs < 0) | (xs >= width)] = np.inf
    return medians


def _line_coloured(rgb: np.ndarray, gray: np.ndarray, staff: Staff, bars: list[int]) -> list[int]:
    """小节线和谱线一个色调。播放光标（比如压在紫色高亮上的淡绿竖线）色差不大、也够深，但色调不对。

    和紧挨着它的谱线比：两边在同一层半透明高亮下面，染的色一样。只比色调（减掉三通道平均），
    不比深浅：GP 的谱线是灰的，小节线是黑的。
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
    # 竖线本身：附近最深的一列（双小节线合并后中心落在两条线之间），谱线之间那些行的中位色。
    # 只取用到的那几个像素再转浮点：整帧转一次比整个函数都慢（每帧每行谱都调）。
    columns = np.asarray(bars)[shown] - 6 + np.argmin(medians[shown], axis=1)
    bar = np.median(rgb[np.asarray(between)[:, None], columns].astype(np.float32), axis=0)
    matched = np.zeros(len(columns), bool)
    # 两侧分别比，有一侧对得上就行：行首、行尾的线外面没有谱线。
    for offsets in (np.arange(-12, -7), np.arange(8, 13)):
        sides = columns[:, None] + offsets
        whole = ((sides >= 0) & (sides < width)).all(axis=1)
        line = np.zeros_like(bar)
        found = whole.copy()
        if whole.any():
            line[whole] = _line_colours(rgb, gray, line_rows, sides[whole])
        for index in np.flatnonzero(~whole):
            # 贴着画面边的那一侧不到 5 列：逐条算。
            part = _line_colour(rgb, gray, line_rows, [int(c) for c in sides[index] if 0 <= c < width])
            if part is not None:
                line[index], found[index] = part, True
        matched |= found & (np.abs(_tint(bar) - _tint(line)).max(axis=1) <= 30)
    return [x for x, keep in zip([x for x, seen in zip(bars, shown) if seen], matched) if keep]


def _tint(colour: np.ndarray) -> np.ndarray:
    """色调：三个通道各自减掉平均值。灰色是 0。最后一维是通道，可以一次算好几个颜色。"""
    return colour - colour.mean(axis=-1, keepdims=True)


def _line_colour(colour: np.ndarray, gray: np.ndarray, line_rows: list[int], columns: list[int]) -> np.ndarray | None:
    """这几列上谱线的中位色。谱线只有一两像素粗：每条线在上下一像素里取最深的那个点。"""
    if not line_rows or not columns:
        return None
    cols = np.asarray(columns)
    samples = []
    for row in line_rows:
        rows = np.asarray([r for r in (row - 1, row, row + 1) if 0 <= r < gray.shape[0]])
        # 每列在这几行里最深的那一行（一样深取靠上的，和 argmin 一样）。
        darkest = rows[np.argmin(gray[rows[:, None], cols], axis=0)]
        samples.append(colour[darkest, cols])
    return np.median(np.concatenate(samples).astype(np.float32), axis=0)


def _line_colours(colour: np.ndarray, gray: np.ndarray, line_rows: list[int], columns: np.ndarray) -> np.ndarray:
    """_line_colour 一次算好几组列：columns 是 (组数, 列数)，每组都在画面里，返回 (组数, 3)。"""
    samples = []
    for row in line_rows:
        rows = np.asarray([r for r in (row - 1, row, row + 1) if 0 <= r < gray.shape[0]])
        darkest = rows[np.argmin(gray[rows[:, None, None], columns], axis=0)]
        samples.append(colour[darkest, columns])
    return np.median(np.concatenate(samples, axis=1).astype(np.float32), axis=1)


def _with_line_ends(system: System, gray: np.ndarray, open_end: bool = False) -> System:
    """谱线在画面里就结束时，两端就是这一行的边界，和小节线一样用。
    右端外面的底色和谱面不一样时，那是谱面框的右沿，谱行在框外接着：照样当边界（截出的那一格给追踪当参照），
    但记在 edge 里，合成小节图时有完整的观测就不用它。
    open_end：谱线一直延到图的右边（视频结尾，收尾线还在画面外）时，右沿同样当截断的边界。"""
    bars = list(system.bars)
    reach = max(6.0, system.spacing)
    ends = []
    if system.left > 3:
        ends.append(system.left)
    edge = None
    if system.right < gray.shape[1] - 3:
        ends.append(system.right - 1)
        if _frame_edge(gray, system, system.right - 1):
            edge = system.right - 1
    elif open_end:
        ends.append(system.right - 1)
        edge = system.right - 1
    for x in ends:
        if all(abs(x - bar) > reach for bar in bars):
            bars.append(x)
        elif x == edge:
            edge = None
    return System(staves=system.staves, bars=tuple(sorted(bars)), edge=edge)


# 谱线右端两侧一个线距内、谱线之间的底色，逐行中位数差这么多（灰度）就是谱面框的边，不是谱行的结尾。
_EDGE_STEP = 10.0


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
    """可能是小节线的像素：深、不带颜色、左右两侧都更亮。

    谱带后面灰色插画的竖边只有一侧亮；播放光标和高亮框是彩色的；这些都不算。
    谱线所在的几行左右也是黑的，量不出竖线，直接当作有墨。
    columns3、color：调用方算好的 _thin_dark(gray, axis=1) 和 chroma(rgb)，不给就自己算。
    """
    vertical = (_thin_dark(gray, axis=1) if columns3 is None else columns3) | _thin_dark(gray, 7, axis=1)
    # 用色差而不是 HSV 饱和度：绿高亮下面的黑线饱和度很高，色差却很小。
    # 只看比左右多出来的色差：半透明的高亮框把整片（连同里面的小节线）都染了色，线和周围一样；
    # 光标是一道细的彩色竖线，比左右两侧色重得多。
    color = chroma(rgb) if color is None else color
    around = cv2.morphologyEx(color, cv2.MORPH_OPEN, np.ones((1, 9), np.uint8))
    coloured = (cv2.subtract(color, around) >= 60).astype(np.uint8)
    ink = vertical & (gray < 140) & (coloured == 0)
    # 视频压缩把颜色抹开，彩色线最边上一列颜色淡、深浅却和线一样。真小节线黑得多，挨着光标也不会去掉。
    ink &= (cv2.dilate(coloured, np.ones((1, 3), np.uint8)) == 0) | (gray < 100)
    for staff in staves:
        for y in staff.lines:
            row = int(round(y))
            band = slice(max(0, row - 2), row + 3)
            # 这几行只看亮度，竖线穿过谱线时一样是黑的。
            ink[band] |= gray[band] < 140
    return np.where(ink, np.uint8(255), np.uint8(0))


def chroma(rgb: np.ndarray) -> np.ndarray:
    """最亮通道减最暗通道。黑白灰接近 0，彩色高亮和光标很大。"""
    red, green, blue = cv2.split(rgb)
    return cv2.subtract(cv2.max(cv2.max(red, green), blue), cv2.min(cv2.min(red, green), blue))


def level_steps(strip: np.ndarray, reach: int) -> np.ndarray:
    """横贯画面的明暗分界在哪几行：第 i 项是第 i 行到下一行。
    同一行上大多数列都朝同一个方向变亮或变暗，才是横贯的边，不是音符、数字或插画线条；
    边两侧 reach 行以外深浅还不同，房子记号、边框是一道细线，越过去又回到原来的深浅，不是边。"""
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
    """两侧都更亮的细横线。色块边缘只有一侧更亮，不收。

    谱线常被音符截成短段，不能要求一整行连续。这一行里细线像素够多（占宽度的 cover）即可。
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
    """上下 radius 行都比它亮 12 以上的像素（细横线）。axis=1：左右 radius 列都比它亮（细竖线），
    和 _thin_dark(gray.T).T 一样，只是不用转置复制。"""
    gray = np.ascontiguousarray(gray)
    # 核只有两头是 1，腐蚀取到的就是两头里较暗的那个。少建几张整图大小的临时图，时间主要花在那上面。
    kernel = np.zeros((1, 2 * radius + 1) if axis == 1 else (2 * radius + 1, 1), np.uint8)
    kernel.flat[[0, -1]] = 1
    surround = cv2.erode(gray, kernel, borderType=cv2.BORDER_REPLICATE)
    return cv2.subtract(surround, gray, dst=surround) >= 12


def _line_extent(thin: np.ndarray, lines: tuple[float, ...], spacing: float) -> tuple[int, int]:
    """谱线在这一行里从哪一列画到哪一列。多数线上都有细线才算。"""
    width = thin.shape[1]
    votes = np.zeros(width, np.int32)
    for y in lines:
        row = int(round(y))
        votes += thin[max(0, row - 1) : row + 2].any(axis=0).astype(np.int32)
    present = votes >= max(2, int(np.ceil(len(lines) * 0.6)))
    # 符头、数字会把谱线截断几像素。闭运算补上这些缺口。
    gap = max(9, int(round(spacing * 2.5)))
    closed = cv2.morphologyEx(
        present.astype(np.uint8)[None, :],
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (gap, 1)),
    )[0].astype(bool)
    columns = np.flatnonzero(closed)
    if columns.size == 0:
        return 0, width
    # 取最长的连续一段，避免页边的零星横线把范围拉宽。
    breaks = np.flatnonzero(np.diff(columns) > 1)
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [columns.size - 1]))
    best = int(np.argmax(columns[ends] - columns[starts]))
    return int(columns[starts[best]]), int(columns[ends[best]]) + 1


def _system_groups(staves: list[Staff], bars: list[list[int]]) -> list[list[int]]:
    """一根五线谱只配最近的一组 TAB。只剩 TAB 时不互相合并。"""
    partner: dict[int, int] = {}
    for index, staff in enumerate(staves):
        if staff.kind != "staff":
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
            if candidate.spacing >= 1.15 * staff.spacing and candidate.top > staff.bottom:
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


def strong_bars(ink: np.ndarray, top: float, bottom: float, cover: float = 0.85) -> list[int]:
    """几乎贯穿这一组谱线（占谱高 cover 以上）的细竖线。TAB 上这就是小节线，符干很少能铺满。"""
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
    # 实心色块会铺满很多列。粗终止线也不过谱高的四分之一。
    widest = max(4, int((y1 - y0) * 0.25))
    centers = [
        int(round(sum(group) / len(group)))
        for group in groups
        if len(group) <= widest
    ]
    merged: list[int] = []
    for center in centers:
        if merged and center - merged[-1] <= 14:
            merged[-1] = (merged[-1] + center) // 2
            continue
        merged.append(center)
    return merged


def legacy_systems(gray: np.ndarray) -> list[tuple[float, float, float, int]]:
    """(上线, 下线, 间距, 线数)。小节号读取和裁谱用这个简单形式。"""
    return [(staff.top, staff.bottom, staff.spacing, staff.count) for staff in find_staves(gray)]

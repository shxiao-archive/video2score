"""谱面上的几样记号：TAB 左边的调弦字母、第一小节上方的速度。都在清洗后的图上读（白底黑字）。

- 调弦：乐谱开头截到的那一段（measures/prefix.png）里，每条 TAB 线的高度上最靠右的那个字母（左边竖排的是乐器名）。
  字母按本机字体渲染的模板认，只在离标准调弦两个半音以内挑（Drop D 的最低弦是 D1）。
- 速度：第一小节上方"♩ = 140"：找到等号（上下两道短横），读它右边那几位数字；"♩ = c. 100" 的"约"跳过去。
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from video2score.numbers import _HOLES, _fit_glyph, _glyph_corr, _holes
from video2score.tab import _font_paths, _render, tab_bank

_LETTERS = "CDEFGAB"
_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
# 不是标准调弦的字母，要比标准的那个像这么多才换。
_SWITCH = 0.1


@lru_cache(maxsize=1)
def _letter_bank() -> tuple[tuple[str, np.ndarray], ...]:
    """调弦字母：用冻结的（resources/glyphs.npz），没有才用本机字体现画。"""
    from video2score.glyphs import frozen_bank

    return frozen_bank("letters") or _letter_bank_from_fonts()


def _letter_bank_from_fonts() -> tuple[tuple[str, np.ndarray], ...]:
    bank: list[tuple[str, np.ndarray]] = []
    for path in _font_paths():
        bank.extend(_render(path, _LETTERS))
    return tuple(bank)


def read_tuning(prefix: np.ndarray, tab_lines: list[float], standard: tuple[int, ...]) -> tuple[int, ...] | None:
    """每根弦的空弦音高（MIDI），第 1 弦（最上面那条线）在前。tab_lines 是 TAB 各线在 prefix 图里的 y。

    有一根读不出，整个不用，返回 None。
    """
    if len(tab_lines) != len(standard):
        return None
    ink = prefix < 128
    gap = (tab_lines[-1] - tab_lines[0]) / max(1, len(tab_lines) - 1)
    tuning: list[int] = []
    for y, open_string in zip(tab_lines, standard):
        found = _letter_at(ink, y, gap)
        if found is None:
            return None
        crop, alter = found
        canvas = _fit_glyph(crop)
        scores: dict[str, float] = {}
        for label, template in _letter_bank():
            scores[label] = max(scores.get(label, -1.0), _glyph_corr(canvas, template))
        # 十来个像素高的字，E 和 B、D 的相关值只差一点：只在离标准调弦两个半音以内的音里挑（降调、Drop D），
        # 标准的那个优先，别的要明显更像才换。
        options = {}
        for label, score in scores.items():
            pitch = min((12 * octave + _SEMITONES[label] + alter for octave in range(0, 9)), key=lambda value: abs(value - open_string))
            if abs(pitch - open_string) <= 2:
                options[pitch] = max(options.get(pitch, -1.0), score)
        # 带升降号时（整体降半音），标准调弦的字母降半音后是首选。
        expected = open_string + alter
        if expected not in options or options[expected] < 0.4:
            return None
        pitch = max(options, key=lambda value: options[value] - (0.0 if value == expected else _SWITCH))
        # D 和 E（Drop D 就差在这根弦上）按宽窄分：D 的圆肚让它和高差不多宽，E 窄得多。
        names = {value % 12 for value in (pitch, open_string)}
        if not alter and names == {_SEMITONES["D"], _SEMITONES["E"]}:
            wide = crop.shape[1] >= 0.95 * crop.shape[0]
            pitch = next(value for value in (pitch, open_string) if (value % 12 == _SEMITONES["D"]) == wide)
        tuning.append(pitch)
    return tuple(tuning)


def _letter_at(ink: np.ndarray, y: float, gap: float) -> tuple[np.ndarray, int] | None:
    """TAB 线 y 上、最靠右的那个字母（左边竖排的是乐器名），以及它后面的升降号（降半音调弦写成 "G♭"）：-1、0、+1。
    按列分段时不看线所在的那两三行（伸进来的谱线段）。"""
    top, bottom = max(0, int(y - 0.45 * gap)), min(ink.shape[0], int(y + 0.45 * gap) + 1)
    window = ink[top:bottom]
    if window.size == 0:
        return None
    rows = np.ones(window.shape[0], bool)
    line = int(round(y)) - top
    rows[max(0, line - 1) : line + 2] = False
    columns = np.flatnonzero(window[rows].any(axis=0))
    if columns.size == 0:
        return None
    # 按列分段（中间空一两列也算同一个字），从右往左。
    pieces: list[tuple[int, int]] = []
    for column in columns[::-1]:
        column = int(column)
        if pieces and pieces[-1][0] - column <= 3:
            pieces[-1] = (column, pieces[-1][1])
        else:
            pieces.append((column, column))
    alter = 0
    start, end = pieces[0]
    # 升降号的竖笔比字母高、伸到窗口最上面两行，字母碰不到：从这根竖笔切开（字母的衬线可能和它连成一段）。
    tall = [column for column in range(start, end + 1) if window[:2, column].any()]
    if tall and tall[0] > start + 0.4 * (end - start):
        sign = _accidental(window[:, tall[0] : end + 1], tall[0] - start)
        if sign:
            alter = sign
            end = tall[0] - 1
            while end > start and not window[rows, end].any():
                end -= 1
    elif tall and len(pieces) >= 2:
        sign = _accidental(window[:, start : end + 1], pieces[1][1] - pieces[1][0] + 1)
        if sign:
            alter = sign
            start, end = pieces[1]
    piece = window[:, start : end + 1]
    used = np.flatnonzero(piece.any(axis=1))
    if used.size == 0 or used[-1] - used[0] < 0.3 * gap:
        return None
    return piece[used[0] : used[-1] + 1], alter


def _accidental(piece: np.ndarray, letter_width: int) -> int:
    """字母右边的一块是不是升降号：比字母窄得多、竖笔从窗口顶上伸下来（字母不会碰到窗口上沿）。
    调弦几乎都是往下调，按降号（-1）算；只有两道几乎贯穿整个窗口的竖笔才是升号（+1）。不是升降号返回 0。"""
    height, width = piece.shape
    if width > 0.6 * letter_width or not piece[:2].any():
        return 0
    strokes = np.flatnonzero(piece.sum(axis=0) >= 0.8 * height)
    groups = 1 + int(np.count_nonzero(np.diff(strokes) > 1)) if strokes.size else 0
    return 1 if groups >= 2 else -1


def read_tempo(image: np.ndarray, staff_top: float, spacing: float, bars: tuple[int, int], reach: float = 6.5) -> int | None:
    """第一小节上方的"♩ = 数字"。找等号：两道一样长的短横上下叠着；读它右边、同一高度的几位数字。
    reach：往谱表上方看几个线距（有的谱面速度印得高，在谱表上方 6 个线距左右）。"""
    y0 = max(0, int(staff_top - reach * spacing))
    y1 = max(y0, int(staff_top - 0.3 * spacing))
    region = (image[y0:y1, bars[0] : bars[1]] < 128).astype(np.uint8)
    if region.size == 0:
        return None
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(region, connectivity=8)
    bars_found = [
        (int(x), int(y), int(w), int(h))
        for x, y, w, h, _area in stats[1:]
        if 0.4 * spacing <= w <= 1.6 * spacing and h <= 0.25 * spacing + 2
    ]
    equals = None
    for a in bars_found:
        for b in bars_found:
            if b is a or abs(a[0] - b[0]) > 3 or not 0.15 * spacing <= b[1] - a[1] <= 0.6 * spacing:
                continue
            equals = (a[0] + max(a[2], b[2]), (a[1] + b[1] + b[3]) / 2.0)
            break
        if equals:
            break
    if equals is None:
        return None
    right, middle = equals
    right = _after_circa(stats[1:], right, middle, spacing)
    digits = []
    for index in range(1, count):
        x, y, w, h, _area = (int(value) for value in stats[index])
        if x < right or x > right + 5.0 * spacing or abs(y + h / 2 - middle) > 0.6 * spacing:
            continue
        if not 0.5 * spacing <= h <= 2.0 * spacing:
            continue
        digits.append((x, x + w, index))
    if not digits:
        return None
    # 一个数字断成两块（9 的圈和尾巴）：横向重叠的块并成一个字。粗衬线体的 0 上下两头的笔画极细，断成左右两条：
    # 各不到半个字高宽、浅一些的门槛下连着、合起来不超过一个字宽的也并。
    faint = cv2.connectedComponents((image[y0:y1, bars[0] : bars[1]] < 200).astype(np.uint8), connectivity=8)[1]

    def halves(left: list[int], x: int, end: int, index: int) -> bool:
        tall = int(stats[index][cv2.CC_STAT_HEIGHT])
        if max(left[1] - left[0], end - x) > 0.5 * tall or end - left[0] > 0.85 * tall:
            return False
        return bool(np.intersect1d(faint[labels == left[-1]], faint[labels == index]).size)

    merged: list[list[int]] = []
    for x, end, index in sorted(digits):
        if merged and (x < merged[-1][1] or halves(merged[-1], x, end, index)):
            merged[-1][1] = max(merged[-1][1], end)
            merged[-1].append(index)
        else:
            merged.append([x, end, index])
    # 几位数字一样高：矮一截的是断了笔的（5 上面那一横和下半截之间的细竖笔太淡），把这一格里同一高度的碎块都并回来；
    # 并完还矮的认不准，不猜。
    top = min(int(stats[index][cv2.CC_STAT_TOP]) for _x, _end, *indices in merged for index in indices)
    bottom = max(int(stats[index][cv2.CC_STAT_TOP] + stats[index][cv2.CC_STAT_HEIGHT]) for _x, _end, *indices in merged for index in indices)
    # 等号对着数字的中间（实测 0.41～0.56）；偏到上面去的（0.31～0.37），是数字的上半截被图的边沿切掉了。
    if middle - top < 0.39 * (bottom - top):
        return None
    pieces = []
    for x, end, *indices in merged:
        if sum(int(stats[index][cv2.CC_STAT_HEIGHT]) for index in indices) < 0.8 * (bottom - top):
            for index in range(1, count):
                left, y, w, h, _area = (int(value) for value in stats[index])
                if index not in indices and left < end + 0.2 * spacing and left + w > x and y >= top - 1 and y + h <= bottom + 1:
                    indices.append(index)
        mask = np.isin(labels, indices)
        columns, rows = np.flatnonzero(mask.any(axis=0)), np.flatnonzero(mask.any(axis=1))
        if rows[-1] + 1 - rows[0] < 0.8 * (bottom - top):
            return None
        pieces.append(mask[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1])
    text = _digit_text(pieces)
    if text is None:
        return None
    value = int(text)
    return value if 20 <= value <= 400 else None


def _after_circa(stats: np.ndarray, right: int, middle: float, spacing: float) -> int:
    """等号和数字之间印着"约"（c. 或 ca.）的，返回句点的右端，从那里往后读数字；没印的原样返回 right。
    认句点：和右边的数字落在同一条底线上的小点；它左边到等号之间全是矮一截的小写字母，才不是小数点。"""
    line = sorted((int(x), int(y), int(w), int(h)) for x, y, w, h, _area in stats if right <= x <= right + 5.0 * spacing and abs(y + h / 2 - middle) <= 1.2 * spacing)
    for index, (x, y, w, h) in enumerate(line[:4]):
        if index == 0 or index + 1 == len(line) or max(w, h) > 0.5 * spacing:
            continue
        tall = line[index + 1][3]
        level = abs((y + h) - (line[index + 1][1] + tall)) <= 0.15 * spacing
        if level and h <= 0.4 * tall and all(0.4 * tall < height <= 0.85 * tall for _x, _y, _w, height in line[:index]):
            return x + w
    return right


def read_repeat_times(left: np.ndarray, right: np.ndarray, tops: tuple[float, float], spacing: float, bars: tuple[int, int]) -> tuple[int, bool] | None:
    """反复线正上方印的“3x”“17x”：几位粗体数字后面跟一个矮一截、差不多方的 x。返回（遍数，有没有把握），没印返回 None，
    像是印了却读不出遍数是 0。最左边的数字正好从切口开始，多半被光标盖掉了一截，没把握。

    字骑在反复线上，被两格小节图从中间切开：left 是带这道反复线的那一格（线在 bars[0] 列），right 是下一格（左小节线在
    bars[1] 列），各按自己的五线谱顶线 tops 取谱线上方那一条，在线处拼起来再读。两格的图都多截了小节线外面几列，
    重叠的这几列取深的那份：播放光标常年停在反复线跟前，left 上这几列常被一起抹掉。
    """
    reach = int(round(4 * spacing))
    y0, y1 = int(round(-4.5 * spacing)), int(round(-0.3 * spacing))
    region = np.full((y1 - y0, 2 * reach), 255, np.uint8)
    for image, top, bar in ((left, tops[0], bars[0]), (right, tops[1], bars[1])):
        upper = int(round(top))
        # 开头那格可能很窄，够不到 4 个线距：有多少拼多少。
        x0, x1 = max(0, bar - reach), min(image.shape[1], bar + reach)
        if upper + y0 < 0 or upper + y1 > image.shape[0] or x1 <= x0:
            return None
        if image is left:
            x1 = min(x1, bar + _OVERLAP)
        else:
            x0 = max(x0, bar - _OVERLAP)
        part = region[:, x0 - bar + reach : x1 - bar + reach]
        np.minimum(part, image[upper + y0 : upper + y1, x0:x1], out=part)
    region = (region < 128).astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(region, connectivity=8)
    pieces: list[list] = []  # [左, 右, 上, 下, 连通块号]
    for x, y, w, h, index in sorted((int(x), int(y), int(w), int(h), index) for index, (x, y, w, h, area) in enumerate(stats) if index and area >= 3):
        last = pieces[-1] if pieces else None
        # 同一位断成上下两块的（上面一块被光标盖掉了边）并起来。
        if last and x < last[1] - 0.5 * min(w, last[1] - last[0]) and max(y, last[2]) - min(y + h, last[3]) <= 0.3 * spacing:
            last[:4] = [last[0], max(last[1], x + w), min(last[2], y), max(last[3], y + h)]
            last[4].append(index)
        else:
            pieces.append([x, x + w, y, y + h, [index]])
    pieces = [(x, x_end, bottom, bottom - upper, parts) for x, x_end, upper, bottom, parts in pieces if 0.4 * spacing <= bottom - upper <= 2.2 * spacing]
    if not pieces:
        return None
    # 以最高的那块（粗体数字）为准：底边对齐、彼此挨着的几块是一个记号。小节号字小、贴着谱线，底边对不上。
    tallest = max(pieces, key=lambda piece: piece[3])
    row = sorted(piece for piece in pieces if abs(piece[2] - tallest[2]) <= 0.3 * spacing)
    start = row.index(tallest)
    while start > 0 and tallest[0] - row[start - 1][1] < spacing and row[start][0] - row[start - 1][1] < spacing:
        start -= 1
    end = start
    while end + 1 < len(row) and row[end + 1][0] - row[end][1] < spacing:
        end += 1
    row = row[start : end + 1]
    cross = row[-1]
    if len(row) < 2 or cross[3] > 0.8 * tallest[3] or not 0.6 * cross[3] <= cross[1] - cross[0] <= 1.5 * cross[3]:
        return None
    digits = []
    for x, x_end, _bottom, _height, parts in row[:-1]:
        mask = np.isin(labels[:, x:x_end], parts)
        rows = np.flatnonzero(mask.any(axis=1))
        digits.append(mask[rows[0] : rows[-1] + 1])
    text = _digit_text(digits)
    times = int(text) if text is not None and 2 <= int(text) <= 99 else 0
    return times, times > 0 and abs(row[0][0] - (reach - _OVERLAP)) > 1


def _digit_text(pieces: list[np.ndarray]) -> str | None:
    """从左到右的单个数字字形读成字符串；有一个没把握就返回 None。"""
    # TAB 数字（无衬线）和小节号数字（有衬线）两套字形一起比：有的视频速度用衬线体，8 和 2 只靠无衬线模板分不开。
    from video2score.numbers import _DIGIT_BANKS

    bank = [(label, template) for label, template in tab_bank() if label.isdigit()] + [(str(digit), template) for digit, template in _DIGIT_BANKS]
    text = ""
    for piece in pieces:
        canvas = _fit_glyph(piece)
        # 有圈的先按圈数挑候选：8 两个圈，0、4、6、9 一个（8 和 2 的相关值常常差不多）。圈可能没封口，没圈的不限。
        allowed = _HOLES.get(_holes(piece), "0123456789")
        # 4 总比半个高宽，这么窄又没有圈的是 1（带字头的 1 和 4 的相关值常常一样）。
        if 2 * piece.shape[1] < piece.shape[0]:
            allowed = allowed.replace("4", "")
        label, score = max(
            ((label, _glyph_corr(canvas, template)) for label, template in bank if label in allowed), key=lambda item: item[1]
        )
        if score < 0.4:
            return None
        text += label
    return text or None


# 相邻两格的小节图在小节线两边各多截的列数（measures._MARGIN）。
_OVERLAP = 3

"""行首的谱号、调号（TAB 谱号的三个字母）：从第一小节切下来，排版时放到每一行开头。

视频里本来就在行首的小节自带这一段，认出来以后排版时切掉，免得一行里出现两次。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from video2score.clean import CleanMeasure
from video2score.tidy import geometry


@dataclass
class Header:
    """行首那一段图（白底黑字，和它所在小节同一线距），以及它在原小节里的宽度。"""

    image: np.ndarray
    spacing: float
    staff_top: float


def extract_header(measures: list[CleanMeasure]) -> Header | None:
    """从最前面几个小节里找第一个带谱号的，切出谱号 + 调号（到拍号之前）。"""
    for measure in measures[:3]:
        end = _header_end(measure)
        if end is not None:
            image = measure.image[:, measure.left_bar : end].copy()
            # 只留每组谱线上下 1.5 个线距以内：上面的小节号、速度记号不要。
            geo = geometry(measure.staff_top, measure.lines, measure.layout, measure.kind, measure.spacing, measure.left_bar, measure.right_bar)
            keep = np.zeros(image.shape[0], bool)
            for ys, _is_tab in geo.groups:
                keep[max(0, int(ys[0] - 1.5 * measure.spacing)) : int(ys[-1] + 1.5 * measure.spacing) + 1] = True
            image[~keep] = 255
            return Header(image=image, spacing=measure.spacing, staff_top=measure.staff_top)
    return None


def content_start(measure: CleanMeasure, header: Header) -> int | None:
    """这一小节左端要是和行首那一段一样（视频里的行首小节），返回切掉它以后内容开始的列。"""
    if abs(measure.spacing - header.spacing) > 0.08 * header.spacing:
        return None
    width = header.image.shape[1]
    top = int(round(header.staff_top))
    height = header.image.shape[0]
    offset = int(round(measure.staff_top)) - top
    template = _symbols(header.image, header.spacing)
    if template.sum() < 20:
        return None
    left = max(0, measure.left_bar - 3)
    ink = (measure.image[:, left : measure.left_bar + 3 + width] < 128).astype(np.uint8)
    # 抹横线只和左右截在哪有关、抹竖线只和上下截在哪有关：7 种左右错位、5 种上下错位各抹一次就够，不用 35 种各抹两遍。
    unlined = {}
    for shift in range(-3, 4):
        x0 = measure.left_bar + shift
        if x0 >= 0 and x0 + width <= measure.image.shape[1]:
            patch = ink[:, x0 - left : x0 - left + width]
            unlined[x0 - left] = cv2.subtract(patch, _long_lines(patch, header.spacing))
    # 各行谱的线距、谱表位置取整后会差一两个像素，图也会矮一两行：上下也各挪两行对一遍，图外的行当白的。
    for down in range(-2, 3):
        y0 = offset + down
        rows = slice(max(0, -y0), min(height, measure.image.shape[0] - y0))
        if rows.stop - rows.start < height - 4:
            continue
        window = slice(y0 + rows.start, y0 + rows.stop)
        bars = _long_bars(ink[window], header.spacing)
        for x0, patch in unlined.items():
            patch = cv2.subtract(patch[window], bars[:, x0 : x0 + width]).astype(np.float32)
            overlap = float((patch * template[rows]).sum())
            if 2 * overlap / float(patch.sum() + template.sum() + 1e-6) >= 0.6:
                return measure.left_bar + width
    return None


def key_fifths(measures: list[CleanMeasure]) -> int | None:
    """调号：升号数为正、降号数为负。从最前面几个带谱号的小节里，数谱号后面的升降号。

    谱号是第一段符号（和 _header_end 一样按列分段）；它后面到调号结束，只留又高又细的竖笔（谱线是横的，不碍事）：
    升号的两根竖笔挨得很近（不到 0.6 个线距），降号只有一根。纯 TAB 谱没有调号，返回 None。
    """
    for measure in measures[:3]:
        end = _header_end(measure)
        if end is None:
            continue
        geo = geometry(measure.staff_top, measure.lines, measure.layout, measure.kind, measure.spacing, measure.left_bar, measure.right_bar)
        ys, is_tab = geo.groups[0]
        if is_tab:
            return None
        spacing = measure.spacing
        y0 = max(0, int(ys[0] - 1.5 * spacing))
        y1 = int(ys[-1] + 1.5 * spacing) + 1
        ink = (measure.image[y0:y1] < 128).astype(np.uint8)
        lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(5, int(round(1.5 * spacing)))), np.uint8))
        symbols = cv2.subtract(ink, lines)
        start = measure.left_bar + max(2, int(round(0.25 * spacing)))
        segments = _past_bar(_segments(symbols[:, start:end].sum(axis=0) > 0, max(1, int(round(0.3 * spacing)))), symbols[:, start:end], ys, spacing)
        if not segments:
            return 0
        clef_end = start + segments[0][1]
        # 竖笔只有一两像素宽，有的被抗锯齿压淡：数竖笔用浅一些的阈值。
        faint = (measure.image[y0:y1, clef_end:end] < 200).astype(np.uint8)
        strokes = cv2.morphologyEx(faint, cv2.MORPH_OPEN, np.ones((max(5, int(round(1.2 * spacing))), 1), np.uint8))
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(strokes, connectivity=8)
        xs = sorted(float(stats[index, cv2.CC_STAT_LEFT]) for index in range(1, count))
        if not xs:
            return 0
        gaps = [b - a for a, b in zip(xs, xs[1:])]
        paired = sum(1 for gap in gaps if gap < 0.6 * spacing)
        # 升号：竖笔两两成对。
        if paired and paired * 2 >= len(xs) - 1:
            return (len(xs) + 1) // 2
        return -len(xs)
    return None


def erase_label_after_header(measure: CleanMeasure, start: int) -> None:
    """行首小节的号，视频里印在谱号、调号、拍号后面，超出了 tidy 抹号的范围：
    在行首结束处左 1 右 4.5 个线距（号可能在拍号后面）、谱表上方 3 个线距以内，抹掉数字大小的块（速度记号的音符有符干，更高）。"""
    spacing = measure.spacing
    image = measure.image
    y0 = max(0, int(measure.staff_top - 3.0 * spacing))
    y1 = int(measure.staff_top - 0.2 * spacing)
    x0 = max(0, int(start - 1.0 * spacing))
    x1 = min(image.shape[1], int(start + 4.5 * spacing))
    if y1 <= y0 or x1 <= x0:
        return
    ink = (image[:y1] < 128).astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    for index in range(1, count):
        x, y, w, h, _area = (int(value) for value in stats[index])
        if y < y0 or x < x0 or x + w > x1 or h > 1.1 * spacing or h < 0.4 * spacing or w > 0.9 * spacing:
            continue
        image[:y1][labels == index] = 255


def _symbols(image: np.ndarray, spacing: float) -> np.ndarray:
    """墨迹里去掉谱线（长横线）和小节线（长竖线），只剩谱号、调号这些符号。每小节都有的谱线不能拿来比像不像。"""
    ink = (image < 128).astype(np.uint8)
    return cv2.subtract(cv2.subtract(ink, _long_lines(ink, spacing)), _long_bars(ink, spacing)).astype(np.float32)


def _long_lines(ink: np.ndarray, spacing: float) -> np.ndarray:
    return cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(5, int(round(1.5 * spacing)))), np.uint8))


def _long_bars(ink: np.ndarray, spacing: float) -> np.ndarray:
    return cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((int(round(3.5 * spacing)), 1), np.uint8))


def _header_end(measure: CleanMeasure) -> int | None:
    """谱号 + 调号的右端（小节图里的列）。第一组谱线（五线谱或纯 TAB）里按列找符号段：

    第一段贴着左边小节线、够高，是谱号；后面挨得很近的窄段是调号；遇到拍号、或者空出一个线距以上就停。
    逐帧切小节时 measures 里有一份按列找谱头的同类写法，改规则时两边一起看。
    """
    geo = geometry(measure.staff_top, measure.lines, measure.layout, measure.kind, measure.spacing, measure.left_bar, measure.right_bar)
    spacing = measure.spacing
    ys, is_tab = geo.groups[0]
    y0 = max(0, int(ys[0] - 1.0 * spacing))
    y1 = min(measure.image.shape[0], int(ys[-1] + 1.0 * spacing) + 1)
    ink = (measure.image[y0:y1] < 128).astype(np.uint8)
    # 抹掉谱线（长横线）和小节线附近，只留符号。
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(5, int(round(1.5 * spacing)))), np.uint8))
    symbols = cv2.subtract(ink, lines)
    start = measure.left_bar + max(2, int(round(0.25 * spacing)))
    columns = symbols[:, start : measure.right_bar].sum(axis=0) > 0
    segments = _past_bar(_segments(columns, max(1, int(round(0.3 * spacing)))), symbols[:, start : measure.right_bar], ys, spacing)
    if not segments:
        return None
    first = segments[0]
    heights = [_height(symbols[:, start + a : start + b]) for a, b in segments]
    # 谱号：离左边小节线不到 1.5 个线距、高过 2 个线距（TAB 的三个字母叠起来也有这么高）。
    if first[0] > 1.5 * spacing or heights[0] < 2.0 * spacing:
        return None
    end = first[1]
    if is_tab:
        # TAB 谱号的三个字母后面常紧挨着拍号，连成一段：在第一段里碰到粗体的列（拍号）就切开。
        size = max(2, int(round(0.2 * spacing)))
        bold_columns = cv2.erode(symbols, np.ones((size, size), np.uint8))[:, start + first[0] : start + first[1]].any(axis=0)
        columns_hit = np.flatnonzero(bold_columns)
        lo = int(round(0.3 * spacing))
        # 第一段比 lo 还窄时 counts[lo:hi] 是空的，argmin 会报错：不切。
        if columns_hit.size and first[1] - first[0] > lo:
            # 在字母和拍号之间墨最少的那一列切开（拍号数字左边的细笔画不算粗体，不能只按粗体切）。
            counts = symbols[:, start + first[0] : start + first[1]].sum(axis=0)
            hi = max(lo + 1, int(columns_hit[0]))
            end = first[0] + lo + int(np.argmin(counts[lo:hi]))
        return start + end + max(2, int(round(0.2 * spacing)))
    for (a, b), height in zip(segments[1:], heights[1:]):
        if a - end > 1.2 * spacing or b - a > 8.0 * spacing:
            break
        # 拍号是粗体数字，腐蚀掉细笔画后还剩一大半；升降号笔画细，剩得很少。碰到拍号就停。
        # 有的视频升号的横杠画得很粗，也剩不少：拍号是上下两个数字、占满整个谱表（4 个线距），升降号没这么高。
        if _bold(symbols[:, start + a : start + b], spacing) > 0.3 and height >= 3.3 * spacing:
            break
        end = b
    tail = start + end + max(2, int(round(0.3 * spacing)))
    after = segments[1] if len(segments) > 1 else None
    meter_next = after is not None and _bold(symbols[:, start + after[0] : start + after[1]], spacing) > 0.3 and heights[1] >= 3.3 * spacing
    if end == first[1] and not is_tab and not meter_next:
        # 谱号和调号之间空得比上面的门槛宽：按调号的位置规则再认一次（谱号定不了高低音，两套都试）。
        # 谱号后面紧跟着拍号就不认：拍号数字的竖笔会被另一套谱号的规则当成降号。
        keys = [key_signature(measure.image, list(ys), spacing, measure.left_bar, measure.right_bar, bass) for bass in (True, False)]
        tail = max([tail] + [key[1] + max(2, int(round(0.3 * spacing))) for key in keys if key is not None])
    return tail


def _past_bar(segments: list[tuple[int, int]], symbols: np.ndarray, ys, spacing: float) -> list[tuple[int, int]]:
    """去掉最前面的小节线残段：双小节线的第二根常抹不干净，剩几列竖着贯穿整组谱线的细条，不能当谱号。
    整根留下的双小节线、终止线（细线加粗线，比半个线距宽）也去掉；它右边粘着的谱线残段、连线尾巴这类碎墨一起去掉，
    粘着的是够高的符号（升降号）就只切掉小节线那几列。"""
    span = float(ys[-1] - ys[0])
    segments = list(segments)
    while segments:
        a, b = segments[0]
        patch = symbols[:, a:b]
        if b - a < 0.5 * spacing and _height(patch) >= 0.9 * span:
            segments = segments[1:]
            continue
        cut = _bar_columns(patch, span, spacing)
        if not cut:
            break
        rest = patch[:, cut:]
        inked = np.flatnonzero(rest.any(axis=0))
        if not inked.size or _debris(rest, spacing):
            segments = segments[1:]
            continue
        segments[0] = (a + cut + int(inked[0]), b)
        break
    return segments


def _bar_columns(patch: np.ndarray, span: float, spacing: float) -> int:
    """段开头有几列是小节线（一根或细粗两根）：每列补上抹谱线留下的两三像素缺口后，最长一段贯穿 0.9 倍谱线跨度。
    紧挨着竖线的一列抗锯齿毛边算进去，两根线之间的空白不超过 0.6 个线距；一根线比 0.6 个线距宽的是谱号的粗块，不算。
    开头不是小节线返回 0。"""
    if patch.shape[1] == 0:
        return 0
    closed = cv2.morphologyEx((patch > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8))
    solid = [_longest_run(column) >= 0.9 * span for column in closed.T]
    inked = patch.any(axis=0)
    widest = 0.6 * spacing + 2
    index = 1 if not solid[0] and len(solid) > 1 and solid[1] else 0
    cut = 0
    while index < len(solid) and solid[index]:
        run = index
        while index < len(solid) and solid[index]:
            index += 1
        if index - run > widest:
            return 0
        cut = index
        if index < len(solid) and inked[index] and not solid[index]:
            cut = index + 1  # 右边的毛边
            index += 1
        gap = index
        while index < len(solid) and not inked[index] and index - gap <= 0.6 * spacing:
            index += 1
    return cut


def _debris(patch: np.ndarray, spacing: float) -> bool:
    """只剩碎墨：每块都不到一个线距高（谱线残段、连线的尾巴；升降号、谱号都比这高）。"""
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats((patch > 0).astype(np.uint8), connectivity=8)
    return all(stats[index][cv2.CC_STAT_HEIGHT] < 1.0 * spacing for index in range(1, count))


def _longest_run(column: np.ndarray) -> int:
    edges = np.diff(np.concatenate(([0], (column > 0).astype(np.int8), [0])))
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return int(lengths.max()) if lengths.size else 0


def _bold(patch: np.ndarray, spacing: float) -> float:
    """腐蚀掉 0.2 个线距以后还剩多少墨（比例）。"""
    total = int(patch.sum())
    if total == 0:
        return 0.0
    size = max(2, int(round(0.2 * spacing)))
    return float(cv2.erode(patch, np.ones((size, size), np.uint8)).sum()) / total


def _segments(columns: np.ndarray, gap: int) -> list[tuple[int, int]]:
    segments: list[tuple[int, int]] = []
    for index in np.flatnonzero(columns):
        index = int(index)
        if segments and index - segments[-1][1] <= gap:
            segments[-1] = (segments[-1][0], index + 1)
        else:
            segments.append((index, index + 1))
    return segments


def _height(patch: np.ndarray) -> int:
    rows = np.flatnonzero(patch.any(axis=1))
    return int(rows[-1] - rows[0] + 1) if rows.size else 0


# 调号里升降号依次落在谱表上的位置（从第一线往下数几个线距，半格是间）。低音谱号、高音谱号各一套。
_SHARP_STEPS = {True: (1.0, 2.5, 0.5, 2.0, 3.5, 1.5, 3.0), False: (0.0, 1.5, -0.5, 1.0, 2.5, 0.5, 2.0)}
_FLAT_STEPS = {True: (3.0, 1.5, 3.5, 2.0, 4.0, 2.5, 4.5), False: (2.0, 0.5, 2.5, 1.0, 3.0, 1.5, 3.5)}
# 盖掉谱线上方的字时，从第一线往上留几个线距（key_signature 的 bare）。
_BARE = 0.3


def key_signature(
    image: np.ndarray, lines: list[float], spacing: float, x0: int, x1: int, bass: bool = True, bare: bool = False
) -> tuple[int, int] | None:
    """小节开头（x0 是左小节线）印的调号：(升号数为正、降号数为负, 调号右端的列)；没有调号或认不准返回 None。

    行中转调时 GP 在小节线后面直接印新调号（横向滚动的谱没有行首）。行首带谱号的先跳过谱号。
    只认按调号次序、落在规定高度上的一串升号或降号：
    - 升号是两道挨着（不到 0.6 个线距）、上端差不多齐的竖笔，上下两端的中点是它的位置；还原号的两道竖笔一高一低，不算；
    - 降号是一道竖笔，下端往上 0.8 个线距是它的位置（圆肚的中间），右下方要有圆肚；
    - 一串还原号是取消旧调号，返回 0 个升降号；后面又跟着新调号的不认；
    - 最后一个后面空出半个线距以上（小节里临时升降号后面紧挨着音符）；谱线残留的一两行墨不算。
    同一道竖笔被谱线断成上下两截的，先接回一根。照这样认不出的，再按粗体的大降号认一遍（_tall_flats）。
    还认不出的，可能是谱号上方的乐器名贴着谱线印，和升号的上端粘在一起：盖掉谱线上方再认一遍（bare），两个以上才算。
    """
    top = int(max(0, lines[0] - 2.0 * spacing))
    bottom = int(min(image.shape[0], lines[-1] + 2.0 * spacing))
    x1 = min(x1, image.shape[1])
    if x1 - x0 < 2 * spacing:
        return None
    faint = (image[top:bottom, x0:x1] < 200).astype(np.uint8)
    strokes = cv2.morphologyEx(faint, cv2.MORPH_OPEN, np.ones((max(5, int(round(1.2 * spacing))), 1), np.uint8))
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(strokes, connectivity=8)
    found = []
    start = 0.0
    for index in sorted(range(1, count), key=lambda item: stats[item, cv2.CC_STAT_LEFT]):
        x, y, w, h = (int(value) for value in stats[index, :4])
        if h > 3.4 * spacing or w > 0.35 * spacing:
            # 小节线、谱号：调号从它们后面开始。
            if x - start <= 2.5 * spacing or not found:
                start = max(start, float(x + w))
            continue
        found.append((x, (y + top - lines[0]) / spacing, (y + h + top - lines[0]) / spacing))
    # 同一道竖笔在谱线处断成上下两截（谱线抹掉留下的缺口）：接回一根，不然升号的两道竖笔配对会错位。
    # 只按横坐标排序，下半截偏左一像素时会排在前面：上下两截哪个在前都要接。
    merged: list[tuple[int, float, float]] = []
    for item in found:
        prev = merged[-1] if merged else None
        if prev and abs(item[0] - prev[0]) <= 1 and -0.1 <= max(prev[1], item[1]) - min(prev[2], item[2]) <= 0.2:
            merged[-1] = (min(prev[0], item[0]), min(prev[1], item[1]), max(prev[2], item[2]))
        else:
            merged.append(item)
    found = merged
    clef = printed_clef = _clef_end(image, lines, spacing, x0, x1)
    ink_full = image[top:bottom, x0:x1] < 200
    if clef is not None and found and found[0][0] - start <= 1.5 * spacing:
        # 小节线后面（或者谱号被裁在画面外时画面边上）的一串升降号、还原号挨得近，会连成又宽又高的一块，看着像谱号。
        chain = _chain(found, spacing)
        accidentals = (_sharps(chain, spacing, bass), _flats(chain, ink_full=ink_full, top=top, lines=lines, spacing=spacing, bass=bass))
        if _naturals(chain, spacing, bass) is not None or any(item and item[0] >= 2 for item in accidentals):
            clef = None
    if clef is not None:
        start = max(start, float(clef - x0))
        found = [item for item in found if item[0] >= start]
    symbols = (image[top:bottom, x0:x1] < 128).astype(np.uint8)
    symbols = cv2.subtract(symbols, cv2.morphologyEx(symbols, cv2.MORPH_OPEN, np.ones((1, max(5, int(round(1.5 * spacing)))), np.uint8)))
    ink = symbols[int(lines[0]) - top : int(lines[-1]) + 1 - top]

    def clear_after(right: int) -> bool:
        # 谱线抹不干净会留一两行残墨；后面紧挨着的音符是竖着好几行的墨。
        window = ink[:, right + 2 : right + 2 + int(round(0.5 * spacing))]
        return window.size > 0 and window.any(axis=1).sum() <= 2

    # 谱号后面第一个升降号可以离得远些（有的谱空出近两个线距）；小节线后面紧挨着的才算，免得把音符当调号。
    chain = _chain(found, spacing) if found and found[0][0] - start <= (2.5 if clef is not None else 1.5) * spacing else []
    sharps = _sharps(chain, spacing, bass, bare)
    if sharps:
        count_sharps, right = sharps
        if clear_after(right):
            return count_sharps, x0 + right
    flats = _flats(chain, ink_full=ink_full, top=top, lines=lines, spacing=spacing, bass=bass)
    if flats:
        count_flats, right = flats
        # 有的字体圆肚宽到 1.2 个线距：接着还有墨的列算到圆肚里。只看竖笔下端那一截：上端右边宽出来的是符干朝下的音符的符头。
        last = chain[count_flats - 1]
        foot = int(lines[0] + last[2] * spacing) - top
        bowl = symbols[max(0, foot - int(1.3 * spacing)) : foot]
        while right < last[0] + 1.3 * spacing and right < bowl.shape[1] and bowl[:, right].sum() > 2:
            right += 1
        if clear_after(right):
            return -count_flats, x0 + right
    cancelled = _naturals(chain, spacing, bass)
    if cancelled is not None and clear_after(cancelled):
        return 0, x0 + cancelled
    if printed_clef is not None:
        tall = _tall_flats(sorted(tuple(int(value) for value in item[:4]) for item in stats[1:]), symbols, printed_clef - x0, lines[0] - top, spacing, bass)
        if tall and clear_after(tall[1]):
            return -tall[0], x0 + tall[1]
        if not bare:
            image = image.copy()
            image[: max(0, int(round(lines[0] - _BARE * spacing)))] = 255
            again = key_signature(image, lines, spacing, x0, x1, bass, bare=True)
            return again if again and abs(again[0]) >= 2 else None
    return None


def _tall_flats(strokes: list[tuple[int, int, int, int]], ink: np.ndarray, start: int, first: float, spacing: float, bass: bool) -> tuple[int, int] | None:
    """粗体手写风格的一串大降号：竖笔高近三个半线距（一般的降号两个半，再高的是小节线），圆肚也大，右边粗得像另一道竖笔。
    位置看圆肚的上下正中，不按竖笔下端推。两个以上才认：单独一道这么高的竖笔是音符的符干。
    strokes 是各道竖笔 (x, y, 宽, 高)，start 是谱号右端，第一条谱线在 ink 的第 first 行。返回 (个数, 右端)。"""
    steps = _FLAT_STEPS[bass]
    count = right = 0
    last = start
    for x, y, w, h in strokes:
        if x < start or not 3.2 * spacing <= h <= 3.75 * spacing or w > 0.35 * spacing:
            continue
        if x - last > (1.4 if count else 2.5) * spacing or count >= len(steps):
            break
        # 圆肚：竖笔下面大半截右边的墨，从上到下连着。
        low = y + h - int(round(2.4 * spacing))
        rows = np.flatnonzero(ink[max(0, low) : y + h, x + w + 1 : x + w + 1 + int(round(0.4 * spacing))].sum(axis=1) >= 2)
        if rows.size < 1.2 * spacing:
            break
        middle = (max(0, low) + (rows[0] + rows[-1]) / 2.0 - first) / spacing
        if abs(middle - steps[count]) > 0.35:
            break
        count, last, right = count + 1, x, x + w + int(round(0.8 * spacing))
    return (count, right) if count >= 2 else None


def _chain(found: list[tuple[int, float, float]], spacing: float) -> list[tuple[int, float, float]]:
    """从第一道竖笔起，一道挨一道（不超过 1.3 个线距）的那一串。降号排得松的字体，两道竖笔隔 1.2 个线距；
    后面跟着的音符落进来也不要紧：_sharps、_flats、_naturals 还要核对每一道的高低。"""
    chain = [found[0]]
    for item in found[1:]:
        if item[0] - chain[-1][0] > 1.3 * spacing:
            break
        chain.append(item)
    return chain


def _sharps(chain: list[tuple[int, float, float]], spacing: float, bass: bool, bare: bool = False) -> tuple[int, int] | None:
    """bare：谱线上方盖掉了，伸到上面去的竖笔只剩下半截，位置按下端和升号的高度（两个半多的线距）推。"""
    steps = _SHARP_STEPS[bass]
    count = 0
    right = 0
    for index in range(0, len(chain) - 1, 2):
        (xa, ta, ba), (xb, tb, bb) = chain[index], chain[index + 1]
        if xb - xa > 0.6 * spacing or abs(ta - tb) > 0.4 or count >= len(steps):
            break
        head, foot = min(ta, tb), max(ba, bb)
        if bare and head <= 0.1 - _BARE:
            head = foot - 2.8
        if abs((head + foot) / 2 - steps[count]) > 0.3:
            break
        count += 1
        right = xb + int(round(0.3 * spacing))
    return (count, right) if count else None


def _flats(chain: list[tuple[int, float, float]], ink_full: np.ndarray, top: int, lines: list[float], spacing: float, bass: bool) -> tuple[int, int] | None:
    steps = _FLAT_STEPS[bass]
    count = 0
    right = 0
    for x, stroke_top, stroke_bottom in chain:
        if count >= len(steps) or abs(stroke_bottom - 0.8 - steps[count]) > 0.3:
            break
        # 圆肚：竖笔下半截右边 0.6 个线距以内有墨。
        y_bottom = int(lines[0] + stroke_bottom * spacing) - top
        bowl = ink_full[max(0, y_bottom - int(0.8 * spacing)) : y_bottom, x + 2 : x + 2 + int(round(0.6 * spacing))]
        if bowl.size == 0 or bowl.any(axis=0).sum() < 0.3 * spacing:
            break
        count += 1
        right = x + int(round(0.9 * spacing))  # 圆肚宽到 0.85 个线距（放大后的画面边缘发虚）
    return (count, right) if count else None


def _naturals(chain: list[tuple[int, float, float]], spacing: float, bass: bool) -> int | None:
    """一串还原号（按原来升号或降号的次序排）的右端：取消旧调号，改成没有升降号。左竖笔高、右竖笔低大半个线距。
    只有一个的可能是音符的临时还原号，不算。"""
    for steps in (_SHARP_STEPS[bass], _FLAT_STEPS[bass]):
        count = 0
        right = 0
        for (xa, ta, ba), (xb, tb, bb) in zip(chain[::2], chain[1::2]):
            if count >= len(steps) or xb - xa > 0.8 * spacing or not (0.4 < tb - ta < 1.1 and 0.4 < bb - ba < 1.1):
                break
            if abs((ta + bb) / 2 - steps[count]) > 0.3:
                break
            count += 1
            right = xb + int(round(0.3 * spacing))
        if count >= 2:
            return right
    return None


def _clef_end(image: np.ndarray, lines: list[float], spacing: float, x0: int, x1: int) -> int | None:
    """左小节线后面 1.5 个线距以内的谱号（连同右边的两个点）右端；没有谱号返回 None。

    抹掉谱线后谱号断成好几块，按列分段（和 _header_end 一样）：第一段又宽又高才是谱号。
    左边先有连着五线谱和 TAB 的粗括号（0.3 个线距以上）、再有行首竖线的，从最后那条竖线量起。
    """
    top = int(max(0, lines[0] - 1.0 * spacing))
    bottom = int(min(image.shape[0], lines[-1] + 1.0 * spacing))
    ink = (image[top:bottom, x0 : min(x1, x0 + int(6 * spacing))] < 128).astype(np.uint8)
    # 往下伸出五线谱的才是（音符的符干不会从第一线一直伸到谱表下面）。抹谱线会把竖线切断，要在抹以前量。
    bars = np.flatnonzero(ink[int(lines[0]) - top :].mean(axis=0) >= 0.9)
    origin = 0
    if _longest_run(np.isin(np.arange(int(1.5 * spacing)), bars)) >= 0.3 * spacing:
        for column in bars:
            if column - origin > 1.5 * spacing:
                break
            origin = int(column)
    ink = cv2.subtract(ink, cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(5, int(round(1.5 * spacing)))), np.uint8)))
    ink = cv2.subtract(ink, cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((int(round(3.5 * spacing)), 1), np.uint8)))
    segments = _segments(ink.sum(axis=0) > 0, max(1, int(round(0.3 * spacing))))
    # 小节线抹不干净时会剩一两列细条，不算。
    segments = [(a, b) for a, b in segments if b - a >= 0.3 * spacing]
    if not segments:
        return None
    a, b = segments[0]
    if a - origin > 1.5 * spacing or b - a < 1.5 * spacing or _height(ink[:, a:b]) < 2.5 * spacing:
        return None
    return x0 + b

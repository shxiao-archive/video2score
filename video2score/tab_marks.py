"""TAB 上品位以外的记号：滑音斜线、击勾弦和延音弧线、颤音、推弦、贝斯击勾 H/P 字母、跳音点、反复记号。

由 tab 再导出。
"""

from __future__ import annotations

from dataclasses import replace
import cv2
import numpy as np
from video2score.numbers import _fit_glyph
from video2score.tab_glyph import _Glyph, Bank, FretNote, TabStaff, _longest_run, classify
from video2score.tab_segment import _read_glyph, _single_stroke, _slash_direction


def _flat_slash(image: np.ndarray, staff: TabStaff, string: int, x0: int, x1: int) -> str | None:
    """x0~x1 这一段里贴着弦线的一道平缓斜线："/" 或 "\\"，没有是 None。
    弦线上下 0.6 个线距内（弦线那几行除外）的墨横跨了大半段，每列墨的平均高度随横坐标一路升或一路降。"""
    spacing = staff.spacing
    y = staff.lines[string - 1]
    if x1 - x0 < 0.7 * spacing:
        return None
    ink = (255 - image) >= 110
    reach = max(2, int(round(0.1 * spacing)))
    top, bottom = max(0, int(y - 0.6 * spacing)), min(image.shape[0], int(y + 0.6 * spacing) + 1)
    window = ink[top:bottom, x0:x1]
    line = int(round(y)) - top
    near = np.arange(max(0, line - reach), min(window.shape[0], line + reach + 1))
    # 斜线很平，挨着弦线的那一段和弦线叠在一起被去掉了：剩下的盖住一半以上的列就行。按每列墨的平均高度量斜不斜。
    # 弦距小、品位隔得远时斜线从头到尾只比弦线高低两三个像素，上面那样去会一起去掉：再只去掉大半列都有墨的那几行（弦线本身）
    # 看一次，这时要从头盖到尾、起伏够 0.2 个线距（弦线自己的残段起伏不到 0.12）。
    for rows, cover, straight, rise in ((near, 0.5, 0.8, 0.0), (near[window[near].mean(axis=1) >= 0.6], 0.8, 0.9, 0.2)):
        rest = window.copy()
        rest[rows] = False
        ys, xs = np.nonzero(rest)
        columns = np.unique(xs)
        if columns.size < max(6, cover * (x1 - x0)):
            continue
        heights = np.array([ys[xs == column].mean() for column in columns])
        if np.std(heights) == 0:
            continue
        slope = float(np.corrcoef(columns, heights)[0, 1])
        if abs(slope) >= straight and abs(np.polyfit(columns, heights, 1)[0]) * (columns[-1] - columns[0]) >= rise * spacing:
            return "/" if slope < 0 else "\\"
    return None


def _between_slide(image: np.ndarray, staff: TabStaff, first: FretNote, second: FretNote) -> None:
    """同一根弦上相邻两个音之间整段是一道很平的斜线（几乎贴着弦线，找字块时和弦线一起被抹掉）：两音之间的滑音。
    是不是连奏滑音（"sl."、弧线）后面另看。"""
    slash = _flat_slash(image, staff, first.string, first.right + 2, second.left - 2)
    if slash is None:
        return
    first.slide = slash
    first.slide_x = (first.right + second.left) / 2.0
    first.slide_next = True
    first.legato = True


def drop_ghost_slides(clean: np.ndarray, staff: TabStaff, notes: list[FretNote], bars: tuple[int, int]) -> None:
    """各帧投票投出来的滑音，清洗图（逐像素投票、去过背景）上同一段空着的去掉：背景插画的线条、压在谱上的歌词
    在每一帧里都像一道斜线，清洗以后不剩墨，或者只剩淡淡的灰。弦线那几行不算墨。
    很平的真斜线也会跟着弦线一起被洗掉：上方印着 "sl." 的留着。"""
    spacing = staff.spacing
    letters = ((255 - clean) >= 110).astype(np.uint8)
    ink = clean < 100
    reach = max(1, int(round(0.07 * spacing)))
    for line in staff.lines:
        row = int(round(line))
        ink[max(0, row - reach) : row + reach + 1] = False

    def empty(note: FretNote, x0: float, x1: float) -> bool:
        y = staff.lines[note.string - 1]
        window = ink[max(0, int(y - 0.6 * spacing)) : int(y + 0.6 * spacing) + 1, max(0, int(x0)) : max(0, int(x1))]
        # 两个数字挨得紧，中间只剩一条窄缝：斜线本来就没几个像素露在弦线外面，按缝宽算。
        return window.size > 0 and int(window.sum()) < 0.3 * min(spacing, window.shape[1])

    for note in notes:
        row = [other for other in notes if other.string == note.string]
        if note.slide and note.slide_x is not None:
            end = min((other.left for other in row if other.left > note.right), default=bars[1])
            if empty(note, note.right + 2, min(end - 2, max(note.slide_x + spacing, note.right + 2 * spacing))) and not _legato_text(letters, staff, (note.x, end)):
                note.slide, note.slide_next, note.slide_x, note.legato, note.slur_next = None, False, None, False, False
        if note.slide_in:
            start = max((other.right for other in row if other.right < note.left), default=bars[0])
            if empty(note, max(start + 2, note.left - 2 * spacing), note.left - 2):
                note.slide_in = None


def _exit_slide(image: np.ndarray, staff: TabStaff, note: FretNote, right_bar: int) -> None:
    """最后一个音右边到小节线之间是一道斜线：伸向下一小节的连奏滑音；外侧那条带里还有一道细墨从这个音附近一直伸到小节线，再写连线。"""
    spacing = staff.spacing
    y = staff.lines[note.string - 1]
    slash = _flat_slash(image, staff, note.string, note.right + 2, right_bar - 2)
    if slash is None:
        return
    ink = (255 - image) >= 110
    reach = max(2, int(round(0.1 * spacing)))
    note.slide = slash
    note.slide_x = (note.right + right_bar) / 2.0
    note.legato = True
    # 外侧的弧线：弦线上方或下方 0.6~1.5 个线距的带里，一道细墨从音附近一直伸到小节线跟前。
    for side in (-1, 1):
        b0 = max(0, int(y - 1.5 * spacing if side < 0 else y + 0.6 * spacing))
        b1 = min(image.shape[0], int(y - 0.6 * spacing if side < 0 else y + 1.5 * spacing))
        band = ink[b0:b1, note.left : right_bar - 1].astype(np.uint8)
        if band.size == 0:
            continue
        # 带里可能有别的弦线（音在第 4 弦时上方那条带里就是第 3 弦）：整块都在弦线那几行上的只是弦线，不是弧线。
        line_rows = {int(round(other)) - b0 + offset for other in staff.lines for offset in range(-reach, reach + 1)}
        count, labels, stats, _centroids = cv2.connectedComponentsWithStats(band, connectivity=8)
        for index in range(1, count):
            x, y_top, w, h, area = (int(value) for value in stats[index])
            if all(y_top + row in line_rows for row in range(h)):
                continue
            if x <= 0.8 * spacing and x + w >= band.shape[1] - 0.5 * spacing and h <= 1.0 * spacing and area <= 0.3 * spacing * w:
                note.slur_next = True
                return


def _lone_slash(glyph: _Glyph, region: np.ndarray, bank: Bank, typical: float) -> str | None:
    """离数字稍远、自成一组的斜线（一笔、和数字差不多高、认不成有把握的数字）。
    斜线穿过弦线的地方留着一整行弦线，看是不是一笔时先去掉这种通栏的行。"""
    if not 0.4 * typical <= glyph.height <= 1.2 * typical or glyph.width > 1.3 * typical:
        return None
    keep = glyph.mask.sum(axis=1) < 0.8 * glyph.width
    stroke = replace(glyph, mask=glyph.mask[keep]) if keep.any() and not keep.all() else glyph
    if not _single_stroke(stroke):
        return None
    label, score, _canvas = _read_glyph(glyph, region, bank)
    if label is not None and label.isdigit() and score >= 0.7:
        return None
    return _slash_direction(glyph)


def _attach_slashes(notes: list[FretNote], lone: list[tuple[_Glyph, str]], typical: float) -> None:
    """自成一组的斜线挂到同一根弦上紧挨着的音：在音右边是滑出，在音左边是滑入，两边都挨着是两音之间的滑音。"""
    reach = 1.2 * typical
    for glyph, slash in lone:
        before = max((note for note in notes if 0 <= glyph.x0 - note.right <= reach), key=lambda note: note.right, default=None)
        after = min((note for note in notes if 0 <= note.left - glyph.x1 <= reach), key=lambda note: note.left, default=None)
        if before is not None and before.slide is None:
            before.slide = slash
            before.slide_x = (glyph.x0 + glyph.x1) / 2.0
            before.slide_next = after is not None
        elif after is not None and after.slide_in is None:
            after.slide_in = slash


def mark_arcs(image: np.ndarray, staff: TabStaff, notes: list[FretNote], bars: tuple[int, int] | None = None) -> None:
    """数字上方或下方分开画的细弧线（击弦、勾弦）：弧线底下盖住的同一根弦上的几个音，每个都连到下一个。

    在离弦线 0.55~1.5 个线距的那一条带里（先抹掉弦线）找细墨块：一个线距以上宽、不到一个线距高、墨很稀，
    而且是弯的（上方的弧中间高、两头低，下方的反过来）。一道弧线常跨三个音（装饰音、击弦、勾弦连着）。
    两音之间已经有滑音的不算（滑音也常带弧线）。
    """
    spacing = staff.spacing
    ink = ((255 - image) >= 110).astype(np.uint8)
    length = max(9, int(round(1.2 * spacing)))
    long_runs = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1)))
    band = np.zeros_like(ink)
    reach = max(2, int(round(0.1 * spacing)))
    for line in staff.lines:
        row = int(round(line))
        band[max(0, row - reach) : row + reach + 1] = 1
    left, right = bars if bars is not None else (0, ink.shape[1])
    # 弦线只有一两行粗，带子宽一些。弧线最弯的那一截贴着弦线、又平又长，跟着抹会断成两半：整行大半没墨的不是弦线，不抹。
    # 紧贴弦线上下的那一行除外：弦线糊开的影子也只有一截。
    strings = long_runs & band
    solid = strings[:, left:right].mean(axis=1) >= 0.35
    strings[np.convolve(solid, (1, 1, 1), "same") == 0] = 0
    cleaned = cv2.subtract(ink, strings)
    # 弧线最低处常压在下一根弦线上，抹线后断成两半：上下都有墨、中间只隔着弦线那几行的地方竖着接回去。
    # 只补弦线那几行：别处补的话，弧线两头会和底下的数字接成一块。
    cleaned |= cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2 * reach + 3))) & band
    for string in range(1, staff.strings + 1):
        row = sorted((note for note in notes if note.string == string), key=lambda note: note.x)
        if not row:
            continue
        y = staff.lines[string - 1]
        for side in (-1, 1):
            y0 = max(0, int(round(y - 1.5 * spacing if side < 0 else y + 0.55 * spacing)))
            y1 = min(cleaned.shape[0], int(round(y - 0.55 * spacing if side < 0 else y + 1.5 * spacing)))
            if y1 - y0 < 3:
                continue
            window = cleaned[y0:y1, left:right].astype(bool)
            found = sorted(_arcs(window, side, spacing, min_width=0.8))
            for first_arc, second_arc in zip(found, found[1:]):
                # 一道长弧线最弯的那一段压着弦线，跟着弦线抹断了：断口两边都在各自最弯的地方（分开的两道弧线两头都是翘起来的），
                # 断口夹着的两个音也连着。
                if second_arc[0] - first_arc[1] > 1.5 * spacing or not (_deepest(window, side, first_arc, -1) and _deepest(window, side, second_arc, 0)):
                    continue
                centre = left + (first_arc[1] + second_arc[0]) / 2.0
                gap = next(((a, b) for a, b in zip(row, row[1:]) if a.x < centre < b.x), None)
                if gap is not None:
                    if gap[0].slide_next:
                        gap[0].slur_next = True
                    else:
                        gap[0].arc_next = True
            for x0, x1 in found:
                # 弧线两头常落在数字旁边、不压着数字中心：按数字的左右边算罩没罩住。
                covered = [note for note in row if note.right >= left + x0 - 0.6 * spacing and note.left <= left + x1 + 0.6 * spacing]
                # 一直伸到右边小节线的：连到下一小节同一根弦上的音（_link_arcs 跨小节往后找）。
                if covered and x1 >= window.shape[1] - 0.5 * spacing:
                    covered.append(covered[-1])
                for first, _second in zip(covered, covered[1:]):
                    # 连到下一小节的滑音没有 slide_next，看 legato。
                    if first.slide_next or (first.slide and first.legato):
                        first.slur_next = True
                    else:
                        first.arc_next = True
            # 弧线中段被截掉，或者正好压在旁边那根弦上、跟着弦线抹掉了：只剩两头各一截往中间斜过去的细笔。一道弧线最多盖四个音。
            upright = window if side > 0 else window[::-1]
            row[-1].arc_out |= bool(_arc_ends(upright, row[-1].x - left, spacing, 1))
            row[0].arc_in |= bool(_arc_ends(upright, row[0].x - left, spacing, -1))
            for start, first in enumerate(row[:-1]):
                for stop in range(start + 1, min(start + 4, len(row))):
                    if first.slur_next or first.arc_next or not _cut_arc(upright, first.x - left, row[stop].x - left, spacing):
                        continue
                    for note in row[start:stop]:
                        if note.slide_next:
                            note.slur_next = True
                        else:
                            note.arc_next = True
        _slung_ties(cleaned, y, row, (left, right), spacing)
    _stem_arcs(ink, staff, notes)
    # 两个数字挨得太紧，中间画不下斜线：弧线上方正对着这两个音中间印着 "sl."，是连奏滑音，不是击勾弦。
    for string in range(1, staff.strings + 1):
        row = sorted((note for note in notes if note.string == string), key=lambda note: note.x)
        for first, second in zip(row, row[1:]):
            if first.arc_next and first.slide is None and first.fret != second.fret and second.left - first.right < 0.8 * spacing and _legato_text(ink, staff, (first.x, second.x)):
                first.slide = "/" if second.fret > first.fret else "\\"
                first.slide_x, first.slide_next, first.legato = (first.right + second.left) / 2.0, True, True
                first.slur_next, first.arc_next = True, False
    # 斜线上方 TAB 外面印着 "sl."：连奏滑音（GP 只写滑音；数字下面另画了弧线的才另写连线）。
    # 小节最后一个音的斜线（连到下一小节的音）也看。"sl." 印在斜线中段上方，斜线长（一直伸到小节线）时离中点可能有两三个线距：
    # 整段斜线（从这个音到同一根弦上的下一个音或小节线）上方都找。
    for note in notes:
        if note.slide and note.slide_x is not None:
            end = min((other.left for other in notes if other.string == note.string and other.left > note.right), default=bars[-1] if bars else note.slide_x)
            span = (min(note.slide_x - 1.5 * spacing, note.right), max(note.slide_x + 1.5 * spacing, end))
            note.legato = note.legato or _legato_text(ink, staff, span)


def _slung_ties(cleaned: np.ndarray, y: float, row: list[FretNote], bars: tuple[int, int], spacing: float) -> None:
    """延音弧线紧贴着弦线、托在两个数字之间（不从数字底下绕过去），离弦线太近，上面那条带里只剩弧底一小片。
    只看同弦同品、挨着的两个音中间，和头尾两个音到小节线之间；弦线已经抹掉。算不算延音还要看五线谱（_link_ties）或另一头（_link_across_bars）。"""
    top, bottom = int(round(y + max(2, int(round(0.1 * spacing))))) + 1, int(round(y + 0.9 * spacing))
    for first, second in zip(row, row[1:]):
        if (first.fret, first.dead, second.dead) == (second.fret, False, False) and _slung(cleaned[top:bottom, first.right + 1 : second.left], spacing) == "both":
            first.arc_next = True
    row[-1].arc_out |= _slung(cleaned[top:bottom, row[-1].right + 1 : bars[1] - 1], spacing) == "left"
    row[0].arc_in |= _slung(cleaned[top:bottom, bars[0] + 2 : row[0].left], spacing) == "right"


def _slung(window: np.ndarray, spacing: float) -> str | None:
    """弦线底下这一段里托着的弧线哪一头翘到弦线跟前：两头是 "both"；只有左（右）头、另一头沉下去伸到边上的是 "left"（"right"）。"""
    if window.size == 0:
        return None
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(window.astype(np.uint8), connectivity=8)
    if count < 2:
        return None
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_WIDTH]))
    x, _y, width, _height, area = (int(value) for value in stats[index])
    # 弧线从一个数字边上一直拉到另一个数字（小节线）边上；数字的边、斜线占不满。
    if width < 6 or width < 0.6 * window.shape[1] or area > 0.25 * spacing * width:
        return None
    edge = np.array([np.flatnonzero(column)[-1] for column in (labels[:, x : x + width] == index).T if column.any()], float)
    quarter = max(1, edge.size // 4)
    left, middle, right = edge[:quarter].mean(), edge[quarter:-quarter].mean(), edge[-quarter:].mean()
    if abs(left - right) <= 0.2 * spacing:
        return "both" if middle - (left + right) / 2.0 >= min(0.08 * spacing, 0.05 * width) else None
    # 跨小节的只看得到半道（最弯的地方可能在另一小节，这半道几乎是直的）：沉下去的那一头伸到小节线跟前，翘起来的那一头挨着弦线。
    side, reached = ("left", window.shape[1] - x - width) if left < right else ("right", x)
    return side if min(edge[0], edge[-1]) <= 0.3 * spacing and reached <= 0.2 * spacing else None


def _stem_arcs(ink: np.ndarray, staff: TabStaff, notes: list[FretNote]) -> None:
    """TAB 上方画着符干、符杠的谱，击弦、勾弦、延音的弧线画在符干顶上：一道往上拱的细弧线，两头各正对着一个音的符干。
    弧线底下同一根弦上挨着的两个音，前一个连到后一个。"""
    spacing = staff.spacing
    y0, y1 = max(0, int(staff.top - 5.5 * spacing)), int(staff.top - 0.2 * spacing)
    if y1 - y0 < 2 * spacing:
        return
    window = ink[y0:y1].astype(bool)
    tall = cv2.morphologyEx(ink[y0:y1], cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(round(1.2 * spacing)))))
    reach = max(1, int(round(0.25 * spacing)))

    def stemmed(x: float) -> bool:
        """数字正上方有一根符干，下端离 TAB 第一线不到 0.6 个线距。"""
        rows = np.flatnonzero(tall[:, max(0, int(x) - reach) : int(x) + reach + 1].any(axis=1))
        return rows.size > 0 and rows[-1] >= window.shape[0] - 0.6 * spacing

    ordered = sorted((note for note in notes if stemmed(note.x)), key=lambda note: note.x)
    if len(ordered) < 2:
        return
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(ink[y0:y1], connectivity=8)
    for index in range(1, count):
        x0, top, width, height, area = (int(value) for value in stats[index])
        x1 = x0 + width
        # 压着连音数字时，靠数字那一头的尾巴会被盖掉一截：两头不要求一样低。
        if top == 0 or width < max(6, 0.5 * spacing) or not 0.15 * spacing <= height <= 2.5 * spacing or height > width:
            continue
        edge = np.array([np.flatnonzero(column)[0] for column in (labels[:, x0:x1] == index).T], float)
        apex = int(round(np.flatnonzero(edge == edge.min()).mean()))
        length = float(np.hypot(1.0, np.diff(edge)).sum() + 1.0)
        rising, falling = np.diff(edge[: apex + 1]), np.diff(edge[apex:])
        if area > 0.25 * spacing * length or not 0.2 * width <= apex <= 0.8 * width or rising.max(initial=0) > 0 or falling.min(initial=0) < 0 or max(edge[0], edge[-1]) - edge.min() < 0.15 * spacing:
            continue
        start, stop = (min(ordered, key=lambda note: abs(note.x - x)) for x in (x0, x1))
        if start.x >= stop.x or abs(start.x - x0) > 0.6 * spacing or abs(stop.x - x1) > 0.6 * spacing:
            continue
        covered = [note for note in ordered if start.x <= note.x <= stop.x]
        for first, second in zip(covered, covered[1:]):
            if first.string == second.string and not first.slide_next:
                first.arc_next = True


def loose_exits(frames: list[np.ndarray], clean: np.ndarray | None, staff: TabStaff, notes: list[FretNote], bars: tuple[int, int]) -> None:
    """离数字稍远、一直画到旁边那根弦上的滑出斜线（直的或弯的）：一半以上的帧看得到，清洗图上也看得到才算（背景里东西的边每帧都在，清洗后就没了）。"""
    inks = [(255 - frame) >= 110 for frame in frames]
    for note in notes:
        if note.slide or note.arc_next or note.arc_out:
            continue
        end = int(min((other.left for other in notes if other.left > note.right), default=bars[1]) - 0.2 * staff.spacing)
        seen = [_loose_exit(ink, staff, note, end) for ink in inks]
        found = max((stroke for stroke in seen if stroke), key=seen.count, default=None)
        if found is None or 2 * sum(stroke is not None and stroke[0] == found[0] for stroke in seen) <= len(frames):
            continue
        again = found if clean is None else _loose_exit((255 - clean) >= 110, staff, note, end)
        if again is not None and again[0] == found[0]:
            note.slide, note.slide_x = found


def _loose_exit(ink: np.ndarray, staff: TabStaff, note: FretNote, end: int) -> tuple[str, float] | None:
    """从这个音的弦走到旁边那根弦，每一行都只有一小段墨、而且一路往右挪：滑出的方向和横坐标中点。
    弧线一行有两段，符干不往右挪，休止符有折返。两头的弦外面都要空着，不然是穿过去的别的笔画。"""
    spacing = staff.spacing
    x0, y = note.right + 2, staff.lines[note.string - 1]
    if end - x0 < 0.7 * spacing:
        return None
    for way, slash in ((1, "\\"), (-1, "/")):
        def row(part: float) -> np.ndarray:
            line = int(round(y + way * part * spacing))
            return ink[line, x0:end] if 0 <= line < ink.shape[0] else np.zeros(end - x0, bool)

        # 附点印在弦线上方半个线距以内，不算。
        if any(row(part).any() for part in (-0.9, -0.7, 1.5, 1.7)):
            continue
        centres = []
        for part in np.arange(0.2, 0.81, 0.05):
            columns = np.flatnonzero(row(part))
            if not columns.size or columns[-1] - columns[0] + 1 != columns.size or columns.size > 0.7 * spacing:
                break
            centres.append(float(columns.mean()))
        else:
            if centres[0] <= 1.5 * spacing and centres[-1] - centres[0] >= 0.35 * spacing and min(np.diff(centres)) >= -0.5:
                return slash, x0 + (centres[0] + centres[-1]) / 2.0
    return None


def _deepest(window: np.ndarray, side: int, arc: tuple[int, int], end: int) -> bool:
    """这截弧线的左端（end = 0）或右端（end = -1）是不是它最弯的地方（外沿离最远处不到两行）。"""
    pick = (lambda rows: -int(rows.min())) if side < 0 else (lambda rows: int(rows.max()))
    edge = [pick(rows) for rows in (np.flatnonzero(column) for column in window[:, arc[0] : arc[1]].T) if rows.size]
    return edge[end] >= max(edge) - 1


def _cut_arc(window: np.ndarray, xa: float, xb: float, spacing: float) -> bool:
    """被截掉中段的弧线（截图时那一块的有效范围到此为止，再往下是白的）：两个音之间只剩两截细笔，
    一截挨着前一个音、一截挨着后一个音，都往中间斜下去，底端齐平地断在同一行（差不到 0.12 个线距）。"""
    if xb - xa < 0.8 * spacing:
        return False
    lefts, rights = _arc_ends(window, xa, spacing, 1), _arc_ends(window, xb, spacing, -1)
    return any(abs(a - b) <= max(1, 0.12 * spacing) for a in lefts for b in rights)


def _arc_ends(window: np.ndarray, note_x: float, spacing: float, way: int) -> list[int]:
    """挨着这个音、往右（way = 1）或往左（-1）斜下去的细笔，各自的底端在哪一行：弧线靠着音的那一头。"""
    if window.shape[0] < 3:
        return []
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(window.astype(np.uint8), connectivity=8)
    ends: list[int] = []
    for index in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[index])
        if w < 0.3 * spacing or h < 0.25 * spacing or area > 0.3 * spacing * max(w, h):
            continue
        mask = labels[y : y + h, x : x + w] == index
        top = np.flatnonzero(mask[: max(1, h // 3)].any(axis=0)).mean()
        low = np.flatnonzero(mask[-max(1, h // 3) :].any(axis=0)).mean()
        if way * (low - top) > 0 and -0.3 * spacing <= way * (x + w / 2.0 - note_x) <= 0.9 * spacing:
            ends.append(y + h)
    return ends


def _legato_text(ink: np.ndarray, staff: TabStaff, span: tuple[float, float]) -> bool:
    """TAB 上方、斜线附近的 "sl."：一个细高的 l，左边挨着一个矮的 s 或右边挨着一个小点。

    H、P（击勾弦）是一整块、比 l 宽；五线谱伸下来的符干比一个线距长，都不算。
    """
    spacing = staff.spacing
    y0, y1 = max(0, int(staff.top - 2.5 * spacing)), max(0, int(staff.top - 0.3 * spacing))
    x0, x1 = max(0, int(span[0])), min(ink.shape[1], int(span[1]))
    if y1 <= y0 or x1 <= x0:
        return False
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(ink[y0:y1, x0:x1], connectivity=8)
    pieces = [tuple(int(value) for value in stats[index]) for index in range(1, count) if stats[index][4] >= 2]
    for index in range(1, count):
        # 顶着窗口上沿的是五线谱下方加线音的符头连着符干，上半截在窗口外面。
        if stats[index][cv2.CC_STAT_TOP] > 0 and _joined_sl(labels == index, tuple(int(value) for value in stats[index]), spacing):
            return True
    for lx, ly, lw, lh, _area in pieces:
        if not (0.4 * spacing <= lh <= 1.0 * spacing and lw <= 0.3 * spacing):
            continue
        bottom = ly + lh
        for px, py, pw, ph, _ in pieces:
            if px == lx and py == ly:
                continue
            near_bottom = abs(py + ph - bottom) <= 0.2 * spacing
            # 斜体的 l 下脚往左探，和 s 的外框可以贴着、略微重叠。
            s_left = near_bottom and px < lx and -0.1 * spacing <= lx - (px + pw) <= 0.4 * spacing and 0.2 * spacing <= ph <= 0.6 * spacing
            dot_right = near_bottom and 0 <= px - (lx + lw) <= 0.4 * spacing and max(pw, ph) <= 0.25 * spacing
            if s_left or dot_right:
                return True
    return False


def _joined_sl(mask: np.ndarray, box: tuple[int, int, int, int, int], spacing: float) -> bool:
    """连成一块的 "sl."（谱面小、放大后 s、l、点粘在一起）：左边几列只有下半截有墨（s），右边有一道从顶到底的竖笔（l）。
    H、P 左边那道竖笔也是从顶到底的，不算；低音谱表下方加线音的滑音斜线 "/" 也是左低右高，但没有哪一列从顶到底都有墨。"""
    x, y, width, height, _area = box
    if not (0.5 * spacing <= height <= 1.1 * spacing and 0.35 * spacing <= width <= 0.9 * spacing):
        return False
    part = mask[y : y + height, x : x + width]
    tops = np.array([np.flatnonzero(column)[0] if column.any() else height for column in part.T])
    low = tops >= 0.35 * height
    left = max(2, int(round(0.3 * width)))
    return bool(low[:left].all() and (part[:, left:].sum(axis=0) >= 0.7 * height).any() and (tops[left:] <= 0.15 * height).any())


def _arcs(window: np.ndarray, side: int, spacing: float, min_width: float = 1.0, along: bool = False, stroke: float = 0.25) -> list[tuple[int, int]]:
    """带里弯的细墨块的左右范围。min_width：至少多宽（线距）。along：粗细按外沿弧长算（五线谱延音线），否则按宽算（TAB 击勾弦）。
    stroke：平均最多多粗（线距）。"""
    out: list[tuple[int, int]] = []
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(window.astype(np.uint8), connectivity=8)
    for index in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[index])
        if w < min_width * spacing or h > 1.0 * spacing:
            continue
        mask = labels[:, x : x + w] == index
        # GP 的弧线是中间粗、两头尖的月牙：按外侧边缘量弯度（上方的弧看最上面一行，下方的弧看最下面一行）。
        pick = (lambda rows: rows.min()) if side < 0 else (lambda rows: rows.max())
        centres = np.array([pick(np.flatnonzero(column)) for column in mask.T if column.any()], float)
        if centres.size < 6:
            continue
        # 细：平均粗不到 stroke（0.25）个线距。五线谱的延音线按外沿的弧长算：又短又陡的连线（两头都在加线外的符头）弧长比宽长一截，
        # 按宽算会显得太粗。TAB 上按宽算：背景色块、锯齿杂块的外沿逐列折线长会把它们算细（按弧长约 0.18 以上）；
        # 弧顶粘着 H、P 字母的真弧线按宽算偏粗，按弧长只有 0.13 上下，不到 0.16 也算。
        length = float(np.hypot(1.0, np.diff(centres)).sum() + 1.0)
        if area > stroke * spacing * (length if along else w) and (along or area > 0.16 * spacing * length):
            continue
        quarter = centres.size // 4
        ends = (centres[:quarter].mean() + centres[-quarter:].mean()) / 2.0
        middle = centres[quarter:-quarter].mean()
        # 上方的弧（side = -1）中间更靠上（行号小），下方的反过来；至少弯 0.08 个线距。装饰音的短弧线按宽度算（宽的 5%）。
        if (ends - middle) * -side >= min(0.08 * spacing, 0.05 * w):
            out.append((x, x + w))
    return out


def legato_letters(notes: list[FretNote], letters: list[list[tuple[float, str]]], spacing: float) -> None:
    """TAB 上方印在两个音正中间的 H（击弦）、P（勾弦）：这两个音之间有弧线。弧线常压在旁边那根弦上，自己认不全。
    勾弦（pop）的 P 印在音的正上方，不在两个音中间。letters：每帧的 bass_attacks 结果，一半以上的帧都有才算。"""
    ordered = sorted(notes, key=lambda note: note.x)
    for first, second in zip(ordered, ordered[1:]):
        if first.string != second.string or first.fret == second.fret or first.dead or second.dead or first.slide_next or first.arc_next:
            continue
        kind, gap = ("H" if second.fret > first.fret else "pop"), second.x - first.x
        middle, reach = (first.x + second.x) / 2.0, min(0.25 * gap, gap / 2.0 - 0.5 * spacing)
        if sum(any(found == kind and abs(x - middle) <= reach for x, found in frame) for frame in letters) * 2 > len(letters):
            first.arc_next = True


def bass_attacks(image: np.ndarray, staff: TabStaff, bars: tuple[int, int] | None = None) -> list[tuple[float, str]]:
    """TAB 上方的拍弦 "S"、勾弦 "P"（和击弦的 "H"）字母：(中心横坐标, "slap" / "pop" / "H")。

    字母正对着它那个音，一般在 TAB 第一线上方一个线距；同一处还有 "sl."、"H" 时往上叠。按字母大小（约 0.65 个线距高）
    挑出连通块，再按竖笔分：一根贯穿的竖笔、上半截有圈是 P；两根竖笔是 H；没有竖笔、上中下都有横的弯是 S。
    """
    spacing = staff.spacing
    y0 = max(0, int(staff.top - 3.5 * spacing))
    y1 = max(y0, int(staff.top - 0.2 * spacing))
    x0, x1 = (bars[0], bars[-1]) if bars else (0, image.shape[1])
    ink = (image[y0:y1, x0:x1] < 128).astype(np.uint8)
    if ink.size == 0:  # 谱线贴着画面上沿，或框是空的：connectedComponents 遇到空图会抛异常
        return []
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    found: list[tuple[float, str]] = []
    scrapes: list[float] = []
    boxes = [tuple(int(value) for value in stats[index, :4]) for index in range(1, count)]
    for index in range(1, count):
        x, y, w, h = boxes[index - 1]
        # 碰到带子上沿的是从上面伸下来的（五线谱离 TAB 近时的符干、符尾、符杠），不是浮在 TAB 上方的字。
        if y == 0:
            continue
        if not (0.5 * spacing <= h <= 0.9 * spacing and 0.3 * spacing <= w <= 0.7 * spacing):
            continue
        letter = _attack_letter(labels[y : y + h, x : x + w] == index)
        if letter == "pop" and any(
            _period(box, x + w, y + h, spacing) for box in boxes
        ):
            # 刮弦 "P.S."：句点后面是 S。两个字母都不是勾弦、拍弦、闷音。
            after = next((k for k, box in enumerate(boxes) if 0 < box[0] - x - w <= 0.8 * spacing and abs(box[1] - y) <= 0.15 * spacing and abs(box[3] - h) <= 0.15 * spacing), None)
            if after is not None:
                ax, ay, aw, ah = boxes[after]
                if _attack_letter(labels[ay : ay + ah, ax : ax + aw] == after + 1) == "slap":
                    scrapes.append(x0 + ax + aw / 2.0)
                    continue
            # 闷音 "P.M."：P 后面紧跟一个句点（单独的勾弦 P 没有）。M 常伸过小节线被切掉，位置按整个字约两个线距宽估。
            found.append((x0 + x + 1.0 * spacing, "palm"))
            continue
        if letter is not None:
            found.append((x0 + x + w / 2.0, letter))
    return [item for item in found if item[0] not in scrapes]


def staff_attacks(image: np.ndarray, top: float, spacing: float, bars: tuple[int, int]) -> list[tuple[float, str, int, bool]]:
    """五线谱上方（谱表第一线 top 以上）单独一个的 "S"、"P" 字母：(中心横坐标, "slap" / "pop", 字高, 上头是不是被图的上沿切了)。

    这一带还有小节号、和弦名、段落字、指法、连音数字，单看一个字分不清（小节号的 5 就像 S）：
    是不是拍弦、勾弦由 _staff_letters 按整首定。旁边 0.3 个字高以内还有别的字（"sl."、"P.M."、和弦名、两位数）的不算。
    """
    bottom = int(top - 0.1 * spacing)
    if bottom < spacing:
        return []
    ink = (image[:bottom, bars[0] : bars[1]] < 128).astype(np.uint8)
    if ink.size == 0:
        return []
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    boxes = [tuple(int(value) for value in stats[index, :4]) for index in range(1, count)]
    found: list[tuple[float, str, int, bool]] = []
    for index, (x, y, w, h) in enumerate(boxes, start=1):
        if y + h == bottom or not (0.7 * spacing <= h <= 1.5 * spacing and 0.4 * spacing <= w <= 1.2 * spacing):
            continue
        letter = _attack_letter(labels[y : y + h, x : x + w] == index)
        if letter not in ("slap", "pop"):
            continue
        # 自己框里的碎块（S 上头被图的上沿切断时剩的钩尖）不算旁边的字。
        if any(
            other != index and not (x <= ox and ox + ow <= x + w and y <= oy and oy + oh <= y + h) and max(ox - x - w, x - ox - ow) <= 0.3 * h and min(oy + oh, y + h) > max(oy, y) and 0.08 * h <= oh <= 2 * h and ow <= 2 * h and ow * oh >= 4
            for other, (ox, oy, ow, oh) in enumerate(boxes, start=1)
        ):
            continue
        found.append((bars[0] + x + w / 2.0, letter, h, y == 0))
    return found


def _attack_letter(mask: np.ndarray) -> str | None:
    height, width = mask.shape
    # 竖笔是一整段连着的（S 右边那一列上下两截加起来也有那么长，但中间断开）。
    columns = np.array([_longest_run(mask[:, column]) >= 0.75 * height for column in range(width)])
    stems = 0
    previous = False
    for value in columns:
        if value and not previous:
            stems += 1
        previous = bool(value)
    if stems >= 2:
        return "H"
    if stems == 1:
        # P：竖笔右边只有上半截有墨（圈），下半截空着。
        stem = int(np.flatnonzero(columns)[-1])
        right = mask[:, stem + 1 :]
        if right.size == 0:
            return None
        # 下截从 3/4 高处算起（有的字体圈的底边落到六成高）；最下面是衬线（至少两行、约 15% 高），不算。字小时至少留一行。
        low = int(0.75 * height)
        upper, lower = right[: height // 2].sum(), right[low : max(low + 1, height - max(2, round(0.15 * height)))].sum()
        # 圈要往下伸到三分之一高以下："full" 里的 f 只在顶上勾一下。离竖笔一列以外才算（竖笔上半截常粗一列）。
        rows = np.flatnonzero(right[:low, 1:].any(axis=1))
        return "pop" if upper > 0 and lower <= 0.15 * upper and rows.size and rows[-1] >= 0.35 * height else None
    # S：上、中、下三段都有墨，左上和右下各有一笔（反过来的 Z 字形走向）。
    thirds = [mask[int(i * height / 3) : int((i + 1) * height / 3)].any() for i in range(3)]
    if not all(thirds):
        return None
    left_top = mask[: height // 3, : width // 2].sum()
    right_bottom = mask[2 * height // 3 :, width // 2 :].sum()
    middle = mask[height // 3 : 2 * height // 3]
    # 中段从左上斜到右下：中段的墨大致在中间。
    return "slap" if left_top > 0 and right_bottom > 0 and middle.sum() > 0 else None


def vibratos(image: np.ndarray, staff: TabStaff, bars: tuple[int, int] | None = None) -> list[tuple[float, float]]:
    """TAB 上方的揉弦波浪线（GP 画在揉弦那个音的正上方，往右延伸）：(左端, 右端) 横坐标。

    扁（不到 0.6 个线距高）、长（1.5 个线距以上）的一块，上沿一起一伏、至少三个峰。
    """
    spacing = staff.spacing
    y0 = max(0, int(staff.top - 3.5 * spacing))
    y1 = max(y0, int(staff.top - 0.2 * spacing))
    x0, x1 = (bars[0], bars[-1]) if bars else (0, image.shape[1])
    ink = (image[y0:y1, x0:x1] < 128).astype(np.uint8)
    if ink.size == 0:  # 谱线贴着画面上沿，或框是空的：connectedComponents 遇到空图会抛异常
        return []
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    found: list[tuple[float, float]] = []
    for index in range(1, count):
        x, y, w, h = (int(value) for value in stats[index, :4])
        if y == 0 or h > 0.6 * spacing or h < 0.2 * spacing or w < 1.5 * spacing:
            continue
        mask = labels[y : y + h, x : x + w] == index
        tops = np.where(mask.any(axis=0), mask.argmax(axis=0), h)
        # 峰和峰之间要真的落下去（落差四成高以上）：微微倾斜的符杠上沿也会一段段碰到最上面一行。
        peaks = 0
        dropped = True
        for value in tops:
            if value <= 1 and dropped:
                peaks += 1
                dropped = False
            elif value >= 0.4 * h:
                dropped = True
        if peaks >= 3:
            found.append((float(x0 + x), float(x0 + x + w)))
    return found


def staccato_dots(image: np.ndarray, staff: TabStaff, bars: tuple[int, int] | None = None) -> list[float]:
    """纯 TAB 上的跳音：数字正上方、TAB 第一线上方 0.4~2 个线距处一个孤立的实心小圆点。返回圆点中心的横坐标。"""
    spacing = staff.spacing
    y0 = max(0, int(staff.top - 2.0 * spacing))
    y1 = max(y0, int(staff.top - 0.3 * spacing))
    x0, x1 = (bars[0], bars[-1]) if bars else (0, image.shape[1])
    ink = (image[y0:y1, x0:x1] < 128).astype(np.uint8)
    if ink.size == 0:  # 谱线贴着画面上沿，或框是空的：connectedComponents 遇到空图会抛异常
        return []
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    letters = [tuple(int(value) for value in stats[index, :4]) for index in range(1, count) if stats[index, 3] >= 0.5 * spacing]
    found: list[float] = []
    for index in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[index])
        if y == 0 or y + h >= ink.shape[0]:
            continue
        # 字母后面的句点（"P.M."、"sl."）不是跳音。
        if any(_period((x, y, w, h), lx + lw, ly + lh, spacing) for lx, ly, lw, lh in letters):
            continue
        # 圆点：宽高差不多（0.12~0.4 个线距），填得满。
        if not (0.12 * spacing <= w <= 0.4 * spacing and 0.12 * spacing <= h <= 0.4 * spacing and 0.6 <= w / h <= 1.6):
            continue
        if area < 0.55 * w * h:
            continue
        found.append(x0 + x + w / 2.0)
    return found



def repeat_signs(image: np.ndarray, staves: list[tuple[tuple[float, ...], float]], bars: tuple[int, ...]) -> tuple[bool, bool]:
    """小节两头的反复记号：(左边是正向反复线, 右边是反向反复线)。staves 是 (谱线 y, 线距)，五线谱、TAB 各一组。

    反复线是粗细两道竖线加两个实心圆点，圆点在线间、上下对称地夹着谱表中线，和小节线隔不到 2.5 个线距
    （五线谱在第 2、3 间，四线 TAB 在第 1、3 间）。每组谱线上都找到这样一对点才算，跳音、附点只有一个点。
    有的软件 TAB 上的点和五线谱上隔得一样近，正好压着第 2、3 弦：五线谱上已经有一对时，TAB 上的点压着线也算。
    """
    left = right = bool(staves)
    for index, (lines, spacing) in enumerate(staves):
        left = left and _dot_pair(image, lines, spacing, bars[0], bars[0] + 2.5 * spacing, index > 0)
        right = right and _dot_pair(image, lines, spacing, bars[-1] - 2.5 * spacing, bars[-1] + 1, index > 0)
    return left, right


def ending_bracket(image: np.ndarray, top: float, spacing: float, bars: tuple[int, ...]) -> bool:
    """五线谱上方有没有房子记号（“1.”“2.”，反复时各走各的结尾）：一道横线从头一个音那儿盖过大半个小节，左端往下折一截竖笔。
    top 是最上面那条谱线的 y。连音括号短得多、中间断开写数字；延音弧线是弯的。
    shortcut: 只报有没有，不认第几遍、不写进 MusicXML 和 GP；要支持时再认数字。"""
    y1 = int(top - 1.5 * spacing)
    region = (image[: max(0, y1), max(0, bars[0]) : bars[-1]] < 128).astype(np.uint8)
    width = bars[-1] - bars[0]
    length = int(0.6 * width)
    if region.shape[0] < 2 * spacing or length < 5 * spacing:
        return False
    lines = cv2.morphologyEx(region, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(lines, connectivity=8)
    for index in range(1, count):
        x, y, _w, h, _area = (int(value) for value in stats[index])
        if h > 0.3 * spacing:
            continue
        hook = region[y : y + int(round(1.5 * spacing)), max(0, x - 1) : x + max(3, int(round(0.3 * spacing)))]
        if hook.shape[0] and (hook.sum(axis=0) >= 0.9 * 1.5 * spacing).any():
            return True
    return False


def _dot_pair(image: np.ndarray, lines: tuple[float, ...], spacing: float, x0: float, x1: float, on_line: bool = False) -> bool:
    height, width = image.shape[:2]
    left, right = max(0, int(x0)), min(width, int(x1))
    top, bottom = max(0, int(lines[0])), min(height, int(lines[-1]) + 1)
    ink = (image[top:bottom, left:right] < 128).astype(np.uint8)
    if ink.size == 0:
        return False
    whole = ink.copy()
    for y in lines:  # 抹掉谱线，线间的圆点才是单独一块
        row = int(round(y)) - top
        ink[max(0, row - 1) : row + 2] = 0
        if on_line and 2 <= row < ink.shape[0] - 2:
            # 上面或下面紧挨着有墨的那几列是压着线的圆点，线不抹。
            columns = (whole[row - 2] | whole[row + 2]).astype(bool)
            ink[row - 1 : row + 2, columns] = whole[row - 1 : row + 2, columns]
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    dots = []
    for index in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[index])
        if not (0.2 * spacing <= w <= 0.65 * spacing and 0.2 * spacing <= h <= 0.65 * spacing and 0.6 <= w / h <= 1.6):
            continue
        center = top + y + h / 2.0
        if area >= 0.55 * w * h and (on_line or min(abs(center - line) for line in lines) >= 0.25 * spacing):
            dots.append((left + x + w / 2.0, center))
    middle = (lines[0] + lines[-1]) / 2.0
    return any(
        abs(a[0] - b[0]) < 0.3 * spacing and abs((a[1] + b[1]) / 2.0 - middle) < 0.3 * spacing and 0.7 * spacing < b[1] - a[1] < 2.4 * spacing
        for a in dots
        for b in dots
    )


def bends(
    image: np.ndarray, staff: TabStaff, bank: Bank, bars: tuple[int, int] | None = None, ceiling: float | None = None
) -> list[tuple[float, float]]:
    """TAB 上方的推弦箭头：(箭头尖的横坐标, 推多少半音)。

    ceiling：上面五线谱的下沿（不往上找过它）。五线谱和 TAB 挨得近时（整页视图），压在五线谱最下面那条线上的实心符头
    顶上尖、往下变宽，像个箭头。

    GP 从音的右边画一道往上弯的线，顶上一个实心箭头，箭头上面标推几个全音（¼、½、¾、full）。弯线常跨过小节线，
    箭头落在下一小节里，所以这里只找箭头和标注，归到哪个音由 tabscore 按位置往前找。
    箭头：一块往上越来越窄的实心三角（顶上一两像素宽，往下半个线距内宽到 0.25 个线距以上）。
    标注：箭头上方 1.5 个线距以内的两个小数字（分子、分母）；没有数字的是 full。MusicXML 的 bend-alter 是半音数，等于全音数的两倍。
    """
    spacing = staff.spacing
    y0 = max(0, int(staff.top - 4.0 * spacing), int(np.ceil(ceiling)) if ceiling is not None else 0)
    y1 = max(y0, int(staff.top - 0.2 * spacing))
    x0, x1 = (bars[0], bars[-1]) if bars else (0, image.shape[1])
    ink = (image[y0:y1, x0:x1] < 128).astype(np.uint8)
    if ink.size == 0:  # 谱线贴着画面上沿，或框是空的：connectedComponents 遇到空图会抛异常
        return []
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    boxes = [tuple(int(value) for value in stats[index, :4]) for index in range(1, count)]
    found: list[tuple[float, float]] = []
    for index in range(1, count):
        x, y, w, h = boxes[index - 1]
        if y == 0 or h < 1.0 * spacing:
            continue
        mask = labels[y : y + h, x : x + w] == index
        head = mask[: max(3, int(round(0.5 * spacing)))]
        widths = head.sum(axis=1)
        if widths[0] > 3 or widths.max() < 0.25 * spacing:
            continue
        # 三角是实心的：尖上细的只有一两行就开始变宽（往上的符干细得长），最宽那一行以上每行都连成一段。
        thin = int(np.argmax(widths > 2)) if (widths > 2).any() else len(widths)
        widest = int(np.argmax(widths))
        if thin > 0.2 * spacing + 1 or any(_runs(row) > 1 for row in head[: widest]):
            continue
        tip_x = x0 + x + float(np.flatnonzero(mask[0]).mean())
        tip_y = y
        above = [
            box
            for box in boxes
            if 0.25 * spacing <= box[3] <= 0.8 * spacing
            and tip_y - 1.5 * spacing <= box[1] + box[3] <= tip_y
            and abs(x0 + box[0] + box[2] / 2.0 - tip_x) <= 1.0 * spacing
        ]
        # 箭头上面总印着幅度（分数或 full）：一个字都没有的不是推弦。
        if not above:
            continue
        digits = [box for box in above if box[3] <= 0.55 * spacing]
        amount = 2.0
        if len(digits) >= 2:
            # 分子在左上、分母在右下。
            digits.sort(key=lambda box: box[0])
            read = []
            for bx, by, bw, bh in (digits[0], digits[-1]):
                glyph = ink[by : by + bh, bx : bx + bw] > 0
                label, _score, _second = classify(_fit_glyph(glyph), bank)
                read.append(label)
            if all(label is not None and label.isdigit() and label != "0" for label in read):
                amount = 2.0 * int(read[0]) / int(read[1])
        found.append((tip_x, amount))
    return found


def _period(box: tuple[int, ...], right: float, bottom: float, spacing: float) -> bool:
    """box 是紧跟在字母（右沿 right、底边 bottom）后面的句点：小、底边齐平、左边贴着字母（可以稍微压进字母框里）。"""
    x, y, w, h = box[:4]
    return max(w, h) <= 0.4 * spacing and abs(y + h - bottom) <= 0.15 * spacing + 1 and -0.2 * spacing <= x - right <= 0.5 * spacing


def _runs(row: np.ndarray) -> int:
    return int(np.count_nonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))) == 1))

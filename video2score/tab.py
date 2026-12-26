"""读 TAB：压在弦线上的品位数字 → (弦, 品, 横坐标)，再按横坐标合成同时发声的一组。

输入是小节库里清洗后的小节图（白底黑字）和 measures.json 里的谱线位置。
弦从上往下数：第 1 弦是最上面那条线（音最高）。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache

import cv2
import numpy as np

from video2score.numbers import _DIGIT_BANKS, _fit_glyph, _glyph_corr, corr_all
from video2score.ocr import _font_paths, fit_gray

# 下面这些名字搬到了子模块；这里照样导出，原来的导入路径都还能用。
from video2score.tab_glyph import (  # noqa: F401
    _CLEAR_MARGIN, _EXTRA, _TWIN, MIN_MARGIN, MIN_SCORE, _Glyph, Bank, FretNote, Onset, TabStaff,
    _chamfer_decide, _circle_digit, _claim, _cluster, _columns, _digit_scores, _distinct, _end_height, _glyph_region, _glyphs, _keep_brackets,
    _large_digits, _longest_run, _on_string, _open_circle, _part_stacked, _ranked, _rejoin, _render, _shifted_corr,
    _string_bands, _tab_bank_from_fonts, _through_line, _trim_line_stubs, _union, _unit_rows, _widen, _without_rings,
    adapted_tab_bank, classify, tab_bank,
)
from video2score.tab_segment import (  # noqa: F401
    _MAX_SPLITS, _arc_side, _below_arc, _by_shape, _crop, _even_split, _join_slash, _largest_part, _looks_like_rest,
    _cut_digit, _in_symbol, _looks_like_x, _mend, _narrow, _paren_side, _read_glyph, _segment_note, _segments, _single_stroke,
    _slash_direction, _slash_prefix, _split_count, _split_run, _split_slash, _thick_stroke, _top_bar,
    _trim_sparse_edges, _without_tails, _x_beside,
)
from video2score.tab_marks import (  # noqa: F401
    _arc_ends, _arcs, _attach_slashes, _attack_letter, _between_slide, _cut_arc, _deepest, _dot_pair, _exit_slide,
    _flat_slash, _joined_sl, _legato_text, _lone_slash, _loose_exit, _period, _runs, _slung, _slung_ties, _stem_arcs, bass_attacks, bends, legato_letters,
    drop_ghost_slides, ending_bracket, loose_exits, mark_arcs, repeat_signs, staccato_dots, staff_attacks, vibratos,
)


def tab_staff(record: dict) -> TabStaff | None:
    """从 measures.json 的一条记录里取出 TAB 那组谱线（4、5、6 或 7 条中非五线谱的那组）。"""
    top = float(record["staff_top"])
    lines = [top + float(value) for value in record["lines"]]
    start = 0
    for item in record["layout"]:
        count = int(item[0])
        group = lines[start : start + count]
        start += count
        # layout 里标了类型就按标记（五弦 TAB 也是 5 条线）；旧作业没标，4、6、7 条的是 TAB。
        is_tab = item[2] == "tab" if len(item) > 2 else count in (4, 6, 7)
        if is_tab and count >= 4:
            return TabStaff(lines=tuple(group), spacing=(group[-1] - group[0]) / (count - 1))
    return None


def _digit_height(found: list[int], spacing: float) -> float:
    """这一小节的字高。只看够高的块：被弦线切成两半的斜线、碎块很多时，全体的中位数会被拉低。"""
    heights = np.array(found, float)
    heights = heights[heights >= 0.6 * np.percentile(heights, 90)]
    # 半截斜线能到七成字高，数字少的小节里会把中位数拉低，正常的 1 显得偏高、当成括号：够八成的占一半以上、
    # 又一样高（是数字，不是一两个背景高块），就只看它们。
    full = heights[heights >= 0.8 * np.percentile(heights, 90)]
    if 2 <= full.size < heights.size <= 2 * full.size and full.max() <= min(1.15 * full.min(), 1.25 * spacing):
        heights = full
    return float(np.median(heights))


def read_frets(
    image: np.ndarray,
    staff: TabStaff,
    bank: Bank | None = None,
    bars: tuple[int, int] | None = None,
) -> list[FretNote]:
    """找出压在弦线上的数字。image 是白底黑字的灰度小节图，bars 是左右小节线的横坐标。"""
    bank = bank or tab_bank()
    spacing = staff.spacing
    region, lines, size = _glyph_region(image, staff)
    glyphs = _glyphs(region, lines, spacing, size)
    if bars is not None:
        # 小节线抹掉后在弦线之间留下的小竖截，紧贴着小节线，会被认成 1。
        reach = 0.35 * spacing
        glyphs = [
            glyph
            for glyph in glyphs
            # 紧贴着小节线的斜线（滑入小节头一个音）留着。
            if not any(glyph.x0 - reach <= bar <= glyph.x1 + reach for bar in bars) or (glyph.width >= 0.3 * spacing and _single_stroke(glyph) and _slash_direction(glyph))
        ]
    if not glyphs:
        return []
    # 断成两截的斜线先拼回去再量字高：音少的小节里几截斜线会把字高拉低一截。
    tall = float(np.percentile([glyph.height for glyph in glyphs], 90))
    rows = [_join_slash(sorted((glyph for glyph in glyphs if glyph.string == string), key=lambda glyph: glyph.x0), tall) for string in range(staff.strings)]
    heights = [glyph.height for glyph in glyphs if not 0 <= glyph.string < staff.strings] + [glyph.height for row in rows for glyph in row]
    # 比弦距高出三成以上的不是字（休止符、弧线被弦线切下的一截），字少的小节里会把字高拉高：有一个字那么高的块就只看它们。
    typical = _digit_height([height for height in heights if 0.6 * size <= height <= 1.3 * size] or heights, size)
    notes: list[FretNote] = []
    for string, row in enumerate(rows):
        found: list[FretNote] = []
        lone: list[tuple[_Glyph, str]] = []
        for group in _groups(row, typical, region, lines[string], bool(staff.size)):
            read = _read_group(group, region, string, bank, typical)
            # 没有数字、只有一两块方向一致的斜笔（斜线常被弦线切成上下两半）：一道单独的斜线。
            slashes = [_lone_slash(glyph, region, bank, typical) for glyph in group] if not read and len(group) <= 2 else []
            if slashes and slashes[0] is not None and all(slash == slashes[0] for slash in slashes):
                box = _Glyph(min(g.x0 for g in group), min(g.y0 for g in group), max(g.x1 for g in group), max(g.y1 for g in group), np.zeros((1, 1), bool), string)
                lone.append((box, slashes[0]))
            found.extend(read)
        _attach_slashes(found, lone, typical)
        # 斜线后面的音分在另一组里（隔得稍远）：离斜线不到 1.2 个字宽，也算两个音之间的斜线。
        ordered = sorted(found, key=lambda note: note.x)
        for first, second in zip(ordered, ordered[1:]):
            if first.slide and not first.slide_next and first.slide_x is not None and second.left - first.slide_x <= 1.2 * typical:
                first.slide_next = True
            elif first.slide is None and second.slide_in is not None and second.left - first.right <= 2.0 * typical:
                # 斜线和后一个数字分在了一组（只看间距，和前一个数字隔得稍远一点就这样）：夹在两个挨着的音中间，是两音之间的。
                first.slide, first.slide_x, first.slide_next = second.slide_in, (first.right + second.left) / 2.0, True
                second.slide_in = None
            elif not first.slide_next:
                # 前一个音已经挂了斜线也看：很平的长斜线只截到左边一截，会被当成滑出；只截到右边一截，会被当成后一个音滑入。
                _between_slide(image, staff, first, second)
                if first.slide_next:
                    second.slide_in = None
        # 这根弦上最后一个音后面一直伸到小节线的斜线：连奏滑音连到下一小节（斜线贴着弦线，找字块时被当成弦线抹掉了）。
        # 已经挂了斜线的也看：长斜线只截到左边一截，会被当成滑出。小节线前两个线距里也是斜线才算伸过去的；闷音后面的是刮弦的波浪线。
        if ordered and bars is not None and (
            ordered[-1].slide is None
            or (not ordered[-1].legato and not ordered[-1].dead and _flat_slash(image, staff, ordered[-1].string, int(bars[-1] - 2 * spacing), bars[-1] - 2) is not None)
        ):
            _exit_slide(image, staff, ordered[-1], bars[-1])
        # 印在 TAB 里的四分休止、符干头和大字差不多高，会被勉强认成 1 或 7（0.6 出头）；大字的真 1、7 都在 0.8 以上。
        notes.extend(note for note in found if not (staff.size and note.fret in (1, 7) and note.score < 0.7))
    return sorted(notes, key=lambda note: (note.x, note.string))


def _groups(row: list[_Glyph], typical: float, region: np.ndarray, line: float, large: bool = False) -> list[list[_Glyph]]:
    """同一根弦上左右紧挨着的几个字是一个品位（10、12、17），括号也并进来。
    等宽字体的 1 很窄、两边留白多，按边量显得隔得远：中心距不到 1.15 个字高、中间又看不到弦线（一个数垫着一整块白底）的也算紧挨着。
    中心按字身量：2 后面粘着的一截平斜线不算。
    large：字比弦距大的谱（TabStaff.size），挨着的两个音边上也只隔三四成字高，要中心距不到 0.8 个字高才算一个数（两位数实测 0.6～0.7，挨着的两个音 0.9 以上）。"""
    groups: list[list[_Glyph]] = []
    for glyph in row:
        if groups:
            last = groups[-1][-1]
            near = glyph.x0 - last.x1 <= 0.55 * typical and not (large and glyph.x0 + glyph.x1 - last.x0 - last.x1 > 1.6 * typical)
            left, right = (_without_tails(item, typical) or item for item in (last, glyph))
            if not near and not large and min(last.width, glyph.width) <= 0.35 * typical and (right.x0 + right.x1 - left.x0 - left.x1) / 2.0 <= 1.15 * typical:
                row_y = int(round(line))
                near = bool((region[max(0, row_y - 2) : row_y + 3, last.x1 + 1 : glyph.x0 - 1].max(axis=0) < 60).mean() > 0.7)
            if near:
                groups[-1].append(glyph)
                continue
        groups.append([glyph])
    return groups


def _read_group(
    group: list[_Glyph],
    region: np.ndarray,
    string: int,
    bank: Bank,
    typical: float | None = None,
) -> list[FretNote]:
    """一组挨着的字：逐个认，在滑音斜线处拆成前后两个音，去掉括号。

    认不出的字、字母（TAB 谱号）会让它所在的那一段作废，不影响斜线另一边。
    """
    read: list[tuple[_Glyph, str | None, float, np.ndarray]] = []
    # 搭着弧线的数字：弧线往右伸是 "start"（从它开始击弦、勾弦），往左伸是 "stop"。
    arcs: dict[int, str] = {}
    joined: set[float] = set()  # 夹在两个数字中间的斜线（中心横坐标）
    for glyph in group:
        # 一两像素宽的细条（斜线、弦线抹剩的边）不是字，也不能把 "11" 隔成两个 "1"。
        if typical and glyph.width < 0.15 * typical:
            continue
        # 已经拼进前一个数字里的碎块。
        if read and read[-1][0].x0 <= glyph.x0 and glyph.x1 <= read[-1][0].x1 and glyph is not read[-1][0]:
            continue
        # 左右大半落在同组另一个更宽的块里的小块，是那个字（X、0）被切下来的一笔，不是斜线，也不单独算字。
        if any(
            other is not glyph and other.width > glyph.width and min(glyph.x1, other.x1) - max(glyph.x0, other.x0) >= 0.6 * glyph.width
            for other in group
        ):
            continue
        # 夹在两个数字中间、比数字矮一大截的短斜线是滑音（GP 画得很短，常被认成 7）。
        # 隔得远的两个音之间的斜线又长又平：宽过高的一笔，不管多长都不是数字。
        flat = typical and 0.4 * typical <= glyph.height < min(typical, glyph.width / 1.3) and _single_stroke(glyph)
        slash = _slash_direction(glyph) if typical and (flat or (glyph.height < 0.7 * typical and glyph.width < 1.6 * typical)) else None
        if slash is not None:
            read.append((glyph, slash, 0.0, np.zeros((20, 12), np.float32)))
            continue
        label, score, canvas = _read_glyph(glyph, region, bank)
        whole = _mend(glyph, region, typical) if typical and (label is None or score < 0.8) else None
        if whole is not None:
            whole_label, whole_score, whole_canvas = _read_glyph(whole, region, bank)
            if whole_label is not None and whole_label.isdigit() and whole_score >= 0.75 and whole_score > score:
                # 前面已经单独读过的左半截并进来了。
                while read and whole.x0 <= read[-1][0].x0 and read[-1][0].x1 <= whole.x1:
                    read.pop()
                read.append((whole, whole_label, whole_score, whole_canvas))
                continue
        # 被弦线穿过的半截斜线也像 X：没把握、又看不出两道交叉斜笔的不算 X。
        if label in ("x", "X") and score < 0.7 and not _looks_like_x(glyph):
            label = None
        # 整首自适应的 7 模板只剩一道斜笔时，斜线也会被很有把握地认成 7：7 顶上有一道横，斜线没有。
        if label == "7" and typical and glyph.height < 1.15 * typical and not _top_bar(glyph):
            slash = _slash_direction(glyph) if _single_stroke(glyph) else None
            if slash is not None:
                read.append((glyph, slash, 0.0, np.zeros((20, 12), np.float32)))
                continue
        # 斜线和旁边的数字粘成了一块（"6\\"、"/1"）：整块看也像一道斜线，先看切不切得出一个完整的数字，不然这一位就丢了。
        if typical and glyph.width > 0.7 * typical and glyph.height <= 1.2 * typical and (label is None or score < 0.7) and not _looks_like_x(glyph):
            pair = _split_slash(glyph, region, bank, 0.85 * typical)
            if pair is not None:
                # 斜线贴着后面的数字、前面紧挨着又有一个数字（"6/10"）：两音之间的滑音，不是前一个音滑出。
                if pair[0][1] in ("/", "\\") and read and (read[-1][1] or "").isdigit():
                    joined.add((pair[0][0].x0 + pair[0][0].x1) / 2.0)
                read.extend(pair)
                continue
        # 滑出的斜线（数字后面拖着的"\\"、"/"）和数字差不多高。认不成有把握的数字、又像斜线，就是它。
        # 闷音的 X 也是斜笔，认成 X 的不算。
        if typical and glyph.height < 1.15 * typical and glyph.width < 1.6 * typical and label not in ("x", "X") and (label is None or score < 0.7):
            slash = _slash_direction(glyph) if _single_stroke(glyph) or _thick_stroke(glyph, typical) and not _top_bar(glyph) else None
            if slash is not None:
                read.append((glyph, slash, 0.0, np.zeros((20, 12), np.float32)))
                continue
        if label is None and glyph.trimmed is not None and glyph.trimmed is not glyph and glyph.trimmed.height >= 0.5 * typical:
            label, score, canvas = _read_glyph(glyph.trimmed, region, bank)
        if (label is None or label.isdigit() and score < 0.75) and typical and glyph.height > 1.25 * typical:
            # 击勾弦的弧线从上面搭在数字上，连成一个高块：只留下面一个字高再认。已经勉强认成数字的，要认得准得多才换。
            cut = _below_arc(glyph, typical)
            if cut is not None:
                cut_label, cut_score, cut_canvas = _read_glyph(cut, region, bank)
                if cut_label is not None and cut_label.isdigit() and (label is None or cut_score >= max(0.85, score + 0.1)):
                    # 切出来的数字都读不太准，多半是压着背景的碎块，上面那截不当弧线；整块就认得出的只是蹭到弧线的一头，看不出往哪边伸。
                    if label is None and cut_score >= 0.7:
                        arcs[id(cut)] = _arc_side(glyph, cut)
                    glyph, label, score, canvas = cut, cut_label, cut_score, cut_canvas
        # 整块有半个高那么宽：括号和 1 都没这么宽（弧线的一头断开挂在 4 的脚下，整块会认成 1）。
        wide = glyph.width > 0.5 * glyph.height
        if label in ("(", ")", "1") and typical and (wide or glyph.height >= 1.15 * typical):
            # 两位数的 1 压着下面那根弦的斜线，隔一两行空白拼成了一个高块，会被当成括号：最大的一块墨自己就是很准的数字，用它。
            main = _largest_part(glyph)
            if main is not None and (0.7 if wide else 0.85) * typical <= main.height < 0.85 * glyph.height:
                main_label, main_score, main_canvas = _read_glyph(main, region, bank)
                if main_label is not None and main_label.isdigit() and main_score >= (0.7 if wide and main_label != "1" else 0.85):
                    glyph, label, score, canvas = main, main_label, main_score, main_canvas
        if label in ("(", ")", "1") and typical and glyph.height > 1.5 * typical:
            # 括号只比数字高三成左右。高出一半以上的是 "1" 和挂在下面的弧线（延音、sl.）、弦线残段连成的一块，
            # 模板认成括号或 1（后面又会被当成淡的括号）：只留上面一个字高再认，认成有把握的数字才换。
            cut = _below_arc(glyph, typical, upper=True)
            if cut is not None:
                cut_label, cut_score, cut_canvas = _read_glyph(cut, region, bank)
                if cut_label is not None and cut_label.isdigit() and cut_score >= 0.7:
                    glyph, label, score, canvas = cut, cut_label, cut_score, cut_canvas
        if label is None and typical and glyph.width > 0.9 * typical:
            # 斜线和数字粘成了一块（"\2"、"5/"）：竖着切开，一半是斜线、一半认得出数字就拆成两块。
            pair = _split_slash(glyph, region, bank)
            if pair is not None:
                read.extend(pair)
                continue
            cut_digit = _cut_digit(glyph, region, bank, typical)
            if cut_digit is not None:
                read.append(cut_digit)
                continue
            # 斜线斜穿过后面那个数字（"(5)\2"）：切不出认得的数字，但紧跟在一个音后面、左半截是完整的一道斜线，
            # 斜线记到前一个音上；剩下的当认不出的块（五线谱上有音时按符头补）。
            previous = read[-1][1] if read else None
            prefix = _slash_prefix(glyph, typical) if previous is not None and (previous.isdigit() or previous == ")") else None
            if prefix is not None:
                read.append(prefix)
                read.append((glyph, None, score, canvas))
                continue
        body = _without_tails(glyph, typical) if label is None and typical and glyph.width > 0.9 * typical else None
        if body is not None and body.height >= 0.85 * typical:
            body_label, body_score, body_canvas = _read_glyph(body, region, bank)
            if body_label is not None and body_label.isdigit() and body_score >= 0.7:
                glyph, label, score, canvas = body, body_label, body_score, body_canvas
        if label is None and _looks_like_x(glyph):
            # 闷音的 X 被弦线穿过、笔画粗细不一，模板对不上，看形状：两道斜笔交叉。
            label, score = "X", 0.6
        if label is None and typical and glyph.width > 1.1 * typical:
            crossed = _x_beside(glyph, region, bank, typical)
            if crossed is not None:
                glyph, label, score, canvas = crossed
        if label is None:
            # 数字和旁边拖出去的滑音线、弦线残段拼成了一块：只取最大的一块连通墨再认。
            # 不到半个字高的不是数字（右括号被弦线切成两半，剩下的一小截像个 1，"(2)" 会读成 21）。
            main = _largest_part(glyph)
            if main is not None and main.height >= 0.5 * typical:
                main_label, main_score, main_canvas = _read_glyph(main, region, bank)
                # 不够高的 "1" 是斜线的半截。
                if main_label is not None and main_label.isdigit() and not (main_label == "1" and main.height < 0.85 * typical):
                    glyph, label, score, canvas = main, main_label, main_score, main_canvas
        if label is None and bank is not tab_bank():
            # 整首自适应的模板里有和它很像的类、分不开时，退回通用模板再认一次（只出现一两次的字形）。
            label, score, canvas = _read_glyph(glyph, region, tab_bank())
        # 没把握的 1、不到八成字高的 7，可能是休止符、弧线、符干被弦线切下的一截。
        scrap = typical and score < 0.8 and (label == "1" or label == "7" and glyph.height < 0.8 * typical)
        if label == "7" and _looks_like_rest(glyph) or scrap and _in_symbol(glyph, region, typical):
            label = "rest"
        read.append((glyph, label, score, canvas))
    # 淡的括号常被认成 1：比一般数字高出一截、又紧挨着数字的 "1"，在数字左边是 "("，右边是 ")"。
    # 模板也常把左右括号认反：笔画看得出弯向的，按弯向定左右。
    if typical:
        brackets = [glyph.height for glyph, label, _score, _canvas in read if label in ("(", ")")]
        for index, (glyph, label, score, canvas) in enumerate(read):
            digits = [read[other][0].height for other in (index - 1, index + 1) if 0 <= other < len(read) and (read[other][1] or "").isdigit()]
            # 整小节只有一个 "(5)" 时字高是从括号来的：和已认出的那半边括号一样高、又高过旁边的数字，也算。
            pair = bool(brackets and digits) and glyph.height >= max(0.9 * max(brackets), 1.15 * max(digits))
            tall_one = label == "1" and (glyph.height >= 1.15 * typical or pair)
            if label not in ("(", ")") and not tall_one:
                continue
            after = read[index + 1][1] if index + 1 < len(read) else None
            before = read[index - 1][1] if index else None
            # 高 "1" 要挨着数字、括号或认不出的块（括号里的数字常常淡得认不出）才可能是括号。
            neighbours = [read[other][1] for other in (index - 1, index + 1) if 0 <= other < len(read)]
            beside = any(item is None or item.isdigit() or item in ("(", ")") for item in neighbours)
            side = _paren_side(glyph, typical) if label != "1" or beside else None
            if side is not None:
                read[index] = (glyph, side, score, canvas)
            elif label != "1" and len(read) == 1 and glyph.height <= 1.1 * typical and not _in_symbol(glyph, region, typical):
                # 括号不会单独一个，也比数字高、有弯度：和数字一样高的直竖笔是脚粗的 1。
                read[index] = (glyph, "1", score, canvas)
            elif tall_one and after is not None and after.isdigit():
                read[index] = (glyph, "(", score, canvas)
            elif tall_one and before is not None and before.isdigit():
                read[index] = (glyph, ")", score, canvas)
        # 一对括号正好夹着一个认不出的块：括号里只会是品位，放宽门槛按数字重认。
        for index in range(1, len(read) - 1):
            glyph, label, score, canvas = read[index]
            if label is None and read[index - 1][1] == "(" and read[index + 1][1] == ")":
                digit, digit_score, _margin = classify(canvas, bank, narrow=_narrow(glyph))
                if digit is not None and digit.isdigit() and digit_score >= 0.5:
                    read[index] = (glyph, digit, digit_score, canvas)
    # 一个数里的数字一样高：比后面那个数字矮两成以上的 "1" 是陡的滑音斜线（装饰音后面的 "4/6"）。
    for index, (glyph, label, score, canvas) in enumerate(read[:-1]):
        following = read[index + 1]
        if label == "1" and (following[1] or "").isdigit() and glyph.height < 0.8 * following[0].height:
            slash = _slash_direction(glyph)
            if slash is not None:
                read[index] = (glyph, slash, 0.0, canvas)
    segments, slides, leading = _segments(read)
    split_segments: list[list[tuple[_Glyph, str | None, float, np.ndarray]]] = []
    split_slides: list[tuple[str, float] | None] = []
    for segment, slide in zip(segments, slides):
        pieces = _split_run(segment)
        split_segments.extend(pieces)
        split_slides.extend([None] * (len(pieces) - 1) + [slide])
    segments, slides = split_segments, split_slides
    notes: list[FretNote] = []
    for index, segment in enumerate(segments):
        note = _segment_note(segment, string)
        if note is None:
            continue
        # 斜线在这个音后面：后面还有音就是从它滑到下一个音，没有就是滑出。
        if slides[index] is not None:
            note.slide, note.slide_x = slides[index]
            note.legato = note.slide_x in joined
        note.arc = next((arcs[id(item[0])] for item in segment if id(item[0]) in arcs), None)
        digits = [item[0] for item in segment if item[1] is not None and item[1].isdigit()]
        # 括号里的延音不算（括号比数字高，把字高拉高了）；一两个像素宽的细竖条是小节线、弦线的碎段，也不算。
        # 小一号的字是整个按比例缩小的，高宽比不变（1.4 以上，粗体的 4 只有 1.2：看宽度也缩到六成以下）；
        # 被弦线、光标削掉一截的普通数字只是变矮，宽度不变。
        note.small = bool(
            typical
            and digits
            and not note.paren
            and all(
                glyph.height < 0.8 * typical and glyph.width >= max(3, 0.2 * typical) and (glyph.height >= 1.3 * glyph.width or 1.15 * glyph.width <= glyph.height and glyph.width < 0.6 * typical)
                for glyph in digits
            )
        )
        if not notes:
            note.slide_in = leading
        notes.append(note)
    for note in notes[:-1]:
        note.slide_next = note.slide is not None
    return notes


def onsets(notes: list[FretNote], spacing: float) -> list[Onset]:
    """横坐标差不到半个线距、又不在同一根弦上的，是同时发声的和弦。"""
    groups: list[Onset] = []
    for note in sorted(notes, key=lambda item: item.x):
        if groups:
            last = groups[-1]
            if abs(note.x - last.x) <= 0.5 * spacing and all(item.string != note.string for item in last.notes):
                last.notes.append(note)
                last.x = float(np.mean([item.x for item in last.notes]))
                continue
        groups.append(Onset(x=note.x, notes=[note]))
    for group in groups:
        group.notes.sort(key=lambda item: item.string)
    return groups


def vote_frets(readings: list[list[FretNote]], spacing: float) -> list[FretNote]:
    """同一小节几帧各读一遍，按位置投票。

    同一根弦上横坐标差不到 0.6 个线距的读数算同一个音；一半以上的帧读到它才留下（单帧的缺笔、
    背景里的碎块只影响一两帧）。品位按置信度加权取票数最多的，括号、滑音按多数。
    """
    if len(readings) <= 1:
        return list(readings[0]) if readings else []
    pooled = sorted(
        ((frame, note) for frame, notes in enumerate(readings) for note in notes),
        key=lambda item: (item[1].string, item[1].x),
    )
    clusters: list[list[tuple[int, FretNote]]] = []
    for frame, note in pooled:
        if clusters:
            last = clusters[-1]
            centre = float(np.median([item.x for _f, item in last]))
            if last[0][1].string == note.string and abs(note.x - centre) <= 0.6 * spacing:
                last.append((frame, note))
                continue
        clusters.append([(frame, note)])
    voted: list[FretNote] = []
    for cluster in clusters:
        frames = {frame for frame, _note in cluster}
        # 一半以上的帧读到才算。只有两帧、只有一帧读到时，要读得很有把握（背景里的细竖线常在一帧里被认成 1）。
        if len(frames) * 2 < len(readings):
            continue
        if len(readings) == 2 and len(frames) == 1 and max(note.score for _f, note in cluster) < 0.8:
            continue
        weights: dict[int, float] = {}
        for _frame, note in cluster:
            weights[note.fret] = weights.get(note.fret, 0.0) + max(note.score, 0.3)
        fret = max(weights, key=lambda value: weights[value])
        members = [note for _frame, note in cluster if note.fret == fret]
        best = max(members, key=lambda note: note.score)
        paren = sum(note.paren for _f, note in cluster) * 2 > len(cluster)
        slides = [note.slide for _f, note in cluster if note.slide]
        slide = max(slides, key=slides.count) if len(slides) * 2 >= len(cluster) else None
        slide_next = slide is not None and sum(note.slide_next for _f, note in cluster) * 2 >= len(cluster)
        ins = [note.slide_in for _f, note in cluster if note.slide_in]
        slide_in = max(ins, key=ins.count) if len(ins) * 2 >= len(cluster) else None
        small = sum(note.small for _f, note in cluster) * 2 > len(cluster)
        arcs = [note.arc for _f, note in cluster if note.arc]
        arc = max(arcs, key=arcs.count) if len(arcs) * 2 >= len(cluster) else None
        dead = sum(note.dead for _f, note in cluster) * 2 > len(cluster)
        voted.append(
            FretNote(
                string=best.string,
                fret=fret,
                x=float(np.median([note.x for note in members])),
                left=best.left,
                right=best.right,
                score=best.score,
                paren=paren,
                slide=slide,
                slide_next=slide_next,
                slide_in=slide_in,
                slide_x=float(np.median([note.slide_x for _f, note in cluster if note.slide_x is not None])) if slide and any(note.slide_x is not None for _f, note in cluster) else None,
                dead=dead,
                arc=arc,
                small=small,
                legato=sum(note.legato for _f, note in cluster) * 2 > len(cluster),
                slur_next=sum(note.slur_next for _f, note in cluster) * 2 > len(cluster),
                canvases=best.canvases,
                others=tuple(value for value in weights if value != fret),
                weak=len(frames) * 2 == len(readings),
                slide_weak=slide is not None and len(slides) * 2 == len(cluster),
            )
        )
    # 斜线的位置正落在同一根弦上另一个音的数字上：那是 7 的斜笔被切下来当成了斜线，不是滑音。
    for note in voted:
        if note.slide and note.slide_x is not None and any(
            other is not note and other.string == note.string and abs(other.x - note.slide_x) <= 0.35 * spacing for other in voted
        ):
            note.slide, note.slide_next, note.slide_x = None, False, None
    return sorted(voted, key=lambda note: (note.x, note.string))


def fill_frets(voted: list[FretNote], extra: list[FretNote], spacing: float, min_score: float = 0.7) -> list[FretNote]:
    """清洗过的小节图上读到、各帧投票里没有的音补进来（原帧里被背景花纹、光标盖住的数字）。

    只补不改：同一根弦 0.6 个线距以内已经有音的不动；清洗图读得不够有把握的不补。
    """
    # 清洗图上字形大小不准（线重画过），补进来的音不算装饰音。
    # 它那道斜线的位置上各帧其实读到了一个音：斜线是被读歪的数字，去掉。
    def cleaned(note: FretNote) -> FretNote:
        fake = note.slide_x is not None and any(other.string == note.string and abs(other.x - note.slide_x) <= 0.6 * spacing for other in voted)
        if fake:
            return replace(note, small=False, slide=None, slide_next=False, slide_x=None)
        return replace(note, small=False)

    # 原帧被插画盖住时，背景纹理常被读成一串没把握的 "1"（相关值 0.6 出头），票还能过半；或者两位数被盖掉一位，
    # 只读出 "10" 里的 "1"。清洗图在同一处读得很有把握（0.85 以上）就信清洗图：投票结果里没把握的、或者品位只是
    # 清洗图那个数的一部分的，落在清洗图那个数字范围里就换掉。
    sure = [note for note in extra if note.score >= 0.85]
    replaced = [
        note
        for note in voted
        if any(
            other.string == note.string
            and other.left - 0.6 * spacing <= note.x <= other.right + 0.6 * spacing
            # 清洗图把两位数拆成两个一位数时（字距被重画的线撑开）不能拿它换：位数不能比投票结果少。
            and len(str(other.fret)) >= len(str(note.fret))
            and (note.score < 0.75 or (note.fret != other.fret and str(note.fret) in str(other.fret)))
            for other in sure
        )
    ]
    voted = [note for note in voted if note not in replaced]
    for note in voted:
        if note.slide_weak and any(
            other.string == note.string and other.fret == note.fret and abs(other.x - note.x) <= 0.6 * spacing and other.slide is None
            for other in extra
        ):
            note.slide, note.slide_next, note.slide_x = None, False, None
    # 只有一半的帧读到的音（只有两帧时就是一帧），清洗图同一处读不出同一个品（或读得没把握）的，多半是背景纹理。
    voted = [
        note
        for note in voted
        if not note.weak
        or any(other.string == note.string and other.fret == note.fret and abs(other.x - note.x) <= 0.6 * spacing and other.score >= 0.85 for other in extra)
    ]
    added = [
        cleaned(note)
        for note in extra
        # 落在已有的两位数里面的是它的一位（清洗图重画的弦线把字距大的两位数隔成了两个数）。
        if note.score >= min_score
        and not any(other.string == note.string and (abs(other.x - note.x) <= 0.6 * spacing or other.left <= note.right and note.left <= other.right) for other in voted)
    ]
    # 反过来也一样：各帧把后面那个数字（7 的斜笔）读成了斜线，清洗图在斜线的位置上读出了一个音，这道斜线去掉。
    for note in voted:
        if note.slide and note.slide_x is not None and any(
            other.string == note.string and abs(other.x - note.slide_x) <= 0.35 * spacing for other in added
        ):
            note.slide, note.slide_next, note.slide_x = None, False, None
    return sorted(voted + added, key=lambda note: (note.x, note.string))

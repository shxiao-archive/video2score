"""读 TAB 时处理一组挨在一起的字形：拆连写的数字串、认括号和 X、辨别斜线和弧线、读出单个字形的品位。

由 tab._read_group 调用，并由 tab 再导出。
"""

from __future__ import annotations

import cv2
import numpy as np
from video2score.numbers import corr_all
from video2score.ocr import fit_gray
from video2score.tab_glyph import MIN_MARGIN, MIN_SCORE, _Glyph, Bank, FretNote, _digit_scores, _longest_run, classify


def _looks_like_rest(glyph: _Glyph) -> bool:
    """GP 画在 TAB 里的八分、十六分休止符：像 7，但左上角是一个实心圆头。
    粗体的 7 顶横很厚，左上角也几乎填满；但它最顶上几行墨从左连到右，圆头顶上只有左边一小段（约半个字宽），
    或者左边是圆头、隔一段空右边是斜笔的头，整道横在它们下面（7 的横在最顶上，左边的竖衬线在横的下面）。"""
    height, width = glyph.mask.shape
    corner = glyph.mask[: max(1, height // 3), : max(1, width // 2)]
    top = glyph.mask[: max(1, round(0.15 * height))]
    third = width // 3 + 1
    filled = float(corner.mean())
    for row in top:
        if _longest_run(row) >= 0.75 * width:
            return False
        if filled >= 0.5 and row[:third].any() and row[-third:].any() and _longest_run(~row[np.argmax(row) :]) >= 0.15 * width:
            return True
    return filled >= 0.55


def _mend(glyph: _Glyph, region: np.ndarray, typical: float) -> _Glyph | None:
    """淡而细的数字，笔画最淡的地方不到墨的门槛（110），断成几块。门槛放到 80 再看：它和旁边的碎块连成一整块、
    正好一个数字那么大，就用那一整块；本来就没断的、连上别的东西的返回 None。"""
    x0, y0 = max(0, int(glyph.x0 - typical)), max(0, int(glyph.y0 - 0.5 * typical))
    area = region[y0 : int(glyph.y1 + 0.5 * typical), x0 : int(glyph.x1 + typical)]
    _count, labels, stats, _centroids = cv2.connectedComponentsWithStats((area >= 80).astype(np.uint8), connectivity=8)
    own = labels[glyph.y0 - y0 : glyph.y1 - y0, glyph.x0 - x0 : glyph.x1 - x0][glyph.mask]
    own = own[own > 0]
    if own.size == 0:
        return None
    index = int(np.bincount(own).argmax())
    x, y, width, height, _area = (int(value) for value in stats[index])
    # 字高是连着碎块一起量的，会偏小：上限放宽一点。
    if not 0.85 * typical <= height <= 1.25 * typical or not 0.5 * height <= width <= 0.85 * height:
        return None
    mask = labels[y : y + height, x : x + width] == index
    if cv2.connectedComponents((mask & (area[y : y + height, x : x + width] >= 110)).astype(np.uint8), connectivity=8)[0] < 3:
        return None
    return _Glyph(x0 + x, y0 + y, x0 + x + width, y0 + y + height, mask, glyph.string)


def _in_symbol(glyph: _Glyph, region: np.ndarray, typical: float) -> bool:
    """认得没把握的“1”“7”是不是画在 TAB 里的大记号（休止符、滑落的弧线、残留的符干）被弦线切下的一截：
    弦线去掉（和竖向笔画交叉的地方留着）以后，它所在的那一整块墨有 1.6 个字高以上、又不比高宽多少（又宽又扁的是搭在数字上的延音弧）。
    自己不到八成字高的本来就不像一个完整的数字，那一整块高过 1.2 个字高就算。"""
    x0, x1 = max(0, int(glyph.x0 - 3 * typical)), int(glyph.x1 + 3 * typical)
    solid = (region[:, x0:x1] >= 110).astype(np.uint8)
    flat = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((1, max(3, int(round(1.2 * typical)))), np.uint8))
    upright = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((max(4, int(round(0.3 * typical))), 1), np.uint8))
    _count, labels, stats, _centroids = cv2.connectedComponentsWithStats(solid & ~(flat & ~upright), connectivity=8)
    own = labels[glyph.y0 : glyph.y1, glyph.x0 - x0 : glyph.x1 - x0][glyph.mask]
    own = own[own > 0]
    if own.size == 0:
        return False
    _x, _y, width, height, _area = stats[np.bincount(own).argmax()]
    return bool(height >= (1.2 if glyph.height < 0.8 * typical else 1.6) * typical and width <= 1.3 * height)


def _segments(
    read: list[tuple[_Glyph, str | None, float, np.ndarray]],
) -> tuple[list[list[tuple[_Glyph, str | None, float, np.ndarray]]], list[tuple[str, float] | None], str | None]:
    """把认出的字按斜线、括号分成一个个音（每段一个音），返回各段、挂在各段后面的斜线和开头的滑入。"""
    segments: list[list[tuple[_Glyph, str | None, float, np.ndarray]]] = [[]]
    slides: list[tuple[str, float] | None] = [None]
    leading: str | None = None
    for item in read:
        # 滑音斜线、休止符、认不出的块都把一组拆开：两边各自成音，认不出的那块不牵连别人。
        if item[1] in ("/", "\\", "rest", None):
            if item[1] in ("/", "\\"):
                if any(segments):
                    # 挂到前面最近的一个音上（")" 之后已经开了一个空段）。
                    last = max(index for index, segment in enumerate(segments) if segment)
                    slides[last] = (item[1], (item[0].x0 + item[0].x1) / 2.0)
                else:
                    # 前面还没有音：滑入到后面那个音。
                    leading = item[1]
            segments.append([])
            slides.append(None)
            continue
        # 左括号开始一个新音，右括号结束一个音："(11)11" 是两个音。闷音的 X 自己就是一个音，不和数字拼。
        crossed = any((part[1] in ("x", "X") or item[1] in ("x", "X")) and part[1] != "(" for part in segments[-1]) and item[1] != ")"
        if item[1] == "(" and segments[-1] or crossed:
            segments.append([])
            slides.append(None)
        current = segments[-1]
        # 品位最多两位："(" 后面的第三个字只能是右括号（它常被认成 1）。
        if current and current[0][1] == "(" and len(current) == 3 and item[1] != ")":
            item = (item[0], ")", item[2], item[3])
        # 品位不以 0 开头、不超过 24："(0"、"(6" 后面紧跟的 "1" 是右括号。
        if len(current) == 2 and current[0][1] == "(" and current[1][1] in tuple("03456789") and item[1] == "1":
            item = (item[0], ")", item[2], item[3])
        current.append(item)
        if item[1] == ")":
            # 以 ")" 收尾、前面没有 "("、开头却是个 "1"：淡的左括号只剩一截竖笔。
            if len(current) >= 3 and current[0][1] == "1" and not any(part[1] == "(" for part in current):
                current[0] = (current[0][0], "(", current[0][2], current[0][3])
            segments.append([])
            slides.append(None)
    return segments, slides, leading


def _paren_side(glyph: _Glyph, typical: float) -> str | None:
    """括号的弯向：中间一段墨比顶、底两段的平均偏左是 "("，偏右是 ")"。
    看曲率而不是和顶比，斜着的直竖笔（斜体的 1）不算弯；偏得不到 0.1 个字高、或哪一段没有墨，返回 None。"""
    height = glyph.mask.shape[0]
    band = max(1, height // 5)
    centers = []
    for start in (0, (height - band) // 2, height - band):
        columns = np.nonzero(glyph.mask[start : start + band])[1]
        if columns.size == 0:
            return None
        centers.append(float(columns.mean()))
    bend = centers[1] - 0.5 * (centers[0] + centers[2])
    if abs(bend) < 0.1 * typical:
        return None
    return "(" if bend < 0 else ")"


def _below_arc(glyph: _Glyph, typical: float, upper: bool = False) -> _Glyph | None:
    """高块里下面一个字高的那一截（去掉搭在上面的弧线），左右收到有墨的列。upper：反过来留上面那一截（弧线挂在下面）。"""
    keep = int(round(1.05 * typical))
    if glyph.height <= keep:
        return None
    start = 0 if upper else glyph.height - keep
    part = glyph.mask[start : start + keep]
    # 只留最大的一块（数字本身）：旁边断开的弦线残段、弧线的尾巴不要。
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(part.astype(np.uint8), connectivity=8)
    if count < 2:
        return None
    part = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    columns = np.flatnonzero(part.any(axis=0))
    rows = np.flatnonzero(part.any(axis=1))
    if columns.size == 0 or rows.size == 0:
        return None
    part = part[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
    y0 = glyph.y0 + start + int(rows[0])
    x0 = glyph.x0 + int(columns[0])
    return _Glyph(x0, y0, x0 + part.shape[1], y0 + part.shape[0], part, glyph.string)


def _looks_like_x(glyph: _Glyph) -> bool:
    """两道斜笔交叉的 X：宽高差不多，缩到 16×16 后两条对角线上几乎都是墨，上下边正中、左右边正中是空的。"""
    if not 0.6 <= glyph.width / max(1, glyph.height) <= 1.6 or glyph.height < 6:
        return False
    small = cv2.resize(glyph.mask.astype(np.uint8), (16, 16), interpolation=cv2.INTER_AREA) > 0
    grown = cv2.dilate(small.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    steps = range(2, 14)
    main = np.mean([grown[i, i] for i in steps])
    anti = np.mean([grown[i, 15 - i] for i in steps])
    edges = [small[0:3, 6:10], small[13:16, 6:10], small[6:10, 0:3], small[6:10, 13:16]]
    return bool(main >= 0.85 and anti >= 0.85 and all(edge.mean() < 0.25 for edge in edges))


def _x_beside(glyph: _Glyph, region: np.ndarray, bank: Bank, typical: float) -> tuple[_Glyph, str, float, np.ndarray] | None:
    """波浪线（刮弦、揉弦）的一头粘着 X，连成比一个字宽的一块：左端或右端一个字宽的那截，形状和模板都像 X 才算。"""
    for part in (0.8, 0.9):
        width = int(round(part * typical))
        for crop in (_crop(glyph, 0, width), _crop(glyph, glyph.width - width, glyph.width)):
            if crop is None or crop.height < 0.85 * typical or not _looks_like_x(crop):
                continue
            label, score, canvas = _read_glyph(crop, region, bank)
            if label in ("x", "X") and score >= 0.7:
                return crop, "X", score, canvas
    return None


def _crop(glyph: _Glyph, x0: int, x1: int) -> _Glyph | None:
    """块里 [x0, x1) 这几列，收紧到有墨的范围。"""
    part = glyph.mask[:, x0:x1]
    rows = np.flatnonzero(part.any(axis=1))
    columns = np.flatnonzero(part.any(axis=0))
    if rows.size == 0 or columns.size == 0:
        return None
    part = part[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
    left, top = glyph.x0 + x0 + int(columns[0]), glyph.y0 + int(rows[0])
    return _Glyph(left, top, left + part.shape[1], top + part.shape[0], part, glyph.string)


def _split_slash(glyph: _Glyph, region: np.ndarray, bank: Bank, tall: float = 0.0) -> list[tuple[_Glyph, str | None, float, np.ndarray]] | None:
    """一块切成左右两半：一半是一笔斜线、另一半认得出数字（相关值 0.7 以上）。斜线在左右都试。
    tall：数字那一半至少这么高（一道斜线切下的半截只有半个字高，会被认成 1），而且要认得很准（0.85 以上）。给了它，
    斜线那一半也可以是弦线抹剩的矮残段（不到半个数字高、又细，看不出是一笔）；4 的左半截有七成高，不会当成残段。"""
    best = None
    for cut in range(int(0.3 * glyph.width), int(0.7 * glyph.width) + 1):
        left, right = _crop(glyph, 0, cut), _crop(glyph, cut, glyph.width)
        if left is None or right is None:
            continue
        for slash_part, digit_part, slash_first in ((left, right, True), (right, left, False)):
            if digit_part.height < tall:
                continue
            stub = slash_part.height < 0.5 * tall and int(slash_part.mask.sum(axis=0).max()) <= 0.35 * tall
            direction = _slash_direction(slash_part) if stub or _single_stroke(slash_part) or tall and _thick_stroke(slash_part, tall) else None
            if direction is None:
                continue
            label, score, canvas = _read_glyph(digit_part, region, bank)
            if label is None or not label.isdigit() or score < (0.85 if tall else 0.7):
                continue
            if best is None or score > best[0]:
                slash_item = (slash_part, direction, 0.0, np.zeros((20, 12), np.float32))
                digit_item = (digit_part, label, score, canvas)
                best = (score, [slash_item, digit_item] if slash_first else [digit_item, slash_item])
    return best[1] if best else None


def _cut_digit(glyph: _Glyph, region: np.ndarray, bank: Bank, typical: float) -> tuple[_Glyph, str, float, np.ndarray] | None:
    """数字的一边粘着滑音斜线的残段（被弦线切碎了，看不出是一笔）：在数字该有的宽度（0.5~0.8 个字高）上逐列试着切，
    取最像的。残段要又矮又细（不到半个字高），数字要一个字高、相关值 0.78 以上而且比第二像的数字高出 0.05；
    切偏一列 6 就会像 5，有圈的按圈数挑候选。
    斜线不在这里认：切齐了数字的边，两音之间、到小节线之间那一段（_between_slide、_exit_slide）会再看。"""
    from video2score.marks import _HOLES, _holes

    best = None
    for width in range(int(round(0.5 * typical)), min(int(round(0.8 * typical)), glyph.width - 1) + 1):
        for digit, rest in (
            (_crop(glyph, 0, width), _crop(glyph, width, glyph.width)),
            (_crop(glyph, glyph.width - width, glyph.width), _crop(glyph, 0, glyph.width - width)),
        ):
            if digit is None or rest is None or not 0.85 * typical <= digit.height <= 1.15 * typical:
                continue
            if rest.height > 0.5 * typical or int(rest.mask.sum(axis=0).max()) > 0.35 * typical:
                continue
            canvas = fit_gray(np.where(digit.mask, region[digit.y0 : digit.y1, digit.x0 : digit.x1], 0))
            allowed = _HOLES.get(_holes(digit.mask), "0123456789")
            scores: dict[str, float] = {}
            for (label, _template), score in zip(bank, corr_all(canvas, bank)):
                if label in allowed or not label.isdigit():
                    scores[label] = max(score, scores.get(label, -1.0))
            label = max(scores, key=lambda item: scores[item])
            second = max((score for other, score in scores.items() if other != label and other.isdigit()), default=-1.0)
            # 1 太窄，切多宽都像：不在这里认。
            if not label.isdigit() or label == "1" or scores[label] < 0.78 or scores[label] - second < 0.05:
                continue
            if best is None or scores[label] > best[2]:
                best = (digit, label, scores[label], canvas)
    return best


def _slash_prefix(glyph: _Glyph, typical: float) -> tuple[_Glyph, str, float, np.ndarray] | None:
    """块的左半截（切在三成到七成宽之间）是不是完整的一道斜线：一笔、够高（六成字高以上）、斜得出方向。"""
    for cut in range(int(0.7 * glyph.width), int(0.3 * glyph.width) - 1, -1):
        part = _crop(glyph, 0, cut)
        if part is None or part.height < 0.6 * typical or not _single_stroke(part):
            continue
        direction = _slash_direction(part)
        if direction is not None:
            return (part, direction, 0.0, np.zeros((20, 12), np.float32))
    return None


def _largest_part(glyph: _Glyph) -> _Glyph | None:
    """块里最大的一块连通墨（有不止一块时），收紧到它的范围。"""
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(glyph.mask.astype(np.uint8), connectivity=8)
    if count < 3:
        return None
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, _area = (int(value) for value in stats[index])
    part = labels[y : y + h, x : x + w] == index
    return _Glyph(glyph.x0 + x, glyph.y0 + y, glyph.x0 + x + w, glyph.y0 + y + h, part, glyph.string)


def _join_slash(group: list[_Glyph], typical: float) -> list[_Glyph]:
    """斜线穿过弦线的地方跟着弦线被抹掉，断成一高一低两截（各不到七成字高）：两截斜的方向一样、首尾挨着的拼回一道。"""
    out: list[_Glyph] = []
    for glyph in group:
        before = out[-1] if out else None
        if before is not None and max(before.height, glyph.height) < 0.7 * typical and -0.15 * typical <= glyph.x0 - before.x1 <= 0.15 * typical:
            slash = _slash_direction(glyph)
            top, bottom = min(before.y0, glyph.y0), max(before.y1, glyph.y1)
            rising = glyph.y1 < before.y1 and glyph.y0 < before.y0
            falling = glyph.y1 > before.y1 and glyph.y0 > before.y0
            if slash is not None and slash == _slash_direction(before) and (rising if slash == "/" else falling) and bottom - top <= 1.2 * typical:
                mask = np.zeros((bottom - top, glyph.x1 - before.x0), bool)
                for part in (before, glyph):
                    mask[part.y0 - top : part.y1 - top, part.x0 - before.x0 : part.x1 - before.x0] |= part.mask
                out[-1] = _Glyph(before.x0, top, glyph.x1, bottom, mask, glyph.string)
                continue
        out.append(glyph)
    return out


def _without_tails(glyph: _Glyph, typical: float) -> _Glyph | None:
    """字的一边或两边拖着一截细尾巴（两音之间的斜线末端碰到了数字）：竖着只有三分之一个字高的列从两头裁掉。没有可裁的返回 None。"""
    rows = np.arange(glyph.height)[:, None]
    tall = np.where(glyph.mask, rows, -1).max(axis=0) - np.where(glyph.mask, rows, glyph.height).min(axis=0) + 1
    columns = np.flatnonzero(tall > 0.35 * typical)
    if columns.size == 0 or (columns[0] == 0 and columns[-1] == glyph.width - 1):
        return None
    return _crop(glyph, int(columns[0]), int(columns[-1]) + 1)


def _arc_side(glyph: _Glyph, digit: _Glyph) -> str:
    """去掉的那截弧线在数字右边多还是左边多。"""
    top = glyph.mask[: digit.y0 - glyph.y0]
    ys, xs = np.nonzero(top)
    centre = (digit.x0 + digit.x1) / 2.0 - glyph.x0
    return "start" if xs.size and float(xs.mean()) > centre else "stop"


def _split_run(
    segment: list[tuple[_Glyph, str | None, float, np.ndarray]],
) -> list[list[tuple[_Glyph, str | None, float, np.ndarray]]]:
    """挨得很近的一串数字（"10-10-10"、"8-10-8"）被并成一段：品位最多两位，三个以上时从最宽的空隙开始拆，
    拆到每段不超过两位为止（两位数里两个字挨得最近）。空隙按字的中心量："1" 很窄，按边量 "12" 里面的空反而显得大。
    只有两个字、合起来不是品位（以 0 开头、超过 24），中心又隔着一个字高以上的，是挨着的两个音（"0-6"、"3-5"）。"""
    if len(segment) < 2 or not all(label is not None and label.isdigit() for _g, label, _s, _c in segment):
        return [segment]
    if len(segment) == 2:
        (first, a, _s, _c), (second, b, _t, _d) = segment
        apart = (second.x0 + second.x1 - first.x0 - first.x1) / 2.0 >= max(first.height, second.height)
        return [segment[:1], segment[1:]] if apart and _split_count([a, b]) == 1 else [segment]
    if len(segment) >= 4 and _split_count([label for _g, label, _s, _c in segment]) <= _MAX_SPLITS:
        even = _even_split(segment)
        if even is not None:
            return even
    gaps = [(b[0].x0 + b[0].x1) / 2.0 - (a[0].x0 + a[0].x1) / 2.0 for a, b in zip(segment, segment[1:])]
    cuts: set[int] = set()
    order = sorted(range(len(gaps)), key=lambda i: -gaps[i])
    if len(segment) == 3:
        # 两处空隙差不多宽时，"911" 只能是 9 和 11，拆出 91 的不要。
        labels = [label for _g, label, _s, _c in segment]
        order.sort(key=lambda i: _split_count(labels[1:] if i == 0 else labels[:2]) == 1)
    for index in order:
        cuts.add(index)
        pieces = [[segment[0]]]
        for position, item in enumerate(segment[1:]):
            if position in cuts:
                pieces.append([])
            pieces[-1].append(item)
        if all(len(piece) <= 2 for piece in pieces):
            return pieces
    return [segment]


# _even_split 逐个试所有拆法：12 个字的串最多 233 种（全是能配成两位数的字时）。超过这个数的长串退回按空隙拆，免得一串 "1" 拖慢。
_MAX_SPLITS = 233


def _split_count(labels: list[str]) -> int:
    """一串数字有几种合法拆法（每段一位，或不以 0 开头、不超过 24 的两位）。"""
    counts = [1] + [0] * len(labels)
    for end in range(1, len(labels) + 1):
        counts[end] = counts[end - 1]
        if end >= 2 and labels[end - 2] != "0" and int(labels[end - 2] + labels[end - 1]) <= 24:
            counts[end] += counts[end - 2]
    return counts[-1]


def _even_split(segment: list) -> list[list] | None:
    """四个字以上的一串：在所有合法的拆法里（两位数不超过 24、不以 0 开头）挑各音间距最均匀、两位数里两个字又挨得够近的。
    排得很密的十六分音符（"12-12-12-12"）两个音之间的空比 "12" 里面还小，按空隙拆不对，但连着的音间距是均匀的。"""
    centres = [(item[0].x0 + item[0].x1) / 2.0 for item in segment]
    labels = [item[1] for item in segment]
    best: tuple[float, int, list[tuple[int, int]]] | None = None

    def walk(start: int, pieces: list[tuple[int, int]]) -> None:
        nonlocal best
        if start == len(segment):
            middles = [(centres[a] + centres[b - 1]) / 2.0 for a, b in pieces]
            steps = np.diff(middles)
            cost = float(np.std(steps) / max(1e-6, np.mean(steps)))
            # 两位数里两个字的距离要明显比音和音的间距小。
            inner = [centres[b - 1] - centres[a] for a, b in pieces if b - a == 2]
            if inner:
                cost += 2.0 * max(0.0, max(inner) / max(1e-6, float(steps.min())) - 0.65)
            if best is None or (cost, len(pieces)) < (best[0], best[1]):
                best = (cost, len(pieces), list(pieces))
            return
        walk(start + 1, pieces + [(start, start + 1)])
        if start + 2 <= len(segment) and labels[start] != "0" and int(labels[start] + labels[start + 1]) <= 24:
            walk(start + 2, pieces + [(start, start + 2)])

    walk(0, [])
    if best is None:
        return None
    return [segment[a:b] for a, b in best[2]]


def _single_stroke(glyph: _Glyph) -> bool:
    """只有一道笔画：几乎每一行只有一段墨，墨也很稀。淡的 9、4 带圈带横，过不了这一关。"""
    mask = glyph.mask
    if mask.size == 0 or float(mask.mean()) > 0.35:
        return False
    runs = [int(np.count_nonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))) == 1)) for row in mask]
    busy = sum(1 for count in runs if count > 1)
    return busy <= 0.15 * len(runs)


def _thick_stroke(glyph: _Glyph, tall: float) -> bool:
    """一道粗斜笔（粗的滑音线截下一截，墨不稀了）：几乎每一行只有一段墨，而且都不到半个字高长。2、5、7 的横笔比这长。
    先去掉一行里不到三个像素宽的（圈起来的数字后面，斜线上还粘着一点圈边）。"""
    mask = np.pad(glyph.mask.astype(np.uint8), ((0, 0), (2, 2)))  # 图边上的不补白滤不掉
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, 3), np.uint8)).astype(np.int8)
    mask = mask[mask.any(axis=1)]
    if len(mask) < 0.7 * glyph.height:
        return False
    runs = (np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1) == 1).sum(axis=1)
    return bool(((runs > 1) | (mask.sum(axis=1) > 0.5 * tall)).mean() <= 0.15)


def _slash_direction(glyph: _Glyph) -> str | None:
    """斜线：上半截和下半截的墨左右错开。上半截偏右是 "/"（往上滑），偏左是 "\\"。不像斜线返回 None。"""
    # 陡的斜线也就高的一半宽；1 是竖直的，下面上下两半错不开，会被排除。
    if glyph.width < 0.4 * glyph.height:
        return None
    # 斜线常被一小段弦线从中间横穿，中间几乎整行都是墨的那一行不算。7 的上横在最顶上，留着。
    full = glyph.mask.mean(axis=1) >= 0.8
    # 数字右上角的附点（带符干的 TAB）和它底下那截弦线拼成了一块：最底下是弦线（再往下最多一两个散点），往上空着一大截，再上面才有墨。
    line = int(full.argmax())
    if full.any() and glyph.mask[line:][~full[line:]].sum() <= 2 and (~glyph.mask[:line].any(axis=1)).sum() > 0.25 * glyph.height:
        return None
    rows = np.arange(glyph.height)
    full &= (rows >= 0.25 * glyph.height) & (rows < 0.75 * glyph.height)
    mask = glyph.mask & ~full[:, None]
    ys, xs = np.nonzero(mask)
    middle = glyph.height / 2.0
    upper, lower = xs[ys < middle], xs[ys >= middle]
    if upper.size == 0 or lower.size == 0:
        return None
    shift = float(upper.mean() - lower.mean())
    if abs(shift) < max(1.0, 0.12 * glyph.width):
        return None
    return "/" if shift > 0 else "\\"


def _by_shape(mask: np.ndarray, scores: dict[str, float]) -> str | None:
    """前两名是 0 和 9、0 和 6、5 和 6，相关值又差不到 0.12 时看结构：0 的圈占满大半个字高，9 的圈只在上半截，6 的只在下半截；
    没有圈、左下方又空着的是 5（6 那儿是连着的一笔）。看不出来返回 None。"""
    (first, top), (second, runner) = sorted(scores.items(), key=lambda item: -item[1])[:2]
    pair = {first, second}
    if top - runner >= 0.12 or runner < MIN_SCORE or pair not in ({"0", "9"}, {"0", "6"}, {"5", "6"}):
        return None
    height, width = mask.shape
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(np.pad(~mask, 1, constant_values=True).astype(np.uint8), connectivity=4)
    holes = [index for index in range(1, count) if index != labels[0, 0]]
    if "0" in pair and len(holes) == 1:
        extent, middle = stats[holes[0], cv2.CC_STAT_HEIGHT] / height, centroids[holes[0]][1] / (height + 1)
        if extent >= 0.6:
            return "0"
        return (pair - {"0"}).pop() if 0.2 <= extent <= 0.5 and (middle < 0.45 if "9" in pair else middle > 0.55) else None
    if pair == {"5", "6"} and not holes:
        rows = mask[int(0.45 * height) : int(0.75 * height)]
        blank = rows.any(axis=1) & ~rows[:, : max(1, int(0.4 * width))].any(axis=1)
        return "5" if blank.sum() >= 0.15 * height else None
    return None


def _read_glyph(glyph: _Glyph, region: np.ndarray, bank: Bank) -> tuple[str | None, float, np.ndarray]:
    patch = np.where(glyph.mask, region[glyph.y0 : glyph.y1, glyph.x0 : glyph.x1], 0)
    canvas = fit_gray(patch)
    label, score, margin = classify(canvas, bank, narrow=_narrow(glyph))
    if score < 0.9 and (label in ("0", "5", "6", "9") or label is None) and not _narrow(glyph):
        scores = _digit_scores(canvas, bank)
        shaped = _by_shape(glyph.mask, scores)
        if shaped is not None:
            return shaped, scores[shaped], canvas
    if label is None or score < 0.8 or margin < MIN_MARGIN:
        # 字边上粘着一两个像素的残渣（弦线、背景抹剩的）：字框宽出一列，缩放后笔画整体错开，相关值掉得厉害。
        # 去掉边上只有一两个像素的列再认一次，更像才用。
        trimmed = _trim_sparse_edges(glyph)
        if trimmed is not None:
            patch2 = np.where(trimmed.mask, region[trimmed.y0 : trimmed.y1, trimmed.x0 : trimmed.x1], 0)
            canvas2 = fit_gray(patch2)
            label2, score2, margin2 = classify(canvas2, bank, narrow=_narrow(trimmed))
            if label2 is not None and score2 >= MIN_SCORE and margin2 >= MIN_MARGIN and score2 > score:
                return label2, score2, canvas2
    if label is None or score < MIN_SCORE or margin < MIN_MARGIN:
        # 还认不出：顶上搭着弧线的尾巴，字框高出一行，也会整体错开。去掉上下边上只有一两个像素的行，认得很准才用。
        rows = np.flatnonzero(glyph.mask.sum(axis=1) > max(1, int(0.08 * glyph.height)))
        if rows.size and rows[-1] - rows[0] + 1 < glyph.height:
            y0, y1 = int(rows[0]), int(rows[-1]) + 1
            part = _Glyph(glyph.x0, glyph.y0 + y0, glyph.x1, glyph.y0 + y1, glyph.mask[y0:y1], glyph.string)
            canvas3 = fit_gray(np.where(part.mask, region[part.y0 : part.y1, part.x0 : part.x1], 0))
            label3, score3, margin3 = classify(canvas3, bank, narrow=_narrow(part))
            if label3 is not None and label3.isdigit() and score3 >= 0.85 and margin3 >= MIN_MARGIN:
                return label3, score3, canvas3
        return None, score, canvas
    return label, score, canvas


def _trim_sparse_edges(glyph: _Glyph) -> _Glyph | None:
    """去掉左右边上墨不到两个像素的列；没有可去的返回 None。"""
    counts = glyph.mask.sum(axis=0)
    left, right = 0, glyph.mask.shape[1]
    limit = max(1, int(0.08 * glyph.height))
    while right - left > 2 and counts[left] <= limit:
        left += 1
    while right - left > 2 and counts[right - 1] <= limit:
        right -= 1
    if left == 0 and right == glyph.mask.shape[1]:
        return None
    return _crop(glyph, left, right)


def _segment_note(
    segment: list[tuple[_Glyph, str | None, float, np.ndarray]],
    string: int,
) -> FretNote | None:
    paren = False
    while segment and segment[0][1] == "(":
        segment = segment[1:]
        paren = True
    while segment and segment[-1][1] == ")":
        segment = segment[:-1]
        paren = True
    if len(segment) == 1 and segment[0][1] in ("x", "X"):
        glyph, _label, score, canvas = segment[0]
        return FretNote(string + 1, 0, (glyph.x0 + glyph.x1) / 2.0, glyph.x0, glyph.x1, score, paren, dead=True, canvases=[canvas])
    if not 1 <= len(segment) <= 2 or not all(label is not None and label.isdigit() for _g, label, _s, _c in segment):
        return None
    fret = int("".join(str(label) for _g, label, _s, _c in segment))
    if fret > 30:
        return None
    left, right = segment[0][0].x0, segment[-1][0].x1
    return FretNote(
        string=string + 1,
        fret=fret,
        x=(left + right) / 2.0,
        left=left,
        right=right,
        score=min(score for _g, _l, score, _c in segment),
        paren=paren,
        canvases=[canvas for _g, _l, _s, canvas in segment],
    )


def _narrow(glyph: _Glyph) -> bool | None:
    """宽不到高的一半只能是 1，到 0.6 倍以上不会是 1；夹在中间不限（粗体带大旗头的 1 宽到 0.55 倍，最窄的别的数字 0.56 倍）。"""
    if glyph.width < 0.5 * glyph.height:
        return True
    return False if glyph.width >= 0.6 * glyph.height else None


def _top_bar(glyph: _Glyph) -> bool:
    """字顶上（上面四分之一）有一道横：最长的一段墨占字宽一半以上。7 有，斜线没有。"""
    rows = glyph.mask[: max(1, glyph.mask.shape[0] // 4)]
    return any(_longest_run(row) >= 0.5 * glyph.width for row in rows)

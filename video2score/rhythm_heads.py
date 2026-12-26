"""读节奏用到的符头和符头旁记号：找符头、认空心/实心头、加线、附点、重音、跳音、X 符头中心。

只依赖图像，不依赖 rhythm 的数据结构；由 rhythm 调用并再导出。
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np


def _noteheads(ink: np.ndarray, spacing: float, left_bar: int, right_bar: int, soft: bool = False) -> list[tuple[float, float, bool]]:
    """符头：去掉竖线后剩下的椭圆块，约 1.1~1.6 个线距宽、0.6~1.1 个线距高。返回 (x, y, 空心)。

    升号、还原号没有这样的实心椭圆；符杠比符头长得多；都排除在外。
    soft：谱线、笔画又粗又虚的谱（小谱面放大过）。
    """
    tall = max(9, int(round(1.5 * spacing)))
    # 图边外面当白的：默认当成有墨，顶着窗口上沿的符头（很高的加线音）会被当成一条伸出去的竖线抹掉。
    vertical = cv2.morphologyEx(
        ink.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, tall)), borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    rest = cv2.subtract(ink.astype(np.uint8), vertical)
    # 实心符头：用半个线距的圆盘开运算，细笔画（符尾、升号的横杠、连线）去掉，实心块留下。
    disk = max(3, int(round(0.45 * spacing)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (disk, disk))
    heads: list[tuple[float, float, bool]] = []
    # 笔画粗的谱，朝下的符尾尖够得到符头底下，那几列也成了长竖线，去掉后符头只剩半边：没去竖线的再找一遍补上。
    for source in (rest, ink.astype(np.uint8)) if soft else (rest,):
        solid = cv2.morphologyEx(source, cv2.MORPH_OPEN, kernel)
        count, _labels, stats, centroids = cv2.connectedComponentsWithStats(solid, connectivity=8)
        for index in range(1, count):
            x, y, width, height, area = (int(value) for value in stats[index])
            if source is rest and 0.9 * spacing <= width <= 1.6 * spacing and 1.8 * spacing <= height <= 2.3 * spacing and area >= 0.68 * width * height:
                # 三度和弦的两个符头上下叠着，连成一块：正好两个符头高，各算一个。
                heads += [(x + width / 2.0, y + share * height, False) for share in (0.25, 0.75) if left_bar + 0.5 * spacing < x + width / 2.0 < right_bar - 0.3 * spacing]
                continue
            # 谱外的符头紧挨着加线时连着那一道加线，高出一道线的粗细；间里的符头上下各连着一道发虚的谱线，再高一点（1.33 个线距）。
            if not 0.8 * spacing <= width <= 1.7 * spacing or not 0.5 * spacing <= height <= 1.35 * spacing:
                continue
            cx, cy = float(centroids[index][0]), float(centroids[index][1])
            if cx <= left_bar + 0.5 * spacing or cx >= right_bar - 0.3 * spacing:
                continue
            if _accidental_box(ink, cx, cy, spacing):
                continue
            # 补的要是饱满的椭圆：符尾根部那一坨是三角形，只占外框六成。
            if source is rest or (area >= 0.68 * width * height and not any(abs(cx - hx) < spacing and abs(cy - hy) < spacing for hx, hy, _h in heads)):
                heads.append((cx, cy, False))
    # 空心符头（二分、全音符）：闭合的小椭圆环，填上洞以后符合符头大小，而且原来中间是空的。
    filled = _fill_holes(rest)
    ring = cv2.morphologyEx(filled, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (disk, disk)))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(ring, connectivity=8)
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        # 有的字体全音符有 1.83 个线距宽。
        if not 0.8 * spacing <= width <= 1.9 * spacing or not 0.5 * spacing <= height <= 1.2 * spacing:
            continue
        cx, cy = float(centroids[index][0]), float(centroids[index][1])
        if any(abs(cx - hx) < 0.5 * spacing and abs(cy - hy) < 0.5 * spacing for hx, hy, _h in heads):
            continue
        region = labels[y : y + height, x : x + width] == index
        original = rest[y : y + height, x : x + width].astype(bool)
        if float((region & ~original).mean()) < 0.15:
            continue
        if cx <= left_bar + 0.5 * spacing or cx >= right_bar - 0.3 * spacing:
            continue
        if _accidental_box(ink, cx, cy, spacing):
            continue
        heads.append((cx, cy, True))
    return sorted(heads)


def _accidental_box(ink: np.ndarray, cx: float, cy: float, spacing: float) -> bool:
    """还原号中间的方框填上洞像空心符头，它的粗横挨着谱线时又像实心的：左竖往上、右竖往下都细细地伸出去一大截，加起来 2 个线距以上。
    真的符头只有一根符干，朝上在右、朝下在左，正好相反；背景里的粗笔画伸出去的部分不细。"""
    row, x = int(round(cy)), int(round(cx))
    near, far = int(round(0.15 * spacing)), int(round(0.6 * spacing))
    if x < far or not 0 <= row < ink.shape[0]:
        return False

    def run(line: np.ndarray) -> int:
        return int(np.argmin(np.append(line, 0)))

    def reach(half: np.ndarray, columns: range) -> int:
        """half 从符头中心那一行往外：这几列里连着的墨最长有多长；0.5~0.9 个线距外没有一行是细细一道的不算。"""
        best = 0
        for column in columns:
            beyond = half[int(0.5 * spacing) : int(0.9 * spacing) + 1]
            if min((run(line[column::-1]) + run(line[column:]) - 1 for line in beyond if line[column]), default=spacing) <= 0.35 * spacing:
                best = max(best, run(half[:, column]))
        return best

    up = reach(ink[: row + 1][::-1], range(x - far, x - near + 1))
    down = reach(ink[row:], range(x + near, min(ink.shape[1], x + far + 1)))
    return min(up, down) >= 0.7 * spacing and up + down >= 2.0 * spacing


def _without_foreign_dots(ink: np.ndarray, heads: list[tuple[float, float, bool]], lines: Sequence[float], right_bar: int, spacing: float) -> np.ndarray:
    """抹掉不是附点的小圆点，免得隔壁的音把它数成附点：正对着某个符头上方或下方的是那个音的跳音点；
    紧挨右边小节线、上下对称夹着中线的两个是反复记号的。"""
    _count, labels, stats, centroids = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    small = [
        index
        for index in range(1, len(stats))
        if 0.15 * spacing <= max(stats[index, cv2.CC_STAT_WIDTH], stats[index, cv2.CC_STAT_HEIGHT]) <= 0.55 * spacing
    ]

    def foreign(index: int) -> bool:
        x, y = centroids[index]
        if any(abs(x - hx) <= 0.3 * spacing and 0.7 * spacing <= abs(y - hy) <= 1.6 * spacing for hx, hy, _hollow in heads):
            return True
        return 0 <= right_bar - x <= 1.5 * spacing and any(
            abs(centroids[other][0] - x) <= 0.15 * spacing
            and 0.7 * spacing <= abs(centroids[other][1] - y) <= 1.3 * spacing
            and abs((centroids[other][1] + y) / 2.0 - lines[2]) <= 0.2 * spacing
            for other in small
        )

    unwanted = [index for index in small if foreign(index)]
    return ink & ~np.isin(labels, unwanted) if unwanted else ink


def _small_head(ink: np.ndarray, stem: tuple[int, int, int], spacing: float, widest: float = 1.0) -> bool:
    """符干下端左边挂着小一号的实心符头（宽不到 1 个线距、高不到 0.8 个；正常的约 1.3 宽、1 高）：装饰音。
    紧挨着符头上面那半个线距里符干是细细一道：四分休止下面的弯钩也这么大，但上面连着粗的锯齿。
    符头贴着符干、占满外框近八成（椭圆）：X 形闷音符头压在加线上，交叉处也糊成这么大一团，但只占六成多，离符干还有一道缝。
    ink 是没抹谱线的原图：压在线上的符头抹线后会从中间切开。装饰音的符干一般朝上；朝下的把图转半圈再量。widest：最宽几个线距。"""
    x, _y0, y1 = stem
    left, top = max(0, int(x - 1.8 * spacing)), max(0, int(y1 - 1.2 * spacing))
    patch = ink[top : int(y1 + 0.8 * spacing) + 1, left : int(x + 0.6 * spacing) + 1].astype(np.uint8)
    disk = max(3, int(round(0.3 * spacing)) | 1)
    solid = cv2.morphologyEx(patch, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (disk, disk)))
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(solid, connectivity=8)
    for index in range(1, count):
        px, py, width, height, area = (int(value) for value in stats[index])
        if (
            0.55 * spacing <= width <= widest * spacing
            and 0.4 * spacing <= height <= 0.8 * spacing
            and area >= 0.7 * width * height
            and -0.25 * spacing <= x - (left + px + width) <= max(1, 0.1 * spacing)
            and abs(top + py + height / 2.0 - y1) <= 0.5 * spacing
        ):
            above = patch[max(0, py - int(round(0.5 * spacing))) : py, max(0, x - left - int(round(0.4 * spacing))) : x - left + int(round(0.4 * spacing)) + 1]
            thin = [0 < _longest_true_run(row > 0) <= max(3, 0.25 * spacing) for row in above]
            return 2 * sum(thin) > len(thin)
    return False


def _ledgered(ink: np.ndarray, head: tuple[float, float, bool], lines: list[float], spacing: float) -> bool:
    """离开五线谱一个线距左右以上的符头，和谱之间一定有加线（第一条加线在最外那条谱线外一个线距）。
    没有加线的是谱外的别的东西：速度记号 "♩ = 156" 里的音符、文字、谱上方的小圈。"""
    hx, hy, _hollow = head
    if lines[0] - 0.75 * spacing <= hy <= lines[-1] + 0.75 * spacing:
        return True
    above = hy < lines[0]
    away = (lines[0] - hy) if above else (hy - lines[-1])
    reach = max(1, int(round(0.15 * spacing)))
    left = max(0, int(hx - 1.2 * spacing))
    # 加线比符头还宽一点：一行里连着的墨有一个线距以上，而且穿过符头中间（旁边真符头的加线、横笔不算）。
    middle = (hx - 0.3 * spacing - left, hx + 0.3 * spacing - left)
    # 谱和符头之间的每一条加线都要有：离得远的符头只借到旁边音的第一条加线不算。
    for step in range(1, max(1, int(away / spacing + 0.25)) + 1):
        row = int(round(lines[0] - step * spacing if above else lines[-1] + step * spacing))
        band = ink[max(0, row - reach) : row + reach + 1, left : int(hx + 1.2 * spacing) + 1]
        if not any(_crosses(line, middle, spacing) for line in band.astype(bool)):
            return False
    return True


def _crosses(line: np.ndarray, middle: tuple[float, float], spacing: float) -> bool:
    """一行墨里有一段一个线距以上的连续墨盖住 middle 这一段列。"""
    edges = np.flatnonzero(np.diff(np.concatenate(([False], line, [False])).astype(np.int8)))
    return any(end - start >= spacing and start <= middle[1] and end - 1 >= middle[0] for start, end in zip(edges[::2], edges[1::2]))


def _line_rows(height: int, lines: list[float], spacing: float) -> np.ndarray:
    """谱线和上下各四条加线所在的那几行（量空心符头时，环里被线穿过的地方不算墨）。"""
    rows = np.zeros(height, bool)
    reach = max(1, int(round(0.1 * spacing)))
    positions = [(line, reach) for line in lines]
    for k in range(1, 5):
        # 加线的位置是按线距往外推的，推到第三条起会差出一行。
        positions += [(line, reach + (k >= 3)) for line in (lines[0] - k * spacing, lines[-1] + k * spacing)]
    for line, around in positions:
        row = int(round(line))
        if 0 <= row < height:
            rows[max(0, row - around) : row + around + 1] = True
    return rows


def _check_whole_heads(
    ink: np.ndarray,
    heads: list[tuple[float, float, bool]],
    stems: list[tuple[int, int, int]],
    lines: list[float],
    spacing: float,
) -> list[tuple[float, float, bool]]:
    """空心符头要像个椭圆环：连线弧和符干、符杠、两道符尾围出来的一圈也会"填上洞"，按环量一遍，不像就去掉。"""
    grown = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    line_rows = _line_rows(ink.shape[0], lines, spacing)
    kept = []
    for hx, hy, hollow in heads:
        # 靠在符干上的也要量：两道符尾和符干也会围出一个"洞"。
        if hollow:
            scores = [
                _ring_score(ink, grown, line_rows, hx + dx * spacing, hy + dy * spacing, spacing, floor=0.8)
                for dx in (-0.2, 0.0, 0.2)
                for dy in (-0.2, 0.0, 0.2)
            ]
            if max((score for score in scores if score is not None), default=-1.0) < 0.8:
                continue
        kept.append((hx, hy, hollow))
    return kept


def _hollow_heads_on_stems(
    ink: np.ndarray,
    stems: list[tuple[int, int, int]],
    heads: list[tuple[float, float, bool]],
    lines: list[float],
    spacing: float,
    thick: bool = False,
) -> list[tuple[float, float, bool]]:
    """没配上符头的符干，看它两端有没有空心符头（二分音符）。

    找符头时先减掉了竖线，符干贴着的那一侧环跟着断开；谱线从环中间穿过时环也不闭合，按洞找不到。
    这里直接按椭圆环量：符干朝下时符头在符干上端右边，朝上时在下端左边；环上的墨够多、环里是空的（谱线那几行不算）。
    """
    found: list[tuple[float, float, bool]] = []
    grown = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    line_rows = _line_rows(ink.shape[0], lines, spacing)
    for x, y0, y1 in stems:
        if any(abs(hx - x) < 1.0 * spacing and y0 - 0.8 * spacing <= hy <= y1 + 0.8 * spacing for hx, hy, _h in heads + found):
            continue
        best: tuple[float, float, float] | None = None
        # 符干接在符头中部：朝下的符干上端、朝上的符干下端，和符头中心差不多高（往符干里偏一点）。
        # 放大过的小谱面（thick）：符干末端能伸到符头中心再往里 0.4 个线距；环有两三个像素粗，按 0.1 个线距（一个多像素）
        # 一步挪可能正好错过最贴的位置，改按 0.05 挪。一般的谱不这样找：背景杂的视频里这样会多找出假的空心符头。
        # 朝上的符干一般的谱也放到 0.3：符干和环右边那道竖笔连成一道时，量出的下端会伸过中心 0.3 个线距（挂在最下面那条线下的二分音符）。
        # 朝下的不放宽：谱面下方背景插画的竖笔头上会凑出假环。
        inward, step = (0.4, 0.05) if thick else (0.2, 0.1)
        below = max(inward, 0.3)
        for side, end, shifts in ((1, y0, np.arange(-0.3, inward + 0.01, step)), (-1, y1, np.arange(-below, 0.31, step))):
            # 有的字体符头窄一点，中心离符干只有 0.3 个线距：这么近时别的笔画（拍号数字）也容易凑成环，符干够长、环更像才算。
            for dx in np.arange(0.3 if y1 - y0 >= 2.5 * spacing else 0.4, 0.8, step):
                for dy in shifts:
                    cx, cy = x + side * dx * spacing, end + dy * spacing
                    score = _ring_score(ink, grown, line_rows, cx, cy, spacing, floor=0.85)
                    if score is not None and score >= (0.85 if dx > 0.39 else 0.92) and (best is None or score > best[0]):
                        best = (score, cx, cy)
        if best is not None:
            found.append((best[1], best[2], True))
    return found


# 椭圆环上 36 个采样点的角度和倾斜（-20°）的正余弦，每次量环都一样，算一次。
_RING_ANGLES = np.linspace(0, 2 * np.pi, 36, endpoint=False)
_RING_COS, _RING_SIN = np.cos(_RING_ANGLES), np.sin(_RING_ANGLES)
_TILT = np.radians(-20.0)
_TILT_COS, _TILT_SIN = np.cos(_TILT), np.sin(_TILT)


def _ring_score(
    ink: np.ndarray,
    grown: np.ndarray,
    line_rows: np.ndarray,
    cx: float,
    cy: float,
    spacing: float,
    inner_ink: np.ndarray | None = None,
    floor: float | None = None,
) -> float | None:
    """(cx, cy) 处一个稍斜的空心符头有多像：环上有墨的比例减去环里有墨的比例。inner_ink 给了就用它量环里。
    floor：调用方只要不低于它的分数。环上的比例已经低于它时分数只会更低，不再量环里，直接返回 None。"""
    a, b = 0.58 * spacing, 0.4 * spacing
    xs = cx + a * _RING_COS * _TILT_COS - b * _RING_SIN * _TILT_SIN
    ys = cy + a * _RING_COS * _TILT_SIN + b * _RING_SIN * _TILT_COS
    xi, yi = np.round(xs).astype(int), np.round(ys).astype(int)
    if xi.min() < 0 or yi.min() < 0 or xi.max() >= ink.shape[1] or yi.max() >= ink.shape[0]:
        return None
    ring = float(grown[yi, xi].mean())
    if floor is not None and ring < floor:
        return None
    # 中心那一小块也算进环里：闷音的 X 形符头环上也有墨，但交叉点正好在中心。
    radius = max(1, int(round(0.12 * spacing)))
    inside = ink if inner_ink is None else inner_ink
    centre = inside[int(round(cy)) - radius : int(round(cy)) + radius + 1, int(round(cx)) - radius : int(round(cx)) + radius + 1]
    inner = [centre[~line_rows[int(round(cy)) - radius : int(round(cy)) + radius + 1]].ravel()] if centre.size else []
    for scale in (0.2, 0.4):
        px, py = np.round(cx + scale * (xs - cx)).astype(int), np.round(cy + scale * (ys - cy)).astype(int)
        keep = ~line_rows[py]
        inner.append(inside[py[keep], px[keep]])
    samples = np.concatenate(inner)
    fill = float(samples.mean()) if samples.size else 0.0
    return ring - fill


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """把闭合笔画围起来的洞填上（从边框往里泛洪，没泛到的背景就是洞）。"""
    padded = np.pad(mask.astype(np.uint8), 1)
    flood = padded.copy()
    cv2.floodFill(flood, None, (0, 0), 1)
    holes = (flood == 0).astype(np.uint8)
    return (padded | holes)[1:-1, 1:-1]


def _accent(ink: np.ndarray, head_x: float, head_y: float, stem_up: bool, spacing: float) -> str | None:
    """符头另一侧 1.2~4.5 个线距处的重音记号，约一个线距见方的孤立小块：
    - "strong-accent"：尖朝外（上方是 "^"，下方是 "v"）——靠外的三分之一墨在中间，开口那一头靠外的一行分成左右两段；
    - "accent"：横放的 ">"——尖朝右，最右边的几列墨在中间那一段，开口在左，最左边有一列分成上下两段。"""
    x0, x1 = int(head_x - 1.0 * spacing), int(head_x + 1.0 * spacing)
    if stem_up:
        y0, y1 = int(head_y + 1.2 * spacing), int(head_y + 4.5 * spacing)
    else:
        y0, y1 = int(head_y - 4.5 * spacing), int(head_y - 1.2 * spacing)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(ink.shape[1], x1), min(ink.shape[0], y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    # 细的那一笔常断成几个点：先膨胀一下连起来。
    patch = cv2.dilate(ink[y0:y1, x0:x1].astype(np.uint8), np.ones((3, 3), np.uint8))
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(patch, connectivity=8)
    for index in range(1, count):
        px, py, pw, ph, _area = (int(value) for value in stats[index])
        if px == 0 or py == 0 or px + pw >= patch.shape[1] or py + ph >= patch.shape[0]:
            continue
        mask = labels[py : py + ph, px : px + pw] == index
        # ">" 比 "^" 宽：一个半线距上下。
        if 0.8 * spacing <= pw <= 1.9 * spacing and 0.5 * spacing <= ph <= 1.3 * spacing and _wedge(mask):
            return "accent"
        if not (0.6 * spacing <= pw <= 1.4 * spacing and 0.6 * spacing <= ph <= 1.4 * spacing):
            continue
        third = max(1, ph // 3)
        tip, base = (mask[:third], mask[-third:]) if not stem_up else (mask[-third:], mask[:third])
        columns = np.arange(pw)
        tip_x = columns[tip.any(axis=0)]
        if tip_x.size == 0 or abs(float(tip_x.mean()) - pw / 2.0) > 0.2 * pw:
            continue
        # 开口那一头靠外的几行（离外端 15% 以内，粗的那一笔可能多出一两行）：有一行分成左右两段、中间空开。
        start = int(round(0.85 * (ph - 1)))
        rows = mask[start:] if not stem_up else mask[: ph - start]
        quarter = max(1, pw // 4)
        if any(len(_runs(row)) >= 2 and row[:quarter].any() and row[-quarter:].any() for row in rows):
            return "strong-accent"
    return None


def _wedge(mask: np.ndarray) -> bool:
    """横放的 ">"：比高宽；右边五分之一的墨都在中间那一半高度里，左边五分之一里有一列分成上下两段、各贴着上下边。"""
    height, width = mask.shape
    if width < 1.1 * height:
        return False
    fifth = max(1, width // 5)
    tip_rows = np.flatnonzero(mask[:, -fifth:].any(axis=1))
    if tip_rows.size == 0 or tip_rows[0] < 0.25 * height or tip_rows[-1] > 0.75 * height:
        return False
    quarter = max(1, height // 4)
    return any(
        len(_runs(column)) >= 2 and column[:quarter].any() and column[-quarter:].any() for column in mask[:, :fifth].T
    )


def _staccato(ink: np.ndarray, head_x: float, head_y: float, stem_up: bool, spacing: float) -> bool:
    """符头另一侧 0.5~2 个线距处、左右对齐的一个孤立小圆点（符干朝上点在下面，朝下点在上面）。"""
    x0, x1 = int(head_x - 0.6 * spacing), int(head_x + 0.6 * spacing)
    if stem_up:
        y0, y1 = int(head_y + 0.5 * spacing), int(head_y + 2.0 * spacing)
    else:
        y0, y1 = int(head_y - 2.0 * spacing), int(head_y - 0.5 * spacing)
    # 往外多看半个线距：小点连着的连线尖头、背景图碎块在大一圈的框里就不再是孤立的小点。
    margin = int(round(0.5 * spacing))
    # 下加线音离 TAB 近，框会伸出读图范围：伸出去的那截不看，碰着边的仍不算。
    if x0 - margin < 0 or y0 - margin < 0 or x1 + margin > ink.shape[1]:
        return False
    patch = ink[y0 - margin : y1 + margin, x0 - margin : x1 + margin].astype(np.uint8)
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(patch, connectivity=8)
    for index in range(1, count):
        px, py, pw, ph, area = (int(value) for value in stats[index])
        # 中心要在原来的框里；碰到大框边的是符干、连线、谱线这些更长的东西。
        cx, cy = px + pw / 2.0 - margin, py + ph / 2.0 - margin
        if not (0 <= cx < x1 - x0 and 0 <= cy < y1 - y0):
            continue
        if px == 0 or py == 0 or px + pw >= patch.shape[1] or py + ph >= patch.shape[0]:
            continue
        # 跳音的点有 0.3~0.4 个线距大；两三个像素的碎渣（连线尾巴被谱线切下的一截）不算。
        if 0.25 * spacing <= max(pw, ph) <= 0.5 * spacing and 0.6 <= pw / max(1, ph) <= 1.6 and area >= 0.5 * pw * ph:
            return True
    return False


def _runs(profile: np.ndarray) -> list[int]:
    padded = np.concatenate(([0], profile.astype(np.int8), [0]))
    diff = np.diff(padded)
    starts, ends = np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)
    return list(ends - starts)


def _dots(ink: np.ndarray, head_x: float, head_y: float, spacing: float, lines: Sequence[float] = ()) -> int:
    """符头右边、同一高度附近的小圆点：又小又圆又实，不碰别的笔画。"""
    # 符头在间里时附点和它同高；压在线上时附点写在上面的间里（高出约 0.6 个线距），从不写在下面。所以圆点中心
    # 只收符头上方 0.95、下方 0.4 个线距以内的；窗口上下各看 1.3 个线距，附点上沿够到 0.95 时不会碰框边被当成伸进来的笔画。
    # 双附点的第二个点在 2 个线距开外。
    x0 = int(round(head_x + 0.6 * spacing))
    x1 = int(round(head_x + 2.5 * spacing))
    y0 = int(round(head_y - 1.3 * spacing))
    y1 = int(round(head_y + 1.3 * spacing))
    patch = ink[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)].astype(np.uint8)
    if patch.size == 0:
        return 0
    centre_y = head_y - max(0, y0)
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(patch, connectivity=8)
    dots = 0
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        # 碰到框边的是伸进来的别的笔画（下一个音的升号、符杠），不是附点。
        if x == 0 or y == 0 or x + width >= patch.shape[1] or y + height >= patch.shape[0]:
            continue
        if not -0.95 * spacing <= centroids[index][1] - centre_y <= 0.4 * spacing:
            continue
        # 附点写在间里，中心离谱线半个线距；中心就在谱线上的是谱线的碎块。
        if any(abs(centroids[index][1] + max(0, y0) - line) < 0.2 * spacing for line in lines):
            continue
        round_enough = 0.6 <= width / max(1, height) <= 1.6
        if 0.2 * spacing <= max(width, height) <= 0.6 * spacing and round_enough and area >= 0.55 * width * height:
            dots += 1
    if not dots and lines:
        dots = _ledger_dot(patch, [line - max(0, y0) for line in lines], spacing)
    if not dots:
        # 贴着竖笔的附点只在符头上下 0.95 个线距里找：窗口再高，还原号、升号的粗横笔开运算后也像个圆块。
        near = ink[max(0, int(round(head_y - 0.95 * spacing))) : max(0, int(round(head_y + 0.95 * spacing))), max(0, x0) : max(0, x1)]
        dots = _touching_dot(near.astype(np.uint8), head_x - max(0, x0), spacing) if near.size else 0
    return min(dots, 2)


def _dot_past_flag(ink: np.ndarray, stem_x: int, head_x: float, head_y: float, spacing: float, lines: Sequence[float]) -> int:
    """符尾外面的附点：_dots 的窗口右边只到 2.5 个线距，正好切在它上面。往右多看 0.9 个线距，
    而且从符干弯下来的细符尾正好收在点的左边或左上方（没有符尾隔着，这么远的点是别人的）。"""
    y0, y1 = max(0, int(round(head_y - 1.3 * spacing))), int(round(head_y + 1.3 * spacing))
    x0, x1 = int(round(head_x + 1.5 * spacing)), int(round(head_x + 3.4 * spacing))
    patch = ink[y0:y1, x0:x1].astype(np.uint8)
    if not patch.size:
        return 0
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(patch, connectivity=8)
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        middle = centroids[index][1] + y0
        if x == 0 or y == 0 or x + width >= patch.shape[1] or y + height >= patch.shape[0] or not -0.95 * spacing <= middle - head_y <= 0.4 * spacing:
            continue
        if any(abs(middle - line) < 0.2 * spacing for line in lines):
            continue
        if not (0.25 * spacing <= max(width, height) <= 0.6 * spacing and 0.6 <= width / max(1, height) <= 1.6 and area >= 0.55 * width * height):
            continue
        # 点上面半个线距里，符尾是细细一笔：一半以上的行有墨、又不到 0.4 个线距长（谱线、加线穿过的那几行不算）。
        above = ink[max(0, y0 + y - int(round(0.5 * spacing))) : y0 + y, stem_x + max(2, int(round(0.2 * spacing))) : x0 + x - 1].sum(axis=1)
        if above.size and 2 * int(((above > 0) & (above <= 0.4 * spacing)).sum()) >= above.size:
            return 1
    return 0


def _ledger_dot(patch: np.ndarray, lines: list[float], spacing: float) -> int:
    """附点粘在加线的右端上：把从左边框伸进来的那一小截加线抹掉（上下都有墨的地方留着），剩下一个骑在加线上的小圆块。lines：五线在 patch 里的行。"""
    rows = np.concatenate(([0], patch[:, : max(2, int(0.2 * spacing))].all(axis=1).astype(np.int8), [0]))
    for first, last in zip(*(np.flatnonzero(np.diff(rows) == step) for step in (1, -1))):
        middle = (first + last - 1) / 2.0
        beyond = max(lines[0] - middle, middle - lines[-1]) / spacing
        if beyond < 0.8 or abs(beyond - round(beyond)) > 0.2 or last - first > 0.25 * spacing or first == 0 or last == patch.shape[0]:
            continue
        cleared = patch.copy()
        cleared[first:last] &= patch[first - 1] & patch[last]
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(cleared, connectivity=8)
        for x, y, width, height, area in stats[1:].tolist():
            if x == 0 or y == 0 or x + width >= patch.shape[1] or y + height >= patch.shape[0] or not y < first or not last < y + height:
                continue
            if 0.2 * spacing <= max(width, height) <= 0.55 * spacing and 0.6 <= width / height <= 1.6 and area >= 0.55 * width * height:
                return 1
    return 0


def _touching_dot(patch: np.ndarray, head_x: float, spacing: float) -> int:
    """附点贴在下一个音的还原号、升号竖笔上（GP 排得挤时）：连成一块、碰到框边就数不到。
    用比细笔画粗的圆核开运算，把一两像素粗的竖笔、谱线去掉，剩下贴着符头（中心 1.5 个线距内）、附点大小的实心圆块；
    它左边是空的、右边紧挨着一道长竖笔才算。符尾和滑音斜线交叉处也会剩下一个圆块，但它左边连着斜线、右边没有竖笔。"""
    size = max(3, 2 * int(round(0.15 * spacing)) + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    opened = cv2.morphologyEx(patch, cv2.MORPH_OPEN, kernel)
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(opened, connectivity=8)
    ink = patch > 0
    reach = max(2, int(round(0.4 * spacing)))
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        if x == 0 or y == 0 or x + width >= patch.shape[1] or y + height >= patch.shape[0]:
            continue
        if centroids[index][0] - head_x > 1.5 * spacing:
            continue
        if not (0.25 * spacing <= max(width, height) <= 0.55 * spacing and 0.7 <= width / max(1, height) <= 1.4 and area >= 0.6 * width * height):
            continue
        # 开运算会把圆块削小一圈：隔开一列再看左边。
        if ink[y : y + height, max(0, x - 4) : max(0, x - 1)].sum() > 1:
            continue
        # 圆块左边沿就是一道长竖笔的，是还原号左边那一竖和上面那道粗横笔的接头。
        if max(_longest_true_run(column) for column in ink[:, x : x + max(1, width // 3)].T) >= 1.0 * spacing:
            continue
        # 竖笔可能就压在圆块右半边上（开运算后圆块连着一截竖笔），从圆块中间往右看。
        columns = ink[:, x + width // 2 : x + width + reach]
        if columns.size and max(_longest_true_run(column) for column in columns.T) >= 1.0 * spacing:
            return 1
    return 0


def _slashed_dot(no_lines: np.ndarray, head_x: float, head_y: float, spacing: float) -> int:
    """附点和滑音斜线挨着（"7.\\"），连成一块，按孤立的圆点数不到。no_lines 是抹掉谱线的图：用比斜线粗的圆核开运算，
    剩下附点大小的实心圆块；整块去掉它以后，只剩一道斜的细笔。"""
    x0, x1 = max(0, int(round(head_x + 0.75 * spacing))), max(0, int(round(head_x + 3.0 * spacing)))
    y0, y1 = max(0, int(round(head_y - 1.3 * spacing))), max(0, int(round(head_y + 1.8 * spacing)))
    patch = no_lines[y0:y1, x0:x1].astype(np.uint8)
    if patch.size == 0:
        return 0
    size = max(3, 2 * int(round(0.13 * spacing)) + 1)
    opened = cv2.morphologyEx(patch, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    # 斜线被谱线切断的地方接回去（断口两边是斜着错开的）。
    gap = max(3, int(round(0.3 * spacing)))
    _count, labels = cv2.connectedComponents(cv2.dilate(patch, np.ones((gap, gap), np.uint8)), connectivity=8)
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(opened, connectivity=8)
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        # 圆块左边要有一列是干净的（开运算会把圆块削小一圈），不是符头或符干上掉下来的一块。
        if no_lines[y0 + y : y0 + y + height, max(0, x0 + x - 4) : x0 + x].any(axis=0).all():
            continue
        if not 0.9 * spacing <= centroids[index][0] + x0 - head_x <= 1.7 * spacing or not -0.95 * spacing <= centroids[index][1] + y0 - head_y <= 0.4 * spacing:
            continue
        if not (0.2 * spacing <= max(width, height) <= 0.65 * spacing and 0.6 <= width / height <= 1.6 and area >= 0.6 * width * height):
            continue
        rows, columns = np.nonzero((labels == labels[y + height // 2, x + width // 2]) & (patch > 0))
        rest = (columns < x - 1) | (columns > x + width) | (rows < y - 1) | (rows > y + height)
        if rest.sum() < 4:
            continue
        span = int(columns[rest].max() - columns[rest].min()) + 1
        if span >= 0.6 * spacing and rest.sum() <= 0.4 * spacing * span and abs(np.corrcoef(columns[rest], rows[rest])[0, 1]) >= 0.85:
            return 1
    return 0


def _longest_true_run(values: np.ndarray) -> int:
    runs = _runs(values)
    return max(runs) if runs else 0


# X 形符头的采样点，按半宽、半高算：四条斜臂各四个点（要有墨），上下左右四个缺口各四个点（要空着），
# 四条斜臂尖上再往外竖着各三个点（最多一条接着符干）。
_X_ARMS = np.array([[(sx * t, sy * t) for t in (0.3, 0.45, 0.65, 0.9)] for sx in (-1, 1) for sy in (-1, 1)])
_X_GAPS = np.array(
    [[(0, sy * 0.65), (0, sy * 0.95), (-0.3, sy * 0.9), (0.3, sy * 0.9)] for sy in (-1, 1)]
    + [[(sx * 0.7, 0), (sx, 0), (sx * 0.85, -0.3), (sx * 0.85, 0.3)] for sx in (-1, 1)]
)
_X_BEYOND = np.array([[(sx * 0.9, sy * t) for t in (1.4, 1.7, 2.0)] for sx in (-1, 1) for sy in (-1, 1)])


def _x_shaped(ink: np.ndarray, line_rows: np.ndarray, x: float, y: float, spacing: float) -> bool:
    """(x, y) 左右上下 0.3 个线距内有没有一个 X 形的符头（五线谱上的闷音）：正中有墨，四条斜臂都到头，上下左右四个缺口都空。
    谱线那几行不看。实心、空心的椭圆符头缺口那儿有墨；符杠交叉处的斜臂不全；升号、还原号至少两头接着竖笔，X 最多一头接着符干。"""
    pad = int(2 * spacing)
    height, width = ink.shape
    if not (0 <= x < width and 0 <= y < height):
        return False
    y0, y1, x0, x1 = int(y) - pad, int(y) + pad + 1, int(x) - pad, int(x) + pad + 1
    patch = np.zeros((y1 - y0, x1 - x0), bool)
    rows = np.ones(y1 - y0, bool)
    inside = (slice(max(0, -y0), min(height, y1) - y0), slice(max(0, -x0), min(width, x1) - x0))
    patch[inside] = ink[max(0, y0) : y1, max(0, x0) : x1]
    rows[inside[0]] = line_rows[max(0, y0) : y1]
    grown = cv2.dilate(patch.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    steps = np.arange(-0.3, 0.31, 0.1) * spacing
    xs, ys = (values.ravel()[:, None, None] for values in np.meshgrid(x - x0 + steps, y - y0 + steps))

    def filled(mask: np.ndarray, points: np.ndarray, half_w: float, half_h: float) -> np.ndarray:
        row = np.round(ys + points[..., 1] * half_h * spacing).astype(int)
        column = np.round(xs + points[..., 0] * half_w * spacing).astype(int)
        seen = ~rows[row]
        return (mask[row, column] & seen).sum(axis=2) / np.maximum(1, seen.sum(axis=2))

    # 还原号两竖的间隔有宽有窄：竖笔横着放宽 0.3 个线距。
    tall = cv2.dilate(patch.astype(np.uint8), np.ones((1, 2 * int(round(0.3 * spacing)) + 1), np.uint8)) > 0
    middle = grown[np.round(ys[:, 0, 0]).astype(int), np.round(xs[:, 0, 0]).astype(int)]
    return any(
        bool((
            middle
            & (filled(grown, _X_ARMS, half_w, half_h).min(axis=1) - filled(patch, _X_GAPS, half_w, half_h).max(axis=1) >= 0.9)
            & ((filled(tall, _X_BEYOND, half_w, half_h) >= 0.9).sum(axis=1) <= 1)
        ).any())
        for half_w, half_h in ((0.5, 0.4), (0.6, 0.45), (0.6, 0.55))
    )


def _x_head_center(no_lines: np.ndarray, stem_x: int, end: int, stem_up: bool, spacing: float) -> float | None:
    """符干那头的 X 形符头（谱线已抹掉）：符干朝上时符头在符干左边，朝下时在右边。在末端上下一个多线距里
    找挨着符干的那块墨，高度像一个符头（0.6~1.4 线距）就返回它上下两端的中点。"""
    width = int(round(1.3 * spacing))
    # 符干自己那几列不算（stem_x 是符干中线，符干有两三个像素粗），不然量到的是一长段符干。
    trim = max(2, int(round(0.2 * spacing)))
    left, right = (max(0, stem_x - width), max(0, stem_x - trim)) if stem_up else (stem_x + trim, stem_x + width + 1)
    if left >= right:
        return None
    y0, y1 = max(0, int(end - 1.5 * spacing)), min(no_lines.shape[0], int(end + 1.5 * spacing) + 1)
    rows = np.flatnonzero(no_lines[y0:y1, left:right].any(axis=1))
    if not len(rows):
        return None
    # 只要离末端最近的那段连续的墨（谱线、加线抹掉留下的一两行空隙不算断开）。
    gap = max(3, int(round(0.2 * spacing)))
    runs = np.split(rows, np.flatnonzero(np.diff(rows) > gap) + 1)
    run = min(runs, key=lambda r: 0 if r[0] <= end - y0 <= r[-1] else min(abs(r[0] - (end - y0)), abs(r[-1] - (end - y0))))
    height = run[-1] - run[0] + 1
    if not 0.6 * spacing <= height <= 1.4 * spacing:
        return None
    return float(y0 + (run[0] + run[-1]) / 2)

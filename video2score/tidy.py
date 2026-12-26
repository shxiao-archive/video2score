"""把投票后的小节图收拾干净：谱线整条重画、清掉背景残渣、抹掉视频里的小节号。

输入是墨迹图（0~1，1 是纯黑）和谱线几何；原地修改。
- 谱线：五线谱整条画；TAB 在压着数字的地方断开（线上下半个线距内有一段够高的墨）。
- 残渣：落在谱表上方 5 个、下方 3 个线距以外的块、从画面边缘截进来的谱表外的块、大块的浅灰块。
- 小节号：左右小节线旁边、谱表上方的小数字块（排版时按正确的号重印）。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# 画出来的谱线、小节线有多黑。
_LINE = 0.9


@dataclass
class Geometry:
    """一张小节图里的谱线位置（绝对 y）和小节线位置。"""

    spacing: float
    groups: list[tuple[list[float], bool]]  # (这组谱线的 y, 是不是 TAB)
    left: int
    right: int

    @property
    def top(self) -> float:
        return self.groups[0][0][0]

    @property
    def bottom(self) -> float:
        return self.groups[-1][0][-1]


def geometry(staff_top: float, lines: tuple[float, ...], layout, kind: str, spacing: float, left: int, right: int) -> Geometry:
    """从小节记录（相对 staff_top 的谱线、layout、谱类）算出几何。

    哪组是 TAB：layout 里标了就用标记；没标时，五线谱+TAB 的第二组、纯 TAB 谱、不是 5 条线的组是 TAB。
    """
    groups: list[tuple[list[float], bool]] = []
    start = 0
    for position, item in enumerate(layout):
        count = int(item[0])
        ys = [staff_top + float(value) for value in lines[start : start + count]]
        start += count
        marked = item[2] if len(item) > 2 else None
        if marked is not None:
            is_tab = marked == "tab"
        else:
            is_tab = count != 5 or kind == "tab" or (kind == "staff+tab" and position > 0)
        groups.append((ys, is_tab))
    return Geometry(spacing, groups, left, right)


def tidy(ink: np.ndarray, geo: Geometry) -> np.ndarray:
    geo = _snap_lines(ink, geo)
    ink = _drop_residue(ink, geo)
    ink = _drop_faint(ink)
    # 哪些列压着 TAB 数字，要在抹旧线之前看：抹线会带走数字贴着线的笔画。
    occupied = {
        int(round(y)): _occupied(ink, int(round(y)), geo.left, geo.right, geo.spacing, _thickness(geo.spacing))
        for ys, is_tab in geo.groups
        if is_tab
        for y in ys
    }
    _erase_old_lines(ink, geo, occupied)
    # 抹小节号放在抹旧线之后：压在顶线上的号这时才和谱线分开。
    _erase_labels(ink, geo)
    _redraw_lines(ink, geo, occupied)
    return ink


def _snap_lines(ink: np.ndarray, geo: Geometry) -> Geometry:
    """谱线位置对到图里旧线真正所在的行：检测出的线位是小数，四舍五入可能差一行，
    重画的线就会挪一像素、压到贴着线的符头边上。旧线不够明显时保持原位。"""
    groups: list[tuple[list[float], bool]] = []
    solid = ink[:, geo.left : geo.right + 1] >= 0.35
    need = 0.3 * solid.shape[1]
    for ys, is_tab in geo.groups:
        snapped = []
        for y in ys:
            row = int(round(y))
            if not 1 <= row < ink.shape[0] - 1:
                snapped.append(y)
                continue
            counts = {r: int(solid[r].sum()) for r in (row - 1, row, row + 1)}
            best = max(counts, key=lambda r: (counts[r], r == row))
            snapped.append(float(best) if counts[best] >= need and counts[best] > counts[row] else y)
        groups.append((snapped, is_tab))
    return Geometry(geo.spacing, groups, geo.left, geo.right)


def _crossing_arc(ink: np.ndarray, labels: np.ndarray, index: int, box: np.ndarray, spacing: float) -> bool:
    """跨过小节线的细弧：比一个线距宽、不到一个线距高、墨稀（一道细笔），而且是纯黑的（不是投票剩下的灰色插画）。"""
    x, y, w, h, area = (int(value) for value in box)
    if w < 1.0 * spacing or h > 1.0 * spacing or area > 0.35 * spacing * w:
        return False
    part = labels[y : y + h, x : x + w] == index
    return float(ink[y : y + h, x : x + w][part].mean()) >= 0.8


def _thickness(spacing: float) -> int:
    return max(1, int(round(spacing * 0.09)))


def clusters(solid: np.ndarray, gap: int = 1) -> tuple[int, np.ndarray, np.ndarray]:
    """连通块，但只隔 gap 像素的碎点算一块（断成一串点的空心符头算一整块）：在膨胀过的图上分块。
    返回（块数，每个像素的块号，每块的外框和面积）。面积只数 solid 里的像素。"""
    solid = solid.astype(np.uint8)
    size = 2 * gap + 1
    grown = cv2.dilate(solid, np.ones((size, size), np.uint8))
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(grown, connectivity=8)
    labels = np.where(solid > 0, labels, 0)
    stats[:, cv2.CC_STAT_AREA] = np.bincount(labels.ravel(), minlength=count)
    return count, labels, stats


def _drop_faint(ink: np.ndarray) -> np.ndarray:
    """整块都不够黑（没有一个像素过 0.6）的淡灰碎屑：投票没投干净的背景。"""
    faint = (ink >= 0.12).astype(np.uint8)
    count, labels, _stats = clusters(faint)
    if count < 2:
        return ink
    darkest = np.zeros(count, np.float32)
    np.maximum.at(darkest, labels.ravel(), ink.ravel())
    cleaned = ink.copy()
    cleaned[(darkest < 0.6)[labels] & (labels > 0)] = 0.0
    return cleaned


def _erase_old_lines(ink: np.ndarray, geo: Geometry, occupied: dict[int, np.ndarray]) -> None:
    """重画之前先抹掉原来的谱线（谱线碎段、错开一两像素的旧线）。

    只抹线附近几行里、竖着很薄、又属于一整段长横线（超过 1 个线距）的墨。数字、字母的横笔短，
    符头、符杠、符干在竖直方向厚，都留着；TAB 上压着数字的列不动。
    """
    spacing = geo.spacing
    thickness = _thickness(spacing)
    reach = thickness + 2
    long = max(5, int(round(1.0 * spacing)))
    solid = (ink >= 0.35).astype(np.uint8)
    thin = solid & ~cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((thickness + 3, 1), np.uint8)).astype(bool)
    horizontal = cv2.morphologyEx(thin.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, long), np.uint8)).astype(bool)
    for ys, is_tab in geo.groups:
        for y in ys:
            row = int(round(y))
            y0, y1 = max(0, row - reach), min(ink.shape[0], row + reach + 1)
            erase = horizontal[y0:y1, geo.left : geo.right + 1].copy()
            if is_tab and row in occupied:
                erase[:, occupied[row][: erase.shape[1]]] = False
            band = ink[y0:y1, geo.left : geo.right + 1]
            band[erase] = 0.0


def _redraw_lines(ink: np.ndarray, geo: Geometry, occupied: dict[int, np.ndarray]) -> None:
    """按检测到的线位画标准粗细的直线，TAB 在压着数字的列断开；并重画两侧小节线。"""
    spacing = geo.spacing
    thickness = _thickness(spacing)
    width = geo.right - geo.left + 1
    for ys, is_tab in geo.groups:
        for y in ys:
            row = int(round(y))
            y0 = max(0, row - thickness // 2)
            draw = np.ones(width, bool)
            if is_tab and row in occupied:
                draw = ~occupied[row]
            segment = ink[y0 : y0 + thickness, geo.left : geo.right + 1]
            segment[:, draw[: segment.shape[1]]] = np.maximum(segment[:, draw[: segment.shape[1]]], _LINE)
        y0 = int(round(ys[0]))
        y1 = int(round(ys[-1])) + 1
        for x in (geo.left, geo.right):
            x0 = max(0, x - thickness // 2)
            ink[y0:y1, x0 : x0 + thickness] = np.maximum(ink[y0:y1, x0 : x0 + thickness], _LINE)


def _occupied(ink: np.ndarray, row: int, left: int, right: int, spacing: float, thickness: int) -> np.ndarray:
    """TAB 线上压着数字的列：线上下半个线距内，这一列有好几行墨（数字的笔画）。

    符干只有一两像素宽、延音弧只有一两行高，都不算：线从它们下面画过去。
    """
    reach = int(round(0.5 * spacing))
    above = ink[max(0, row - reach) : max(0, row - thickness), left : right + 1] >= 0.5
    below = ink[row + thickness + 1 : row + reach + 1, left : right + 1] >= 0.5
    rows = above.sum(axis=0) + below.sum(axis=0)
    tall = (rows >= max(3, int(round(0.2 * spacing)))).astype(np.uint8)[None, :]
    # 太窄的（符干）不算；剩下的左右各让出两像素。
    tall = cv2.morphologyEx(tall, cv2.MORPH_OPEN, np.ones((1, max(2, int(round(0.2 * spacing)))), np.uint8))
    tall = cv2.dilate(tall, np.ones((1, 5), np.uint8))[0] > 0
    _join_wide_digits(ink[:, left : right + 1], row, tall, spacing)
    return tall


def _join_wide_digits(ink: np.ndarray, row: int, tall: np.ndarray, spacing: float) -> None:
    """字距大的两位数（等宽字体的 17）：两个字中间原来就没有弦线（垫着一整块白底），空隙也算压着数字，不画线，不然看着像 1-7。
    尺寸和 tab._groups 认两位数的一样：打头的 1 很窄（不到 0.35 字高）、中心距不到 1.15 字高。中间看得到弦线的是两个音，照旧画。"""
    lined = (ink[max(0, row - 2) : row + 3] >= 0.2).any(axis=0)
    if lined[~tall].mean() < 0.5:
        return  # 弦线印得太淡，看不出哪里没有线
    edges = np.flatnonzero(np.diff(np.concatenate(([False], tall, [False])).astype(np.int8)))
    runs = [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]
    reach = int(round(0.9 * spacing))
    top = max(0, row - reach)
    # 弦线那几行不看：线会把两边的字连成一块。
    solid = (ink[top : row + reach + 1] >= 0.5).astype(np.uint8)
    solid[max(0, row - top - 2) : row - top + 3] = 0
    _count, labels, stats, _centroids = cv2.connectedComponentsWithStats(solid, connectivity=8)

    def box(x0: int, x1: int) -> tuple[int, int]:
        """压在这几列上的字的宽、高：弦线把它分成上下两半，合起来量；0 的左右两笔是一个字。"""
        near = [index for index in np.unique(labels[:, x0:x1]) if index]
        left, up, width, height = stats[near, 0], stats[near, 1], stats[near, 2], stats[near, 3]
        return int((left + width).max() - left.min()), int((up + height).max() - up.min())

    joined = False
    for (a0, a1), (b0, b1) in zip(runs, runs[1:]):
        (width, height), (_other, size) = box(a0, a1), box(b0, b1)
        # 和右边的字差不多高才是数字的 1（小节线、符干顶到上下沿）。一个数最多两个字，刚并过的不再往后并。
        near = not joined and width <= 0.35 * size and (b0 + b1 - a0 - a1) / 2.0 <= 1.15 * size and 0.8 * size <= height <= 1.2 * size < 2.4 * reach
        half = size // 2
        joined = bool(near and (ink[max(0, row - half) : row + half + 1, a1:b0] >= 0.2).any(axis=0).mean() < 0.3)
        if joined:
            tall[a1:b0] = True


def _drop_residue(ink: np.ndarray, geo: Geometry) -> np.ndarray:
    """按连通块清背景残渣。"""
    spacing = geo.spacing
    solid = (ink >= 0.35).astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(solid, connectivity=8)
    height, width = ink.shape
    # 谱表上方 3 个线距以内的都留（速度、滑音记号、连音数字）；更高处只留粗体的块（合并休止的小节数）。
    zone_top = geo.top - 3.0 * spacing
    bold_top = geo.top - 5.5 * spacing
    zone_bottom = geo.bottom + 3.0 * spacing
    staff_top = geo.top - 0.5 * spacing
    staff_bottom = geo.bottom + 0.5 * spacing
    # 只有合并休止的小节，谱表上方高处才可能有东西（它的小节数，粗体）。
    multirest = has_multirest(ink, geo)
    drop = np.zeros(count, bool)
    for index in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[index])
        y1 = y + h
        # 完全在谱表下方 3 个线距以外；上方 3 个线距以外的，除非是粗体。
        if y > zone_bottom or y1 < bold_top:
            drop[index] = True
            continue
        if y1 < zone_top and not (multirest and _is_bold(labels[y:y1, x : x + w] == index, spacing)) and not _high_dot(solid, stats[index], spacing):
            drop[index] = True
            continue
        outside = y1 < staff_top or y > staff_bottom
        # 谱表外、碰到画面边缘：从邻格截进来的残块、画面外伸进来的插画。
        # 跨小节线的连线、滑音弧（从这一格的音一直画过小节线）也碰左右边：纯黑的细弧、伸进格里一个线距以上的留着。
        if outside and (x <= 0 or x + w >= width or y <= 0 or y1 >= height) and not (
            y > 0 and y1 < height and _crossing_arc(ink, labels, index, stats[index], spacing)
        ):
            drop[index] = True
            continue
        # 大块的浅灰：没投掉的背景画。
        if area > 4 * spacing * spacing:
            part = labels[y:y1, x : x + w] == index
            if float(ink[y:y1, x : x + w][part].mean()) < 0.55:
                drop[index] = True
    cleaned = ink.copy()
    cleaned[drop[labels]] = 0.0
    return cleaned


def _high_dot(solid: np.ndarray, box: np.ndarray, spacing: float) -> bool:
    """高音加线上的附点：不到半个线距见方的实心小圆，左边两个线距以内有大半个符头那么多的墨。"""
    x, y, w, h, area = (int(value) for value in box)
    if not (0.2 * spacing <= min(w, h) and max(w, h) <= 0.55 * spacing and area >= 0.5 * w * h):
        return False
    reach = int(round(0.5 * spacing))
    head = solid[max(0, y - reach) : y + h + reach, max(0, x - int(round(2.0 * spacing))) : x]
    return int(head.sum()) >= 0.45 * spacing * spacing


def rest_bar(dark: np.ndarray, top: int, bottom: int, need: float, thick: float, spacing: float) -> bool:
    """dark（布尔墨迹图，只含这一小节）的 [top, bottom) 行里有没有一道合并休止的粗横杠：墨连成 need 像素以上的行不少于 thick 行。
    谱表中间一道平的连音横杠也够粗够长：它的符干只朝一边伸（十六分音符靠里那道横杠，另一边也只伸到外面那道），休止横杠两头的短竖上下对称（或者没有）。
    贴着中线的延音弧线加上谱线也够厚：它越往弧顶越短，横杠是矩形，各行两头齐。"""
    longest: list[tuple[int, int, int]] = []
    for row in range(max(0, top), min(dark.shape[0], bottom)):
        edges = np.flatnonzero(np.diff(np.concatenate(([0], dark[row].astype(np.int8), [0]))))
        runs = edges[1::2] - edges[::2]
        if runs.size and runs.max() >= need:
            index = int(runs.argmax())
            longest.append((row, int(edges[2 * index]), int(edges[2 * index + 1])))
    if len(longest) < thick:
        return False
    # 压着谱线的一两行、压着背景的几行长短不一：取中位数，看多数行齐不齐。
    edges = np.array(longest)[:, 1:]
    if (np.median(np.abs(edges - np.median(edges, axis=0)), axis=0) > 0.2 * spacing).any():
        return False
    _row, start, end = min(longest, key=lambda item: item[2] - item[1])  # 压着谱线的那几行会一直连到小节线
    # 从横杠往外，两头这几列里的墨连着伸出去多远。
    side = max(2, int(round(0.3 * spacing)))
    ends = np.concatenate((dark[:, max(0, start - 1) : start + side], dark[:, end - side : end + 1]), axis=1).any(axis=1)

    def reach(rows: range) -> int:
        return next((step for step, row in enumerate(rows) if not ends[row]), len(rows))

    above, below = reach(range(longest[0][0] - 1, -1, -1)), reach(range(longest[-1][0] + 1, dark.shape[0]))
    return not (max(above, below) >= 1.2 * spacing and min(above, below) <= 0.5 * max(above, below))


def has_multirest(ink: np.ndarray, geo: Geometry) -> bool:
    """五线谱中线上一道粗横杠（合并休止）：中线上下 0.4 个线距里，有好几行墨连成小节宽度的四分之一以上。"""
    ys, _is_tab = geo.groups[0]
    middle = int(round((ys[0] + ys[-1]) / 2))
    reach = int(round(0.4 * geo.spacing))
    # 谱线本身占一两行；粗横杠要比它厚得多。
    thick = max(4, int(round(0.35 * geo.spacing)))
    return rest_bar(ink[:, geo.left : geo.right + 1] >= 0.5, middle - reach, middle + reach + 1, 0.25 * (geo.right - geo.left), thick, geo.spacing)


def simile_mark(ink: np.ndarray, geo: Geometry) -> int:
    """小节反复记号：一格里是 %（重复前一小节）返回 1，是骑在小节线上的 //（重复前两小节）的一半返回 2，都不是返回 0。

    记号是一道从左下到右上的粗斜杠（加两个点），每组谱线（五线谱、TAB）中间都画一个，横向位置相同。
    腐蚀掉 0.2 个线距后（谱线、小节线、符干、细滑音线都没了），找高 1.5 个线距以上、斜 35°～65° 的块；
    贴着左右小节线的是 //（另一半在相邻那格），否则是 %。
    """
    size = max(2, int(round(0.2 * geo.spacing)))
    solid = cv2.erode((ink >= 0.5).astype(np.uint8), np.ones((size, size), np.uint8))
    width = geo.right - geo.left
    centers: list[float] = []
    for ys, _is_tab in geo.groups:
        band = solid[max(0, int(ys[0])) : int(ys[-1]) + 1, geo.left : geo.right + 1]
        count, labels, stats, _centroids = cv2.connectedComponentsWithStats(band)
        found = None
        for label in range(1, count):
            x, _y, w, h, _area = stats[label]
            if h < 1.5 * geo.spacing or w < geo.spacing:
                continue
            rows, cols = np.nonzero(labels == label)
            dx, dy = cols - cols.mean(), rows - rows.mean()
            angle = np.degrees(0.5 * np.arctan2(2 * (dx * dy).mean(), (dx * dx).mean() - (dy * dy).mean()))
            if -65 <= angle <= -35:
                found = x + w / 2
                break
        if found is None:
            return 0
        centers.append(found)
    if not centers or max(centers) - min(centers) > geo.spacing:
        return 0
    edge = 1.5 * geo.spacing
    return 2 if min(centers) < edge or max(centers) > width - edge else 1


def _is_bold(mask: np.ndarray, spacing: float) -> bool:
    """粗体的块：够高，腐蚀掉 0.15 个线距以后还剩三成以上的墨（细的文字、插画线条剩不了多少）。"""
    if mask.shape[0] < 0.8 * spacing:
        return False
    size = max(2, int(round(0.15 * spacing)))
    total = int(mask.sum())
    return total > 0 and cv2.erode(mask.astype(np.uint8), np.ones((size, size), np.uint8)).sum() >= 0.3 * total


def _on_ledger(region: np.ndarray, y: int, geo: Geometry) -> bool:
    """谱上加线的全音符（没有符干，个头和号差不多）：第一线往上整数个线距处有一道加线横穿整块。y 是 region 第一行。"""
    reach = max(1, int(round(0.12 * geo.spacing)))
    whole = region.mean(axis=1) >= 0.95
    rows = (int(round(geo.top - step * geo.spacing)) - y for step in (1, 2, 3))
    return any(whole[max(0, row - reach) : max(0, row + reach + 1)].any() for row in rows)


def _erase_labels(ink: np.ndarray, geo: Geometry) -> None:
    """视频里印的小节号：小节线左 2.5 到右 5.5 个线距（右边线只看左侧，那是下一小节的号露进来），
    谱表顶线上方 3 个线距以内、不连谱线、个头不超过 1.1 个线距的块。"""
    spacing = geo.spacing
    top = geo.top
    y0 = max(0, int(top - 3.0 * spacing))
    # 号的底边可能压着顶线（抹掉旧线以后它和谱线分开了）。
    y1 = int(top + 0.3 * spacing)
    if y1 <= y0:
        return
    boxes = [
        (max(0, int(geo.left - 2.5 * spacing)), int(geo.left + 5.5 * spacing)),
        (max(0, int(geo.right - 2.5 * spacing)), ink.shape[1]),
    ]
    solid = (ink >= 0.35).astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(solid, connectivity=8)
    frames = [
        (int(x), int(y), int(x + w), int(y + h))
        for x, y, w, h, _area in stats[1:]
        if h > 1.1 * spacing or w > 2.5 * spacing
    ]
    for index in range(1, count):
        x, y, w, h, _area = (int(value) for value in stats[index])
        if y < y0 - 2 or y + h > y1 or h > 1.1 * spacing or w > 2.5 * spacing:
            continue
        # 被别的块框住的字（排练号方框里的字母）不是小节号。
        if any(fx0 <= x and x + w <= fx1 and fy0 <= y and y + h <= fy1 for fx0, fy0, fx1, fy1 in frames):
            continue
        if any(a <= x and x + w <= b for a, b in boxes):
            region = labels[y : y + h, x : x + w] == index
            if w >= 1.6 * spacing and _on_ledger(region, y, geo):
                continue
            ink[y : y + h, x : x + w][region] = 0.0

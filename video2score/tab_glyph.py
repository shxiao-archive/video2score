"""读 TAB 的底层：谱线和品位的数据结构、数字模板库（带缓存）、从小节图切出字形、认单个字形、按本视频字体校准模板。

模板库 tab_bank 的缓存只在这里有一份；tab、tab_segment、tab_marks 都从这里取。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import cv2
import numpy as np
from video2score.numbers import _DIGIT_BANKS, _HOLES, _fit_glyph, _glyph_corr, _holes, corr_all
from video2score.ocr import _font_paths, fit_gray


# 认一个字至少要这么像，并且比第二名高出这么多。
MIN_SCORE = 0.60
MIN_MARGIN = 0.04

# 模板里除了数字，还有 TAB 谱号的字母、括号和滑音斜线：认成它们的块不当品位。
_EXTRA = ("T", "A", "B", "(", ")", "x", "X", "/", "\\")

Bank = tuple[tuple[str, np.ndarray], ...]


@dataclass
class TabStaff:
    """一组 TAB 谱线。lines 是小节图里的绝对 y，从上到下。"""

    lines: tuple[float, ...]
    spacing: float
    # 这首谱的字号：字块的大小按它量。0 是和弦距差不多，按弦距量；粗体大字比弦距高出两成以上时是字高（见 _large_digits）。
    size: float = 0.0

    @property
    def top(self) -> float:
        return self.lines[0]

    @property
    def bottom(self) -> float:
        return self.lines[-1]

    @property
    def strings(self) -> int:
        return len(self.lines)


@dataclass
class FretNote:
    string: int
    fret: int
    x: float
    left: int
    right: int
    score: float
    # 带括号：延音（接前一个音）。GP、MuseScore 都这样画延音后的音。
    paren: bool = False
    # 后面紧跟的滑音斜线："/" 往上滑，"\\" 往下滑。slide_next：斜线后面同一组里还有音（从它滑到那个音），
    # 否则是滑出（"/" 向上滑出，"\\" 向下滑出）。
    slide: str | None = None
    slide_next: bool = False
    # 前面紧挨的斜线（一组数字开头的斜线）：滑入，"/" 是从下滑入。
    slide_in: str | None = None
    # 后面那道斜线的横坐标（离前后哪个音近）。
    slide_x: float | None = None
    # 和下一个音之间既有斜线、又有弧线：连奏滑音，另写连线。
    slur_next: bool = False
    # 斜线上方印着 "sl."：连奏滑音（只写滑音，不写连线）。
    legato: bool = False
    # 闷音：TAB 上写 X，品位记 0。
    dead: bool = False
    # 上面搭着的弧线（击弦、勾弦）："start" 弧线往右伸，"stop" 往左伸。
    arc: str | None = None
    # 和下一个音（同一根弦）之间有一道分开画的弧线（数字上方或下方）。
    arc_next: bool = False
    # 弧线从这个音往右伸出去、从左边伸进来（只看得到靠着音的一截）。
    arc_out: bool = False
    arc_in: bool = False
    # 比一般的数字小一号：装饰音。
    small: bool = False
    # 投票时正好一半的帧读到它（两帧里只有一帧）：要清洗图也读得出来才留。
    weak: bool = field(default=False, repr=False)
    # 斜线是一半对一半投出来的（两帧里只有一帧看到）：清洗图上同一个音没有斜线就去掉。
    slide_weak: bool = field(default=False, repr=False)
    # 几帧里有的读成了别的品位：那些读法，留给五线谱符头定（tabscore_tuning._settle_split_votes）。
    others: tuple[int, ...] = field(default=(), repr=False)
    canvases: list[np.ndarray] = field(repr=False, default_factory=list)


@dataclass
class Onset:
    """同一时刻发声的一组音（单音或和弦）。"""

    x: float
    notes: list[FretNote]


@dataclass
class _Glyph:
    x0: int
    y0: int
    x1: int
    y1: int
    mask: np.ndarray
    string: int = -1
    # 去掉粘在两端的弦线残段后的样子。原样认不出时再试它（括号后面常粘一段线）。
    trimmed: "_Glyph | None" = None

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0


@lru_cache(maxsize=1)
def tab_bank() -> Bank:
    """数字（手工模板 + 字体）以及字母、括号（字体）：用冻结的（resources/glyphs.npz），没有才用本机字体现画。"""
    from video2score.glyphs import frozen_bank

    return frozen_bank("tab") or _tab_bank_from_fonts()


def _tab_bank_from_fonts() -> Bank:
    bank: list[tuple[str, np.ndarray]] = [(str(digit), template) for digit, template in _DIGIT_BANKS]
    for path in _font_paths():
        bank.extend(_render(path, "0123456789" + "".join(_EXTRA)))
    return tuple(bank)


def _render(path: object, characters: str) -> list[tuple[str, np.ndarray]]:
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype(str(path), 64)
    except OSError:
        return []
    rendered: list[tuple[str, np.ndarray]] = []
    for character in characters:
        canvas = Image.new("L", (110, 110), 0)
        ImageDraw.Draw(canvas).text((20, 10), character, fill=255, font=font)
        ink = np.array(canvas) > 127
        rows = np.flatnonzero(ink.any(axis=1))
        cols = np.flatnonzero(ink.any(axis=0))
        if not rows.size:
            continue
        crop = ink[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        rendered.append((character, _fit_glyph(crop)))
        if character.isdigit():
            # 有的谱面数字压在弦线上、线不断开，数字里穿过一道横线（0 看起来像 θ）。
            # 线穿过的高度因字体而异：有的在中间，有的正好压着 7 的上横，所以顶、1/4、中、3/4、底各做一个。
            thickness = max(1, crop.shape[0] // 14)
            for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
                crossed = crop.copy()
                row = min(crossed.shape[0] - thickness, int(round(fraction * (crossed.shape[0] - thickness))))
                crossed[row : row + thickness] = True
                rendered.append((character, _fit_glyph(crossed)))
    return rendered


def _glyph_region(image: np.ndarray, staff: TabStaff) -> tuple[np.ndarray, list[float], float]:
    """读品位的那一条（黑底白字），各弦在里面的 y，和量字块用的字号。"""
    size = max(staff.spacing, staff.size)
    margin = size if staff.size else 0.8 * size  # 大字外面再套一个圈（二分、全音符）有 1.6 个字高
    y0 = max(0, int(staff.top - margin))
    y1 = min(image.shape[0], int(staff.bottom + margin) + 1)
    return (255 - image[y0:y1]).astype(np.uint8), [line - y0 for line in staff.lines], size


def _string_bands(ink: np.ndarray, lines: list[float], spacing: float) -> tuple[np.ndarray, np.ndarray, int]:
    """(长横线, 弦线那几行, 弦线上下各几行)。只在弦线那几行里抹长横线：数字的横笔若和弦线连成一片，也只丢这两三行。"""
    length = max(9, int(round(1.2 * spacing)))
    long_runs = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1)))
    band = np.zeros_like(ink)
    reach = max(2, int(round(0.1 * spacing)))
    for line in lines:
        row = int(round(line))
        band[max(0, row - reach) : row + reach + 1] = 1
    return long_runs, band, reach


def _large_digits(measures: list[tuple[np.ndarray, TabStaff, tuple[int, int] | None]]) -> float:
    """有的谱品位是粗体大字，比弦距高出两成到七成：竖笔够得上符干的长度，会被当成符干抹掉。返回字高是弦距的几倍，不是大字返回 0。
    数单独成块、正压在一根弦上、比弦距高的字，平均每小节够一个才算；开头的 TAB 谱号（三个字母叠在一列）不数。"""
    found: list[float] = []
    for image, staff, _bars in measures:
        spacing = staff.spacing
        region, lines, _size = _glyph_region(image, TabStaff(staff.lines, spacing))
        ink = (region >= 110).astype(np.uint8)
        long_runs, band, _reach = _string_bands(ink, lines, spacing)
        _count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(cv2.subtract(ink, long_runs & band), connectivity=8)
        big = [
            (int(x), int(x + w), h / spacing)
            for x, y, w, h, area in stats[1:]
            if 1.2 * spacing <= h <= 1.7 * spacing
            and 0.35 * h <= w <= 0.8 * h
            and area >= 0.3 * w * h
            and min(abs(y + h / 2.0 - line) for line in lines) <= 0.25 * spacing
        ]
        found += [h for x0, x1, h in big if sum(a < x1 and x0 < b for a, b, _h in big) == 1]
    return float(np.median(found)) if found and len(found) >= len(measures) else 0.0


def _glyphs(region: np.ndarray, lines: list[float], spacing: float, size: float = 0.0) -> list[_Glyph]:
    """弦线附近、像一个字那么大的墨迹块。size 是字号（TabStaff.size），比弦距小就按弦距。"""
    size = max(size, spacing)
    ink = (region >= 110).astype(np.uint8)
    if size > spacing:
        ink = _without_rings(ink, lines, size)
    # 先抹符干和小节线：比 1.1 个字号长的竖线（数字的竖笔没这么长）。
    # 要在抹弦线之前做：这时符干还是穿过弦线的一整条；弦线抹掉后它断成几小截，就抹不干净了。
    tall = max(9, int(round(1.1 * size)))
    column = cv2.getStructuringElement(cv2.MORPH_RECT, (1, tall))
    stems = cv2.morphologyEx(ink, cv2.MORPH_OPEN, column)
    # 弦线抹断的字下面再拼回去。
    long_runs, band, reach = _string_bands(ink, lines, spacing)
    if _part_stacked(ink, stems, long_runs & band, lines, size, reach):
        stems = cv2.morphologyEx(ink, cv2.MORPH_OPEN, column)
    _keep_brackets(stems, cv2.subtract(ink, long_runs & band), size)
    # 竖线穿过弦线的那一点也属于弦线，留着，免得把弦线切断。
    without_stems = cv2.subtract(ink, stems)
    cleaned = cv2.subtract(without_stems, long_runs & band)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    pieces: list[_Glyph] = []
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        # 小碎块先留着：抹线切下来的一小截字尾，要拼回去。
        # 圈起来的数字（GP 的二分、全音符）连着后面的延音弧，会比一个字宽不少，也先留着。
        circle_like = 1.0 * size <= height and width <= 1.35 * height
        if width > (1.6 if circle_like else 1.3) * size and height <= 1.8 * size:
            # 圈起来的数字后面拖着一条长延音弧（⑤⌣⌣(5)），抹线后下半圈和弧连成一长条：
            # 截下最左边一截留着（圈在左边），能和上半圈拼回去；右边的弧不要。
            # 滑音斜线把两边的数字连成一长条时，右端也有一个字那么高（弧和斜线的末端没有）：右边一截也留着；
            # 左端不到一个字高的（斜线从那头起），只留右边。
            keep = int(round(1.25 * size))
            block = labels[y : y + height, x : x + width] == index
            digit = int(round(0.6 * size))
            left_tall, right_tall = (
                _end_height(cleaned, band, y, y + height, start, start + digit) >= 0.7 * size for start in (x, x + width - digit)
            )
            spans = [(0, keep)] if left_tall or not right_tall else []
            if right_tall:
                spans.append((max(keep if left_tall else 0, width - keep), width))
            for start, end in spans:
                part = block[:, start:end]
                rows = np.flatnonzero(part.any(axis=1))
                if rows.size:
                    pieces.append(_Glyph(x + start, y + int(rows[0]), x + end, y + int(rows[-1]) + 1, part[rows[0] : rows[-1] + 1]))
            continue
        if area < 2 or width > (1.6 if circle_like else 1.3) * size or height > 1.8 * size:
            continue
        pieces.append(_Glyph(x, y, x + width, y + height, labels[y : y + height, x : x + width] == index))
    glyphs = [part for glyph in _rejoin(pieces, ink, reach, spacing, band, 1.3 * size, 0.85 * size if size > spacing else None) for part in _open_circle(glyph, size, ink)]
    glyphs = _distinct([glyph for glyph in glyphs if int(glyph.mask.sum()) >= 4])
    # 已经端正压在一根弦上的括号是完整的：再往外够，弦距窄时会把旁边那根弦的一截接上来，变得有两个字高。
    # 字比弦距高的谱，上下两头本来就快挨着旁边的弦，数字也一样。
    glyphs = [
        glyph if (size > spacing or glyph.width < 0.45 * glyph.height) and _on_string(glyph, lines, spacing) is not None else _through_line(glyph, ink, band)
        for glyph in glyphs
    ]
    kept: list[_Glyph] = []
    for glyph in glyphs:
        # 太宽的块多半是数字的底边连上了旁边的弦线（12 的 2），先剪掉两端只在线上的部分。
        if glyph.width > 1.1 * size:
            glyph = _trim_line_stubs(glyph, lines, reach, force=True)
        glyph.trimmed = _trim_line_stubs(glyph, lines, reach)
        # 括号比数字高，放到 1.7 个线距。比一个字宽的（"0/" 这种数字粘着斜线）也留着，读的时候再拆。
        if not 0.40 * size <= glyph.height <= 1.7 * size or glyph.width > 1.6 * size:
            continue
        centre = (glyph.y0 + glyph.y1) / 2.0
        string = int(np.argmin([abs(centre - line) for line in lines]))
        if abs(centre - lines[string]) > 0.42 * spacing:
            continue
        glyph.string = string
        kept.append(glyph)
    return kept


def _without_rings(ink: np.ndarray, lines: list[float], size: float) -> np.ndarray:
    """大字外面的圈（二分、全音符）比弦距大得多，抹弦线后断成几道弧，_open_circle 拼不出整圈：先在原图上找出来抹掉，留下里面的字。
    圈是一道细线画的正圆，圆心在弦上、半径 0.65～0.95 个字号：一圈九成以上有墨，再往外一点大半是白的。"""
    height, width = ink.shape
    angles = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
    columns = np.arange(width)[:, None]
    near = cv2.dilate(ink, np.ones((3, 3), np.uint8))
    outer = max(3, int(round(0.15 * size)))

    def covered(image: np.ndarray, line: float, radius: float) -> np.ndarray:
        """圆心在弦上每一列时，圆周上有墨的比例。伸出图外的算没有墨。"""
        ys = np.round(line + radius * np.sin(angles)).astype(int)
        xs = np.round(columns + radius * np.cos(angles)).astype(int)
        inside = (ys >= 0) & (ys < height) & (xs >= 0) & (xs < width)
        return (image[np.clip(ys, 0, height - 1), np.clip(xs, 0, width - 1)].astype(bool) & inside).mean(axis=1)

    result = ink.copy()
    ys, xs = np.mgrid[0:height, 0:width]
    for line in lines:
        radii = np.arange(0.65 * size, 0.95 * size, 1.0)
        cover = np.stack([covered(near, line, radius) for radius in radii])
        cover[np.stack([covered(ink, line, radius + outer) for radius in radii]) > 0.4] = 0.0
        while cover.max() >= 0.9:
            index, column = np.unravel_index(int(cover.argmax()), cover.shape)
            distance = np.hypot(ys - line, xs - column)
            result[np.abs(distance - radii[index]) <= max(2.5, 0.1 * size)] = 0
            cover[:, max(0, column - int(size)) : column + int(size)] = 0.0
    return result


def _end_height(cleaned: np.ndarray, band: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> int:
    """一块（y0～y1 行）在 x0～x1 这一头有几行墨。隔着抹掉的弦线正对着的另一截也算：
    12 后面拖着滑落的弧线时，弧线只连着 2 的下半截，光看这半截不到一个字高。"""
    used = cleaned[:, x0:x1].any(axis=1)
    rows = int(np.count_nonzero(used[y0:y1]))
    for edge, step in ((y0 - 1, -1), (y1, 1)):
        gap = 0
        while 0 <= edge < len(used) and band[edge, 0] and not used[edge]:
            edge, gap = edge + step, gap + 1
        half = 0
        while 0 <= edge < len(used) and used[edge]:
            edge, half = edge + step, half + 1
        rows += gap + half if gap and half else 0
    return rows


def _part_stacked(ink: np.ndarray, stems: np.ndarray, strings: np.ndarray, lines: list[float], size: float, reach: int) -> bool:
    """相邻两根弦上的和弦，上下两个数字贴在一起：两个竖笔（1、4）接成一条，长得像符干，会被整条抹掉。
    符干总要伸到数字外面去；这条竖线不出上面那个字的顶、下面那个字的底，两根弦上也各有一个完整的字高、再往外是空的，
    就在两根弦正中间把它俩切开（直接改 ink）。休止符、圈、谱号字母不是正好压着两根弦的两个字高。"""
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(stems, connectivity=8)
    if count < 2:
        return False
    text = cv2.subtract(ink, strings)
    _count, blocks, spans, _centroids = cv2.connectedComponentsWithStats(text, connectivity=8)
    parted = False
    for upper, lower in zip(lines, lines[1:]):
        middle = int(np.ceil((upper + lower) / 2.0)) - 1
        for x, y, width, height, _area in stats[1:]:
            if not (upper - 0.65 * size <= y < middle < y + height <= lower + 0.65 * size):
                continue
            left, right = max(0, int(x - 1.3 * size)), int(x + width + 1.3 * size)
            # 从上面那根弦一直连到下面那根弦的才是两个字；括号的尾巴过了正中间就没了，不切。
            touching = [
                block for block in np.unique(blocks[middle, left:right])
                if block and spans[block, 1] <= upper + reach + 2 and spans[block, 1] + spans[block, 3] >= lower - reach - 1
            ]
            if not touching:
                continue
            x0, x1 = min(spans[block, 0] for block in touching), max(spans[block, 0] + spans[block, 2] for block in touching)
            rows = text[:, x0:x1].any(axis=1)

            def inked(first: float, last: float) -> bool:
                return bool(rows[max(0, int(round(first))) : max(0, int(round(last))) + 1].any())

            above, below = upper - 0.35 * size, lower + 0.35 * size
            if inked(above - 0.1 * size, above) and inked(below, below + 0.1 * size) and not inked(upper - 0.72 * size, upper - 0.65 * size) and not inked(lower + 0.65 * size, lower + 0.72 * size):
                ink[middle, np.isin(blocks[middle], touching)] = 0
                parted = True
    return parted


def _keep_brackets(stems: np.ndarray, ink: np.ndarray, spacing: float) -> None:
    """字体的括号高、中段又直，那一段会被当成符干抹掉，只剩两条边：单独一块、高 1.1～1.4 个线距、比自己的笔画宽一倍左右的弯笔不抹。
    字比弦距还高一点时（1.1～1.2 个线距），4 的竖笔也够长：单独一块、有一个字宽（0.5～0.9 个线距，粗体的 4 到 1.05）的也不抹。"""
    if not stems.any():
        return
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        # 只有两个像素宽的是符干，边上粘着一两点。
        bracket = height <= 1.4 * spacing and max(3, 1.8 * area / height) <= width <= 0.5 * spacing
        digit = height <= 1.2 * spacing and 0.5 * spacing < width <= 1.05 * spacing
        # 顶着上下沿的是截短的符干（线脚上还粘着一点弦线，显得有笔画两倍宽），不是括号。
        inside = 0 < y and y + height < ink.shape[0]
        if inside and height >= max(9, int(round(1.1 * spacing))) and (bracket or digit):
            stems[y : y + height, x : x + width][labels[y : y + height, x : x + width] == index] = 0


def _distinct(glyphs: list[_Glyph]) -> list[_Glyph]:
    """外框几乎一样的只留一个：弦线把圈切成上下两截时，两截打开后是同一个数字。"""
    kept: list[_Glyph] = []
    for glyph in sorted(glyphs, key=lambda item: -item.width * item.height):
        area = glyph.width * glyph.height
        duplicate = False
        for other in kept:
            w = min(glyph.x1, other.x1) - max(glyph.x0, other.x0)
            h = min(glyph.y1, other.y1) - max(glyph.y0, other.y0)
            if w > 0 and h > 0 and w * h >= 0.8 * max(area, other.width * other.height):
                duplicate = True
                break
        if not duplicate:
            kept.append(glyph)
    return kept


def _through_line(glyph: _Glyph, ink: np.ndarray, band: np.ndarray) -> _Glyph:
    """字形的上沿或下沿紧挨着一条弦线时，那几行弦线很可能是字的一部分（压在线上的 7 的上横）。

    把字框延伸过去，框内的弦线像素也算进字形；模板里有带横线的版本来对它。
    """
    rows = band[:, 0].astype(bool)
    y0, y1 = glyph.y0, glyph.y1
    # 中间可能隔着一两行抗锯齿的浅色过渡，3 行以内都算紧挨着。
    above = [row for row in range(max(0, y0 - 3), y0) if rows[row]]
    if above:
        y0 = above[0]
        while y0 > 0 and rows[y0 - 1]:
            y0 -= 1
    below = [row for row in range(y1, min(len(rows), y1 + 3)) if rows[row]]
    if below:
        y1 = below[-1] + 1
        while y1 < len(rows) and rows[y1]:
            y1 += 1
    if y0 == glyph.y0 and y1 == glyph.y1:
        return glyph
    mask = np.zeros((y1 - y0, glyph.width), bool)
    mask[glyph.y0 - y0 : glyph.y0 - y0 + glyph.height] = glyph.mask
    lined = ink[y0:y1, glyph.x0 : glyph.x1].astype(bool) & rows[y0:y1, None]
    mask |= lined
    extended = _Glyph(glyph.x0, y0, glyph.x1, y1, mask, glyph.string)
    return extended


def _trim_line_stubs(glyph: _Glyph, lines: list[float], reach: int, force: bool = False) -> _Glyph:
    """字形左右两端只落在弦线那几行里的列，是粘上的一小段弦线（括号后面常有），裁掉。

    默认只修窄字形；force 时不论宽窄都修（整块比一个字还宽时）。
    """
    rows = np.arange(glyph.y0, glyph.y1)
    in_band = np.zeros(len(rows), bool)
    for line in lines:
        in_band |= np.abs(rows - line) <= reach + 1
    if in_band.all() or not in_band.any():
        return glyph
    outside = glyph.mask[~in_band].any(axis=0)
    columns = np.flatnonzero(outside)
    if columns.size == 0:
        return glyph
    left, right = int(columns[0]), int(columns[-1]) + 1
    if left == 0 and right == glyph.width:
        return glyph
    # 只修窄字形（括号、1）。4 的横笔、2 的底笔也压在线上并伸出去，不能剪。
    if not force and right - left >= 0.45 * glyph.height:
        return glyph
    mask = glyph.mask[:, left:right]
    rows_used = np.flatnonzero(mask.any(axis=1))
    top, bottom = int(rows_used[0]), int(rows_used[-1]) + 1
    return _Glyph(glyph.x0 + left, glyph.y0 + top, glyph.x0 + right, glyph.y0 + bottom, mask[top:bottom])


def _open_circle(glyph: _Glyph, spacing: float, ink: np.ndarray | None = None) -> list[_Glyph]:
    """圈起来的品位（GP 的 ⑤、⑫）：外面一圈细环，里面一个或两个数字。只留里面的数字，两位数拆成两个字。

    弦线常从圈里的数字中间穿过，抹线后数字缺了一截。给了 ink 时，数字框里的墨按原图取，
    穿过的那段弦线也留着，交给带横线的模板去认。
    """
    height, width = glyph.mask.shape
    # 圈比数字大，而且接近正圆。
    if not 1.1 * spacing <= height <= 1.8 * spacing or not 0.75 <= width / max(1, height) <= 1.3:
        return [glyph]
    border = max(2, int(round(0.18 * min(height, width))))
    ring = np.zeros_like(glyph.mask)
    ring[:border], ring[-border:], ring[:, :border], ring[:, -border:] = True, True, True, True
    # 四条边都有四成以上被墨盖住：是一个圈。4 的上边只有一个尖、下边只有一根竖笔，不算。
    sides = [
        glyph.mask[:border].any(axis=0).mean(),
        glyph.mask[-border:].any(axis=0).mean(),
        glyph.mask[:, :border].any(axis=1).mean(),
        glyph.mask[:, -border:].any(axis=1).mean(),
    ]
    if min(sides) < 0.4:
        return [glyph]
    if ink is not None:
        opened = _circle_digit(glyph, ink)
        if opened is not None and opened.height >= 0.4 * height:
            return _columns(opened)
    inner = glyph.mask & ~cv2.dilate(
        (glyph.mask & ring).astype(np.uint8), np.ones((3, 3), np.uint8)
    ).astype(bool)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(inner.astype(np.uint8), connectivity=8)
    if count < 2:
        return [glyph]
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, _area = (int(value) for value in stats[index])
    if h < 0.4 * height:
        return [glyph]
    return [_Glyph(glyph.x0 + x, glyph.y0 + y, glyph.x0 + x + w, glyph.y0 + y + h, labels[y : y + h, x : x + w] == index)]


def _columns(glyph: _Glyph) -> list[_Glyph]:
    """按空列切开：圈里的 12 是 1 和 2 两个字，和不带圈的两位数一样一个一个认。"""
    used = glyph.mask.any(axis=0)
    edges = np.flatnonzero(np.diff(np.concatenate([[False], used, [False]]).astype(int)))
    parts: list[_Glyph] = []
    for left, right in zip(edges[::2], edges[1::2]):
        mask = glyph.mask[:, left:right]
        rows = np.flatnonzero(mask.any(axis=1))
        top, bottom = int(rows[0]), int(rows[-1]) + 1
        parts.append(_Glyph(glyph.x0 + int(left), glyph.y0 + top, glyph.x0 + int(right), glyph.y0 + bottom, mask[top:bottom]))
    return parts


def _circle_digit(glyph: _Glyph, ink: np.ndarray) -> _Glyph | None:
    """圈里的数字。数字常贴着圈，连通块分不开，按几何切：

    圈的直径取字框的高（后面粘着的延音弧、滑音线只会让框变宽），圆心在左边往右半个直径处；
    量出圈的线宽，只留内圆里的墨。GP 画圈时把圈里涂白，弦线不会穿过数字。
    """
    height = glyph.height
    radius = height / 2.0
    cy, cx = glyph.y0 + radius, glyph.x0 + radius
    column = int(round(cx))
    if column >= ink.shape[1]:
        return None
    # 圈顶的线宽：正上方那一列从上往下第一段墨的长度。
    top_run = 0
    for row in range(glyph.y0, glyph.y1):
        if ink[row, column]:
            top_run += 1
        elif top_run:
            break
    if not 1 <= top_run <= 0.25 * height:
        return None
    inner = radius - top_run - 0.3
    y0, y1 = glyph.y0, glyph.y1
    x0, x1 = glyph.x0, min(ink.shape[1], glyph.x0 + height)
    ys, xs = np.mgrid[y0:y1, x0:x1]
    disk = (ys + 0.5 - cy) ** 2 + (xs + 0.5 - cx) ** 2 < inner**2
    interior = ink[y0:y1, x0:x1].astype(bool) & disk
    # 圈的两侧比顶上粗，内圆边上还会剩几小截圈。整块都贴着内圆边的是圈的残段，去掉。
    distance = np.sqrt((ys + 0.5 - cy) ** 2 + (xs + 0.5 - cx) ** 2)
    count, labels, _stats, _centroids = cv2.connectedComponentsWithStats(interior.astype(np.uint8), connectivity=8)
    body = np.zeros_like(interior)
    for index in range(1, count):
        part = labels == index
        if float(distance[part].min()) < inner - 2.5:
            body |= part
    # 连着数字的圈残段只有一个像素宽，数字笔画至少两个像素：2×2 开运算后剩下的是数字，再按它把笔画找回来。
    solid = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if solid.any():
        body &= cv2.dilate(solid, np.ones((3, 3), np.uint8)).astype(bool)
    rows = np.flatnonzero(body.any(axis=1))
    cols = np.flatnonzero(body.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return None
    top, bottom, left, right = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    mask = body[top:bottom, left:right]
    return _Glyph(x0 + left, y0 + top, x0 + right, y0 + bottom, mask)


def _rejoin(
    pieces: list[_Glyph],
    ink: np.ndarray,
    reach: int,
    spacing: float,
    band: np.ndarray,
    max_width: float | None = None,
    whole: float | None = None,
) -> list[_Glyph]:
    """被抹线切成上下两截的字拼回去：左右大半重叠、中间隔着的正好是抹掉的弦线那几行。

    隔着的不是弦线（比如底弦数字和它下面的符干碎块），不拼。比一个字还宽的块（圈）不拼。
    whole：字比弦距大的谱，数字的下沿挨着下一根弦，弦那边就是符干抹剩的碎点：自己有这么高、又正压在弦上的字不再拼。
    """
    line_rows = band[:, 0].astype(bool)
    on = np.flatnonzero(line_rows)
    centres = [float(group.mean()) for group in np.split(on, np.flatnonzero(np.diff(on) > 1) + 1)] if on.size else []
    pieces = sorted(pieces, key=lambda piece: piece.y0)
    merged = True
    while merged:
        merged = False
        for i, upper in enumerate(pieces):
            for j in range(i + 1, len(pieces)):
                lower = pieces[j]
                if max_width is not None and max(upper.width, lower.width) > max_width:
                    continue
                if whole is not None and any(piece.height >= whole and _on_string(piece, centres, spacing) is not None for piece in (upper, lower)):
                    continue
                gap = lower.y0 - upper.y1
                # 外框可以有些重叠：9 的圈和尾巴、圈起来的数字被切开后，两块的外框上下交错。
                if gap < -0.8 * min(upper.height, lower.height) or gap > 2 * reach + 2:
                    continue
                # 中间隔着的行（重叠或紧挨着时看切口附近）得是弦线那几行；
                # 或者只隔一两行：细字体的笔画在抗锯齿处断开（5 的短竖）。
                rows = line_rows[min(lower.y0, upper.y1) - 1 : max(lower.y0, upper.y1) + 1]
                if not rows.any() and not 0 < gap <= max(2, reach):
                    continue
                # 和弦里上下两根弦的字（叠着的 X、两个 10）中间也只隔两三行，但两块各自正压在一根弦上。
                if not rows.any():
                    up, down = _on_string(upper, centres, spacing), _on_string(lower, centres, spacing)
                    if up is not None and down is not None and up != down:
                        continue
                overlap = min(upper.x1, lower.x1) - max(upper.x0, lower.x0)
                if overlap < 0.4 * min(upper.width, lower.width):
                    continue
                pieces[i] = _union(upper, lower, ink)
                pieces.pop(j)
                merged = True
                break
            if merged:
                break
    return pieces


def _on_string(piece: _Glyph, centres: list[float], spacing: float) -> int | None:
    """够一个字高（约 0.6 个线距）、中心压在弦线上（约 0.3 个线距以内）的块，压的是哪根弦。
    别的（字被切下的一截、拍号的碎块）是 None。"""
    if piece.height < 0.6 * spacing:
        return None
    centre = (piece.y0 + piece.y1) / 2.0
    near = [index for index, line in enumerate(centres) if abs(centre - line) <= 0.3 * spacing]
    return near[0] if near else None


def _union(upper: _Glyph, lower: _Glyph, ink: np.ndarray) -> _Glyph:
    x0, y0 = min(upper.x0, lower.x0), min(upper.y0, lower.y0)
    x1, y1 = max(upper.x1, lower.x1), max(upper.y1, lower.y1)
    mask = np.zeros((y1 - y0, x1 - x0), bool)
    mask[upper.y0 - y0 : upper.y1 - y0, upper.x0 - x0 : upper.x1 - x0] |= upper.mask
    mask[lower.y0 - y0 : lower.y1 - y0, lower.x0 - x0 : lower.x1 - x0] |= lower.mask
    # 抹掉的那几行里，上下都连着笔画的列补回来（竖笔、斜笔）。
    gap_top, gap_bottom = upper.y1 - y0, lower.y0 - y0
    if gap_bottom > gap_top:
        above = mask[gap_top - 1] if gap_top > 0 else np.zeros(mask.shape[1], bool)
        below = mask[gap_bottom] if gap_bottom < mask.shape[0] else np.zeros(mask.shape[1], bool)
        grown_above = _widen(above)
        grown_below = _widen(below)
        bridge = ink[upper.y1 : lower.y0, x0:x1].astype(bool) & (grown_above & grown_below)[None, :]
        mask[gap_top:gap_bottom] |= bridge
    return _Glyph(x0, y0, x1, y1, mask)


def _widen(row: np.ndarray) -> np.ndarray:
    """一行布尔值左右各扩一格。"""
    grown = row.copy()
    grown[1:] |= row[:-1]
    grown[:-1] |= row[1:]
    return grown


def classify(canvas: np.ndarray, bank: Bank, narrow: bool | None = None) -> tuple[str | None, float, float]:
    """(字, 最像的相关值, 和第二像的数字的差距)。

    数字之间比差距。字母、括号要比最像的数字明显更像才算：1 和 T、) 本来就长得近。
    narrow 给出字形宽高：窄的数字只能是 1，宽的不会是 1，None 不限（见 _narrow）。
    很多字体里 1 和 7 的相关值只差一点点，靠宽窄一下就分开了。
    """
    scores: dict[str, float] = {}
    for (label, _template), score in zip(bank, corr_all(canvas, bank)):
        if score > scores.get(label, -1.0):
            scores[label] = score
    if narrow is not None:
        for label in list(scores):
            if label.isdigit() and (label == "1") != narrow:
                del scores[label]
    digits = sorted(((label, score) for label, score in scores.items() if label.isdigit()), key=lambda item: -item[1])
    others = sorted(((label, score) for label, score in scores.items() if not label.isdigit()), key=lambda item: -item[1])
    if not digits:
        return None, 0.0, 0.0
    if others and others[0][1] >= digits[0][1] + 0.05:
        return others[0][0], others[0][1], others[0][1] - digits[0][1]
    second = digits[1][1] if len(digits) > 1 else -1.0
    if digits[0][1] - second >= _CLEAR_MARGIN or len(digits) < 2:
        return digits[0][0], digits[0][1], digits[0][1] - second
    return _chamfer_decide(canvas, bank, [label for label, _score in digits[:3]], dict(digits))


# 相关值差距到这么大就直接用；不到就改用倒角距离在前几名里裁决。
_CLEAR_MARGIN = 0.08
# 两类的平均字形相关值到这么高，算同一个数字。
_TWIN = 0.92


def _chamfer_decide(
    canvas: np.ndarray,
    bank: Bank,
    candidates: list[str],
    scores: dict[str, float],
) -> tuple[str | None, float, float]:
    """前几名相关值很接近时，比笔画的倒角距离：两边的笔画各自离对方最近的笔画有多远，取平均。

    相关值对"多出一段笔画"不敏感（平顶的 3 和 8 只差 0.04）；倒角距离对它很敏感。
    返回的差距换算成和相关值差距可比的量，交给上面的门槛判断。
    """
    ink = canvas >= 0.4
    if not ink.any():
        return None, 0.0, 0.0
    distance_to_ink = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 3)
    best: dict[str, float] = {}
    for label, template in bank:
        if label not in candidates:
            continue
        stroke = template >= 0.4
        if not stroke.any():
            continue
        distance_to_stroke = cv2.distanceTransform((~stroke).astype(np.uint8), cv2.DIST_L2, 3)
        value = 0.5 * (float(distance_to_stroke[ink].mean()) + float(distance_to_ink[stroke].mean()))
        best[label] = min(best.get(label, float("inf")), value)
    ranked = sorted(best.items(), key=lambda item: item[1])
    if len(ranked) < 2:
        return None, 0.0, 0.0
    (label, value), (_second, other) = ranked[0], ranked[1]
    # 按相对差距算：领先 20% 换算成 0.04，正好是门槛。和相关值的第一名不一致时要领先更多。
    relative = (other - value) / max(other, 1e-6)
    if label != candidates[0]:
        relative -= 0.15
    return label, scores.get(label, 0.0), relative * 0.2


def adapted_tab_bank(
    measures: list[tuple[np.ndarray, TabStaff, tuple[int, int] | None]],
    bank: Bank | None = None,
) -> Bank:
    """整首曲子一起看：把所有候选字形按形状聚类，给每一类定一个数字，类的平均字形做成这首曲子的专属模板。

    同一首曲子的品位数字字体、字号都一样，同一个数字的字形几乎一模一样。
    通用模板对某个字体分不清（MuseScore 的 9 和 0 只差 0.01），但按"排他"原则就能分开：
    把握大的类先占住自己的数字；把握小的类取第一个没被别的类（形状不同的类）占住的数字。
    字号也是整首一起量：记在各小节的 TabStaff.size 上，后面 read_frets 照它量字块。
    """
    bank = bank or tab_bank()
    canvases: list[np.ndarray] = []
    large = _large_digits(measures)
    for image, staff, bars in measures:
        spacing = staff.spacing
        staff.size = large * spacing
        region, lines, size = _glyph_region(image, staff)
        for glyph in _glyphs(region, lines, spacing, size):
            if bars is not None and any(glyph.x0 - 0.35 * spacing <= bar <= glyph.x1 + 0.35 * spacing for bar in bars):
                continue
            # 窄的是 1、括号，不参与：它们本来就好认。
            if glyph.width < 0.5 * glyph.height:
                continue
            patch = np.where(glyph.mask, region[glyph.y0 : glyph.y1, glyph.x0 : glyph.x1], 0)
            canvases.append(fit_gray(patch))
    clusters = _cluster(canvases)
    labelled: list[tuple[np.ndarray, str, float, float]] = []
    weights: list[tuple[int, dict[str, float]]] = []  # 每类的字形数、各数字的相关值
    for members in clusters:
        if len(members) < 3:
            continue
        centroid = np.mean(np.stack([canvases[index] for index in members]), axis=0).astype(np.float32)
        scores = _digit_scores(centroid, bank)
        label, top, margin = _ranked(scores)
        labelled.append((centroid, label, top, margin))
        weights.append((len(members), scores))
    # 几乎一样的几类连成一组：同一个数字被贪心聚类分成了几类（谱面小、放大以后，同一个数字落在原图像素格上的位置不同，
    # 糊开的样子也不同；字宽差一个像素，整个字错开一列）。一组按各类的相关值按字形数加权合起来定数字，别的类跟着它。
    # 单独定的话把握小的一类可能被认成别的数字（8 认成 6），和它像的类再跟着它，会一路传错。
    group = list(range(len(labelled)))
    def root(index: int) -> int:
        while group[index] != index:
            index = group[index]
        return index
    for i in range(len(labelled)):
        for j in range(i):
            if _shifted_corr(labelled[i][0], labelled[j][0]) >= _TWIN:
                group[root(i)] = root(j)
    members: dict[int, list[int]] = {}
    for index in range(len(labelled)):
        members.setdefault(root(index), []).append(index)
    # 先定把握大的，再定把握小的。
    claimed: list[tuple[str, np.ndarray, bool]] = []  # (数字, 字形, 定得有没有把握)
    own: list[tuple[str, np.ndarray]] = []
    for indices in sorted(members.values(), key=lambda indices: -max(labelled[index][3] for index in indices)):
        best = max(indices, key=lambda index: labelled[index][3])
        total = sum(weights[index][0] for index in indices)
        scores = {
            digit: sum(weights[index][0] * weights[index][1].get(digit, 0.0) for index in indices) / total
            for digit in weights[best][1]
        }
        _label, top, margin = _ranked(scores)
        centroid = labelled[best][0]
        if margin < 0.02:
            # 前两名分不出（粗体的 8 和 6 只差 0.002）：数圈，8 两个，0、4、6、9 一个，在差不多像的几个里挑圈数对的。
            allowed = _HOLES.get(_holes(centroid >= 0.5 * float(centroid.max())), "")
            scores = {digit: score for digit, score in scores.items() if digit in allowed and top - score < _CLEAR_MARGIN} or scores
            _label, top, margin = _ranked(scores)
        chosen = _claim(centroid, top, margin, claimed, scores)
        if chosen is None:
            continue
        sure = chosen == _label and margin >= _CLEAR_MARGIN
        for index in indices:
            # 跟着组里定的数字走，只要本身认得出是个数字。
            if index == best or labelled[index][2] >= MIN_SCORE:
                claimed.append((chosen, labelled[index][0], sure))
                own.append((chosen, labelled[index][0]))
    return tuple(own) + bank


def _shifted_corr(left: np.ndarray, right: np.ndarray) -> float:
    """左右错开一列以内最像的相关值：字宽差一个像素，缩到 12 列宽的画布上整个字就错开一列，直接比只剩 0.6 左右。"""
    best = _glyph_corr(left, right)
    for shift in (-1, 1):
        moved = np.zeros_like(right)
        if shift > 0:
            moved[:, shift:] = right[:, :-shift]
        else:
            moved[:, :shift] = right[:, -shift:]
        best = max(best, _glyph_corr(left, moved))
    return best


def _ranked(scores: dict[str, float]) -> tuple[str, float, float]:
    """(最像的数字, 它的相关值, 比第二像的高多少)。"""
    ranked = sorted(scores.items(), key=lambda item: -item[1])
    return ranked[0][0], ranked[0][1], ranked[0][1] - ranked[1][1] if len(ranked) > 1 else 1.0


def _claim(
    centroid: np.ndarray, top: float, margin: float, claimed: list[tuple[str, np.ndarray, bool]], scores: dict[str, float]
) -> str | None:
    """给一类字形定数字：最像的数字被形状不同的类占了、自己又没有明显把握时，退到下一个。定不了是 None。"""
    for label, score in sorted(scores.items(), key=lambda item: -item[1])[:3]:
        # 退到下一个数字只在它和最像的那个差不多、这一类字形本身又清楚时才行（MuseScore 的 9 和 0 只差 0.01）。不硬给：
        # 压在视频画面上糊了一点的 "8" 自成一小类，8、6 都被别的类占了，会一路退成 0。
        if score < MIN_SCORE or top - score >= _CLEAR_MARGIN:
            break
        if score < top and top < 0.8:
            # 本身就认不太清的一类（背景糊过的几个字形）不往下退。
            break
        # 只有定得有把握的类才占得住：两类都没把握时（同一个数字一类压着弦线、一类干净），谁先定不说明另一类是别的数字。
        taken = any(
            other_label == label and sure and _glyph_corr(centroid, other) < 0.85 for other_label, other, sure in claimed
        )
        if taken and margin < _CLEAR_MARGIN:
            continue
        return label
    return None



def _digit_scores(canvas: np.ndarray, bank: Bank) -> dict[str, float]:
    scores: dict[str, float] = {}
    for (label, _template), score in zip(bank, corr_all(canvas, bank)):
        if label.isdigit() and score > scores.get(label, -1.0):
            scores[label] = score
    return scores


def _cluster(canvases: list[np.ndarray], threshold: float = 0.9) -> list[list[int]]:
    """按形状贪心聚类：和已有某一类的平均字形相关值够高就并进去。

    贪心时平均字形边并边漂，先后次序一变，两种样子的同一个数字（压在弦线上的、夹在两弦间的）会并成一类、
    平均字形糊掉：别的小节换了一帧，同一张图里的字就认不出了。所以贪心聚完再按各类最后的平均字形重新分几轮。
    """
    centroids: list[np.ndarray] = []
    members: list[list[int]] = []
    for index, canvas in enumerate(canvases):
        best, best_score = -1, threshold
        for position, centroid in enumerate(centroids):
            score = _glyph_corr(canvas, centroid)
            if score >= best_score:
                best, best_score = position, score
        if best < 0:
            centroids.append(canvas.copy())
            members.append([index])
            continue
        members[best].append(index)
        count = len(members[best])
        centroids[best] = centroids[best] + (canvas - centroids[best]) / count
    if not canvases:
        return members
    stack = np.stack(canvases).reshape(len(canvases), -1).astype(np.float64)
    for _round in range(5):
        means = np.stack([stack[group].mean(axis=0) for group in members])
        # 和 _glyph_corr 一样的去均值归一化相关，一次算完。
        nearest = np.argmax(_unit_rows(stack) @ _unit_rows(means).T, axis=1)
        regrouped = [group for group in (np.flatnonzero(nearest == position).tolist() for position in range(len(members))) if group]
        if regrouped == members:
            break
        members = regrouped
    return members


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    centred = matrix - matrix.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centred, axis=1, keepdims=True)
    return centred / np.where(norms < 1e-6, 1.0, norms)


def _longest_run(values: np.ndarray) -> int:
    best = current = 0
    for value in values:
        current = current + 1 if value else 0
        best = max(best, current)
    return best

"""把一帧切成完整的小节。只留两侧都有小节线的，切残的边缘小节等它完整出现再收。"""

from __future__ import annotations

import sys
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from video2score.frames import Frame, inverted, score_box
from video2score.staff import Staff, System, chroma, find_systems, level_steps

# 两个进程级设置放在这里：命令行、界面、打包版转谱都要导入这个模块，界面启动时又不导入它（不拖慢启动）。
# 默认 5 毫秒才换一次线程，主线程老在等工作线程（MeasureFinder.scan、run._clean_slots）放开 GIL。
sys.setswitchinterval(0.0005)
# OpenCV 默认开满线程，图小、分下去大半在空转，还和工作线程抢核。它不认环境变量 OPENCV_FOR_THREADS_NUM，只能导入后设。
cv2.setNumThreads(1)

# 小节上下各留几个线距：上面是小节号、高音和演奏记号，下面是 TAB 下方的节奏符干。
PAD_ABOVE = 6.0
# 行首格另截的速度条：从小节图上沿再往上 ABOVE_EXTRA 个线距，截到上沿往下 ABOVE_OVERLAP 个线距
# （速度记号有时印到谱表上方 9 个线距，横跨或高出小节图上沿，这一条里是完整的）。
ABOVE_EXTRA = 4.0
ABOVE_OVERLAP = 2.0
PAD_BELOW = 4.5
# 小节号所在的一块：小节线左边、右边、上面各几个线距。
LABEL_LEFT = 2.5
LABEL_RIGHT = 5.5
LABEL_ABOVE = 3.0
# 下沿停在第一条谱线上方一点。GP 的小节号几乎贴着谱线。
LABEL_BELOW = 0.15
# 行首小节的号：谱号、调号、拍号右端往左、往右各几个线距。
HEAD_LABEL_LEFT = 1.0
HEAD_LABEL_RIGHT = 4.5
# 钉在谱头上方的“#129”在画面左边多宽以内找（线距）。
_PINNED_WIDTH = 11.0
# 整页模式下，一行里细横线占纸宽这么多就算谱线。
_PAGE_COVER = 0.2
# 最后一行常只剩一两小节，谱线占不到上面那么多：只在已认出的最后一行下面用这个门槛再找（见 _short_last_row）。
_SHORT_ROW_COVER = 0.1
# 签名图的线距。要能分出 TAB 上的 3 和 5、符头差半个线距；再细就会被压缩噪点拖累。
_SIGNATURE_SPACING = 8.0
# 翻页前后两截的重叠里，字对不上的比例在这以内才拼（和 same_measure 同一个口径）。
_JOIN_DISTANCE = 0.16


@dataclass
class Measure:
    """一帧里的一个完整小节。坐标都是整帧坐标。"""

    frame: int
    seconds: float
    row: int
    left: int
    right: int
    top: float
    spacing: float
    kind: str
    layout: tuple[tuple[int, float], ...]
    lines: tuple[float, ...]
    darkness: np.ndarray = field(repr=False)
    valid: tuple[int, int] = (0, 0)
    signature: np.ndarray = field(repr=False, default_factory=lambda: np.zeros((1, 1), bool))
    sig_rows: tuple[int, int] = (0, 0)
    head: np.ndarray | None = field(repr=False, default=None)
    label: np.ndarray | None = field(repr=False, default=None)
    label_valid: np.ndarray | None = field(repr=False, default=None)
    # 比较号区的笔画时，哪些像素算数：在画面里（label_valid）、又没被播放位置的色框罩住（_beat_box）。
    head_valid: np.ndarray | None = field(repr=False, default=None)
    # 谱行第一小节才有：谱号、调号、拍号后面那一块。行首小节的号印在这儿，不在小节线上方。
    head_label: np.ndarray | None = field(repr=False, default=None)
    head_label_valid: np.ndarray | None = field(repr=False, default=None)
    # 彩色像素（光标、正在播放时变色的音符）在 darkness 里记成纸；这里存它们按亮度算的深浅（至少 1），别处是 0。
    # 合成时彩色像素不算这一帧看到了，交给别的帧；每帧都是彩色的地方才用这里的值。
    tinted: np.ndarray | None = field(repr=False, default=None)
    # 谱行第一小节才有：它左边那一段（竖排的乐器名、TAB 左边的调弦字母）。
    # 和 darkness 同样的行，宽 PREFIX_WIDTH（或 PREFIX_WIDTH_CUT）个线距，右端贴着 darkness 的左端。别的小节是 None。
    prefix: np.ndarray | None = field(repr=False, default=None)
    # 谱行第一小节才有：横跨小节图上沿的一条（见 ABOVE_EXTRA），印得高的速度记号在这里是完整的。宽和 darkness 一样。
    above: np.ndarray | None = field(repr=False, default=None)
    # 右边界是谱面框的右沿、不是小节线：这一格被截断了。
    cut: bool = False
    # 整行被画面下沿截断，只露出上面的五线谱（_cut_row）：只给追踪当参照，自己不出小节。cut 也是 True。
    clipped: bool = False
    # 谱带视图里正在弹的那一格（_mark_playing）。
    playing: bool = False
    # 追踪时读出的小节号和把握（track.Tracker 填写；读不出为 None）。
    number: int | None = None
    number_score: float = 0.0

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def origin(self) -> tuple[int, int]:
        """darkness 左上角在整帧里的位置。"""
        return self.left - _MARGIN, int(round(self.top - PAD_ABOVE * self.spacing))


# 小节线左右各多留几列，拼版时两边的线才不会被切掉。
_MARGIN = 3
# 谱行开头左边截多宽（线距）：乐器名、调弦字母在这里面。
PREFIX_WIDTH = 10.0
# 谱线一直通到画面左边（谱号被裁在画面外，左边只剩调号、拍号）时截这么宽：七个升号加两位数的拍号。
PREFIX_WIDTH_CUT = 16.0


@dataclass
class FrameMeasures:
    """一帧里找到的谱行和完整小节。rows 是每行最上面那条线的 y。"""

    frame: Frame
    box: tuple[int, int, int, int]
    rows: list[float]
    spacing: float
    measures: list[Measure]
    # 钉在谱头上方的“#29”（ocr.read_pinned）：画面最左边露着的那一小节的号。没有是 None。
    pinned: int | None = None
    # 第一整格紧接着淡谱头的右沿（_dim_header），左边没有露着半截的：钉的就是它的号，不是它前面那格的。
    pinned_whole: bool = False
    # 左边盖着一块固定的谱头（_panel_edge）。
    panel: bool = False
    # 盖着固定谱头、没有别的行时，罩住正在弹的那个音的色框（_beat_box）左边在哪一列。没有是 None。
    beat: float | None = None
    # 只有一行谱时，竖着贯穿谱线的细彩线在哪几列（_tinted_lines）：播放光标，也可能有彩色的谱头线。
    tinted_lines: tuple[float, ...] = ()
    # 整页视图里检出或残留但没收进小节的完整谱行数（只用于整首提醒，不改识别结果）。
    uncollected_rows: int = 0


def frame_measures(
    frame: Frame,
    ratios: tuple[float | None, float | None, float | None, float | None] = (None, None, None, None),
    scale: float = 1.0,
    page: bool = False,
    open_end: bool = False,
) -> FrameMeasures | None:
    """scale > 1：谱面太小，找到谱面框以后把框里放大这么多倍再找（见 survey）。之后的坐标都是放大后的整帧坐标。
    page：整页视图，谱面框框整张白纸。open_end 见 staff.find_systems。"""
    box = score_box(frame.rgb, ratios, page)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    crop = np.ascontiguousarray(frame.rgb[y0:y1, x0:x1])
    if scale != 1.0:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        x0, y0 = int(round(x0 * scale)), int(round(y0 * scale))
        x1, y1 = x0 + crop.shape[1], y0 + crop.shape[0]
        box = (x0, y0, x1, y1)
    # 整页视图的谱面框是整张纸：最后一行常常没排满（只剩几个小节），谱线只占纸宽的三四成。
    # 灰度、色差下面找谱行、算深浅、找谱带边都要用，这块裁图只算一次。
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    color = chroma(crop)
    systems = find_systems(crop, _PAGE_COVER if page else 0.40, gray, color, open_end)
    if page and len(systems) > 1:
        # 整页视图每一行谱的结构都一样（比如五线谱 + TAB）。最上、最下那行线数比别的行少，是被画面边沿切掉了一截
        # （只露出五线谱或只露出 TAB，符干还会被当成小节线），这一帧不收，等它整行出现。
        # 切掉一截的 TAB 和窗口边框线凑成一组时，这一行会拆成两截：从两头往里去，直到完整的一行。
        lines = [sum(staff.count for staff in system.staves) for system in systems]
        whole = [index for index, count in enumerate(lines) if count == max(lines)]
        systems = systems[whole[0] : whole[-1] + 1]
    elif len(systems) > 1:
        systems[-1] = _cut_row(systems, gray.shape[0])
    if not systems:
        return None
    if page:
        systems += _short_last_row(crop, gray, color, systems[-1])
    darkness, tinted = darkness_map(crop, with_tinted=True, gray=gray, color=color, veiled=max(system.spacing for system in systems))
    measures: list[Measure] = []
    dim = _dim_header(darkness, tinted, systems[0]) if len(systems) == 1 else None
    if dim is not None:
        # 淡谱头还原成正常的深浅，当成固定的谱头：它盖着的半格不收，谱线的左端补成谱头的左边界。
        start, edge, gain = dim
        darkness[:, :edge] = np.minimum(255.0, darkness[:, :edge] * gain).astype(np.uint8)
        systems[0] = replace(systems[0], bars=(start, *systems[0].bars))
        panels = [edge]
    else:
        panels = [_panel_edge(gray, system) for system in systems]
    for row, system in enumerate(systems):
        upper = (systems[row - 1].bottom + system.top) / 2.0 if row > 0 else 0.0
        lower = (system.bottom + systems[row + 1].top) / 2.0 if row + 1 < len(systems) else float(y1 - y0)
        upper, lower = _band_edges(gray, system, upper, lower)
        measures.extend(
            _system_measures(frame, system, box, upper + y0, lower + y0, darkness, row, tinted, scale, panels[row], dim is not None)
        )
    spacing = float(np.median([system.spacing for system in systems]))
    pinned = beat = None
    pinned_whole = dim is not None and bool(measures) and measures[0].left - box[0] <= dim[1] + 0.3 * spacing
    if len(systems) == 1 and panels[0] is not None and (veil := _beat_box(tinted, systems[0])) is not None:
        beat = float(np.flatnonzero(veil)[0] + box[0])
    if len(systems) == 1:
        from video2score.ocr import read_pinned

        top = systems[0].top
        rows = slice(max(0, int(top - 6.5 * spacing)), max(0, int(top - 2.4 * spacing)))
        if rows.stop - rows.start >= 2 * spacing:
            pinned = read_pinned(darkness[rows, : int(round(_PINNED_WIDTH * spacing))], spacing)
    uncollected_rows = _uncollected_page_rows(crop, gray, color, systems, measures) if page else 0
    if not page:
        _mark_playing(crop, box, measures)
    return FrameMeasures(
        frame=frame,
        box=box,
        rows=[system.top + y0 for system in systems],
        spacing=spacing,
        measures=measures,
        pinned=pinned,
        pinned_whole=pinned_whole,
        panel=any(edge is not None for edge in panels),
        beat=beat,
        tinted_lines=tuple(x + box[0] for x in _tinted_lines(tinted, systems[0])) if len(systems) == 1 else (),
        uncollected_rows=uncollected_rows,
    )


def _cut_row(systems: list[System], height: int) -> System:
    """谱带里最后一行只露出上半截（五线谱，或者连五线谱都缺了最下一条线，TAB 在画面外）时，按上面完整的一行补齐谱线，标成 clipped。
    单独收的话，它是一排没有 TAB 的小节；整行出现以后又收一遍。补齐了，追踪才知道翻过去的是哪一行。"""
    last = systems[-1]
    whole = max(systems[:-1], key=lambda system: sum(staff.count for staff in system.staves))
    first, model = last.staves[0], whole.staves[0]
    if (
        whole.kind != "staff+tab"
        or sum(staff.count for staff in last.staves) >= sum(staff.count for staff in whole.staves)
        or last.top + whole.bottom - whole.top < height
        or abs(first.spacing - model.spacing) > 0.1 * model.spacing
    ):
        return last
    down = first.top - model.top
    staves = tuple(replace(staff, lines=tuple(y + down for y in staff.lines)) for staff in whole.staves)
    return replace(last, staves=staves, edge=None, clipped=True)


def _mark_playing(rgb: np.ndarray, box: tuple[int, int, int, int], measures: list[Measure]) -> None:
    """整小节罩着一层淡色、标出正在弹的是哪一格：底色和别的格都不一样的那一格，记到 Measure.playing。"""
    if len(measures) < 3:
        return
    paper = []
    for measure in measures:
        # 只看五线谱那几行：半截的谱行只露出这些。
        top, bottom = int(measure.top) - box[1], int(measure.top + 3 * measure.spacing) - box[1]
        paper.append(np.median(rgb[top:bottom, measure.left - box[0] : measure.right - box[0] : 6].reshape(-1, 3), axis=0))
    apart = np.abs(np.stack(paper) - np.median(np.stack(paper), axis=0)).max(axis=1)
    index = int(np.argmax(apart))
    others = np.delete(apart, index)
    measures[index].playing = bool(apart[index] >= 12 and others.max() <= 6)


class MeasureFinder:
    """逐帧找小节，并记住谱面是白底黑字还是黑底白字。

    先按上一次成功的方向找；找不到再反过来试一次。只有转场、片头的帧会两边都试。
    """

    def __init__(
        self,
        ratios: tuple[float | None, float | None, float | None, float | None] = (None, None, None, None),
        scale: float = 1.0,
        page: bool = False,
    ) -> None:
        self.ratios = ratios
        self.scale = scale
        self.page = page
        self._order = [False, True]
        self.found = {False: 0, True: 0}

    def __call__(self, frame: Frame, open_end: bool = False, first: tuple[bool, FrameMeasures | None] | None = None) -> FrameMeasures | None:
        """first：(方向, 结果)，这一帧已按某个方向算好的（scan 在线程里先算的）；方向和这次先试的一样就不再算。"""
        for invert in self._order:
            if first is not None and first[0] == invert:
                found = first[1]
            else:
                found = frame_measures(inverted(frame) if invert else frame, self.ratios, self.scale, self.page, open_end)
            if found is not None and found.measures:
                if invert != self._order[0]:
                    self._order.reverse()
                self.found[invert] += 1
                return found
        return None

    def scan(self, frames: Iterable[Frame], ahead: int = 4, workers: int = 2) -> Iterator[tuple[Frame, FrameMeasures | None]]:
        """逐帧 (帧, self(帧))，但后面几帧先在线程里按现在先试的方向算好（cv2、numpy 多半放开 GIL，两个线程约快一半）。
        取用时再走 __call__：先试的方向变了或没找到，照旧当场再算，所以结果和逐帧调用一样。"""
        with ThreadPoolExecutor(workers) as pool:
            queue: deque[tuple[Frame, bool, Future]] = deque()
            source = iter(frames)
            try:
                while True:
                    while len(queue) < ahead and (frame := next(source, None)) is not None:
                        invert = self._order[0]
                        image = inverted(frame) if invert else frame
                        queue.append((frame, invert, pool.submit(frame_measures, image, self.ratios, self.scale, self.page)))
                    if not queue:
                        return
                    frame, invert, future = queue.popleft()
                    yield frame, self(frame, first=(invert, future.result()))
            finally:
                for _, _, future in queue:
                    future.cancel()

    @property
    def polarity(self) -> str:
        return "dark" if self.found[True] > self.found[False] else "light"


def join_turn(before: FrameMeasures, after: FrameMeasures, finder: MeasureFinder) -> Measure | None:
    """整屏翻页时被画面右边截断的那一小节，拼回整格。

    翻页前它只露出左半（有左线和号），翻页后只露出右半（左线在画面外），两截都不算完整小节。
    有的视频翻页后从截断处或更早接着显示，两截有一段重叠：在重叠里找出两页差多少，把两帧左右接成一张宽图，
    照常切小节，跨过接缝的那一格就是它。找不到重叠（翻页后真的少了一截）就不拼。
    """
    if finder.page or any(value is not None for value in finder.ratios):
        # shortcut: 整页视图、手动框谱面时不拼（框和坐标要另算），遇到这样翻页的视频再补。
        return None
    if len(before.rows) != 1 or len(after.rows) != 1 or not before.measures or not after.measures:
        return None
    if abs(after.spacing - before.spacing) > 0.06 * before.spacing or abs(after.rows[0] - before.rows[0]) > 0.3 * before.spacing:
        return None
    # 小节坐标是放大后的，画面没放大：都换回画面上的像素来比、来接，接好的图再照样放大切小节。
    scale = finder.scale
    spacing = before.spacing / scale
    lines = [(before.measures[0].top + line) / scale for line in before.measures[0].lines]
    last = int(round(max(measure.right for measure in before.measures) / scale))
    first = int(round(min(measure.left for measure in after.measures) / scale))
    end = int(round(before.box[2] / scale))
    start = _faded_until(after.frame.rgb, lines, spacing, int(round(after.box[0] / scale)), first)
    need = int(round(2.0 * spacing))
    if first - start < need:
        # 淡谱头的行首竖线被当成了小节线，谱头和它没盖住的半格一起成了“一小节”：这一格的右线才是截断那一格的右线。
        # 谱头从行首竖线往右至少盖住一个谱号；只多盖出几个像素的，那条“线”是谱头右边的明暗分界（画面正在淡出），不拼。
        remnant = int(round(min(measure.right for measure in after.measures) / scale))
        faded = _faded_until(after.frame.rgb, lines, spacing, int(round(after.box[0] / scale)), remnant)
        if faded - first >= need:
            first, start = remnant, faded
    if end - last < need or first - start < need:
        return None
    # 只比谱线那几行：上面的小节号、下面的符干在两页里露出的多少不一样。
    y0 = max(0, int(round(lines[0] - 0.5 * spacing)))
    y1 = int(round(lines[-1] + 0.5 * spacing))
    a, b = _glyph_mask(before.frame.rgb[y0:y1], spacing), _glyph_mask(after.frame.rgb[y0:y1], spacing)
    best: tuple[float, int] | None = None
    # 翻页后的左沿落在截断那一格里（last 到 end 之间），那一格的右线在翻页前的画面外。
    # 从重叠最长的试起，取第一个对得上的（挨着的几个像素都对得上时取最准的）：
    # 一拍一个同样的和弦时，错开一拍也对得上，翻页后多半从那一格开头附近接着显示。
    for shift in range(last - start + 1, end - start - need + 1):
        if first + shift <= end:
            continue
        left = start + shift
        pa, pb = a[:, left:end], b[:, left - shift : end - shift]
        if pa.sum() + pb.sum() < 0.5 * spacing * spacing:  # 重叠里至少有一两个字
            continue
        distance = signature_distance(pa, pb)
        if best is not None and distance >= best[0]:
            break
        if distance <= _JOIN_DISTANCE:
            best = (distance, shift)
    if best is None:
        return None
    shift = best[1]
    seam = (start + shift + end) // 2
    rgb = np.concatenate([before.frame.rgb[:, :seam], after.frame.rgb[:, seam - shift :]], axis=1)
    found = frame_measures(Frame(before.frame.index, before.frame.seconds, rgb), scale=scale)
    tolerance = max(3.0, 0.3 * spacing)
    for measure in found.measures if found is not None else []:
        if abs(measure.left / scale - last) <= tolerance and abs(measure.right / scale - (first + shift)) <= tolerance:
            return measure
    return None


def _faded_until(rgb: np.ndarray, lines: list[float], spacing: float, left: int, first: int) -> int:
    """有的软件翻页后把谱头淡淡地钉在画面左边，盖住滚到它底下的谱：谱线从 left 起一路是淡的，过了谱头才变回正常的深浅。
    返回谱头盖到哪一列；左边没有淡掉的一截返回 left。first 是第一根小节线，它右边的谱线拿来当正常的深浅。"""
    y0 = max(0, int(lines[0] - spacing))
    ink = darkness_map(rgb[y0 : int(lines[-1] + spacing) + 1])
    rows = [int(round(line)) - y0 for line in lines]
    profile = np.median([ink[max(0, row - 1) : row + 2].max(axis=0) for row in rows], axis=0).astype(np.uint8)
    # 谱线被谱号、音符压着的几列忽深忽浅，半个线距里取中位数。
    profile = cv2.medianBlur(profile[None, :], 2 * max(1, int(round(0.25 * spacing))) + 1)[0]
    faint = np.flatnonzero(profile[left:first] < 0.7 * np.median(profile[first:]))
    if not faint.size or len(faint) < 0.7 * (faint[-1] + 1):
        return left
    return left + int(faint[-1]) + 1


def _glyph_mask(rgb: np.ndarray, spacing: float) -> np.ndarray:
    """谱带上的字（布尔图），去掉比一个线距长的横线：谱线处处一样，比位移时只会帮倒忙；
    背景插画让谱线时深时浅，不能按整行去。"""
    ink = (darkness_map(rgb) > 128).astype(np.uint8)
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, int(round(spacing))), np.uint8))
    return (ink > 0) & (lines == 0)


def _short_last_row(crop: np.ndarray, gray: np.ndarray, color: np.ndarray, last: System) -> list[System]:
    """整页视图里 last 下面那行没排满的谱（全曲结尾只剩一两小节）。和 last 结构、线距、左边都一样才算。
    不能整张图放低门槛：满行上下的符杠也会凑成线，把真的谱行挤掉。"""
    top = int(last.bottom + last.spacing)
    if gray.shape[0] - top < last.bottom - last.top:
        return []
    found = find_systems(crop[top:], _SHORT_ROW_COVER, gray[top:], color[top:])
    return [
        replace(system, staves=tuple(replace(staff, lines=tuple(y + top for y in staff.lines)) for staff in system.staves))
        for system in found
        if len(system.bars) >= 2
        and abs(system.left - last.left) <= last.spacing
        and [staff.count for staff in system.staves] == [staff.count for staff in last.staves]
        and all(abs(a.spacing - b.spacing) <= 0.1 * b.spacing for a, b in zip(system.staves, last.staves))
    ]


def _uncollected_page_rows(
    crop: np.ndarray,
    gray: np.ndarray,
    color: np.ndarray,
    systems: list[System],
    measures: list[Measure],
) -> int:
    """整页视图里已收的谱行之外，页面内是否还有完整的五线谱+TAB 谱行没被收进来（只提醒，不改结果）。"""
    ref = next((system for system in systems if len(system.staves) >= 2), None)
    if ref is None:
        return 0
    ref_counts = [staff.count for staff in ref.staves]
    ref_height = ref.bottom - ref.top
    margin = ref.spacing
    height = gray.shape[0]
    collected_rows = {measure.row for measure in measures}

    def matches_ref(system: System, y_offset: float = 0.0) -> bool:
        top = system.top + y_offset
        bottom = system.bottom + y_offset
        return (
            len(system.staves) >= 2
            and top >= margin
            and bottom <= height - margin
            and abs(system.left - ref.left) <= ref.spacing
            and [staff.count for staff in system.staves] == ref_counts
            and all(abs(a.spacing - b.spacing) <= 0.1 * b.spacing for a, b in zip(system.staves, ref.staves))
        )

    missed = sum(1 for row, system in enumerate(systems) if row not in collected_rows and matches_ref(system))
    # 只检查已收谱行之外高度够放下一整行的空白带，避免对整页重复扫谱线。
    covered = sorted((system.top - margin, system.bottom + margin) for row, system in enumerate(systems) if row in collected_rows)
    if not covered:
        return missed
    gaps: list[tuple[int, int]] = []
    cursor = 0
    for top, bottom in covered:
        hi = max(0, int(top))
        if hi - cursor >= ref_height:
            gaps.append((cursor, hi))
        cursor = max(cursor, min(height, int(bottom)))
    if height - cursor >= ref_height:
        gaps.append((cursor, height))
    for y0, y1 in gaps:
        for cand in find_systems(crop[y0:y1], _SHORT_ROW_COVER, gray[y0:y1], color[y0:y1]):
            if matches_ref(cand, y0):
                missed += 1
    return missed


def _band_edges(gray: np.ndarray, system: System, upper: float, lower: float) -> tuple[float, float]:
    """谱带的上下沿：谱线外侧第一条横贯画面的明暗分界。小节图不越过它。

    谱带是贴在画面上的一条浅色半透明底，外面是插画。越过边沿收进来的插画，
    每次都在同一位置（谱带按固定格子跳），投票也去不掉，只能在这里挡住。
    """
    spacing = system.spacing
    left, right = max(0, system.left), min(gray.shape[1], system.right)
    if right - left < 64:
        return upper, lower
    # 只算上下限之间那几行（整帧算一遍差分很慢，每帧每行谱都要算）。edge[i] 是第 r0+i 行到下一行的变化。
    r0 = max(0, int(upper) - 1)
    r1 = min(gray.shape[0], int(lower) + 2)
    edge = level_steps(gray[r0:r1, left:right], max(4, int(round(0.3 * spacing))))
    rows = gray.shape[0] - 1
    start = int(round(system.top - 1.2 * spacing)) - 1
    stop = max(int(upper), 0)
    for y in range(start, stop, -1):
        if 0 <= y < rows and 0 <= y - r0 < len(edge) and edge[y - r0]:
            upper = float(y + 1)
            break
    start = int(round(system.bottom + 1.2 * spacing))
    stop = min(int(lower), rows)
    for y in range(max(start, 0), stop):
        if 0 <= y - r0 < len(edge) and edge[y - r0]:
            lower = float(y)
            break
    return upper, lower


def _panel_edge(gray: np.ndarray, system: System) -> int | None:
    """横向滚动的打谱软件把谱头（乐器名、谱号、调号、拍号）钉在画面左边，盖住滚过去的谱，右沿有一道阴影：
    从谱线上方到下方，七成以上的行（露出半截的音会盖住几行）都在同一列突然变暗，再往右一点点亮回纸色。返回这一列（谱面框里的 x），没有返回 None。
    小节线、符干、光标右边两三个像素就回到纸色，不是。"""
    spacing = system.spacing
    lines = np.concatenate([np.asarray(staff.lines, float) for staff in system.staves])
    rows = np.arange(max(0, int(system.top - spacing)), min(gray.shape[0], int(system.bottom + 0.5 * spacing)))
    rows = rows[np.abs(rows[:, None] - lines[None, :]).min(axis=1) > 2]
    start, width = max(0, int(system.left + 4 * spacing)), int(round(1.5 * spacing))
    stop = min(int(system.left + 30 * spacing), gray.shape[1] - width - 2)
    if not rows.size or stop <= start:
        return None
    band = gray[rows, start : stop + width + 2].astype(np.int16)
    drop = band[:, :-2] - band[:, 2:]
    near = max(4, int(round(0.2 * spacing)))
    for x in np.flatnonzero(((drop >= 30) & (drop <= 140)).mean(axis=0) >= 0.7):
        profile = np.median(band[:, x : x + 2 + width], axis=0)
        # 左边一刀切：再往左几列还是纸色。两边都慢慢变暗的是画面自带的暗纹；左边更黑的是小节线，右边挨着的是光标。
        if x < 4 or abs(np.median(band[:, x - 4]) - profile[0]) > 6:
            continue
        if len(profile) == 2 + width and profile[2 + near] < profile[0] - 20 and profile[-1] >= profile[0] - 10 and (np.diff(profile[3:]) >= -4).all():
            return start + int(x)
    return None


def _dim_header(darkness: np.ndarray, tinted: np.ndarray, system: System) -> tuple[int, int, float] | None:
    """横向翻页的打谱软件把谱头（谱号、调号、拍号）淡淡地钉在画面左边：从谱线左端到谱头右沿，谱线、符号都只有正常的一半深，
    过了右沿一下子变回正常。返回 (谱线左端, 谱头右沿, 右边比左边深几倍)，没有返回 None。
    只认第一根小节线左边、里面有谱号的；慢慢变淡的（画面两边渐隐）、弹过的部分整段变淡的都不是。
    印成彩色的谱头也不是：彩色像素在 darkness 里记成纸，乘几倍都还原不了。"""
    from video2score.header import _clef_end

    spacing, staff = system.spacing, system.staves[0]
    if staff.count != 5 or not system.bars or system.bars[0] < 5 * spacing:
        return None
    lines = [int(round(line)) for item in system.staves for line in item.lines]
    profile = np.median([darkness[max(0, row - 1) : row + 2].max(axis=0) for row in lines], axis=0)
    normal = float(np.median(profile[system.bars[0] :]))
    drawn = np.flatnonzero(profile[: system.bars[0]] >= 0.25 * normal)
    if normal < 40 or not drawn.size:
        return None
    start = int(drawn[0])
    # 谱线被谱号、拍号、音符压着的几列忽深忽浅：半个线距里取中位数，再找最后一处淡的。
    smooth = cv2.medianBlur(profile[None, :].astype(np.uint8), 2 * max(1, int(round(0.25 * spacing))) + 1)[0]
    faint = start + np.flatnonzero(smooth[start : system.bars[0]] < 0.7 * normal)
    if not faint.size or len(faint) < 0.7 * (faint[-1] + 1 - start):
        return None
    edge = int(faint[-1]) + 1
    near = profile[edge + 2 : edge + 2 + int(round(0.5 * spacing))]
    if not 5 * spacing <= edge - start <= 30 * spacing or not near.size or float(np.median(near)) < 0.85 * normal:
        return None
    header = slice(int(system.top), int(system.bottom) + 1), slice(start, edge)
    coloured, plain = int((tinted[header] > 0).sum()), int((darkness[header] > 40).sum())
    if coloured > 0.2 * (coloured + plain):
        return None
    shade = float(np.median(profile[faint]))
    if shade < 0.25 * normal:
        return None  # 那一段大半没有谱线，不是淡
    gain = normal / shade
    whole = np.minimum(255.0, darkness[:, :edge] * gain).astype(np.uint8)
    if _clef_end(255 - whole, list(staff.lines), staff.spacing, start, edge) is None:
        return None
    return start, edge, gain


def _rest_left(darkness: np.ndarray, system: System, panel: int, right: int) -> int | None:
    """钉住的谱头右沿 panel 和第一根小节线 right 之间，正好露着一整格的整小节休止：返回这一格的左边界，不是返回 None。
    整小节休止画在小节正中，按它到右小节线的距离翻到左边就是左边界；没伸到谱头底下、那里又没有小节线，就是全曲第 1 小节：
    它的谱头正好是钉住的那块，左边本来没有小节线。有音的第 1 小节看不出左边有没有被盖住，不认。
    有的软件在 TAB 上也画一个同样的休止：上下对齐、一样大的不算别的墨。"""
    staff, spacing = system.staves[0], system.spacing
    x0 = panel + int(round(0.5 * spacing))
    if staff.count != 5 or right - x0 < 2 * spacing:
        return None
    top = max(0, int(system.top - spacing))
    ink = (darkness[top : int(system.bottom + spacing) + 1, x0 : right - int(round(0.3 * spacing))] >= 128).astype(np.uint8)
    ink = cv2.subtract(ink, cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, int(round(2 * spacing))), np.uint8)))
    ys, xs = np.nonzero(ink)
    lower = ys + top > staff.bottom + spacing
    if lower.any() and not lower.all():
        echo = xs[lower].min(), xs[lower].max(), np.ptp(ys[lower])
        ys, xs = ys[~lower], xs[~lower]
        if np.abs(np.subtract(echo, (xs.min(), xs.max(), np.ptp(ys)))).max() > max(2.0, 0.2 * spacing):
            return None
    if not ys.size:
        return None
    width, height = int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1
    hangs = staff.lines[1] - 0.2 * spacing <= top + ys.min() and top + ys.max() < staff.lines[1] + 0.75 * spacing
    if not (hangs and 0.8 * spacing <= width <= 1.7 * spacing and height >= 0.25 * spacing and len(ys) >= 0.7 * width * height):
        return None
    left = 2 * (x0 + int(xs.min()) + width // 2) - right
    return left if left >= panel - 0.2 * spacing else None


def _meter_left(darkness: np.ndarray, system: System, panel: int, right: int) -> int | None:
    """淡谱头的右沿 panel 紧跟着一个拍号：拍号只印在小节开头，这一格从头露着，只有左边那道线压在谱头底下。
    返回它的左边界（谱头右沿），不是返回 None。"""
    from video2score.tabrhythm import time_signature

    staff = system.staves[0]
    meter, span = time_signature((darkness >= 110).astype(np.uint8), staff, (panel, right), reach=3.0, tall=1.0)
    return panel if meter is not None and span[0] - panel <= 1.2 * staff.spacing else None


def _system_measures(
    frame: Frame,
    system: System,
    box: tuple[int, int, int, int],
    upper: float,
    lower: float,
    darkness: np.ndarray,
    row: int,
    tinted: np.ndarray | None = None,
    scale: float = 1.0,
    panel: int | None = None,
    dim: bool = False,
) -> list[Measure]:
    """darkness 只覆盖谱面框 box，坐标要减去框的左上角。panel 见 _panel_edge，dim 是 _dim_header 认出来的。"""
    dx, dy, box_right, box_bottom = box
    spacing = system.spacing
    min_width = max(48, int(round(spacing * 4.0)))
    top = system.top + dy
    lines = tuple(line + dy for staff in system.staves for line in staff.lines)
    height = int(round((PAD_ABOVE + PAD_BELOW) * spacing + (system.bottom - system.top)))
    found: list[Measure] = []
    # 谱行开头只有谱号、调号、拍号的那一段（后面紧跟反复线）不算小节，并进第一小节左边的前缀图。
    head_left: int | None = None
    header_left: int | None = None  # 只有谱头的那一段的左边：有的谱把行首的号印在这儿，不在反复线上方
    bars = _clef_edge(system, darkness) + list(system.bars)
    _erase_outline(darkness, system, bars)
    label_plain = _washed_label(darkness, tinted, system)
    label_ink = _label_ink(label_plain, tinted, system)
    labels: list = []
    for left, right in zip(bars, bars[1:]):
        if panel is not None and left < panel:
            # 固定的谱头和它右边露出来的半格：只当谱头，并进第一小节左边的前缀图。
            head_left = left if head_left is None else head_left
            whole_left = _rest_left(darkness, system, panel, right)
            if whole_left is None and dim:
                whole_left = _meter_left(darkness, system, panel, right)
            if whole_left is None:
                continue
            left = whole_left
        if right - left < min_width:
            continue
        measure = Measure(
            frame=frame.index,
            seconds=frame.seconds,
            row=row,
            left=left + dx,
            right=right + dx,
            top=top,
            spacing=spacing,
            kind=system.kind,
            layout=system.layout,
            lines=tuple(line - top for line in lines),
            darkness=np.zeros((1, 1), np.uint8),
            cut=right == system.edge or system.clipped,
            clipped=system.clipped,
        )
        ox, oy = measure.origin
        width = measure.width + 2 * _MARGIN + 1
        patch = np.zeros((height, width), np.uint8)
        # 超出画面或伸进相邻谱行的部分不收，记在 valid 里，合成时不参与投票。
        lo = max(oy, int(np.ceil(upper)), dy)
        hi = min(oy + height, int(np.floor(lower)), box_bottom)
        cx0 = max(ox, dx)
        cx1 = min(ox + width, box_right)
        # 贴着画面右边截断的一格（staff.find_systems 的 open_end）右边留不出边距，照收。
        at_edge = right == system.edge and right + 4 >= box_right - dx
        if hi - lo < spacing * 3 or (cx1 - cx0 < width - 2 and not at_edge):
            continue
        patch[lo - oy : hi - oy, cx0 - ox : cx1 - ox] = darkness[lo - dy : hi - dy, cx0 - dx : cx1 - dx]
        measure.darkness = patch
        if not found:
            # 谱行第一小节（开头那段谱线太短、不算小节时，是第二段）左边：乐器名、调弦字母（和只有谱头的那一段）。
            reach = PREFIX_WIDTH if head_left is not None or _lines_start_at(darkness, measure, box) else PREFIX_WIDTH_CUT
            measure.prefix = _prefix_patch(darkness, box, (ox, oy), (lo, hi), height, spacing, head_left, reach)
            measure.above = _above_patch(darkness, box, (ox, oy), upper, (cx0, cx1), width, spacing, frame.rgb if scale == 1.0 else None)
        colored = None if tinted is None else tinted[lo - dy : hi - dy, cx0 - dx : cx1 - dx]
        # 一点彩色都没有就不存（合成时 None 和全 0 一样）：多数小节省下一块和 darkness 一样大的图，追踪时攒的观测里全是它。
        if colored is not None and colored.any():
            measure.tinted = np.zeros((height, width), np.uint8)
            measure.tinted[lo - oy : hi - oy, cx0 - ox : cx1 - ox] = colored
        measure.valid = (lo - oy, hi - oy)
        measure.signature, measure.sig_rows = _signature(patch, measure)
        labels.append((measure, "label", _label_patch(label_plain, measure, box), _label_patch(label_ink, measure, box)))
        if not found and head_left is None and _lines_start_at(darkness, measure, box):
            end = _header_end(patch, measure)
            # 只有 TAB 的谱行开头是“TAB”字样加拍号，后面的空小节也像只有谱头：要有五线谱才认。
            if end is not None and measure.layout and measure.layout[0][2] == "staff" and _header_only(patch, measure, end):
                head_left = header_left = left
                continue
            if end is not None:
                # 右边不能伸到下一小节的号上。
                right_edge = min(end + HEAD_LABEL_RIGHT * spacing, measure.right - 1.0 * spacing)
                span = (int(round(end - HEAD_LABEL_LEFT * spacing)), int(round(right_edge)))
                if span[1] - span[0] >= 2.0 * spacing:
                    labels.append((measure, "head_label", _label_patch(label_plain, measure, box, span), _label_patch(label_ink, measure, box, span)))
        if not found and header_left is not None:
            span = (int(round(header_left + dx - HEAD_LABEL_LEFT * spacing)), int(round(header_left + dx + HEAD_LABEL_RIGHT * spacing)))
            labels.append((measure, "head_label", _label_patch(label_plain, measure, box, span), _label_patch(label_ink, measure, box, span)))
        found.append(measure)
    _pick_labels(labels)
    veil = _beat_box(tinted, system)
    for measure in found:
        measure.head = _head(measure)
        measure.head_valid = measure.label_valid
        if veil is not None and measure.label_valid is not None:
            left = int(round(measure.left - LABEL_LEFT * spacing)) - dx
            columns = np.clip(np.arange(left, left + measure.label_valid.shape[1]), 0, len(veil) - 1)
            measure.head_valid = measure.label_valid & ~veil[columns]
    return found


def _erase_outline(darkness: np.ndarray, system: System, bars: list) -> None:
    """就地去掉框住正在弹的那一小节的描边框。
    框走到哪一格，哪一格就多出两横两竖：音少的小节变得不像它自己，框边穿过小节号，号也读不出。
    框的两条竖边紧挨着两边的小节线，上下都伸出谱线，顶上或底下有横边把它们连起来。"""
    spacing, reach = system.spacing, int(round(1.5 * system.spacing))
    above = slice(int(round(system.top - 0.7 * spacing)), int(round(system.top - 0.2 * spacing)))
    below = slice(int(round(system.bottom + 0.2 * spacing)), int(round(system.bottom + 0.7 * spacing)))
    if above.start < 0 or below.stop > darkness.shape[0]:
        return
    out = (darkness[above] >= 100).all(axis=0) & (darkness[below] >= 100).all(axis=0)
    out[out] = (darkness[above.start : below.stop, out] >= 100).mean(axis=0) >= 0.9
    columns = np.flatnonzero(out)
    for left, right in zip(bars, bars[1:]):
        starts = columns[(columns > left - reach // 2) & (columns < left + reach)]
        stops = columns[(columns > right - reach) & (columns < right + reach // 2)]
        if right - left < 4 * reach or not starts.size or not stops.size:
            continue
        x0, x1 = int(starts[0]), int(stops[-1])
        # 竖边伸到哪一行：和框边同列的小节号会把它接长，取两条里短的。
        paper = darkness[:, [x0, x1]] < 100
        y0 = max(int(np.flatnonzero(up)[-1]) + 1 if up.any() else 0 for up in paper[: above.start].T)
        y1 = below.stop - 1 + min(int(np.flatnonzero(down)[0]) if down.any() else len(down) for down in paper[below.stop :].T)
        inner = np.median(darkness[:, int(starts[-1]) + 1 : int(stops[0])], axis=1)
        if max(inner[max(0, y0 - 2) : y0 + 3].max(), inner[y1 - 2 : y1 + 3].max()) < 100:
            continue
        for y in (y0, y1):
            _wipe_line(darkness[:, max(0, x0 - 2) : x1 + 3], inner, y)
        beside = np.minimum(np.median(darkness[above], axis=0), np.median(darkness[below], axis=0))
        for x in (x0, x1):
            _wipe_line(darkness[y0 : y1 + 1].T, beside, x)


def _wipe_line(view: np.ndarray, profile: np.ndarray, at: int) -> None:
    """就地擦掉 view 第 at 行附近（差两行以内）那道细线，连两侧的淡边。profile 是各行的深浅。
    线两侧还有墨的那几列是音符、数字、谱线穿过来的，原样留着。"""
    near = range(max(0, at - 2), min(len(profile), at + 3))
    first = last = max(near, key=lambda row: profile[row])
    if profile[first] < 100:
        return
    while first > 0 and profile[first - 1] >= 100:
        first -= 1
    while last + 1 < len(profile) and profile[last + 1] >= 100:
        last += 1
    clear = np.ones(view.shape[1], bool)
    for row in (first - 1, last + 1):
        if 0 <= row < len(view):
            clear &= view[row] < 128
    while first > 0 and profile[first - 1] >= 20:
        first -= 1
    while last + 1 < len(profile) and profile[last + 1] >= 20:
        last += 1
    view[first : last + 1, clear] = 0


def _beat_box(tinted: np.ndarray | None, system: System) -> np.ndarray | None:
    """罩住正在弹的那个音的半透明色框占哪些列（连描边）：竖着贯穿谱线的彩色，宽一到四个线距。没有返回 None。
    描边不够彩，会在号区里留下一圈细线，像是号不一样。再宽的是整小节的高亮，更窄的是光标，都不算。"""
    if tinted is None or not tinted.any():
        return None
    rows = (tinted[int(system.top) : int(np.ceil(system.bottom)) + 1] > 0).mean(axis=0) >= 0.5
    edges = np.flatnonzero(np.diff(np.concatenate([[0], rows.astype(np.int8), [0]])))
    veil = np.zeros(len(rows), bool)
    for start, stop in zip(edges[::2], edges[1::2]):
        if system.spacing <= stop - start <= 4.0 * system.spacing:
            veil[max(0, start - 3) : stop + 3] = True
    return veil if veil.any() else None


def _tinted_lines(tinted: np.ndarray | None, system: System) -> list[float]:
    """竖着贯穿谱线、不到半个线距宽的彩线，各在哪一列（中心）。"""
    if tinted is None or not tinted.any():
        return []
    rows = (tinted[int(system.top) : int(np.ceil(system.bottom)) + 1] > 0).mean(axis=0) >= 0.9
    edges = np.flatnonzero(np.diff(np.concatenate([[0], rows.astype(np.int8), [0]])))
    return [(int(start) + int(stop)) / 2.0 for start, stop in zip(edges[::2], edges[1::2]) if stop - start <= 0.5 * system.spacing]


def _pick_labels(labels: list) -> None:
    """每个号区在原图和补了彩色的那份之间挑。彩色的号只剩一圈描边、里面是彩色：补进来的彩色墨比原有的深色墨还多，
    而且过半紧贴着深色墨（离它不到 0.2 个线距，被描边包着），才用彩色那份；成片离深色墨远的彩色是背景插画。
    彩色的那些和黑字一样黑时不用比多少：深红的号色差正好在“彩色”的门槛上下，只被抹掉零星几块。"""
    for measure, name, plain, coloured in labels:
        found = plain
        if plain is not None and coloured is not None:
            added = coloured[0] != plain[0]
            ink = plain[0] > _LABEL_TINT
            if int(added.sum()) > int(ink.sum()) or (added.any() and np.median(coloured[0][added]) >= _LABEL_BLACK):
                size = 2 * max(1, int(round(_LABEL_HUG * measure.spacing))) + 1
                hug = cv2.dilate(ink.astype(np.uint8), np.ones((size, size), np.uint8)).astype(bool)
                if 2 * int((added & hug).sum()) >= int(added.sum()):
                    found = coloured
        if found is not None:
            setattr(measure, name, found[0])
            setattr(measure, name + "_valid", found[1])


# 彩色小节号的像素至少这么深（darkness 的刻度）；更淡的彩色是背景。
_LABEL_TINT = 80
# 彩色像素深到这么多就和黑字一样黑（背景插画、黑字边上染了色的一圈都淡得多）。
_LABEL_BLACK = 230
# 彩色号的填充离它的深色描边不超过这么多线距。
_LABEL_HUG = 0.2


def _washed_label(darkness: np.ndarray, tinted: np.ndarray | None, system: System) -> np.ndarray:
    """号区那几行里，成片的彩色（一个线距见方以上）是底色本身：半透明的谱带透着彩色的实拍画面，或者整格的高亮。
    那里颜色说明不了什么，灰的号压在上面也带着底色：按本来的深浅算，不记成纸。细的彩色笔画不动，由 _label_ink 管。
    只有 _label_patch 会截的那几行有内容；没有成片的彩色时原样返回 darkness。"""
    if tinted is None or not tinted.any():
        return darkness
    label = _label_rows(system)
    side = max(3, int(round(system.spacing)))
    # 数字的笔画颜色淡，在成片的底色上留下细缝：先补上再量够不够一片；一片的边上参差的那一圈也算进来。
    colour = cv2.morphologyEx((tinted[label] > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    whole = cv2.morphologyEx(colour, cv2.MORPH_OPEN, np.ones((side, side), np.uint8))
    washed = (cv2.dilate(whole, np.ones((side, side), np.uint8)) > 0) & (colour > 0)
    if not washed.any():
        return darkness
    ink = np.zeros(darkness.shape, np.uint8)
    ink[label] = np.where(washed, np.maximum(darkness[label], tinted[label]), darkness[label])
    return ink


def _label_rows(system: System) -> slice:
    """号区占的几行。上下各多留一行：_label_patch 按整帧坐标取整，可能差一行。"""
    return slice(max(0, int(system.top - LABEL_ABOVE * system.spacing) - 1), max(0, int(system.top - LABEL_BELOW * system.spacing) + 2))


def _label_ink(darkness: np.ndarray, tinted: np.ndarray | None, system: System) -> np.ndarray:
    """读小节号用的深浅图：有的谱把小节号印成彩色，darkness 里彩色记成纸、号只剩一圈描边。
    这里深的彩色像素按本来的深浅算墨（淡的是渗进来的背景插画），但竖着贯穿这行谱线的彩色列（播放光标）照旧记纸。
    用不用由 _pick_labels 按整行决定。只有 _label_patch 会截的那几行有内容，别的行是 0。"""
    if tinted is None or not tinted.any():
        return darkness
    rows = (tinted[int(system.top) : int(np.ceil(system.bottom)) + 1] > 0).mean(axis=0)
    cursor = cv2.dilate((rows >= 0.5).astype(np.uint8)[None, :], np.ones((1, 5), np.uint8))[0].astype(bool)
    label = _label_rows(system)
    keep = tinted[label] > _LABEL_TINT
    keep[:, cursor] = False
    if not keep.any():
        return darkness
    ink = np.zeros(darkness.shape, np.uint8)
    ink[label] = np.where(keep, tinted[label], darkness[label])
    return ink


def _clef_edge(system: System, darkness: np.ndarray) -> list[int]:
    """谱线一直通到画面左边缘、紧贴着边缘就是谱号时（视频把谱行开头的竖线裁在了画面外），画面边缘当这一行的左边界：
    返回要补在最前面的那条“小节线”（darkness 的列），不是这种情况返回空。横向滚动的谱只有全曲开头印谱号，
    别处被画面边缘截断的小节开头不会是谱号。被截断的一串连杠音符、画面边上的装饰花纹也又宽又高，像谱号：
    有 TAB 时 TAB 开头还要有竖着叠起来的三个字母（窄而高）才算。
    谱号也被裁掉、画面边上直接是调号的见 _key_edge。"""
    from video2score.header import _clef_end, _height, _segments

    if system.left > 3 or not system.bars or len(system.staves) not in (1, 2):
        return []
    left = max(system.left, _MARGIN)
    if system.bars[0] - left < 4.0 * system.spacing:
        return []
    image = 255 - darkness
    staff, *tab = sorted(system.staves, key=lambda item: item.top)
    if _clef_end(image, list(staff.lines), staff.spacing, left, system.bars[0]) is None:
        return _key_edge(image, staff, left, system.bars[0])
    if tab:
        sp = tab[0].spacing
        top, bottom = int(max(0, tab[0].lines[0] - 0.5 * sp)), int(tab[0].lines[-1] + 0.5 * sp)
        ink = (image[top:bottom, left : left + int(4 * sp)] < 128).astype(np.uint8)
        ink = cv2.subtract(ink, cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(5, int(round(1.5 * sp)))), np.uint8)))
        segments = _segments(ink.sum(axis=0) > 0, max(1, int(round(0.3 * sp))))
        a, b = segments[0] if segments else (0, 0)
        if not segments or a > 1.5 * sp or b - a > 1.3 * sp or _height(ink[:, a:b]) < 2.0 * sp:
            return _key_edge(image, staff, left, system.bars[0])
    return [left]


def _key_edge(image: np.ndarray, staff: Staff, left: int, right: int) -> list[int]:
    """谱号被裁在画面外，画面左边直接是调号加拍号（两样都读得出才算，行中很少同时换调换拍）：左边界取第一个升降号前半个线距，
    滚动时小节宽度才不变。拍号到小节线不足一个半线距的只有谱头（后面紧跟反复线），留给前缀图。"""
    from video2score.header import key_signature
    from video2score.tabrhythm import time_signature

    spacing, lines = staff.spacing, list(staff.lines)
    ink = (image <= 145).astype(np.uint8)
    rows = ink[max(0, int(lines[0] - spacing)) : int(lines[-1] + spacing) + 1, left:right]
    symbols = cv2.subtract(rows, cv2.morphologyEx(rows, cv2.MORPH_OPEN, np.ones((1, max(5, int(round(1.5 * spacing)))), np.uint8)))
    tall = np.flatnonzero(symbols.sum(axis=0) >= spacing)
    if not tall.size:
        return []
    edge = left + int(tall[0]) - int(round(0.5 * spacing))
    if edge < left:
        return []
    key = next((found for bass in (True, False) if (found := key_signature(image, lines, spacing, edge, right, bass)) is not None), None)
    if key is None or key[0] == 0:
        return []
    meter, span = time_signature(ink, staff, (key[1], right), reach=6.0, tall=1.0)
    return [edge] if meter is not None and right - span[1] >= 1.5 * spacing else []


def _above_patch(
    darkness: np.ndarray,
    box: tuple[int, int, int, int],
    origin: tuple[int, int],
    upper: float,
    columns: tuple[int, int],
    width: int,
    spacing: float,
    rgb: np.ndarray | None = None,
) -> np.ndarray | None:
    """小节图上沿（整帧坐标 origin 的 y）往上 ABOVE_EXTRA、往下 ABOVE_OVERLAP 个线距的一条，不伸进上一行。
    谱面框的上沿只留到谱线上方 7 个线距，常从速度数字中间切过去：rgb 是整帧画面，框上面还是白底的那几行从这里补。
    （框放大过的不补，rgb 给 None。）上沿以上一行也截不到返回 None。"""
    dx, dy = box[0], box[1]
    ox, oy = origin
    extra = int(round(ABOVE_EXTRA * spacing))
    bottom = min(oy + int(round(ABOVE_OVERLAP * spacing)), box[3])
    lo = max(oy - extra, int(np.ceil(upper)), dy)
    cx0, cx1 = columns
    white = lo
    if rgb is not None and lo == dy:
        while white > max(0, oy - extra) and np.median(rgb[white - 1]) >= 190:
            white -= 1
    if white >= oy:
        return None
    lo = min(lo, bottom)  # 框的上沿比这一条的下沿还低：整条都在框外面
    patch = np.zeros((bottom - (oy - extra), width), np.uint8)
    patch[lo - (oy - extra) :, cx0 - ox : cx1 - ox] = darkness[lo - dy : bottom - dy, cx0 - dx : cx1 - dx]
    if white < lo:
        # 多带几行一起算深浅：局部的纸色要够大一片才准。
        outside = darkness_map(np.ascontiguousarray(rgb[white:bottom, cx0:cx1]))
        patch[white - (oy - extra) : lo - (oy - extra), cx0 - ox : cx1 - ox] = outside[: lo - white]
    return patch


def _prefix_patch(
    darkness: np.ndarray,
    box: tuple[int, int, int, int],
    origin: tuple[int, int],
    rows: tuple[int, int],
    height: int,
    spacing: float,
    head_left: int | None = None,
    reach: float = PREFIX_WIDTH,
) -> np.ndarray:
    """谱行开头左边那一段：小节图左端（整帧坐标 origin）往左 reach 个线距，行和小节图对齐，截到谱面框边为止。
    head_left：谱行开头只有谱头的那一段的左小节线，从它再往左 reach 个线距截起。"""
    dx, dy = box[0], box[1]
    ox, oy = origin
    lo, hi = rows
    width = int(round(reach * spacing)) + (ox - head_left if head_left is not None else 0)
    patch = np.zeros((height, width), np.uint8)
    x0, x1 = max(ox - width, dx), ox
    if x1 > x0:
        patch[lo - oy : hi - oy, width - (x1 - x0) :] = darkness[lo - dy : hi - dy, x0 - dx : x1 - dx]
    return patch


# 大窗口里的最亮处比底色亮这么多，就不是纸色（darkness_map）；亮到 _DEEP 的才会被当成墨（_veiled_ground）。
_UNEVEN = 24
_DEEP = 64
# 底色至少这么亮：更暗的是挤成一大块的墨（合并休止的粗横杠、四道符杠，中间的缝不到 5 像素），压缩后的墨在 20~80。
_GROUND = 95


def _veiled_ground(gray: np.ndarray, paper: np.ndarray, spacing: float) -> np.ndarray | None:
    """半透明的谱带透着后面的画面：画面里的亮线条、亮色块会把大窗口里的最亮处 paper 带高，旁边本来的底色就成了一片灰墨。
    返回底色：先抹掉不到 5 像素宽的亮线，再闭运算填掉墨，明暗分界留在原处。窗口三个线距：两三道符杠连同贴着的谱线、符头要填得掉。
    五分之一以上的画面底色比 paper 暗出一大截才用，否则返回 None：淡淡的一层影子多帧投票就去得掉，
    按底色重算反而会让细笔画（升号的竖笔、符头边上）变浅断开。"""
    # 连墨带底色都没这么多暗的（白底的谱都是），不用往下算。
    if (cv2.subtract(paper, gray) > _DEEP).mean() < 0.2:
        return None
    side = 2 * int(round(1.5 * spacing)) + 1
    closing = np.ones((side, side), np.uint8)
    ground = cv2.erode(cv2.dilate(cv2.morphologyEx(gray, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), closing), closing)
    deep = (cv2.subtract(paper, ground) > _DEEP) & (ground >= _GROUND)
    return ground if deep.mean() >= 0.2 else None


def darkness_map(
    rgb: np.ndarray,
    with_tinted: bool = False,
    gray: np.ndarray | None = None,
    color: np.ndarray | None = None,
    veiled: float = 0.0,
):
    """每个像素有多"像墨"：0 是纸，255 是谱线那么黑。彩色像素（光标、彩色高亮）记 0。

    深浅按局部的纸色和谱线色拉伸。谱带后面的插画比纸暗，但比墨浅得多，落到中间值，
    后面多帧投票和收尾阈值会把它去掉。

    with_tinted 时另外返回彩色像素本来的深浅（其余是 0）：正在播放的小节里音符会变色，
    记成纸就等于这一帧里音符没了。
    gray、color：调用方算好的这张图的灰度和 chroma（不给就自己算）。
    veiled：谱带可能是半透明的，底色深浅不匀的地方另算纸色（逐帧切小节时用）。给的是线距，0 是不算。
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if gray is None else gray
    # 纸色：大窗口里的亮部。墨色：固定按接近黑来算，视频压缩后黑线在 20~70 之间。
    # 膨胀趁还是 uint8 时做（取最大值，结果和浮点图上一样）。后面都写回同一张图：多一张整图大小的临时图，申请内存比算还慢。
    paper = cv2.dilate(gray, np.ones((31, 31), np.uint8))
    ground = _veiled_ground(gray, paper, veiled) if veiled else None
    if ground is None:
        paper = cv2.blur(paper.astype(np.float32), (61, 61))
    else:
        uneven = (cv2.subtract(paper, ground) > _UNEVEN) & (ground >= _GROUND)
        paper = cv2.blur(np.where(uneven, ground, paper).astype(np.float32), (61, 61))
        np.minimum(paper, ground, out=paper, where=uneven)
    ink_level = 40.0
    value = np.subtract(paper, gray, dtype=np.float32)
    paper -= ink_level
    np.maximum(paper, 40.0, out=paper)
    cv2.divide(value, paper, dst=value)
    value *= 255.0
    value = np.clip(value, 0.0, 255.0, out=value).astype(np.uint8)
    colored = (chroma(rgb) if color is None else color) > 70
    # 彩色像素至少记 1，好和不是彩色的像素（0）分开：彩色的纸（高亮框底色）这一帧也不算看到。
    tinted = np.where(colored, np.maximum(value, 1), 0).astype(np.uint8)
    value[colored] = 0
    return (value, tinted) if with_tinted else value


def _signature(patch: np.ndarray, measure: Measure) -> tuple[np.ndarray, tuple[int, int]]:
    """小节内部的墨迹缩略图，去掉谱线和两边的小节线。用来判断两帧里是不是同一个小节。

    缩略图总是覆盖谱线上下各三个线距。被画面边缘截掉的行记在返回的行范围外，比较时跳过。
    """
    spacing = measure.spacing
    top = int(round(PAD_ABOVE * spacing))
    lo = int(round(top - 3.0 * spacing))
    bottom = top + (measure.lines[-1] if measure.lines else 0)
    hi = int(round(bottom + 3.0 * spacing))
    ink = patch[lo:hi] >= 150
    band = max(1, int(round(spacing * 0.12)))
    for line in measure.lines:
        row = int(round(top + line)) - lo
        ink[max(0, row - band) : row + band + 1] = False
    edge = _MARGIN + max(3, int(round(spacing * 0.3)))
    ink = ink[:, edge : ink.shape[1] - edge]
    if ink.size == 0:
        return np.zeros((1, 1), bool), (0, 0)
    scale = _SIGNATURE_SPACING / spacing
    size = (max(1, int(round(ink.shape[1] * scale))), max(1, int(round(ink.shape[0] * scale))))
    small = cv2.resize(ink.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.2
    first = int(np.ceil(max(0, measure.valid[0] - lo) * scale))
    last = int(np.floor(max(0, min(hi, measure.valid[1]) - lo) * scale))
    return small, (min(first, small.shape[0]), min(last, small.shape[0]))


def _label_patch(
    darkness: np.ndarray,
    measure: Measure,
    box: tuple[int, int, int, int],
    span: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """小节线上方、左右各伸出几个线距的一块：小节号印在这里，常常骑在小节线上。span 给出别的左右范围（整帧坐标）。

    返回 (这一块, 哪些像素在画面里)；被谱面框截掉时返回 None。
    """
    spacing = measure.spacing
    x0 = int(round(measure.left - LABEL_LEFT * spacing)) if span is None else span[0]
    x1 = int(round(measure.left + LABEL_RIGHT * spacing)) if span is None else span[1]
    y0 = int(round(measure.top - LABEL_ABOVE * spacing))
    y1 = int(round(measure.top - LABEL_BELOW * spacing))
    bx0, by0, bx1, by1 = box
    if y1 > by1:
        return None
    # 被谱面框截掉的部分补 0，并记进 label_valid。大小保持一致，才能逐像素比。
    cy0, cx0, cx1 = max(y0, by0), max(x0, bx0), min(x1, bx1)
    if y1 - cy0 < 1.6 * spacing or cx1 - cx0 < 1.5 * spacing:
        return None
    label = np.zeros((y1 - y0, x1 - x0), np.uint8)
    label[cy0 - y0 :, cx0 - x0 : cx1 - x0] = darkness[cy0 - by0 : y1 - by0, cx0 - bx0 : cx1 - bx0]
    valid = np.zeros(label.shape, bool)
    valid[cy0 - y0 :, cx0 - x0 : cx1 - x0] = True
    return label, valid


def _lines_start_at(darkness: np.ndarray, measure: Measure, box: tuple[int, int, int, int]) -> bool:
    """谱线从这一小节的左小节线才开始（谱行的开头）：小节线左边 0.5~2 个线距里，谱线那几行基本没墨。
    横向滚动时画面最左边那一格的左边谱线还连着，不是谱行开头（那儿开头的一摞和弦数字不是谱号）。"""
    dx, dy, _box_right, _box_bottom = box
    spacing = measure.spacing
    x0 = int(round(measure.left - 2.0 * spacing)) - dx
    x1 = int(round(measure.left - 0.5 * spacing)) - dx
    if x1 <= 0:
        return True
    x0 = max(0, x0)
    rows = [int(round(measure.top + line)) - dy for line in measure.lines]
    rows = [row for row in rows if 0 <= row < darkness.shape[0]]
    if not rows:
        return False
    covered = np.mean([(darkness[max(0, row - 1) : row + 2, x0:x1] >= 128).any(axis=0) for row in rows], axis=0)
    # 连着五线谱和 TAB 的粗括号从上到下都是墨，不是谱线。
    bracket = (darkness[max(0, rows[0]) : rows[-1] + 1, x0:x1] >= 128).mean(axis=0) >= 0.95
    return bool(np.where(bracket, 0.0, covered).mean() < 0.3)


def _header_end(patch: np.ndarray, measure: Measure) -> int | None:
    """谱行第一小节开头的谱号、调号、拍号的右端（整帧的 x）；开头没有谱号返回 None。

    和 header._header_end 一样按列找符号段：第一段贴着左边小节线、高过 2 个线距是谱号；后面挨着的窄段是调号；
    又高又粗（上下两个粗体数字）的是拍号，算进去以后就停。
    """
    from video2score.header import _bold, _height, _segments

    spacing = measure.spacing
    ox, _oy = measure.origin
    symbols = _staff_symbols(patch, measure)
    if symbols is None:
        return None
    start = measure.left - ox + max(2, int(round(0.25 * spacing)))
    stop = _right_bar(symbols, measure)
    if stop - start < 4:
        return None
    segments = _segments(symbols[:, start:stop].sum(axis=0) > 0, max(1, int(round(0.3 * spacing))))
    if not segments:
        return None
    heights = [_height(symbols[:, start + a : start + b]) for a, b in segments]
    if segments[0][0] > 1.5 * spacing or heights[0] < 2.0 * spacing:
        return None
    end = segments[0][1]
    for (a, b), height in zip(segments[1:], heights[1:]):
        # 调号和拍号挨得紧时会连成一段（六个升号加拍号有十个线距宽）。
        if a - end > 1.5 * spacing or b - a > 12.0 * spacing:
            break
        end = b
        if _bold(symbols[:, start + a : start + b], spacing) > 0.3 and height >= 3.3 * spacing:
            break
    return ox + start + end


def _staff_symbols(patch: np.ndarray, measure: Measure, group: int = 0) -> np.ndarray | None:
    """第 group 组谱线上下各一个线距里、去掉谱线以后的墨（列号和 patch 一样）。没有这一组返回 None。"""
    spacing = measure.spacing
    _ox, oy = measure.origin
    counts = [int(item[0]) for item in measure.layout] if measure.layout else [5]
    if group >= len(counts):
        return None
    first = sum(counts[:group])
    ys = [measure.top + line - oy for line in measure.lines[first : first + counts[group]]]
    if not ys:
        return None
    y0 = max(0, int(ys[0] - 1.0 * spacing))
    y1 = min(patch.shape[0], int(ys[-1] + 1.0 * spacing) + 1)
    if y1 - y0 < 3:
        return None
    ink = (patch[y0:y1] >= 128).astype(np.uint8)
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(5, int(round(1.5 * spacing)))), np.uint8))
    symbols = cv2.subtract(ink, lines)
    # 谱线深浅不匀时断成一截截短的，上面抹不掉，剩下一两个像素高的碎段，会把隔开的两个符号连成一段。
    solid = cv2.morphologyEx(symbols, cv2.MORPH_OPEN, np.ones((3, 1), np.uint8))
    for y in ys:
        rows = slice(max(0, int(round(y)) - y0 - 1), int(round(y)) - y0 + 2)
        symbols[rows] = solid[rows]
    return symbols


def _right_bar(symbols: np.ndarray, measure: Measure) -> int:
    """右边那道小节线的左沿（symbols 的列号，symbols 见 _staff_symbols）。反复线粗细两条并成一条，measure.right 在两条中间，
    粗线的左沿能到它左边近一个线距，不减掉会被当成粗体的拍号。"""
    spacing, lines = measure.spacing, measure.lines[: int(measure.layout[0][0]) if measure.layout else 5]
    stop = measure.right - measure.origin[0]
    first = max(0, stop - int(round(1.2 * spacing)))
    whole = np.flatnonzero(symbols[:, first:stop].sum(axis=0) >= 0.7 * (lines[-1] - lines[0]))
    return first + int(whole[0]) - max(2, int(round(0.1 * spacing))) if whole.size else stop


def _header_only(patch: np.ndarray, measure: Measure, end: int) -> bool:
    """谱头（_header_end 的右端 end，整帧 x）到右小节线之间没有音：这一段只有谱号、调号、拍号（后面紧跟反复线）。

    _header_end 会把又高又密的一串升号当成拍号停下，所以后面还许有一个拍号（又高又粗的窄段）；
    别的小节线上的段（休止符、音符）一个都不许有，TAB 那几行也不许有字。拍号的 4 有的字体笔画细、中间镂空，不够粗时读得出拍号才算。
    """
    from video2score.header import _bold, _height, _segments

    spacing = measure.spacing
    ox, _oy = measure.origin
    x0 = end - ox + int(round(0.3 * spacing))
    staff = _staff_symbols(patch, measure)
    if staff is None:
        return False
    # 反复线的粗线比细小节线宽，抗锯齿的边会伸过来
    x1 = min(measure.right - ox - int(round(0.7 * spacing)), _right_bar(staff, measure))
    if x1 <= x0:
        return False
    segments = _segments(staff[:, x0:x1].sum(axis=0) > 0, max(1, int(round(0.3 * spacing))))
    for a, b in segments:
        piece = staff[:, x0 + a : x0 + b]
        if len(segments) > 1 or b - a > 2.5 * spacing or _height(piece) < 3.3 * spacing:
            return False
        if _bold(piece, spacing) < 0.5 and not _reads_meter(patch, measure, (x0, x1)):
            return False
    # 谱头（连同没算进去的拍号）后面紧跟着小节线。空出一大截的是真的小节：连进来的延音弧和淡色的音和升号粘成一段，也算成了谱头。
    if x1 - x0 - (segments[0][1] if segments else 0) > 4 * spacing:
        return False
    tab = _staff_symbols(patch, measure, 1)
    return tab is None or not tab[:, x0:x1].any()


def _reads_meter(patch: np.ndarray, measure: Measure, span: tuple[int, int]) -> bool:
    """第一组谱线的这几列（patch 的列）里读得出一个拍号。"""
    from video2score.tabrhythm import time_signature

    count = int(measure.layout[0][0]) if measure.layout else 5
    lines = tuple(measure.top + line - measure.origin[1] for line in measure.lines[:count])
    staff = Staff(lines, measure.spacing, *span)
    return time_signature((patch >= 110).astype(np.uint8), staff, span, reach=(span[1] - span[0]) / measure.spacing, tall=1.0)[0] is not None


def _head(measure: Measure) -> np.ndarray | None:
    """小节号的笔画。

    很多谱一连几小节音符完全一样，只有小节号不同。这一块单独比，才分得开。
    小节号常是浅灰细字，按细笔画取（比周围暗一截的窄线条），背景插画的大片明暗不算。
    """
    if measure.label is None:
        return None
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    strokes = cv2.subtract(measure.label, cv2.morphologyEx(measure.label, cv2.MORPH_OPEN, kernel))
    return (strokes >= 60) & measure.label_valid


def labels_agree(left: Measure, right: Measure) -> bool:
    """小节号那一块没有明显冲突。背景插画的细线也会混进来，所以只在比较几种可能时用。"""
    return not _heads_differ(left, right)


def _heads_differ(left: Measure, right: Measure) -> bool:
    """两边小节号那一块都有字、而字对不上。一边没字或被截掉时不下结论。"""
    found = _heads_distance(left, right)
    # 22 和 26 只有一位不同，一半的笔画是重合的；同一个号在两帧里几乎完全重合。
    return found is not None and found[2] >= 8 and found[0] > 0.08


def _shifted(mask: np.ndarray, shift: int) -> np.ndarray:
    """布尔图整体右移 shift 列（负数左移），移出去的丢掉，空出来的补 False。"""
    moved = np.zeros_like(mask)
    if shift > 0:
        moved[:, shift:] = mask[:, :-shift]
    elif shift < 0:
        moved[:, :shift] = mask[:, -shift:]
    else:
        moved[:] = mask
    return moved


def _heads_distance(
    left: Measure,
    right: Measure,
    reach: int | None = None,
) -> tuple[float, int, int] | None:
    """(对不上的比例, 两边笔画总数, 对不上的像素)，取左右挪动后最好的一次。没法比时返回 None。"""
    a, b = left.head, right.head
    if a is None or b is None or left.head_valid is None or right.head_valid is None:
        return None
    # 线距差零点几像素时两块会差一行一列，裁成一样大。
    height = min(a.shape[0], b.shape[0])
    width = min(a.shape[1], b.shape[1])
    valid_a = left.head_valid[:height, :width]
    valid_b = right.head_valid[:height, :width]
    a = a[:height, :width]
    b = b[:height, :width]
    # 小节线偶尔会差几像素（动画、双线），号也跟着错开。左右挪一挪取最好的。
    if reach is None:
        reach = max(2, int(round(left.spacing * 0.5)))
    # 只留有笔画的那一块（四周多留挪动的距离和膨胀的一像素）：没墨的地方怎么挪都不影响计数，块小了快很多。
    rows = np.flatnonzero((a | b).any(axis=1))
    columns = np.flatnonzero((a | b).any(axis=0))
    if rows.size and columns.size:
        r0, r1 = max(0, int(rows[0]) - 1), int(rows[-1]) + 2
        c0, c1 = max(0, int(columns[0]) - reach - 1), int(columns[-1]) + reach + 2
        a, b = a[r0:r1, c0:c1], b[r0:r1, c0:c1]
        valid_a, valid_b = valid_a[r0:r1, c0:c1], valid_b[r0:r1, c0:c1]
    kernel = np.ones((3, 3), np.uint8)
    best: tuple[float, int, int] | None = None
    # 两块都整块可见、墨离左右边都超过挪动距离时（常见），下面每次挪动都只是把 b 整块平移，
    # 没有笔画被裁掉：两边各膨胀一次再平移，和逐次裁、逐次膨胀算出来一样。
    ink = np.flatnonzero((a | b).any(axis=0))
    if ink.size and ink[0] > reach and ink[-1] < a.shape[1] - reach - 1 and valid_a.all() and valid_b.all():
        one_count, two_count = int(np.count_nonzero(a)), int(np.count_nonzero(b))
        if one_count < 15 or two_count < 15:
            return None
        total = one_count + two_count
        grown_b = cv2.dilate(b.astype(np.uint8), kernel) > 0
        outside_a = ~(cv2.dilate(a.astype(np.uint8), kernel) > 0)
        for shift in range(-reach, reach + 1):
            missing = int(np.count_nonzero(a & ~_shifted(grown_b, shift))) + int(np.count_nonzero(_shifted(b, shift) & outside_a))
            found = (missing / total, total, missing)
            if best is None or found < best:
                best = found
        return best
    for shift in range(-reach, reach + 1):
        moved_b = _shifted(b, shift)
        common = valid_a & _shifted(valid_b, shift)
        one = a & common
        two = moved_b & common
        one_count, two_count = int(one.sum()), int(two.sum())
        total = one_count + two_count
        if one_count < 15 or two_count < 15:
            return None
        # 数字只有十来个像素高，只容一像素抖动，否则 5 和 6 互相都盖得住。
        grown_one = cv2.dilate(one.astype(np.uint8), kernel) > 0
        grown_two = cv2.dilate(two.astype(np.uint8), kernel) > 0
        missing = int((one & ~grown_two).sum()) + int((two & ~grown_one).sum())
        found = (missing / total, total, missing)
        if best is None or found < best:
            best = found
    return best


def same_layout(left: tuple, right: tuple) -> bool:
    """两次观测的谱线分组一样：每组线数、谱类相同，各组相对第一条线的偏移差不到 0.3 个线距。
    偏移按 0.1 个线距四舍五入，正好卡在半档上的会在两档之间来回跳（见过 TAB 在 10.8 和 10.9 之间跳，
    要求完全相等时一整屏小节帧帧都对不上，被当成残影丢掉）。"""
    return len(left) == len(right) and all(
        a[0] == b[0] and a[2:] == b[2:] and abs(a[1] - b[1]) < 0.3 for a, b in zip(left, right)
    )


def same_measure(left: Measure, right: Measure, cache: dict | None = None) -> bool:
    """同一张谱上的同一个小节：谱类一样、宽度差不多、墨迹缩略图对得上。

    一连几小节音符相同时这里分不开，要再看 labels_agree。cache 见 _distance。
    """
    if not same_layout(left.layout, right.layout):
        return False
    if abs(left.width - right.width) > max(6.0, 0.05 * max(left.width, right.width)):
        return False
    if abs(left.spacing - right.spacing) > max(0.8, 0.06 * left.spacing):
        return False
    distance = _distance(left, right, cache)
    return distance is not None and distance <= 0.16


def loosely_same(left: Measure, right: Measure, cache: dict | None = None) -> bool:
    """位置已经对上时用：长相大体一致即可。"""
    if not same_layout(left.layout, right.layout):
        return False
    if abs(left.spacing - right.spacing) > max(0.8, 0.06 * left.spacing):
        return False
    distance = _distance(left, right, cache)
    return distance is not None and distance <= 0.40


def _distance(left: Measure, right: Measure, cache: dict | None) -> float | None:
    """signature_distance(*_common_rows(left, right))，没法比时返回 None。

    一帧的每个小节要和上一帧的每个小节比：给了 cache（只在这一批比较里用的空字典）时，
    每个小节那几行缩略图只膨胀一次、记在里面，结果和逐对算一样。"""
    if cache is None or left.signature.shape != right.signature.shape:
        a, b = _common_rows(left, right)
        return None if a is None or b is None else signature_distance(a, b)
    span = _row_span(left, right)
    if span is None:
        return None
    rows_a, outside_a, count_a = _grown_rows(left, span, cache)
    rows_b, outside_b, count_b = _grown_rows(right, span, cache)
    total = count_a + count_b
    if total < 12:
        return 0.0
    return (np.count_nonzero(rows_a & outside_b) + np.count_nonzero(rows_b & outside_a)) / total


def _grown_rows(measure: Measure, span: tuple[int, int], cache: dict) -> tuple[np.ndarray, np.ndarray, int]:
    """缩略图的 span 那几行、膨胀一格后盖不到的地方、墨点数。"""
    key = (id(measure), span)
    found = cache.get(key)
    if found is None:
        rows = measure.signature[span[0] : span[1]]
        outside = ~(cv2.dilate(rows.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) if rows.size else rows
        found = cache[key] = (rows, outside, int(np.count_nonzero(rows)))
    return found


def _common_rows(left: Measure, right: Measure) -> tuple[np.ndarray | None, np.ndarray | None]:
    """两次观测都完整可见的那几行。至少要盖住谱线那一段。"""
    a, b = left.signature, right.signature
    if a.shape != b.shape:
        b = cv2.resize(b.astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    span = _row_span(left, right)
    if span is None:
        return None, None
    return a[span[0] : span[1]], b[span[0] : span[1]]


def _row_span(left: Measure, right: Measure) -> tuple[int, int] | None:
    """_common_rows 取的行范围 [first, last)；盖不住谱线那一段时返回 None。"""
    height = left.signature.shape[0]
    first = max(left.sig_rows[0], right.sig_rows[0])
    last = min(left.sig_rows[1], right.sig_rows[1], height)
    needed = int(round(_SIGNATURE_SPACING * 3.0))
    # 半截的谱行（Measure.clipped）只露出五线谱：谱线那一段看到第四条线就比。
    clipped = any(getattr(item, "clipped", False) for item in (left, right))
    if first > needed or last < (2 * needed if clipped else height - needed):
        return None
    return first, last


def signature_distance(a: np.ndarray, b: np.ndarray) -> float:
    """两张缩略图互相覆盖不到的墨迹比例。膨胀一格，容许一像素抖动。"""
    if a.shape != b.shape:
        b = cv2.resize(b.astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    total = int(a.sum()) + int(b.sum())
    if total < 12:
        # 两边都几乎是空小节（整小节休止）。一边空一边满时 total 不会这么小。
        return 0.0
    kernel = np.ones((3, 3), np.uint8)
    grown_a = cv2.dilate(a.astype(np.uint8), kernel) > 0
    grown_b = cv2.dilate(b.astype(np.uint8), kernel) > 0
    missing = int((a & ~grown_b).sum()) + int((b & ~grown_a).sum())
    return missing / total

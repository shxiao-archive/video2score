"""音乐符号画成轮廓（填充路径）的矢量谱：拿 Bravura 字形的轮廓逐个比形状，认回 SMuFL 字形。

有的打印、转存会把音乐字体转成路径，文字（品位、小节号）照旧是文字。读谱（reference.py）只认文字形式的字形，
所以先在这里把路径认成字形，补进字形表，再把认出的路径从线条里去掉（免得被当成符杠、小节线、弧线）。

做法：每个候选路径和每个模板各自按外框缩放到同一张小格子上填色，比重合度（交集 / 并集）。
外框按控制点算，模板和候选一样算，两者之间只差缩放和平移，所以字号和原点能从外框反推出来。
字号按缩放后的谱面（五线谱线距 4.25 点）算：SMuFL 字体 1 em 等于 4 个线距。
"""

from __future__ import annotations

import functools
import math
import re

import numpy as np

from video2score import reference as ref

_GRID = 32
_MATCH = 0.8  # 重合度至少这么多才算认出
_EM = 4 * ref._GP_GAP  # 正常字号：1 em = 4 个线距
_TAB_CLEFS = (0xE06D, 0xE06E)
_CODES = sorted(
    {
        *ref._HEADS, *ref._RESTS, *ref._FLAGS, ref._DOT, *ref._TIME_DIGITS, *ref._CLEFS, *_TAB_CLEFS,
        ref._FLAT, ref._NATURAL, ref._SHARP, *ref._ARTICULATIONS, ref._REPEAT_DOT, *ref._VIBRATO, ref._BEND_ARROW,
        *ref._TEMPO_NOTES, *range(ref._STRING_1, ref._STRING_1 + 7),
        # 读谱用不上、但谱上常见的也认出来（拍号的括号和加号、文字里的音符、变音记号、力度、指法），免得被当成形状相近的别的字形。
        *range(0xE080, 0xE0A0), *range(0xE1D0, 0xE1F0), *range(0xE260, 0xE280), *range(0xE520, 0xE550), *range(0xED10, 0xED30),
    }
)
# 形状一样、只能按位置分的：全休止挂在线下、二分休止坐在线上；附点、跳音、反复点都是圆点。
_WHOLE_REST, _HALF_REST = 0xE4E3, 0xE4E4
_STACCATO = 0xE4A2
_ROUND = (ref._DOT, ref._REPEAT_DOT, _STACCATO, 0xE4A3)


def outline_glyphs(drawings: list[dict]) -> tuple[list, list[dict]]:
    """从填充路径里认出音乐符号。返回 (认出的字形, 去掉这些路径后剩下的线条)。没有字体文件时什么都不认。"""
    templates = _templates()
    if not templates:
        return [], drawings
    lines = ref._rows(drawings)
    found, rest = [], []  # found: (码位, 外框)
    for drawing in drawings:
        hit = _match(drawing, templates) if "f" in drawing["type"] else None
        if hit is not None and hit[0] in (_WHOLE_REST, _HALF_REST):
            hit = _bar_rest(hit[1], lines, templates[_WHOLE_REST][0])
        if hit is None:
            rest.append(drawing)
        else:
            found.append(hit)
    bodies = [box for code, box in found if code in ref._HEADS or code in ref._RESTS]
    rounds = [box for code, box in found if code in _ROUND]
    glyphs = [_glyph(_round_code(box, bodies, rounds) if code in _ROUND else code, box, templates) for code, box in found]
    return glyphs, rest


def _bar_rest(box, lines, tbox):
    """实心小方块：正常字号（宽、高都对得上）、上沿贴着谱线的是全休止（挂在线下），下沿贴着的是二分休止（坐在线上）。
    别的是短符杠之类：符杠也会正好坐在谱线上，但比休止符薄。"""
    sizes = ((box[2] - box[0]) / (tbox[2] - tbox[0]), (box[3] - box[1]) / (tbox[3] - tbox[1]))
    if any(abs(math.log(size / _EM)) > 0.06 for size in sizes):
        return None
    top, bottom = (any(abs(y - edge) < 0.3 for y in lines) for edge in (box[1], box[3]))
    return (_WHOLE_REST, box) if top else (_HALF_REST, box) if bottom else None


def _round_code(box, bodies, rounds) -> int:
    """圆点：正对一个符头上方或下方的是跳音；在符头、休止符右边差不多高的是附点；同一竖线上隔一到两个线距（TAB 线距更宽）成对的是反复点；其余是跳音。"""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    # 先看跳音：后一个音的跳音点可能正好落在前一个音符头右边、差不多高的地方。
    if any(abs((b[0] + b[2]) / 2 - cx) < (b[2] - b[0]) / 2 and 0 < max(b[1] - cy, cy - b[3]) < 2 * ref._GP_GAP for b in bodies):
        return _STACCATO
    if any(b[2] - 0.5 < box[0] < b[2] + 8 and b[1] - 2 < cy < b[3] + 2 for b in bodies):
        return ref._DOT
    if any(o is not box and abs((o[0] + o[2]) / 2 - cx) < 0.5 and 3.5 < abs((o[1] + o[3]) / 2 - cy) < 14 for o in rounds):
        return ref._REPEAT_DOT
    return _STACCATO


def _glyph(code: int, box, templates):
    """按模板外框把候选外框换回字号和原点；字形的框和 GP 导出的文字一样：左边是原点，宽是字宽，高是一个字号。"""
    tbox, _, advance = templates[code]
    width, height = box[2] - box[0], box[3] - box[1]
    size = (width / (tbox[2] - tbox[0]) + height / (tbox[3] - tbox[1])) / 2
    ox, oy = box[0] - size * tbox[0], box[1] - size * tbox[1]
    return ref._Glyph(code, chr(code), "Bravura", size, ox, oy - size / 2, ox + advance * size, oy + size / 2, ox, oy)


def _match(drawing: dict, templates):
    """路径像哪个字形：返回 (码位, 控制点外框)，都不像返回 None。"""
    points = [p for item in drawing["items"] for p in _points(item)]
    if not points:
        return None
    box = (min(p[0] for p in points), min(p[1] for p in points), max(p[0] for p in points), max(p[1] for p in points))
    width, height = box[2] - box[0], box[3] - box[1]
    if not 0.8 <= max(width, height) <= 30 or min(width, height) < 0.3:
        return None
    mask = None
    scored = []
    for code, (tbox, template_mask, _) in templates.items():
        tw, th = tbox[2] - tbox[0], tbox[3] - tbox[1]
        if abs(math.log((width / height) / (tw / th))) > 0.15:
            continue
        size = (width / tw + height / th) / 2
        if not 0.4 * _EM <= size <= 1.6 * _EM:
            continue
        if mask is None:
            mask = _mask(_polygons(drawing["items"]), box)
        union = np.count_nonzero(mask | template_mask)
        scored.append((np.count_nonzero(mask & template_mask) / union if union else 0.0, size, code))
    best = max((score for score, *_ in scored), default=0.0)
    if best < _MATCH:
        return None
    # 形状差不多的几个，取字号最接近正常字号的（比如跳音点比附点小一号，按附点算字号就偏小）。
    _, _, code = min((entry for entry in scored if entry[0] >= best - 0.03), key=lambda entry: abs(math.log(entry[1] / _EM)))
    return code, box


def _points(item) -> list[tuple[float, float]]:
    kind = item[0]
    if kind == "re":
        rect = item[1]
        return [(rect.x0, rect.y0), (rect.x1, rect.y1)]
    if kind == "qu":
        quad = item[1]
        return [(p.x, p.y) for p in (quad.ul, quad.ur, quad.ll, quad.lr)]
    return [(p.x, p.y) for p in item[1:] if hasattr(p, "x")]


def _polygons(items) -> list[list[tuple[float, float]]]:
    """路径拆成闭合的折线（曲线按 8 段取点）：前一段的终点不是这一段的起点，就是新的一圈。"""
    out: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    for item in items:
        kind = item[0]
        if kind in ("re", "qu"):
            if current:
                out.append(current)
                current = []
            corners = _points(item)
            if kind == "re":
                (a, b), (c, d) = corners
                corners = [(a, b), (c, b), (c, d), (a, d)]
            else:
                corners = [corners[0], corners[1], corners[3], corners[2]]
            out.append(corners)
            continue
        start = (item[1].x, item[1].y)
        if current and math.dist(current[-1], start) > 1e-3:
            out.append(current)
            current = []
        if not current:
            current = [start]
        if kind == "l":
            current.append((item[2].x, item[2].y))
        elif kind == "c":
            current.extend(_bezier(start, (item[2].x, item[2].y), (item[3].x, item[3].y), (item[4].x, item[4].y)))
    if current:
        out.append(current)
    return out


def _bezier(p0, c1, c2, p3) -> list[tuple[float, float]]:
    out = []
    for step in range(1, 9):
        t = step / 8
        u = 1 - t
        out.append(tuple(u**3 * a + 3 * u * u * t * b + 3 * u * t * t * c + t**3 * d for a, b, c, d in zip(p0, c1, c2, p3)))
    return out


def _mask(polygons, box) -> np.ndarray:
    """按外框缩放到 32×32 的格子上填色（奇偶规则：空心符头的洞留空）。"""
    import cv2

    x0, y0, x1, y1 = box
    sx, sy = (_GRID - 1) / max(x1 - x0, 1e-6), (_GRID - 1) / max(y1 - y0, 1e-6)
    shapes = [np.round(np.array([((x - x0) * sx, (y - y0) * sy) for x, y in polygon]) * 16).astype(np.int32) for polygon in polygons if len(polygon) >= 3]
    mask = np.zeros((_GRID, _GRID), np.uint8)
    if shapes:
        cv2.fillPoly(mask, shapes, 1, lineType=cv2.LINE_8, shift=4)
    return mask.astype(bool)


@functools.cache
def _templates() -> dict[int, tuple[tuple[float, float, float, float], np.ndarray, float]]:
    """Bravura 里要认的字形：码位 → (控制点外框（em，y 朝下，原点是字形原点）, 填色格子, 字宽 em)。"""
    import pymupdf

    from video2score import paths

    font_file = paths.ALPHATAB / "node_modules" / "@coderline" / "alphatab" / "dist" / "font" / "Bravura.otf"
    if not font_file.is_file():
        return {}
    font = pymupdf.Font(fontfile=str(font_file))
    codes = [code for code in _CODES if font.has_glyph(code)]
    with pymupdf.open() as document:
        page = document.new_page(width=10 * sum(font.glyph_advance(code) for code in codes) + 40, height=200)
        page.insert_font(fontname="bravura", fontfile=str(font_file))
        # 一次写完：每次 insert_text 都要把整套字体的字宽算一遍
        page.insert_text((20, 100), "".join(chr(code) for code in codes), fontsize=10, fontname="bravura")
        svg = page.get_svg_image(text_as_path=True)
    paths_by_id = dict(re.findall(r'<path id="([^"]+)" d="([^"]*)"', svg))
    out = {}
    for code_hex, path_id in re.findall(r'<use data-text="&#x([0-9a-fA-F]+);" xlink:href="#([^"]+)"', svg):
        polygons, points = _svg_path(paths_by_id.get(path_id, ""))
        if not points:
            continue
        box = (min(p[0] for p in points), min(p[1] for p in points), max(p[0] for p in points), max(p[1] for p in points))
        code = int(code_hex, 16)
        mask = _mask(polygons, box)
        if mask.mean() > 0.95 and code not in (_WHOLE_REST, _HALF_REST):
            continue  # 光是个实心长方形的（比如拍号的横杠）和符杠分不开，不认
        out[code] = (box, mask, font.glyph_advance(code))
    return out


def _svg_path(d: str) -> tuple[list[list[tuple[float, float]]], list[tuple[float, float]]]:
    """MuPDF 写出的字形路径（M、L、H、V、C、Z，绝对坐标，y 朝上）→ (折线, 全部控制点)，y 翻成朝下。"""
    tokens = re.findall(r"[A-Za-z]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", d)
    polygons: list[list[tuple[float, float]]] = []
    points: list[tuple[float, float]] = []
    current: list[tuple[float, float]] = []
    command = ""
    index = 0

    def take() -> tuple[float, float]:
        nonlocal index
        point = (float(tokens[index]), -float(tokens[index + 1]))
        index += 2
        points.append(point)
        return point

    while index < len(tokens):
        if tokens[index].isalpha():
            command = tokens[index]
            index += 1
            if command in "Zz":
                if current:
                    polygons.append(current)
                current = []
                continue
        if command == "M":
            if current:
                polygons.append(current)
            current = [take()]
            command = "L"  # M 后面接着的坐标按 L 算
        elif command == "L":
            current.append(take())
        elif command == "C":
            c1, c2, p3 = take(), take(), take()
            current.extend(_bezier(current[-1], c1, c2, p3))
        elif command in "HV":
            value = float(tokens[index])
            index += 1
            point = (value, current[-1][1]) if command == "H" else (current[-1][0], -value)
            points.append(point)
            current.append(point)
        else:
            raise ValueError(f"字形路径里有没处理的命令 {command}")
    if current:
        polygons.append(current)
    return polygons, points

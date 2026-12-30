"""Vector scores whose music symbols were converted to outlined (filled) paths: match each path shape against Bravura glyph outlines to recover SMuFL glyphs.

Some PDF printers/exporters convert music fonts to vector outlines while keeping regular text (frets, measure numbers) as text. Because reference.py only reads music glyphs from text spans,
this module recognizes outlined paths back into glyphs, adds them to the glyph table, and removes those paths from vector drawings so they are not mistaken for beams, barlines, or slurs.

Method: rasterize each candidate path and template into a shared bounding-box grid and compare IoU (intersection / union).
Bounding boxes are computed identically from control points for both templates and candidates, differing only by scale and translation, so font size and origin can be inverted directly from the box.
Font size is evaluated against the normalized score scale (4.25 pt staff space): 1 em equals 4 staff spaces in SMuFL.
"""

from __future__ import annotations

import functools
import math
import re

import numpy as np

from video2score import reference as ref

_GRID = 32
_MATCH = 0.8  # Minimum IoU required for a match
_EM = 4 * ref._GP_GAP  # Standard font size: 1 em = 4 staff spaces
_CODES = sorted(
    {
        *ref._HEADS, *ref._RESTS, *ref._FLAGS, ref._DOT, *ref._TIME_DIGITS, *ref._CLEFS, *ref._TAB_CLEFS,
        ref._FLAT, ref._NATURAL, ref._SHARP, *ref._ARTICULATIONS, ref._REPEAT_DOT, *ref._VIBRATO, ref._BEND_ARROW,
        *ref._TEMPO_NOTES, *range(ref._STRING_1, ref._STRING_1 + 7),
        # Also recognize common non-essential symbols (time-sig parens/plus, inline notes, accidentals, dynamics, fingerings) so they are not misclassified as similar shapes.
        *range(0xE080, 0xE0A0), *range(0xE1D0, 0xE1F0), *range(0xE260, 0xE280), *range(0xE520, 0xE550), *range(0xED10, 0xED30),
    }
)
# Identical shapes distinguished only by position: whole rest hangs below a line, half rest sits on a line; dot, staccato, and repeat dot are all circles.
_WHOLE_REST, _HALF_REST = 0xE4E3, 0xE4E4
_STACCATO = 0xE4A2
_ROUND = (ref._DOT, ref._REPEAT_DOT, _STACCATO, 0xE4A3)


def outline_glyphs(drawings: list[dict]) -> tuple[list, list[dict]]:
    """Recognize music symbols from filled paths. Returns (recognized glyphs, remaining drawings). Returns nothing if the font file is missing."""
    templates = _templates()
    if not templates:
        return [], drawings
    lines = ref._rows(drawings)
    found, rest = [], []  # found: (codepoint, bounding box)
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
    """Solid small rectangle: at normal font size (matching width and height), top edge on a staff line is a whole rest (hanging below), bottom edge on a staff line is a half rest (sitting on top).
    Otherwise it is something like a short beam (beams can also sit on a staff line, but are thinner than rests)."""
    sizes = ((box[2] - box[0]) / (tbox[2] - tbox[0]), (box[3] - box[1]) / (tbox[3] - tbox[1]))
    if any(abs(math.log(size / _EM)) > 0.06 for size in sizes):
        return None
    top, bottom = (any(abs(y - edge) < 0.3 for y in lines) for edge in (box[1], box[3]))
    return (_WHOLE_REST, box) if top else (_HALF_REST, box) if bottom else None


def _round_code(box, bodies, rounds) -> int:
    """Circular dots: directly above/below a notehead is staccato; to the right of a notehead/rest at similar height is an augmentation dot; vertically paired 1-2 staff spaces apart (wider on TAB) are repeat dots; otherwise staccato."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    # Check staccato first: the next note's staccato dot can sit just to the right of the previous notehead at a similar height.
    if any(abs((b[0] + b[2]) / 2 - cx) < (b[2] - b[0]) / 2 and 0 < max(b[1] - cy, cy - b[3]) < 2 * ref._GP_GAP for b in bodies):
        return _STACCATO
    if any(b[2] - 0.5 < box[0] < b[2] + 8 and b[1] - 2 < cy < b[3] + 2 for b in bodies):
        return ref._DOT
    if any(o is not box and abs((o[0] + o[2]) / 2 - cx) < 0.5 and 3.5 < abs((o[1] + o[3]) / 2 - cy) < 14 for o in rounds):
        return ref._REPEAT_DOT
    return _STACCATO


def _glyph(code: int, box, templates):
    """Invert font size and origin from the candidate and template boxes; produce a glyph box matching GP text output (left=origin, width=advance, height=size)."""
    tbox, _, advance = templates[code]
    width, height = box[2] - box[0], box[3] - box[1]
    size = (width / (tbox[2] - tbox[0]) + height / (tbox[3] - tbox[1])) / 2
    ox, oy = box[0] - size * tbox[0], box[1] - size * tbox[1]
    return ref._Glyph(code, chr(code), "Bravura", size, ox, oy - size / 2, ox + advance * size, oy + size / 2, ox, oy)


def _match(drawing: dict, templates):
    """Identify which glyph a path resembles: return (codepoint, control-point box), or None if no match."""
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
    # Among near-tied shapes, prefer the one whose implied size is closest to standard _EM (e.g., staccato is smaller than a dot, so treating it as a dot implies an undersized font).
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
    """Convert path items into closed polylines (sampling curves into 8 segments): a gap between consecutive endpoints starts a new contour."""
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
    """Scale polygons by box onto a 32x32 grid and rasterize with even-odd fill (leaving hollow notehead interiors empty)."""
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
    """Bravura glyph templates: codepoint -> (control-point box in em with y-down from glyph origin, raster mask, advance width in em)."""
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
        # Insert all glyphs in one call: each insert_text recomputes widths for the entire font.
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
            continue  # Pure solid rectangles (e.g. time-sig slashes/bars) are indistinguishable from beams; skip.
        out[code] = (box, mask, font.glyph_advance(code))
    return out


def _svg_path(d: str) -> tuple[list[list[tuple[float, float]]], list[tuple[float, float]]]:
    """Parse MuPDF SVG glyph path (M, L, H, V, C, Z; absolute coords, y-up) into (polylines, all control points) with y flipped downward."""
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
            command = "L"  # Subsequent coordinate pairs after M are implicit L commands.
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

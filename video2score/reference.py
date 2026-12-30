"""Read vector PDF scores exported by notation software (Guitar Pro, MuseScore), also used as ground-truth references.

In vector PDFs:
- Noteheads, rests, flags, dots, and time signatures use SMuFL music fonts (Bravura, Leland) mapped to Private Use Area code points;
- TAB frets are regular text (parentheses indicate tied notes);
- Staff lines are long horizontal strokes, barlines are thin filled rectangles or vertical lines thicker than stems, stems are single vertical lines, and beams are narrow filled quadrilaterals;
- Tuplet "3" digits are italic text; multirest measure counts are large time-signature digits printed above or below the staff.

Thresholds are tuned to Guitar Pro's default export (4.25 pt staff spacing); other scales are normalized to that spacing before reading.
This is sufficient to recover every event in every measure: duration, rest flag, and TAB string/fret positions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from video2score.tabrhythm import Meter

# SMuFL code points.
_X_HEADS = {0xE0A7: Fraction(1), 0xE0A8: Fraction(1, 2), 0xE0A9: Fraction(1, 4)}  # X-shaped dead-note heads
_HEADS = {0xE0A2: Fraction(1), 0xE0A3: Fraction(1, 2), 0xE0A4: Fraction(1, 4), **_X_HEADS}
_RESTS = {
    0xE4E3: Fraction(1),
    0xE4E4: Fraction(1, 2),
    0xE4E5: Fraction(1, 4),
    0xE4E6: Fraction(1, 8),
    0xE4E7: Fraction(1, 16),
    0xE4E8: Fraction(1, 32),
}
_FLAGS = {0xE240: 1, 0xE241: 1, 0xE242: 2, 0xE243: 2, 0xE244: 3, 0xE245: 3}
_DOT = 0xE1E7
_TIME_DIGITS = range(0xE080, 0xE08A)
_CLEFS = {0xE050, 0xE052, 0xE062}  # Treble clef, octave-down treble clef, bass clef
_TAB_CLEFS = (0xE06D, 0xE06E)  # 6-string and 4-string TAB clefs
_FLAT, _NATURAL, _SHARP = 0xE260, 0xE261, 0xE262
# Articulations above and below the staff (separate upward/downward code points).
_ARTICULATIONS = {
    0xE4A0: "accent", 0xE4A1: "accent",
    0xE4A2: "staccato", 0xE4A3: "staccato",
    0xE4AC: "strong-accent", 0xE4AD: "strong-accent",
    0xE4C0: "fermata", 0xE4C1: "fermata",
}
_REPEAT_DOT = 0xE044
_VIBRATO = {0xEAB2, *range(0xEAD0, 0xEAF4)}  # Vibrato wave: GP uses U+EAB2; modern SMuFL vibrato glyphs span U+EAD0–EAF3 (same shape is U+EAD8 in newer Bravura)
_BEND_ARROW = 0xEB78
_TEMPO_NOTES = {0xE1D5, 0xECA5}  # Quarter-note glyph before tempo marks (notation and text variants)
_TUPLET_DIGITS = range(0xE880, 0xE88A)  # Tuplet digits
_GP_GAP = 4.25  # Default GP export staff spacing in points; all thresholds are tuned to this
_STRING_1 = 0xE834  # Circled string number 1, followed sequentially by 2, 3, ...
_PITCH_CLASS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_FRACTIONS = {"¼": 0.25, "½": 0.5, "¾": 0.75}


@dataclass
class RefFret:
    string: int
    fret: int | None  # None represents a dead note (X)
    paren: bool = False


@dataclass
class RefEvent:
    x: float
    duration: Fraction
    rest: bool = False
    dots: int = 0
    tuplet: Fraction | None = None
    frets: list[RefFret] = field(default_factory=list)
    # Playing techniques: slide-start, slide-stop, scoop, doit, falloff, hammer, pull, staccato, tie-start, tie-stop;
    # `dead` marks an X-notehead on the standard staff (some software still prints a fret number on TAB instead of X).
    marks: set[str] = field(default_factory=set)
    # Number of immediately preceding grace notes (grace notes are not standalone events and take no beat duration).
    graces: int = 0
    # TAB frets of preceding grace notes when reading PDFs (one per grace note).
    grace_frets: list[RefFret] = field(default_factory=list)
    grace_x: float = 0.0  # X-coordinate of the last grace note
    grace_marks: set[str] = field(default_factory=set)  # Techniques on grace notes (e.g., hammer-on/pull-off into the main note)
    staff_y: float | None = None  # Notehead offset from the top staff line in staff spaces (used to infer tuning when omitted)


@dataclass
class RefMeasure:
    number: int
    page: int
    events: list[RefEvent]
    meter: Fraction | None = None
    # Multirest span: number of measures represented by this bar.
    count: int = 1
    # Key signature (positive for sharps, negative for flats) and tempo (quarter notes per minute), set only on printed bars.
    key: int | None = None
    tempo: float | None = None
    # Number of TAB strings (populated when reading PDFs; 0 if no TAB).
    strings: int = 0
    # Tuning as MIDI pitches (string 1 first); set on measure 1 when reading PDFs, or None if not printed in the header.
    tuning: tuple[int, ...] | None = None
    # Repeat signs (populated when reading PDFs): forward repeat barline on left; total play count on right backward repeat (0 if none).
    repeat_start: bool = False
    repeat_times: int = 0
    # True if a volta/ending bracket ("1.", "2.") is printed above the staff.
    ending: bool = False
    # Measure bounding box (x0, y0, x1, y1) in original PDF coordinates (populated when reading PDFs to crop measure images for vector jobs).
    box: tuple[float, float, float, float] | None = None

    @property
    def total(self) -> Fraction:
        return sum((event.duration for event in self.events), Fraction(0))


@dataclass
class _Glyph:
    code: int
    text: str
    font: str
    size: float
    x0: float
    y0: float
    x1: float
    y1: float
    ox: float
    oy: float
    fret: bool = False  # True if glyph uses the page's TAB fret font (inferred from digits on TAB lines)

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def music(self) -> bool:
        """SMuFL music glyph: Private Use Area code point, independent of font name."""
        return 0xE000 <= self.code <= 0xF8FF


@dataclass
class _Carry:
    """State carried across systems and pages: open slides from the previous line, cautionary end-of-line meters, and start-of-line key signatures."""

    slides: list[RefEvent] = field(default_factory=list)
    meter: Fraction | None = None
    key: int | None = None


@dataclass
class _Staff:
    lines: list[float]
    x0: float
    x1: float

    @property
    def top(self) -> float:
        return self.lines[0]

    @property
    def bottom(self) -> float:
        return self.lines[-1]

    @property
    def gap(self) -> float:
        return (self.lines[-1] - self.lines[0]) / (len(self.lines) - 1)


@dataclass
class _System:
    staff: _Staff | None
    tab: _Staff | None

    @property
    def top(self) -> float:
        return (self.staff or self.tab).top

    @property
    def bottom(self) -> float:
        return (self.tab or self.staff).bottom

    @property
    def x0(self) -> float:
        return (self.staff or self.tab).x0

    @property
    def x1(self) -> float:
        return (self.staff or self.tab).x1


def read_reference(path: Path, expand: bool = True) -> list[RefMeasure]:
    """Read a ground-truth reference score from a GP-exported PDF or MusicXML (.musicxml / .xml, see refxml.py). `expand`: whether to unroll repeats (set False when transcribing as printed)."""
    if Path(path).suffix.lower() in (".musicxml", ".xml"):
        from video2score.refxml import read_musicxml

        return read_musicxml(Path(path), expand)
    import pymupdf

    measures: list[RefMeasure] = []
    carry = _Carry()
    tuning = None
    with pymupdf.open(path) as document:
        for page_number, page in enumerate(document, start=1):
            glyphs, drawings, scale = _page(page)
            measures.extend(_read_page(glyphs, drawings, scale, page_number, measures, carry))
            if page_number == 1 and measures:
                tuning = _tuning(glyphs, max(measure.strings for measure in measures))
    if measures:
        measures[0].tuning = tuning
    # The tied continuation note often omits fret digits on TAB: copy frets from the preceding note with `paren=True`.
    previous: RefEvent | None = None
    for measure in measures:
        for event in measure.events:
            if event.rest:
                previous = None
                continue
            if not event.frets and previous is not None:
                event.frets = [RefFret(fret.string, fret.fret, True) for fret in previous.frets]
            previous = event
    # Multirest: a bar containing no sounding notes whose successor's measure number jumps by > 1 represents that many measures.
    for measure, following in zip(measures, measures[1:]):
        gap = following.number - measure.number
        if gap > 1 and all(event.rest for event in measure.events):
            measure.count = gap
            measure.events = []
    return _played(measures) if expand else measures


def _played(measures: list[RefMeasure]) -> list[RefMeasure]:
    """Unroll repeat sections into performance order and renumber continuously from the first measure (matching MusicXML references and unrolled video scores).

    shortcut: does not handle volta jumps or D.S./D.C. yet; add when such scores are encountered."""
    if not any(measure.repeat_times for measure in measures):
        return measures
    import copy

    order: list[RefMeasure] = []
    start = 0
    jumped: dict[int, int] = {}
    seen: set[int] = set()
    index = 0
    while index < len(measures):
        measure = measures[index]
        if measure.repeat_start:
            start = index
        order.append(copy.deepcopy(measure) if index in seen else measure)
        seen.add(index)
        if measure.repeat_times and jumped.get(index, 0) < measure.repeat_times - 1:
            jumped[index] = jumped.get(index, 0) + 1
            index = start
            continue
        if measure.repeat_times:
            start = index + 1
        index += 1
    number = order[0].number
    for measure in order:
        measure.number = number
        number += measure.count
    return order


def _page(page) -> tuple[list[_Glyph], list[dict], float]:
    """Extract a page's glyphs and vector drawings normalized to default GP scale. Returns (glyphs, drawings, scale)."""
    glyphs = _glyphs(page)
    drawings = page.get_drawings()
    scale = _scale(drawings)
    if scale != 1.0:
        glyphs, drawings = _rescaled(glyphs, drawings, 1.0 / scale)
    if not any(g.music for g in glyphs):
        # Music symbols were exported as outlined paths: recognize them back into glyphs and remove those paths from drawings.
        from video2score.outline import outline_glyphs

        found, drawings = outline_glyphs(drawings)
        glyphs += found
    return glyphs, drawings, scale


def _scale(drawings) -> float:
    """Ratio of the page's staff spacing to 4.25 pt. Among sets of 5 evenly spaced long lines, the smallest gap is the standard staff (TAB spacing is ~1.5x larger). Within 3% snaps to 1.0 for native GP exports."""
    ys = sorted(_rows(drawings))
    gaps = []
    for index in range(len(ys) - 4):
        steps = [b - a for a, b in zip(ys[index : index + 4], ys[index + 1 : index + 5])]
        if min(steps) > 1 and max(steps) - min(steps) < 0.07 * max(steps):
            gaps.append(sum(steps) / 4)
    if not gaps:
        return 1.0
    scale = min(gaps) / _GP_GAP
    return 1.0 if abs(scale - 1) <= 0.03 else scale


def _rescaled(glyphs: list[_Glyph], drawings: list[dict], factor: float) -> tuple[list[_Glyph], list[dict]]:
    import dataclasses

    import pymupdf

    matrix = pymupdf.Matrix(factor, factor)
    glyphs = [
        dataclasses.replace(g, size=g.size * factor, x0=g.x0 * factor, y0=g.y0 * factor, x1=g.x1 * factor, y1=g.y1 * factor, ox=g.ox * factor, oy=g.oy * factor)
        for g in glyphs
    ]
    shapes = (pymupdf.Point, pymupdf.Rect, pymupdf.Quad)
    out = []
    for drawing in drawings:
        drawing = dict(drawing)
        drawing["items"] = [tuple(value * matrix if isinstance(value, shapes) else value for value in item) for item in drawing["items"]]
        drawing["rect"] = drawing["rect"] * matrix
        if drawing.get("width"):
            drawing["width"] *= factor
        out.append(drawing)
    return glyphs, out


def _read_page(glyphs: list[_Glyph], drawings: list[dict], scale: float, page_number: int, before: list[RefMeasure], carry: _Carry) -> list[RefMeasure]:
    systems = _systems(drawings)
    _mark_frets(systems, glyphs)
    stems, beams, bars = _strokes(drawings)
    slides = _slide_lines(drawings)
    # Bend curves: stroked cubic Beziers starting at the bent note and ending at the bend arrow.
    curves = [(item[1], item[-1]) for drawing in drawings if drawing["type"] == "s" for item in drawing["items"] if item[0] == "c"]
    # Slur/tie arcs: crescent shapes bounded by two cubic curves, stored as left-to-right endpoint pairs.
    arcs = [
        tuple(sorted((drawing["items"][0][1], drawing["items"][0][4]), key=lambda point: point.x))
        for drawing in drawings
        if "f" in drawing["type"] and "".join(item[0] for item in drawing["items"]) == "cc"
    ]
    hooks = _up_hooks(drawings)
    out: list[RefMeasure] = []
    ceiling = 0.0  # Bottom y of the previous system
    for system in systems:
        edges = _measure_edges(system, bars)
        # Tuplet digits above the staff whose bracket hooks point upward belong to the previous system (some software repeats tuplet numbers under TAB).
        mine = [
            g for g in glyphs
            if not (system.staff is not None and g.y1 < system.staff.top and (g.code in _TUPLET_DIGITS or "Italic" in g.font)
                    and any(abs(x - g.cx) < 40 and abs(y - (g.y0 + g.y1) / 2) < 1.5 for x, y in hooks))
        ]
        row: list[tuple[float, RefMeasure]] = []
        for left, right in zip(edges, edges[1:]):
            if right - left < 8:
                continue
            previous = out[-1] if out else (before[-1] if before else None)
            measure = _read_measure(system, left, right, mine, stems, beams, page_number, previous)
            # Skip non-measure gaps: line-start clef/key header before a forward repeat barline, and end-of-line cautionary time signatures (ink sits right against the right barline).
            # Truly blank empty bars (where software omits whole rests) still have an empty full-bar span and are kept.
            ink = max((g.x1 for g in mine if g.music and g.code != _REPEAT_DOT and left <= g.cx <= right and system.top - 24 <= (g.y0 + g.y1) / 2 <= system.bottom + 12), default=left)
            if system.staff is not None and not measure.events and measure.count == 1 and right - ink < 3 * _GP_GAP:
                carry.meter = measure.meter or carry.meter
                carry.key = carry.key if measure.key is None else measure.key
                continue
            if measure.meter is None:
                measure.meter = carry.meter
            if measure.key is None:
                measure.key = carry.key
            carry.meter = carry.key = None
            out.append(measure)
            row.append((left, measure))
        if row:
            _system_marks(system, row, glyphs, slides, curves, arcs, carry, ceiling)
        ceiling = system.bottom
    if scale != 1.0:
        for measure in out:
            measure.box = tuple(value * scale for value in measure.box)  # Store in original PDF coordinates for cropping measure images
    return out


def _glyphs(page) -> list[_Glyph]:
    found: list[_Glyph] = []
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                # Some PDFs omit Italic/Bold from the font name (using numeric IDs); append from span flags so downstream checks use `font` uniformly.
                font = span["font"]
                font += ",Italic" if span["flags"] & 2 and "Italic" not in font else ""
                font += ",Bold" if span["flags"] & 16 and "Bold" not in font else ""
                for char in span["chars"]:
                    text = char["c"]
                    if not text.strip():
                        continue
                    x0, y0, x1, y1 = char["bbox"]
                    ox, oy = char["origin"]
                    found.append(_Glyph(ord(text), text, font, float(span["size"]), x0, y0, x1, y1, ox, oy))
    return found


def _rows(drawings) -> dict[float, list[float]]:
    """Candidate staff lines: merge solid stroked horizontal segments by y into `y -> [min_x, max_x, total_len, max_seg_len]`.

    Short ledger lines share the same spacing and would inflate a 5-line staff to 6–7 lines, so require either long cumulative length (GP full-system lines)
    or a single segment >= 30 pt (MuseScore per-bar lines, where the final page may have only one bar). Excludes thick lines (multirest bars), dashed lines (P.M. extensions), and filled shapes (beams)."""
    rows: dict[float, list[float]] = {}
    for drawing in drawings:
        if "s" not in drawing["type"] or (drawing.get("width") or 0) >= 2 or _dashed(drawing):
            continue
        for item in drawing["items"]:
            if item[0] != "l":
                continue
            a, b = item[1], item[2]
            if abs(a.y - b.y) > 0.01 or abs(a.x - b.x) < 3:
                continue
            key = round(a.y, 1)
            span = rows.setdefault(key, [min(a.x, b.x), max(a.x, b.x), 0.0, 0.0])
            span[0], span[1] = min(span[0], a.x, b.x), max(span[1], a.x, b.x)
            span[2] += abs(a.x - b.x)
            span[3] = max(span[3], abs(a.x - b.x))
    return {y: span for y, span in rows.items() if span[2] >= 100 or span[3] >= 30}


def _dashed(drawing) -> bool:
    return (drawing.get("dashes") or "[] 0").replace(" ", "") != "[]0"


def _mark_frets(systems: list[_System], glyphs: list[_Glyph]) -> None:
    """Identify the TAB fret font as the most common font among digits sitting on TAB lines (Arial/Avenir in GP, FreeSans in MuseScore); other fonts are measure numbers, techniques, or tempo."""
    from collections import Counter

    fonts = Counter(
        g.font
        for g in glyphs
        if not g.music and g.text.isdigit()
        and any(s.tab is not None and s.tab.top - 3 <= (g.y0 + g.y1) / 2 <= s.tab.bottom + 3 and s.x0 - 1 <= g.cx <= s.x1 + 1 for s in systems)
    )
    if fonts:
        font = fonts.most_common(1)[0][0]
        for g in glyphs:
            g.fret = not g.music and g.font == font


def _systems(drawings) -> list[_System]:
    """Group horizontal staff lines into systems: 5 evenly spaced lines are a standard staff; 4–7 wider-spaced lines are a TAB staff."""
    rows = _rows(drawings)
    ys = sorted(rows)
    # Starting from each line, find the longest evenly spaced run (3–9 pt gap); runs of >= 4 lines form a staff.
    groups: list[list[float]] = []
    index = 0
    while index < len(ys):
        best: list[float] = [ys[index]]
        for following in ys[index + 1 :]:
            gap = following - ys[index]
            if gap > 9:
                break
            if gap < 3:
                continue
            run = [ys[index], following]
            for y in ys:
                if y > run[-1] and abs((y - run[-1]) - gap) < 0.3:
                    run.append(y)
                elif y > run[-1] + gap + 0.3:
                    break
            if len(run) > len(best):
                best = run
        if len(best) > 5 and best[1] - best[0] < 5.5:
            # Extra evenly spaced line from dense ledger lines above/below a 5-line staff: keep the 5 consecutive lines with greatest total length.
            start = max(range(len(best) - 4), key=lambda i: sum(rows[y][2] for y in best[i : i + 5]))
            best = best[start : start + 5]
        if len(best) >= 4:
            groups.append(best)
            index = ys.index(best[-1]) + 1
        else:
            index += 1
    staves = [
        _Staff(group, min(rows[y][0] for y in group), max(rows[y][1] for y in group))
        for group in groups
        if len(group) >= 4
    ]
    systems: list[_System] = []
    index = 0
    while index < len(staves):
        staff = staves[index]
        if len(staff.lines) == 5 and staff.gap < 5.5:
            following = staves[index + 1] if index + 1 < len(staves) else None
            if following is not None and following.gap >= 5.5 and following.top - staff.bottom < 60:
                systems.append(_System(staff, following))
                index += 2
                continue
            systems.append(_System(staff, None))
        else:
            systems.append(_System(None, staff))
        index += 1
    return systems


def _strokes(drawings):
    stems: list[tuple[float, float, float]] = []
    beams: list[tuple[float, float, float, float]] = []
    bars: list[tuple[float, float, float]] = []
    for drawing in drawings:
        items = drawing["items"]
        rect = drawing["rect"]
        if drawing["type"] == "s" and len(items) == 1 and items[0][0] == "l":
            a, b = items[0][1], items[0][2]
            if abs(a.x - b.x) < 0.05 and abs(a.y - b.y) > 3:
                # Dashed lines are dashed barlines; thin solid strokes (~0.5 pt) are stems, thick ones are barlines (MuseScore style).
                dashed = _dashed(drawing)
                thick = (drawing.get("width") or 0) >= 0.65
                (bars if dashed or thick else stems).append((a.x, min(a.y, b.y), max(a.y, b.y)))
        elif drawing["type"] == "f" and len(items) == 1 and items[0][0] == "re":
            if rect.width < 1.6 and rect.height > 8:
                bars.append(((rect.x0 + rect.x1) / 2.0, rect.y0, rect.y1))
        elif drawing["type"] == "f" and 3 <= len(items) <= 4 and all(item[0] == "l" for item in items):
            # Beam polygon: 4 explicit edges, or 3 edges with implicit closing edge.
            points = list({(round(p.x, 3), round(p.y, 3)): p for item in items for p in item[1:3]}.values())
            left = min(points, key=lambda point: point.x)
            right = max(points, key=lambda point: point.x)
            if right.x - left.x > 2:
                # Top-edge endpoints: (left_x, left_y, right_x, right_y).
                top_left = min((p for p in points if abs(p.x - left.x) < 0.01), key=lambda p: p.y)
                top_right = min((p for p in points if abs(p.x - right.x) < 0.01), key=lambda p: p.y)
                beams.append((top_left.x, top_left.y, top_right.x, top_right.y))
    return stems, beams, bars


def _up_hooks(drawings) -> list[tuple[float, float]]:
    """Upward-pointing hooks on tuplet brackets: `(x, horizontal_line_y)`. Brackets are drawn as a single polyline with end hooks pointing toward the notes they govern."""
    hooks = []
    for drawing in drawings:
        items = drawing["items"]
        if drawing["type"] != "s" or len(items) < 2 or any(item[0] != "l" for item in items):
            continue
        rows = [item[1].y for item in items if abs(item[1].y - item[2].y) < 0.05 and abs(item[1].x - item[2].x) > 3]
        for _, a, b in items:
            top, bottom = sorted((a, b), key=lambda point: point.y)
            if abs(a.x - b.x) < 0.05 and 1 < bottom.y - top.y < 6 and any(abs(bottom.y - y) < 0.1 for y in rows):
                hooks.append((a.x, bottom.y))
    return hooks


def _measure_edges(system: _System, bars) -> list[float]:
    # Barlines span from the top to the bottom line of a staff; ignore short end-ticks on multirest bars.
    xs = sorted(
        x
        for x, y0, y1 in bars
        if system.x0 - 1 <= x <= system.x1 + 1
        and any(
            y0 <= part.top + 0.5 and y1 >= part.bottom - 0.5 for part in (system.staff, system.tab) if part is not None
        )
    )
    edges: list[float] = []
    for x in [system.x0] + xs + [system.x1]:
        if edges and x - edges[-1] < 4:
            # Double or final barlines: merge adjacent lines and keep the rightmost x as the boundary.
            edges[-1] = x
            continue
        edges.append(x)
    return edges


def _read_measure(system, left, right, glyphs, stems, beams, page_number, previous) -> RefMeasure:
    staff, tab = system.staff, system.tab
    top = system.top - 24  # Include high ledger-line noteheads above the staff
    inside = [g for g in glyphs if left - 0.5 <= g.cx <= right + 0.5 and top <= (g.y0 + g.y1) / 2 <= system.bottom + 12]
    number = _number(glyphs, system, left)
    if number is None:
        number = previous.number + previous.count if previous else 1
    measure = RefMeasure(number, page_number, [], strings=len(tab.lines) if tab is not None else 0, box=(left, top, right, system.bottom + 12))
    bravura = [g for g in inside if g.music]
    if staff is not None and tab is not None:
        # Some software duplicates rests on TAB: keep only those on the standard staff.
        floor = (staff.bottom + tab.top) / 2.0
        bravura = [g for g in bravura if not (g.code in _RESTS and g.oy > floor)]
    if staff is not None:
        # Time signature: digits inside the staff (baselines on lines 2 and 4); multirest count: large digits above the staff (or between staff and TAB).
        time = [g for g in bravura if g.code in _TIME_DIGITS and staff.top - 1 <= g.oy <= staff.bottom + 1]
        above = [
            g for g in bravura
            if g.code in _TIME_DIGITS and (g.oy < staff.top - 1 or (tab is not None and staff.bottom + 1 < g.oy < tab.top - 1))
        ]
        if time:
            middle = (staff.top + staff.bottom) / 2.0
            upper = "".join(str(g.code - 0xE080) for g in sorted(time, key=lambda g: g.x0) if g.oy <= middle + 0.5)
            lower = "".join(str(g.code - 0xE080) for g in sorted(time, key=lambda g: g.x0) if g.oy > middle + 0.5)
            if upper and lower:
                measure.meter = Meter(int(upper), int(lower))  # Avoid Fraction, which reduces 6/8 to 3/4
        if above:
            measure.count = int("".join(str(g.code - 0xE080) for g in sorted(above, key=lambda g: g.x0)))
        upper = inside if tab is None else [g for g in inside if (g.y0 + g.y1) / 2 < tab.top]  # Ignore duplicate tuplet digits printed below TAB
        measure.events, graces = _staff_events(staff, bravura, upper, stems, beams, left, right)
        measure.key = _key(staff, bravura, left)
    else:
        graces = []
    frets = _frets(tab, inside) if tab is not None else []
    small = _frets(tab, inside, grace=True) if tab is not None and graces else []
    for event in measure.events:
        if event.rest:
            continue
        event.frets = [fret for x, fret in frets if abs(x - event.x) < 3.5]
    # Attach each grace note to the main note immediately following it.
    for x in graces:
        owner = next((event for event in measure.events if event.x > x), None)
        if owner is not None:
            owner.graces += 1
            owner.grace_x = x
            # Small TAB fret digits may not align vertically with the grace notehead (some software places them right next to the main note): assign each small fret between the previous and main note to its nearest grace note.
            since = max((event.x for event in measure.events if event.x < x), default=left)
            mine = [other for other in graces if since < other < owner.x]
            owner.grace_frets.extend(fret for fx, fret in small if since < fx < owner.x and min(mine, key=lambda other: abs(fx - other)) == x)
    if measure.count > 1:
        measure.events = []
    # Repeat barlines: pair of dots inside the barline; backward repeat defaults to 2x unless a bold "3x" label appears above it.
    # Back-to-back repeats (:||:) merge three lines into the rightmost edge, so the left-side dots sit further back from `right`.
    dots = [g.cx for g in bravura if g.code == _REPEAT_DOT]
    measure.repeat_start = any(left < x < left + 6 for x in dots)
    if any(right - 11 < x < right for x in dots):
        times = "".join(g.text for g in sorted(glyphs, key=lambda g: g.x0) if "Bold" in g.font and right - 15 < g.x0 < right + 8 and g.oy < system.top and system.top - g.oy < 25 and (g.text.isdigit() or g.text == "x"))
        measure.repeat_times = int(times[:-1]) if times.endswith("x") and times[:-1].isdigit() else 2
    return measure


def _number(glyphs, system, left) -> int | None:
    """Measure number: small non-fret digits above the staff near the left barline (italic digits must be < 7 pt since larger italics are tuplet numbers).

    On line-start measures the left edge precedes the clef and the number is printed after the clef, so only the leading digit needs to fall in `[left - 10, left + 60]` and adjacent digits chain onto it.
    """
    digits = sorted(
        (
            g
            for g in glyphs
            if not g.music and not g.fret and "Bold" not in g.font and ("Italic" not in g.font or g.size < 7)
            and g.text.isdigit() and g.size < 8
            and system.top - 10 < g.y1 <= system.top + 0.5
        ),
        key=lambda g: g.x0,
    )
    starts = [g for g in digits if left - 10 <= g.x0 <= left + 60]
    if not starts:
        return None
    chain = [starts[0]]
    for g in digits:
        if g.x0 > chain[-1].x0 and g.x0 - chain[-1].x1 < 1.0 and abs(g.y1 - chain[-1].y1) < 1:
            chain.append(g)
    return int("".join(g.text for g in chain))


def _staff_events(staff, bravura, inside, stems, beams, left, right) -> tuple[list[RefEvent], list[float]]:
    """Read standard-staff events plus x-coordinates of grace-note heads (smaller noteheads with zero beat duration)."""
    heads = [g for g in bravura if g.code in _HEADS]
    full = max(g.size for g in heads) if heads else 0
    graces = sorted(g.cx for g in heads if g.size < 0.9 * full)
    heads = [g for g in heads if g.size >= 0.9 * full]
    flags = [g for g in bravura if g.code in _FLAGS]
    dots = [g for g in bravura if g.code == _DOT]
    events: list[RefEvent] = []
    used_stems: dict[int, RefEvent] = {}
    for head in sorted(heads, key=lambda g: g.x0):
        y = head.oy
        # Stems attach to the left (stem-down) or right (stem-up) edge of the head; in tight spacing pick the closest stem.
        touching = [
            (min(abs(x - head.x0), abs(x - head.x1)), index)
            for index, (x, y0, y1) in enumerate(stems)
            if head.x0 - 0.8 <= x <= head.x1 + 0.8 and y0 - 2 <= y <= y1 + 2 and left <= x <= right
        ]
        stem_index = min(touching)[1] if touching else None
        if stem_index is not None and stem_index in used_stems:
            continue  # Additional notehead in the same chord
        base = _HEADS[head.code]
        count = 0
        if stem_index is not None and base == Fraction(1, 4):
            x, y0, y1 = stems[stem_index]
            # Multiple chord heads share one stem: the head end is closer to the heads, the opposite end is the free end.
            on = [h.oy for h in heads if h.x0 - 0.8 <= x <= h.x1 + 0.8 and y0 - 2 <= h.oy <= y1 + 2] or [y]
            up = abs(max(on) - y1) < abs(min(on) - y0)
            free = y0 if up else y1
            count = _beams_at(beams, x, free)
            if count == 0:
                # Flags hang on the stem's free end; exclude flags from other staves on the same x (e.g., TAB rhythm stems of the previous system).
                count = max((_FLAGS[g.code] for g in flags if abs(g.ox - x) < 1.5 and abs(g.oy - free) < 1.5 * staff.gap), default=0)
        duration = base / (2**count)
        dot = sum(1 for g in dots if head.x1 - 0.5 < g.x0 < head.x1 + 8 and abs(g.oy - y) < 3.5)
        duration *= Fraction(3, 2) if dot == 1 else Fraction(7, 4) if dot >= 2 else 1
        event = RefEvent(x=head.cx, duration=duration, dots=min(dot, 2), staff_y=(y - staff.top) / staff.gap)
        if head.code in _X_HEADS:
            event.marks.add("dead")
        if stem_index is not None:
            used_stems[stem_index] = event
        events.append(event)
    for rest in (g for g in bravura if g.code in _RESTS):
        duration = _RESTS[rest.code]
        dot = sum(1 for g in dots if rest.x1 - 0.5 < g.x0 < rest.x1 + 6 and abs(g.oy - rest.oy) < 6)
        duration *= Fraction(3, 2) if dot == 1 else Fraction(7, 4) if dot >= 2 else 1
        events.append(RefEvent(x=rest.cx, duration=duration, rest=True, dots=min(dot, 2)))
    events.sort(key=lambda event: event.x)
    # Tuplets: italic 3/5/6 or SMuFL tuplet digits, matched to the nearest `number` unassigned events.
    for g in inside:
        if g.music:
            number = g.code - _TUPLET_DIGITS.start if g.code in _TUPLET_DIGITS else 0
        else:
            number = int(g.text) if "Italic" in g.font and g.text in "356" and g.size >= 7 else 0
        if number in (3, 5, 6):
            normal = 1
            while normal * 2 < number:
                normal *= 2
            candidates = [e for e in events if e.tuplet is None]
            if len(candidates) < number:
                continue
            start = min(
                range(len(candidates) - number + 1),
                key=lambda s: abs(sum(e.x for e in candidates[s : s + number]) / number - g.cx),
            )
            # Tuplet digits sit directly over/under their group; digits outside the group's horizontal span are unrelated (e.g., italic measure numbers).
            if not candidates[start].x - 3 <= g.cx <= candidates[start + number - 1].x + 3:
                continue
            for event in candidates[start : start + number]:
                event.tuplet = Fraction(normal, number)
                event.duration *= event.tuplet
    return events, graces


def _beams_at(beams, x: float, free: float) -> int:
    """Count distinct beam levels crossing vertical line `x` near stem free end `free`."""
    ys = []
    for x0, y0, x1, y1 in beams:
        if not x0 - 0.4 <= x <= x1 + 0.4:
            continue
        y = y0 + (y1 - y0) * ((x - x0) / (x1 - x0) if x1 > x0 else 0)
        if abs(y - free) < 9:
            ys.append(y)
    ys.sort()
    count = 0
    for index, y in enumerate(ys):
        if index == 0 or y - ys[index - 1] > 1.0:
            count += 1
    return count


def _frets(tab: _Staff, inside, grace: bool = False) -> list[tuple[float, RefFret]]:
    """Read TAB frets: concatenate adjacent characters on the same string into one token (parentheses = tie, X = dead note). When `grace=True`, return only smaller grace-note frets."""
    chars = [
        g
        for g in inside
        if g.fret
        and tab.top - 3 <= (g.y0 + g.y1) / 2 <= tab.bottom + 3
        and (g.text.isdigit() or g.text in "()xX")
    ]
    if not chars:
        return []
    full = max(g.size for g in chars)
    chars = [g for g in chars if (g.size < 0.9 * full) == grace]
    chars.sort(key=lambda g: (round((g.y0 + g.y1) / 2), g.x0))
    tokens: list[list[_Glyph]] = []
    for g in chars:
        if tokens:
            last = tokens[-1][-1]
            if abs((last.y0 + last.y1) / 2 - (g.y0 + g.y1) / 2) < 1 and g.x0 - last.x1 < 0.3:  # Characters of one fret touch; even tightly packed distinct notes are >= ~0.7 pt apart
                tokens[-1].append(g)
                continue
        tokens.append([g])
    out: list[tuple[float, RefFret]] = []
    for token in tokens:
        text = "".join(g.text for g in token)
        paren = "(" in text
        core = text.strip("()")
        if not core:
            continue
        y = (token[0].y0 + token[0].y1) / 2
        string = 1 + min(range(len(tab.lines)), key=lambda i: abs(tab.lines[i] - y))
        digits = [g for g in token if g.text.isdigit() or g.text in "xX"]
        x = (digits[0].x0 + digits[-1].x1) / 2
        fret = None if core.lower() == "x" else int(core) if core.isdigit() else None
        out.append((x, RefFret(string, fret, paren)))
    return out


def _ties(staff: _Staff, arcs, heads, sounding: list[RefEvent], system: _System) -> None:
    """Detect ties on the standard staff: a level arc whose endpoints sit next to two consecutive same-pitch noteheads marks the second note `tie-stop`.
    Detected on the staff rather than TAB because some software reprints unparenthesized frets on tied notes; half-arcs at line start tie into the first note of the system."""
    if not heads:
        return

    def at(x: float) -> int | None:
        return next((index for index, event in enumerate(sounding) if abs(event.x - x) < 3), None)

    for a, b in arcs:
        if abs(a.y - b.y) > 0.5 or b.x - a.x < 3 or not system.x0 - 2 <= a.x <= system.x1 + 2:
            continue
        if not staff.top - 4 * staff.gap <= a.y <= staff.bottom + 4 * staff.gap:
            continue
        first = min(heads, key=lambda h: (h.cx - a.x) ** 2 + (h.oy - a.y) ** 2)
        last = min(heads, key=lambda h: (h.cx - b.x) ** 2 + (h.oy - b.y) ** 2)
        if abs(last.cx - b.x) > 10 or abs(last.oy - b.y) > 1.5 * staff.gap:
            continue
        index = at(last.cx)
        if index is None:
            continue
        if first is last:
            tie = index == 0 and a.x < last.cx - 3
        else:
            tie = (
                index > 0
                and at(first.cx) == index - 1
                and abs(first.oy - last.oy) < 0.5
                and abs(first.cx - a.x) <= 10
                and abs(first.oy - a.y) <= 1.5 * staff.gap
            )
        if tie:
            sounding[index].marks.add("tie-stop")


def _legato(tab: _Staff, arcs, sounding: list[RefEvent], system: _System) -> None:
    """Detect hammer-ons and pull-offs drawn with slur arcs alone (without H/P text):
    for each adjacent pair under a TAB arc on the same string, ascending fret = hammer, descending = pull (marked on the earlier note).
    Equal frets are ties (handled on the staff), and pairs starting with a slide are legato slides; both are skipped."""

    def at(x: float) -> int | None:
        return next((index for index, event in enumerate(sounding) if abs(event.x - x) < 3), None)

    def legato(frets, following) -> str | None:
        pairs = [(f.fret, s.fret) for f in frets for s in following.frets if f.string == s.string and None not in (f.fret, s.fret) and f.fret != s.fret]
        return ("hammer" if pairs[0][1] > pairs[0][0] else "pull") if len(pairs) == 1 else None

    for a, b in arcs:
        if not (system.x0 - 2 <= a.x and b.x <= system.x1 + 2 and tab.top - 2 * tab.gap <= min(a.y, b.y) and max(a.y, b.y) <= tab.bottom + tab.gap):
            continue
        start, end = at(a.x), at(b.x)
        if end is None:
            continue
        if start is None:
            # Arc starting from a grace note: first sounding note after `a.x` carries grace frets.
            start = next((index for index, event in enumerate(sounding) if event.x > a.x), None)
            if start is None or start > end or not sounding[start].grace_frets:
                continue
            mark = legato(sounding[start].grace_frets, sounding[start])
            if mark:
                sounding[start].grace_marks.add(mark)
        for first, second in zip(sounding[start:end], sounding[start + 1 : end + 1]):
            mark = None if "slide-start" in first.marks else legato(first.frets, second)
            if mark:
                first.marks.add(mark)


def _slide_lines(drawings) -> list[tuple[float, float, float, float, bool]]:
    """Slide slashes: single stroked diagonal segments or curves (some software draws falloffs as downward arcs) thicker than stems (~0.68 pt). Returns `(left_x, left_y, right_x, right_y, is_curved)`."""
    lines = []
    for drawing in drawings:
        items = drawing["items"]
        if drawing["type"] != "s" or len(items) != 1 or items[0][0] not in "lc":
            continue
        if not 0.6 <= (drawing.get("width") or 0) <= 0.8:
            continue
        a, b = sorted((items[0][1], items[0][-1]), key=lambda point: point.x)
        if b.x - a.x > 1 and abs(b.y - a.y) > 0.5:
            lines.append((a.x, a.y, b.x, b.y, items[0][0] == "c"))
    return lines


def _key(staff: _Staff, bravura, left: float) -> int | None:
    """Key signature: contiguous run of sharps/flats after the clef (line start) or left barline (positive = sharps, negative = flats; leading naturals cancel a previous key).

    A clef with no accidentals indicates C major (0); a mid-line bar with no printed key returns None (inherit previous).
    An accidental sitting immediately before a notehead at the same height is a local accidental, not part of the key signature."""
    clef = next((g for g in bravura if g.code in _CLEFS), None)
    end = clef.x1 if clef is not None else left
    marks = sorted(
        (g for g in bravura if g.code in (_FLAT, _NATURAL, _SHARP) and staff.top - 8 <= g.oy <= staff.bottom + 8 and g.x0 >= end - 1),
        key=lambda g: g.x0,
    )
    chain: list[_Glyph] = []
    for g in marks:
        if g.x0 - (chain[-1].x1 if chain else end) > (1.5 if chain else 6):
            break
        chain.append(g)
    heads = [g for g in bravura if g.code in _HEADS]
    if chain and any(0 <= h.x0 - chain[-1].x1 < 3 and abs(h.oy - chain[-1].oy) < 1 for h in heads):
        chain.pop()
    signs = [g for g in chain if g.code != _NATURAL]
    if not signs:
        return 0 if clef is not None or chain else None
    return len(signs) if signs[0].code == _SHARP else -len(signs)


def _tuning(glyphs, strings: int) -> tuple[int, ...] | None:
    """Header tuning: circled string number followed by '= pitch' (with optional flat/sharp); unlisted strings default to standard tuning."""
    from video2score.tabscore_model import TUNINGS

    standard = TUNINGS.get(strings)
    if standard is None:
        return None
    tuning = list(standard)
    found = False
    for g in glyphs:
        string = g.code - _STRING_1 + 1
        if not g.music or not 1 <= string <= strings:
            continue
        letters = [o for o in glyphs if o.text in _PITCH_CLASS and abs(o.oy - g.oy) < 3 and g.x1 < o.x0 < g.x1 + 20]
        if not letters:
            continue
        letter = min(letters, key=lambda o: o.x0)
        pitch = _PITCH_CLASS[letter.text]
        for o in glyphs:
            if o.code in (_FLAT, _SHARP) and abs(o.oy - letter.oy) < 3 and -0.5 < o.x0 - letter.x1 < 3:
                pitch += 1 if o.code == _SHARP else -1
        # Snap to the octave nearest standard tuning (alternate tunings rarely shift by more than a few semitones).
        base = standard[string - 1]
        tuning[string - 1] = base + (pitch - base + 6) % 12 - 6
        found = True
    return tuple(tuning) if found else None


def _system_marks(system: _System, row: list[tuple[float, RefMeasure]], glyphs, slides, curves, arcs, carry: _Carry, ceiling: float) -> None:
    """Read system-level playing techniques and tempo markings (processed per system because slides can cross barlines)."""
    staff, tab = system.staff, system.tab
    events = [event for _, measure in row for event in measure.events]
    sounding = [event for event in events if not event.rest]
    if carry.slides and sounding:
        sounding[0].marks.add("slide-stop")  # Slide continuing from the end of the previous system
    carry.slides.clear()
    near = [g for g in glyphs if system.x0 - 2 <= g.cx <= system.x1 + 2 and system.top - 30 <= g.oy <= system.bottom + 14]

    def nearest(x: float, pool: list[RefEvent], limit: float = 8) -> RefEvent | None:
        best = min(pool, key=lambda event: abs(event.x - x), default=None)
        return best if best is not None and abs(best.x - x) <= limit else None

    def before(x: float) -> RefEvent | None:
        return next((event for event in reversed(sounding) if event.x < x), None)

    plain = [g for g in near if not g.music and not g.fret and "Bold" not in g.font and "Italic" not in g.font]
    if staff is not None and tab is not None:
        # Hammer-on (H) and pull-off (P): printed above both staff and TAB between two notes, attached to the earlier note.
        # Bass slap (S) and pop (P): printed only above TAB directly over the note.
        over_staff = [g for g in plain if g.text in "HP" and staff.top - 30 <= g.y1 <= staff.top + 1]
        for g in plain:
            if g.text not in "HPS" or not staff.bottom < (g.y0 + g.y1) / 2 < tab.top + 1:
                continue
            legato = g.text != "S" and any(o.text == g.text and abs(o.cx - g.cx) < 1.5 for o in over_staff)
            following = next((event for event in sounding if event.x > g.cx), None)
            if legato and following is not None and following.grace_frets and following.grace_x < g.cx:
                following.grace_marks.add("hammer" if g.text == "H" else "pull")  # Grace note hammering/pulling into the main note
                continue
            owner = before(g.cx) if legato else nearest(g.cx, sounding)
            if owner is not None:
                owner.marks.add(("hammer" if g.text == "H" else "pull") if legato else ("slap" if g.text == "S" else "pop"))
    bravura = [g for g in near if g.music]
    if staff is not None and sounding:
        _ties(staff, arcs, [g for g in bravura if g.code in _HEADS], sounding, system)
    for g in bravura:
        if g.code in _ARTICULATIONS:
            owner = nearest(g.cx, events)
            if owner is not None:
                owner.marks.add(_ARTICULATIONS[g.code])
    # Vibrato: chain of wave glyphs starting above the vibrated note. Adjacent glyphs < 0.3 * font_size apart belong to the same chain (glyph widths vary across fonts).
    waves = sorted((g for g in bravura if g.code in _VIBRATO), key=lambda g: (round(g.oy), g.x0))
    for index, g in enumerate(waves):
        prior = waves[index - 1] if index else None
        if prior is not None and abs(prior.oy - g.oy) < 1 and g.x0 - prior.x0 < 0.3 * g.size:
            continue
        owner = nearest(g.x0, [event for event in sounding if event.x <= g.x0 + 4], limit=12)
        if owner is not None:
            owner.marks.add("vibrato")
    # Bend: curve from the bent note ending at an arrow above TAB labeled with whole-tone bend amount (¼, ½, full, 1½...; multiplied by 2 for MusicXML semitones).
    for g in bravura:
        if g.code != _BEND_ARROW:
            continue
        text = "".join(o.text for o in sorted(plain, key=lambda o: o.x0) if abs(o.cx - g.cx) < 8 and -2 <= g.y0 - o.y1 < 8)
        whole = "".join(char for char in text if char.isdigit())
        amount = 1 if "full" in text else (int(whole) if whole else 0) + sum(_FRACTIONS.get(char, 0) for char in text)
        start = next((a for a, b in curves if abs(b.x - g.cx) < 2 and g.y0 - 1 <= b.y <= g.y1 + 1), None)
        owner = before(start.x + 1) if start is not None else nearest(g.cx, sounding)
        if owner is not None and amount:
            from video2score.refxml import bend_amount

            owner.marks.add(f"bend-{bend_amount(str(amount * 2))}")
    # Tempo: quarter-note glyph plus "= BPM" above the staff (below the previous system), attached to its measure.
    for g in glyphs:
        if g.code not in _TEMPO_NOTES or not (ceiling + 12 < g.oy < system.top and system.x0 - 20 <= g.cx <= system.x1):
            continue
        digits = sorted((o for o in glyphs if not o.music and abs(o.oy - g.oy) < 1 and g.x1 < o.x0 < g.x1 + 40 and o.text.isdigit()), key=lambda o: o.x0)
        if digits:
            owner = next((measure for left, measure in reversed(row) if left <= g.cx), row[0][1])
            owner.tempo = float("".join(o.text for o in digits))
    # Volta/ending bracket: a digit immediately followed by "." above the staff (with no digit after the dot).
    if staff is not None:
        words = [g for g in near if not g.music and g.oy < staff.top]
        for g in words:
            beside = [o for o in words if o.text.isdigit() and abs(o.oy - g.oy) < 1] if g.text == "." else []
            if any(abs(g.x0 - o.x1) < 1.5 for o in beside) and not any(abs(o.x0 - g.x1) < 1.5 for o in beside):
                next((measure for left, measure in reversed(row) if left <= g.cx), row[0][1]).ending = True
    # Slides: diagonal lines on TAB. Long lines connect adjacent notes (carrying across system breaks).
    # Short lines are classified by gaps to fret digits: touching digits on the same string at both ends (~0.7 pt) = note-to-note slide;
    # starting ~2 pt past a note = slide-out (/ doit, \ falloff); otherwise slide-in (/ scoop, \ plop).
    # An "sl." label above TAB explicitly indicates a note-to-note legato slide regardless of spacing.
    if tab is None:
        return
    frets = [g for g in near if not g.music and tab.top - 4 <= (g.y0 + g.y1) / 2 <= tab.bottom + 4 and g.text in "0123456789()X"]
    labels = [g for g in near if not g.music and g.text == "s" and tab.top - 3 * tab.gap < g.oy < tab.top and any(o.text == "l" and abs(o.x0 - g.x1) < 1 and abs(o.oy - g.oy) < 1 for o in near)]
    for x0, y0, x1, y1, _ in slides:
        # Slide-outs on the lowest string can extend below the bottom TAB line.
        if not (system.x0 - 2 <= x0 and x1 <= system.x1 + 2 and tab.top - 4 <= min(y0, y1) and max(y0, y1) <= tab.bottom + max(4, tab.gap)):
            continue
        rising = y1 < y0
        left = before(x0 + 1)
        right = next((event for event in sounding if event.x > x1 - 1), None)
        if x1 - x0 > 6:
            if left is not None:
                left.marks.add("slide-start")
                if right is not None:
                    right.marks.add("slide-stop")
                else:
                    carry.slides.append(left)
            continue
        # Match slide string by midpoint or digit-adjacent endpoint (some slide-outs angle steeply enough that the midpoint falls on a neighboring string).
        def string_at(y: float) -> int:
            return 1 + min(range(len(tab.lines)), key=lambda index: abs(tab.lines[index] - y))

        middle = string_at((y0 + y1) / 2)
        on_left = {fret.string for fret in left.frets} & {middle, string_at(y0)} if left is not None else set()
        on_right = {fret.string for fret in right.frets} & {middle, string_at(y1)} if right is not None else set()
        gap_left = min((x0 - g.x1 for g in frets if g.x1 <= x0 + 1 and g.y0 - 1 <= y0 <= g.y1 + 1), default=float("inf"))
        gap_right = min((g.x0 - x1 for g in frets if g.x0 >= x1 - 1 and g.y0 - 1 <= y1 <= g.y1 + 1), default=float("inf"))
        # Note-to-note slides stay on one string; a curved line bridging two strings is treated as a slide-out from the left note (much more common than slide-in).
        labelled = any(x0 - 3 < g.x0 < x1 + 3 for g in labels)
        if on_left & on_right and (labelled or gap_left < 1.5 and gap_right < 1.5):
            left.marks.add("slide-start")
            right.marks.add("slide-stop")
        elif on_left and (gap_left < 3 or not on_right):
            left.marks.add("doit" if rising else "falloff")
        elif right is not None:
            right.marks.add("scoop" if rising else "plop")
    # Also recognize note-to-note slides drawn only on the standard staff (common across barlines or system breaks):
    # straight diagonals connecting one notehead's right edge to the next notehead's left edge (or the system end).
    # Curved strokes are slide-outs; skip notes already tagged as slide-out/slide-in on TAB.
    heads = [g for g in bravura if g.code in _HEADS] if staff is not None else []
    for x0, y0, x1, y1, curved in slides:
        first = next((h for h in heads if abs(h.x1 - x0) < 2 and abs(h.oy - y0) < staff.gap / 2), None)
        last = next((h for h in heads if abs(h.x0 - x1) < 2 and abs(h.oy - y1) < staff.gap / 2), None)
        left = nearest(first.cx, sounding, 3) if first is not None and not curved else None
        right = nearest(last.cx, sounding, 3) if last is not None else None
        if left is None or left.marks & {"doit", "falloff"}:
            continue
        if right is None and left is sounding[-1] and x1 >= system.x1 - 3:
            left.marks.add("slide-start")
            carry.slides.append(left)
        elif right is not None and sounding.index(right) == sounding.index(left) + 1 and not right.marks & {"scoop", "plop"}:
            left.marks.add("slide-start")
            right.marks.add("slide-stop")
    _legato(tab, arcs, sounding, system)

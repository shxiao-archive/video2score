"""打谱软件（Guitar Pro、MuseScore）导出的矢量 PDF：不渲染成图，直接读文字和线条（reference.py），换成 MusicXML。

符头、休止、拍号、演奏法是 SMuFL 音乐字体的文字，品位是普通文字，谱线、小节线、符干、符杠、滑音线、弧线是矢量线条，
读出来就是准的，用不着图片识别里的投票和修正。
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from video2score.reference import RefEvent, RefMeasure, read_reference
from video2score.tab import FretNote
from video2score.tabscore import Marks, ScoreMeasure, ScoreNote, _kind, _link_vibrato, _merge_slurs, tuning_from_heads, write_musicxml


def is_vector_score(path: Path) -> bool:
    """首页有 SMuFL 的谱号（TAB 谱号不算；轮廓画的也认）、线条里找得到五线谱：按矢量谱读。只有 TAB 的谱不收。"""
    import pymupdf

    from video2score.reference import _TAB_CLEFS, _page, _systems

    with pymupdf.open(path) as document:
        if not len(document):
            return False
        glyphs, drawings, _ = _page(document[0])
    if not any(0xE050 <= g.code <= 0xE07F and g.code not in _TAB_CLEFS for g in glyphs):
        return False
    return any(system.staff is not None for system in _systems(drawings))


def score_measures(measures: list[RefMeasure]) -> list[ScoreMeasure]:
    """读出的小节 → 写 MusicXML 用的小节。拍号只在印了的小节有，其余沿用前面的。"""
    out: list[ScoreMeasure] = []
    meter = Fraction(1)
    previous: ScoreNote | None = None
    strings = max((measure.strings for measure in measures), default=0) or 4
    for measure in measures:
        if measure.meter is not None:
            meter = measure.meter
        notes: list[ScoreNote] = []
        for event in measure.events:
            note = _note(event)
            if note.tie_from_previous and previous is not None:
                previous.tie_to_next = True
            notes.extend(_graces(event))
            notes.append(note)
            previous = None if note.rest else note
        _mark_tuplets(notes)
        out.append(
            ScoreMeasure(
                number=measure.number,
                notes=notes,
                meter=meter,
                strings=measure.strings or strings,
                rests_after=measure.count - 1,
                signature=measure.meter,
                new_meter=measure.meter is not None,
                fifths=measure.key,
                repeat_start=measure.repeat_start,
                repeat_times=measure.repeat_times,
            )
        )
        if measure.count > 1:
            previous = None
    _link_legato(out)
    _merge_slurs(out)
    _link_vibrato(out)
    return out


def write_score(
    pdf: Path,
    path: Path,
    title: str = "",
    artist: str = "",
    rights: str = "",
    tempo_override: int | None = None,
) -> tuple[list[ScoreMeasure], int | None]:
    """写 MusicXML，返回写进去的小节和速度（没印就是 None）。"""
    measures = read_reference(pdf, expand=False)
    if not measures:
        raise RuntimeError("PDF 里没有读到小节。")
    tempo = tempo_override or next((measure.tempo for measure in measures if measure.tempo), None)
    marks = Marks(tuning=measures[0].tuning, key=measures[0].key, tempo=round(tempo) if tempo else None)
    scored = score_measures(measures)
    current = None
    for measure, score in zip(measures, scored):
        # shortcut: MusicXML 和 GP 只写开头一个速度，要写中途变速时给 ScoreMeasure 加速度。
        if current and measure.tempo and measure.tempo != current:
            score.issues.append(f"这里印着速度 {measure.tempo:g}，只写了开头的速度，请自己改")
        current = measure.tempo or current
        if measure.ending:
            score.issues.append("上方印着房子记号（1.、2. 各走各的结尾），没写进谱里，请核对")
    if marks.tuning is None:
        # 没印调弦（MuseScore 默认不印；GP 只在非标准调弦时印）：拿五线谱的音高核对品位推出来，推不出就是标准调弦。
        marks.tuning = tuning_from_heads(scored, marks)
    write_musicxml(path, scored, title=title, marks=marks, artist=artist, rights=rights)
    return scored, marks.tempo


def _note(event: RefEvent) -> ScoreNote:
    frets = [_fret(fret, event.x, "dead" in event.marks) for fret in event.frets]
    note = ScoreNote(
        event.duration,
        rest=event.rest,
        frets=frets,
        dots=event.dots,
        kind=_kind(_base(event)),
        tuplet=event.tuplet,
        marks={mark for mark in event.marks if not mark.startswith("tie-") and mark != "dead"},
        x=event.x,
        staff_y=event.staff_y,
    )
    if not event.rest:
        note.tie_from_previous = any(fret.paren for fret in event.frets) or "tie-stop" in event.marks
    return note


def _graces(event: RefEvent) -> list[ScoreNote]:
    return [ScoreNote(Fraction(0), frets=[_fret(fret, event.x)], kind="eighth", grace=True, marks=set(event.grace_marks)) for fret in event.grace_frets]


def _link_legato(measures: list[ScoreMeasure]) -> None:
    """击弦、勾弦记在前一个音上：下一个发声的音记收尾，两个音之间画连线。"""
    notes = [note for measure in measures for note in measure.notes if not note.rest and note.frets]
    for note, following in zip(notes, notes[1:]):
        for kind in ("hammer", "pull"):
            if kind in note.marks:
                note.marks.add("slur-start")
                following.marks.update((f"{kind}-stop", "slur-stop"))


def _fret(fret, x: float, dead: bool = False) -> FretNote:
    """dead：五线谱上是 x 符头。TAB 上写 X（品位是 None）的也是闷音，品位由 write_musicxml 按符头高度补。"""
    return FretNote(fret.string, fret.fret or 0, x, 0, 0, 1.0, paren=fret.paren, dead=dead or fret.fret is None)


def _base(event: RefEvent | ScoreNote) -> Fraction:
    value = event.duration / (event.tuplet or 1)
    return value / (Fraction(3, 2) if event.dots == 1 else Fraction(7, 4) if event.dots >= 2 else 1)


def _mark_tuplets(notes: list[ScoreNote]) -> None:
    """连音括号的头尾：同一种连音连着的音，凑满一组（时值合计 = 正常音数 × 最短的音）就收尾。"""
    group: list[ScoreNote] = []
    for note in notes:
        if note.grace:
            continue
        if note.tuplet is None or (group and note.tuplet != group[0].tuplet):
            _close(group)
            group = []
        if note.tuplet is None:
            continue
        group.append(note)
        unit = min(_base(item) for item in group)
        if sum((item.duration for item in group), Fraction(0)) == group[0].tuplet.numerator * unit:
            _close(group)
            group = []
    _close(group)


def _close(group: list[ScoreNote]) -> None:
    if len(group) == 1:
        group[0].tuplet_mark = "single"
    elif group:
        group[0].tuplet_mark = "start"
        group[-1].tuplet_mark = "stop"

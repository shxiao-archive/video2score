"""Vector PDFs exported by notation software (Guitar Pro, MuseScore): read text and vector paths directly (via reference.py) instead of rasterizing, and convert to MusicXML.

Noteheads, rests, time signatures, and articulations are SMuFL music-font characters; frets are regular text; staff lines, barlines, stems, beams, slides, and slurs are vector strokes.
Because they are read directly with exact geometry, no image-recognition voting or heuristic correction is needed.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from video2score.reference import RefEvent, RefMeasure, read_reference
from video2score.tab import FretNote
from video2score.tabscore import Marks, ScoreMeasure, ScoreNote, _kind, _link_vibrato, _merge_slurs, tuning_from_heads, write_musicxml


def is_vector_score(path: Path) -> bool:
    """Treat as a vector score if page 1 has a SMuFL clef (excluding TAB clefs; outlined glyphs also count) and a standard staff is found in the vector drawings. TAB-only scores are rejected."""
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
    """Convert parsed reference measures to ScoreMeasures for MusicXML export. Time signatures appear only on measures where they are printed; subsequent measures inherit the previous one."""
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
                held = note.shared(previous)
                if any(fret.paren for fret in note.frets) and len(held) < len(note.frets):
                    # Only the parenthesized digits of this chord ring on; the others are newly struck.
                    held &= {fret.string for fret in note.frets if fret.paren}
                if held:
                    note.tie_from_previous, previous.tie_to_next = note.tie_flag(held, note.frets), note.tie_flag(held, previous.frets)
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
    """Write MusicXML and return the written ScoreMeasures along with the tempo (or None if not printed)."""
    measures = read_reference(pdf, expand=False)
    if not measures:
        raise RuntimeError("PDF 里没有读到小节。")
    tempo = tempo_override or next((measure.tempo for measure in measures if measure.tempo), None)
    marks = Marks(tuning=measures[0].tuning, key=measures[0].key, tempo=round(tempo) if tempo else None)
    scored = score_measures(measures)
    current = None
    for measure, score in zip(measures, scored):
        # shortcut: MusicXML and GP only write a single initial tempo; add tempo to ScoreMeasure when mid-piece tempo changes are needed.
        if current and measure.tempo and measure.tempo != current:
            score.issues.append(f"这里印着速度 {measure.tempo:g}，只写了开头的速度，请自己改")
        current = measure.tempo or current
        if measure.ending:
            score.issues.append("上方印着房子记号（1.、2. 各走各的结尾），没写进谱里，请核对")
    if marks.tuning is None:
        # Tuning not printed (MuseScore omits it by default; GP only prints non-standard tunings): infer by matching staff notehead pitches against frets, falling back to standard tuning.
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
    """Hammer-on and pull-off are marked on the first note: attach the stop mark to the next sounded note and add a slur between them."""
    notes = [note for measure in measures for note in measure.notes if not note.rest and note.frets]
    for note, following in zip(notes, notes[1:]):
        for kind in ("hammer", "pull"):
            if kind in note.marks:
                note.marks.add("slur-start")
                following.marks.update((f"{kind}-stop", "slur-stop"))


def _fret(fret, x: float, dead: bool = False) -> FretNote:
    """dead: x-shaped notehead on the staff. An 'X' on TAB (fret is None) is also a dead note; write_musicxml fills in the fret from the notehead vertical position."""
    return FretNote(fret.string, fret.fret or 0, x, 0, 0, 1.0, paren=fret.paren, dead=dead or fret.fret is None)


def _base(event: RefEvent | ScoreNote) -> Fraction:
    value = event.duration / (event.tuplet or 1)
    return value / (Fraction(3, 2) if event.dots == 1 else Fraction(7, 4) if event.dots >= 2 else 1)


def _mark_tuplets(notes: list[ScoreNote]) -> None:
    """Mark tuplet bracket start/stop: close a group of consecutive notes with the same tuplet ratio once their combined duration equals normal_notes * shortest_base_duration."""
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

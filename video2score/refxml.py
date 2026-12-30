"""Read MusicXML ground-truth scores (dual standard staff + TAB) into RefMeasure lists matching reference.py.

The standard staff supplies durations, rests, dots, and tuplets; the TAB staff (notes with <string>/<fret>) supplies strings and frets matched by onset.
For single-staff scores (e.g., our own TAB-only exports), that single staff provides both durations and frets.
Grace notes are not emitted as standalone events (matching PDF reference comparison): their count is stored on the following note's `graces`, and their techniques merge into that note.
Techniques (slides, hammer-on/pull-off, staccato, ties, bends, vibrato, fermata, slap/pop) are unioned across both staves. GP encodes slap/pop as processing instructions inside <notations>
(<?GP <root><bass-attack type="slap"/></root>?>), so the XML parser preserves processing instructions.
Multi-measure rests are written as per-measure whole rests in MusicXML and kept one measure per bar.
Repeats (repeat barlines and volta brackets) are expanded in playback order with sequential numbering by default: some video GP renders expand repeats visually (e.g. bars 38-41 played twice
shown as 42-45), whereas others draw repeat signs with original numbering (in which case do not expand; see expands_like).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from video2score.reference import RefEvent, RefFret, RefMeasure
from video2score.tabrhythm import Meter

# MusicXML elements under <notations> mapped to canonical technique names.
_ARTICULATIONS = {
    "scoop": "scoop",
    "doit": "doit",
    "falloff": "falloff",
    "staccato": "staccato",
    "accent": "accent",
    "strong-accent": "strong-accent",
}
_TECHNICAL = {"hammer-on": "hammer", "pull-off": "pull"}
_GP_ATTACK = re.compile(r'<bass-attack\s+type="(\w+)"')
_STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


@dataclass
class _Note:
    onset: Fraction
    event: RefEvent
    frets: list[RefFret]


def parse_musicxml(path: Path) -> ET.Element:
    """Parse MusicXML while preserving <?GP ...?> processing instructions (used by GP for slap, pop, and vibrato types)."""
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_pis=True))
    return ET.parse(path, parser=parser).getroot()


def gp_attack(notations: ET.Element | None) -> str | None:
    """Extract slap/pop bass-attack from GP processing instructions inside <notations>."""
    if notations is None:
        return None
    for item in notations:
        if item.tag is ET.ProcessingInstruction:
            found = _GP_ATTACK.search(item.text or "")
            if found:
                return found.group(1)
    return None


def bend_amount(text: str | None) -> str:
    """Normalize bend-alter semitone values to canonical strings: "0.5", "1", "1.5"."""
    value = float(text or 0)
    return str(int(value)) if value == int(value) else str(value)


def read_musicxml(path: Path, expand: bool = True) -> list[RefMeasure]:
    root = parse_musicxml(path)
    part = root.find("part")
    if part is None:
        return []
    measures: list[RefMeasure] = []
    divisions = 1
    meter: Fraction | None = None
    for number, element in played_measures(part, expand):
        attributes = element.find("attributes")
        key: int | None = None
        if attributes is not None:
            divisions = int(attributes.findtext("divisions", default=str(divisions)))
            time = attributes.find("time")
            if time is not None and time.findtext("beats") and time.findtext("beat-type"):
                meter = Meter(int(time.findtext("beats")), int(time.findtext("beat-type")))
            if attributes.find("key/fifths") is not None:
                key = int(attributes.findtext("key/fifths"))
        tempo = element.findtext(".//direction/direction-type/metronome/per-minute")
        staves = _staff_notes(element, divisions)
        notation = staves.get("1", [])
        tab = staves.get("2", [])
        if not notation:
            notation, tab = tab, []
        by_onset: dict[Fraction, list[_Note]] = {}
        for note in tab:
            by_onset.setdefault(note.onset, []).append(note)
        events: list[RefEvent] = []
        for note in notation:
            event = note.event
            partners = by_onset.get(note.onset, [])
            if not event.rest:
                frets = [fret for partner in partners for fret in partner.frets]
                event.frets = frets or note.frets
            for partner in partners:
                event.marks |= partner.event.marks
                event.graces = max(event.graces, partner.event.graces)
            events.append(event)
        number = _number(number, measures)
        measures.append(
            RefMeasure(number=number, page=0, events=events, meter=meter, key=key, tempo=float(tempo) if tempo else None)
        )
    # Match GP PDF reference convention: record tuning on measure 1 and string count on every measure.
    tuning = read_tuning(path)
    if measures and tuning:
        measures[0].tuning = tuning
        for measure in measures:
            measure.strings = len(tuning)
    return measures


def read_tuning(path: Path) -> tuple[int, ...] | None:
    """Read TAB tuning as MIDI pitches from string 1 (highest) downward; return None if absent."""
    root = ET.parse(path).getroot()
    for details in root.iter("staff-details"):
        lines = []
        for tuning in details.findall("staff-tuning"):
            step = tuning.findtext("tuning-step")
            octave = tuning.findtext("tuning-octave")
            if step is None or octave is None:
                continue
            alter = int(float(tuning.findtext("tuning-alter", default="0")))
            lines.append((int(tuning.get("line", "0")), 12 * (int(octave) + 1) + _STEPS[step] + alter))
        if lines:
            # line 1 is the bottommost line (lowest-pitched string).
            return tuple(midi for _line, midi in sorted(lines, reverse=True))
    return None


def expands_like(ours: Path, answer: Path) -> bool:
    """Decide whether to expand repeats in `answer` to match our measure numbers (as printed in the video), comparing our last measure number against written vs. expanded counts."""
    ours_part, answer_part = parse_musicxml(ours).find("part"), parse_musicxml(answer).find("part")
    if ours_part is None or answer_part is None:
        return True
    # Use the final measure number rather than element count for written length, since videos that hide the score mid-song cause measure-number jumps.
    last, written = (max((_number(measure.get("number"), []) for measure in part.findall("measure")), default=0) for part in (ours_part, answer_part))
    played = len(played_measures(answer_part))
    return abs(played - last) <= abs(written - last)


def played_measures(part: ET.Element, expand: bool = True) -> list[tuple[str | None, ET.Element]]:
    """Return (measure_number, element) in playback order. Without repeats (or when expand=False), keep original order and numbers; otherwise expand and renumber sequentially from the first measure."""
    written = part.findall("measure")
    if not expand or not any(barline.find("repeat") is not None for measure in written for barline in measure.findall("barline")):
        return [(measure.get("number"), measure) for measure in written]
    order: list[ET.Element] = []
    start = 0  # Target measure index to jump back to (most recent forward repeat, or start of piece)
    passes = 1  # Current pass number through this repeated section
    jumped: dict[int, int] = {}  # Jump count already taken at each backward repeat barline
    index = 0
    while index < len(written):
        measure = written[index]
        if _repeat(measure, "forward") is not None and passes == 1:
            start = index
        ending = _ending(measure, "start")
        if ending is not None and passes not in ending:
            # Volta bracket does not apply to this pass: skip past the measure where this ending closes.
            index = _ending_end(written, index) + 1
            continue
        order.append(measure)
        backward = _repeat(measure, "backward")
        if backward is not None:
            times = int(backward.get("times") or 2)
            if jumped.get(index, 0) < times - 1:
                jumped[index] = jumped.get(index, 0) + 1
                passes += 1
                index = start
                continue
            passes = 1
            start = index + 1
        index += 1
    first = _number(written[0].get("number"), [])
    return [(str(first + offset), measure) for offset, measure in enumerate(order)]


def repeat_marks(path: Path) -> set[tuple[str, str, int]]:
    """Return unexpanded repeat barlines as (measure_number, 'forward'|'backward', times), with times=0 for forward repeats."""
    part = parse_musicxml(path).find("part")
    found = set()
    for measure in part.findall("measure") if part is not None else []:
        for direction in ("forward", "backward"):
            repeat = _repeat(measure, direction)
            if repeat is not None:
                found.add((measure.get("number") or "", direction, int(repeat.get("times") or 2) if direction == "backward" else 0))
    return found


def _repeat(measure: ET.Element, direction: str) -> ET.Element | None:
    for barline in measure.findall("barline"):
        repeat = barline.find("repeat")
        if repeat is not None and repeat.get("direction") == direction:
            return repeat
    return None


def _ending(measure: ET.Element, kind: str) -> set[int] | None:
    """Return which pass numbers a volta ending mark (`start`, `stop`, `discontinue`) on this measure applies to."""
    for barline in measure.findall("barline"):
        ending = barline.find("ending")
        if ending is not None and ending.get("type") == kind:
            return {int(text) for text in re.findall(r"\d+", ending.get("number") or "")}
    return None


def _ending_end(measures: list[ET.Element], index: int) -> int:
    for later in range(index, len(measures)):
        if _ending(measures[later], "stop") is not None or _ending(measures[later], "discontinue") is not None:
            return later
    return index


def _number(text: str | None, before: list[RefMeasure]) -> int:
    try:
        return int(text or "")
    except ValueError:
        return before[-1].number + 1 if before else 1


def _staff_notes(measure: ET.Element, divisions: int) -> dict[str, list[_Note]]:
    """Parse notes per staff into (onset, event, frets), merging chord tones into a single event."""
    whole = Fraction(4 * divisions)
    position = Fraction(0)
    last_start = Fraction(0)
    staves: dict[str, list[_Note]] = {}
    graces: dict[str, int] = {}
    grace_marks: dict[str, set[str]] = {}
    for child in measure:
        if child.tag == "backup":
            position -= Fraction(int(child.findtext("duration", default="0")))
            continue
        if child.tag == "forward":
            position += Fraction(int(child.findtext("duration", default="0")))
            continue
        if child.tag != "note":
            continue
        staff = child.findtext("staff", default="1")
        if child.find("grace") is not None:
            graces[staff] = graces.get(staff, 0) + 1
            # Attribute hammer-on/pull-off and slide marks on a grace note to the following main note.
            grace_marks.setdefault(staff, set()).update(mark for mark in _marks(child) if not mark.startswith("tie"))
            continue
        duration = Fraction(int(child.findtext("duration", default="0")))
        chord = child.find("chord") is not None
        start = last_start if chord else position
        frets = _frets(child)
        marks = _marks(child)
        if chord and staves.get(staff):
            previous = staves[staff][-1]
            previous.frets.extend(frets)
            previous.event.marks |= marks
            continue
        modification = child.find("time-modification")
        tuplet = None
        if modification is not None:
            tuplet = Fraction(int(modification.findtext("normal-notes")), int(modification.findtext("actual-notes")))
        event = RefEvent(
            x=float(start),
            duration=duration / whole,
            rest=child.find("rest") is not None,
            dots=len(child.findall("dot")),
            tuplet=tuplet,
            marks=marks | grace_marks.pop(staff, set()),
            graces=graces.pop(staff, 0),
        )
        staves.setdefault(staff, []).append(_Note(start / whole, event, frets))
        last_start = start
        position = start + duration
    return staves


def _marks(note: ET.Element) -> set[str]:
    marks: set[str] = set()
    for tie in note.findall("tie"):
        marks.add(f"tie-{tie.get('type')}")
    for notations in note.findall("notations"):
        for slide in notations.findall("slide") + notations.findall("glissando"):
            marks.add(f"slide-{slide.get('type')}")
        for tag, name in _ARTICULATIONS.items():
            if notations.find(f"articulations/{tag}") is not None:
                marks.add(name)
        for tag, name in _TECHNICAL.items():
            item = notations.find(f"technical/{tag}")
            if item is not None and item.get("type", "start") == "start":
                marks.add(name)
        for bend in notations.findall("technical/bend"):
            marks.add(f"bend-{bend_amount(bend.findtext('bend-alter'))}")
        if any(line.get("type") == "start" for line in notations.findall("ornaments/wavy-line")):
            marks.add("vibrato")
        if notations.find("fermata") is not None:
            marks.add("fermata")
        attack = gp_attack(notations)
        if attack:
            marks.add(attack)
    if note.findtext("play/mute") == "palm":
        marks.add("palm")
    return marks


def _frets(note: ET.Element) -> list[RefFret]:
    technical = note.find("notations/technical")
    if technical is None or technical.findtext("string") is None:
        return []
    string = int(technical.findtext("string"))
    fret_text = technical.findtext("fret")
    # Dead note: our export writes an 'x' notehead; GP's export keeps a normal notehead and writes <play><mute>straight</mute></play> while preserving the fret.
    dead = note.findtext("notehead") == "x" or note.findtext("play/mute") == "straight"
    tied = any(tie.get("type") == "stop" for tie in note.findall("tie"))
    fret = None if dead or fret_text is None else int(fret_text)
    return [RefFret(string, fret, tied)]

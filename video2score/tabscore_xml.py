"""把合好的小节写成带弦、品的 MusicXML（五线谱 + TAB 两行谱）。

由 tabscore 再导出。
"""

from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from xml.sax.saxutils import escape
from video2score.tabscore_model import (
    _ALTERS, _STEPS, DIVISIONS, TUNINGS, Marks, ScoreMeasure, ScoreNote, _measure_keys,
    _rest_notes, _time, standard_tuning,
)
from video2score.tabscore_tuning import _settle_dead_frets


def written_numbers(measures: list[ScoreMeasure]) -> list[int]:
    """每一格写进 MusicXML 的小节号：识别出的号（比已经写过的大才用），否则接着上一个号。"""
    numbers: list[int] = []
    last = 0
    for measure in measures:
        numbers.append(measure.number if measure.number is not None and measure.number > last else last + 1)
        last = numbers[-1] + measure.rests_after
    return numbers


def write_musicxml(
    path: Path,
    measures: list[ScoreMeasure],
    title: str = "",
    tuning: tuple[int, ...] | None = None,
    marks: Marks | None = None,
    artist: str = "",
    rights: str = "",
) -> None:
    """写成 Guitar Pro 8 能导入的 MusicXML：一个声部、两行谱（和 GP 导出、标准答案一样）。

    曲名写 work-title；原唱写 composer（GP 导出也是这样）；出处（视频作者和链接）写 rights，GP 读成版权一栏。

    - 第 1 行五线谱（贝斯低音谱号、吉他高音谱号，都按习惯高八度记谱，`<transpose>` 移回）：符干、符杠、
      闷音的 x 符头、延音、连音、滑音、连线、击勾弦、滑入滑出、跳音、装饰音。
    - 第 2 行 TAB（带调弦）：同样的音再写一遍，`dynamics="0"` 不发声，带弦和品。
    """
    # 下面推闷音的品会改小节里的音：在副本上改，调用方手里的 measures 保持读出来的样子。
    measures = deepcopy(measures)
    marks = marks or Marks()
    strings = max((measure.strings for measure in measures), default=4)
    tuning = tuning or marks.tuning or standard_tuning(strings, marks.bass) or TUNINGS[4]
    keys = _measure_keys(measures, marks.key or 0)
    bass = marks.bass if marks.bass is not None else min(tuning) < 36
    name, program = ("Electric Bass", 34) if bass else ("Electric Guitar", 28)
    out: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">',
        '<score-partwise version="4.0">',
        f"  <work><work-title>{escape(title)}</work-title></work>",
        *(
            ["  <identification>"]
            + ([f'    <creator type="composer">{escape(artist)}</creator>'] if artist else [])
            + ([f"    <rights>{escape(rights)}</rights>"] if rights else [])
            + ["  </identification>"]
            if artist or rights
            else []
        ),
        "  <part-list>",
        f'    <score-part id="P1"><part-name>{name}</part-name>',
        f'      <score-instrument id="P1-I1"><instrument-name>{name}</instrument-name></score-instrument>',
        f'      <midi-instrument id="P1-I1"><midi-channel>1</midi-channel><midi-program>{program}</midi-program></midi-instrument>',
        "    </score-part>",
        "  </part-list>",
        '  <part id="P1">',
    ]
    _settle_dead_frets(measures, tuning, keys, bass)
    written: tuple[int, int] | None = None
    written_key: int | None = None
    for measure, fifths, number in zip(measures, keys, written_numbers(measures)):
        time = _time(measure.meter)
        for repeat in range(1 + measure.rests_after):
            first = written is None
            out.append(f'    <measure number="{number + repeat}">')
            if repeat == 0 and measure.repeat_start:
                out.append('      <barline location="left"><bar-style>heavy-light</bar-style><repeat direction="forward"/></barline>')
            rest_group = measure.rests_after + 1 if repeat == 0 and measure.rests_after else 0
            if time != written or first or rest_group or fifths != written_key:
                changed = time if time != written or first else None
                key = fifths if fifths != written_key or first else None
                out.append(_attributes(changed, tuning, first=first, fifths=key, multirest=rest_group, bass=bass))
                written, written_key = time, fifths
            if first and marks.tempo:
                out.append(
                    '      <direction placement="above"><direction-type><metronome><beat-unit>quarter</beat-unit>'
                    f"<per-minute>{marks.tempo}</per-minute></metronome></direction-type>"
                    f'<staff>1</staff><sound tempo="{marks.tempo}"/></direction>'
                )
            notes = measure.notes if repeat == 0 else []
            if not notes or all(note.rest for note in notes):
                notes = _rest_notes(measure.meter)
            total = sum((note.duration for note in notes if not note.grace), Fraction(0))
            beams = _beams(notes, time)
            stems = _stems(notes, tuning, bass, beams)
            for index, note in enumerate(notes):
                out.extend(_note_xml(note, tuning, fifths=fifths, staff=1, beams=beams[index], stem=stems[index]))
            out.append(f"      <backup><duration>{int(total * 4 * DIVISIONS)}</duration></backup>")
            for note in notes:
                out.extend(_note_xml(note, tuning, fifths=fifths, staff=2))
            if repeat == measure.rests_after and measure.repeat_times:
                times = f' times="{measure.repeat_times}"' if measure.repeat_times > 2 else ""
                out.append(f'      <barline location="right"><bar-style>light-heavy</bar-style><repeat direction="backward"{times}/></barline>')
            out.append("    </measure>")
    out.append("  </part>")
    out.append("</score-partwise>")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def _attributes(
    time: tuple[int, int] | None,
    tuning: tuple[int, ...],
    first: bool,
    fifths: int | None = 0,
    multirest: int = 0,
    bass: bool = True,
) -> str:
    parts = ["      <attributes>"]
    if first:
        parts.append(f"        <divisions>{DIVISIONS}</divisions>")
    if fifths is not None:
        # 调号只在开头和转调的小节写。
        parts.append(f'        <key number="1"><fifths>{fifths}</fifths></key>')
        parts.append(f'        <key number="2" print-object="no"><fifths>{fifths}</fifths></key>')
    if time is not None:
        # 拍号只在开头和换拍的小节写。
        beats, beat_type = time
        parts.append(f'        <time number="1"><beats>{beats}</beats><beat-type>{beat_type}</beat-type></time>')
        parts.append(f'        <time number="2" print-object="no"><beats>{beats}</beats><beat-type>{beat_type}</beat-type></time>')
    if first:
        parts.append("        <staves>2</staves>")
        if bass:
            parts.append('        <clef number="1"><sign>F</sign><line>4</line></clef>')
        else:
            parts.append('        <clef number="1"><sign>G</sign><line>2</line></clef>')
        parts.append('        <clef number="2"><sign>TAB</sign><line>5</line></clef>')
        parts.append('        <staff-details number="2">')
        parts.append(f"          <staff-lines>{len(tuning)}</staff-lines>")
        # MusicXML 的 line 1 是最下面那条线（音最低的弦）。
        for line, midi in enumerate(reversed(tuning), start=1):
            # 调弦的黑键写成降号：降半音调弦是 E♭ A♭ D♭ G♭，不写成 D♯ G♯ C♯ F♯（GP 和谱面都这么印）。
            step, alter, octave = _spell(midi, -1)
            alter_xml = f"<tuning-alter>{alter}</tuning-alter>" if alter else ""
            parts.append(
                f'          <staff-tuning line="{line}"><tuning-step>{step}</tuning-step>{alter_xml}'
                f"<tuning-octave>{octave}</tuning-octave></staff-tuning>"
            )
        parts.append("        </staff-details>")
        # 五线谱按习惯高八度记谱，实际音高低八度。
        parts.append(
            '        <transpose number="1"><diatonic>0</diatonic><chromatic>0</chromatic><octave-change>-1</octave-change></transpose>'
        )
    if multirest > 1:
        # GP 里显示成合并休止（每小节照样写休止）。
        parts.append(f'        <measure-style><multiple-rest use-symbols="no">{multirest}</multiple-rest></measure-style>')
    parts.append("      </attributes>")
    return "\n".join(parts)


_LEVELS = {"eighth": 1, "16th": 2, "32nd": 3}


def _beams(notes: list[ScoreNote], time: tuple[int, int]) -> list[list[tuple[int, str]]]:
    """每个音的符杠（第几道、begin / continue / end / hook）。

    两个相邻的发声的音（装饰音不算，中间可以隔休止）连不连：图上读到了就按图（ScoreNote.beam_next），
    没读到按拍子分组（x/8 拍里三个八分一组，其余一拍一组）。第二、三道杠只连两边都够短的音，单出来的写成小钩。
    """
    main = [index for index, note in enumerate(notes) if not note.grace]
    beats, beat_type = time
    unit = Fraction(3, 8) if beat_type == 8 and beats % 3 == 0 else Fraction(1, 4)
    onsets: dict[int, Fraction] = {}
    position = Fraction(0)
    for index in main:
        onsets[index] = position
        position += notes[index].duration

    def level(index: int) -> int:
        note = notes[index]
        return 0 if note.rest or not note.frets else _LEVELS.get(note.kind, 0)

    links: dict[int, int] = {}
    sounding = [index for index in main if level(index)]
    for a, b in zip(sounding, sounding[1:]):
        if notes[a].beam_next is not None:
            joined = notes[a].beam_next
        else:
            joined = main.index(b) == main.index(a) + 1 and onsets[a] // unit == onsets[b] // unit
        if joined:
            links[a] = b
    back = {b: a for a, b in links.items()}
    out: list[list[tuple[int, str]]] = [[] for _ in notes]
    for index in sounding:
        for number in range(1, level(index) + 1):
            after = index in links and level(links[index]) >= number
            before = index in back and level(back[index]) >= number
            if after and before:
                value = "continue"
            elif after:
                value = "begin"
            elif before:
                value = "end"
            elif number > 1 and (index in links or index in back):
                # GP 导出的小钩一律写 forward hook（组尾的也是），朝哪边由它自己排，照它写。
                # 组尾带延音的音写成 backward hook 时，导入 GP 后延音线不见了。
                value = "forward hook"
            else:
                continue
            out[index].append((number, value))
    return out


def _stems(
    notes: list[ScoreNote],
    tuning: tuple[int, ...],
    bass: bool,
    beams: list[list[tuple[int, str]]],
) -> list[str | None]:
    """五线谱的符干方向：图上读到的照用；没读到的按符头在中线以上朝下、以下朝上；同一组符杠下的音统一朝多数那边。"""
    middle = 50 if bass else 71  # 低音谱号中线 D3、高音谱号中线 B4（记谱音高）
    stems: list[str | None] = []
    for note in notes:
        if note.rest or not note.frets:
            stems.append(None)
        elif note.grace:
            stems.append("up")
        elif note.stem:
            stems.append(note.stem)
        elif note.kind == "whole":
            stems.append(None)
        else:
            highest = max(tuning[min(fret.string, len(tuning)) - 1] + fret.fret + 12 for fret in note.frets)
            stems.append("down" if highest >= middle else "up")
    group: list[int] = []
    for index, items in enumerate(beams):
        value = dict(items).get(1)
        if value in ("begin", "continue", "end"):
            group.append(index)
        if value == "end" and group:
            directions = [stems[i] for i in group if stems[i]]
            if directions:
                common = max(directions, key=directions.count)  # 平票取组里靠前的音，不看集合的哈希顺序
                for i in group:
                    stems[i] = common
            group = []
    return stems


def _note_xml(
    note: ScoreNote,
    tuning: tuple[int, ...],
    fifths: int = 0,
    staff: int = 2,
    beams: list[tuple[int, str]] | None = None,
    stem: str | None = None,
) -> list[str]:
    """一个音（和弦是几个 <note>）。staff 1 是五线谱（记谱高八度、符干、符杠），staff 2 是 TAB（不发声、弦和品）。"""
    tab = staff == 2
    voice = 2 if tab else 1
    head = '<note dynamics="0">' if tab else "<note>"
    duration = int(note.duration * 4 * DIVISIONS)
    modification = ""
    tuplet = ""
    if note.tuplet:
        modification = (
            f"<time-modification><actual-notes>{note.tuplet.denominator}</actual-notes>"
            f"<normal-notes>{note.tuplet.numerator}</normal-notes></time-modification>"
        )
        if note.tuplet_mark in ("start", "stop"):
            tuplet = f'<tuplet type="{note.tuplet_mark}" number="1"/>'
        elif note.tuplet_mark == "single":
            tuplet = '<tuplet type="start" number="1"/><tuplet type="stop" number="1"/>'
    if note.rest or not note.frets:
        lines = [
            f"      {head}<rest/><duration>{duration}</duration><voice>{voice}</voice>"
            f"<type>{note.kind}</type>" + "<dot/>" * note.dots + modification + f"<staff>{staff}</staff>"
        ]
        if tuplet:
            lines.append(f"        <notations>{tuplet}</notations>")
        lines.append("      </note>")
        return lines
    number = 2 if tab else 1
    ties = ('<tie type="stop"/>' if note.tie_from_previous else "") + ('<tie type="start"/>' if note.tie_to_next else "")
    tied = ('<tied type="stop"/>' if note.tie_from_previous else "") + ('<tied type="start"/>' if note.tie_to_next else "")
    lines: list[str] = []
    for index, fret in enumerate(note.frets):
        midi = tuning[min(fret.string, len(tuning)) - 1] + fret.fret + (0 if tab else 12)
        step, alter, octave = _spell(midi, fifths)
        chord = "<chord/>" if index else ""
        grace = '<grace slash="yes"/>' if note.grace else ""
        alter_xml = f"<alter>{alter}</alter>" if alter else ""
        timing = "" if note.grace else f"<duration>{duration}</duration>"
        stem_xml = "<stem>none</stem>" if tab else (f"<stem>{stem}</stem>" if stem else "")
        notehead = "<notehead>x</notehead>" if fret.dead else ""
        beam_xml = "" if tab or index else "".join(f'<beam number="{level}">{value}</beam>' for level, value in beams or [])
        lines.append(
            f"      {head}{grace}{chord}<pitch><step>{step}</step>{alter_xml}<octave>{octave}</octave></pitch>"
            f"{timing}{ties}<voice>{voice}</voice><type>{note.kind}</type>"
            + ("" if note.grace else "<dot/>" * note.dots)
            + modification
            + stem_xml
            + notehead
            + f"<staff>{staff}</staff>"
            + beam_xml
        )
        first = index == 0
        inner = tied
        if first:
            inner += tuplet + _mark_xml(note.marks, number)
        technical = _technical_xml(note.marks, number) if first else ""
        if tab:
            technical = f"<string>{fret.string}</string><fret>{fret.fret}</fret>" + technical
        if technical:
            inner += f"<technical>{technical}</technical>"
        if first:
            inner += _ornaments_xml(note.marks, number) + _articulations_xml(note.marks)
            if "fermata" in note.marks:
                inner += '<fermata type="upright"/>'
            # 拍弦、勾弦 GP 写成 <notations> 里的处理指令（MusicXML 没有对应元素），GP 导入时照这个还原。
            for attack in ("slap", "pop"):
                if attack in note.marks:
                    inner += f'<?GP <root><bass-attack type="{attack}"/></root>?>'
        if inner:
            lines.append(f"        <notations>{inner}</notations>")
        if first and "vibrato-start" in note.marks:
            lines.append('        <?GP <root><vibrato type="Slight"/></root>?>')
        if fret.dead:
            lines.append("        <play><mute>straight</mute></play>")
        elif "palm" in note.marks:
            lines.append("        <play><mute>palm</mute></play>")
        lines.append("      </note>")
    return lines


def _mark_xml(marks: set[str], number: int = 1) -> str:
    """两音之间的滑音、击勾弦的连线（MusicXML 的 <slide>、<slur> 成对写起止）。五线谱编号 1，TAB 编号 2。"""
    out = ""
    if "slide-stop" in marks:
        out += f'<slide type="stop" number="{number}" line-type="solid"/>'
    if "slide-start" in marks:
        out += f'<slide type="start" number="{number}" line-type="solid"/>'
    if "slur-stop" in marks:
        out += f'<slur type="stop" number="{number}" placement="above"/>'
    if "slur-start" in marks:
        out += f'<slur type="start" number="{number}" placement="above"/>'
    return out


def _technical_xml(marks: set[str], number: int = 1) -> str:
    """击弦、勾弦：前一个音写 start（带 H / P 字样），后一个音写 stop。推弦写幅度（半音数，GP 谱上标的是全音数）。"""
    out = ""
    for mark in sorted(marks):
        if mark.startswith("bend-"):
            out += f"<bend><bend-alter>{mark[5:]}</bend-alter></bend>"
    for kind, element in (("hammer", "hammer-on"), ("pull", "pull-off")):
        if f"{kind}-stop" in marks:
            out += f'<{element} type="stop" number="{number}"/>'
    for kind, element, text in (("hammer", "hammer-on", "H"), ("pull", "pull-off", "P")):
        if kind in marks:
            out += f'<{element} type="start" number="{number}">{text}</{element}>'
    return out


def _ornaments_xml(marks: set[str], number: int = 1) -> str:
    """揉弦：GP 导出成波浪线，揉弦的音写 start、下一个音写 stop。"""
    items = ""
    if "vibrato-stop" in marks:
        items += f'<wavy-line type="stop" number="{number}"/>'
    if "vibrato-start" in marks:
        items += f'<wavy-line type="start" number="{number}" placement="above"/>'
    return f"<ornaments>{items}</ornaments>" if items else ""


def _articulations_xml(marks: set[str]) -> str:
    """滑入、滑出、跳音写在 <articulations> 里（GP 导入认 scoop / plop / doit / falloff）。"""
    items = [f"<{name}/>" for name in ("scoop", "plop", "doit", "falloff", "staccato", "accent") if name in marks]
    if "strong-accent" in marks:
        items.append('<strong-accent type="up"/>')
    return f"<articulations>{''.join(items)}</articulations>" if items else ""


def _spell(midi: int, fifths: int = 0) -> tuple[str, int, int]:
    """音名：降号调（fifths < 0）里黑键写成降号（B♭ 而不是 A♯），其余写成升号。"""
    if fifths < 0 and _ALTERS[midi % 12]:
        step = _STEPS[(midi + 1) % 12]
        return step, -1, (midi + 1) // 12 - 1
    return _STEPS[midi % 12], _ALTERS[midi % 12], midi // 12 - 1

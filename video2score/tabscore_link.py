"""把五线谱的音和 TAB 的品位配成对，再把弧线、滑音、推弦、颤音归到具体的音上，并跨小节连起来。

由 tabscore 再导出。
"""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
import cv2
import numpy as np
from video2score.rhythm import BASE, Event, _without_soft_lines
from video2score.tab import FretNote, Onset
from video2score.tabscore_model import ScoreMeasure, ScoreNote


def _link_bends(measures: list[ScoreMeasure]) -> None:
    """推弦归到箭头前面最近的那个音；箭头在这一格里所有音之前（弯线从上一小节跨过来）就归上一小节最后一个音。
    带括号的延音只是推弦那个音延下来的，顺着延音线往前找到真正弹的那个音。"""
    from video2score.refxml import bend_amount

    sounding = [(index, note) for index, measure in enumerate(measures) for note in measure.notes if not note.rest and not note.grace and note.frets]
    for index, measure in enumerate(measures):
        for x, amount, spacing in measure.bends:
            before = [position for position, (owner, note) in enumerate(sounding) if owner == index and note.frets[0].x < x - 0.3 * spacing]
            if before:
                position = before[-1]
            else:
                earlier = [position for position, (owner, _note) in enumerate(sounding) if owner < index]
                if not earlier:
                    continue
                position = earlier[-1]
            while position > 0 and sounding[position][1].tie_from_previous:
                position -= 1
            sounding[position][1].marks.add(f"bend-{bend_amount(str(amount))}")
            # 推弦那道弯线从音的右边伸出去，常被当成滑出、跨小节的连奏滑音：推弦的音和延下来的括号音上的这些去掉，
            # 后面那个音的滑音终点也去掉。
            end = position
            while end + 1 < len(sounding) and sounding[end + 1][1].tie_from_previous:
                end += 1
            for _owner, note in sounding[position : end + 1]:
                note.marks -= {"slide-start", "slur-start", "slide-stop", "slur-stop", "doit", "falloff"} if note is not sounding[position][1] else {"slide-start", "slur-start", "doit", "falloff"}
            if end + 1 < len(sounding):
                sounding[end + 1][1].marks -= {"slide-stop", "slur-stop"}


def _link_vibrato(measures: list[ScoreMeasure]) -> None:
    """GP 导出揉弦是一段波浪线：揉弦的音写 start，下一个发声的音写 stop（可以跨小节）。"""
    pending: ScoreNote | None = None
    for measure in measures:
        for note in measure.notes:
            if note.grace or note.rest or not note.frets:
                continue
            if pending is not None:
                note.marks.add("vibrato-stop")
                pending = None
            if "vibrato" in note.marks:
                note.marks.discard("vibrato")
                note.marks.add("vibrato-start")
                pending = note


_PAIRS = (("slide-start", "slide-stop", "滑音"), ("slur-start", "slur-stop", "连线"), ("hammer", "hammer-stop", "击弦"), ("pull", "pull-stop", "勾弦"), ("vibrato-start", "vibrato-stop", "揉弦"))


def _repair_pairs(measures: list[ScoreMeasure]) -> None:
    """导出前最后一道：成对的记号缺了另一头，去掉孤立的那一头并记进 issues；不改音高、品位、时值。
    按拍号修正、抄单小节反复、展开多小节休止、去掉结尾延音小节都可能拆散前面配好的对。
    延音只连紧挨着的两个音（中间隔了休止就断）：同弦同品、只缺一头的补上，否则两头都去掉。"""
    previous: ScoreNote | None = None
    owner: ScoreMeasure | None = None
    opened: dict[str, tuple[ScoreMeasure, ScoreNote]] = {}
    for measure in measures:
        bracket: ScoreNote | None = None
        for note in measure.notes:
            sounding = not note.rest and bool(note.frets)
            started = previous is not None and not previous.rest and bool(previous.frets) and previous.tie_to_next
            same = sounding and previous is not None and not previous.rest and {(f.string, f.fret) for f in previous.frets} == {(f.string, f.fret) for f in note.frets}
            if sounding and note.tie_from_previous:
                # 终点是图上看到的（带括号、没印数字）；起点是推出来的：同弦同品就补起点，否则两头都去掉。
                if same and not started:
                    previous.tie_to_next = True
                    owner.issues.append("延音起点缺了，按后一个音同弦同品补上")
                elif not same:
                    note.tie_from_previous = False
                    measure.issues.append("延音终点前面不是同弦同品的音，去掉了延音")
            if started and not (sounding and note.tie_from_previous):
                previous.tie_to_next = False
                owner.issues.append("延音起点后面接的不是同弦同品的延音，去掉了延音")
            if sounding:
                for start, stop, name in _PAIRS:
                    if stop in note.marks and opened.pop(start, None) is None:
                        note.marks.discard(stop)
                        measure.issues.append(f"{name}只有终点，去掉了")
                    if start in note.marks:
                        if start in opened:
                            where, earlier = opened[start]
                            earlier.marks.discard(start)
                            where.issues.append(f"{name}只有起点，去掉了")
                        opened[start] = (measure, note)
            if note.tuplet_mark in ("stop", "start") and (note.tuplet_mark == "stop") == (bracket is None):
                # 连音括号不跨小节：没起就收、没收又起的，去掉孤立的那一头（时值照旧按连音算）。
                (note if bracket is None else bracket).tuplet_mark = None
                measure.issues.append("连音括号只有一头，去掉了")
            if note.tuplet_mark == "start":
                bracket = note
            elif note.tuplet_mark == "stop":
                bracket = None
            previous, owner = note, measure
        if bracket is not None:
            bracket.tuplet_mark = None
            measure.issues.append("连音括号只有一头，去掉了")
        if (measure.rests_after or measure is measures[-1]) and previous is not None and not previous.rest and previous.tie_to_next:
            # 后面是多小节休止（写成几个休止小节）或整首结束：延音到这里断开。
            previous.tie_to_next = False
            owner.issues.append("延音起点后面没有音了，去掉了延音")
        if measure.rests_after:
            previous = None
    for start, _stop, name in _PAIRS:
        # 揉弦在 _link_vibrato 里已配好终点，还开着只能是全曲最后一个音：照留，GP 只认起点。
        if start in opened and start != "vibrato-start":
            where, note = opened[start]
            note.marks.discard(start)
            where.issues.append(f"{name}只有起点，去掉了")


def _score_note(event: Event, frets: list[FretNote]) -> ScoreNote:
    """节奏事件 → 音符。不是休止、又没有品位的是延音的后半个音，品位等 _link_ties 从前一个音抄过来。"""
    if event.hollow and frets and all(fret.dead for fret in frets):
        # 闷音的 X 形符头不会是空心的（二分）：X 的两条斜臂被当成了空心环。按符杠数重新定时值。
        base = BASE.get(min(event.beams, 3), Fraction(1, 4))
        event = replace(event, hollow=False, duration=base * (Fraction(3, 2) if event.dots == 1 else Fraction(7, 4) if event.dots >= 2 else 1))
    note = ScoreNote(
        event.duration,
        rest=event.rest,
        frets=list(frets),
        dots=event.dots,
        kind=event.kind,
        tuplet=event.tuplet,
        tuplet_mark=event.tuplet_mark,
    )
    if not event.rest:
        note.tie_from_previous = not frets or any(fret.paren for fret in frets)
    if event.staccato:
        note.marks.add("staccato")
    if event.accent:
        note.marks.add(event.accent)
    if event.stem_up is not None:
        note.stem = "up" if event.stem_up else "down"
    note.beam_next = event.beam_next
    return note


def _link_slides(measures: list[ScoreMeasure]) -> None:
    """TAB 上的滑音斜线变成技巧标记。

    - 两个音之间的斜线上还有弧线：连奏滑音（slide 加 slur）；
    - 两个音之间只有斜线：离前一个音近是前一个音滑出（"/" doit、"\\" falloff），离后一个音近是后一个音滑入（"/" scoop、"\\" plop）；
    - 后面没有音：滑出；一组开头的斜线：滑入。
    """
    notes = [note for measure in measures for note in measure.notes if not note.rest and note.frets]
    for index, note in enumerate(notes):
        for fret in note.frets:
            # 前一个音滑过来的斜线，靠近后一个数字的那半截会另外认成滑入：同一道斜线，只算一次。
            if fret.slide_in and "slide-stop" not in note.marks:
                note.marks.add("scoop" if fret.slide_in == "/" else "plop")
            if not fret.slide:
                continue
            arc = fret.slur_next or fret.arc == "start"
            legato = arc or fret.legato
            if fret.slide_next or legato:
                # 连奏滑音可以跨小节线（"sl." 印在斜线上方，后一个音在下一小节开头）。
                following = next((later for later in notes[index + 1 : index + 3] if any(item.string == fret.string for item in later.frets)), None)
                if following is not None and legato:
                    # 连奏滑音写两音之间的滑音；数字下面另画了弧线的再写连线。
                    note.marks.add("slide-start")
                    following.marks.add("slide-stop")
                    if arc:
                        note.marks.add("slur-start")
                        following.marks.add("slur-stop")
                    continue
                if following is not None and fret.slide_x is not None:
                    # 只有一道斜线：五线谱上看得出归谁就按五线谱（滑出画在前一个符头那儿，滑入画在后一个符头那儿）；
                    # 看不出时，离前一个音近是它滑出，离后一个音近是后一个音滑入。
                    target = next(item for item in following.frets if item.string == fret.string)
                    # 五线谱上找不到斜笔时看 TAB 上斜线离谁近；滑出比滑入常见得多，离后一个数字近一倍才算滑入。
                    if note.slide_owner == "in" or (note.slide_owner is None and 2 * (target.left - fret.slide_x) < fret.slide_x - fret.right):
                        following.marks.add("scoop" if fret.slide == "/" else "plop")
                        continue
            note.marks.add("doit" if fret.slide == "/" else "falloff")


def _link_across_bars(measures: list[ScoreMeasure]) -> None:
    """跨过小节线的弧线，两格各看得到靠着音的一截。带 "sl." 的滑音两头都有：连奏滑音另画了弧线。
    MuseScore 的延音跨小节后照样印数字（GP 印成带括号的）：小节最后一个音的弧线往右伸出去，
    下一小节头一个音左边有弧线伸进来（或前一道弧线认得全、一直到小节线），两个音同弦同品，才算延音。"""
    for measure, following in zip(measures, measures[1:]):
        if not measure.notes or not following.notes:
            continue
        last, first = measure.notes[-1], following.notes[0]
        for fret in last.frets:
            if fret.slide and fret.legato and fret.arc_out and any(item.string == fret.string and item.arc_in for item in first.frets):
                fret.slur_next = True
        same = [(fret.string, fret.fret, fret.dead) for fret in last.frets] == [(fret.string, fret.fret, fret.dead) for fret in first.frets]
        if last.rest or first.rest or last.grace or first.grace or not last.frets or not same or first.tie_from_previous:
            continue
        if all(a.arc_next or (a.arc_out and b.arc_in) for a, b in zip(last.frets, first.frets)):
            last.tie_to_next, first.tie_from_previous = True, True
            _clear_tied(last, first)


def _clear_tied(first: ScoreNote, second: ScoreNote) -> None:
    """定成延音以后，两个音之间的弧线用掉了；这道弧线的半截被看成斜线的，滑音也去掉。"""
    first.frets = [replace(fret, arc=None, arc_next=False, slur_next=False, slide=None, slide_next=False, slide_x=None, legato=False) for fret in first.frets]
    second.frets = [replace(fret, arc=None if fret.arc == "stop" else fret.arc, slide_in=None) for fret in second.frets]


def _link_arcs(measures: list[ScoreMeasure]) -> None:
    """TAB 数字上搭着的弧线变成击弦、勾弦：从弧线起头的音，沿同一根弦往后走到弧线收尾的音（最多 4 个音）；
    每两个相邻的音，后一个品位高是击弦（hammer-on），低是勾弦（pull-off）。没找到收尾的，只连到下一个音。"""
    notes = [note for measure in measures for note in measure.notes if not note.rest and note.frets]
    for index, note in enumerate(notes):
        start = next((fret for fret in note.frets if fret.arc == "start"), None)
        if start is None:
            # 分开画的弧线：只连到同一根弦上的下一个音。
            linked = next((fret for fret in note.frets if fret.arc_next), None)
            if linked is not None and ({"hammer", "pull", "slide-start"} & note.marks):
                # 已经在一串击勾弦（或滑音）里了：同一道弧线，不另起一段。
                continue
            following = next((later for later in notes[index + 1 : index + 3] if linked and any(item.string == linked.string for item in later.frets)), None)
            if linked is not None and following is not None:
                b = next(item for item in following.frets if item.string == linked.string)
                if b.fret != linked.fret:
                    kind = "hammer" if b.fret > linked.fret else "pull"
                    note.marks.update((kind, "slur-start"))
                    following.marks.update((f"{kind}-stop", "slur-stop"))
            continue
        chain = [note]
        for later in notes[index + 1 : index + 5]:
            fret = next((item for item in later.frets if item.string == start.string), None)
            if fret is None:
                break
            chain.append(later)
            if fret.arc == "stop":
                break
        if not any(item.string == start.string and item.arc == "stop" for item in chain[-1].frets):
            chain = chain[:2]
        if len(chain) < 2:
            continue
        chain[0].marks.add("slur-start")
        chain[-1].marks.add("slur-stop")
        for first, second in zip(chain, chain[1:]):
            a = next(item for item in first.frets if item.string == start.string)
            b = next(item for item in second.frets if item.string == start.string)
            # 弧线下面是滑音（斜线连着）的两个音，交给 _link_slides 写成连奏滑音。
            if a.fret == b.fret or a.slide_next:
                continue
            kind = "hammer" if b.fret > a.fret else "pull"
            first.marks.add(kind)
            second.marks.add(f"{kind}-stop")


def _link_filled(measures: list[ScoreMeasure], filled: list[ScoreNote]) -> None:
    """按五线谱符头补出来的音，配滑音、弧线时还是占位休止，被跳过了：补好以后和紧挨着的前一个音接上（要在同一根弦上）。
    前一个音的滑音（连着它的连线）终点落到了再后面的音上，挪回补的音；前一个音的弧线没找到收尾的，接成击弦、勾弦。"""
    notes = [note for measure in measures for note in measure.notes if not note.rest and note.frets]
    for index, note in enumerate(notes[1:], start=1):
        if not any(note is item for item in filled):
            continue
        before, target = notes[index - 1], note.frets[0]
        source = next((fret for fret in before.frets if fret.string == target.string), None)
        if source is None:
            continue
        if "slide-start" in before.marks:
            later = next((item for item in notes[index + 1 : index + 3] if "slide-stop" in item.marks), None)
            if later is not None:
                moved = later.marks & ({"slide-stop", "slur-stop"} if "slur-start" in before.marks else {"slide-stop"})
                later.marks -= moved
                note.marks |= moved
        elif (source.arc == "start" or source.arc_next) and source.fret != target.fret and not before.marks & {"hammer", "pull", "slur-start"}:
            kind = "hammer" if target.fret > source.fret else "pull"
            before.marks |= {kind, "slur-start"}
            note.marks |= {f"{kind}-stop", "slur-stop"}


def _merge_slurs(measures: list[ScoreMeasure]) -> None:
    """一道弧线跨几个音（装饰音 → 击弦 → 勾弦）：中间的音既收一段又起一段时，合成一段连线。"""
    for measure in measures:
        for note in measure.notes:
            if {"slur-start", "slur-stop"} <= note.marks:
                note.marks -= {"slur-start", "slur-stop"}


def _link_ties(measures: list[ScoreMeasure]) -> None:
    """延音：后半个音没写品位的抄前一个音的；前一个音记上"延到下一个"。可以跨小节。"""
    previous: ScoreNote | None = None
    hidden = 0  # 后半个音带括号、或者不印数字的延音
    printed: list[tuple[ScoreNote, ScoreNote]] = []  # 后半个音照样印着数字的
    for measure in measures:
        for note in measure.notes:
            if note.grace:
                # 装饰音后面紧跟带括号的同一个音：括号音是从装饰音延下来的（GP 画成装饰音连到主音的延音线）。
                previous = note
                continue
            if previous is not None and previous.grace and note.tie_from_previous:
                if not note.frets or {(f.string, f.fret) for f in note.frets} != {(f.string, f.fret) for f in previous.frets}:
                    previous = None
            if note.rest:
                previous = None
                continue
            if note.tie_from_previous:
                same_height = (
                    previous is not None
                    and (note.staff_y is None or previous.staff_y is None or abs(note.staff_y - previous.staff_y) < 0.3)
                )
                if previous is None or (not note.frets and not same_height):
                    note.tie_from_previous = False
                    if not note.frets:
                        note.rest = True
                        note.placeholder = True
                        measure.issues.append("有音、TAB 没读到，先用休止占位")
                        # 占位休止多半是多认出的符头（按拍号修正时会去掉）：不打断前后的延音线。
                        continue
                elif not note.frets and note.tie_arc is False:
                    # 五线谱上两个音之间看得到、却没有延音弧线：是同一个音再弹一次，TAB 上的数字没读出来。
                    note.tie_from_previous = False
                    note.frets = [
                        replace(fret, paren=False, slide=None, slide_next=False, slide_in=None, slide_x=None, arc=None, arc_next=False, slur_next=False, legato=False)
                        for fret in previous.frets
                    ]
                    measure.issues.append("TAB 没读到、五线谱上没有延音弧线：按前一个音补成重复音")
                else:
                    if not note.frets:
                        # TAB 上没印数字的延音：前一个音后面的斜线、弧线是前一个音的，不抄过来。
                        note.frets = [
                            replace(fret, paren=True, slide=None, slide_next=False, slide_in=None, slide_x=None, arc=None, arc_next=False, slur_next=False, legato=False)
                            for fret in previous.frets
                        ]
                    elif not {(f.string, f.fret) for f in note.frets if f.paren} <= {(f.string, f.fret) for f in previous.frets}:
                        # 括号音该和前一个音同弦同品：对不上多半是数字或括号认错了。不接延音，品位照读到的写，留给人核对。
                        note.tie_from_previous = False
                        measure.issues.append("带括号的音和前一个音不在同一弦同一品：没接延音，请核对")
                    previous.tie_to_next = note.tie_from_previous
                    hidden += note.tie_from_previous
            elif previous is not None and not previous.grace and (note.tie_arc or (note.tie_arc is None and len(note.frets) > 1)) and len(previous.frets) == len(note.frets):
                # 有的软件延音的后半个音在 TAB 上照样印数字：同弦同品、五线谱和 TAB 上两个音之间都画着弧线，就是延音，不是再弹一次。
                # 和弦几个符头不一定量到同一个，五线谱上没比成（None）时，TAB 上每根弦都有弧线也算。
                pairs = list(zip(previous.frets, note.frets))
                if all((a.string, a.fret, a.dead, b.dead) == (b.string, b.fret, False, False) and (a.arc_next or (a.arc, b.arc) == ("start", "stop")) for a, b in pairs):
                    printed.append((previous, note))
            previous = note
    # 一份谱里延音只有一种画法：大多不印数字的谱里，两个数字都印着、中间一道弧线的是连奏，后一个音照样弹。
    if len(printed) >= hidden:
        for first, second in printed:
            second.tie_from_previous = first.tie_to_next = True
            _clear_tied(first, second)


def _x_frets(event: Event, frets: list[FretNote]) -> list[FretNote]:
    """五线谱上画 X 形符头、TAB 上照样印品位数字的闷音：品位留着，记成闷音。和弦分不清是哪个音，不管。"""
    return [replace(fret, dead=True) for fret in frets] if event.x_head and len(frets) == 1 else frets


def _pair(
    events: list[Event],
    groups: list[Onset],
    spacing: float,
    staff=None,
    find_stem=None,
    reserve: list[FretNote] | None = None,
    link=None,
) -> tuple[list[ScoreNote], list[str]]:
    """节奏事件按横坐标配上 TAB 发声组。

    五线谱上有音、TAB 上没有数字的：GP 常把延音的后半个音在 TAB 上省掉。先当作延音，
    等 _link_ties 看它和前一个音的符头是不是一样高，不一样高才改回休止占位。
    """
    issues: list[str] = []
    # TAB 上小一号的数字是装饰音：不占时值，五线谱上它那个小符头也不算一个节奏事件。
    # 装饰音总是紧挨在后面一个正常大小的音前面（3 个线距以内）；后面没有音的小号数字是被遮了一截的普通数字。
    def leads(group: Onset) -> bool:
        return any(0 < other.x - group.x <= 3.0 * spacing and not all(note.small for note in other.notes) for other in groups)

    graces = [group for group in groups if group.notes and all(note.small for note in group.notes) and leads(group)]
    remaining = [group for group in groups if group not in graces]
    placed: list[tuple[float, ScoreNote]] = []
    sources: list[tuple[Event, ScoreNote]] = []
    for group in graces:
        head = min((event for event in events if not event.rest), key=lambda event: abs(event.x - group.x), default=None)
        if head is not None and abs(head.x - group.x) <= 1.2 * spacing and all(
            abs(other.x - head.x) > abs(group.x - head.x) for other in remaining
        ):
            events = [event for event in events if event is not head]
        placed.append((group.x, ScoreNote(Fraction(0), frets=list(group.notes), kind="eighth", grace=True)))
    for event in events:
        if event.rest:
            # TAB 上同一位置有音（装饰音的小符头、被认成休止的符尾）就不是休止。
            if any(abs(group.x - event.x) <= 0.8 * spacing for group in groups):
                continue
            placed.append((event.x, _score_note(event, [])))
            continue
        match = min(remaining, key=lambda group: abs(group.x - event.x), default=None)
        if match is not None and abs(match.x - event.x) > 1.2 * spacing:
            match = None
        if match is not None:
            remaining.remove(match)
            if event.small and leads(match):
                placed.append((match.x, ScoreNote(Fraction(0), frets=list(match.notes), kind="eighth", grace=True)))
                continue
        frets_found = match.notes if match is not None else _from_reserve(reserve or [], event.x, spacing)
        if (
            match is not None
            and frets_found
            and all(fret.dead for fret in frets_found)
            and not event.crossed
            and not event.hollow
            and find_stem is not None
            and event.head_y is not None
        ):
            # TAB 上是闷音 X，五线谱上却认出一个实心符头：多半是符杠末端那一坨被当成了符头（X 符头本身常认不出来）。
            # 按 X 的符干重新量一遍，符头位置差出一个半线距以上就信符干。
            alt = find_stem(match.x)
            if alt is not None and alt.head_y is not None and abs(alt.head_y - event.head_y) > 1.5 * spacing:
                event = alt
        note = _score_note(event, _x_frets(event, frets_found))
        if 0 < len(frets_found) < event.heads:
            # 和弦里延下来的那几个音 TAB 上常不印：说不准印着的是哪个符头，不拿高度去对音高，照实说少写了。
            issues.append(f"五线谱符头和 TAB 品位对不上：和弦有 {event.heads} 个符头、TAB 只印了 {len(frets_found)} 个数字，少写了音（多半是延下来的），请核对")
        elif staff is not None and event.head_y is not None:
            note.staff_y = (event.head_y - staff.top) / staff.spacing
            if frets_found and all(fret.dead for fret in frets_found) and (event.crossed or event.hollow) and event.stem_up is not None:
                note.staff_y += 0.5 if event.stem_up else -0.5
        placed.append((event.x, note))
        sources.append((event, note))
    added: list[tuple[Event, ScoreNote]] = []
    # 粗体的 X 常只有一帧读得够有把握，过不了投票：五线谱上同一位置的符干也接着 X 形符头，就是闷音。
    for stray in sorted((note for note in reserve or [] if note.dead), key=lambda note: -note.score):
        if any(abs(x - stray.x) <= 0.8 * spacing for x in [x for x, _note in placed] + [group.x for group in remaining]):
            continue
        found = find_stem(stray.x) if find_stem is not None else None
        if found is not None and found.x_head:
            remaining.append(Onset(x=stray.x, notes=[replace(stray, slide=None, slide_next=False, slide_in=None, slide_x=None, arc=None, arc_next=False, slur_next=False, legato=False)]))
    for group in remaining:
        # 五线谱上没认出符头（X 形闷音符头、被背景盖住）：同一位置有符干就按符干补上这个音；
        # 没有符干的，看是不是全音符。
        found = find_stem(group.x) if find_stem is not None else None
        if found is not None and not found.duration:
            # 数字没看出小一号（宽的 4、粘着一截弦线），五线谱上的符头是小一号的：也是装饰音。后面没有音的照样按符尾算。
            if leads(group):
                placed.append((group.x, ScoreNote(Fraction(0), frets=list(group.notes), kind="eighth", grace=True)))
                continue
            found.duration = BASE[min(found.beams, 3)]
        if found is not None and not any(abs(x - found.x) < 0.5 * spacing for x, _note in placed):
            note = _score_note(found, _x_frets(found, group.notes))
            if staff is not None and found.head_y is not None:
                note.staff_y = (found.head_y - staff.top) / staff.spacing
            placed.append((group.x, note))
            added.append((found, note))
            continue
        issues.append(f"x={group.x:.0f} TAB 有音、五线谱没对上：" + "+".join(f"{n.string}弦{n.fret}品" for n in group.notes))
    if added and link is not None:
        link([event for event, _note in sources], [event for event, _note in added])
        for event, note in sources + added:
            note.beam_next = event.beam_next
    placed.sort(key=lambda item: item[0])
    for x, note in placed:
        note.x = x
    return [note for _x, note in placed], issues


def _slide_owners(image: np.ndarray, staff, notes: list[ScoreNote]) -> None:
    """TAB 上两个音之间的一道斜线，GP 画滑出（前一个音）和滑入（后一个音）都一样；五线谱上分得开：
    斜笔的中点和它那个音的符头一样高（粗体字的谱里滑出从符头往外走、滑入走到符头为止，差半个线距），
    横向离它也总是一样远：滑出的左端在符头中心右边约 1.05 个线距，滑入的右端在符头中心左边约 0.87 个。"""
    spacing = staff.spacing
    ink = (image < 128).astype(np.uint8)
    length = max(9, int(round(1.5 * spacing)))
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1)))
    tall = max(9, int(round(1.2 * spacing)))
    stems = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, tall)))
    strokes = cv2.subtract(cv2.subtract(ink, lines), stems)
    # 斜笔被谱线切成上下两截：竖着接回去。
    strokes = cv2.morphologyEx(strokes, cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8))
    sounding = [note for note in notes if not note.rest and not note.grace and note.frets and note.x is not None and note.staff_y is not None]
    for first, second in zip(sounding, sounding[1:]):
        fret = next((item for item in first.frets if item.slide and item.slide_next), None)
        if fret is None:
            continue
        ay = staff.top + first.staff_y * spacing
        by = staff.top + second.staff_y * spacing
        x0, x1 = int(first.x + 0.5 * spacing), int(second.x - 0.3 * spacing)
        y0, y1 = int(min(ay, by) - 1.5 * spacing), int(max(ay, by) + 1.5 * spacing)
        x0, y0 = max(0, x0), max(0, y0)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        window = strokes[y0:y1, x0:x1]
        count, labels, stats, _centroids = cv2.connectedComponentsWithStats(window, connectivity=8)
        best = None
        for index in range(1, count):
            x, y, w, h, area = (int(value) for value in stats[index])
            if not (0.3 * spacing <= w <= 2.0 * spacing and 0.3 * spacing <= h <= 2.0 * spacing) or area > 0.5 * w * h:
                continue
            ys, xs = np.nonzero(labels[y : y + h, x : x + w] == index)
            if xs.size < 4 or np.std(xs) == 0:
                continue
            slope = float(np.corrcoef(xs, ys)[0, 1])
            # "/" 往右上（行号变小，相关为负），"\\" 往右下。
            if (fret.slide == "/") != (slope < -0.5) or abs(slope) < 0.5:
                continue
            if best is None or area > best[0]:
                best = (area, x0 + x, x0 + x + w, y0 + y + h / 2.0)
        if best is None:
            continue
        _area, left, right, middle = best
        sign = 1.0 if fret.slide == "/" else -1.0
        beyond, short = sign * (ay - middle) / spacing, sign * (middle - by) / spacing
        leaving = min(abs(beyond), abs(beyond - 0.5)) + abs((left - first.x) / spacing - 1.05)
        arriving = min(abs(short), abs(short - 0.5)) + abs((second.x - right) / spacing - 0.87)
        if abs(ay - by) < 0.1 * spacing:
            # 前后同一个音，高低帮不上忙，两边的间距又差不多时算滑入：滑出去再弹同一个音的谱上基本见不到。
            arriving -= 0.15
        first.slide_owner = "in" if arriving < leaving else "out"


def _tie_arcs(images: list[np.ndarray], staff, notes: list[ScoreNote]) -> None:
    """同一小节里两个一样高的相邻音之间，五线谱上有没有延音弧线（记在后一个音的 tie_arc 上）。

    GP 把小节内延音的后半个音在 TAB 上省掉，只在五线谱上画一道弧线；跨小节线的写成括号数字，不用看。
    弧线在符头上方或下方（两边都看），离符头中心 1.8 个线距以内（有的字体弧线平平地夹在两个符头之间，两头几乎和符头中心一样高）：
    抹掉谱线、符干、实心符头后，在那条带里找弯的细墨块（借用 TAB 击勾弦的 _arcs），够宽、在两个音中间。几帧里有一帧看到就算。
    """
    from video2score.tab import _arcs

    spacing = staff.spacing
    sounding = [note for note in notes if not note.rest and not note.grace and note.x is not None and note.staff_y is not None]
    pairs = [(first, second) for first, second in zip(sounding, sounding[1:]) if abs(first.staff_y - second.staff_y) < 0.3]
    if not pairs:
        return
    strokes_list = []
    loose = []
    for image in images:
        # 延音线只有一像素粗，抗锯齿后偏灰：门槛放宽一些。谱线发虚的谱上弧线也粗（平均到 0.38 个线距）：用平常的门槛，粗细放宽到 0.4。
        black = image <= 145
        crisp = _without_soft_lines(black, 255 - image.astype(np.int16), staff.lines, spacing)
        ink = (image < 170 if crisp is black else crisp).astype(np.uint8)
        stroke = 0.25 if crisp is black else 0.4
        length = max(9, int(round(1.5 * spacing)))
        # 只抹谱线那几行上的长横线：长延音线的底部也是一段平的长横线，不能一起抹掉。
        # 谱线只有一两像素粗，只抹线上那一行和上下各一行：贴着谱线走的弧线中段比它粗，还能留下一截。
        band = np.zeros_like(ink)
        crossing = np.zeros_like(ink)
        touching = np.zeros_like(ink)
        for line in staff.lines:
            row = int(round(line))
            band[max(0, row - 1) : row + 2] = 1
            # 谱线上下两行（谱线那三行以外）左右两列内都有墨：弧线斜着穿过谱线的地方，这几列的谱线留着，弧线才不断。
            if 2 <= row < ink.shape[0] - 2:
                above = cv2.dilate(ink[row - 2 : row - 1], np.ones((1, 5), np.uint8))
                below = cv2.dilate(ink[row + 2 : row + 3], np.ones((1, 5), np.uint8))
                crossing[max(0, row - 1) : row + 2] = above & below
                touching[max(0, row - 1) : row + 2] = above | below
        long = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1))) & band
        lines = long & (1 - crossing)
        tall = max(9, int(round(1.2 * spacing)))
        stems = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, tall)))
        # 实心符头也抹掉（再往外扩一像素）：小的延音弧线紧贴着符头，不抹会连成一块。
        size = max(3, int(round(0.4 * spacing)))
        heads = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
        # 弧线底部压在谱线上时，弧线加谱线也有半个线距厚，开运算会留下一条扁长块：不到 0.55 个线距高的不是符头，不抹。
        count, labels, stats, _centroids = cv2.connectedComponentsWithStats(heads, connectivity=8)
        flat = [index for index in range(1, count) if stats[index][cv2.CC_STAT_HEIGHT] < 0.55 * spacing]
        if flat:
            heads[np.isin(labels, flat)] = 0
        heads = cv2.dilate(heads, np.ones((3, 3), np.uint8))
        strokes = cv2.subtract(cv2.subtract(cv2.subtract(ink, lines), stems), heads)
        strokes_list.append((strokes, stroke))
        # 弧线顶（底）顺着谱线走一段时，只从一边贴着谱线，按上面的抹法会断成三截：另存一份只抹两边都没墨的谱线，
        # 前面每帧都没找到时再看（一律这样抹会让别的弧线连上谱线残段、量不准弯度）。
        loose.append((cv2.subtract(cv2.subtract(cv2.subtract(ink, long & (1 - touching)), stems), heads), stroke))
    # 只用第一帧看两个音中间有没有别的竖笔（升降号、别的音的符干）：有的话那儿挤，弧线常画走样（括号里的音、V 形连线），不下结论。
    first_ink = (images[0] < 128).astype(np.uint8)
    tall = max(9, int(round(1.2 * spacing)))
    verticals = cv2.morphologyEx(first_ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, tall)))
    for first, second in pairs:
        y = staff.top + (first.staff_y + second.staff_y) / 2.0 * spacing
        x0, x1 = int(first.x + 0.2 * spacing), int(second.x - 0.2 * spacing)
        gap = x1 - x0
        # 弧线画在哪一侧就看哪一侧：带符尾的音，符尾的竖边在符干那一侧，不碍着另一侧的弧线。
        columns = slice(max(0, int(first.x + spacing)), max(0, int(second.x - spacing)))
        clear = [side for side in (-1, 1) if not verticals[max(0, int(min(y, y + 2.0 * side * spacing))) : max(0, int(max(y, y + 2.0 * side * spacing))), columns].any()]
        if not clear:
            continue
        found = False
        for strokes, stroke in strokes_list + loose:
            x0c, x1c = max(0, x0), min(strokes.shape[1], x1)
            if x1c - x0c < 3:
                continue
            for side in clear:
                y0 = int(round(y - 1.8 * spacing if side < 0 else y + 0.05 * spacing))
                y1 = int(round(y - 0.05 * spacing if side < 0 else y + 1.8 * spacing))
                y0, y1 = max(0, y0), min(strokes.shape[0], y1)
                if y1 - y0 < 3:
                    continue
                window = strokes[y0:y1, x0c:x1c].astype(bool)
                spans = sorted(_arcs(window, side, spacing, min_width=0.5, along=True, stroke=stroke))
                # 弧顶正好压在谱线上走一段，跟着谱线抹掉了，剩左右两截：中间的空不比哪一截长，就当一道。
                spans += [(a[0], b[1]) for a, b in zip(spans, spans[1:]) if 0 < b[0] - a[1] <= min(a[1] - a[0], b[1] - b[0])]
                # 挨得近的两个音之间的弧线只有半个多线距宽：够宽（半个线距、两音间距的三成以上）、居中就算。
                if any(
                    right - left >= max(0.5 * spacing, 0.3 * gap) and 0.2 * gap <= (left + right) / 2.0 <= 0.8 * gap
                    for left, right in spans
                ):
                    found = True
                    break
            if found:
                break
        # 有一侧看不清时，没找到不等于没有。
        second.tie_arc = found or (False if len(clear) == 2 else None)


def _from_reserve(reserve: list[FretNote], x: float, spacing: float) -> list[FretNote]:
    """五线谱上这个位置有音、投票结果里没有数字：各帧零星读到的数字里，每根弦取读到最多（按把握加权）、
    至少读到两次的那个品位。"""
    near = [note for note in reserve if abs(note.x - x) <= 0.8 * spacing and not note.small]
    chosen: list[FretNote] = []
    for string in sorted({note.string for note in near}):
        weights: dict[tuple[int, bool], float] = {}
        counts: dict[tuple[int, bool], int] = {}
        for note in near:
            if note.string == string:
                key = (note.fret, note.dead)
                weights[key] = weights.get(key, 0.0) + note.score
                counts[key] = counts.get(key, 0) + 1
        (fret, dead), _weight = max(weights.items(), key=lambda item: item[1])
        # 只在一帧里出现的是背景杂点：至少两次读到同一个品位才用。
        if counts[(fret, dead)] < 2:
            continue
        best = max((note for note in near if note.string == string and note.fret == fret and note.dead == dead), key=lambda note: note.score)
        # 零星读数只取品位：它旁边的斜线、弧线多半也是同一处画面不干净读出来的。
        chosen.append(replace(best, slide=None, slide_next=False, slide_in=None, slide_x=None, arc=None, arc_next=False, slur_next=False, legato=False))
    return chosen

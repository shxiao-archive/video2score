"""Pair standard-notation rhythmic events with TAB frets, assign arcs, slides, bends, and vibrato to specific notes, and link markings across barlines.

Re-exported by tabscore.
"""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
import cv2
import numpy as np
from video2score.rhythm import BASE, Event, _without_soft_lines
from video2score.rhythm_heads import _line_rows, _ring_score
from video2score.tab import FretNote, Onset
from video2score.tabscore_model import ScoreMeasure, ScoreNote


def _link_bends(measures: list[ScoreMeasure]) -> None:
    """Attach each bend arrow to the nearest preceding note (or the last note of the previous measure if the arrow precedes all notes in this bar, i.e., a bend curve crossing the barline).
    Walk back through tied parenthesized continuations to reach the actually plucked note (a chord with only some voices tied over is itself plucked)."""
    from video2score.refxml import bend_amount

    sounding = [(index, note) for index, measure in enumerate(measures) for note in measure.notes if not note.rest and not note.grace and note.frets]
    unsized = False
    for index, measure in enumerate(measures):
        for x, amount, spacing, *rest in measure.bends:
            hooked, string = (*rest, False, 0)[:2]
            before = [position for position, (owner, note) in enumerate(sounding) if owner == index and note.frets[0].x < x - 0.3 * spacing]
            if before:
                position = before[-1]
            else:
                earlier = [position for position, (owner, _note) in enumerate(sounding) if owner < index]
                if not earlier:
                    continue
                position = earlier[-1]
            while not hooked and position > 0 and sounding[position][1].tie_from_previous is True:
                position -= 1
            if not amount:
                amount = 2.0
                if not unsized:
                    measure.issues.append("推弦箭头没印推多少，都先按推全音写，请核对")
                unsized = True
            bent = sounding[position][1]
            if all(fret.string != string for fret in bent.frets):
                # Straight down on a chord: a voice bent up to the pitch of the next higher one (neighbouring strings a fourth, once a third apart), otherwise the top one.
                string = next((low.string for high, low in zip(bent.frets, bent.frets[1:]) if low.string == high.string + 1 and low.fret + amount - high.fret in (4, 5)), bent.frets[0].string)
            bent.mark(f"bend-{bend_amount(str(amount))}", string)
            if hooked:
                continue  # Its arrow stands upright beside the number and is not taken for a slash or an arc
            # The bend curve extending right of the note is often misread as a slide-out or cross-bar legato slide:
            # strip those marks from the bent note and its tied continuations, plus any slide-stop on the following note.
            end = position
            while end + 1 < len(sounding) and sounding[end + 1][1].tie_from_previous is True:
                end += 1
            for _owner, note in sounding[position : end + 1]:
                note.marks -= {"slide-start", "slur-start", "slide-stop", "slur-stop", "doit", "falloff"} if note is not sounding[position][1] else {"slide-start", "slur-start", "doit", "falloff"}
            if end + 1 < len(sounding):
                sounding[end + 1][1].marks -= {"slide-stop", "slur-stop"}


def _link_vibrato(measures: list[ScoreMeasure]) -> None:
    """Pair vibrato marks as GP exports wavy lines: start on the vibrato note, stop on the next sounding note (may cross barlines)."""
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
    """Final pre-export integrity pass: drop orphaned endpoints of paired notations and log them to issues; never alters pitches, frets, or durations.
    Earlier passes (meter repair, simile copying, multirest expansion, held-tail trimming) can break previously paired marks.
    Ties connect only immediately adjacent notes (rests break them), voice by voice: fill a missing start if string/fret match, otherwise clear both ends."""
    previous: ScoreNote | None = None
    owner: ScoreMeasure | None = None
    opened: dict[str, tuple[ScoreMeasure, ScoreNote]] = {}
    for measure in measures:
        bracket: ScoreNote | None = None
        for note in measure.notes:
            sounding = not note.rest and bool(note.frets)
            before = previous if previous is not None and not previous.rest and previous.frets else None
            started = before.tied_out if before is not None else frozenset()
            stopped = note.tied_in if sounding else frozenset()
            # Tie stops are observed directly on the image (parenthesized or omitted digit), while starts are inferred: fill a missing start on matching string/fret, else clear both.
            held = stopped & note.shared(before) if before is not None else frozenset()
            if held != stopped:
                note.tie_from_previous = note.tie_flag(held, note.frets)
                measure.issues.append("延音终点前面不是同弦同品的音，去掉了延音")
            if held != started:
                before.tie_to_next = note.tie_flag(held, before.frets)
                if held - started:
                    owner.issues.append("延音起点缺了，按后一个音同弦同品补上")
                if started - held:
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
                # Tuplet brackets never cross barlines: drop any unmatched start or stop (while keeping the tuplet duration ratio).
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
            # Followed by a multi-measure rest or end of score: break the outgoing tie here.
            previous.tie_to_next = False
            owner.issues.append("延音起点后面没有音了，去掉了延音")
        if measure.rests_after:
            previous = None
    for start, _stop, name in _PAIRS:
        # Vibrato stops were already paired in _link_vibrato; an unclosed vibrato can only be on the final note of the piece—keep it, as GP only requires start.
        if start in opened and start != "vibrato-start":
            where, note = opened[start]
            note.marks.discard(start)
            where.issues.append(f"{name}只有起点，去掉了")


def _score_note(event: Event, frets: list[FretNote]) -> ScoreNote:
    """Convert a rhythmic Event + frets into a ScoreNote. Non-rest events without frets are treated as tied continuations whose frets are copied later in _link_ties."""
    if event.hollow and frets and all(fret.dead for fret in frets):
        # An X dead-notehead is never a hollow half note: the two crossing strokes were misread as an open ring; recompute duration from beam count.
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
        x=event.x,
    )
    if not event.rest:
        note.strum = event.strum
        note.tie_from_previous = not event.strum and (not frets or any(fret.paren for fret in frets))
    if event.staccato:
        note.marks.add("staccato")
    if event.accent:
        note.marks.add(event.accent)
    if event.stem_up is not None:
        note.stem = "up" if event.stem_up else "down"
    note.beam_next = event.beam_next
    return note


def _link_slides(measures: list[ScoreMeasure]) -> None:
    """Convert TAB slide slashes into playing-technique marks.

    - Slash between two notes accompanied by an arc or "sl.": legato slide (slide + optional slur);
    - Bare slash between two notes: closer to the first note -> slide-out ("/" doit, "\\" falloff); closer to the second -> slide-in ("/" scoop, "\\" plop);
    - No following note -> slide-out; leading slash before a note -> slide-in.
    """
    notes = [note for measure in measures for note in measure.notes if not note.rest and note.frets]
    last = {id(measure.notes[-1]) for measure in measures if measure.notes}
    for index, note in enumerate(notes):
        # A voice ringing on over the barline does not slide: what looks like a slash there is an end of its tie arc.
        sliding = [replace(fret, slide=None if id(note) in last and fret.string in note.tied_out else fret.slide, slide_in=None if fret.string in note.tied_in else fret.slide_in) for fret in note.frets]
        # The voices of a chord slide together under one arc.
        joined = [fret for fret in sliding if fret.slide and fret.slide_next]
        together = "arc" if any(fret.slur_next or fret.arc == "start" for fret in joined) else "text" if any(fret.legato for fret in joined) else None
        if together is None and len(joined) > 1 and index + 1 < len(notes):
            # Bare slashes side by side, each midway between two numbers: the whole chord moves to the next one.
            ends = {fret.string: fret.left for fret in notes[index + 1].frets}
            if all(fret.slide_x is not None and fret.string in ends and abs(fret.slide_x - (fret.right + ends[fret.string]) / 2) <= 0.2 * (ends[fret.string] - fret.right) for fret in joined):
                together = "slash"
        for fret in sliding:
            # The right half of an incoming slide slash near the destination digit can also be detected as slide_in; count it only once.
            if fret.slide_in and "slide-stop" not in note.marks:
                note.mark("scoop" if fret.slide_in == "/" else "plop", fret.string)
            if not fret.slide:
                continue
            arc = fret.slur_next or fret.arc == "start"
            legato = arc or fret.legato or bool(together) and fret.slide_next
            arc = arc or together == "arc" and fret.slide_next
            if fret.slide_next or legato:
                # Legato slides may cross barlines ("sl." printed above the slash with the destination note starting the next bar).
                following = next((later for later in notes[index + 1 : index + 3] if any(item.string == fret.string for item in later.frets)), None)
                if following is not None and legato:
                    # Emit paired slide for legato slide; also emit slur if an arc is drawn under/over the digits.
                    note.mark("slide-start", fret.string)
                    following.mark("slide-stop", fret.string)
                    if arc:
                        note.mark("slur-start", fret.string)
                        following.mark("slur-stop", fret.string)
                    continue
                if following is not None and fret.slide_x is not None:
                    # Bare slash between two notes: follow staff ownership if known (slide-out sits by the first notehead, slide-in by the second);
                    # otherwise judge by horizontal proximity on TAB.
                    target = next(item for item in following.frets if item.string == fret.string)
                    # When no staff slash is found, compare TAB gap; slide-outs are much more common, so require the slash to be twice as close to the next digit for slide-in.
                    if note.slide_owner == "in" or (note.slide_owner is None and 2 * (target.left - fret.slide_x) < fret.slide_x - fret.right):
                        following.mark("scoop" if fret.slide == "/" else "plop", fret.string)
                        continue
            note.mark("doit" if fret.slide == "/" else "falloff", fret.string)


def _link_across_bars(measures: list[ScoreMeasure]) -> None:
    """Link arcs that cross barlines, where each bar sees only the half adjoining its note.
    For "sl." slides with outgoing + incoming stubs, mark a legato slur. For MuseScore-style cross-bar ties that still print
    the destination digit (unlike GP's parenthesized digits), treat matching string/fret notes as tied when an arc reaches the
    barline or stubs appear on both sides."""
    for measure, following in zip(measures, measures[1:]):
        if not measure.notes or not following.notes:
            continue
        last, first = measure.notes[-1], following.notes[0]
        for fret in last.frets:
            if fret.slide and fret.legato and fret.arc_out and any(item.string == fret.string and item.arc_in for item in first.frets):
                fret.slur_next = True
        if last.rest or first.rest or last.grace or first.grace or first.tie_from_previous:
            continue
        # Chords that change around a held voice tie only that voice; every voice kept on both sides needs its arc.
        kept = [(a, b) for a in last.frets for b in first.frets if (a.string, a.fret, a.dead) == (b.string, b.fret, b.dead)]
        if kept and all(a.arc_next or (a.arc_out and b.arc_in) for a, b in kept):
            _clear_tied(last, first, frozenset(a.string for a, _b in kept))


def _clear_tied(first: ScoreNote, second: ScoreNote, strings: frozenset[int]) -> None:
    """Tie the voices on `strings` whose digits are printed on both notes: consume the intervening arcs and clear any slide flags misread from half of such an arc."""
    first.tie_to_next, second.tie_from_previous = ScoreNote.tie_flag(strings, first.frets), ScoreNote.tie_flag(strings, second.frets)
    first.frets = [replace(fret, arc=None, arc_next=False, slur_next=False, slide=None, slide_next=False, slide_x=None, legato=False) if fret.string in strings else fret for fret in first.frets]
    second.frets = [replace(fret, arc=None if fret.arc == "stop" else fret.arc, slide_in=None) if fret.string in strings else fret for fret in second.frets]


def _link_arcs(measures: list[ScoreMeasure]) -> None:
    """Convert arcs spanning TAB digits into hammer-ons and pull-offs: walk from an arc's start note along the same string
    to its stop note (up to 4 notes); ascending fret -> hammer-on, descending fret -> pull-off. If no stop is found, link only to the next note."""
    notes = [note for measure in measures for note in measure.notes if not note.rest and note.frets]
    for index, note in enumerate(notes):
        start = next((fret for fret in note.frets if fret.arc == "start"), None)
        if start is None:
            # Separate per-pair arc: link only to the next note on the same string.
            if {"hammer", "pull", "slide-start"} & note.marks:
                # Already part of a hammer/pull chain or slide: same arc, do not open a duplicate slur.
                continue
            # shortcut: one voice of a chord gets the technique even when each has its arc; write it on all once the reference scores do.
            for linked in (fret for fret in note.frets if fret.arc_next):
                following = next((later for later in notes[index + 1 : index + 3] if any(item.string == linked.string for item in later.frets)), None)
                b = next((item for item in following.frets if item.string == linked.string), None) if following is not None else None
                if b is not None and b.fret != linked.fret and not b.dead and not linked.dead:
                    kind = "hammer" if b.fret > linked.fret else "pull"
                    for owner, marks in ((note, (kind, "slur-start")), (following, (f"{kind}-stop", "slur-stop"))):
                        for mark in marks:
                            owner.mark(mark, linked.string)
                    break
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
        chain[0].mark("slur-start", start.string)
        chain[-1].mark("slur-stop", start.string)
        for first, second in zip(chain, chain[1:]):
            a = next(item for item in first.frets if item.string == start.string)
            b = next(item for item in second.frets if item.string == start.string)
            # Pairs connected by a slide slash under the arc are handled as legato slides in _link_slides.
            if a.fret == b.fret or a.slide_next or a.dead or b.dead:
                continue
            kind = "hammer" if b.fret > a.fret else "pull"
            first.mark(kind, start.string)
            second.mark(f"{kind}-stop", start.string)


def _link_filled(measures: list[ScoreMeasure], filled: list[ScoreNote]) -> None:
    """Reconnect notes filled from staff noteheads to their immediate predecessor on the same string (they were still placeholder rests during slide/arc linking).
    If the previous note's slide/slur stop overshot onto a later note, pull it back to the filled note; if its arc was unclosed, form a hammer-on or pull-off."""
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
    """Merge adjacent slurs across a multi-note chain (e.g., grace -> hammer-on -> pull-off): when an interior note carries both slur-stop and slur-start, remove both to form one continuous slur."""
    for measure in measures:
        for note in measure.notes:
            if {"slur-start", "slur-stop"} <= note.marks:
                note.marks -= {"slur-start", "slur-stop"}


# Staff spaces per semitone, averaged over the scale.
_STEP = 7 / 24


def _link_ties(measures: list[ScoreMeasure]) -> None:
    """Link tied notes across beats and barlines: copy frets from the preceding note when omitted on the tied continuation, and set tie_to_next on the origin.
    In chords, only the voices that match the preceding note are tied (`ScoreNote.tie_from_previous` then holds their strings)."""

    def copies(frets: list[FretNote], **changes) -> list[FretNote]:
        """Copy frets without the outgoing slides/arcs that belong to the original note."""
        return [replace(fret, slide=None, slide_next=False, slide_in=None, slide_x=None, arc=None, arc_next=False, slur_next=False, legato=False, **changes) for fret in frets]

    def arc_at(note: ScoreNote, height: float | None) -> bool | None:
        return next((seen for y, seen in note.arcs if height is not None and abs(y - height) < 0.3), None)

    def headed(note: ScoreNote, height: float) -> bool:
        return any(abs(y - height) < 0.3 for y in note.head_ys)

    def ringing(first: ScoreNote, chord: ScoreNote) -> list[FretNote]:
        """Voices of `first` held into `chord`, which has more noteheads than TAB digits: the string is free, the chord has a notehead at the voice's
        height, and a staff tie arc leads over to it. Where arcs cannot be judged (across a barline, crowded gap) the notehead alone will do, unless the
        printed digits merely repeat `first` (then the missing one is as likely an unread digit) or more voices qualify than noteheads are missing."""
        heights, own, taken = heads_of(first), heads_of(chord), {fret.string for fret in chord.frets}
        spare = [y for y in chord.head_ys if y not in own.values()]
        for fret in first.frets:
            # A notehead missed in `first` may have been seen in `chord`.
            if spare and fret.string not in heights and fret.string in levels:
                near = min(spare, key=lambda y: abs(y - levels[fret.string] + fret.fret * _STEP))
                if abs(near - levels[fret.string] + fret.fret * _STEP) <= 0.5:
                    heights[fret.string] = near
        # A printed digit sounding the same pitch owns the notehead at that height.
        free = [
            fret for fret in first.frets
            if not fret.dead and fret.string not in taken and fret.string in heights and headed(chord, heights[fret.string])
            and all(abs(heights[fret.string] - y) >= 0.3 for y in own.values())
            and all(5 * fret.string - fret.fret != 5 * item.string - item.fret for item in chord.frets)
        ]
        sure = [fret for fret in free if arc_at(chord, heights[fret.string])]
        likely = [fret for fret in free if arc_at(chord, heights[fret.string]) is None]
        unplaced = sum(not fret.dead and fret.string not in own for fret in chord.frets)
        if chord.shared(first) == taken or chord.heads <= len(chord.frets) or len(sure) + len(likely) > max(chord.heads - len(chord.frets), len(spare) - unplaced):
            likely = []
        return sure + likely

    # Where each open string's pitch stands on the staff, going by the notes whose voices all have their noteheads.
    seats: dict[int, list[float]] = {}
    for note in (note for measure in measures for note in measure.notes if not note.rest and not note.grace):
        for string, y in note.voice_heights().items():
            seats.setdefault(string, []).extend(y + fret.fret * _STEP for fret in note.frets if fret.string == string and not fret.dead)
    levels = {string: float(np.median(ys)) for string, ys in seats.items() if ys}

    def covers(chord: ScoreNote, height: float) -> bool:
        """True if a voice of `chord` that can ring on stands at `height`, or is usually written there when its notehead was not located."""
        found, live = heads_of(chord), [fret for fret in chord.frets if not fret.dead]
        if not any(fret.dead for fret in chord.frets) and headed(chord, height):
            return True
        return any(abs(found.get(fret.string, levels.get(fret.string, np.inf) - fret.fret * _STEP) - height) <= (0.3 if fret.string in found else 0.4) for fret in live)

    def heads_of(note: ScoreNote) -> dict[int, float]:
        """Notehead height of each voice by string. With a notehead missed or voices not printed, every digit takes the one nearest to where its pitch is usually written."""
        found = {} if any(fret.dead for fret in note.frets) else note.voice_heights()
        if not found:
            offers = ((abs(y - levels[fret.string] + fret.fret * _STEP), fret.string, y) for fret in note.frets if fret.string in levels and not fret.dead for y in note.head_ys)
            for gap, string, y in sorted(offers):
                if gap <= 0.5 and string not in found and y not in found.values():
                    found[string] = y
        return found

    previous: ScoreNote | None = None
    struck: ScoreNote | None = None  # Last note with frets, also across rests
    skipped = False  # A placeholder rest sits between `previous` and the current note
    hidden = 0  # Ties where the second note is parenthesized or omits TAB digits
    printed: list[tuple[ScoreNote, ScoreNote, frozenset[int]]] = []  # Ties where the second note still prints its TAB digits, with the tied strings
    for measure in measures:
        for note in measure.notes:
            if note.grace:
                # A grace note followed immediately by the same note in parentheses: the parenthesized note ties from the grace note (GP style).
                previous = note
                continue
            if previous is not None and previous.grace and note.tie_from_previous and not note.shared(previous):
                previous = None
            if note.rest:
                previous = None
                continue
            if note.strum and struck is not None:
                note.frets = copies(struck.frets, paren=False)
            elif note.strum:
                note.rest = note.placeholder = True
                measure.issues.append("斜线符头前面没有和弦，先用休止占位")
                continue
            if note.frets:
                struck = note
            held: list[FretNote] = []
            if previous is not None and not previous.grace and not skipped and note.frets and sum(not fret.dead for fret in note.frets) < note.heads:
                # Voices held inside a chord are often omitted on TAB: only the newly struck digits are printed. An X head is rarely counted in `heads`.
                held = ringing(previous, note)
            if held:
                omission, at = note.omission(), note.frets[0]
                note.frets = sorted([*note.frets, *copies(held, paren=True, x=at.x, left=at.left, right=at.right)], key=lambda fret: fret.string)
                note.tie_from_previous = True
                if len(note.frets) >= note.heads and omission in measure.issues:
                    measure.issues.remove(omission)
            if note.tie_from_previous:
                same_height = (
                    previous is not None
                    and (note.staff_y is None or previous.staff_y is None or covers(previous, note.staff_y) or abs(note.staff_y - previous.staff_y) < 0.3)
                )
                if previous is None or (not note.frets and not same_height):
                    note.tie_from_previous = False
                    if not note.frets:
                        note.rest = True
                        note.placeholder = True
                        measure.issues.append("有音、TAB 没读到，先用休止占位")
                        # Placeholder rests are usually false-positive noteheads (dropped during meter repair): do not break surrounding tie tracking.
                        skipped = True
                        continue
                elif not note.frets and note.tie_arc is False:
                    # Region between the two staff noteheads is clear and shows no tie arc: re-attacked same note whose TAB digit was missed.
                    note.tie_from_previous = False
                    note.frets = copies(previous.frets, paren=False)
                    measure.issues.append("TAB 没读到、五线谱上没有延音弧线：按前一个音补成重复音")
                else:
                    if not note.frets:
                        # Tied note with omitted TAB digits: every voice rings on, except those of a chord with neither an arc nor a notehead here.
                        heights = previous.voice_heights()
                        over = {string for string, y in heights.items() if arc_at(note, y) is False and not headed(note, y)}
                        kept = [fret for fret in previous.frets if fret.string not in over] or previous.frets
                        # A dead stroke has nothing to ring on beside the voices that do.
                        kept = [fret for fret in kept if not fret.dead] or kept
                        if len(kept) < note.heads:
                            measure.issues.append(note.omission())
                        note.frets = copies(kept, paren=True)
                    shared, marked = note.shared(previous), frozenset(fret.string for fret in note.frets if fret.paren)
                    if not marked <= shared:
                        # Parenthesized notes should match the previous string/fret: a mismatch usually means a misread digit or parenthesis; keep the read fret untied for review.
                        measure.issues.append("带括号的音和前一个音不在同一弦同一品：没接延音，请核对")
                    elif len(shared) == len(note.frets) and not held:
                        # Every voice repeats the previous note: a parenthesis was missed on some of them.
                        marked = shared
                    note.tie_from_previous = note.tie_flag(marked & shared, note.frets)
                    previous.tie_to_next = note.tie_flag(marked & shared, previous.frets)
                    hidden += bool(marked & shared)
            elif previous is not None and not previous.grace and note.tie_arc is not False:
                # Some notation software still prints TAB digits on tied continuations: matching string/fret with arcs on both staff and TAB indicates a tie, not a re-attack.
                pairs = [(a, b) for a in previous.frets for b in note.frets if (a.string, a.fret) == (b.string, b.fret)]
                if len(pairs) == len(previous.frets) == len(note.frets):
                    # For chords where staff_y may refer to different noteheads (tie_arc is None), arcs on every TAB string also qualify.
                    seen = note.tie_arc or len(note.frets) > 1
                else:
                    # The chord changes around a held voice: its own staff arc must be visible.
                    heights = previous.voice_heights()
                    seen = all(arc_at(note, heights.get(a.string)) for a, _b in pairs)
                if pairs and seen and all(not a.dead and not b.dead and (a.arc_next or (a.arc, b.arc) == ("start", "stop")) for a, b in pairs):
                    printed.append((previous, note, frozenset(a.string for a, _b in pairs)))
            previous, skipped = note, False
    # A score uses one consistent tie convention: in scores that mostly hide tied digits, two printed digits joined by an arc are slurred re-attacks rather than ties.
    if len(printed) >= hidden:
        for first, second, strings in printed:
            _clear_tied(first, second, strings)


def _x_frets(event: Event, frets: list[FretNote]) -> list[FretNote]:
    """Dead note drawn with an X notehead on the staff while still printing a fret digit on TAB: keep the fret and mark dead=True (single notes only; chords are ambiguous)."""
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
    """Pair rhythmic events with TAB onset groups by horizontal coordinate.

    When a staff note has no matching TAB digit, GP commonly omits tied continuations on TAB; treat it as a tie
    provisionally, and let _link_ties revert it to a placeholder rest if its notehead height differs from the previous note.
    """
    issues: list[str] = []
    # Smaller TAB digits denote grace notes: zero rhythmic duration, and their small staff notehead is not a rhythmic event.
    # Grace notes always immediately precede a normal-sized note (within 3 staff spaces); isolated small digits with no following note are clipped normal digits.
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
            # If TAB has a note at the same x (e.g., grace notehead or flag misread as a rest), it is not a rest.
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
            and event.heads == 1
            and find_stem is not None
            and event.head_y is not None
        ):
            # TAB shows dead-note X, yet the staff detected a single solid notehead: often a beam end misread as a notehead (X heads are frequently missed).
            # Re-measure via the stem at X; if head_y shifts by >1.5 staff spaces, trust the stem-based reading.
            alt = find_stem(match.x)
            if alt is not None and alt.head_y is not None and abs(alt.head_y - event.head_y) > 1.5 * spacing:
                event = alt
        note = _score_note(event, _x_frets(event, frets_found))
        note.heads = event.heads
        if staff is not None and event.head_y is not None:
            note.head_ys = tuple((y - staff.top) / staff.spacing for y in event.head_ys or (event.head_y,))
        if 0 < len(frets_found) < event.heads:
            # Tied voices inside a chord are often omitted on TAB: we cannot tell which staff notehead corresponds to the printed digits, so skip staff_y matching
            # and flag the omission (withdrawn in _link_ties if the missing voices ring on from the previous note).
            issues.append(note.omission())
        elif staff is not None and event.head_y is not None:
            note.staff_y = (event.head_y - staff.top) / staff.spacing
            if frets_found and all(fret.dead for fret in frets_found) and (event.crossed or event.hollow) and event.stem_up is not None:
                note.staff_y += 0.5 if event.stem_up else -0.5
        placed.append((event.x, note))
        sources.append((event, note))
    added: list[tuple[Event, ScoreNote]] = []
    # Bold X dead notes sometimes pass threshold in only one frame and miss voting: recover them if the staff stem at the same x also carries an X notehead.
    for stray in sorted((note for note in reserve or [] if note.dead), key=lambda note: -note.score):
        if any(abs(x - stray.x) <= 0.8 * spacing for x in [x for x, _note in placed] + [group.x for group in remaining]):
            continue
        found = find_stem(stray.x) if find_stem is not None else None
        if found is not None and found.x_head:
            remaining.append(Onset(x=stray.x, notes=[replace(stray, slide=None, slide_next=False, slide_in=None, slide_x=None, arc=None, arc_next=False, slur_next=False, legato=False)]))
    for group in remaining:
        # Staff notehead was missed (X dead-notehead or background occlusion): recover from a stem at the same x, or fall back to whole-note detection.
        found = find_stem(group.x) if find_stem is not None else None
        if found is not None and not found.duration:
            # Digit did not look small (e.g., wide '4' or merged string stroke), yet staff shows a small grace notehead: treat as grace if followed by a note, else fall back to beam duration.
            if leads(group):
                placed.append((group.x, ScoreNote(Fraction(0), frets=list(group.notes), kind="eighth", grace=True)))
                continue
            found.duration = BASE[min(found.beams, 3)]
        if found is not None and not any(abs(x - found.x) < 0.5 * spacing for x, _note in placed):
            note = _score_note(found, _x_frets(found, group.notes))
            if staff is not None and found.head_y is not None:
                note.staff_y = (found.head_y - staff.top) / staff.spacing
                note.head_ys = (note.staff_y,)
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
    """Resolve whether a TAB slash between two notes belongs to the first (slide-out) or second (slide-in) using the standard staff,
    where the two are distinguishable: the slash midpoint aligns with its owner's notehead height (offset by 0.5 Sp in bold fonts
    where slide-out starts at the notehead and slide-in terminates at it) and sits at a consistent horizontal offset (~1.05 Sp right
    of the first notehead for slide-out; ~0.87 Sp left of the second notehead for slide-in)."""
    spacing = staff.spacing
    ink = (image < 128).astype(np.uint8)
    length = max(9, int(round(1.5 * spacing)))
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1)))
    tall = max(9, int(round(1.2 * spacing)))
    stems = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, tall)))
    strokes = cv2.subtract(cv2.subtract(ink, lines), stems)
    # Reconnect diagonal slashes split vertically by staff-line removal.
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
            # "/" slopes up-right (y decreases with x -> negative correlation); "\\" slopes down-right.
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
            # Same pitch on both notes: height cannot disambiguate, so bias slightly toward slide-in when distances are similar (sliding out and re-attacking the exact same pitch is rare).
            arriving -= 0.15
        first.slide_owner = "in" if arriving < leaving else "out"


def _tie_arcs(images: list[np.ndarray], staff, notes: list[ScoreNote]) -> None:
    """Detect staff tie arcs between adjacent same-height notes within a measure and record the result on `second.tie_arc`.

    GP omits intra-measure tied continuations on TAB and draws only a staff tie arc (cross-bar ties use parenthesized digits and need no check).
    Around chords, also record in `second.arcs` whether an arc leads over at each notehead height of the first note, and add hollow chord heads
    missed by the rhythm reading to `second.head_ys`.
    Inspect both above and below the noteheads within 1.8 Sp (some fonts draw flat arcs almost level with the notehead centers):
    after erasing staff lines, stems, and solid noteheads, search for curved thin ink spans (reusing TAB's `_arcs`) that are wide enough and centered between the two notes. Any single frame suffices.
    """
    from video2score.tab import _arcs

    spacing = staff.spacing
    sounding = [note for note in notes if not note.rest and not note.grace and note.x is not None and note.staff_y is not None]
    pairs = [(first, second) for first, second in zip(sounding, sounding[1:]) if abs(first.staff_y - second.staff_y) < 0.3]
    # Around chords a tie may hold only some voices.
    chords = [
        (first, second)
        for first, second in zip(notes, notes[1:])
        if not (first.rest or first.grace or second.rest or second.grace) and first.x is not None and second.x is not None and max(first.heads, second.heads, len(second.frets)) > 1
    ]
    if not pairs and not chords:
        return
    strokes_list = []
    loose = []
    for image in images:
        # Tie arcs can be 1px thick and antialiased gray, so relax the threshold; on soft-lined scores arcs are thicker (~0.38 Sp), so use normal thresholding with stroke limit 0.4.
        black = image <= 145
        crisp = _without_soft_lines(black, 255 - image.astype(np.int16), staff.lines, spacing)
        ink = (image < 170 if crisp is black else crisp).astype(np.uint8)
        stroke = 0.25 if crisp is black else 0.4
        length = max(9, int(round(1.5 * spacing)))
        # Erase long horizontal runs only on staff-line rows so the flat bottom of a long tie arc is not wiped out.
        # Restrict the mask to each staff line +/-1 row so an arc grazing a line still retains a thicker middle segment.
        band = np.zeros_like(ink)
        crossing = np.zeros_like(ink)
        touching = np.zeros_like(ink)
        for line in staff.lines:
            row = int(round(line))
            band[max(0, row - 1) : row + 2] = 1
            # Ink on both sides (outside the 3-row line band) within +/-2 cols marks an arc crossing the staff line: preserve those pixels so the arc stays connected.
            if 2 <= row < ink.shape[0] - 2:
                above = cv2.dilate(ink[row - 2 : row - 1], np.ones((1, 5), np.uint8))
                below = cv2.dilate(ink[row + 2 : row + 3], np.ones((1, 5), np.uint8))
                crossing[max(0, row - 1) : row + 2] = above & below
                touching[max(0, row - 1) : row + 2] = above | below
        long = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1))) & band
        lines = long & (1 - crossing)
        tall = max(9, int(round(1.2 * spacing)))
        stems = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, tall)))
        # Also erase solid noteheads (dilated by 1px) so tight tie arcs do not merge with notehead blobs.
        size = max(3, int(round(0.4 * spacing)))
        heads = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
        # When an arc rides along a staff line, their combined thickness (~0.5 Sp) can survive opening as a flat strip; exclude blobs <0.55 Sp tall so they are not erased as noteheads.
        count, labels, stats, _centroids = cv2.connectedComponentsWithStats(heads, connectivity=8)
        flat = [index for index in range(1, count) if stats[index][cv2.CC_STAT_HEIGHT] < 0.55 * spacing]
        if flat:
            heads[np.isin(labels, flat)] = 0
        heads = cv2.dilate(heads, np.ones((3, 3), np.uint8))
        strokes = cv2.subtract(cv2.subtract(cv2.subtract(ink, lines), stems), heads)
        strokes_list.append((strokes, stroke))
        # When an arc's apex runs tangent to a staff line from one side only, strict erasure splits it into three pieces;
        # keep a fallback pass erasing only untouched line pixels (applying it unconditionally would attach line stubs and distort curvature).
        loose.append((cv2.subtract(cv2.subtract(cv2.subtract(ink, long & (1 - touching)), stems), heads), stroke))
    # Check the first frame for intervening vertical strokes (accidentals, other stems): crowding distorts arcs (e.g., parentheses, V-shaped slurs), so stay indeterminate there.
    first_ink = (images[0] < 128).astype(np.uint8)
    tall = max(9, int(round(1.2 * spacing)))
    verticals = cv2.morphologyEx(first_ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, tall)))

    def arc(first: ScoreNote, second: ScoreNote, height: float) -> bool | None:
        """Whether a tie arc joins the two notes at `height` (staff spaces below the top line); None if indeterminate."""
        y = staff.top + height * spacing
        x0, x1 = int(first.x + 0.2 * spacing), int(second.x - 0.2 * spacing)
        gap = x1 - x0
        # Evaluate each side independently: a flag's vertical edge sits on the stem side and does not obstruct an arc on the opposite side.
        columns = slice(max(0, int(first.x + spacing)), max(0, int(second.x - spacing)))
        clear = [side for side in (-1, 1) if not verticals[max(0, int(min(y, y + 2.0 * side * spacing))) : max(0, int(max(y, y + 2.0 * side * spacing))), columns].any()]
        if not clear:
            return None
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
                # If the arc's apex rode a staff line and was erased leaving two halves, bridge them when the gap does not exceed either half.
                spans += [(a[0], b[1]) for a, b in zip(spans, spans[1:]) if 0 < b[0] - a[1] <= min(a[1] - a[0], b[1] - b[0])]
                # Tightly spaced notes have arcs just over 0.5 Sp wide: accept if wide enough (>=max(0.5 Sp, 30% of gap)) and roughly centered.
                if any(
                    right - left >= max(0.5 * spacing, 0.3 * gap) and 0.2 * gap <= (left + right) / 2.0 <= 0.8 * gap
                    for left, right in spans
                ):
                    found = True
                    break
            if found:
                break
        # If one side was obstructed, absence of a detection does not prove there is no tie arc.
        return found or (False if len(clear) == 2 else None)

    for first, second in pairs:
        second.tie_arc = arc(first, second, (first.staff_y + second.staff_y) / 2.0)

    def ring(x: float, height: float) -> bool:
        """Whether any frame shows a hollow notehead there."""
        for ink, grown, rows in rings:
            for dx in (-0.2, 0.0, 0.2):
                for dy in (-0.2, 0.0, 0.2):
                    score = _ring_score(ink, grown, rows, x + dx * spacing, staff.top + (height + dy) * spacing, spacing, floor=0.8)
                    if score is not None and score >= 0.8:
                        return True
        return False

    inks = [image < 128 for image in images] if chords else []
    rings = [(ink, cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, _line_rows(ink.shape[0], list(staff.lines), spacing)) for ink in inks]
    for first, second in chords:
        extra = [y for y in second.head_ys if all(abs(y - height) >= 0.3 for height in first.head_ys)]
        second.arcs = tuple((height, arc(first, second, height)) for height in (*first.head_ys, *extra))
        missed = [height for height in first.head_ys if all(abs(y - height) >= 0.3 for y in second.head_ys) and ring(second.x, height)]
        second.head_ys = tuple(sorted((*second.head_ys, *missed)))


def _from_reserve(reserve: list[FretNote], x: float, spacing: float) -> list[FretNote]:
    """Fallback when a staff note has no voted TAB digit: among sporadic per-frame readings in `reserve`, pick the
    highest confidence-weighted fret per string provided it was seen at least twice."""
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
        # Single-frame detections are usually background noise: require at least two sightings of the same fret.
        if counts[(fret, dead)] < 2:
            continue
        best = max((note for note in near if note.string == string and note.fret == fret and note.dead == dead), key=lambda note: note.score)
        # Keep only the fret value from sporadic detections: nearby slashes/arcs are usually artifacts of the same noisy region.
        chosen.append(replace(best, slide=None, slide_next=False, slide_in=None, slide_x=None, arc=None, arc_next=False, slur_next=False, legato=False))
    return chosen

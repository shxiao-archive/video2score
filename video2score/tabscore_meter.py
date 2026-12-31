"""Post-assembly per-measure meter and duration reconciliation: select time signatures, pad or repair measures that disagree with the meter, expand multi-measure rests and single-measure similes, and trim trailing held tie-out bars.

Re-exported by tabscore.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from typing import Sequence

import numpy as np
from video2score.issues import classify_issue
from video2score.tabrhythm import read_multirest
from video2score.tabscore_model import _REST_PIECES, ScoreMeasure, ScoreNote, _kind, _rest_notes


_METERS = {Fraction(2, 4), Fraction(3, 4), Fraction(4, 4), Fraction(5, 4), Fraction(6, 4), Fraction(7, 4)}


def _drop_held_tail(measures: list[ScoreMeasure], least: int = 3) -> list[ScoreMeasure]:
    """Videos often prolong the final note across several extra bars (each TAB cell holding the same parenthesized fret) after the original score ends.
    If at least `least` trailing bars are purely held continuations and the originating note carries a fermata (marking the true ending), drop those bars and clear the outgoing tie.
    One or two held bars may be genuine sustained notes and are kept; sustained notes without a fermata extending to the final barline are also kept."""

    def held(measure: ScoreMeasure, before: ScoreMeasure) -> bool:
        notes = [note for note in measure.notes if not note.grace]
        last = next((note for note in reversed(before.notes) if not note.rest and not note.grace), None)
        return (
            len(notes) == 1
            and not notes[0].rest
            and notes[0].duration == measure.meter
            and bool(notes[0].frets)
            and all(fret.paren for fret in notes[0].frets)
            and last is not None
            and {(f.string, f.fret) for f in notes[0].frets} == {(f.string, f.fret) for f in last.frets}
        )

    end = len(measures)
    while end > 1 and held(measures[end - 1], measures[end - 2]):
        end -= 1
    if len(measures) - end < least:
        return measures
    last = next((note for note in reversed(measures[end - 1].notes) if not note.rest and not note.grace), None)
    if last is None or "fermata" not in last.marks:
        return measures
    for note in reversed(measures[end - 1].notes):
        if not note.rest:
            note.tie_to_next = False
            break
    return measures[:end]


def _choose(candidates: list[list[tuple[int, ScoreMeasure]]]) -> list[ScoreMeasure]:
    """Select one reading per measure: highest vote count wins; ties prefer a total duration matching neighboring measures (meters are stable across a song),
    then standard regular meters, and finally the reference frame."""

    def clean(measure: ScoreMeasure) -> bool:
        return measure.meter in _METERS

    first = [max(options, key=lambda item: (item[0], clean(item[1])))[1] for options in candidates]
    chosen: list[ScoreMeasure] = []
    # Most recent printed time signature: meters like 9/8 are outside _METERS, yet measures in that section should match it.
    current: Fraction | None = None
    # Before any time signature is read: if >=60% of measures share the same regular meter, use it as the baseline.
    usual, count = Counter(measure.meter for measure in first).most_common(1)[0] if first else (None, 0)
    if usual not in _METERS or count < max(3, 0.6 * len(first)):
        usual = None
    for index, options in enumerate(candidates):
        context = {
            neighbour.meter
            for neighbour in (first[index - 1] if index else None, first[index + 1] if index + 1 < len(first) else None)
            if neighbour is not None and clean(neighbour)
        }
        signature = options[0][1].signature
        following = first[index + 1].meter if index + 1 < len(first) else None
        if signature and not _contradicted(signature, first[index].meter, following, current if current is not None else usual):
            current = signature
        if current is not None:
            context = {current}
        order = {id(measure): position for position, (_votes, measure) in enumerate(options)}
        # When an earlier time signature is known, a reading whose total duration matches it outranks raw vote count:
        # on busy backgrounds, raw frames often drop the same note together while only the cleaned image reads everything.
        # Keep the top-voted reading if it repairs cleanly to the meter (e.g., an extra dot or stray rest), since minority
        # frames that accidentally sum to a full measure often have noisier content.
        top = max(options, key=lambda item: (item[0], -order[id(item[1])]))[1]
        target = current if current is not None else usual

        def twin(measure: ScoreMeasure) -> bool:
            # Same note count with at most one differing duration: not an accidental sum, but a frame that read that note cleanly (e.g., missed beam or stray rest).
            mine, other = ([note.duration for note in item.notes if not note.rest and not note.grace] for item in (measure, top))
            return len(mine) == len(other) and sum(a != b for a, b in zip(mine, other)) <= 1

        def fits(measure: ScoreMeasure) -> bool:
            return measure.meter == target and (not repairable or twin(measure))

        repairable = target is not None and _repairable(top, target)
        fits_first = target is not None and top.meter != target
        best = max(
            options,
            key=lambda item: (fits(item[1]) if fits_first else 0, item[0], item[1].meter in context, clean(item[1]), -order[id(item[1])]),
        )
        chosen.append(best[1])
    return chosen


def _contradicted(signature: Fraction, total: Fraction, following: Fraction | None, current: Fraction | None) -> bool:
    """Read signature disagrees with both this and the next measure while durations still match the current meter: likely thick background strokes."""
    return current is not None and signature not in (total, following) and (total == current or (following == current and abs(total - signature) > abs(total - current)))


def _repairable(measure: ScoreMeasure, meter: Fraction) -> bool:
    """Return True if an overfull reading repairs cleanly to `meter` (underfull measures can only be padded with rests—missing notes cannot be recovered, so they do not count)."""
    if measure.meter <= meter:
        return False
    fixed = _fit_meter([replace(note) for note in measure.notes], meter)
    return fixed is not None and sum((note.duration for note in fixed[0] if not note.grace), Fraction(0)) == meter


def _meter_outvoted(measures: list[ScoreMeasure], sounding: list[bool], index: int, new: Fraction, old: Fraction, window: int = 10) -> bool:
    """Check whether a new time signature is contradicted by subsequent sounding measures (up to the next printed signature, capped at `window` measures):
    require at least 3 measures, with over half matching `old` and fewer than half as many matching `new`.
    The window is bounded so that in mixed-meter pieces where a return signature was missed, a long later stretch of `old` does not veto a brief real meter change."""
    totals = []
    for later, heard in zip(measures[index + 1 :], sounding[index + 1 :]):
        if later.signature:
            break
        if heard:
            totals.append(later.meter)
            if len(totals) >= window:
                break
    # Immediately following sounding measure matches the new meter: genuine meter change (the return signature may simply have been missed); do not veto.
    if len(totals) < 3 or totals[0] == new:
        return False
    old_count, new_count = totals.count(old), totals.count(new)
    return old_count * 2 > len(totals) and new_count * 2 < old_count


def _settle_meters(measures: list[ScoreMeasure], covered: Sequence[bool] = ()) -> None:
    """Settle each measure's time signature and pad underfull measures with rests.

    Once printed time signatures appear (GP prints every meter change), switch only on measures with a printed signature;
    if a signature is present but unreadable, use the measure's total duration.
    Before the first readable signature (opening signatures are often crowded behind clefs/key signatures) or if none is
    read at all, accept regular measure sums and otherwise fall back to the most common meter. Rest-only measures are
    whole-measure rests and do not determine meter.
    `covered` flags measures whose left side is occluded by a sticky system header, so missing duration is padded at the start.
    """
    first = next((index for index, measure in enumerate(measures) if measure.signature), len(measures))
    sounding = [any(not note.rest for note in measure.notes) for measure in measures]
    sums = [measure.meter for measure, heard in zip(measures[:first], sounding) if measure.meter in _METERS and heard]
    if not sums:
        sums = [measure.meter for measure, heard in zip(measures, sounding) if measure.meter in _METERS and heard]
    common = Counter(sums).most_common(1)[0][0] if sums else Fraction(1)
    current = common
    for index, measure in enumerate(measures):
        total = measure.meter
        following = measures[index + 1].meter if index + 1 < len(measures) else None
        if measure.signature and _contradicted(measure.signature, total, following, current):
            measure.issues.append(f"读到拍号 {measure.signature}，和时值 {total} 对不上，没采用")
        elif index > 0 and measure.signature and measure.signature != current and _meter_outvoted(measures, sounding, index, measure.signature, current):
            # A false-positive time signature often deletes the misread note so this bar sums to the bogus meter; check if subsequent bars stay in the old meter.
            measure.issues.append(f"读到拍号 {measure.signature}，后面的小节还是 {current}，没采用")
        elif (
            index > 0
            and measure.signature == current != total
            and total in _METERS
            and index + 1 < len(measures)
            and measures[index + 1].signature == current
        ):
            # Unchanged meters are never reprinted, yet the next bar reprints the original meter: this bar changed meter briefly and its printed digit was misread (e.g., 2 crossed by a tie read as 4); use the bar's duration.
            measure.issues.append(f"读到拍号 {current}，和时值 {total} 对不上、下一小节又印了 {current}：按时值算")
            current = total
        elif measure.signature:
            current = measure.signature
        elif measure.new_meter and total in _METERS:
            current = total
        elif index < first and sounding[index] and total in _METERS and (total == current or total == following or total == common):
            current = total
        measure.meter = current
        if len(measure.notes) == 1 and measure.notes[0].rest and not measure.notes[0].placeholder and measure.notes[0].kind == "whole" and total > current:
            # A lone whole rest rests for the whole measure, whatever its meter (a placeholder stands for a note that was not read).
            measure.notes[0].duration = total = current
        if measure.notes and total > current:
            fixed = _fit_meter(measure.notes, current)
            if fixed is not None:
                measure.notes, reason = fixed
                measure.issues.append(f"时值 {total} 超出拍号 {current}，按拍号修正：{reason}")
                total = current
        last = measure.notes[-1] if measure.notes else None
        longer = next((piece for piece in _REST_PIECES[:3] if last is not None and piece[0] == last.duration + current - total), None)
        if (
            total < current
            and longer is not None
            and not last.rest
            and last.frets
            and all(fret.dead for fret in last.frets)
            and last.duration == Fraction(1, 4)
            and not last.dots
            and last.tuplet is None
        ):
            # X-noteheads look identical for quarter and half notes in GP: if extending a trailing quarter dead note by the shortfall yields a clean half/dotted-half/whole note, lengthen it instead of padding rests.
            last.duration, last.kind, last.dots = longer
            measure.issues.append(f"时值不足 {total}，最后的闷音按 {longer[0]} 算")
        elif measure.notes and total < current:
            # A note tied into the next bar must sit flush against the barline: insert missing rests before it (and any immediately preceding grace notes) so the tie is not broken.
            at = len(measure.notes)
            if index < len(covered) and covered[index]:
                at = 0
            elif not last.rest and last.frets and last.tie_to_next and last.tuplet is None:
                at -= 1
                while at > 0 and measure.notes[at - 1].grace:
                    at -= 1
            lone = len(measure.notes) == 1 and last.rest and not last.placeholder
            measure.notes[at:at] = _rest_notes(current - total)
            # A single rest filling the measure is a whole-measure rest (some scores draw it like a half rest in compound meters), not a missing note.
            if not lone:
                measure.issues.append(f"时值不足 {total}，补了休止")
        elif total > current:
            measure.issues.append(f"时值超出：{total} > {current}")
        if not measure.notes:
            measure.notes.append(ScoreNote(current, rest=True, kind="whole"))


def _fit_meter(notes: list[ScoreNote], meter: Fraction) -> tuple[list[ScoreNote], str] | None:
    """Repair an overfull measure by trying targeted adjustments in order, returning (fixed_notes, reason) on an exact fit or None.

    1. Drop placeholder rests (false-positive staff noteheads); if a single note alone fills the measure, drop all rests.
    2. Shorten beamed notes read as quarter or longer to eighth notes (beamed notes cannot exceed an eighth).
    The following apply only when there is a unique exact-fit candidate:
    3. Remove one dot; 4. Remove one rest; 5. Convert three consecutive equal notes to a triplet; 6. Halve one note's base duration (missed beam).
    """

    def total(items: list[ScoreNote]) -> Fraction:
        return sum((note.duration for note in items if not note.grace), Fraction(0))

    main = [index for index, note in enumerate(notes) if not note.grace]
    # 1. Drop all placeholder rests together.
    trial = [note for note in notes if not note.placeholder]
    if len(trial) < len(notes) and total(trial) == meter:
        return trial, "去掉五线谱上多认出的音"
    # 1b. A single note alone fills the measure: any detected rests are false positives (e.g., line-start key-signature accidentals).
    alone = [index for index in main if not notes[index].rest]
    if len(alone) == 1 and notes[alone[0]].duration == meter:
        return [note for index, note in enumerate(notes) if note.grace or index == alone[0]], "去掉和全音符挤在一起的休止"
    # 2. Long notes connected by a beam.
    linked = set()
    for a, b in zip(main, main[1:]):
        if notes[a].beam_next and not notes[a].rest and not notes[b].rest:
            linked.update((a, b))
    long_linked = [index for index in linked if _base(notes[index]) >= Fraction(1, 4)]
    if long_linked:
        trial = [_with_base(note, Fraction(1, 8)) if index in long_linked else note for index, note in enumerate(notes)]
        if total(trial) == meter:
            return trial, "符杠连着的音改成八分"
    # 2b. Notes whose beam status is unknown (head/stem occluded and filled from TAB), read as quarter+, and adjacent to eighth/16th notes: likely part of that beam group.
    short = {"eighth", "16th", "32nd"}
    hidden = [
        index
        for position, index in enumerate(main)
        if notes[index].beam_next is None
        and not notes[index].rest
        and _base(notes[index]) >= Fraction(1, 4)
        and any(
            0 <= other < len(main) and notes[main[other]].kind in short and not notes[main[other]].rest
            for other in (position - 1, position + 1)
        )
    ]
    if hidden:
        trial = [_with_base(note, Fraction(1, 8)) if index in hidden else note for index, note in enumerate(notes)]
        if total(trial) == meter:
            return trial, "被挡住、挨着符杠的音改成八分"
    single: list[tuple[str, list[ScoreNote]]] = []
    for index in main:
        note = notes[index]
        if note.dots:
            single.append(("去掉一个附点", notes[:index] + [replace(note, dots=0, duration=note.duration / (Fraction(3, 2) if note.dots == 1 else Fraction(7, 4)))] + notes[index + 1 :]))
    for index in main:
        if notes[index].rest:
            single.append(("去掉一个休止", notes[:index] + notes[index + 1 :]))
    for first, second, third in zip(main, main[1:], main[2:]):
        group = [notes[first], notes[second], notes[third]]
        if not any(note.rest or note.tuplet for note in group) and len({note.duration for note in group}) == 1 and third == first + 2:
            triplet = [replace(note, duration=note.duration * Fraction(2, 3), tuplet=Fraction(2, 3), tuplet_mark=mark) for note, mark in zip(group, ("start", None, "stop"))]
            single.append(("改成三连音", notes[:first] + triplet + notes[third + 1 :]))
    for index in main:
        if not notes[index].rest:
            single.append(("一个音减半", notes[:index] + [_with_base(notes[index], _base(notes[index]) / 2)] + notes[index + 1 :]))
    for reason in ("去掉一个附点", "去掉一个休止", "改成三连音", "一个音减半"):
        fits = [trial for name, trial in single if name == reason and total(trial) == meter]
        if len(fits) == 1:
            return fits[0], reason
        if fits:
            return None
    return None


def _base(note: ScoreNote) -> Fraction:
    value = note.duration / (note.tuplet or 1)
    return value / (Fraction(3, 2) if note.dots == 1 else Fraction(7, 4) if note.dots >= 2 else 1)


def _with_base(note: ScoreNote, base: Fraction) -> ScoreNote:
    factor = (Fraction(3, 2) if note.dots == 1 else Fraction(7, 4) if note.dots >= 2 else 1) * (note.tuplet or 1)
    return replace(note, duration=base * factor, kind=_kind(base))


def _expand_multirests(
    measures: list[ScoreMeasure],
    library: list[dict],
    digits: list[list[np.ndarray]] | None = None,
    rests: list[bool] | None = None,
    cut: list[bool] | None = None,
) -> None:
    """Expand multi-measure rests: if a rest cell has measure number n and the next cell is m, it spans m - n measures.

    The opening cell often carries clef/time signatures so its number is unreadable; if it is rest-only, assume it starts at measure 1.
    For the final cell or when the next cell's number lacks corroboration, read the bold count printed above the staff (`digits`).
    Multirests whose counts are known from surrounding measure numbers are used to learn song-specific digit templates first.
    `rests` flags cells containing a thick multirest horizontal bar (symbols like clefs/time signatures in the opening bar are stripped so it stays a rest).
    `cut` flags cells whose bold count is clipped at the top edge: read when no other source exists, and attach a warning issue.
    """
    digits = digits or [[] for _ in measures]
    cut = cut or [False] * len(measures)
    for measure, bar in zip(measures, rests or []):
        if bar:
            measure.notes = [note for note in measure.notes if note.rest] or [ScoreNote(measure.meter, rest=True)]
    unresolved: list[int] = []
    if measures and measures[0].number is None and all(note.rest for note in measures[0].notes):
        measures[0].number = 1
    silent = [all(note.rest for note in measure.notes) for measure in measures]
    # Whole-measure rest cells whose span is settled (1 bar or already expanded): safe to count across when propagating numbers forward.
    settled: set[int] = set()
    for index, measure in enumerate(measures):
        if silent[index]:
            # Rest-only cell: normalize to a single whole-measure rest, discarding stray fragments (e.g., misread large digits or time signatures).
            measure.notes = [ScoreNote(measure.meter, rest=True, kind="whole")]
        if index + 1 >= len(measures) or not silent[index]:
            continue
        # Infer missing numbers for this cell and the next from the nearest numbered neighbors (only across ordinary single-bar measures, not unsettled rests).
        number = _number_near(measures, silent, settled, index)
        reference = _next_numbered(measures, silent, index + 1)
        if number is None or reference is None:
            continue
        ref_index, ref_number = reference
        following = ref_number - (ref_index - index - 1)
        if following - number <= 1:
            settled.add(index)
            continue
        # Guard against misread following measure numbers (e.g., final bar misread as 511): require a later numbered bar strictly greater than ref_number,
        # or trust only modest gaps (<=16) when at the very end.
        later = _next_numbered(measures, silent, ref_index + 1)
        if later is not None:
            trusted = later[1] > ref_number
        elif ref_index + 1 < len(measures):
            trusted = False
        else:
            trusted = following - number <= 16
        if trusted and following - number <= 64:
            measure.rests_after = following - number - 1
            settled.add(index)
            if measure.number is None:
                measure.number = number
                measure.issues.append(f"合并休止的号没读出来，按前面的号推成 {number}")
        else:
            unresolved.append(index)
    # A trailing multirest has no following bar number, and its own number is often clipped by the final barline/frame edge (e.g., 177 -> "77"): infer from preceding bars.
    last = len(measures) - 1
    if measures and all(note.rest for note in measures[last].notes) and last < len(digits) and digits[last]:
        number = _number_near(measures, silent, settled, last)
        if number is not None:
            if measures[last].number is None:
                measures[last].number = number
                measures[last].issues.append(f"合并休止的号没读出来，按前面的号推成 {number}")
            unresolved.append(last)
    learned = _learn_rest_digits(measures, digits)
    for index in unresolved:
        count = read_multirest(digits[index], learned, cut[index]) if index < len(digits) else None
        if count is not None and count == measures[index].number and not (rests and rests[index]):
            # No thick multirest bar and the printed digit equals its own measure number: just a bold measure number on a regular single-bar rest.
            continue
        if count is not None:
            measures[index].rests_after = count - 1
            if cut[index]:
                measures[index].issues.append(f"合并休止印的小节数上半截被切掉了，先按 {count} 小节写，请核对")
        else:
            measures[index].issues.append("合并休止没有展开：下一格的号没有旁证，印的小节数也没读出来")
    for index, measure in enumerate(measures):
        # Printed count matches the number-inferred span: confirmed multirest, so drop noise issues caused by misreading the thick bar/digits as notes.
        if measure.rests_after and measure.issues and index < len(digits) and read_multirest(digits[index], learned, cut[index]) == measure.rests_after + 1:
            measure.issues = [issue for issue in measure.issues if classify_issue(issue).code.startswith("multirest_")]


def _copy_similes(measures: list[ScoreMeasure], similes: list[int]) -> None:
    """Apply measure-repeat simile marks (% repeats previous bar, // repeats two bars back; see tidy.simile_mark):
    copy notes and meter from the referenced cell and discard notes misread from the simile strokes."""
    # shortcut: indexes backwards by cell count rather than expanded measure count (would mis-index across a multirest; refine if encountered).
    for index, lag in enumerate(similes):
        if lag and index >= lag:
            source = measures[index - lag]
            measures[index].notes = deepcopy(source.notes)
            measures[index].meter = source.meter
            measures[index].issues = []


def _number_near(measures: list[ScoreMeasure], silent: list[bool], settled: set[int], index: int) -> int | None:
    """Return this cell's measure number if known, otherwise extrapolate forward from the nearest preceding numbered cell.
    Returns None if an unsettled whole-measure rest lies in between (making the offset indeterminate)."""
    if measures[index].number is not None:
        return measures[index].number
    for other in range(index - 1, -1, -1):
        if silent[other] and other not in settled:
            return None
        if measures[other].number is not None:
            return measures[other].number + measures[other].rests_after + (index - other)
    return None


def _next_numbered(measures: list[ScoreMeasure], silent: list[bool], start: int) -> tuple[int, int] | None:
    """Return (index, measure_number) of the first numbered cell at or after `start`, or None if an intervening whole-measure rest blocks counting."""
    for other in range(start, len(measures)):
        if measures[other].number is not None:
            return other, measures[other].number
        if silent[other]:
            return None
    return None


def _learn_rest_digits(measures: list[ScoreMeasure], digits: list[list[np.ndarray]]) -> dict[str, np.ndarray]:
    """Build per-song multirest digit templates by averaging cropped glyphs from multirests whose counts were already inferred from measure numbers."""
    samples: dict[str, list[np.ndarray]] = {}
    for measure, canvases in zip(measures, digits):
        if measure.rests_after <= 0:
            continue
        text = str(measure.rests_after + 1)
        if len(text) != len(canvases):
            continue
        for char, canvas in zip(text, canvases):
            samples.setdefault(char, []).append(canvas)
    return {char: np.mean(items, axis=0) for char, items in samples.items()}

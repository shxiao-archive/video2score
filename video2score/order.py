"""Organize tracked measure sequences using measure numbers: assign numbers, split mis-merged slots, merge duplicates, and sort by number.

Measure numbers serve as auxiliary evidence rather than a hard requirement. Unnumbered slots preserve their tracked order and follow the preceding slot.
"""

from __future__ import annotations

import bisect
import itertools
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import cv2
import numpy as np

from video2score.measures import Measure, loosely_same, same_measure
from video2score.ocr import Bank, Reading, adapted_bank, generic_bank, read_measure, stroke_mask
from video2score.tabrhythm import multirest_digits, read_multirest
from video2score.tidy import rest_bar
from video2score.track import MAX_OBSERVATIONS, Slot

# Minimum confidence required for structural moves or slot merges.
CONFIDENT = 0.70
# Max slot distance for two same-numbered slots to be treated as tracker duplicates.
_MERGE_REACH = 4
# Above this confidence, same-numbered slots merge without requiring visual similarity.
_SURE_MERGE = 0.80
# Max seconds later than a subsequent measure a slot may appear when moved into its numbered position.
_LATE = 10.0
# Numbers exceeding the highest spine number by more than this (with no later number for comparison) are treated as misreads.
_BEYOND = 20


@dataclass
class Summary:
    read: int
    total: int
    moved: int
    merged: int
    split: int
    cleared: int


def arrange(slots: list[Slot], rows: Iterable[tuple[int, ...]] = ()) -> tuple[list[Slot], Summary]:
    """`rows`: contiguous left-to-right slot runs observed within each frame (`Tracker.rows`)."""
    if not slots:
        return slots, Summary(0, 0, 0, 0, 0, 0)
    readings = _heed_right(slots, _read_all(slots, generic_bank()))
    _vote_all(slots, readings)
    samples = _trusted_samples(slots, readings, harvest)
    if samples:
        readings = _heed_right(slots, _read_all(slots, adapted_bank(samples)))
        _vote_all(slots, readings)
    # Numbers at system starts only are few: the digits they teach correct more of them, which may teach the digits still missing.
    learned: set[int] = set()
    while not samples and (counted := _trusted_samples(slots, readings, harvest_counted)).keys() - learned:
        learned |= counted.keys()
        readings = _heed_right(slots, _read_all(slots, adapted_bank(counted, 2)))
        _vote_all(slots, readings)
    if _unnumbered(slots):
        for slot in slots:
            slot.number, slot.number_score = None, 0.0
        readings = {key: [None] * len(found) for key, found in readings.items()}
    rows = list(rows)
    chained = _count_along(slots, rows)
    slips = Counter(slip[2] for slot in slots if slot.number is not None and (slip := _slip(slot.number, chained.get(slot.id, slot.number))))
    if any(count >= 3 and int(digit) not in samples.keys() | learned for digit, count in slips.items()):
        # A digit never learned reads as its learned neighbour (6 as 5): the counted numbers teach it.
        samples = {}
        for slot in slots:
            _add_glyphs(samples, chained.get(slot.id, 0), readings[id(slot)])
        readings = _heed_right(slots, _read_all(slots, adapted_bank(samples)))
        _vote_all(slots, readings)
    for slot in slots:
        if slot.id in chained:
            # What a slot read itself still tells a whole measure from a cut-off repeat of it.
            own = slot.number_score if slot.number == chained[slot.id] else 0.0
            slot.number, slot.number_score = chained[slot.id], max(own, _SURE_MERGE + 0.05)
            readings[id(slot)] = [item if item is not None and item.number == slot.number else None for item in readings[id(slot)]]
    _heed_pinned(slots, readings)
    settled = _agree_in_rows(slots, rows) | chained.keys()
    proven = {slot.id: slot.number for slot in slots if slot.id in settled}
    slots, split = _split(slots, readings, settled)
    misread_first = _clear_late_first(slots) + _clear_twin_numbers(slots)
    proven = _before_replays(slots) | proven
    # Reorder by number first so tracker duplicates become adjacent before merging.
    slots, moved, misread = _reorder(slots)
    slots, merged, cleared = _merge(slots)
    slots, absorbed = _absorb(slots, readings)
    slots, tucked = _tuck_tail(slots)
    slots, faded = _drop_faded(slots)
    slots, blank = _drop_blank_tail(slots)
    slots, dropped = _drop_redundant(slots, _off_the_end(slots, proven))
    merged += absorbed + tucked + faded + blank + dropped
    _fill_from_neighbours(slots, readings)
    cleared += _clear_outliers(slots)
    _count_ends(slots)
    read = sum(1 for slot in slots if slot.number is not None)
    return slots, Summary(read, len(slots), moved, merged, split, cleared + misread + misread_first)


def _unnumbered(slots: list[Slot]) -> bool:
    """Detect unnumbered scores: either >= 4 slots read a number with >= 80% being the same digit (vertical strokes of naturals/sharps
    at measure starts all misread as '1', whereas real numbers are unique), or in a 40+ measure score fewer than 5% read any number
    (even system-start-only numbering yields ~15-20%). Leaving stray misreads would cause deduplication to collapse the score."""
    read = Counter(slot.number for slot in slots if slot.number is not None)
    if len(slots) >= 40 and read.total() < 0.05 * len(slots):
        return True
    return read.total() >= 4 and max(read.values()) >= 0.8 * read.total()


# Measure 1 always appears at the start; any slot reading '1' this many seconds after the earliest slot is a truncated number (e.g., 11 or 21 -> 1).
_FIRST_WITHIN = 3.0


def _clear_late_first(slots: list[Slot]) -> int:
    """Clear slots misread as 1 from truncated numbers: appearing late, below another system, or visually identical to a nearby slot whose number starts/ends with 1 (e.g., 17)."""
    earliest = min(slot.first_seconds for slot in slots)
    highest: dict[int, int] = {}
    for item in (item for slot in slots for item in slot.observations):
        highest[item.frame] = min(item.row, highest.get(item.frame, item.row))
    cleared = 0
    for index, slot in enumerate(slots):
        if slot.number != 1:
            continue
        nearby = slots[max(0, index - 3) : index] + slots[index + 1 : index + 4]
        twin = any(
            other.number is not None
            and _truncated(1, other.number)
            and same_measure(slot.latest, other.latest)
            for other in nearby
        )
        # Measure 1 has no system above it; a "1" down there is the stem of a tempo mark's note.
        lower = all(item.row > highest[item.frame] for item in slot.observations)
        if twin or lower or slot.first_seconds > earliest + _FIRST_WITHIN:
            slot.number, slot.number_score = None, 0.0
            cleared += 1
    return cleared


def _clear_twin_numbers(slots: list[Slot]) -> int:
    """Two slots appearing side by side on the same system in the same frame are distinct measures and cannot share a number:
    clear the lower-confidence one as a misread (e.g., 3 read as 1).

    Otherwise the longest increasing subsequence may pick the misread copy for the spine, clearing the real one and dropping preceding measures as redundant.
    """
    by_number: dict[int, list[Slot]] = {}
    for slot in slots:
        if slot.number is not None:
            by_number.setdefault(slot.number, []).append(slot)
    cleared = 0
    for group in by_number.values():
        for a, b in itertools.combinations(group, 2):
            if a.number is None or b.number is None or not _apart(a, b):
                continue
            loser = b if a.number_score >= b.number_score else a
            loser.number, loser.number_score = None, 0.0
            cleared += 1
    return cleared


def _apart(a: Slot, b: Slot) -> bool:
    """Return True if `a` and `b` co-occur on the same system without horizontal overlap in >= 2 frames with distinct readings.
    A single frame doesn't count (tracking can briefly link the same measure to an adjacent position during a scroll/turn);
    different systems don't count (a clipped system-end measure repeats at the next system start);
    identical `(number, score)` in a frame doesn't count (a clef/key slice split off by a false barline shares the same label region)."""
    seen = {item.frame: item for item in a.observations}
    apart = 0
    for item in b.observations:
        other = seen.get(item.frame)
        if other is None or other.row != item.row:
            continue
        if item.number is not None and (other.number, other.number_score) == (item.number, item.number_score):
            continue
        if other.right <= item.left or item.right <= other.left:
            apart += 1
    return apart >= 2


def _clear_outliers(slots: list[Slot]) -> int:
    """Clear numbers that jump far above the previous measure without connecting to the following one (e.g., last measure 174 read as 511), leaving them to neighbor inference."""
    cleared = 0
    changed = True
    # Iterate until convergence so consecutive trailing misreads (e.g., 701, 811) peel off from the back.
    while changed:
        changed = False
        for index, slot in enumerate(slots):
            if slot.number is None:
                continue
            before = next((item.number for item in reversed(slots[:index]) if item.number is not None), None)
            after = next((item.number for item in slots[index + 1 :] if item.number is not None), None)
            if before is None or slot.number - before <= 50:
                continue
            if after is None or after < slot.number or after - before > 50:
                slot.number, slot.number_score = None, 0.0
                cleared += 1
                changed = True
    return cleared


def rescue(slots: list[Slot], fragments: list[Slot], opening: Slot | None = None) -> tuple[list[Slot], int]:
    """Fill gaps in the arranged sequence (e.g., 32 jumping straight to 36) from short 1-2 frame fragments.

    During highlight moves or page turns, a measure is often broken into brief fragments discarded as ghosts.
    Fragments whose number falls inside a gap and whose timestamp lies between the flanking slots are merged by number and inserted.
    Only inserts; never alters existing slots (except replacing left-cropped copies with stitched full measures).
    `opening`: the first tracked slot before `arrange` (merges can evict earliest-frame observations).
    """
    if not fragments:
        return slots, 0
    fragments, whole = _replace_covered(slots, fragments)
    count = len(slots)
    slots, fragments = _place_stitched(slots, fragments)
    whole += len(slots) - count
    bank = generic_bank()
    found: dict[int, list[Slot]] = {}
    # Trailing sequential numbers corroborate themselves, so allow a slightly lower confidence threshold (observed 0.6997).
    trailing: dict[int, list[Slot]] = {}
    unread: list[tuple[int | None, Slot]] = []
    for fragment in fragments:
        number, score = _vote([read_measure(item, bank) for item in fragment.observations])
        if number is not None and score >= CONFIDENT:
            found.setdefault(number, []).append(fragment)
        if number is not None and score >= 0.6:
            trailing.setdefault(number, []).append(fragment)
        # Treat uncertain readings (0.6-0.7) as unread as well so a measure sitting inside a single-bar gap can still be rescued.
        unread.append((number if score >= CONFIDENT else None, fragment))
    result: list[Slot] = []
    added = whole
    for index, slot in enumerate(slots):
        result.append(slot)
        if index + 1 >= len(slots):
            break
        following = slots[index + 1]
        first, last = slot.number, following.number
        if first is None or last is None or last - first <= 1 or last - first > 12 or is_multirest(slot.latest):
            continue
        start = slot.first_seconds - 5.0
        end = max(item.seconds for item in following.observations) + 5.0
        for number in range(first + 1, last):
            candidates = [fragment for fragment in found.get(number, []) if start <= fragment.first_seconds <= end]
            if not candidates and last - first == 2:
                # A measure missed across a full-screen turn often appears whole for just one mid-scroll frame with its number occluded by the cursor.
                # For a single-measure gap, accept an unread (or prefix/suffix truncated, e.g. 12 -> 1) fragment strictly between the flanking timestamps.
                after, before = slot.latest.seconds - 0.1, following.first_seconds + 0.1
                between = [
                    fragment
                    for read, fragment in unread
                    if (read is None or _truncated(read, number)) and after <= fragment.first_seconds <= before and fragment not in result
                ]
                candidates = sorted(between, key=lambda fragment: -fragment.latest.width)[:1]
            if not candidates:
                continue
            merged = candidates[0]
            for other in candidates[1:]:
                merged.absorb(other)
            merged.number, merged.number_score = number, CONFIDENT
            result.append(merged)
            added += 1
    # Ending: the final screen of a scrolling band often appears for only 1-2 frames before fading out;
    # append consecutive trailing fragments seen >= 2 frames shortly after the last measure until numbering stops.
    tail = result[-1] if result else None
    while tail is not None and tail.number is not None and not is_multirest(tail.latest):
        last_seen = max(item.seconds for item in tail.observations)
        candidates = [
            fragment
            for fragment in trailing.get(tail.number + 1, [])
            if fragment.seen >= 2 and tail.first_seconds <= fragment.first_seconds <= last_seen + 5.0
        ]
        if not candidates:
            break
        merged = max(candidates, key=lambda fragment: fragment.seen)
        merged.number, merged.number_score = tail.number + 1, CONFIDENT
        result.append(merged)
        added += 1
        tail = merged
    # Opening: measure 1 in horizontal scrolling scores often scrolls off after just a few frames.
    # Rescue fragments appearing immediately to the left of the opening slot in the same frame and system.
    if opening is not None and result and (result[0].number or 0) > 1 and loosely_same(result[0].latest, opening.latest):
        head = {(item.frame, item.row, item.left) for item in opening.observations}
        candidates = [
            fragment for fragment in fragments if fragment not in result and any((item.frame, item.row, item.right) in head for item in fragment.observations)
        ]
        if candidates:
            merged = candidates[0]
            for other in candidates[1:]:
                merged.absorb(other)
            merged.number, merged.number_score = result[0].number - 1, CONFIDENT
            result.insert(0, merged)
            added += 1
    return result, added


def _place_stitched(slots: list[Slot], fragments: list[Slot]) -> tuple[list[Slot], list[Slot]]:
    """Insert stitched measures whose place the pictures prove (`Slot.proven`): the slots seen right before and after them (`Slot.between`)
    ended up next to each other. Works without measure numbers; numbers that were read must leave exactly that much room and not disagree.
    Returns `(slots, remaining_fragments)`."""
    result = list(slots)
    proven = (item for item in fragments if item.proven and item.between is not None and None not in item.between)
    for (before, after), group in itertools.groupby(proven, key=lambda item: item.between):
        pieces = list(group)
        index = next((index for index, (left, right) in enumerate(zip(result, result[1:]), start=1) if left.holds(before) and right.holds(after)), None)
        if index is None:
            continue
        # A multirest covers an unknown count of numbers.
        first, last = None if is_multirest(result[index - 1].latest) else result[index - 1].number, result[index].number
        if first is not None and last is not None and last - first != len(pieces) + 1:
            continue
        start = first + 1 if first is not None else last - len(pieces) if last is not None else None
        if start is not None:
            read = [_vote([read_measure(item, generic_bank()) for item in piece.observations]) for piece in pieces]
            if any(score >= CONFIDENT and number != start + offset and not _truncated(number, start + offset) for offset, (number, score) in enumerate(read)):
                continue
            for offset, piece in enumerate(pieces):
                piece.number, piece.number_score = start + offset, 0.5
        result[index:index] = pieces
    placed = {id(slot) for slot in result}
    return result, [fragment for fragment in fragments if id(fragment) not in placed]


def _replace_covered(slots: list[Slot], fragments: list[Slot]) -> tuple[list[Slot], int]:
    """Replace any slot whose left side was covered by a fixed header panel after a page turn (always at the left edge, see `_is_tail`)
    with its stitched full measure from `fragments` (produced by `measures.join_screens`).
    Matched by aligning its left barline to the preceding measure's right barline, since its number often falls on the seam/cursor.
    Returns `(remaining_fragments, replaced_count)`."""
    edge = min(item.left for slot in slots for item in slot.observations)
    # A stitched measure extends into the next screen so its right barline exceeds the normal frame right edge (ruling out highlight-clipped fragments).
    reach = max(item.right for slot in slots for item in slot.observations)
    rest = []
    for fragment in fragments:
        piece = fragment.latest
        covered = next(
            (
                slot
                for before, slot in zip(slots, slots[1:])
                if piece.right > reach
                and any(abs(item.right - piece.left) <= 0.3 * piece.spacing and abs(item.seconds - piece.seconds) <= 1.0 for item in before.observations)
                and all(item.left <= edge + 3.0 * item.spacing for item in slot.observations)
                and _is_tail(slot.latest, piece, edge)
            ),
            None,
        )
        if covered is None or fragment.glimpsed:
            rest.append(fragment)
        else:
            covered.observations = list(fragment.observations)
    return rest, len(fragments) - len(rest)


def _read_all(slots: list[Slot], bank: Bank) -> dict[int, list[Reading | None]]:
    return {id(slot): [read_measure(item, bank) for item in slot.observations] for slot in slots}


def _vote_all(slots: list[Slot], readings: dict[int, list[Reading | None]]) -> None:
    for slot in slots:
        slot.number, slot.number_score = _vote(readings[id(slot)])


def _vote(readings: list[Reading | None]) -> tuple[int | None, float]:
    """Majority vote across frame readings. A single reading only wins if it has no conflicting readings."""
    found = [item for item in readings if item is not None]
    if not found:
        return None, 0.0
    counts = Counter(item.number for item in found)
    ranked = sorted(
        counts.items(),
        key=lambda pair: (pair[1], sum(item.score for item in found if item.number == pair[0])),
        reverse=True,
    )
    number, votes = ranked[0]
    if votes < 2 and len(counts) > 1:
        return None, 0.0
    if len(ranked) > 1 and ranked[1][1] == votes:
        return None, 0.0
    scores = [item.score for item in found if item.number == number]
    agreement = votes / len(found)
    return number, float(np.mean(scores)) * agreement


def _trusted_samples(
    slots: list[Slot],
    readings: dict[int, list[Reading | None]],
    gather: Callable[..., dict[int, list[np.ndarray]]],
) -> dict[int, list[np.ndarray]]:
    return gather([slot.number for slot in slots], [readings[id(slot)] for slot in slots])


def harvest(
    numbers: list[int | None],
    readings: list[list[Reading | None]],
) -> dict[int, list[np.ndarray]]:
    """Harvest trusted digit glyphs from this video to build a font-adapted template bank.

    Two sources:
    - Slots whose number is consecutive (±1) with a neighbor, using matching readings;
    - Slots flanked by `n-1` and `n+1`, which must be `n`: harvest even misread glyphs by matching digit count
      (this teaches the adapted bank font quirks like GP '8' routinely misread as '2').
    """
    samples: dict[int, list[np.ndarray]] = {}

    for index, number in enumerate(numbers):
        before = numbers[index - 1] if index > 0 else None
        after = numbers[index + 1] if index + 1 < len(numbers) else None
        if before is not None and after is not None and after - before == 2:
            _add_glyphs(samples, before + 1, readings[index])
            continue
        if number is None:
            continue
        if before == number - 1 or after == number + 1:
            _add_glyphs(samples, number, [item for item in readings[index] if item is not None and item.number == number])
    return samples


def harvest_counted(
    numbers: list[int | None],
    readings: list[list[Reading | None]],
) -> dict[int, list[np.ndarray]]:
    """`harvest` for numbers printed at system starts only, which never stand next to each other: two of them corroborate each other when
    they are exactly as many slots apart as their numbers say, and then every slot in between must be the number the count gives."""
    samples: dict[int, list[np.ndarray]] = {}
    offsets = [None if number is None else number - index for index, number in enumerate(numbers)]
    for index, number in enumerate(numbers):
        before, after = (set(part) - {None} for part in (offsets[:index], offsets[index + 1 :]))
        if len(before & after) == 1:
            _add_glyphs(samples, index + (before & after).pop(), readings[index])
        elif offsets[index] in before | after:
            _add_glyphs(samples, number, [item for item in readings[index] if item is not None and item.number == number])
    return samples


def _add_glyphs(samples: dict[int, list[np.ndarray]], number: int, found: list[Reading | None]) -> None:
    text = str(number)
    for item in found:
        if item is None or len(item.canvases) != len(text):
            continue
        for digit, canvas in zip(text, item.canvases):
            samples.setdefault(int(digit), []).append(canvas)


def _heed_right(slots: list[Slot], readings: dict[int, list[Reading | None]]) -> dict[int, list[Reading | None]]:
    """Drop per-frame readings that conflict with the immediately adjacent right measure in the same frame:
    when the right neighbor clearly reads 3 and this slot reads 2 on other frames, a frame reading 1 is a cursor-induced misread.
    Run before voting so misreads don't tie the vote or trigger a false slot split."""
    result = {}
    for here, slot in enumerate(slots):
        found = readings[id(slot)]
        own = {item.number for item in found if item is not None}
        if len(own) > 1:
            due = {
                (measure.frame, measure.row, measure.left): item.number - 1
                for other in slots[here + 1 : here + 1 + _MERGE_REACH]
                for measure, item in zip(other.observations, readings[id(other)])
                if item is not None and item.score >= CONFIDENT and item.number - 1 in own
            }
            wanted = [due.get((measure.frame, measure.row, measure.right)) for measure in slot.observations]
            found = [None if item is not None and want is not None and item.number != want else item for item, want in zip(found, wanted)]
        result[id(slot)] = found
    return result


# Minimum frames required to accept anything read from a pinned header.
_PINNED_VOTES = 3


def pinned_choice(votes: Counter):
    """The pinned-header reading most frames agree on, or None."""
    value, count = votes.most_common(1)[0] if votes else (None, 0)
    return value if count >= _PINNED_VOTES and 2 * count > votes.total() else None


def _heed_pinned(slots: list[Slot], readings: dict[int, list[Reading | None]]) -> None:
    """Use pinned "#29" measure badges (`Slot.ordinals`) when consistent across the song: read every frame and more reliable
    than tiny barline labels, overriding conflicting per-frame readings.

    Requires >= 4 slots, monotonic non-decreasing ordinals (occasional 0-step duplicates are left to `_merge`), and agreement
    with confident barline readings (chord names like "#m7" stay constant or disagree). If >= 80% of slots have pinned ordinals
    and < 25% have confident barline readings, the score likely lacks printed barline numbers (only stray accidentals/stems read as 1/7),
    so don't let those veto the pinned numbers."""
    pinned: list[tuple[Slot, int]] = []
    for slot in slots:
        number = pinned_choice(slot.ordinals)
        if number is not None:
            pinned.append((slot, number))
    steps = [b - a for (_, a), (_, b) in zip(pinned, pinned[1:])]
    if len(pinned) < 4 or min(steps) < 0 or steps.count(0) > 0.1 * len(pinned):
        return
    same = [slot.number == number for slot, number in pinned if slot.number is not None and slot.number_score >= CONFIDENT]
    unprinted = len(pinned) >= 0.8 * len(slots) and len(same) < 0.25 * len(pinned)
    if 2 * sum(same) < len(same) and not unprinted:
        return
    for slot, number in pinned:
        slot.number, slot.number_score = number, _SURE_MERGE + 0.05
        readings[id(slot)] = [item if item is not None and item.number == number else None for item in readings[id(slot)]]


# Slots a run linked across screens must hold before its count outweighs what the single slots read.
_CHAIN = 12


def _count_along(slots: list[Slot], rows: Iterable[tuple[int, ...]]) -> dict[int, int]:
    """Numbers by slot id for long runs of measures linked across screens: a score scrolling by less than a screen shows its last measures again
    on the next row, so place after place the run is one count, and most of its readings must agree on where it starts.

    A run that contradicts itself (one slot at two places, or several slots off by the same amount without one digit explaining it: a slot too many
    or too few between), that fits on a single row, or whose readings do not reach a majority is left alone, and so are its ends beyond the first
    and last slot read as counted."""
    known = {slot.id: slot for slot in slots}
    rests = {slot.id for slot in slots if is_multirest(slot.latest)}
    beside: dict[int, set[tuple[int, int]]] = {}
    longest = 0
    for row in set(rows):
        longest = max(longest, len(row))
        for a, b in zip(row, row[1:]):
            if a in known and b in known and a not in rests:
                beside.setdefault(a, set()).add((b, 1))
                beside.setdefault(b, set()).add((a, -1))
    counted: dict[int, int] = {}
    seen: set[int] = set()
    for start in beside:
        if start in seen:
            continue
        place, waiting, sound = {start: 0}, [start], True
        while waiting:
            here = waiting.pop()
            for other, step in beside[here]:
                if other not in place:
                    place[other] = place[here] + step
                    waiting.append(other)
                sound = sound and place[other] == place[here] + step
        seen |= place.keys()
        length = max(place.values()) - min(place.values()) + 1
        starts = Counter(known[key].number - at for key, at in place.items() if known[key].number is not None)
        if not sound or length < max(_CHAIN, longest + 1) or not starts:
            continue
        first, votes = starts.most_common(1)[0]
        read = {key: (known[key].number, first + at) for key, at in place.items() if known[key].number is not None}
        shifted = {start for start, count in starts.items() if start != first and count > 1}
        if 2 * votes <= starts.total() or any(
            len(slips := {(_slip(number, due) or (0,))[1:] for number, due in read.values() if number - due == start - first}) > 1 or () in slips for start in shifted
        ):
            continue
        agreed = [due for number, due in read.values() if number == due]
        width = {number: known[key].latest.darkness.shape[1] for key, (number, due) in read.items() if number == due}

        def joined(key: int, due: int) -> bool:
            # A barline missed in between joins two measures, which carry the number of the first but stand next to what follows the second.
            whole = known[key].latest
            return known[key].number == due - 1 and abs(whole.darkness.shape[1] - width.get(due - 1, 0) - width.get(due, 0)) <= whole.spacing

        counted |= {key: first + at for key, at in place.items() if min(agreed) <= first + at <= max(agreed) and not joined(key, first + at)}
    return counted


def _agree_in_rows(slots: list[Slot], rows: Iterable[tuple[int, ...]]) -> set[int]:
    """Within a single system row, adjacent measures increment by +1 (except across multirests). When >= 2 slots in a row
    agree on a consistent base number, fill unread slots and correct low-confidence (< `_SURE_MERGE`, uncorroborated) or
    truncated/extra-digit readings.

    Duplicate tracked slots are often unread; numbering them prevents them from falsely filling later gaps without warning.
    Returns the set of slot IDs whose numbers were confirmed.
    """
    settled: set[int] = set()
    known = {slot.id: slot for slot in slots}
    rests = {slot.id for slot in slots if is_multirest(slot.latest)}
    # Split rows after multirests since numbering jumps there; keep short fragments as positional placeholders.
    runs: set[tuple[int, ...]] = set()
    for row in rows:
        start = 0
        for end, key in enumerate(row, start=1):
            if key in rests or end == len(row):
                runs.add(row[start:end])
                start = end
    # Slots whose left or right neighbor differs by exactly 1 have direct corroboration.
    backed = {
        key
        for run in runs
        for a, b in zip(run, run[1:])
        if a in known and b in known and known[a].number is not None and known[b].number == known[a].number + 1
        for key in (a, b)
    }

    def base_of(run: tuple[int, ...]) -> tuple[int, int, int] | None:
        """Return `(supporting_slots, exact_matches, base_number)` for `run`. Prefix/suffix-truncated or extra-digit readings
        (e.g., 115 -> 5) also count as support. On ties in total support, prefer fewer extra-digit explanations and more exact matches
        (4, 5, 16, 117 -> 114..117 rather than 14..17); otherwise return None as ambiguous.
        On the opening row, if >= 2 exact small numbers agree, reject large bases built from one misread large number plus truncated digits
        (e.g., 2, 1, 6 -> 2..6, not 137..146 anchored by a misread 141)."""
        read = [(place, known[key].number) for place, key in enumerate(run) if key in known and known[key].number is not None]
        votes = []
        for base in {number - place for place, number in read}:
            exact = sum(number == base + place for place, number in read)
            cut = sum(_truncated(number, base + place) for place, number in read)
            extra = sum(number != base + place and _same_or_extra(number, base + place) for place, number in read)
            votes.append((exact + cut + extra, exact, -extra, base))
        votes.sort(reverse=True)
        # Reject bases relying mostly on extra-digit explanations when a clean base has >= 2 exact matches and 0 extra-digit hacks:
        # e.g., 178, 179, 180, 811, 182, 83 -> 178..183, not 78..83 anchored on truncated 83.
        firm = max((item[1] for item in votes if item[1] >= 2 and item[2] == 0), default=0)
        votes = [item for item in votes if item[1] >= firm or -2 * item[2] <= item[0]]
        if slots[0].id in run:
            early = [item for item in votes if item[3] <= _BEYOND and item[1] >= 2 and item[2] == 0]
            votes = [item for item in votes if not early or item[3] <= _BEYOND or item[1] >= early[0][1]]
        if not votes or votes[0][0] < 2:
            # Two numbers that would agree but for one digit: a sure one outweighs an unsure one (99, 50 -> 49, 50).
            sure = [number - place for place, number in read if known[run[place]].number_score > _SURE_MERGE]
            if len(read) == 2 and len(sure) == 1 and all(number == sure[0] + place or _slip(number, sure[0] + place) for place, number in read):
                return 2, 1, sure[0]
            return None
        solid = votes[0][1] >= 2 and votes[0][2] == 0
        if any(item[0] == votes[0][0] and item[2] >= votes[0][2] and not (solid and item[1] < votes[0][1]) for item in votes[1:]):
            return None
        return votes[0][0], votes[0][1], votes[0][3]

    def misread(key: int, number: int) -> bool:
        """Return True if this slot's number disagrees with `number` and is safe to overwrite (truncated/extra digit, or low-confidence and uncorroborated)."""
        slot = known[key]
        return slot.number not in (None, number) and (_ends_of(slot.number, number) or (slot.number_score < _SURE_MERGE and key not in backed))

    # Settle best-supported rows first (breaking ties by exact match count) so their numbers can corroborate other rows.
    waiting = {run for run in runs if len(run) > 1}
    while waiting:
        ranked = [(*found, run) for run in waiting if (found := base_of(run)) is not None]
        if not ranked:
            break
        _votes, exact, base, run = max(ranked)
        waiting.discard(run)
        due = dict(zip(run, itertools.count(base)))
        # Neighbors can back each other up with the same digit confused (18, 19 beside 50, 51, 52): one mistake repeated, which gives way to a larger exact majority.
        odd = {key for key in run if key in known and known[key].number not in (None, due[key])}
        repeated = exact > len(odd) > 1 and len(slips := {_slip(known[key].number, due[key]) for key in odd}) == 1 and None not in slips
        # Don't treat a misread about to be overwritten as holding its number (e.g., 4 misread as 1 frees 1 for the real measure 1).
        held = {known[key].number for key in run if key in known and not misread(key, due[key]) and not (repeated and key in odd)}
        for number, key in enumerate(run, start=base):
            slot = known.get(key)
            # Don't number slots that only have truncated observations; doing so would displace the full copy appearing later.
            if slot is None or all(item.cut for item in slot.observations):
                if slot is not None and slot.number == number:
                    settled.add(key)
                continue
            if number < 1:
                # Pickup/anacrusis measures before measure 1 aren't numbered; any reading there is a rehearsal mark or tempo digit.
                if slot.number is not None and slot.number_score < _SURE_MERGE:
                    slot.number, slot.number_score = None, 0.0
                continue
            if slot.number != number:
                if number in held:
                    continue
                if slot.number is not None and not misread(key, number) and not repeated:
                    continue
                slot.number, slot.number_score = number, _SURE_MERGE
            # Self-read and row-corroborated numbers rank above pure neighbor-inferred ones (`_longest_increasing` prefers > `_SURE_MERGE`).
            elif slot.number_score <= _SURE_MERGE:
                slot.number_score = _SURE_MERGE + 0.05
            settled.add(key)
    # A row with a single number proves nothing by itself, but an unread slot beside it that looks like the slot already holding
    # the number due there is a replay of it (e.g. the last page fading out while its other numbers are too blurred to read).
    owners = {slot.number: slot for slot in slots if slot.number is not None}
    for run in waiting:
        read = [(place, known[key].number) for place, key in enumerate(run) if key in known and known[key].number is not None]
        if len(read) != 1:
            continue
        for number, key in enumerate(run, start=read[0][1] - read[0][0]):
            slot, owner = known.get(key), owners.get(number)
            if slot is not None and slot.number is None and owner is not None and not slot.latest.cut and same_measure(slot.latest, owner.latest):
                slot.number, slot.number_score = number, _SURE_MERGE
    return settled


def _slip(read: int, number: int) -> tuple[int, str, str] | None:
    """The only digit in which two numbers of equal length differ, as (place, read, printed); None if they differ otherwise."""
    pairs = list(zip(str(read), str(number)))
    slips = [(place, a, b) for place, (a, b) in enumerate(pairs) if a != b]
    return slips[0] if len(slips) == 1 and len(str(read)) == len(str(number)) else None


def _ends_of(read: int, number: int) -> bool:
    """Return True if `read` matches `number`, is truncated at either end (115 -> 5 or 15), or has one extra leading/trailing digit (5 -> 15)."""
    return _truncated(read, number) or _same_or_extra(read, number)


def _split(slots: list[Slot], readings: dict[int, list[Reading | None]], settled: Iterable[int] = ()) -> tuple[list[Slot], int]:
    """Split slots that clearly read two distinct numbers (>= 2 votes each), indicating the tracker mixed observations from multiple measures.

    Group observations by number: transfer groups whose number already has an owner slot, or create a new slot otherwise.
    Tracking only mixes nearby measures, so numbers owned beyond ±4 slots (e.g., 134 misread as 31) stay in the original slot
    rather than overwriting that distant slot's `latest`. For slots in `settled`, prefix/suffix-corrupted readings (70 -> 701) also stay put.
    """
    owners = {slot.number: slot for slot in slots if slot.number is not None}
    numbered = set(owners)
    extra: dict[int, list[tuple[object, Reading]]] = {}
    result: list[Slot] = []
    split = 0
    next_id = max(slot.id for slot in slots) + 1
    for here, slot in enumerate(slots):
        found = readings[id(slot)]
        counts = Counter(item.number for item in found if item is not None)
        best: dict[int, float] = {}
        for item in found:
            if item is not None:
                best[item.number] = max(best.get(item.number, 0.0), item.score)
        strong = [number for number, votes in counts.most_common() if votes >= 2]
        if slot.id in settled:
            strong = [number for number in strong if number == slot.number or not _ends_of(number, slot.number)]
        nearby = {other.number for other in slots[max(0, here - _MERGE_REACH) : here + _MERGE_REACH + 1]}
        far = {number for number in strong if number in numbered and number not in nearby}
        # Require at least one confident reading for the split-out number (motion blur during turns often misreads 51 as 52 at ~0.6).
        if len(strong) < 2 or all(best[number] < CONFIDENT for number in strong if number != slot.number):
            result.append(slot)
            continue
        split += 1
        keep = slot.number if slot.number in strong else None
        kept_measures = []
        for measure, item in zip(slot.observations, found):
            if item is None or item.number not in strong or item.number == keep or item.number in far:
                kept_measures.append(measure)
                continue
            owner = owners.get(item.number)
            if owner is not None and owner is not slot:
                # Don't pollute a settled slot with motion-blurred glimpse frames (see `Slot.absorb`).
                if len(owner.observations) < MAX_OBSERVATIONS and (owner.glimpsed or not slot.glimpsed):
                    owner.observations.append(measure)
                continue
            extra.setdefault(item.number, []).append((measure, item))
        slot.observations = kept_measures or slot.observations
        if keep is not None or kept_measures:
            result.append(slot)
        for number in list(extra):
            pairs = extra.pop(number)
            measures = [measure for measure, _item in pairs]
            piece = Slot(
                next_id,
                observations=measures,
                seen=len(measures),
                first_seconds=min(item.seconds for item in measures),
            )
            piece.number = number
            piece.number_score = float(np.mean([item.score for _measure, item in pairs]))
            owners[number] = piece
            next_id += 1
            result.append(piece)
    return result, split


def _tuck_tail(slots: list[Slot]) -> tuple[list[Slot], int]:
    """Handle a duplicated final system where the numbered last measure already merged with its earlier copy, leaving its
    unnumbered left-hand siblings stranded after it. Because they appeared before the last measure in the same frame,
    merge matching ones back right-to-left or reinsert unmatched ones before the last measure."""
    last = next((index for index in range(len(slots) - 1, -1, -1) if slots[index].number is not None), None)
    if last is None:
        return slots, 0
    tail = [slot for slot in slots[last + 1 :] if _shown_before(slot, slots[last])]
    result = slots[:last]
    place = last
    for slot in reversed(tail):
        twin = next(
            (index for index in range(place - 1, max(-1, place - 1 - _MERGE_REACH), -1) if loosely_same(result[index].latest, slot.latest) and not _together(result[index], slot)),
            None,
        )
        if twin is None:
            result.insert(place, slot)
        else:
            result[twin].absorb(slot)
            place = twin
    tucked = {id(slot) for slot in tail}
    result += [slot for slot in slots[last:] if id(slot) not in tucked]
    return result, len(slots) - len(result)


def _drop_faded(slots: list[Slot]) -> tuple[list[Slot], int]:
    """Drop trailing unnumbered slots formed when interior barlines fade out first during ending fade-out, merging two prior
    measures into one spanning their outer barlines. Returns `(kept_slots, dropped_count)`."""
    last = max((index for index, slot in enumerate(slots) if slot.number is not None), default=len(slots))

    def runs_together(piece: Measure) -> bool:
        near = 0.3 * piece.spacing
        page = [slot.latest for slot in slots[: last + 1] if slot.latest.row == piece.row and 0 < piece.seconds - slot.latest.seconds <= 2.0]
        starts = any(abs(item.left - piece.left) <= near and item.right < piece.right - near for item in page)
        return starts and any(abs(item.right - piece.right) <= near and item.left > piece.left + near for item in page)

    kept = [slot for index, slot in enumerate(slots) if index <= last or not runs_together(slot.latest)]
    return kept, len(slots) - len(kept)


def _numbered_throughout(slots: list[Slot]) -> bool:
    """Return True if most slots read a number of their own; otherwise the score prints numbers at system starts only."""
    return 2 * sum(slot.number_score > 0.5 for slot in slots) > len(slots)


def _drop_blank_tail(slots: list[Slot]) -> tuple[list[Slot], int]:
    """In a score numbering every measure, drop trailing unnumbered slots that hold bare staff lines only: the stretch between the final barline
    and the edge of a score panel sliding out of view. Kept if the last numbered measure is just as bare: such a score ends in printed empty measures.
    Returns `(kept_slots, dropped_count)`."""
    if not _numbered_throughout(slots):
        return slots, 0
    # Such a stretch prints no number: one counted on from its row does not make it a measure.
    last = max((index for index, slot in enumerate(slots) if slot.number is not None and (slot.number_score > _SURE_MERGE or _labelled(slot.latest))), default=len(slots) - 1)

    def blank(piece: Measure) -> bool:
        spacing, (x, y) = piece.spacing, piece.origin
        inside = piece.darkness[:, int(piece.left - x + 1.2 * spacing) : max(0, int(piece.right - x - 1.2 * spacing))] >= 110
        top = piece.top - y
        rows = [row for row in range(int(top), min(len(inside), int(top + max(piece.lines)))) if all(abs(row - top - line) > 0.2 * spacing for line in piece.lines)]
        return bool(inside.shape[1]) and float(inside[rows].sum()) < 0.1 * spacing**2

    if blank(slots[last].latest):
        return slots, 0
    kept = [slot for index, slot in enumerate(slots) if index <= last or not blank(slot.latest)]
    return kept, len(slots) - len(kept)


def _labelled(piece: Measure) -> bool:
    """Whether anything is printed where the measure number goes."""
    return piece.label is not None and bool(stroke_mask(piece.label, piece.label_valid, piece.spacing).any())


def _off_the_end(slots: list[Slot], proven: Mapping[int, int | None]) -> dict[int, int | None]:
    """`proven` without the slots seen right of the last numbered slot in one frame: they follow it, whatever number their row was taken for."""
    last = next((slot for slot in reversed(slots) if slot.number is not None), None)
    return {slot.id: proven[slot.id] for slot in slots if slot.id in proven and not (last and _shown_before(last, slot))}


def _before_replays(slots: list[Slot]) -> dict[int, int]:
    """Unread slots shown before a repeat of measure `n` (a player winding back after the end), as slot id -> `n`: whatever precedes a measure
    already shown was shown already too. The repeat must look like the measure holding its number, since a truncated 127 reads 12 as well."""
    owners: dict[int, Slot] = {}
    repeats = []
    for slot in slots:
        if slot.number is None:
            continue
        owner = owners.setdefault(slot.number, slot)
        if owner.first_seconds + _LATE < slot.first_seconds and slot.number_score >= CONFIDENT and loosely_same(owner.latest, slot.latest):
            repeats.append(slot)
    return {slot.id: repeat.number for slot in slots if slot.number is None for repeat in repeats if _shown_before(slot, repeat)}


def _drop_redundant(slots: list[Slot], proven: Mapping[int, int | None] = MappingProxyType({})) -> tuple[list[Slot], int]:
    """Between two numbered slots `p` and `q`, at most `q - p - 1` measures can fit; drop excess unnumbered duplicates.

    If `p` is a multirest (thick bar across the middle staff line), it spans at least 2 numbers (`p`, `p+1`), leaving at most
    `q - p - 2` slots (or 0 if its printed count reaches `q`). Drop candidates in priority order: visually similar to either
    flanking slot, truncated-only observations, then lowest frame count.
    """
    # Trailing numbered slots appearing much earlier than the preceding slot are misread earlier duplicates (e.g., 68 -> 118)
    # that sorted to the end and would otherwise open a fake gap.
    tail = len(slots)
    while tail >= 2 and slots[tail - 1].number is not None and slots[tail - 1].first_seconds + _LATE < slots[tail - 2].first_seconds:
        tail -= 1
    drop: set[int] = set(range(tail, len(slots)))
    numbered = [index for index, slot in enumerate(slots[:tail]) if slot.number is not None]
    if numbered:
        drop.update(_leading_surplus(slots, numbered[0]))
        # Unnumbered slots after the last numbered slot that appeared much earlier cannot be ending measures:
        # they are unread duplicates (e.g., system-start measures in page view whose numbers sit after the clef) stranded at the tail.
        last = slots[numbered[-1]]
        drop.update(index for index in range(numbered[-1] + 1, len(slots)) if slots[index].first_seconds + _LATE < last.first_seconds)
        # Video looping back to the beginning after ending: an unnumbered slot appearing later that loosely matches measure 1
        # (and everything after it) is a replay (measure 1 carries clef/meter so it is visually distinctive even under a cursor).
        replay = next(
            (index for index in range(numbered[-1] + 1, len(slots)) if slots[index].first_seconds > last.first_seconds and loosely_same(slots[0].latest, slots[index].latest)),
            None,
        )
        if replay is not None:
            drop.update(range(replay, len(slots)))
        # If replay had the right edge partially occluded so a measure looks different and lost its number during reorder,
        # drop it when its row-proven number (`proven`) is already present.
        taken = {slots[index].number for index in numbered}
        drop.update(index for index in range(numbered[-1] + 1, len(slots)) if proven.get(slots[index].id) in taken)
    for left, right in zip(numbered, numbered[1:]):
        run = list(range(left + 1, right))
        if not run:
            continue
        before, after = slots[left], slots[right]
        assert before.number is not None and after.number is not None

        def alike(index: int) -> bool:
            # Two slots seen side by side on the same system are distinct measures even if visually identical.
            slot = slots[index]
            return any(loosely_same(end.latest, slot.latest) and not _apart(end, slot) for end in (before, after))

        def redundancy(index: int) -> tuple[int, int, int]:
            # Prefer dropping slots with only score-box-clipped observations (the half-visible pre-turn copy).
            whole = any(not item.cut for item in slots[index].observations)
            return (0 if alike(index) else 1, int(whole), slots[index].seen)

        if is_multirest(before.latest):
            # Drop duplicates matching either flank first, then keep up to `q - p - 2` distinct measures (or 0 if printed rest count fills the gap).
            twins = [index for index in run if alike(index)]
            drop.update(twins)
            run = [index for index in run if index not in twins]
            room = 0 if before.number + (_printed_rests(before) or 0) == after.number else max(0, after.number - before.number - 2)
        else:
            room = after.number - before.number - 1
        surplus = len(run) - room
        if surplus <= 0:
            continue
        drop.update(sorted(run, key=redundancy)[:surplus])
    return [slot for index, slot in enumerate(slots) if index not in drop], len(drop)


def _leading_surplus(slots: list[Slot], first: int) -> list[int]:
    """At most `n - 1` measures can precede the first numbered slot (number `n`). Among excess unnumbered slots, drop
    visual duplicates of `head` first (merging their observations back, e.g. intro copy with clef-occluded number), then later-appearing ones.
    Slots seen side by side with `head` on the same system are pickup measures (unnumbered) and kept."""
    head = slots[first]
    assert head.number is not None
    run = [index for index in range(first) if not _apart(slots[index], head)]
    surplus = len(run) - (head.number - 1)
    if surplus <= 0:
        return []

    def redundancy(index: int) -> tuple[int, float]:
        alike = loosely_same(head.latest, slots[index].latest)
        return (0 if alike else 1, -slots[index].first_seconds)

    dropped = sorted(run, key=redundancy)[:surplus]
    for index in dropped:
        slot = slots[index]
        if loosely_same(head.latest, slot.latest):
            head.absorb(slot)
            head.first_seconds = min(head.first_seconds, slot.first_seconds)
    return dropped


def is_multirest(measure: Measure) -> bool:
    """Detect a multirest: a long, thick horizontal bar centered on the middle line of the first (5-line) staff
    (unlike beamed sixteenth-note groups, which are offset from the middle line)."""
    from video2score.measures import PAD_ABOVE

    count = measure.layout[0][0] if measure.layout else 0
    if count != 5 or len(measure.lines) < 5:
        return False
    spacing = measure.spacing
    middle = int(round(PAD_ABOVE * spacing + measure.lines[2]))
    # Continuous thick ink across >= 25% of measure width (measures with large numbers are wider so the bar is relatively shorter).
    return all(
        rest_bar(measure.darkness >= 150, middle - reach, middle + reach + 1, 0.25 * measure.width, thick * spacing, spacing)
        for reach, thick in ((int(spacing), 0.4), (int(round(0.4 * spacing)), 0.45))
    )


def _printed_rests(slot: Slot) -> int | None:
    """Majority-voted printed measure count above a multirest slot."""
    from video2score.measures import PAD_ABOVE

    read = Counter(
        read_multirest(multirest_digits(255 - item.darkness, PAD_ABOVE * item.spacing + item.lines[0], item.spacing, (0, item.width)))
        for item in slot.observations
    )
    return read.most_common(1)[0][0]


def _fill_from_neighbours(
    slots: list[Slot],
    readings: dict[int, list[Reading | None]],
) -> None:
    """Infer numbers for unnumbered slots from flanking numbered slots:

    - If exactly one candidate reading falls strictly between the flanking numbers, pick it (resolves ties like 87 vs 822 -> 87);
    - If flanking numbers differ by 2 around a single unnumbered slot, assign the middle number;
    - If a consecutive run of `k` unnumbered slots sits between numbers differing by `k + 1` (e.g. 68, ?, ?, 71), fill sequentially.
    """
    for index, slot in enumerate(slots):
        if slot.number is not None or index == 0 or index + 1 >= len(slots):
            continue
        before, after = slots[index - 1].number, slots[index + 1].number
        if before is None or after is None:
            continue
        candidates = {
            item.number
            for item in readings.get(id(slot), [])
            if item is not None and item.score >= 0.6 and before < item.number < after
        }
        if len(candidates) == 1:
            slot.number = candidates.pop()
            slot.number_score = 0.6
        elif not candidates and after - before == 2:
            slot.number = before + 1
            slot.number_score = 0.5
    index = 1
    while index < len(slots):
        if slots[index].number is not None:
            index += 1
            continue
        end = index
        while end < len(slots) and slots[end].number is None:
            end += 1
        before = slots[index - 1].number
        after = slots[end].number if end < len(slots) else None
        if before is not None and after is not None and after - before == end - index + 1:
            for offset, slot in enumerate(slots[index:end], start=1):
                slot.number = before + offset
                slot.number_score = 0.5
        index = end


def _count_ends(slots: list[Slot]) -> None:
    """With numbers printed at system starts only (few slots read their own), nothing beyond the first and last read number
    lets `_fill_from_neighbours` number the opening and closing measures: count them off instead. An opening multirest is measure 1."""
    numbered = [index for index, slot in enumerate(slots) if slot.number is not None]
    if len(numbered) < 4 or _numbered_throughout(slots):
        return
    first, last = numbered[0], numbered[-1]
    if slots[first].number > first and not any(is_multirest(slot.latest) for slot in slots[1:first]):
        for index in range(first):
            slots[index].number, slots[index].number_score = slots[first].number - first + index, 0.5
        if is_multirest(slots[0].latest):
            slots[0].number = 1
    for index in range(last + 1, len(slots)):
        if is_multirest(slots[index - 1].latest):
            break
        slots[index].number, slots[index].number_score = slots[index - 1].number + 1, 0.5


def _merge(slots: list[Slot]) -> tuple[list[Slot], int, int]:
    """Merge nearby slots sharing the same number (and visually consistent) as duplicate captures of the same measure.

    Tracker duplicates always appear close together; distant same-numbered slots are usually misreads (e.g., 48 -> 42),
    so clear the lower-confidence one's number without merging.
    """
    first: dict[int, tuple[int, Slot]] = {}
    result: list[Slot] = []
    merged = cleared = 0
    edge = min((item.left for slot in slots for item in slot.observations), default=0)
    for slot in slots:
        if slot.number is None:
            result.append(slot)
            continue
        found = first.get(slot.number)
        if found is None:
            first[slot.number] = (len(result), slot)
            result.append(slot)
            continue
        position, earlier = found
        confident = min(earlier.number_score, slot.number_score) >= CONFIDENT
        near = len(result) - position <= _MERGE_REACH
        # Measure numbers are unique: when nearby and highly confident, merge even if note animations/backgrounds reduced visual similarity.
        sure = min(earlier.number_score, slot.number_score) >= _SURE_MERGE
        if near and ((confident and loosely_same(earlier.latest, slot.latest)) or sure):
            tail, whole = sorted((earlier, slot), key=lambda item: item.latest.left)
            full = whole.latest
            if full.left <= edge + 3.0 * full.spacing:
                # The whole one scrolled on to the left edge as well: a clearly narrower one is the tail, judged against the other at its widest.
                (narrow, short), (wide, long) = sorted(((_widest(item), item) for item in (earlier, slot)), key=lambda item: item[0].darkness.shape[1])
                if wide.darkness.shape[1] > narrow.darkness.shape[1] + full.spacing:
                    tail, whole, full = short, long, wide
            if not whole.glimpsed and _is_tail(tail.latest, full, edge):
                # Mixing a left-cropped tail with a full measure during cleaning blurs or erases notes; mark it glimpsed so its pixels are skipped.
                tail.glimpsed = True
            earlier.absorb(slot)
            earlier.number_score = max(earlier.number_score, slot.number_score)
            merged += 1
            continue
        loser = slot if slot.number_score <= earlier.number_score else earlier
        if loser is earlier:
            first[slot.number] = (len(result), slot)
        loser.number = None
        loser.number_score = 0.0
        cleared += 1
        result.append(slot)
    return result, merged, cleared


def _widest(slot: Slot) -> Measure:
    return max(slot.observations, key=lambda seen: seen.darkness.shape[1])


def _is_tail(tail: Measure, whole: Measure, edge: int) -> bool:
    """Return True if `tail` sits at the left edge (`edge`, allowing >2 Sp for a brace) while `whole` appeared fully
    elsewhere, and their right halves match significantly better than their left halves (post-turn remnant of the previous
    screen's last measure, possibly covered by a fixed header panel or merged with a partial neighbor)."""
    if not tail.left <= edge + 3.0 * tail.spacing < whole.left:
        return False
    height = min(len(tail.darkness), len(whole.darkness))
    half = min(tail.darkness.shape[1], whole.darkness.shape[1]) // 2

    def alike(columns: slice) -> float:
        a, b = (item.darkness[:height, columns] >= 128 for item in (tail, whole))
        grown_a, grown_b = (cv2.dilate(image.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0 for image in (a, b))
        return (np.count_nonzero(a & grown_b) + np.count_nonzero(b & grown_a)) / max(1, np.count_nonzero(a) + np.count_nonzero(b))

    return alike(slice(-half, None)) >= alike(slice(0, half)) + 0.2


def _absorb(
    slots: list[Slot],
    readings: dict[int, list[Reading | None]],
) -> tuple[list[Slot], int]:
    """Absorb an unnumbered slot into an adjacent numbered slot when at least one observation clearly read that neighbor's number.

    Such slots typically only had frames where the number was cropped or occluded, preventing a majority vote.
    """
    result: list[Slot] = []
    absorbed = 0
    owners = {slot.number: slot for slot in slots if slot.number is not None}
    for index, slot in enumerate(slots):
        if slot.number is not None:
            result.append(slot)
            continue
        # Adjacency is strong evidence, so accept slightly lower confidence and single-extra-digit readings (10 -> 101).
        heard = {
            item.number
            for item in readings.get(id(slot), [])
            if item is not None and item.score >= 0.6
        }
        neighbours = [result[-1]] if result else []
        if index + 1 < len(slots):
            neighbours.append(slots[index + 1])
        # Require visual similarity as well so a misread (102 -> 101) doesn't merge a distinct measure,
        # and never merge two slots seen in the same frame (needed to distinguish identical whole-measure rests under a watermark).
        target = next(
            (
                item
                for item in neighbours
                if item.number is not None
                and any(_same_or_extra(number, item.number) for number in heard)
                and loosely_same(item.latest, slot.latest)
                and not _together(item, slot)
            ),
            None,
        )
        if target is not None:
            target.absorb(slot)
            absorbed += 1
            continue
        # If every number heard is already owned by another slot and visually matches one of them, this slot is a mixed duplicate.
        # Exception: if it sits in a single-bar gap and read a truncated piece of the missing number (170, ?, 172 reading 1), keep it.
        around = [slots[other].number for other in (index - 1, index + 1) if 0 <= other < len(slots)]
        missing = around[0] + 1 if len(around) == 2 and None not in around and around[1] - around[0] == 2 else None
        if (
            heard
            and not (missing is not None and any(_truncated(number, missing) for number in heard))
            and all(number in owners for number in heard)
            and any(loosely_same(owners[number].latest, slot.latest) and not _together(owners[number], slot) for number in heard)
        ):
            absorbed += 1
            continue
        result.append(slot)
    return result, absorbed


def _together(a: Slot, b: Slot) -> bool:
    """Return True if both slots have observations in the same frame (each measure per frame belongs to at most one slot, so they are distinct)."""
    return not {item.frame for item in a.observations}.isdisjoint(item.frame for item in b.observations)


def _shown_before(a: Slot, b: Slot) -> bool | None:
    """Return True if `a` appears before `b` (upper system or further left on the same system) in a shared frame, or None if never seen together."""
    seen = {item.frame: item for item in a.observations}
    for item in b.observations:
        other = seen.get(item.frame)
        if other is not None:
            return (other.row, other.left) < (item.row, item.left)
    return None


def _same_or_extra(read: int, number: int) -> bool:
    """Return True if `read` equals `number` or has one spurious extra leading/trailing digit from an adjacent stroke."""
    text, want = str(read), str(number)
    return text == want or (len(text) == len(want) + 1 and (text.startswith(want) or text.endswith(want)))


def _truncated(read: int, number: int) -> bool:
    """Return True if `read` is a proper prefix or suffix of `number` (e.g., 17 -> 1, 157 -> 57)."""
    text, want = str(read), str(number)
    return len(text) < len(want) and (want.startswith(text) or want.endswith(text))


def _reorder(slots: list[Slot]) -> tuple[list[Slot], int, int]:
    """Build a spine from the longest increasing subsequence of measure numbers; move off-spine numbered slots to their
    numbered positions if unoccupied and confident, otherwise clear their numbers as misreads.

    Unnumbered slots stay attached to the preceding slot and move with it as a block.
    """
    numbered = [index for index, slot in enumerate(slots) if slot.number is not None]
    keep = set(_longest_increasing([(slots[index].number, slots[index].number_score) for index in numbered]))
    spine = {numbered[position] for position in keep}
    taken = {slots[index].number for index in spine}
    # Current slot index holding each spine number (duplicates will be moved next to it).
    holder = {slots[index].number: index for index in spine}
    # Multirests on the spine own all numbers up to the next spine number: numbers falling inside are misreads (e.g., 112 -> 12).
    covered: list[tuple[int, int]] = []
    ordered_spine = sorted(spine)
    for index, following in zip(ordered_spine, ordered_spine[1:]):
        if is_multirest(slots[index].latest):
            covered.append((slots[index].number, slots[following].number))
    spine_times = sorted((slots[index].number, slots[index].first_seconds) for index in spine)
    multirests = {start for start, _end in covered}
    blocks: list[tuple[float, list[Slot]]] = []
    # Block for each spine number, plus any duplicate blocks that originally preceded it (with their trailing unnumbered slots).
    holder_block: dict[int, list[Slot]] = {}
    early: dict[int, list[list[Slot]]] = {}
    moved = misread = 0
    for index, slot in enumerate(slots):
        number = slot.number
        if number is None:
            if blocks:
                blocks[-1][1].append(slot)
            else:
                blocks.append((float("-inf"), [slot]))
            continue
        if index in spine:
            holder_block[number] = [slot]
            blocks.append((float(number), holder_block[number]))
            continue
        inside_rest = any(start < number < end for start, end in covered)
        # A measure cannot appear much later than a subsequent measure (scores appear in order): much later indicates a truncated number (21 -> 1).
        following = next((seconds for value, seconds in spine_times if value > number), None)
        too_late = following is not None and slot.first_seconds > following + _LATE
        # Jumping far past the highest spine number with no later anchor is likely a misread (181 -> 811); don't move to the end.
        beyond = following is None and bool(spine_times) and number > spine_times[-1][0] + _BEYOND
        too_late = too_late or beyond
        # A slot appearing after a spine measure in the same frame must have a larger number (and vice versa); contradiction indicates a misread (148 -> 142).
        disordered = any(
            (shown := _shown_before(slots[other], slot)) is not None and (slots[other].number >= number if shown else slots[other].number <= number)
            for other in spine
            if abs(other - index) <= _MERGE_REACH * 2
        )
        too_late = too_late or disordered
        # Single-bar spine gap flanked by 2 consecutive measures on each side with no other numbered slot inside, where `number`
        # has the same digit count as the missing number, differs by 1 digit, and lies outside the 4 flanking numbers: single-digit misread (44 -> 41); don't move.
        at = bisect.bisect_left(ordered_spine, index)
        around = [slots[other].number for other in ordered_spine[max(0, at - 2) : at + 2]]
        in_gap = (
            at >= 2
            and len(around) == 4
            and around[0] + 1 == around[1]
            and around[2] + 1 == around[3]
            and around[2] - around[1] == 2
            and around[1] not in multirests
            and not around[0] <= number <= around[3]
            and all(slots[other].number is None for other in range(ordered_spine[at - 1] + 1, ordered_spine[at]) if other != index)
            and len(str(number)) == len(str(around[1] + 1))
            and sum(a != b for a, b in zip(str(number), str(around[1] + 1))) == 1
        )
        too_late = too_late or in_gap
        if number not in taken and slot.number_score >= CONFIDENT and not inside_rest and not too_late:
            blocks.append((float(number), [slot]))
            taken.add(number)
            holder[number] = index
            moved += 1
            continue
        if number in taken and slot.number_score >= _SURE_MERGE and not too_late:
            # Number is already taken and this copy is highly confident: move beside its twin so `_merge` combines them.
            blocks.append((number + 0.5, [slot]))
            if index < holder[number]:
                early.setdefault(number, []).append(blocks[-1][1])
            moved += 1
            continue
        slot.number = None
        slot.number_score = 0.0
        misread += 1
        if blocks:
            blocks[-1][1].append(slot)
        else:
            blocks.append((float("-inf"), [slot]))
    # Place duplicates that originally preceded the spine slot right after it (before its trailing unnumbered slots)
    # so `_merge` retains the spine slot's observations and doesn't displace unnumbered following measures.
    for number, groups in early.items():
        holder_block[number][1:1] = [slot for members in groups for slot in members]
        for members in groups:
            members.clear()
    blocks.sort(key=lambda block: block[0])
    return [slot for _key, members in blocks for slot in members], moved, misread


def _longest_increasing(values: list[tuple[int, float]]) -> list[int]:
    """Return indices of the longest strictly increasing subsequence of measure numbers. Ties favor more highly confident
    slots (> `_SURE_MERGE`), then later occurrences (confidence doesn't imply image quality; background-clipped copies can still read confidently)."""
    best: list[tuple[int, int, int, int, int]] = []  # (length, sure_count, -number, index, prev_index)
    for index, (number, score) in enumerate(values):
        before = max((item for item in best if -item[2] < number), default=(0, 0, 0, -1, -1))
        best.append((before[0] + 1, before[1] + (score > _SURE_MERGE), -number, index, before[3]))
    result: list[int] = []
    current = max(best, default=(0, 0, 0, -1, -1))[3]
    while current != -1:
        result.append(current)
        current = best[current][4]
    return result[::-1]


def gaps(slots: list[Slot]) -> list[list[int]]:
    """Return `[a, b]` pairs where consecutive numbered slots skip numbers (includes multirests; for diagnostics only)."""
    numbers = [slot.number for slot in slots if slot.number is not None]
    return [[a, b] for a, b in zip(numbers, numbers[1:]) if b - a > 1]

"""Cross-frame measure tracking. A measure appearing across many frames occupies a single slot.

Deciding whether two detections are the same measure cannot rely on appearance alone: bass scores
frequently repeat `4 4 4 4` for eight measures in a row, which visual deduplication would collapse
into one. Instead, we estimate global motion between adjacent frames (horizontal scroll, vertical
scroll, or stationary) and match by position. Identical-looking measures at mismatched positions
are treated as distinct measures.

Frame sampling must be dense enough that frame-to-frame displacement is under half a measure, so
when multiple offsets match, the smallest displacement is correct. When a page turn or in-place
section switch breaks motion continuity, we match the start of the new frame against the tail of
the collected sequence to stitch overlapping measures.
"""

from __future__ import annotations

import copy
import hashlib
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from video2score.measures import (
    FrameMeasures,
    Measure,
    labels_agree,
    labels_strain,
    loosely_same,
    same_measure,
)
from video2score.ocr import above_label, read_measure

# Maximum observations kept per slot. During horizontal scrolling, retaining observations at
# diverse screen positions ensures background illustrations differ so pixel voting removes them.
MAX_OBSERVATIONS = 6
# Tail window of collected slots compared on page turns.
_TAIL = 48
# Number of prior frames searched when the immediately preceding frame does not match.
_HISTORY = 8
# Maximum lookback across different screens in fixed-header panel views (handles 1–2 bad frames).
_PANEL_HISTORY = 2
# Maximum forward jump allowed between consecutive readings of a pinned header number ("#29").
_PINNED_STEP = 40
# Frames in a row (about 2.5 s) the highlight must have stayed or advanced at most _STRIDE measures before a single-row band trusts it: moving pictures behind the band tint measures at random.
_FOLLOWED = 8
_STRIDE = 2
# Confidence threshold above which disagreeing measure numbers prove two detections are distinct.
_SURE = 0.75


@dataclass
class Slot:
    id: int
    observations: list[Measure] = field(default_factory=list)
    seen: int = 0
    first_seconds: float = 0.0
    # Recognized measure number and confidence (0–1); populated by order.arrange.
    number: int | None = None
    number_score: float = 0.0
    # True if all observations came from mid-scroll fill-in frames (Tracker.add with glimpse=True).
    glimpsed: bool = False
    # Measure ordinal counted from the pinned header number ("#29", FrameMeasures.pinned), one vote per frame.
    ordinals: Counter = field(default_factory=Counter)
    # Key and time signature read from the pinned header while this was the first full measure beside it (FrameMeasures.pinned_key/pinned_meter), one vote per frame.
    pinned_keys: Counter = field(default_factory=Counter)
    pinned_meters: Counter = field(default_factory=Counter)
    # Stitched measures only (measures.join_screens): ids of the slots right before and after the stitched stretch (None if that frame was never tracked), and whether the pictures alone prove it.
    between: tuple[int | None, int | None] | None = None
    proven: bool = False

    def holds(self, slot_id: int) -> bool:
        """Return True if this slot is, or has merged, the tracked slot `slot_id`."""
        return self.id == slot_id or any(item.slot == slot_id for item in self.observations)

    def absorb(self, other: "Slot") -> None:
        """Merge a duplicate slot into this one. A slot with only motion-blurred glimpse frames never donates images to a steady slot, while a glimpse-only slot adopts the other's steady frames."""
        self.seen += other.seen
        self.pinned_keys += other.pinned_keys
        self.pinned_meters += other.pinned_meters
        if other.glimpsed and not self.glimpsed:
            return
        if self.glimpsed and not other.glimpsed:
            self.observations.clear()
            self.glimpsed = False
        # Observations truncated by the score bounding box (Measure.cut) yield to complete ones.
        incoming = other.observations
        if any(not item.cut for item in self.observations + incoming):
            self.observations[:] = [item for item in self.observations if not item.cut]
            incoming = [item for item in incoming if not item.cut]
        room = MAX_OBSERVATIONS - len(self.observations)
        self.observations.extend(incoming[: max(0, room)])

    @property
    def latest(self) -> Measure:
        return self.observations[-1]

    def observe(self, measure: Measure) -> None:
        if self.seen == 0:
            self.first_seconds = measure.seconds
        self.seen += 1
        kept = self.observations
        if kept and measure.clipped != kept[-1].clipped:
            # Once a partially clipped system becomes fully visible, drop clipped frames; never downgrade a full slot to clipped.
            if measure.clipped:
                return
            kept.clear()
            self.seen, self.first_seconds = 1, measure.seconds
        if len(kept) < 2:
            kept.append(measure)
            return
        # When both position and timestamp are close to existing observations, overwrite the last entry so `latest` stays fresh.
        # Stationary measures (page-turning scores) still benefit from temporally spaced frames as background animation changes.
        moved = min(_apart(measure, item) for item in kept[:-1])
        if moved >= max(12.0, measure.spacing):
            if len(kept) < MAX_OBSERVATIONS:
                kept.append(measure)
                return
            # When full, evict the observation closest to any other to maximize spatial/temporal spread.
            crowded = min(
                range(len(kept) - 1),
                key=lambda index: min(
                    _apart(kept[index], other) for position, other in enumerate(kept) if position != index
                ),
            )
            kept.pop(crowded)
            kept.append(measure)
            return
        kept[-1] = measure


# Time-to-displacement weight: 1 second counts as this many pixels of separation.
_PIXELS_PER_SECOND = 20.0


def _apart(a: Measure, b: Measure) -> float:
    """Combined spatial and scaled temporal distance between two observations."""
    return abs(a.left - b.left) + abs(a.top - b.top) + _PIXELS_PER_SECOND * abs(a.seconds - b.seconds)


@dataclass
class Transition:
    """How two consecutive frames were aligned. `kind` is 'motion', 'tail', or 'new'."""

    seconds: float
    kind: str
    offset: tuple[float, float] = (0.0, 0.0)
    matched: int = 0
    added: int = 0


class Tracker:
    def __init__(self) -> None:
        self.slots: list[Slot] = []
        self.transitions: list[Transition] = []
        # Recent frames with their displacement from the prior frame (recorded only for mid-scroll glimpse frames; None otherwise).
        # Used to look further back when the previous frame fails to match (scene transitions, brief zoom flashes).
        self._history: list[tuple[FrameMeasures, list[Slot], tuple[float, float] | None]] = []
        # Cumulative displacement per history entry (parallel to _history); resets to (new_segment_id, 0, 0) on motion breaks (page turns/cuts).
        self._places: list[tuple[int, float, float]] = []
        # Last accepted pinned measure number; if seen only once so far, also keep the previous value to recover from a single misread.
        self._pinned: int | None = None
        self._pinned_before: int | None = None
        # Timestamps of frames where the playback box sits on an uncollected (half-visible) measure; see unseen_bars.
        self._unseen: list[float] = []
        # Slot ids of the measures left and right of that uncollected measure, per timestamp.
        self._beside: dict[float, tuple[int | None, int | None]] = {}
        # Timestamps of page-view frames with complete staff rows still uncollected; see uncollected_page_rows.
        self._uncollected_rows: list[float] = []
        self._spacings: list[float] = []
        # True once any vertically clipped row (Measure.clipped) has been seen, indicating row-by-row upward scrolling.
        self._stacked = False
        # Slot of the most recently seen currently-playing measure (Measure.playing).
        self._playing: Slot | None = None
        # Consecutive sightings of it staying or advancing (see _FOLLOWED).
        self._followed = 0
        self._next_id = 0
        # Horizontally adjacent slot-id chains per row (left to right), deduplicated. Measure numbers increment by 1 along each chain; used by `order` to infer missing numbers.
        self.rows: set[tuple[int, ...]] = set()
        # Cached OCR readings keyed by exact patch bytes (common on stationary frames); stores (number, score) or None.
        self._readings: dict[bytes, tuple[int, float] | None] = {}

    def add(self, current: FrameMeasures, glimpse: bool = False) -> list[Slot]:
        """Ingest one frame and return the slot assigned to each measure (in reading order).

        glimpse: mid-scroll fill-in frame. Motion-blurred glimpse images are stored only for slots
        lacking steady observations (measures only fully visible mid-scroll); steady slots only
        increment `seen`. Once a steady frame observes a glimpsed slot, it replaces the blurred
        observations so motion blur never crowds out sharp frames or corrupts OCR/notation reading."""
        if not current.measures:
            return []
        if self._zoomed(current):
            self.transitions.append(Transition(current.frame.seconds, "zoom"))
            return []
        measures = current.measures
        # Pinned header numbers only advance monotonically and within _PINNED_STEP; reject outliers.
        # If a regression matches the number before a one-off reading, the previous reading was a misread (e.g., 63 read as 83 blocking 63, 67).
        if current.pinned is not None:
            for base in (self._pinned, self._pinned_before):
                if base is None and self._pinned is None or base is not None and base <= current.pinned <= base + _PINNED_STEP:
                    self._pinned_before = base if current.pinned != base else None
                    self._pinned = current.pinned
                    break
            else:
                current.pinned = None
        if current.uncollected_rows and not glimpse:
            self._uncollected_rows.append(current.frame.seconds)
        for measure in measures:
            reading = self._read(measure)
            if reading is not None:
                measure.number, measure.number_score = reading
        assigned: list[Slot | None] = [None] * len(measures)
        kind = "new"
        offset = (0.0, 0.0)
        # Accumulated displacement across skipped frames when searching earlier history. Only tracks mid-scroll glimpse frames,
        # since continuous-scroll videos can legitimately jump backward on repeats between normal frames.
        travelled: tuple[float, float] | None = (0.0, 0.0)
        place = (len(self.transitions), 0.0, 0.0)
        # Fixed-header horizontal panel views advance the active measure to the left edge and often show only one measure per screen:
        # an identical measure reappearing a few frames later is a new downstream measure. Stop lookback once leaving the current screen.
        latest = {slot.id for slot in self._history[-1][1]} if self._history else set()
        # Furthest playback position (colored box) per continuous motion segment; disabled when pinned numbers are available (more reliable across repeats).
        played: dict[int, float] = {}
        for (previous, _slots, _step), before in zip(self._history, self._places):
            if previous.beat is not None and self._pinned is None:
                played[before[0]] = max(played.get(before[0], -np.inf), previous.beat - before[1])
        self._stacked = self._stacked or any(measure.clipped for measure in measures)
        passed = self._passed(measures, current)
        for back, ((previous, previous_slots, step), before) in enumerate(zip(reversed(self._history), reversed(self._places))):
            if current.panel and back >= _PANEL_HISTORY and latest.isdisjoint(slot.id for slot in previous_slots):
                break
            beat = played[before[0]] + before[1] if before[0] in played else None
            motion = _match_motion(previous, previous_slots, current, travelled, glimpse, beat, passed, _cursors(previous, current), self._stacked)
            if motion is not None:
                offset, assigned = motion
                place = (before[0], before[1] + offset[0], before[2] + offset[1])
                kind = "motion"
                break
            if travelled is not None:
                travelled = None if step is None else (travelled[0] + step[0], travelled[1] + step[1])
        if kind == "new" and self.slots:
            tail = self._match_tail(measures, not current.panel, passed)
            if tail is not None:
                assigned = tail
                kind = "tail"
        if kind == "motion":
            self._match_earlier(measures, assigned, place)
        matched = sum(1 for slot in assigned if slot is not None)
        added = self._place(measures, assigned, place)
        self.transitions.append(
            Transition(current.frame.seconds, kind, offset, matched, added)
        )
        final = [slot for slot in assigned if slot is not None]
        if not glimpse:
            self.rows.update(_touching(measures, final))
        if current.pinned is not None:
            for ordinal, slot in enumerate(final, start=_first_ordinal(current)):
                slot.ordinals[ordinal] += 1
        if not glimpse and current.pinned_key is not None:
            final[0].pinned_keys[current.pinned_key] += 1
        if not glimpse and current.pinned_meter is not None:
            final[0].pinned_meters[current.pinned_meter] += 1
        for measure, slot in zip(measures, final):
            measure.slot = slot.id
            if glimpse and slot.seen and not slot.glimpsed:
                slot.seen += 1
                continue
            if not glimpse and slot.glimpsed:
                slot.observations.clear()
            slot.glimpsed = glimpse
            slot.observe(measure)
            if measure.playing:
                step = 0 if self._playing is None else self.slots.index(slot) - self.slots.index(self._playing)
                self._followed = self._followed + 1 if 0 <= step <= _STRIDE else 0
                self._playing = slot
        if current.beat is not None and not glimpse and not any(measure.left <= current.beat < measure.right for measure in measures):
            self._unseen.append(current.frame.seconds)
            left = [measure.slot for measure in measures if measure.right <= current.beat]
            right = [measure.slot for measure in measures if measure.left > current.beat]
            self._beside[current.frame.seconds] = (left[-1] if left else None, right[0] if right else None)
        self._history.append((current, final, offset if kind == "motion" and glimpse else None))
        self._places.append(place)
        del self._history[:-_HISTORY], self._places[:-_HISTORY]
        return final

    def trial(self, first: int | None = None) -> Tracker:
        """Create a speculative copy for trial frame ingestion without mutating the original.
        Observation and history image arrays are read-only during tracking and are shared via deepcopy memo
        to avoid duplicating hundreds of MB of cached images during finalization.
        `first`: frame index about to be added; drops history entries at or after `first` while keeping existing slots and counts."""
        holders = [measure for slot in self.slots for measure in slot.observations]
        for found, slots, _step in self._history:
            holders += [found, found.frame, *found.measures, *(measure for slot in slots for measure in slot.observations)]
        shared = {id(value): value for item in holders for value in vars(item).values() if isinstance(value, np.ndarray)}
        copied = copy.deepcopy(self, shared)
        while first is not None and copied._history and copied._history[-1][0].frame.index >= first:
            copied._history.pop()
            copied._places.pop()
        return copied

    def _passed(self, measures: list[Measure], shown: FrameMeasures | None = None) -> list[set[int]]:
        """Slot IDs forbidden for each measure: the active measure only moves forward, so it and subsequent measures cannot map back to already-played slots.
        In row-by-row upward-scrolling scores, adjacent identical rows make a page turn look stationary except that the active highlight jumps from row end to row start.
        A single-row band (`shown`: the frame) turning its page inside a run of identical measures looks like a smaller shift in the same way; there the highlight must have proven itself first (_FOLLOWED),
        and it may land on the measure cut off by the left edge, before all complete ones.
        Skipped when the last played measure ends with a thick barline (repeat barline), where jumping back is legitimate."""
        found: list[set[int]] = [set() for _measure in measures]
        now = next((index for index, measure in enumerate(measures) if measure.playing), None)
        if now is None and shown is not None and shown.tinted_start and self._history and not self._history[-1][0].tinted_start:
            now = -1
        trusted = self._stacked or shown is not None and self._followed >= _FOLLOWED
        if trusted and now is not None and self._playing is not None and not _thick_end(self._playing.latest):
            before = {slot.id for slot in self.slots[: self.slots.index(self._playing)]}
            if now >= 0:
                found[now] = before
            found[now + 1 :] = [before | {self._playing.id}] * (len(measures) - now - 1)
        return found

    def _read(self, measure: Measure) -> tuple[int, float] | None:
        """Cached measure-number OCR: reuse previous (number, score) whenever label, above-label, and head-label patches match byte-for-byte."""
        key = hashlib.blake2b(repr(measure.spacing).encode(), digest_size=16)
        for patch in (measure.label, measure.label_valid, above_label(measure)[0], measure.head_label, measure.head_label_valid):
            key.update(b"-" if patch is None else repr((patch.shape, patch.dtype.str)).encode() + patch.tobytes())
        digest = key.digest()
        if digest not in self._readings:
            reading = read_measure(measure)
            self._readings[digest] = None if reading is None else (reading.number, reading.score)
        return self._readings[digest]

    def _zoomed(self, current: FrameMeasures) -> bool:
        """Reject frames whose staff spacing deviates sharply from recent history (zoom animations, picture-in-picture).
        If only a few measures deviate (e.g., evenly spaced background stripes mistaken for a staff row), drop those outliers and track the rest."""
        recent = self._spacings[-60:]
        if len(recent) < 5:
            self._spacings.append(current.spacing)
            return False
        typical = float(np.median(recent))
        kept = [measure for measure in current.measures if abs(measure.spacing - typical) <= 0.12 * typical]
        if not kept:
            self._spacings.append(current.spacing)
            return True
        current.measures = kept
        self._spacings.append(float(np.median([measure.spacing for measure in kept])))
        return False

    def _place(self, measures: list[Measure], assigned: list[Slot | None], place: tuple[int, float, float]) -> int:
        """Allocate new slots for unmatched measures, inserting each after the preceding matched measure in this frame.
        Also skip past known slots that were missed in this frame (e.g., a missing barline merging two measures mid-scroll) if their projected position lies to the left."""
        added = 0
        # Project known slots from earlier frames in the same segment into this frame's (top, left) coordinates.
        known: dict[int, tuple[float, float]] = {}
        for (previous, previous_slots, _step), before in zip(self._history, self._places):
            if before[0] == place[0]:
                for old, slot in zip(previous.measures, previous_slots):
                    known[slot.id] = (old.top + place[2] - before[2], old.left + place[1] - before[1])

        def skip(position: int, measure: Measure) -> int:
            tol = 0.5 * measure.spacing
            while position < len(self.slots) and (at := known.get(self.slots[position].id)) is not None:
                if at[0] > measure.top + tol or (abs(at[0] - measure.top) <= tol and at[1] >= measure.left - tol):
                    break
                position += 1
            return position

        anchor: Slot | None = None
        pending: list[int] = []
        for index, slot in enumerate(assigned):
            if slot is not None:
                if pending:
                    # New measures appearing at the start of the frame (backward scroll) go before the first known slot.
                    position = self.slots.index(slot) if anchor is None else self.slots.index(anchor) + 1
                    for offset, item in enumerate(pending):
                        new = self._new_slot()
                        self.slots.insert(position + offset, new)
                        assigned[item] = new
                        added += 1
                    pending = []
                anchor = assigned[index]
                continue
            pending.append(index)
        if pending:
            position = len(self.slots) if anchor is None else self.slots.index(anchor) + 1
            for item in pending:
                if anchor is not None:
                    position = skip(position, measures[item])
                new = self._new_slot()
                self.slots.insert(position, new)
                assigned[item] = new
                position += 1
                added += 1
        return added

    def _match_earlier(self, measures: list[Measure], assigned: list[Slot | None], place: tuple[int, float, float]) -> None:
        """Recover measures that failed to match the previous frame despite a valid global motion match—for example,
        when the playback cursor split or occluded a measure in the previous frame, or motion blur hid a barline.
        Search earlier frames in the same motion segment using cumulative displacement for a visually similar slot at the same position."""
        taken = {id(slot) for slot in assigned if slot is not None}
        for index, measure in enumerate(measures):
            if assigned[index] is not None:
                continue
            tol = max(6.0, 0.4 * measure.spacing)
            for (previous, previous_slots, _step), before in zip(reversed(self._history), reversed(self._places)):
                if before[0] != place[0]:
                    continue
                dx, dy = place[1] - before[1], place[2] - before[2]
                found = next(
                    (
                        slot
                        for old, slot in zip(previous.measures, previous_slots)
                        if id(slot) not in taken
                        and abs(old.left + dx - measure.left) <= tol
                        and abs(old.right + dx - measure.right) <= tol
                        and abs(old.top + dy - measure.top) <= tol
                        and loosely_same(old, measure)
                        and not numbers_conflict(old, measure)
                        and not slot_conflict(slot, measure)
                    ),
                    None,
                )
                if found is not None:
                    assigned[index] = found
                    taken.add(id(found))
                    break

    def _new_slot(self) -> Slot:
        slot = Slot(self._next_id)
        self._next_id += 1
        return slot

    @staticmethod
    def _other_numbers(slots: list[Slot], measures: list[Measure]) -> bool:
        """Return True if all moderately confident numbered pairs disagree (and none agree):
        with only 2–3 measures per screen, a passage dozens of bars earlier can look identical to a new screen,
        and consistent disagreement distinguishes them even when individual pairs fall short of `numbers_conflict`."""
        pairs = [
            _same_number(slot.latest.number, measure.number)
            for slot, measure in zip(slots, measures)
            if slot.latest.number is not None and measure.number is not None and min(slot.latest.number_score, measure.number_score) >= _READ
        ]
        return bool(pairs) and not any(pairs)

    def _match_tail(self, measures: list[Measure], single: bool = True, passed: list[set[int]] | None = None) -> list[Slot | None] | None:
        """After a page turn, align the start of the current frame to the tail of existing slots if they overlap.

        Requires at least 2 consecutive matching measures (a single match is usually a new page starting with a similar bar),
        unless `single` is True and the entire frame has only 1 measure. `passed`: forbidden slot IDs per measure (see `_passed`).
        """
        tail = self.slots[-_TAIL:]
        shown = self._history[-1][1] if self._history else []
        run_old = {shown[index].id: number for index, number in _number_run([slot.latest for slot in shown]).items()}
        run_new = _number_run(measures)
        best: tuple[int, int] | None = None
        for start in range(len(tail)):
            span = min(len(measures), len(tail) - start)
            if span < 2 or passed and any(tail[start + k].id in passed[k] for k in range(span)):
                continue
            if all(
                same_measure(tail[start + k].latest, measures[k])
                and labels_agree(tail[start + k].latest, measures[k])
                and not numbers_conflict(tail[start + k].latest, measures[k])
                and not slot_conflict(tail[start + k], measures[k])
                and (tail[start + k].id not in run_old or k not in run_new or _same_number(run_old[tail[start + k].id], run_new[k]))
                for k in range(span)
            ) and not self._other_numbers(tail[start : start + span], measures) and not all(labels_strain(tail[start + k].latest, measures[k]) for k in range(span)):
                if best is None or span > best[1]:
                    best = (start, span)
        if best is None and single and len(measures) == 1:
            # Single-measure frame (intro, after fade-in/out): match a tail slot at the same position and appearance.
            only = measures[0]
            tol = max(6.0, 0.4 * only.spacing)
            for start in range(len(tail) - 1, -1, -1):
                seen = tail[start].latest
                if (
                    abs(seen.left - only.left) <= tol
                    and abs(seen.right - only.right) <= tol
                    and abs(seen.top - only.top) <= tol
                    and same_measure(seen, only)
                    and labels_agree(seen, only)
                    and not numbers_conflict(seen, only)
                    and not slot_conflict(tail[start], only)
                ):
                    best = (start, 1)
                    break
        if best is None:
            return None
        start, span = best
        assigned: list[Slot | None] = [None] * len(measures)
        for k in range(span):
            assigned[k] = tail[start + k]
        return assigned


def _touching(measures: list[Measure], slots: list[Slot]) -> list[tuple[int, ...]]:
    """Group consecutive measures in the same row whose right/left barlines coincide into slot-ID chains."""
    runs: list[list[int]] = []
    before: Measure | None = None
    for measure, slot in zip(measures, slots):
        if before is not None and (before.row, before.right) == (measure.row, measure.left):
            runs[-1].append(slot.id)
        else:
            runs.append([slot.id])
        before = measure
    return [tuple(run) for run in runs if len(run) > 1]


def _first_ordinal(current: FrameMeasures) -> int:
    """Ordinal of the first complete measure from the pinned header number:
    the pinned number belongs to the partially visible leftmost measure, so the first full measure is pinned + 1 (unless `pinned_whole` is True)."""
    return current.pinned + (not getattr(current, "pinned_whole", False))


def _match_motion(
    previous: FrameMeasures,
    previous_slots: list[Slot],
    current: FrameMeasures,
    travelled: tuple[float, float] | None = (0.0, 0.0),
    glimpse: bool = False,
    beat: float | None = None,
    passed: list[set[int]] | None = None,
    cursor: tuple[float, float] | None = None,
    stacked: bool = True,
) -> tuple[tuple[float, float], list[Slot | None]] | None:
    """Estimate global displacement between two frames and map current measures to previous slots. Returns None if no alignment holds.

    travelled: cumulative displacement across skipped frames between `previous` and `current` (None if unknown).
    glimpse: True for motion-blurred mid-scroll fill-in frames.
    beat: furthest playback x-coordinate reached up to `previous` (in `previous` coordinates), or None.
    passed: forbidden slot IDs per measure (see Tracker._passed).
    cursor: playback cursor x-coordinates in (previous, current); see _cursors.
    stacked: rows scroll upward one by one, so `passed` also rules out standing still; in a single-row band that is an ordinary jump back within the screen."""
    old = previous.measures
    new = current.measures
    spacing = current.spacing
    tol_x = max(6.0, 0.4 * spacing)
    tol_y = max(4.0, 0.5 * spacing)
    candidates: list[tuple[float, float]] = []
    # Precompute pairwise visual similarity once (caching each measure's dilated thumbnail).
    cache: dict = {}
    alike = [[same_measure(a, b, cache) for b in new] for a in old]
    for i, a in enumerate(old):
        for j, b in enumerate(new):
            if alike[i][j]:
                candidates.append((float(b.left - a.left), b.top - a.top))
    if not candidates:
        return None
    # If both leftmost measure numbers are confident and differ by `jump`, the new leftmost measure should align with bar index `jump` of the previous screen.
    jump = new[0].number - old[0].number if numbers_conflict(old[0], new[0]) else 0
    run_old, run_new = _number_run(old), _number_run(new)
    # Rows whose number goes on counting exactly where the previous screen ended are new, however much they look like the row they would be laid over
    # (with numbers at system starts only, a page turn leaves no second number to outvote the looks). A number on both screens means a scroll instead.
    read_old, read_new = ([(i, m) for i, m in enumerate(cells) if m.number is not None and m.number_score >= _READ] for cells in (old, new))
    onward = [
        b.top - a.top for i, a in read_old for j, b in read_new if b.number == a.number + len(old) - i + j
    ] if not {m.number for _i, m in read_old} & {m.number for _i, m in read_new} else []
    # Deduplicate near-identical candidate offsets.
    offsets: list[tuple[float, float]] = []
    for candidate in sorted(candidates, key=lambda item: abs(item[0]) + abs(item[1])):
        if all(abs(candidate[0] - o[0]) > tol_x or abs(candidate[1] - o[1]) > tol_y for o in offsets):
            offsets.append(candidate)
    # Page-scroll motion is monotonic: when matching against an earlier frame, total displacement must cover at least half of `travelled`
    # so repeated identical measures (e.g., slap riffs) do not falsely align at a tiny shift and collapse new bars.
    # Mid-scroll blur often misreads numbers (e.g., 125 as 121 at 0.64), so require _SURE confidence before rejecting an offset by number.
    read = _SURE if glimpse else _READ
    ahead = travelled if travelled is not None and abs(travelled[0]) + abs(travelled[1]) > tol_x + tol_y else None
    best: tuple[tuple[bool, int, int, int, float], tuple[float, float]] | None = None
    for dx, dy in offsets:
        if ahead is not None and dx * ahead[0] + dy * ahead[1] < 0.5 * (ahead[0] ** 2 + ahead[1] ** 2):
            continue
        # When flipping a screen moves an identical-looking next measure to the left edge, appearance cannot tell how many bars shifted;
        # a wrong offset makes the playback position move backward.
        # shortcut: does not handle in-screen backward repeats; check repeat barlines if an unnumbered panel video with repeats is encountered.
        if beat is not None and current.beat is not None and current.beat < beat + dx - 2.0 * spacing:
            continue
        if abs(dy) > tol_y and any(abs(dy - step) <= tol_y for step in onward):
            continue
        still = abs(dx) <= tol_x and abs(dy) <= tol_y
        support = 0
        conflicts = 0
        expected = 0
        # Counts of agreeing vs. disagreeing pairs among all pairs where both sides have a measure-number reading.
        agree = disagree = 0
        # `proven`: at least one pair agrees on a multi-digit number confidently; `blurred`: label-image mismatches where a number failed to read.
        proven = False
        blurred = 0
        # Pairs matching in position and appearance whose confident measure numbers conflict (`numbers_conflict`); excluded from `support`.
        refuted = 0
        # Ordinal discrepancy from pinned header numbers ("#29") on the leftmost matched pair (leftmost only, since a missed barline shifts later bars by 1).
        slip = 0
        # True if any pair contradicts the consecutive number runs (`_number_run`) of the two screens.
        misnumbered = False
        # True if the currently playing measure (or any after it) maps back onto an already-played slot.
        rewound = False
        used: set[int] = set()
        for j, b in enumerate(new):
            left = b.left - dx
            top = b.top - dy
            # Measures right against the frame edge may have been missed in `previous`; still match if present, just don't require them in `expected`.
            expected += _was_visible(previous, left, left + b.width, top, tol_y)
            for position, a in enumerate(old):
                if position in used:
                    continue
                if abs(a.left - left) <= tol_x and abs(a.top - top) <= tol_y and alike[position][j] and numbers_conflict(a, b):
                    refuted += 1
                    continue
                if (
                    abs(a.left - left) <= tol_x
                    and abs(a.top - top) <= tol_y
                    and alike[position][j]
                    # Skip slot-history number rejection on stationary frames: a stationary cursor over a label can misread 180 as 130 at 0.74.
                    and (still or not slot_conflict(previous_slots[position], b))
                ):
                    used.add(position)
                    support += 1
                    rewound = rewound or passed is not None and previous_slots[position].id in passed[j]
                    if position in run_old and j in run_new and not _same_number(run_old[position], run_new[j]):
                        misnumbered = True
                    if support == 1 and current.pinned is not None and previous_slots[position].ordinals:
                        slip = abs(previous_slots[position].ordinals.most_common(1)[0][0] - (_first_ordinal(current) + j))
                    if _numbers_differ(a, b) or (not labels_agree(a, b) and not _numbers_same(a, b)):
                        conflicts += 1
                        blurred += a.number is None or b.number is None
                    proven = proven or (a.number == b.number and (a.number or 0) >= 10 and min(a.number_score, b.number_score) >= 0.7)
                    if a.number is not None and b.number is not None and min(a.number_score, b.number_score) >= read:
                        same = _same_number(a.number, b.number)
                        agree += same
                        disagree += not same
                    break
        if support == 0 or support < 0.6 * expected or misnumbered:
            continue
        # When a non-stationary offset relies on a single similar measure, verify with the playback cursor: if the cursor jumps backward under this offset, it is a different bar.
        if support == 1 and not still and cursor is not None and cursor[1] < cursor[0] + dx - 2.0 * spacing:
            continue
        # Two-bar loops or long runs of empty measures cannot be disambiguated by appearance alone.
        # Tiny numbers get misread alike now and then (140 and 144 both as 111), so in a single-row band one agreeing pair does not outweigh the highlight.
        if slip >= 2 or rewound and (not agree if stacked else not still and agree < 2):
            continue
        # Reject backward offsets supported by only one matching measure (common false match on alternating A B A B repeats during page turns).
        forward = dx <= tol_x and dy <= tol_y
        if not forward and support < 2:
            continue
        # Motion blur or faint labels over colored backgrounds often fail pixel-level label checks; forgive unreadable-label conflicts when another pair already proved the offset.
        if proven and not disagree and not refuted:
            conflicts -= blurred
        # Notes match but most measure numbers disagree: this is a new identical passage, not the same bars.
        # For non-stationary offsets, also reject an exact 50/50 tie (e.g., page turn onto repeated pairs 100–101 vs. 102–103 where only one number read cleanly).
        if conflicts * 2 > support or (conflicts and conflicts * 2 == support and not still):
            continue
        # On tiny staves (7–8 px spacing), OCR confidence is low so no single pair triggers `numbers_conflict`, yet genuine matches should mostly agree.
        # If >= 2 pairs disagree and outnumber agreeing pairs, it is a new identical passage (preventing page-view page turns from collapsing a full page as a 1-row scroll).
        # Stationary frames require stronger proof (>= 3 disagreements and 0 agreements) since OCR flickers on stationary frames and a cursor only corrupts 1–2 labels.
        if disagree >= 2 and disagree > agree and (not still or (disagree >= 3 and agree == 0)):
            continue
        # On small labels where most bars fail OCR (e.g., an entire 4-bar row replaced by an identical repeat at the same barlines), even one confident conflict with zero agreements indicates a new row.
        if still and refuted and agree == 0:
            continue
        # When only the first bar of each row is numbered and remaining bars look identical (e.g., whole rests in bars 41–44 vs. 45–48), reject offsets that advance fewer bars than `jump`.
        if jump >= 2 and agree == 0 and _lands_short(old, new[0], dx, dy, jump, tol_x, tol_y):
            continue
        # Scores scroll left and up; backward offsets are a last resort.
        # Prefer more matches, fewer number conflicts (separates identical adjacent bars), and smaller displacement (dense sampling keeps true motion under half a bar).
        rank = (forward, -slip, support - conflicts, -conflicts, -(abs(dx) + abs(dy)))
        if best is None or rank > best[0]:
            best = (rank, (dx, dy))
    if best is None:
        return None
    dx, dy = best[1]
    still = abs(dx) <= tol_x and abs(dy) <= tol_y
    # Once displacement is fixed, relax visual matching for measures landing at the same position:
    # background animation, bouncing notes, or a few pixels of barline jitter slightly alter appearance.
    assigned: list[Slot | None] = [None] * len(new)
    used = set()
    for index, b in enumerate(new):
        left = b.left - dx
        right = b.right - dx
        top = b.top - dy
        for position, a in enumerate(old):
            if position in used:
                continue
            if abs(a.top - top) > tol_y:
                continue
            # Barlines occasionally jitter by a few pixels; require high horizontal IoU.
            overlap = min(a.right, right) - max(a.left, left)
            union = max(a.right, right) - min(a.left, left)
            if union <= 0 or overlap / union < 0.85:
                continue
            if loosely_same(a, b, cache) and not numbers_conflict(a, b) and (still or not slot_conflict(previous_slots[position], b)):
                assigned[index] = previous_slots[position]
                used.add(position)
                break
    return (dx, dy), assigned


def _cursors(previous: FrameMeasures, current: FrameMeasures) -> tuple[float, float] | None:
    """Playback cursor x-coordinates in (previous, current): thin tinted lines that moved between the two frames (excluding stationary colored header lines), requiring exactly one per frame."""
    moved = [
        [x for x in frame.tinted_lines if all(abs(x - y) > 2.0 for y in other.tinted_lines)]
        for frame, other in ((previous, current), (current, previous))
    ]
    return (moved[0][0], moved[1][0]) if len(moved[0]) == len(moved[1]) == 1 else None


def _thick_end(measure: Measure) -> bool:
    """Return True if the right barline includes a thick bar (repeat/final barline): full-height ink >= 0.45 Sp wide within 1 Sp of the right barline (double thin barlines are narrower)."""
    x, spacing = measure.right - measure.origin[0], measure.spacing
    top = measure.top - measure.origin[1]
    staff = measure.darkness[int(top) : int(top + 3 * spacing), int(x - spacing) : int(x + 0.5 * spacing)] >= 128
    return int((staff.mean(axis=0) >= 0.9).sum()) >= max(4, 0.45 * spacing)


def _number_run(measures: list[Measure]) -> dict[int, int]:
    """Detect a strictly consecutive (+1 per measure) run of measure numbers across a screen (>= 2 readings, zero exceptions) and return index -> number spanning first to last reading.
    Consecutive agreement resolves identical passages even when single-bar OCR scores are borderline (e.g., 122–125 vs. 126–129). Any misread, multirest, or barline error breaks the run cleanly.
    Truncated digits (e.g., 118 read as 18, 147 as 14 due to occlusion) are reconciled against the largest reading."""
    read = [(index, item.number) for index, item in enumerate(measures) if item.number is not None]
    if not read:
        return {}
    at, longest = max(read, key=lambda item: item[1])
    first = longest - at
    ends = [str(first + index).endswith(str(number)) for index, number in read]
    if sum(ends) < 2 or not all(end or str(first + index).startswith(str(number)) for end, (index, number) in zip(ends, read)):
        return {}
    return {index: first + index for index in range(read[0][0], read[-1][0] + 1)}


def _lands_short(old: list[Measure], first: Measure, dx: float, dy: float, jump: int, tol_x: float, tol_y: float) -> bool:
    """Return True if the offset advances fewer bars in the same row than `jump - 1` (allowing +-1 for barline detection jitter).
    Abstains if any passed measure is a multirest (whose numbers jump naturally) or if the entire row was scrolled past."""
    from video2score.order import is_multirest

    if max(abs(dy), abs(old[0].top - first.top)) > tol_y:
        return False
    row = [item for item in old if item.row == old[0].row]
    passed = [item for item in row if item.left + dx < first.left - tol_x]
    return len(passed) < len(row) and len(passed) <= jump - 2 and not any(is_multirest(item) for item in passed)


def numbers_conflict(left: Measure, right: Measure) -> bool:
    """Return True if both measures have confident, disagreeing measure numbers (certainly distinct measures)."""
    if left.number is None or right.number is None or _same_number(left.number, right.number):
        return False
    return min(left.number_score, right.number_score) >= _SURE


def slot_conflict(slot: Slot, measure: Measure) -> bool:
    """Return True if the slot's highest-confidence measure number conflicts with `measure`.
    Checking only `latest` is insufficient when a post-turn frame fails OCR, letting similar chord bars merge into a clearly numbered earlier slot.
    Uses the 0.7 threshold of `_numbers_differ` since some videos top out just above 0.7.
    Ignores digit-length mismatches: barlines or cursors clipping a digit often misread 118 as 11 at ~0.8 confidence."""
    read = [item for item in slot.observations if item.number is not None]
    if not read or measure.number is None:
        return False
    best = max(read, key=lambda item: item.number_score)
    return len(str(best.number)) == len(str(measure.number)) and _numbers_differ(best, measure)


def _numbers_differ(left: Measure, right: Measure) -> bool:
    """Return True if both measures have reasonably confident (below `_SURE`) yet different numbers: counts as one conflict.
    Separates identical repeated bars that land at the same screen coordinates after a page turn.
    Threshold 0.7: at 0.6, noisy OCR on identical adjacent bars causes false conflicts and drops measures."""
    if left.number is None or right.number is None or _same_number(left.number, right.number):
        return False
    return min(left.number_score, right.number_score) >= 0.7


def _same_number(left: int, right: int) -> bool:
    """Return True if numbers are equal or one has truncated leading digits (e.g., 165 read as 65 when a barline or cursor occludes the first digit mid-scroll)."""
    return str(left).endswith(str(right)) or str(right).endswith(str(left))


# Minimum OCR confidence to treat a pair's measure numbers as readable when comparing agreement.
_READ = 0.6


def _numbers_same(left: Measure, right: Measure) -> bool:
    """Return True if both numbers read at >= 0.6 and match: overrides pixel-level label mismatches caused by shifting background illustrations.
    Lower threshold than `_numbers_differ` because two frames rarely misread the exact same wrong number."""
    if left.number is None or left.number != right.number:
        return False
    return min(left.number_score, right.number_score) >= 0.6


def _was_visible(previous: FrameMeasures, left: float, right: float, top: float, tol_y: float) -> bool:
    """Return True if projecting the measure backward by the candidate offset places it fully visible in `previous`.

    Leaves a 1 Sp margin from frame edges because barlines flush with the edge are not reliably detected.
    """
    x0, _y0, x1, _y1 = previous.box
    margin = previous.spacing
    if left < x0 + margin or right > x1 - margin:
        return False
    return any(abs(row - top) <= tol_y for row in previous.rows)


def unseen_bars(tracker: Tracker, slots: Iterable[Slot] = ()) -> list[float]:
    """Timestamps (seconds) where the active playback bar was never fully visible (e.g., a measure wider than the screen whose halves never appear together).
    Requires >= 3 consecutive frames to ignore brief 1–2 frame page flips. Skips measures stitched back together among the final `slots`."""
    stitched = [slot.between for slot in slots if slot.between is not None]
    before, after = ({pair[side] for pair in stitched} - {None} for side in (0, 1))
    runs: list[list[float]] = []
    for seconds in tracker._unseen:
        left, right = tracker._beside.get(seconds, (None, None))
        if left in before or right in after:
            continue
        if runs and seconds - runs[-1][-1] <= 0.7:
            runs[-1].append(seconds)
        else:
            runs.append([seconds])
    return [round(run[0], 1) for run in runs if len(run) >= 3]


def uncollected_page_rows(tracker: Tracker) -> list[float]:
    """Timestamps (seconds) where a page-view frame had complete staff rows uncollected for >= 2 consecutive frames; used only for song-level alerts."""
    runs: list[list[float]] = []
    for seconds in tracker._uncollected_rows:
        if runs and seconds - runs[-1][-1] <= 0.7:
            runs[-1].append(seconds)
        else:
            runs.append([seconds])
    return [round(run[0], 1) for run in runs if len(run) >= 2]


def ordered_slots(tracker: Tracker, min_seen: int = 3) -> list[Slot]:
    """Return the final ordered measure slots.

    Drops transient 1–2 frame page-turn/transition ghosts, zoom-animation frames whose spacing deviates
    from the song median, and vertically clipped rows (`Measure.clipped`) that either appear unclipped
    in another slot or are never played.
    """
    kept = [slot for slot in tracker.slots if slot.seen >= min_seen and not slot.latest.clipped]
    if not kept:
        return kept
    typical = float(np.median([slot.latest.spacing for slot in kept]))
    # Duplicate slots created during tracking are merged by measure number in order.arrange.
    return [slot for slot in kept if abs(slot.latest.spacing - typical) <= 0.12 * typical]


def fragments(tracker: Tracker, min_seen: int = 3) -> list[Slot]:
    """Return short-lived slots (fewer than `min_seen` frames) excluded by `ordered_slots` whose spacing matches the song median; reserved for `order.rescue`."""
    kept = [slot for slot in tracker.slots if slot.seen >= min_seen and not slot.latest.clipped]
    if not kept:
        return []
    typical = float(np.median([slot.latest.spacing for slot in kept]))
    return [
        slot
        for slot in tracker.slots
        if slot.seen < min_seen and not slot.latest.clipped and abs(slot.latest.spacing - typical) <= 0.12 * typical
    ]


def summary(tracker: Tracker) -> dict[str, int]:
    kinds: dict[str, int] = {}
    for transition in tracker.transitions:
        kinds[transition.kind] = kinds.get(transition.kind, 0) + 1
    return kinds

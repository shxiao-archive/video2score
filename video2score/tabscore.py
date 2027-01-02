"""Combine standard-notation rhythm and TAB frets from the measure library into MusicXML with string and fret markings.

Guitar Pro 8 and MuseScore can import the resulting MusicXML and export .gp and MIDI files.
"""

from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import Callable, Sequence
from xml.sax.saxutils import escape

import cv2
import numpy as np

from video2score.images import read_gray
from video2score.header import _clef_end, key_signature
from video2score.inkcheck import tab_digit_ink
from video2score.measures import ABOVE_OVERLAP
from video2score.rhythm import (
    BASE, Event, _without_staff_lines, dashed_stem_event, fermatas, has_accidental, link_added, read_staff_rhythm, staff5, stem_event, whole_event,
)
from video2score.staff import strum_arrow
from video2score.tab import (
    Bank,
    FretNote,
    Onset,
    adapted_tab_bank,
    bass_attacks,
    legato_letters,
    drop_ghost_slides,
    ending_bracket,
    fill_frets,
    mark_arcs,
    onsets,
    read_frets,
    repeat_signs,
    staccato_dots,
    staff_attacks,
    tab_staff,
    vibratos,
    vote_frets,
)
from video2score.tab_marks import hooked_bends, lift_bends, loose_exits, palm_spans
from video2score.tabrhythm import Meter, multirest_digits, read_multirest, read_tab_rhythm, rest_digits_cut, time_signature
from video2score.tidy import geometry, has_multirest, simile_mark

# Re-export symbols moved to submodules so existing import paths keep working.
from video2score.tabscore_model import (  # noqa: F401
    _ALTERS, _REST_PIECES, _STEPS, BASS_6, DIVISIONS, TUNINGS, Marks, ScoreMeasure, ScoreNote,
    _kind, _measure_keys, _rest_notes, _time, standard_tuning,
)
from video2score.tabscore_tuning import (  # noqa: F401
    _KEY_REFERENCE, _LETTERS, _SHARP_ORDER, _TUNE_SAMPLES, _check_key_changes, _fret_from_head,
    _HEAD_GAP, _check_heads, _settle_dead_frets, _settle_split_votes, _written_from_head, tuning_from_heads,
)
from video2score.tabscore_meter import (  # noqa: F401
    _METERS, _base, _choose, _contradicted, _copy_similes, _drop_held_tail, _expand_multirests, _fit_meter,
    _learn_rest_digits, _meter_outvoted, _next_numbered, _number_near, _repairable, _settle_meters,
    _with_base,
)
from video2score.tabscore_link import (  # noqa: F401
    _clear_tied, _from_reserve, _link_across_bars, _link_arcs, _link_bends, _link_filled, _link_slides, _link_ties, _link_vibrato, _merge_slurs,
    _PAIRS, _STEP, _pair, _repair_pairs, _score_note, _slide_owners, _tie_arcs, _x_frets,
)
from video2score.tabscore_xml import (  # noqa: F401
    _LEVELS, _articulations_xml, _attributes, _beams, _mark_xml, _note_xml, _ornaments_xml, _spell,
    _stems, _technical_xml, write_musicxml, written_numbers,
)


@dataclass(frozen=True)
class _LoadedMeasure:
    """Loaded per-measure bundle from the measure library, replacing the former unnamed 5-tuple."""

    record: dict
    images: list[np.ndarray]
    tab: object
    staff: object
    clean: np.ndarray | None
    # The record as printed when TAB stands above the standard staff in the video; everything above was then rearranged by `_staff_first`.
    printed: dict | None = None

    @property
    def upper(self):
        """The staff printed on top: tempo, endings, and repeat counts stand above it."""
        return self.tab if self.printed is not None or self.staff is None else self.staff

    @property
    def head(self) -> int:
        """First image row that belongs to `upper`: what is above it was moved there by `_staff_first`."""
        return 0 if self.printed is None else int(round(self.tab.top - float(self.printed["staff_top"])))


@dataclass
class MeasureFacts:
    """Per-measure structural facts extracted during Phase 1 (image reading) for Phase 2 (assemble_score)."""

    multirest_digits: list[np.ndarray] = field(default_factory=list)
    multirest_cut: bool = False
    has_multirest: bool = False
    simile: int = 0
    has_tab_ink: bool = False
    # Sticky system header fixed on the left edge of the screen occludes the start of this measure.
    covered: bool = False


def _clean_measure_view(image: np.ndarray, record: dict, left: int | None = None, right: int | None = None):
    """Construct a CleanMeasure view from a measures.json record (centralized adapter)."""
    from video2score.clean import CleanMeasure

    return CleanMeasure(
        image=image,
        spacing=float(record["spacing"]),
        staff_top=float(record["staff_top"]),
        lines=tuple(record["lines"]),
        layout=tuple(tuple(item) for item in record["layout"]),
        kind=record["kind"],
        left_bar=int(record["bars"][0]) if left is None else left,
        right_bar=int(record["bars"][-1]) if right is None else right,
    )


# Blank gap (in staff spaces) between the two halves put together by `_staff_first`: with the margin kept below a staff it exceeds every search below the staff.
_HALVES_APART = 2.0


def _tab_above(record: dict) -> bool:
    staff, tab = staff5(record), tab_staff(record)
    return staff is not None and tab is not None and tab.top < staff.top


def _staff_first(record: dict, images: Sequence[np.ndarray]) -> tuple[dict, list[np.ndarray]]:
    """Rearrange a measure whose TAB is printed above the standard staff into the usual order (staff, then TAB), so that everything known about
    what stands above and below each staff applies unchanged. Both halves keep the whole gap between the staves, but only their own ink in it:
    rhythm stems hanging below TAB would otherwise be read as stems, flags, and tuplets of the notes underneath."""
    staff, tab = staff5(record), tab_staff(record)
    edge = max(2, int(round(0.12 * staff.spacing)))  # Half a staff line with its soft rim
    first, last = int(round(tab.bottom)) + edge, int(round(staff.top)) - edge
    blank = int(round(_HALVES_APART * staff.spacing))
    swapped = []
    for image in images:
        upper, lower = image[:last].copy(), image[first:].copy()
        count, labels, stats, _centroids = cv2.connectedComponentsWithStats((image[first:last] < 200).astype(np.uint8), connectivity=8)
        for index in range(1, count):
            top, bottom = int(stats[index, cv2.CC_STAT_TOP]), last - first - int(stats[index, cv2.CC_STAT_TOP] + stats[index, cv2.CC_STAT_HEIGHT])
            # Rhythm stems start right below the TAB and may end just as close to the staff; a cursor or system line touching both stays in both.
            if top > 0 or bottom > 0:
                hangs = bottom > 0 and (top <= tab.spacing or top < bottom)
                (lower if hangs else upper[first:])[: last - first][labels == index] = 255
        swapped.append(np.vstack([lower, np.full((blank, image.shape[1]), 255, np.uint8), upper]))
    down = image.shape[0] - first + blank
    layout = [[len(staff.lines), 0.0, "staff"], [len(tab.lines), round((tab.top + down - staff.top + first) / staff.spacing, 1), "tab"]]
    lines = [y - staff.top for y in staff.lines] + [y + down - staff.top + first for y in tab.lines]
    return {**record, "staff_top": staff.top - first, "lines": lines, "layout": layout}, swapped


def job_bass(job_dir: Path) -> bool | None:
    """Return the instrument recorded in the job manifest (from `run --instrument` or the UI). Returns None for legacy jobs."""
    path = job_dir / "manifest.json"
    if not path.is_file():
        return None
    instrument = json.loads(path.read_text(encoding="utf-8")).get("instrument")
    return {"bass": True, "guitar": False}.get(instrument)


def score_marks(job_dir: Path) -> Marks:
    """Read opening score markings: tuning letters (measures/prefix.png), opening key signature, and tempo and capo above the first measure.

    When clef and key signature are printed in a separate segment before a forward repeat barline, that segment is folded
    into prefix.png (measures._header_only) and the key is read from there. If the clef is cropped off-screen leaving only
    accidentals in prefix.png, require at least two accidentals (without a clef as witness, a single one could be an instrument-label stroke).
    """
    from video2score.header import _header_end, key_fifths
    from video2score.marks import read_capo, read_tempo, read_tuning

    library = json.loads((job_dir / "measures.json").read_text(encoding="utf-8"))
    if not library:
        return Marks()
    first = library[0]
    marks = Marks(bass=job_bass(job_dir))
    tab = tab_staff(first)
    staff = staff5(first)
    prefix_path = job_dir / "measures" / "prefix.png"
    prefix = read_gray(prefix_path) if prefix_path.is_file() else None

    start = _staff_start(prefix, list(staff.lines), float(first["spacing"])) if prefix is not None and staff is not None else None
    head = _clean_measure_view(prefix, first, start, prefix.shape[1]) if start is not None else None
    if head is not None and _header_end(head) is None:
        head = None  # No clef in prefix image: contains only instrument label and tuning letters
    if tab is not None and prefix is not None:
        standard = standard_tuning(len(tab.lines), marks.bass)
        if standard is not None:
            # Tuning letters sit to the left of the clef.
            marks.tuning = read_tuning(prefix[:, : head.left_bar] if head is not None else prefix, list(tab.lines), standard)
    heads = []
    for record in library[:3]:
        image = read_gray(job_dir / record["image"])
        if image is not None:
            heads.append(_clean_measure_view(image, record, int(record["bars"][0]), int(record["bars"][1])))
    found = key_signature(prefix, list(staff.lines), staff.spacing, start, prefix.shape[1], marks.bass is not False) if start is not None else None
    if head is None and found is not None and abs(found[0]) < 2:
        found = None
    if found is not None:
        marks.key = found[0]
    elif heads:
        marks.key = key_fifths(heads)
        marks.key_guessed = marks.key is not None
    # The thin bars of "=" are sometimes voted away in the cleaned image: read raw frames too and take the mode.
    top = float(first["staff_top"]) + float(min(first["lines"]))
    # Marks above a TAB on top are printed to its scale, not to that of the standard staff underneath.
    unit = tab.spacing if _tab_above(first) else float(first["spacing"])
    paths = [first["image"], first.get("raw"), *(first.get("raws") or [])]
    images = [read_gray(job_dir / path) for path in paths if path]
    spacing = float(first["spacing"])
    tempos = [found for image in images if image is not None and (found := read_tempo(image, top, unit, tuple(first["bars"][:2]))) is not None]
    above_path = job_dir / "measures" / "tempo.png"
    texts = [image[: max(0, int(top))] for image in images if image is not None] + ([read_gray(above_path)] if above_path.is_file() else [])
    capos = Counter(found for text in texts if text is not None and text.size and (found := read_capo(text)) is not None)
    if capos:
        marks.capo = capos.most_common(1)[0][0]
        marks.tuning = marks.tuning and tuple(pitch + marks.capo for pitch in marks.tuning)
    if not tempos and above_path.is_file():
        # Tempo printed high above the staff and clipped by the measure crop: read the dedicated strip spanning the top edge (absent in legacy jobs), whose bottom overlaps the measure crop by ABOVE_OVERLAP Sp.
        above = read_gray(above_path)
        extra = above.shape[0] - round(ABOVE_OVERLAP * spacing) if above is not None else 0
        found = read_tempo(above, top + extra, unit, tuple(first["bars"][:2]), reach=above.shape[0] / unit + 6.0) if above is not None else None
        tempos = [found] if found is not None else []
    if not tempos and len(library) > 1:
        # Wide markings like "Moderate ♩ = 181" spill past bar 1 into bar 2: stitch the two cells at the barline and retry.
        second = library[1]
        right = [read_gray(job_dir / path) for path in (second["image"], second.get("raw"), *(second.get("raws") or [])) if path]
        shift = round(float(second["staff_top"]) + float(min(second["lines"])) - top)
        for image, other in zip(images, right):
            if image is None or other is None or shift:
                continue
            height = min(image.shape[0], other.shape[0])
            joined = np.hstack([image[:height, : int(first["bars"][1])], other[:height, int(second["bars"][0]) :]])
            found = read_tempo(joined, top, unit, (int(first["bars"][0]), joined.shape[1]))
            tempos += [found] if found is not None else []
    marks.tempo = Counter(tempos).most_common(1)[0][0] if tempos else None
    return marks


def _prefix_meter(job_dir: Path, record: dict) -> Fraction | None:
    """Read a time signature printed inside prefix.png to the left of measure 1 (e.g., system header before a forward repeat barline or clef cropped off-screen)."""
    path = job_dir / "measures" / "prefix.png"
    image, staff = read_gray(path) if path.is_file() else None, staff5(record)
    start = _staff_start(image, list(staff.lines), staff.spacing) if image is not None and staff is not None else None
    if start is None:
        return None
    return time_signature((255 - image >= 110).astype(np.uint8), staff, (start, image.shape[1]), reach=image.shape[1] / staff.spacing, tall=1.0)[0]


def _heed_pinned_meters(candidates: list[list[tuple[int, ScoreMeasure]]], library: list[dict]) -> None:
    """Where the pinned header beside a measure (`pinned_meter`) shows another time signature than the last one read, the change was
    printed under the header or missed: start it here. A signature printed in the measure itself wins; `_settle_meters` still checks durations."""
    current: Fraction | None = None
    for options, record in zip(candidates, library):
        pinned = record.get("pinned_meter")
        if pinned and not any(measure.new_meter for _votes, measure in options) and (current is None or _time(current) != tuple(pinned)):
            for _votes, measure in options:
                measure.signature, measure.new_meter = Meter(*pinned), True
        current = options[0][1].signature or current


def _heed_pinned_keys(measures: list[ScoreMeasure], loaded: list[_LoadedMeasure], start: int | None, bass: bool) -> None:
    """Same as `_heed_pinned_meters` for the key (`pinned_key`); `_check_key_changes` still checks it against TAB.
    A changed header proves that the new key was printed since the last header, so there a single frame showing it is enough to place it,
    even with its faint strokes darkened."""
    current, page = start, 0
    for index, (measure, item) in enumerate(zip(measures, loaded)):
        pinned = item.record.get("pinned_key")
        if measure.fifths is None and pinned not in (None, current):
            seen = (
                earlier for earlier in range(page, index)
                if (staff := loaded[earlier].staff) is not None and any(
                    (found := key_signature(image, list(staff.lines), staff.spacing, *loaded[earlier].record["bars"], bass)) is not None and found[0] == pinned
                    for image in (*loaded[earlier].images, *(255 - cv2.convertScaleAbs(255 - frame, alpha=1.5) for frame in loaded[earlier].images))
                )
            )
            measures[next(seen, index)].fifths = pinned
            current = pinned
        if pinned is not None or measure.fifths is not None:
            page = index
        current = current if measure.fifths is None else measure.fifths


def _staff_start(image: np.ndarray, lines: list[float], spacing: float) -> int | None:
    """Find the first inked column within +/-1 Sp of the staff (system barline or clef), or None if blank.
    If a system brace/bracket linking staff and TAB sits at the far left, advance to the system barline within 2.5 Sp to its right."""
    y0 = max(0, int(lines[0] - spacing))
    y1 = min(image.shape[0], int(lines[-1] + spacing) + 1)
    columns = np.flatnonzero((image[y0:y1] < 128).any(axis=0)) if y1 > y0 else np.array([])
    if not columns.size:
        return None
    first = int(columns[0])
    near = image[int(lines[0]) : int(lines[-1]) + 1, first : first + int(round(2.5 * spacing))] < 128
    whole = np.flatnonzero(near.mean(axis=0) >= 0.95)
    return first + int(whole[0]) if whole.size else first


def _extract_facts(
    job_dir: Path,
    loaded: list[_LoadedMeasure],
    measures: list[ScoreMeasure],
    starts: list[int | None],
) -> list[MeasureFacts]:
    """End of Phase 1: extract multirest digits, simile marks, and rest-cell TAB ink from each cleaned measure image for the pure reasoning phase."""
    facts: list[MeasureFacts] = []
    for measure, item, start in zip(measures, loaded, starts):
        record = item.record
        clean = read_gray(job_dir / record["image"])
        if clean is None:
            facts.append(MeasureFacts())
            continue
        if item.printed is not None:
            _record, (clean,) = _staff_first(item.printed, [clean])
        spacing = float(record["spacing"])
        top = float(record["staff_top"]) + float(record["lines"][0])
        bars = (int(record["bars"][0]), int(record["bars"][-1]))
        digits = multirest_digits(clean, top, spacing, bars)
        cut = rest_digits_cut(clean, item.images, top, spacing, bars)
        geo = geometry(record["staff_top"], tuple(record["lines"]), record["layout"], record["kind"], spacing, bars[0], bars[1])
        ink = (255.0 - clean.astype(np.float32)) / 255.0
        has_rest = has_multirest(ink, geo)
        # A repeat sign stands alone in its bar; slanted runs of heads and digits can look like one.
        played = sum(bool(note.frets) and not note.rest and not note.placeholder for note in measure.notes)
        simile = simile_mark(ink, geo) if played < 3 else 0
        tab_ink = False
        if not has_rest and not simile and all(note.rest or not note.frets or note.placeholder for note in measure.notes):
            check_start = start
            if measure.signature and (tab := item.tab) is not None:
                # Some notation software also prints the time signature on TAB; its two digits are not missed notes.
                span = time_signature((255 - clean >= 110).astype(np.uint8), tab, bars, start=check_start)[1]
                check_start = span[1] if span is not None else check_start
            tab_ink = bool(tab_digit_ink(clean, geo, check_start, (measure.repeat_start, bool(measure.repeat_times))))
        facts.append(MeasureFacts(digits, cut, has_rest, simile, tab_ink, start is not None and _sticky_clef(item) is not None))
    return facts


def assemble_score(
    measures: list[ScoreMeasure],
    library: list[dict],
    marks: Marks,
    facts: list[MeasureFacts],
    *,
    opening: int | None = None,
    bass: bool = True,
    trace: Callable[[str, list[ScoreMeasure]], None] | None = None,
) -> list[ScoreMeasure]:
    """Phase 2 (pure music-theory and structural reasoning; reads no images or disk files): assemble per-cell candidate readings into a complete score.

    Ordering contract (verified against the 70-song baseline):
    - The 4 slide/arc steps are strictly ordered: _link_across_bars -> _link_slides -> _link_arcs -> _merge_slurs;
    - _link_vibrato must run after _copy_similes / _expand_multirests / _drop_held_tail, because the "next sounding note"
      is finalized only after similes, multirests, and trailing held bars are settled.
    """
    def record(stage: str) -> None:
        if trace is not None:
            trace(stage, measures)

    for measure, fact in zip(measures, facts):
        if fact.has_multirest:
            # Thick horizontal bars and bold count digits get misread as notes: clear multirest cells first so they do not participate in linking or notehead filling.
            measure.notes, measure.meter = [], Fraction(0)
    _link_ties(measures)
    record("link_ties")
    # Strictly ordered slide/arc group: do not reorder.
    _link_across_bars(measures)
    record("link_across_bars")
    _link_slides(measures)
    record("link_slides")
    _link_arcs(measures)
    record("link_arcs")
    _merge_slurs(measures)
    record("merge_slurs")
    _link_bends(measures)
    record("link_bends")
    _settle_meters(measures, [fact.covered for fact in facts])
    record("settle_meters")
    if marks.key_guessed and opening is not None:
        marks.key, marks.key_guessed = opening, False
    _check_key_changes(measures, marks.key or 0, bass, marks.tuning)
    record("check_key_changes")
    if marks.tuning is None:
        marks.tuning = tuning_from_heads(measures, marks)
    _settle_split_votes(measures, marks)
    record("settle_split_votes")
    _notes_from_heads(measures, marks)
    record("notes_from_heads")
    for measure, fact in zip(measures, facts):
        if not fact.has_multirest and not fact.simile and all(note.rest or not note.frets for note in measure.notes) and fact.has_tab_ink:
            measure.issues.append("整小节写成休止，但 TAB 上有像数字的墨迹：可能漏了音，请核对")
    record("check_rest_tab_ink")
    _copy_similes(measures, [fact.simile for fact in facts])
    record("copy_similes")
    _expand_multirests(
        measures,
        library,
        [fact.multirest_digits for fact in facts],
        [fact.has_multirest for fact in facts],
        [fact.multirest_cut for fact in facts],
    )
    record("expand_multirests")
    measures = _drop_held_tail(measures)
    record("drop_held_tail")
    # Pair vibrato with the next sounding note after similes, notehead filling, and held-tail trimming so "next note" reflects the final output.
    _link_vibrato(measures)
    record("link_vibrato")
    _repair_pairs(measures)
    record("repair_pairs")
    _check_heads(measures, marks)
    record("check_heads")
    return measures


def read_job(
    job_dir: Path,
    progress: Callable[[str], None] | None = None,
    marks: Marks | None = None,
    *,
    trace: Callable[[str, list[ScoreMeasure]], None] | None = None,
) -> list[ScoreMeasure]:
    """Read a job's measure library and return assembled measures. `progress` receives periodic status updates (and serves as a cancellation hook).

    Split into two phases: Phase 1 reads images to extract candidate readings and structural facts; Phase 2 (`assemble_score`) runs pure music-theory reasoning without touching images.
    `marks` holds score markings from `score_marks`; if tuning letters were unreadable, `tuning_from_heads` fills `marks.tuning` in place so downstream MusicXML export, placeholder filling, and dead-note inference all use the same tuning.
    """
    say = progress or (lambda _text: None)
    library = json.loads((job_dir / "measures.json").read_text(encoding="utf-8"))
    loaded: list[_LoadedMeasure] = []
    for record in library:
        # Reference frame first, followed by additional aligned frames; read each frame independently and vote.
        paths = [record.get("raw") or record["image"]] + list(record.get("raws") or [])
        images = [read_gray(job_dir / path) for path in paths]
        images = [image for image in images if image is not None]
        clean = read_gray(job_dir / record["image"]) if record.get("raw") else None
        printed = None
        if images and _tab_above(record):
            printed, frames = record, images + ([clean] if clean is not None else [])
            record, frames = _staff_first(printed, frames)
            images, clean = frames[: len(images)], frames[-1] if clean is not None else None
        loaded.append(_LoadedMeasure(record, images, tab_staff(record), staff5(record), clean, printed))
    loaded = [
        replace(item, images=[_without_cursor(image, item.staff, item.tab, item.record["bars"]) for image in item.images], clean=_without_cursor(item.clean, item.staff, item.tab, item.record["bars"]) if item.clean is not None else None)
        if item.staff is not None and item.tab is not None
        else item
        for item in _cut_merged(loaded)
    ]
    library = [item.record for item in loaded]
    starts = _content_starts(loaded)
    thick = _upscaled(job_dir)
    bass = job_bass(job_dir)
    if bass is None:
        # Instrument unspecified: >=6 TAB lines -> guitar (treble clef), otherwise bass (bass clef).
        bass = next((len(item.tab.lines) < 6 for item in loaded if item.tab), True)
    opening = _opening_key(loaded, bass)
    bank = adapted_tab_bank([(item.images[0], item.tab, tuple(item.record["bars"])) for item in loaded if item.tab and item.images])
    candidates = []
    for index, (item, start) in enumerate(zip(loaded, starts)):
        if index % 10 == 0:
            say(f"读 TAB 和节奏 {index}/{len(loaded)}……")
        candidates.append(_read_measure(item.record, item.images, item.tab, item.staff, bank, item.clean, start, thick, opening, bass))
    if candidates and all(measure.signature is None for _votes, measure in candidates[0]) and (printed := _prefix_meter(job_dir, library[0])):
        for _votes, measure in candidates[0]:
            measure.signature, measure.new_meter = printed, True
    _heed_pinned_meters(candidates, library)
    measures = _choose(candidates)
    for index, (measure, item) in enumerate(zip(measures, loaded)):
        record, images, tab, staff, clean = item.record, item.images, item.tab, item.staff, item.clean
        measure.seconds, measure.seen = record.get("first_seconds"), int(record.get("seen") or 0)
        measure.image = record.get("image")
        measure.raw = record.get("raw")
        staves = [(s.lines, s.spacing) for s in (staff, tab) if s is not None]
        image = clean if clean is not None else (images[0] if images else None)
        measure.repeat_start, end = repeat_signs(image, staves, tuple(record["bars"])) if image is not None else (False, False)
        measure.repeat_times = 2 if end else 0
        if image is not None and staff is not None and ending_bracket(image[item.head :], item.upper.top - item.head, staff.spacing, tuple(record["bars"])):
            measure.issues.append("上方印着房子记号（1.、2. 各走各的结尾），没写进谱里，请核对")
        later = loaded[index + 1] if index + 1 < len(loaded) else None
        if end and later is not None and images and later.images:
            from video2score.marks import read_repeat_times

            # Vote across frame pairs; absence of an "Nx" label means 2 plays.
            tops = (item.upper.top, later.upper.top)
            seam = (int(record["bars"][1]), int(later.record["bars"][0]))
            found = [read_repeat_times(left, right, tops, float(record["spacing"]), seam) for left in images for right in later.images]
            read = [value for value in found if value is not None]
            if 2 * len(read) > len(found):
                times = Counter(value for value, _sure in read if value).most_common(1)
                measure.repeat_times = times[0][0] if times else 2
                if len({value for value, _sure in read}) > 1 or not all(sure for _value, sure in read):
                    measure.issues.append(f"反复线上方印的遍数看不清，先按 {measure.repeat_times} 遍写，请核对")
            else:
                measure.repeat_times = 2
    _staff_letters(measures, loaded)
    _palm_mutes(measures, loaded)
    facts = _extract_facts(job_dir, loaded, measures, starts)
    if marks is None:
        marks = score_marks(job_dir)
    _tempo_changes(measures, loaded, marks.tempo)
    _heed_pinned_keys(measures, loaded, opening if marks.key_guessed and opening is not None else marks.key, bass)
    return assemble_score(measures, library, marks, facts, opening=opening, bass=bass, trace=trace)


def estimate_tempo(measures: list[ScoreMeasure]) -> int | None:
    """Estimate tempo (quarter notes per minute, rounded) from each cell's first on-screen appearance when no tempo is printed.

    Both scrolling-strip and page-view videos swap in a whole line or page at a roughly constant lead time before playback,
    so `delta_seconds / delta_beats` yields seconds per beat. Beat offsets accumulate by meter (counting expanded multirests).
    When a batch appears at the same timestamp, keep only the earliest cell; deduplicated repeated cells (unusually high `seen`)
    are skipped. Pair each point with the next 20 increasing points and take the Theil-Sen median for robustness against late page turns or repeat jumps.

    In mixed simple (3/4, 5/4) and compound (6/8, 9/8, 12/8) pieces, meter transitions follow either constant eighth-note
    duration or constant pulse (dotted quarter = beat in compound meters). Fit both and pick whichever aligns better with
    video timing; express the tempo in quarter notes relative to the opening meter (dotted quarter = 1.5 quarters), matching Guitar Pro.
    Returns None if too few points exist or the estimate falls outside [30, 300] BPM.
    """
    seen = sorted(measure.seen for measure in measures if measure.seen and measure.seconds is not None)
    if not seen:
        return None
    limit = 3 * seen[len(seen) // 2]
    fits = [_fit_tempo(measures, limit, lambda meter: Fraction(1))]
    if len({_compound(measure.meter) for measure in measures}) > 1:
        # Constant-pulse model: compound bars count dotted quarters per beat; multiply by 1.5 if opening in compound meter to convert back to quarter-note BPM.
        scale = Fraction(3, 2) if _compound(measures[0].meter) else Fraction(1)
        pulse = _fit_tempo(measures, limit, lambda meter: (Fraction(2, 3) if _compound(meter) else Fraction(1)) * scale)
        if pulse is not None and fits[0] is not None and pulse[1] < 0.8 * fits[0][1]:
            fits = [pulse]
    if fits[0] is None:
        return None
    tempo = int(round(60.0 / fits[0][0]))
    return tempo if 30 <= tempo <= 300 else None


def _compound(meter: Fraction | None) -> bool:
    """Return True for compound meters such as 6/8, 9/8, 12/8 (printed beat unit 8 or 16 with beats a multiple of 3 and > 3)."""
    if meter is None:
        return False
    beats, beat_type = _time(meter)
    return beat_type in (8, 16) and beats % 3 == 0 and beats > 3


def _fit_tempo(measures: list[ScoreMeasure], limit: int, weight) -> tuple[float, float] | None:
    """Accumulate beat starts using `weight(meter)` (beats per quarter note) and run Theil-Sen regression, returning (seconds_per_beat, spread).
    `spread` is the IQR divided by the median of pairwise slopes: smaller values mean tighter alignment with video timestamps."""
    first: dict[float, float] = {}
    position = Fraction(0)
    for measure in measures:
        start = float(position)
        position += measure.meter * 4 * weight(measure.meter) * (1 + measure.rests_after)
        if measure.seconds is None or measure.seen > limit:
            continue
        first[measure.seconds] = min(first.get(measure.seconds, start), start)
    points = sorted(first.items())
    ratios = sorted(
        (later - earlier) / (end - start)
        for index, (earlier, start) in enumerate(points)
        for later, end in points[index + 1 : index + 21]
        if end > start and later > earlier
    )
    if len(points) < 4 or not ratios:
        return None
    middle = len(ratios) // 2
    per_beat = ratios[middle] if len(ratios) % 2 else (ratios[middle - 1] + ratios[middle]) / 2.0
    spread = (ratios[(3 * len(ratios)) // 4] - ratios[len(ratios) // 4]) / per_beat
    return per_beat, spread


def _opening_key(loaded: list[_LoadedMeasure], bass: bool = True) -> int | None:
    """Read the key signature printed at the start of the first measure that has a standard staff (sharps positive, flats negative)."""
    for item in loaded:
        record, images, staff, clean = item.record, item.images, item.staff, item.clean
        if staff is None or not images:
            continue
        image = clean if clean is not None else images[0]
        found = key_signature(image, list(staff.lines), staff.spacing, record["bars"][0], record["bars"][-1], bass)
        if found is None and clean is not None:
            # Vertical strokes of sharps occasionally break across staff lines in the cleaned image: accept if >50% of raw frames agree.
            votes = Counter(
                item[0]
                for frame in images
                if (item := key_signature(frame, list(staff.lines), staff.spacing, record["bars"][0], record["bars"][-1], bass)) is not None
            ).most_common(1)
            return votes[0][0] if votes and votes[0][1] * 2 > len(images) else None
        return found[0] if found is not None else None
    return None


def _upscaled(job_dir: Path) -> bool:
    """Return True if this job's score was upscaled before recognition (small-score mode recorded by survey in manifest.json)."""
    path = job_dir / "manifest.json"
    if not path.is_file():
        return False
    mode = json.loads(path.read_text(encoding="utf-8")).get("sampling", {}).get("mode") or {}
    return float(mode.get("scale", 1.0)) > 1.0


def _without_cursor(image: np.ndarray, staff, tab, bars: Sequence[int]) -> np.ndarray:
    """Remove a playback cursor (a vertical line spanning both staff and TAB and protruding past both edges, which survives voting when only 1-2 raw frames exist)
    by inpainting from neighboring columns while preserving darker pixels belonging to underlying noteheads/digits. Neither barlines nor stems protrude past both edges."""
    dark = 255 - image.astype(np.int16)
    above = slice(max(0, int(staff.top - 1.5 * staff.spacing)), max(0, int(staff.top - 0.5 * staff.spacing)))
    rows = np.r_[above.start : int(staff.bottom + 1.5 * staff.spacing), int(tab.top - 0.5 * tab.spacing) : int(tab.bottom + 0.5 * tab.spacing)]
    full = (dark[rows[rows < len(dark)]] >= 110).all(axis=0)
    margin = int(round(0.5 * staff.spacing))
    full[: int(bars[0]) + margin] = full[int(bars[-1]) - margin :] = False
    edges = np.flatnonzero(np.diff(np.concatenate(([0], full.astype(np.int8), [0]))))
    for first, end in zip(edges[::2], edges[1::2]):
        if end - first > margin:
            continue
        # Cursor has 1-2 semi-dark antialiased border columns on each side with per-column intensity.
        x0, x1 = first - 2, end + 2
        level = np.median(dark[above, x0:x1], axis=0)
        beside = np.minimum(dark[:, x0 - 1], dark[:, min(x1, dark.shape[1] - 1)])[:, None]
        patch = dark[:, x0:x1]
        patch[:] = np.where(patch > level + 25, patch, np.minimum(patch, beside))
    return (255 - dark).astype(image.dtype) if len(edges) else image


def _flag_tail(images: list[np.ndarray], tab, fret: FretNote) -> bool:
    """Detect false digits on the outer strings caused by a rhythm flag tip above or below the TAB: real digits straddle the string line, whereas a flag stays on its outer side."""
    if fret.string not in (1, len(tab.lines)):
        return False
    line, inner = (tab.lines[0], 1) if fret.string == 1 else (tab.lines[-1], -1)
    first, last = sorted((int(round(line + inner * 0.12 * tab.spacing)), int(round(line + inner * 0.35 * tab.spacing))))
    return sum(bool(((255 - image[first : last + 1, fret.left : fret.right + 1]) >= 110).any()) for image in images) * 2 < len(images)


def _right_paren(fret: FretNote, frets: list[FretNote], spacing: float) -> bool:
    """Detect a stray '1' on the same string within 1 Sp to the right of a parenthesized fret—actually its closing parenthesis."""
    return fret.fret == 1 and not fret.dead and any(other.paren and other.string == fret.string and 0 < fret.x - other.x <= spacing for other in frets)


def _printed_rest(image: np.ndarray, staff, tab, x: float) -> bool:
    """Some notation software also prints rests on TAB (where an eighth rest resembles '7'): if TAB contains a glyph at the same x matching the staff rest, it is not a fret digit."""
    spacing = staff.spacing
    ink = (255 - image) >= 110
    wide = int(round(0.7 * spacing))
    x0, y0 = int(round(x)) - wide, int(round(staff.lines[1] - 0.6 * spacing))
    glyph = _without_staff_lines(ink, list(staff.lines), spacing)[y0 : int(round(staff.lines[3] + 0.8 * spacing)), max(0, x0) : x0 + 2 * wide]
    region = _without_staff_lines(ink, list(tab.lines), tab.spacing)[int(tab.top - 0.5 * tab.spacing) : int(tab.bottom + 0.5 * tab.spacing), max(0, x0 - 4) : x0 + 2 * wide + 4]
    if not glyph.any() or glyph.shape[0] > region.shape[0] or glyph.shape[1] > region.shape[1]:
        return False
    # Identical rest glyphs correlate >0.8, whereas digits vs. rests score <0.5.
    return float(cv2.matchTemplate(region.astype(np.float32), glyph.astype(np.float32), cv2.TM_CCOEFF_NORMED).max()) >= 0.7


def _voted_stem(frames: list[np.ndarray], staff, bars: tuple[int, int], x: float, limit: tuple[float, float]) -> Event | None:
    """When a stem exists on the reference frame, measure it across all frames and take the majority reading so transient shadows over flags cannot corrupt duration or head_y.
    Tie-break in favor of fewer beams/flags (shadows only add ink), then the reference frame."""
    first = stem_event(frames[0], staff, bars, x, limit)
    if first is None:
        return None
    found = [first] + [event for frame in frames[1:] if (event := stem_event(frame, staff, bars, x, limit)) is not None]
    votes = Counter((event.duration, event.stem_up) for event in found)
    return max(found, key=lambda event: (votes[event.duration, event.stem_up], -event.beams))


def _read_measure(
    record: dict,
    images: list[np.ndarray],
    tab,
    staff,
    bank: Bank,
    clean: np.ndarray | None = None,
    start: int | None = None,
    thick: bool = False,
    opening: int | None = None,
    bass: bool = True,
    dark: bool = True,
) -> list[tuple[int, ScoreMeasure]]:
    """Read a measure across multiple frames and return distinct candidate readings with vote counts (reference frame first).

    Frets are merged first via positional voting; rhythm is read per frame so `_choose` can select the best candidate using neighboring-measure context.
    `dark`: also look for a time signature among the darkest strokes only (`thick` scores).
    """
    again = partial(_read_measure, record, images, tab, staff, bank, clean, start, thick, opening, bass, dark=False)
    bars = tuple(record["bars"])
    number = record.get("number")
    if tab is None or not images:
        return [(1, ScoreMeasure(number, [], Fraction(1), 4, issues=["没有 TAB" if images else "小节图读不出"]))]
    # Bend curves run through the strings and across numbers: read them first and take them off the frames.
    ceiling = staff.bottom + 0.6 * staff.spacing if staff is not None else None
    lifted = [lift_bends(frame, tab, bank, (bars[0], bars[-1]), ceiling) for frame in images + ([clean] if clean is not None and clean.shape == images[0].shape else [])]
    images, clean = [frame for frame, _arrows in lifted[: len(images)]], lifted[-1][0] if len(lifted) > len(images) else clean
    arrows = _vote_bends([found for _frame, found in lifted], tab.spacing)
    bent = [(foot + 0.5 * tab.spacing, amount, tab.spacing, False, int(string)) for _tip, amount, foot, string in arrows]
    image = images[0]
    readings = [read_frets(frame, tab, bank, bars=bars) for frame in images]
    frets = vote_frets(readings, tab.spacing)
    if clean is not None and clean.shape == image.shape:
        readings.append(read_frets(clean, tab, bank, bars=bars))
        frets = fill_frets(frets, readings[-1], tab.spacing)
        drop_ghost_slides(clean, tab, frets, (bars[0], bars[-1]))
    # Keep sporadic readings that missed voting as a fallback when a staff note has no voted TAB digit (e.g., playback highlight occluded most frames).
    reserve = [note for reading in readings for note in reading]
    mark_arcs(image, tab, frets, bars=(bars[0], bars[-1]))
    if clean is not None and clean.shape == image.shape:
        # When background obscures "sl." or arcs in the reference frame, re-scan the cleaned (pixel-voted) image additively.
        mark_arcs(clean, tab, frets, bars=(bars[0], bars[-1]))
    loose_exits(images, clean if clean is not None and clean.shape == image.shape else None, tab, frets, (bars[0], bars[-1]))
    letters = [bass_attacks(frame, tab, (bars[0], bars[-1])) for frame in images + ([clean] if clean is not None and clean.shape == image.shape else [])]
    legato_letters(frets, letters, tab.spacing)
    if staff is not None:
        frets = [fret for fret in frets if not _flag_tail(images, tab, fret) and not _right_paren(fret, frets, tab.spacing)]
    groups = onsets(frets, tab.spacing)
    if staff is None:
        # TAB-only score (Guitar Pro style): rhythm stems/beams are drawn below the TAB.
        results = [read_tab_rhythm(frame, tab, bars, groups) for frame in images]
        # Markings above TAB (vibrato, bends, slap/pop letters, staccato dots) are voted across frames just like dual-staff scores, including the cleaned image.
        frames = images + ([clean] if clean is not None and clean.shape == image.shape else [])
        trusted = len(frames) > len(images)
        waves = [vibratos(frame, tab, (bars[0], bars[-1])) for frame in frames]
        dots = [[(x, "staccato") for x in staccato_dots(frame, tab, (bars[0], bars[-1]))] for frame in frames]
        hooks = _vote_bends([hooked_bends(frame, tab, bank) for frame in frames], tab.spacing)
        out: list[tuple[int, ScoreMeasure]] = []
        for votes, found in _distinct(results, lambda result: tuple((e.duration, e.rest, bool(e.notes)) for e in result.events)):
            notes = [
                ScoreNote(Fraction(0), frets=list(event.notes), kind="eighth", grace=True) if event.small else _score_note(event, event.notes)
                for event in found.events
            ]
            _attacks(notes, letters, tab.spacing, trusted=letters[-1] if trusted else None)
            _attacks(notes, dots, tab.spacing, trusted=None, kinds=("staccato",))
            _vibrato_notes(notes, waves, tab.spacing)
            total = sum((note.duration for note in notes), Fraction(0))
            measure = ScoreMeasure(number, notes, total, tab.strings, issues=list(found.issues))
            measure.signature, measure.new_meter = found.meter, found.signature_seen
            measure.bends = bent + [(x, amount, tab.spacing, True) for x, amount in hooks]
            out.append((votes, measure))
        return out
    # Time signature at the start of the staff: bold digits are often misread as hollow whole noteheads; accept only when readable in >=50% of frames.
    def signature(level: int) -> tuple[Fraction | None, tuple[int, int] | None]:
        readings = [time_signature(((255 - frame) >= level).astype(np.uint8), staff, bars, reach=9.0, tall=1.0) for frame in images]
        printed = key_signature(image, list(staff.lines), staff.spacing, bars[0], bars[-1], bass)
        if printed is not None and any(span is not None and span[1] < printed[1] for _found, span in readings):
            # Digits never stand left of the key signature: that is a treble clef, whose loops pass for a '2' over a '4'.
            behind = [time_signature(((255 - frame) >= level).astype(np.uint8), staff, bars, tall=1.0, start=printed[1]) for frame in images]
            if any(found is not None for found, _span in behind):
                readings = behind
        if all(found is None for found, _span in readings):
            head = printed[1] if printed is not None else _header_end_of(record, image)
            if head is not None:
                # On system-opening measures, the time signature sits behind clef and key signature (up to ~10 Sp past the barline after 4 sharps, or with clef cropped off-screen): search further right.
                readings = [time_signature(((255 - frame) >= level).astype(np.uint8), staff, bars, reach=13.0, tall=1.0) for frame in images]
                if all(found is None for found, _span in readings):
                    # A treble clef is as bold and as tall as two digits and stops the search: start behind the header.
                    readings = [time_signature(((255 - frame) >= level).astype(np.uint8), staff, bars, tall=1.0, start=head) for frame in images]
        meters = [found for found, _span in readings]
        votes_for = [found for found in meters if found is not None and found <= Fraction(7, 4)]
        if not votes_for or len(votes_for) * 2 < len(meters):
            return None, None
        # Tie-break in favor of the reference frame (index 0).
        best = max(votes_for, key=lambda found: (votes_for.count(found), found == meters[0]))
        span = next(found_span for found, found_span in readings if found == best)
        # A signature stands before the first note or, as a courtesy, behind the last one: between two frets it is the flag and head of a note.
        if span is not None and any(group.x < span[0] for group in groups) and any(group.x > span[1] for group in groups):
            head = start if start is not None else _header_end_of(record, image) or 0  # Clef letters on the TAB can read as frets
            if any(head < group.x < span[0] for group in groups):
                return None, None
        # A chord of >=3 TAB frets directly beneath the candidate cannot be a time signature (stacked hollow whole notes mimic two digits).
        if span is not None and any(
            span[0] - 0.5 * staff.spacing <= group.x <= span[1] + 0.5 * staff.spacing and len(group.notes) >= 3
            for group in groups
        ):
            return None, None
        return best, span

    meter, span = signature(110)
    dark = dark and thick and meter is None
    if dark:
        # Blur closes the counters of small bold digits; the darkest strokes alone keep their shape.
        meter, span = signature(190)
    margin = 0.5 * staff.spacing
    if meter is not None and span is not None:
        groups = [group for group in groups if not span[0] - margin <= group.x <= span[1] + margin]
    limit = (0, tab.top - 1.2 * tab.spacing)
    # Maximum downward expansion when a stem hits the crop window: 0.3 Sp above the top TAB line (page view separates staff and TAB by only ~3+ Sp).
    reach = (0, tab.top - 0.3 * tab.spacing)
    # Key signature printed at the start of the measure (line start or mid-line modulation): exclude its accidental span from note reading.
    key = key_signature(clean if clean is not None and clean.shape == image.shape else image, list(staff.lines), staff.spacing, bars[0], bars[-1], bass)
    if start is None and key is not None and key[0] == opening:
        # System-header template missed, yet the opening key signature and a clef to its left are present: still a system start where bold T/A/B letters can be misread as 1/8.
        # Ignore a clef detected to the right of the key signature (background lines touching notes can mimic a clef); a clef is wider than 1 Sp, so an end within that of the key's is the header's own.
        opened = clean if clean is not None and clean.shape == image.shape else image
        clef = _header_end_of(record, opened)
        start = clef if clef is not None and clef <= key[1] + staff.spacing else None
        if start is None and abs(key[0]) >= 2:
            # A measure number or other lettering right of the header may have been taken along: several accidentals behind a clef are proof enough.
            clef = _clef_end(opened, list(staff.lines), staff.spacing, bars[0], bars[-1])
            start = key[1] if clef is not None and clef < key[1] else None
    if key is None and clean is not None and opening is not None:
        # Cleaned image missed the key signature (sharp vertical strokes occasionally misalign during multi-frame averaging): accept the opening key if >50% of raw frames detect it.
        # Do not recover other keys this way, as an eighth note flush against the barline (stem + flag) can mimic a flat in raw frames.
        found = [key_signature(frame, list(staff.lines), staff.spacing, bars[0], bars[-1], bass) for frame in images]
        same = [item for item in found if item is not None and item[0] == opening]
        if len(same) * 2 > len(images):
            key = max(same, key=lambda item: item[1])
    elif key is not None and clean is not None and abs(key[0]) == 1 and key[0] != opening and len(images) >= 3:
        # Single-accidental key change detected on the cleaned image: require >50% confirmation in raw frames (barline-adjacent eighth notes can also look like a flat on the cleaned image).
        # Skip this veto for >=2 accidentals, where playback cursors/highlights often obscure genuine key changes in raw frames.
        found = [key_signature(frame, list(staff.lines), staff.spacing, bars[0], bars[-1], bass) for frame in images]
        if sum(item is not None and item[0] == key[0] for item in found) * 2 <= len(images):
            key = None
    if start is not None and key is not None and meter is None and start - key[1] >= 2 * staff.spacing:
        # The header template comes from the opening system, where the time signature follows the key: without one the notes begin right behind the key.
        start = key[1]
    if start is not None:
        # Exclude system-header T/A/B clef letters on TAB; exclude only up to `start` (not key span) so a false-positive key cannot swallow real frets.
        groups = [group for group in groups if group.x > start]
    if key is not None and any(group.x < key[1] + _KEY_TAB_GAP * staff.spacing for group in groups):
        # TAB never places fret digits directly under or flush against a key signature: presence of frets means it was an opening note (stem+flag mimicking a flat), not a key signature.
        key = None
    if key is not None:
        start = max(start or 0, key[1])
    # Include the cleaned image as an extra frame: when only 1-2 raw frames exist, notes occluded by background in raw frames are often clean here.
    frames = images + ([clean] if clean is not None and clean.shape == image.shape else [])
    results = [read_staff_rhythm(frame, staff, bars, limit=limit, thick=thick, reach=reach) for frame in frames]
    rests = [event.x for event in results[0] if event.rest and event.duration < Fraction(1, 2)]
    groups = [group for group in groups if not any(abs(x - group.x) <= 0.5 * tab.spacing and _printed_rest(image, staff, tab, x) for x in rests)]
    # Vote staccato dots, accents, and X-noteheads across frames so transient background specks or slur tips do not trigger false positives; take the majority accent type.
    for attribute, absent in (("staccato", False), ("accent", None), ("x_head", False)):
        marked = [[(event.x, getattr(event, attribute)) for event in found if getattr(event, attribute)] for found in results]
        for found in results:
            for event in found:
                near = [next((value for x, value in frame if abs(x - event.x) < 0.5 * staff.spacing), None) for frame in marked]
                seen = [value for value in near if value]
                # X-noteheads are sometimes missed entirely: exclude frames that did not detect a note at this x from voting.
                # A staccato dot is looked for opposite the stem: also exclude frames where a watermark hides the stem.
                voters = len(results) if attribute == "accent" else sum(
                    any(abs(other.x - event.x) < 0.5 * staff.spacing and not other.rest and (attribute == "x_head" or other.stem is not None) for other in frame) for frame in results
                )
                setattr(event, attribute, Counter(seen).most_common(1)[0][0] if len(seen) * 2 > voters else absent)
    # Chord notehead count: vote only among frames that assigned the same duration (other frames may have picked up flags or background); tie-break toward fewer heads.
    counts = [
        Counter(other.heads for frame in results for other in frame if other.duration == event.duration and abs(other.x - event.x) < 0.5 * staff.spacing)
        for found in results for event in found
    ]
    for event, seen in zip((event for found in results for event in found), counts):
        event.heads = max(seen, key=lambda number: (seen[number], -number))
    waves = [vibratos(frame, tab, (bars[0], bars[-1])) for frame in frames]
    holds = [fermatas(frame, staff, (bars[0], bars[-1])) for frame in frames]
    hooks = _vote_bends([hooked_bends(frame, tab, bank) for frame in frames], tab.spacing)
    out = []
    direct: dict[int, int] = {}  # Number of TAB onsets directly matched to a detected staff notehead per reading
    for votes, events in _distinct(results, lambda found: tuple((e.duration, e.rest) for e in found), positions=lambda found: [e.x for e in found], look=lambda found: [(e.stem_up, e.beam_next) for e in found]):
        if meter is not None and span is not None:
            events = [event for event in events if not span[0] - margin <= event.x <= span[1] + margin]
            if any(event.x > span[1] for event in events) and not any(x < span[0] for x in [event.x for event in events if not event.rest] + [group.x for group in groups]):
                # Time signature precedes all notes/rests: any "rests" to its left are clefs/accidentals (leave cautionary end-of-line signatures with nothing after them alone).
                events = [event for event in events if event.x > span[1]]
        if start is not None:
            # Drop false rests misread from line-start clefs and key-signature accidentals.
            events = [event for event in events if event.x > start]
        for tip, *_rest in arrows:
            # Bends are notated on the staff as a small target notehead (often with an accidental) right of the bent note aligned with the TAB arrow; drop any "rests" read in that span.
            source = max((event.x for event in events if not event.rest and event.x < tip), default=None)
            if source is not None:
                events = [event for event in events if not (event.rest and source < event.x <= tip + 0.5 * staff.spacing)]
        notes, issues = _pair(
            events, groups, tab.spacing, staff, lambda x: _voted_stem(frames, staff, bars, x, limit) or whole_event(image, staff, x, reach) or dashed_stem_event(image, staff, bars, x, limit),
            [note for note in reserve if start is None or note.x > start],
            link=lambda known, added: link_added(image, known, added, staff.spacing),
        )
        for note in notes:
            if note.frets and note.x is not None and note.staff_y is not None and (len(note.frets) == 1 or all(fret.dead for fret in note.frets)):
                note.altered = sum(has_accidental(frame, staff, note.x, staff.top + note.staff_y * staff.spacing) for frame in frames) * 2 > len(frames)
        _slide_owners(image, staff, notes)
        _tie_arcs(frames, staff, notes)
        _attacks(notes, letters, tab.spacing, trusted=letters[-1] if len(frames) > len(images) else None)
        _vibrato_notes(notes, waves, tab.spacing)
        _fermata_notes(notes, holds, staff.spacing, trusted=holds[-1] if len(frames) > len(images) else None)
        total = sum((note.duration for note in notes), Fraction(0))
        measure = ScoreMeasure(number, notes, total, tab.strings, issues=issues)
        measure.signature, measure.new_meter = meter, meter is not None
        measure.fifths = key[0] if key is not None else None
        measure.bends = bent + [(x, amount, tab.spacing, True) for x, amount in hooks]
        direct[id(measure)] = sum(any(not event.rest and abs(event.x - group.x) <= 0.5 * tab.spacing for event in events) for group in groups)
        out.append((votes, measure))
    if thick and meter is not None and all(measure.meter != meter for _votes, measure in out):
        # Blurred digits look alike (3 / 9 / 5): of the readings at other darkness levels, believe the one that the notes fill exactly.
        fits = next((found for level in (190, 170, 150, 130) if (found := signature(level)[0]) is not None and any(measure.meter == found for _votes, measure in out)), None)
        if fits is None and dark:
            return again()  # The darkest strokes of a note can pass for digits as well: the notes contradict this meter.
        for _votes, measure in out:
            measure.signature = fits or meter
    # If a dead-note X lacked a measured staff_y in one candidate reading, borrow it from another reading at the same x.
    for _votes, measure in out:
        for note in measure.notes:
            if note.staff_y is None and note.x is not None and note.frets and all(fret.dead for fret in note.frets):
                same = [
                    other
                    for _count, item in out
                    for other in item.notes
                    if other.staff_y is not None and other.x is not None and abs(other.x - note.x) < 0.5 * staff.spacing and other.frets and other.frets[0].dead
                ]
                if same:
                    note.staff_y, note.altered = same[0].staff_y, same[0].altered
    # On equal votes, prefer readings with more directly detected noteheads (TAB-filled notes lack beam connectivity); ties keep the reference frame first.
    out.sort(key=lambda item: -direct[id(item[1])])
    return out


def _attacks(
    notes: list[ScoreNote],
    letters: list[list[tuple[float, str]]],
    spacing: float,
    trusted: list[tuple[float, str]] | None = None,
    kinds: tuple[str, ...] = ("slap", "pop", "palm"),
) -> None:
    """Assign slap/pop/palm-mute markers (S/P letters directly above a TAB note) when detected in >50% of frames (filtering transient background noise)
    or on the pixel-voted cleaned image (where raw frames often merge P with an underlying H or arc).
    Hammer/pull H/P labels sit midway between notes (>=0.5 Sp away) and are excluded by the 0.35 Sp tolerance."""
    if not letters:
        return
    for note in notes:
        if note.rest or not note.frets:
            continue
        x = note.frets[0].x

        def near(frame: list[tuple[float, str]], kind: str) -> bool:
            return any(abs(lx - x) <= 0.35 * spacing and found == kind for lx, found in frame)

        for kind in kinds:
            seen = sum(near(frame, kind) for frame in letters)
            if seen * 2 > len(letters) or (trusted is not None and near(trusted, kind)):
                note.marks.add(kind)
                break


def _staff_letters(measures: list[ScoreMeasure], loaded: list[_LoadedMeasure]) -> None:
    """Detect slap/pop S/P letters printed above the standard staff (instead of above TAB). Decided globally across the whole song
    to avoid false positives from measure numbers or chord symbols:

    Collect letters seen in >50% of frames per bar and pair each to its nearest note. Accept this layout only when both S and P
    occur >=4 times with consistent glyph height (within 12%) and consistent horizontal offset relative to noteheads (within 0.2 Sp
    for >=80% of matches). Pull-off "P" labels on slurs sit midway between notes and fail the offset check.
    Top-clipped letters (above high notes) do not vote on global layout, but are included afterward if >=65% of the median height survives.
    """
    found: list[tuple[ScoreNote, str, float, float]] = []
    cut: list[tuple[ScoreNote, str, float, float]] = []
    for measure, item in zip(measures, loaded):
        notes = [note for note in measure.notes if not note.rest and not note.grace and note.frets]
        if item.staff is None or item.tab is None or not notes:
            continue
        frames = [staff_attacks(image, item.staff.top, item.staff.spacing, tuple(item.record["bars"])) for image in item.images]
        for x, kind, height, clipped in frames[0]:
            seen = sum(any(other == kind and abs(ox - x) <= 0.3 * item.staff.spacing for ox, other, *_rest in frame) for frame in frames)
            note = min(notes, key=lambda note: abs(note.frets[0].x - x))
            shift = (x - note.frets[0].x) / item.tab.spacing
            if 2 * seen > len(frames) and abs(shift) <= 0.6:
                (cut if clipped else found).append((note, kind, shift, height / item.staff.spacing))
    if not found:
        return
    size = float(np.median([height for *_rest, height in found]))
    found = [entry for entry in found if abs(entry[3] - size) <= 0.12 * size]
    usual = float(np.median([shift for _note, _kind, shift, _height in found]))
    good = [(note, kind) for note, kind, shift, _height in found if abs(shift - usual) <= 0.2]
    kinds = Counter(kind for _note, kind in good)
    if min(kinds["slap"], kinds["pop"]) < 4 or len(good) < 0.8 * len(found):
        return
    good += [(note, kind) for note, kind, shift, height in cut if abs(shift - usual) <= 0.2 and 0.65 * size <= height <= 1.12 * size]
    for note, kind in good:
        if not note.marks & {"slap", "pop"}:
            note.marks.add(kind)


def _palm_mutes(measures: list[ScoreMeasure], loaded: list[_LoadedMeasure]) -> None:
    """Mark the notes under a "P.M." label or the dashed line behind it, which may run on over barlines. More than half of the frames must agree."""
    held = False
    for measure, item in zip(measures, loaded):
        if item.tab is None or not item.images:
            held = False
            continue
        tab, ceiling = item.tab, item.staff.bottom + 0.5 * item.staff.spacing if item.staff is not None else 0.0
        found = [palm_spans(image, tab, tuple(item.record["bars"]), held, ceiling) for image in item.images]
        for note in measure.notes:
            if note.frets and not note.rest:
                x = note.frets[0].x
                if 2 * sum(any(x0 - 0.3 * tab.spacing <= x <= x1 + 0.35 * tab.spacing for x0, x1 in spans) for spans, _on in found) > len(found):
                    note.marks.add("palm")
        held = 2 * sum(on for _spans, on in found) > len(found)


def _tempo_changes(measures: list[ScoreMeasure], loaded: list[_LoadedMeasure], tempo: int | None) -> None:
    """Flag mid-song "♩ = BPM" tempo markings confirmed by >50% of frames when they differ from the active tempo (export only writes the opening tempo)."""
    from video2score.marks import read_tempo

    for index, (measure, item) in enumerate(zip(measures, loaded)):
        staff = item.upper
        if index == 0 or staff is None or not item.images:
            continue
        spacing = staff.spacing if item.printed is not None else float(item.record["spacing"])
        read = Counter(read_tempo(image[item.head :], staff.top - item.head, spacing, tuple(item.record["bars"])) for image in item.images)
        value, votes = read.most_common(1)[0]
        if value is None or 2 * votes <= len(item.images) or value == tempo:
            continue
        tempo = value
        measure.issues.append(f"这里印着速度 {value}，只写了开头的速度，请自己改")


def _vote_bends(readings: list[list[tuple[float, ...]]], spacing: float) -> list[tuple[float, ...]]:
    """Cluster bend arrows `(x, amount, ...)` across frames by horizontal position: keep clusters seen in >50% of frames within 0.6 Sp and take the modal bend amount
    and the median of every other value."""
    pooled = sorted(item for frame in readings for item in frame)
    clusters: list[list[tuple[float, ...]]] = []
    for item in pooled:
        if clusters and item[0] - clusters[-1][-1][0] <= 0.6 * spacing:
            clusters[-1].append(item)
        else:
            clusters.append([item])
    out = []
    for cluster in clusters:
        if len(cluster) * 2 > len(readings):
            xs, amounts, *others = zip(*cluster)
            out.append((float(np.median(xs)), max(amounts, key=amounts.count), *(float(np.median(values)) for values in others)))
    return out


def _vibrato_notes(notes: list[ScoreNote], waves: list[list[tuple[float, float]]], spacing: float) -> None:
    """Assign vibrato to the note directly beneath the left end of a wavy line (within +/-0.8 Sp) when seen in >50% of frames.
    Tied continuations (parenthesized notes, often in the next bar) under the wavy line also receive vibrato, matching GP."""
    if not waves:
        return
    for note in notes:
        if note.rest or not (note.frets or note.tie_from_previous):
            continue
        # Tied continuations often omit TAB digits: fall back to staff notehead x.
        x = note.frets[0].x if note.frets else note.x

        def under(left: float, right: float) -> bool:
            return abs(left - x) <= 0.8 * spacing or (note.tie_from_previous and left - 0.8 * spacing <= x <= right)

        seen = sum(any(under(left, right) for left, right in frame) for frame in waves)
        if seen * 2 > len(waves):
            note.marks.add("vibrato")


def _fermata_notes(notes: list[ScoreNote], holds: list[list[float]], spacing: float, trusted: list[float] | None = None) -> None:
    """Assign fermatas confirmed by >50% of frames or the cleaned image to the horizontally nearest sounding note (within 1.5 Sp)."""
    candidates = [x for frame in holds for x in frame]
    for x in candidates:
        seen = sum(any(abs(other - x) <= 0.6 * spacing for other in frame) for frame in holds)
        if seen * 2 <= len(holds) and not (trusted and any(abs(other - x) <= 0.6 * spacing for other in trusted)):
            continue
        sounding = [note for note in notes if not note.rest and note.x is not None]
        nearest = min(sounding, key=lambda note: abs(note.x - x), default=None)
        if nearest is not None and abs(nearest.x - x) <= 1.5 * spacing:
            nearest.marks.add("fermata")


def _content_starts(loaded: list[_LoadedMeasure]) -> list[int | None]:
    """Find the right edge of the system header (clef + key signature) in each cell by matching the template extracted from the opening cells (None if not a system start)."""
    from video2score.header import content_start, extract_header

    usable = [(item.record, item.clean if item.clean is not None else item.images[0]) for item in loaded if item.images]
    try:
        header = extract_header([_clean_measure_view(image, record) for record, image in usable[:3]])
    except (IndexError, ValueError):
        header = None
    starts: list[int | None] = []
    for item in loaded:
        if header is None:
            starts.append(None)
            continue
        image = item.clean if item.clean is not None else (item.images[0] if item.images else None)
        try:
            starts.append(content_start(_clean_measure_view(image, item.record), header) if image is not None else None)
        except (IndexError, ValueError):
            starts.append(None)
    if starts and starts[0] is None and sum(start is not None for start in starts) == 1:
        # Only the single cell from which the template was extracted matched (and it is not cell 0): not a real system header, just opening notes.
        starts = [None] * len(starts)
    return [start if start is not None else _sticky_clef(item) for start, item in zip(starts, loaded)]


def _sticky_clef(item: _LoadedMeasure) -> int | None:
    """Handle sticky left-edge system headers where the first bar after a scroll/page turn emerges from underneath:
    an interior vertical line connects staff and TAB followed by a clef. Returns the column past the clef (ordinary system starts where the left barline itself is that vertical line are ignored)."""

    image, staff, tab = item.clean if item.clean is not None else (item.images[0] if item.images else None), item.staff, item.tab
    if image is None or staff is None or tab is None:
        return None
    left, right = int(item.record["bars"][0]), int(item.record["bars"][-1])
    x0 = left + int(round(0.5 * staff.spacing))
    band = (255 - image[int(staff.top) : int(tab.bottom), x0 : left + int(4 * staff.spacing)]) >= 110
    whole = np.flatnonzero(band.mean(axis=0) >= 0.97) if band.size else np.array([], int)
    end = _clef_end(image, list(staff.lines), staff.spacing, x0 + int(whole[-1]), right) if whole.size else None
    # Account for the two bass-clef dots right of the clef; real notes sit >0.5 Sp further right, while closer ink is a partially occluded digit.
    return end + int(round(0.8 * staff.spacing)) if end is not None else None


def _cut_merged(loaded: list[_LoadedMeasure]) -> list[_LoadedMeasure]:
    """Split cells that accidentally swallowed the following measure during cropping (the barline was occluded on the staff and visible only on TAB):
    if a cell is much wider than typical, contains a full-height vertical line across TAB, and the next cell has measure number + 1, trim to the left of that bar."""
    widths = [item.record["bars"][-1] - item.record["bars"][0] for item in loaded]
    if not widths:
        return loaded
    typical = float(np.median(widths))
    out: list[_LoadedMeasure] = []
    for index, item in enumerate(loaded):
        record, images, tab, clean = item.record, item.images, item.tab, item.clean
        following = loaded[index + 1].record if index + 1 < len(loaded) else None
        number = record.get("number")
        if (
            tab is not None
            and images
            and widths[index] > 1.6 * typical
            and number is not None
            and following is not None
            and following.get("number") == number + 1
        ):
            inner = _inner_bar(images[0], tab, record["bars"][0], record["bars"][-1])
            if inner is not None:
                record = {**record, "bars": [record["bars"][0], inner]}
                images = [image[:, : inner + 3] for image in images]
                clean = clean[:, : inner + 3] if clean is not None else None
        out.append(replace(item, record=record, images=images, clean=clean))
    return out


def _inner_bar(image: np.ndarray, tab, left: int, right: int) -> int | None:
    """Locate a thin interior vertical line spanning >=90% of rows from the top to bottom TAB string (away from outer barlines and not a strum arrow)."""
    y0, y1 = int(round(tab.top)), int(round(tab.bottom))
    margin = int(3 * tab.spacing)
    ink = image[y0 : y1 + 1] < 128
    fraction = ink.mean(axis=0)
    columns = [x for x in range(left + margin, right - margin) if fraction[x] >= 0.9]
    if not columns:
        return None
    groups: list[list[int]] = [[columns[0]]]
    for column in columns[1:]:
        if column - groups[-1][-1] <= 1:
            groups[-1].append(column)
        else:
            groups.append([column])
    groups = [group for group in groups if not strum_arrow(image < 128, tab.top, tab.bottom, tab.spacing, int(np.mean(group)))]
    # A note stem runs on below the TAB, and a '1' on the top string or a bend arrow completes it to full height.
    below = image[y1 + int(round(0.4 * tab.spacing)) : y1 + int(round(1.2 * tab.spacing))] < 128
    thin = [group for group in groups if len(group) <= 4 and not (len(below) and below[:, group].any(axis=1).mean() >= 0.9)]
    return int(round(np.mean(thin[0]))) if thin else None


def _header_end_of(record: dict, image: np.ndarray) -> int | None:
    """Return the ending column of clef + key signature in a system-opening cell, or None if no clef is detected."""
    from video2score.header import _header_end

    try:
        return _header_end(_clean_measure_view(image, record))
    except (IndexError, ValueError):
        return None


def _distinct(results: list, key, positions=None, look=None) -> list[tuple[int, object]]:
    """Group distinct readings with vote counts in first-appearance order (reference frame first).

    When `positions` (per-event x-coordinates) is provided, pick the member closest to the per-event median x as the
    representative so a corrupted reference frame with the same duration tuple cannot be chosen solely for being frame 0.
    `look` (what the key leaves out, e.g. stem directions and beam links): only members with the most common look can be chosen."""
    keys = [key(result) for result in results]
    out = []
    for index, value in enumerate(keys):
        if value in keys[:index]:
            continue
        members = [other for other, item in enumerate(keys) if item == value]
        chosen = index
        if positions is not None and len(members) > 2:
            xs = np.array([positions(results[member]) for member in members], float)
            median = np.median(xs, axis=0)
            deviation = [float(np.abs(row - median).sum()) for row in xs]
            if look is not None:
                looks = [look(results[member]) for member in members]
                usual = max(looks, key=looks.count)
                deviation = [value if seen == usual else np.inf for value, seen in zip(deviation, looks)]
            chosen = members[int(np.argmin(deviation))]
        out.append((len(members), results[chosen]))
    return out


def _notes_from_heads(measures: list[ScoreMeasure], marks: Marks) -> None:
    """Fill placeholder rests (staff notehead with no TAB digit that could not tie from the previous note) by inferring pitch from staff_y
    and placing it on the nearest neighboring note's string within frets 0-24, only when the measure's total duration already matches its meter
    (overfull bars usually indicate false-positive noteheads). If preceded by a bent note, link it as a tied continuation of that bend (GP omits the TAB digit and draws the bent pitch on the staff)."""
    keys = _measure_keys(measures, marks.key or 0)
    filled: list[ScoreNote] = []
    previous_sounding: dict[int, ScoreNote | None] = {}
    last: ScoreNote | None = None
    for measure in measures:
        for note in measure.notes:
            previous_sounding[id(note)] = last
            if not note.rest and not note.grace and note.frets:
                last = note
    for position, (measure, fifths) in enumerate(zip(measures, keys)):
        total = sum((note.duration for note in measure.notes if not note.grace), Fraction(0))
        if total != measure.meter or not measure.notes:
            continue
        strings = measure.strings
        tuning = marks.tuning if marks.tuning and len(marks.tuning) == strings else marks.standard(strings) or TUNINGS[4]
        bass = marks.bass if marks.bass is not None else min(tuning) < 36
        neighbours = [
            fret
            for other in measures[max(0, position - 1) : position + 2]
            for item in other.notes
            if not item.rest
            for fret in item.frets
            if not fret.dead
        ]
        for index, note in enumerate(measure.notes):
            if not (note.placeholder and note.rest and note.staff_y is not None):
                continue
            before = previous_sounding.get(id(note))
            if before is not None and any(mark.startswith("bend-") for mark in before.marks):
                note.rest, note.placeholder = False, False
                note.frets = [replace(fret, paren=True, slide=None, slide_next=False, slide_in=None) for fret in before.frets]
                note.tie_from_previous, before.tie_to_next = True, True
                note.kind = note.kind if note.kind else _kind(note.duration)
                continue
            prior = measure.notes[index - 1] if index else None
            if (
                note.tie_arc is True
                and prior is not None
                and not prior.rest
                and not prior.grace
                and prior.frets
                and prior.staff_y is not None
                and abs(prior.staff_y - note.staff_y) < 0.3
            ):
                # Staff tie arc visible at the same height as the preceding note (which may itself have just been filled): link as a tie.
                note.rest, note.placeholder = False, False
                note.frets = [
                    replace(fret, paren=True, slide=None, slide_next=False, slide_in=None, slide_x=None, arc=None, arc_next=False, slur_next=False, legato=False)
                    for fret in prior.frets
                ]
                note.tie_from_previous, prior.tie_to_next = True, True
                note.kind = note.kind if note.kind else _kind(note.duration)
                measure.issues.append("TAB 上没读到的音，五线谱上有延音弧线：接成前一个音的延音")
                continue
            order = sorted(range(len(measure.notes)), key=lambda other: (abs(other - index), other > index))
            near = [measure.notes[other].frets[0].string for other in order if other != index and measure.notes[other].frets and not measure.notes[other].rest]
            candidates = ([near[0]] if near else []) + [string for string in range(strings, 0, -1) if not near or string != near[0]]
            if not near and neighbours:
                # Sole note in the measure: choose the string whose fret sits closest to the surrounding bars' hand position.
                hand = float(np.median([item.fret for item in neighbours]))
                candidates.sort(key=lambda string: abs((_fret_from_head(note.staff_y, string, tuning, fifths, bass) or 99) - hand))
            # If the exact same pitch was played in adjacent measures, prefer its string and fret.
            pitch = None
            for string in range(1, strings + 1):
                fret = _fret_from_head(note.staff_y, string, tuning, fifths, bass)
                if fret is not None:
                    pitch = tuning[string - 1] + fret
                    break
            same = [item for item in neighbours if pitch is not None and tuning[min(item.string, strings) - 1] + item.fret == pitch]
            if same:
                candidates = [same[0].string] + [string for string in candidates if string != same[0].string]
            for string in candidates:
                fret = _fret_from_head(note.staff_y, string, tuning, fifths, bass)
                if fret is not None:
                    note.rest, note.placeholder = False, False
                    note.frets = [FretNote(string, fret, 0.0, 0, 0, 0.5)]
                    note.kind = note.kind if note.kind else _kind(note.duration)
                    filled.append(note)
                    measure.issues.append(f"TAB 上没读到的音，按五线谱符头补成 {string} 弦 {fret} 品")
                    break
    _link_filled(measures, filled)


# Minimum horizontal gap (in staff spaces) between the right edge of a key signature and the first TAB fret digit.
_KEY_TAB_GAP = 1.0


def summary(measures: list[ScoreMeasure]) -> dict[str, int]:
    notes = sum(len([n for n in m.notes if not n.rest]) for m in measures)
    return {
        "measures": len(measures),
        "notes": notes,
        "measures_with_issues": sum(1 for m in measures if m.issues),
    }

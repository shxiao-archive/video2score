"""Cross-check TAB against standard-notation noteheads: infer frets from notehead pitch (dead notes and unreadable digits), infer tuning when tuning letters are unreadable, and validate mid-song key changes.

Re-exported by tabscore.
"""

from __future__ import annotations

from collections import Counter
from video2score.tabscore_model import _STEPS, TUNINGS, Marks, ScoreMeasure, _measure_keys


# Key-change validation: minimum number of single notes unaffected by the key change required on a string to establish its baseline.
_KEY_REFERENCE = 3


def _check_key_changes(measures: list[ScoreMeasure], start: int, bass: bool, tuning: tuple[int, ...] | None = None) -> None:
    """Validate mid-song printed key signatures against TAB; discard mismatches by setting measure.fifths to None.

    A downward-stemmed note at the start of a measure (stem + flag) can be misread as a flat sign; in horizontally
    scrolling scores without line-start key reminders, a single false positive corrupts the rest of the piece.
    Scanning left to right and updating the active key as changes are accepted or rejected: from each key change up
    to the next different printed key, collect single notes (same filter as tuning_from_heads) and compute
    "written pitch - fret" (the implied open-string pitch) under both the old and new keys.
    Notes unaffected by the key change establish each string's baseline (falling back to the read tuning letters if
    too few samples exist; otherwise the string is skipped). Affected notes then vote for the old vs. new key against
    the baseline; reject the change only if the old key clearly wins (by more than 2 standard deviations).
    """
    current = start
    for index, measure in enumerate(measures):
        new = measure.fifths
        if new is None or new == current:
            continue
        end = next((later for later in range(index + 1, len(measures)) if measures[later].fifths not in (None, new)), len(measures))
        samples: list[tuple[int, int, int]] = []  # (string, open pitch under old key, open pitch under new key)
        for item in measures[index:end]:
            for note in item.notes:
                if note.rest or note.grace or note.tie_from_previous or note.staff_y is None or len(note.frets) != 1:
                    continue
                fret = note.frets[0]
                if fret.dead or fret.paren:
                    continue
                samples.append((fret.string, _written_from_head(note.staff_y, current, bass) - fret.fret, _written_from_head(note.staff_y, new, bass) - fret.fret))
        reference: dict[int, int] = {}
        for string in {string for string, _old, _new in samples}:
            same = Counter(old for item_string, old, new_open in samples if item_string == string and old == new_open)
            if sum(same.values()) >= _KEY_REFERENCE:
                reference[string] = same.most_common(1)[0][0]
            elif tuning is not None and 1 <= string <= len(tuning):
                reference[string] = tuning[string - 1] + 12
        old_votes = sum(1 for string, old, new_open in samples if old != new_open and reference.get(string) == old)
        new_votes = sum(1 for string, old, new_open in samples if old != new_open and reference.get(string) == new_open)
        if old_votes - new_votes > 2 * (old_votes + new_votes) ** 0.5:
            measure.fifths = None
        else:
            current = new


def _settle_dead_frets(measures: list[ScoreMeasure], tuning: tuple[int, ...], keys: list[int] | int, bass: bool) -> None:
    """Infer frets for dead notes (printed only as X on TAB) from their staff notehead height (GP draws the X notehead at that pitch;
    if an earlier note in the same measure sits at the same height, reuse its fret to preserve measure-level accidentals).
    Falls back to the nearest non-dead note on the same string within the same measure."""
    if isinstance(keys, int):
        keys = [keys] * len(measures)
    for measure, fifths in zip(measures, keys):
        for index, note in enumerate(measure.notes):
            for fret in note.frets:
                if not fret.dead or fret.fret:
                    continue
                guess = None
                if note.staff_y is not None and len(note.frets) == 1:
                    # Earlier note on the same string at the same staff height: accidentals carry to the end of the measure, so copy its fret.
                    same = [
                        item.fret
                        for other in reversed(measure.notes[:index])
                        if other.staff_y is not None and abs(other.staff_y - note.staff_y) < 0.3
                        for item in other.frets
                        if item.string == fret.string and not item.dead
                    ]
                    # Accidentals carry through the end of the measure: an earlier X at the same height with a printed accidental also applies.
                    natural = any(
                        other.altered and all(item.dead for item in other.frets) and other.staff_y is not None and abs(other.staff_y - note.staff_y) < 0.3
                        for other in measure.notes[: index + 1]
                    )
                    guess = same[0] if same else _fret_from_head(note.staff_y, fret.string, tuning, fifths, bass, dead=True, natural=natural)
                if guess is None:
                    order = sorted(range(len(measure.notes)), key=lambda other: (abs(other - index), other > index))
                    nearby = [
                        item.fret
                        for other in order
                        if other != index
                        for item in measure.notes[other].frets
                        if item.string == fret.string and not item.dead
                    ]
                    guess = nearby[0] if nearby else None
                if guess is not None:
                    fret.fret = guess


def _settle_split_votes(measures: list[ScoreMeasure], marks: Marks) -> None:
    """Resolve split multi-frame digit votes (e.g., background occluding a stroke so 9 looks like 7): if the confidence-voted
    fret disagrees with the staff notehead while an alternate candidate matches the notehead + key signature exactly, switch to
    the matching candidate. Leave 1-semitone discrepancies untouched, as they are usually unparsed accidentals."""
    if not marks.tuning:
        return
    bass = marks.bass if marks.bass is not None else min(marks.tuning) < 36
    for measure, fifths in zip(measures, _measure_keys(measures, marks.key or 0)):
        for note in measure.notes:
            if note.rest or note.grace or note.staff_y is None or len(note.frets) != 1 or note.frets[0].dead:
                continue
            fret = note.frets[0]
            printed = _fret_from_head(note.staff_y, fret.string, marks.tuning, fifths, bass)
            if printed is not None and abs(printed - fret.fret) >= 2 and printed in fret.others:
                fret.fret = printed


_LETTERS = "CDEFGAB"
_SHARP_ORDER = "FCGDAEB"
# Minimum single-note samples required on a string before using it to infer/verify tuning.
_TUNE_SAMPLES = 20


def _fret_from_head(staff_y: float, string: int, tuning: tuple[int, ...], fifths: int, bass: bool, dead: bool = False, natural: bool = False) -> int | None:
    """Convert staff notehead height (staff spaces below the top line) -> written pitch -> sounding pitch (octave lower) -> fret on the given string.
    natural: an accidental is printed to the left; when the key signature alters this pitch, it acts as a natural sign, so compute with fifths=0.
    dead (dead note): GP usually draws X at the open-string pitch, and pitches below the open string are impossible;
    1-2 semitones below open usually means a missed natural sign or an X merged with a natural sign shifting y down by half a space, so clamp to open string (0)."""
    fret = _written_from_head(staff_y, 0 if natural else fifths, bass) - 12 - tuning[min(string, len(tuning)) - 1]
    if dead and -2 <= fret < 0:
        return 0
    return fret if 0 <= fret <= 24 else None


def _written_from_head(staff_y: float, fifths: int, bass: bool) -> int:
    """Map notehead height and key signature to written MIDI pitch (accidentals are not yet recognized)."""
    # Top staff line: A3 in bass clef, F5 in treble clef (letter index, octave).
    letter_index, octave = (5, 3) if bass else (3, 5)
    diatonic = octave * 7 + letter_index - int(round(staff_y * 2))
    letter, octave = _LETTERS[diatonic % 7], diatonic // 7
    alter = 0
    if fifths > 0 and letter in _SHARP_ORDER[:fifths]:
        alter = 1
    elif fifths < 0 and letter in _SHARP_ORDER[::-1][: -fifths]:
        alter = -1
    return 12 * (octave + 1) + _STEPS.index(letter) + alter


def tuning_from_heads(measures: list[ScoreMeasure], marks: Marks) -> tuple[int, ...] | None:
    """Infer instrument tuning by cross-checking standard-notation noteheads against TAB when tuning letters are unreadable:
    for each single note, `written_pitch - 12 - fret` gives the implied open-string pitch, and each string votes independently.

    Because accidentals are not yet parsed, altered notes are off by 1 semitone; therefore each string must have enough
    samples and a top-1 lead exceeding 2 standard deviations to be trusted. Scores that omit a key signature and spell
    all sharps as accidentals bias most notes by a semitone and are detected via note-letter distribution (see raised_by_accidentals).
    Combine per-string votes using standard tuning patterns: upper strings share a uniform transposition (0 to -2 semitones),
    and the lowest string matches them or drops by an extra 2 semitones (Drop tuning); if only the lowest string is clear,
    0 or -1 is treated as uniform transposition and <= -2 as Drop. Returns None if no pattern matches, key is unknown, or no staff is present.
    """
    if marks.key is None or not measures:
        return None
    strings = max(measure.strings for measure in measures)
    standard = marks.standard(strings)
    if standard is None:
        return None
    bass = marks.bass if marks.bass is not None else min(standard) < 36

    def natural(pitch: int, fifths: int) -> bool:
        return pitch % 12 in {7 * step % 12 for step in range(fifths - 1, fifths + 6)}

    def raised_by_accidentals() -> bool:
        """Check whether the voted tuning is 1 semitone too low because most notes carry sharp accidentals, making bare noteheads appear a semitone lower.

        A sharp is never placed on a pitch whose sharpened value is still diatonic (e.g., no E# or B# in C major); if the
        tuning were genuinely a semitone lower, all seven scale degrees would appear and ~2/7 would have diatonic pitch+1.
        Conversely, the notes 1 semitone higher (unsharpened) would have to be flat accidentals under the lowered tuning,
        yet some of them have diatonic pitch-1 (Cb, Fb). Both signals must be clear; sparse pitch sets (e.g., pentatonic
        basslines) remain indeterminate, unless the accidentals themselves are seen: printed in front of most notes that
        voted for the lower tuning and hardly any of the notes a semitone above it.
        """
        low_signs, high_signs = ([sign for string, off, *_rest, sign in heads if off - (low if string == strings else shift) == gap] for gap in (0, 1))
        if min(len(low_signs), len(high_signs)) >= _TUNE_SAMPLES and sum(low_signs) >= 0.8 * len(low_signs) and sum(high_signs) <= 0.1 * len(high_signs):
            return True
        gaps = [(off - (low if string == strings else shift), written, fifths) for string, off, written, fifths, _sign in heads]
        chosen = [natural(written + 1, fifths) for gap, written, fifths in gaps if gap == 0]
        above = [natural(written - 1, fifths) for gap, written, fifths in gaps if gap == 1]
        return (
            len(chosen) >= _TUNE_SAMPLES
            and sum(chosen) <= 0.05 * len(chosen)
            and len(above) >= max(_TUNE_SAMPLES, 0.15 * len(chosen))
            and sum(above) >= 0.1 * len(above)
        )

    votes: list[Counter] = [Counter() for _ in range(strings)]
    heads: list[tuple[int, int, int, int, bool]] = []  # (string, semitone offset, written notehead pitch, key fifths, accidental in force)
    chord_votes: list[Counter] = [Counter() for _ in range(strings)]
    chord_heads: list[tuple[int, int, int, int, bool]] = []
    for measure, fifths in zip(measures, _measure_keys(measures, marks.key)):
        signed: list[float] = []  # Notehead heights with an accidental, which stays in force to the end of the measure
        for note in measure.notes:
            if note.altered and note.staff_y is not None:
                signed.append(note.staff_y)
            if note.rest or note.grace or note.tie_from_previous:
                continue
            if note.staff_y is not None and len(note.frets) == 1 and note.heads <= 1:
                fret = note.frets[0]
                if fret.dead or fret.paren or not 1 <= fret.string <= strings:
                    continue
                written = _written_from_head(note.staff_y, fifths, bass)
                off = written - 12 - fret.fret - standard[fret.string - 1]
                votes[fret.string - 1][off] += 1
                heads.append((fret.string, off, written, fifths, any(abs(note.staff_y - y) < 0.3 for y in signed)))
            elif note.head_ys and (len(note.frets) > 1 or note.heads > 1):
                # Fingerstyle / chordal scores may lack enough single notes on outer strings:
                # the lowest string at low frets (<=4, strictly below the next open string even in Drop tuning) pairs with the lowest notehead,
                # and string 1 pairs with the highest notehead when all live voices are present and string 1 is strictly highest.
                live = [item for item in note.frets if not item.dead and not item.paren and 1 <= item.string <= strings]
                if not live:
                    continue
                low_frets = [item for item in live if item.string == strings]
                if len(low_frets) == 1 and low_frets[0].fret <= 4:
                    low_y = max(note.head_ys)
                    written = _written_from_head(low_y, fifths, bass)
                    off = written - 12 - low_frets[0].fret - standard[strings - 1]
                    chord_votes[strings - 1][off] += 1
                    chord_heads.append((strings, off, written, fifths, any(abs(low_y - y) < 0.3 for y in signed)))
                top_frets = [item for item in live if item.string == 1]
                if len(top_frets) == 1 and len(note.head_ys) == len(live) and all(
                    standard[0] + top_frets[0].fret > standard[other.string - 1] + other.fret for other in live if other is not top_frets[0]
                ):
                    hi_y = min(note.head_ys)
                    written = _written_from_head(hi_y, fifths, bass)
                    off = written - 12 - top_frets[0].fret - standard[0]
                    chord_votes[0][off] += 1
                    chord_heads.append((1, off, written, fifths, any(abs(hi_y - y) < 0.3 for y in signed)))
    # Fall back to unambiguous chord endpoints only on strings with too few single-note samples.
    for index in range(strings):
        if sum(votes[index].values()) < _TUNE_SAMPLES and chord_votes[index]:
            votes[index] += chord_votes[index]
            heads.extend(item for item in chord_heads if item[0] == index + 1)
    seen: dict[int, int] = {}
    for string, counter in enumerate(votes, start=1):
        ranked = counter.most_common(2) + [(0, 0)] * 2
        (shift, first), (_other, second) = ranked[0], ranked[1]
        if sum(counter.values()) >= _TUNE_SAMPLES and first - second > 2 * (first + second) ** 0.5:
            seen[string] = shift
    lowest = seen.pop(strings, None)
    if seen:
        upper = set(seen.values())
        if len(upper) != 1:
            return None
        shift = upper.pop()
        if not -2 <= shift <= 0 or lowest not in (None, shift, shift - 2):
            shift = low = None
        else:
            low = shift if lowest is None else lowest
    elif lowest is not None and -4 <= lowest <= 0:
        shift, low = (lowest, lowest) if lowest >= -1 else (lowest + 2, lowest)
    else:
        shift = low = None
    if shift is None:
        # When sharps are all written as accidentals (key=0), a string's votes split roughly evenly between its true offset `s` (naturals)
        # and `s - 1` (sharpened notes, whose pitch+1 is non-diatonic): pair `{s, s-1}` per string when the `s-1` bin shows <=5% diatonic pitch+1.
        paired: dict[int, int] = {}
        for string, counter in enumerate(votes, start=1):
            if sum(counter.values()) < _TUNE_SAMPLES:
                continue
            best_s = max(range(-4, 1), key=lambda s: counter[s] + counter[s - 1])
            pair_n = counter[best_s] + counter[best_s - 1]
            other_n = sum(v for k, v in counter.items() if k not in (best_s, best_s - 1))
            sharp_bin = [
                natural(written + 1, fifths)
                for st, off, written, fifths, _sign in heads
                if st == string and off == best_s - 1
            ]
            if (
                counter[best_s] > 0
                and counter[best_s - 1] > 0
                and pair_n >= _TUNE_SAMPLES
                and pair_n - other_n > 2 * (pair_n + other_n) ** 0.5
                and len(sharp_bin) >= 5
                and sum(sharp_bin) <= 0.05 * len(sharp_bin)
            ):
                paired[string] = best_s
        p_low = paired.pop(strings, None)
        if paired and len(set(paired.values())) == 1:
            p_shift = next(iter(paired.values()))
            if -2 <= p_shift <= 0 and p_low in (None, p_shift, p_shift - 2):
                return tuple(pitch + p_shift for pitch in standard[:-1]) + (standard[-1] + (p_shift if p_low is None else p_low),)
        elif p_low is not None and -4 <= p_low <= 0:
            p_shift = p_low if p_low >= -1 else p_low + 2
            return tuple(pitch + p_shift for pitch in standard[:-1]) + (standard[-1] + p_low,)
        return None
    if shift < 0 and raised_by_accidentals():
        shift, low = shift + 1, low + 1
    return tuple(pitch + shift for pitch in standard[:-1]) + (standard[-1] + low,)


# Minimum semitone discrepancy between staff notehead and TAB fret to trigger an issue: unparsed accidentals often cause 1-2 semitone diffs; across 48 benchmark songs, >=3 semitones reliably indicates missed tens digits.
_HEAD_GAP = 3


def _check_heads(measures: list[ScoreMeasure], marks: Marks) -> None:
    """Note-by-note consistency check: record an issue when the written pitch implied by a TAB fret deviates too far from the staff notehead. Advisory only—never mutates frets or pitches.

    Single notes only (skips chords, dead notes, parenthesized notes, grace notes, and tied continuations). Exact octave
    differences are ignored because octave clefs/8va signs are not yet recognized and usually reflect octave-shifted notation.
    """
    if not measures:
        return
    strings = max(measure.strings for measure in measures)
    tuning = marks.tuning or marks.standard(strings) or TUNINGS[4]
    bass = marks.bass if marks.bass is not None else min(tuning) < 36
    for measure, fifths in zip(measures, _measure_keys(measures, marks.key or 0)):
        found = []
        for note in measure.notes:
            if note.rest or note.grace or note.tie_from_previous or note.staff_y is None or len(note.frets) != 1:
                continue
            fret = note.frets[0]
            if fret.dead or fret.paren:
                continue
            gap = tuning[min(fret.string, len(tuning)) - 1] + fret.fret + 12 - _written_from_head(note.staff_y, fifths, bass)
            if abs(gap) >= _HEAD_GAP and gap % 12:
                found.append(f"{fret.string} 弦 {fret.fret} 品（{'高' if gap > 0 else '低'} {abs(gap)} 个半音）")
        if found:
            measure.issues.append(f"五线谱符头和 TAB 品位对不上：{'、'.join(found)}，请核对")

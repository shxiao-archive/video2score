"""Data structures and constants for score assembly: tunings, duration units, note/measure/score-level marks, and shared helpers (pitch spelling, time signatures, whole-measure rests, and per-measure key signatures).

Imported by the other tabscore submodules and re-exported by tabscore.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from video2score.tab import FretNote


# Open-string MIDI pitches, with string 1 (thinnest, highest pitch) first.
TUNINGS = {
    4: (43, 38, 33, 28),  # 4-string bass: G D A E
    5: (43, 38, 33, 28, 23),  # 5-string bass: G D A E B
    6: (64, 59, 55, 50, 45, 40),  # 6-string guitar: E B G D A E
    7: (64, 59, 55, 50, 45, 40, 35),
}
# 6-string bass (C G D A E B): shares 6 lines with 6-string guitar, so it can only be distinguished by the user-selected instrument.
BASS_6 = (48, 43, 38, 33, 28, 23)
# Divisions per quarter note (480): allows exact integer representation for triplets, quintuplets, and 64th notes.
DIVISIONS = 480
_STEPS = ("C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B")
_ALTERS = (0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0)


@dataclass
class ScoreNote:
    duration: Fraction
    rest: bool = False
    frets: list[FretNote] = field(default_factory=list)
    dots: int = 0
    kind: str = "quarter"
    # Ties: True = every voice; a set of strings = only the voices on those strings (part of a chord). Read with `tied_in` / `tied_out`, write with `tie_flag`.
    tie_from_previous: bool | frozenset[int] = False
    tie_to_next: bool | frozenset[int] = False
    # Tuplet: ratio of actual duration to normal duration (e.g., 2/3 for a triplet), plus bracket start/stop markers.
    tuplet: Fraction | None = None
    tuplet_mark: str | None = None
    # Vertical notehead position on the staff (in staff spaces below the top line). Tied notes share the same height.
    staff_y: float | None = None
    # Noteheads counted on this stem, the heights of those located (same unit as staff_y, top first), and for each notehead height of
    # the previous note whether a staff tie arc leads from it to this chord (height, True / False / None if indeterminate).
    heads: int = 1
    head_ys: tuple[float, ...] = ()
    arcs: tuple[tuple[float, bool | None], ...] = ()
    # Playing techniques: slide-start / slide-stop (between two notes), scoop (slide-in from below), plop (slide-in from above),
    # doit (slide-out upward), falloff (slide-out downward), hammer, pull, staccato.
    marks: set[str] = field(default_factory=set)
    # Strings that slide and bend marks belong to; a mark not listed goes to the first newly struck voice.
    voiced: dict[str, frozenset[int]] = field(default_factory=dict)
    # Grace note: zero rhythmic duration, written before the following principal note.
    grace: bool = False
    # Staff stem direction ("up" / "down", or None if unknown) and whether beamed to the next note (None if unknown).
    stem: str | None = None
    beam_next: bool | None = None
    # Staff notehead with no TAB digit and unable to tie from the previous note: held by a placeholder rest (often a false-positive notehead).
    placeholder: bool = False
    # Horizontal coordinate in the measure image; owner of a slash between two notes ("out" = slide-out from previous, "in" = slide-in to next, decided by staff slash height).
    x: float | None = None
    slide_owner: str | None = None
    # Whether a tie arc is visible on the staff between this note and the previous one (intra-measure only; None if indeterminate).
    tie_arc: bool | None = None
    # An accidental is printed to its left (measured on single notes and dead notes).
    altered: bool = False
    # Slash in place of the frets: the previous chord struck again (`_link_ties` copies its frets).
    strum: bool = False

    def mark(self, name: str, string: int) -> None:
        """Add a mark to the voice on `string`."""
        self.marks.add(name)
        self.voiced[name] = self.voiced.get(name, frozenset()) | {string}

    def marks_on(self, string: int) -> dict[str, int]:
        """Marks to write on the voice on `string`, each with the voice's place among those sharing it (lines running side by side need numbers of their own).
        In a chord only partly tied over, marks of no particular voice belong to the newly struck one."""
        lead = next((fret.string for fret in self.frets if fret.string not in self.tied_in), self.frets[0].string)
        strings = {fret.string for fret in self.frets}
        owners = {name: sorted(self.voiced.get(name, frozenset()) & strings or {lead}) for name in self.marks}
        return {name: voices.index(string) for name, voices in owners.items() if string in voices}

    @property
    def tied_in(self) -> frozenset[int]:
        """Strings whose voice rings on from the previous note."""
        return self._strings(self.tie_from_previous)

    @property
    def tied_out(self) -> frozenset[int]:
        """Strings whose voice rings on into the next note."""
        return self._strings(self.tie_to_next)

    def _strings(self, tie: bool | frozenset[int]) -> frozenset[int]:
        strings = frozenset(fret.string for fret in self.frets)
        return strings & tie if isinstance(tie, frozenset) else strings if tie else frozenset()

    @staticmethod
    def tie_flag(strings: frozenset[int], frets: list[FretNote]) -> bool | frozenset[int]:
        """Tie flag covering `strings` out of `frets`: a plain bool when that is every voice or none."""
        return bool(strings) if not strings or strings == {fret.string for fret in frets} else strings

    def shared(self, other: ScoreNote) -> frozenset[int]:
        """Strings holding the same fret in both notes."""
        return frozenset(fret.string for fret in self.frets if any((fret.string, fret.fret) == (item.string, item.fret) for item in other.frets))

    def voice_heights(self) -> dict[int, float]:
        """Notehead height of each voice by string; empty unless every voice has its notehead located. Neighbouring strings are taken as a fourth apart, which is enough to order the voices."""
        voices = sorted(self.frets, key=lambda fret: 5 * fret.string - fret.fret)
        return dict(zip((fret.string for fret in voices), self.head_ys)) if len(voices) == len(self.head_ys) else {}

    def omission(self) -> str:
        """Issue text for a chord with fewer TAB digits than noteheads."""
        return f"五线谱符头和 TAB 品位对不上：和弦有 {self.heads} 个符头、TAB 只印了 {len(self.frets)} 个数字，少写了音（多半是延下来的），请核对"


@dataclass
class ScoreMeasure:
    number: int | None
    notes: list[ScoreNote]
    meter: Fraction
    strings: int
    rests_after: int = 0
    issues: list[str] = field(default_factory=list)
    # Time signature printed at the start of the measure: parsed value; if seen but unreadable, signature is None and new_meter is True.
    signature: Fraction | None = None
    new_meter: bool = False
    # Key signature fifths read at the start of the measure (sharps positive); None if absent or unreadable (inherits previous key).
    fifths: int | None = None
    # Bend arrows in this cell: (x-coordinate, semitones, TAB staff space), plus True for an arrow hooked to its fret number (semitones 0 when no amount is printed), plus the string the curve starts on (0 if unknown). Ownership may refer to an earlier measure and is resolved by _link_bends.
    bends: list = field(default_factory=list)
    # First appearance timestamp (seconds) and frame count in the video, used for tempo estimation.
    seconds: float | None = None
    seen: int = 0
    # Cleaned measure image path in the measure library (relative to job_dir), shown when listing flagged measures in the UI.
    image: str | None = None
    # Raw (uncleaned) image for the same cell, for side-by-side verification against the cleaned image.
    raw: str | None = None
    # Repeat barlines (same convention as reference.RefMeasure): forward repeat on the left; total play count on a backward repeat on the right (0 = none).
    repeat_start: bool = False
    repeat_times: int = 0


@dataclass
class Marks:
    """Score-wide markings: tuning (MIDI pitches, string 1 first), key signature (sharps positive), and tempo (quarter notes per minute). Unreadable fields are None."""

    tuning: tuple[int, ...] | None = None
    key: int | None = None
    tempo: int | None = None
    # Tempo was estimated from video timing (not printed on screen).
    tempo_estimated: bool = False
    # User-selected instrument: True for bass, False for guitar, None if unspecified (inferred from tuning/strings).
    bass: bool | None = None
    # Printed capo fret: every open string sounds this many semitones higher than its tuning (0 = none).
    capo: int = 0
    # Key signature was estimated by counting vertical strokes (no clef in prefix image); a positional reading from measure 1 is more reliable and replaces it in read_job.
    key_guessed: bool = False

    def standard(self, strings: int) -> tuple[int, ...] | None:
        """Standard tuning for this instrument, raised by the capo."""
        found = standard_tuning(strings, self.bass)
        return found and tuple(pitch + self.capo for pitch in found)


def standard_tuning(strings: int, bass: bool | None = None) -> tuple[int, ...] | None:
    """Return standard tuning. When instrument is unspecified, infer from line count: 4-5 lines = bass, 6-7 lines = guitar."""
    if bass and strings == 6:
        return BASS_6
    return TUNINGS.get(strings)


def _kind(duration: Fraction) -> str:
    return {
        Fraction(1, 1): "whole",
        Fraction(1, 2): "half",
        Fraction(1, 4): "quarter",
        Fraction(1, 8): "eighth",
        Fraction(1, 16): "16th",
        Fraction(1, 32): "32nd",
    }.get(duration, "quarter")


def _time(meter: Fraction) -> tuple[int, int]:
    """Format a time signature: preserve printed numerator/denominator when read (so 6/8 stays 6/8 rather than 3/4); otherwise express inferred meters in quarter notes (or eighth notes if non-integer)."""
    if getattr(meter, "beats", None):
        return meter.beats, meter.beat_type
    quarters = meter * 4
    if quarters.denominator == 1:
        return int(quarters), 4
    eighths = meter * 8
    return int(eighths), 8


_REST_PIECES = (
    (Fraction(1), "whole", 0),
    (Fraction(3, 4), "half", 1),
    (Fraction(1, 2), "half", 0),
    (Fraction(3, 8), "quarter", 1),
    (Fraction(1, 4), "quarter", 0),
    (Fraction(3, 16), "eighth", 1),
    (Fraction(1, 8), "eighth", 0),
    (Fraction(1, 16), "16th", 0),
    (Fraction(1, 32), "32nd", 0),
)


def _rest_notes(meter: Fraction) -> list[ScoreNote]:
    """Decompose a whole-measure rest into typed rest values (e.g., 5/4 -> whole + quarter rest; 3/4 -> dotted half rest)."""
    notes: list[ScoreNote] = []
    left = Fraction(meter)
    for value, kind, dots in _REST_PIECES:
        while left >= value:
            notes.append(ScoreNote(value, rest=True, kind=kind, dots=dots))
            left -= value
    return notes or [ScoreNote(Fraction(meter), rest=True, kind="whole")]


def _measure_keys(measures: list[ScoreMeasure], start: int) -> list[int]:
    """Resolve the active key signature for each measure: start from the opening key and switch whenever a measure prints a new key signature."""
    keys: list[int] = []
    current = start
    for measure in measures:
        if measure.fifths is not None:
            current = measure.fifths
        keys.append(current)
    return keys

"""Read TAB: extract fret numbers seated on string lines -> (string, fret, x),
then group simultaneous notes by x-coordinate into onsets.

Input is a cleaned measure image (black ink on white background) from the
measure bank together with staff line positions from measures.json.
Strings are numbered top-to-bottom: string 1 is the top line (highest pitch).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache

import cv2
import numpy as np

from video2score.numbers import _DIGIT_BANKS, _fit_glyph, _glyph_corr, corr_all
from video2score.ocr import _font_paths, fit_gray

# These symbols moved to submodules; re-export them here so existing import paths keep working.
from video2score.tab_glyph import (  # noqa: F401
    _CLEAR_MARGIN, _EXTRA, _LEFTOVER, _LEFTOVER_SCORE, _TWIN, MIN_MARGIN, MIN_SCORE, _Glyph, Bank, BendHook, FretNote, Onset, TabStaff,
    _chamfer_decide, _circle_digit, _claim, _cluster, _columns, _digit_scores, _distinct, _end_height, _glyph_region, _glyphs, _keep_brackets,
    _large_digits, _longest_run, _on_string, _open_circle, _part_brackets, _part_stacked, _ranked, _rejoin, _release_heads, _render, _runs_of, _shifted_corr,
    _stem_link, _string_bands, _tab_bank_from_fonts, _through_line, _trim_line_stubs, _union, _unit_rows, _widen, _without_ovals, _without_rings,
    adapted_tab_bank, bend_hooks, classify, tab_bank,
)
from video2score.tab_segment import (  # noqa: F401
    _MAX_SPLITS, _arc_side, _below_arc, _by_shape, _crop, _even_split, _join_slash, _largest_part, _looks_like_rest,
    _cut_digit, _footed, _hole_shapes, _in_symbol, _looks_like_x, _mend, _narrow, _paren_side, _read_glyph, _segment_note, _segments, _single_stroke,
    _soft_edged, _slash_direction, _slash_prefix, _split_count, _split_pair, _split_run, _split_slash, _thick_stroke, _top_bar,
    _trim_sparse_edges, _without_tails, _x_beside,
)
from video2score.tab_marks import (  # noqa: F401
    _arc_ends, _arcs, _attach_slashes, _attack_letter, _bend_arrows, _bend_tips, _between_slide, _cut_arc, _deepest, _dot_pair, _double_bar, _exit_slide,
    _flat_slash, _ink_run, _joined_sl, _legato_text, _lone_slash, _loose_exit, _m_shaped, _number_at, _p_shaped, _paint_over, _period, _runs, _slung, _slung_ties, _stem_arcs,
    _trace, _waves, bass_attacks, legato_letters, drop_ghost_slides, ending_bracket, hooked_bends, lift_bends, loose_exits, mark_arcs, palm_spans, repeat_signs, staccato_dots, staff_attacks, vibratos,
)


def tab_staff(record: dict) -> TabStaff | None:
    """Extract the TAB staff lines (the non-standard-notation group of 4, 5, 6, or 7 lines) from a measures.json record."""
    top = float(record["staff_top"])
    lines = [top + float(value) for value in record["lines"]]
    start = 0
    for item in record["layout"]:
        count = int(item[0])
        group = lines[start : start + count]
        start += count
        # Use the explicit type tag in layout when present (5-string TAB also has 5 lines);
        # legacy jobs omit it, so treat 4-, 6-, or 7-line groups as TAB.
        is_tab = item[2] == "tab" if len(item) > 2 else count in (4, 6, 7)
        if is_tab and count >= 4:
            return TabStaff(lines=tuple(group), spacing=(group[-1] - group[0]) / (count - 1))
    return None


def _digit_height(found: list[int], spacing: float) -> float:
    """Estimate digit height for this measure using only tall components; many split slashes or fragments would otherwise pull the median down."""
    heights = np.array(found, float)
    heights = heights[heights >= 0.6 * np.percentile(heights, 90)]
    # Half-slashes can reach ~70% of digit height and pull down the median in sparse measures,
    # making normal '1' glyphs look overly tall and get mistaken for parentheses. If at least half
    # of the components reach 80% height and share a uniform height (digits rather than stray tall
    # background blobs), restrict to those.
    full = heights[heights >= 0.8 * np.percentile(heights, 90)]
    if 2 <= full.size < heights.size <= 2 * full.size and full.max() <= min(1.15 * full.min(), 1.25 * spacing):
        heights = full
    return float(np.median(heights))


def read_frets(
    image: np.ndarray,
    staff: TabStaff,
    bank: Bank | None = None,
    bars: tuple[int, int] | None = None,
) -> list[FretNote]:
    """Detect fret numbers on string lines. `image` is a grayscale black-on-white measure image; `bars` holds left/right barline x-coordinates."""
    bank = bank or tab_bank()
    spacing = staff.spacing
    region, lines, size = _glyph_region(image, staff)
    glyphs = _glyphs(region, lines, spacing, size)
    if bars is not None:
        # Short vertical stubs left between string lines after erasing barlines hug the barline and get misread as '1'.
        reach = 0.35 * spacing
        glyphs = [
            glyph
            for glyph in glyphs
            # Keep slashes right next to the barline (slide-in to the first note of the measure).
            if not any(glyph.x0 - reach <= bar <= glyph.x1 + reach for bar in bars) or (glyph.width >= 0.3 * spacing and _single_stroke(glyph) and _slash_direction(glyph))
        ]
    if not glyphs:
        return []
    # Rejoin split slash halves before measuring digit height, otherwise slash fragments pull the height down in sparse measures.
    tall = float(np.percentile([glyph.height for glyph in glyphs], 90))
    rows = [_join_slash(sorted((glyph for glyph in glyphs if glyph.string == string), key=lambda glyph: glyph.x0), tall) for string in range(staff.strings)]
    heights = [glyph.height for glyph in glyphs if not 0 <= glyph.string < staff.strings] + [glyph.height for row in rows for glyph in row]
    # Components >30% taller than the string spacing are non-digits (rests, slur fragments cut by string lines)
    # and would inflate digit height in sparse measures; prefer components close to a single glyph height when present.
    typical = _digit_height([height for height in heights if 0.6 * size <= height <= 1.3 * size] or heights, size)
    notes: list[FretNote] = []
    lasts: list[FretNote] = []
    for string, row in enumerate(rows):
        found: list[FretNote] = []
        lone: list[tuple[_Glyph, str]] = []
        for group in _groups(row, typical, region, lines[string], bool(staff.size)):
            read = _read_group(group, region, string, bank, typical)
            # The end of an arc or its two legs cut off by a string line cross like an 'X', but even a small one is larger, above all if its shape alone tells it (score 0.6).
            least = min(0.6 * spacing, 0.8 * typical)
            read = [note for note in read if not note.dead or any(max(glyph.width, glyph.height) >= (0.5 * spacing if note.score > 0.6 else least) for glyph in group if glyph.x0 <= note.x <= glyph.x1)]
            # No digits read, only 1–2 consistently sloped strokes (slashes are often split into upper/lower halves by a string line): a standalone slash.
            slashes = [_lone_slash(glyph, region, bank, typical) for glyph in group] if not read and len(group) <= 2 else []
            if slashes and slashes[0] is not None and all(slash == slashes[0] for slash in slashes):
                box = _Glyph(min(g.x0 for g in group), min(g.y0 for g in group), max(g.x1 for g in group), max(g.y1 for g in group), np.zeros((1, 1), bool), string)
                lone.append((box, slashes[0]))
            found.extend(read)
        _attach_slashes(found, lone, typical)
        # Note after a slash fell into the next group (slightly wider gap): if within 1.2 glyph widths of the slash, treat as a between-note slide.
        ordered = sorted(found, key=lambda note: note.x)
        for first, second in zip(ordered, ordered[1:]):
            if second.paren and not first.dead and second.fret == first.fret:
                # Held, not slid: the strokes in between are the two ends of a tie arc.
                first.slide, first.slide_x, first.slide_next, first.legato, second.slide_in = None, None, False, False, None
            elif first.slide and not first.slide_next and first.slide_x is not None and second.left - first.slide_x <= 1.2 * typical:
                first.slide_next = True
            elif first.slide is None and second.slide_in is not None and second.left - first.right <= 2.0 * typical:
                # The slash grouped with the following digit (slightly farther from the preceding digit): wedged between two adjacent notes, so it connects them.
                first.slide, first.slide_x, first.slide_next = second.slide_in, (first.right + second.left) / 2.0, True
                second.slide_in = None
            elif not first.slide_next:
                # Check even if the first note already has a slash: a very flat long slash can have only its left end captured (looking like slide-out)
                # or only its right end captured (looking like slide-in on the next note).
                _between_slide(image, staff, first, second)
                if first.slide_next:
                    second.slide_in = None
        lasts += ordered[-1:]
        # Quarter rests and stem tips printed inside TAB are similar in height to large digits and weakly match '1' or '7' (~0.6);
        # true large '1' and '7' digits score above 0.8.
        notes.extend(note for note in found if not (staff.size and note.fret in (1, 7) and note.score < 0.7))
    # Slash extending from the last note all the way to the barline: legato slide into the next measure
    # (close to the string line, so glyph extraction erased it as part of the string).
    # Check even if a slash is already attached (a long slash may only have its left stub detected as a slide-out).
    # Require a slash within 2 spacings before the barline; wavy marks after a dead note are pick scrapes, not slides.
    # With a later note on another string it is no slide: that note's tie arc runs along this string.
    for last in lasts if bars is not None else ():
        if not any(note.left > last.right for note in notes) and (
            last.slide is None
            or (not last.legato and not last.dead and _flat_slash(image, staff, last.string, int(bars[-1] - 2 * spacing), bars[-1] - 2) is not None)
        ):
            _exit_slide(image, staff, last, bars[-1])
    return sorted(notes, key=lambda note: (note.x, note.string))


def _groups(row: list[_Glyph], typical: float, region: np.ndarray, line: float, large: bool = False) -> list[list[_Glyph]]:
    """Group horizontally adjacent glyphs on the same string into one fret number (e.g., 10, 12, 17), including parentheses.

    Monospace '1' glyphs are narrow with wide side bearings so edge gaps look large: also merge
    glyphs whose center distance is under 1.15 glyph heights when no string line is visible between
    them (a single white-backed fret number). Centers are measured on the digit body, excluding any
    flat slash stub trailing a '2'.
    `large`: for scores whose digits exceed string spacing (TabStaff.size), adjacent notes can be
    only 0.3–0.4 glyph heights apart at the edges, so require center distance < 0.8 glyph heights
    to merge (two-digit numbers measure 0.6–0.7 vs. >0.9 for separate notes).
    """
    groups: list[list[_Glyph]] = []
    for glyph in row:
        if groups:
            last = groups[-1][-1]
            near = glyph.x0 - last.x1 <= 0.55 * typical and not (large and glyph.x0 + glyph.x1 - last.x0 - last.x1 > 1.6 * typical)
            left, right = (_without_tails(item, typical) or item for item in (last, glyph))
            if not near and not large and min(last.width, glyph.width) <= 0.35 * typical and (right.x0 + right.x1 - left.x0 - left.x1) / 2.0 <= 1.15 * typical:
                row_y = int(round(line))
                near = bool((region[max(0, row_y - 2) : row_y + 3, last.x1 + 1 : glyph.x0 - 1].max(axis=0) < 60).mean() > 0.7)
            if near:
                groups[-1].append(glyph)
                continue
        groups.append([glyph])
    return groups


def _read_group(
    group: list[_Glyph],
    region: np.ndarray,
    string: int,
    bank: Bank,
    typical: float | None = None,
) -> list[FretNote]:
    """Recognize a group of adjacent glyphs, split into notes at slide slashes, and strip parentheses.

    Unrecognized glyphs or letters (e.g. the TAB clef) invalidate only their own segment,
    without affecting notes on the other side of a slash.
    """
    read: list[tuple[_Glyph, str | None, float, np.ndarray]] = []
    # Digits touching a slur/tie arc: extending right -> "start" (H/P onset), extending left -> "stop".
    arcs: dict[int, str] = {}
    joined: set[float] = set()  # Center x of slashes wedged between two digits.
    for glyph in group:
        # 1–2 px slivers (slashes, leftover string-line edges) are not glyphs and must not split "11" into two "1"s.
        if typical and glyph.width < 0.15 * typical:
            continue
        # Fragment already merged into the previous digit.
        if read and read[-1][0].x0 <= glyph.x0 and glyph.x1 <= read[-1][0].x1 and glyph is not read[-1][0]:
            continue
        # A narrow piece mostly overlapping a wider glyph in the same group is a detached stroke of that glyph (e.g. X, 0), not a slash or separate digit.
        # A parenthesis with a tie arc hanging from it is taller than any digit and reaches under the digit before it.
        if any(
            other is not glyph and other.width > glyph.width and not (typical and other.height > 1.5 * typical) and min(glyph.x1, other.x1) - max(glyph.x0, other.x0) >= 0.6 * glyph.width
            for other in group
        ):
            continue
        # A short slash much shorter than digits wedged between two digits is a slide (Guitar Pro draws them very short, often misread as '7').
        # A slash between distant notes is long and flat: any single stroke wider than it is tall is not a digit.
        flat = typical and 0.4 * typical <= glyph.height < min(typical, glyph.width / 1.3) and _single_stroke(glyph)
        slash = _slash_direction(glyph) if typical and (flat or (glyph.height < 0.7 * typical and glyph.width < 1.6 * typical)) else None
        if slash is not None:
            read.append((glyph, slash, 0.0, np.zeros((20, 12), np.float32)))
            continue
        label, score, canvas = _read_glyph(glyph, region, bank)
        if glyph.stray and label in (None, "1", "7"):
            read.append((glyph, None, score, canvas))  # The end of an arc or slide: no digit to look for
            continue
        # Two digits touching: wider than one digit is tall, or nearly so if they are narrow and read as nothing ("11"), but no taller. Together they may pass for a letter ("13" for 'B').
        pair = _split_pair(glyph, region, bank, typical) if typical and not (label or "").isdigit() and label not in ("x", "X") and glyph.width >= (0.8 if label is None else 1.0) * typical and 0.85 * typical <= glyph.height <= 1.2 * typical else None
        if pair is not None:
            read.extend(pair)
            continue
        whole = _mend(glyph, region, typical) if typical and (label is None or score < 0.8) else None
        if whole is not None:
            whole_label, whole_score, whole_canvas = _read_glyph(whole, region, bank)
            if whole_label is not None and whole_label.isdigit() and whole_score >= 0.75 and whole_score > score:
                # Remove left-half fragments that were already read separately and are now merged in.
                while read and whole.x0 <= read[-1][0].x0 and read[-1][0].x1 <= whole.x1:
                    read.pop()
                read.append((whole, whole_label, whole_score, whole_canvas))
                continue
        # A hammer-on or pull-off arc lying between two digits, or half of one (no digit is wider than tall), is no number.
        body = _without_tails(glyph, typical) or glyph
        if label is not None and label.isdigit() and (body.width > 1.3 * body.height or typical and _arcs(glyph.mask, -1, typical, min_width=0.9)):
            label = None
        # A half-slash crossed by a string line can resemble 'X'; reject low-confidence 'X' without two crossing diagonals.
        if label in ("x", "X") and score < 0.7 and not _looks_like_x(glyph):
            label = None
        # When a song-adapted '7' template degrades to a single diagonal, slashes can match '7' with high confidence: real '7' has a top bar, a slash does not.
        if label == "7" and typical and glyph.height < 1.15 * typical and not _top_bar(glyph):
            slash = _slash_direction(glyph) if _single_stroke(glyph) else None
            if slash is not None:
                read.append((glyph, slash, 0.0, np.zeros((20, 12), np.float32)))
                continue
        # A slash fused with an adjacent digit ("6\\", "/1") can look like a single slash as a whole; try splitting out a full digit first so the note is not lost.
        if typical and glyph.width > 0.7 * typical and glyph.height <= 1.2 * typical and (label is None or score < 0.7) and not _looks_like_x(glyph):
            pair = _split_slash(glyph, region, bank, 0.85 * typical)
            if pair is not None:
                # Slash attached to the following digit while immediately preceded by another digit ("6/10"): between-note slide, not a slide-out.
                if pair[0][1] in ("/", "\\") and read and (read[-1][1] or "").isdigit():
                    joined.add((pair[0][0].x0 + pair[0][0].x1) / 2.0)
                read.extend(pair)
                continue
        # Slide-out slashes trailing a digit ("\\", "/") are about digit height; if it is not a confident digit and looks like a slash, treat it as one.
        # Dead-note 'X' also consists of diagonal strokes, so skip glyphs recognized as 'X'.
        if typical and glyph.height < 1.15 * typical and glyph.width < 1.6 * typical and label not in ("x", "X") and (label is None or score < 0.7):
            slash = _slash_direction(glyph) if _single_stroke(glyph) or _thick_stroke(glyph, typical) and not _top_bar(glyph) else None
            if slash is not None:
                read.append((glyph, slash, 0.0, np.zeros((20, 12), np.float32)))
                continue
        if label is None and glyph.trimmed is not None and glyph.trimmed is not glyph and glyph.trimmed.height >= 0.5 * typical:
            label, score, canvas = _read_glyph(glyph.trimmed, region, bank)
        if (label is None or label.isdigit() and score < 0.75) and typical and glyph.height > 1.25 * typical:
            # H/P slur arc touches a digit from above, merging into a tall blob: keep only the lower digit-height slice and re-read.
            # If the whole blob already weakly matched a digit, require a much stronger score before replacing it.
            cut = _below_arc(glyph, typical)
            if cut is not None:
                cut_label, cut_score, cut_canvas = _read_glyph(cut, region, bank)
                if cut_label is not None and cut_label.isdigit() and (label is None or cut_score >= max(0.85, score + 0.1)):
                    # If the cut digit itself scores poorly, it is likely background clutter rather than a real arc;
                    # if the whole blob already matched a digit, it only grazed an arc tip so the arc direction is unreliable.
                    if label is None and cut_score >= 0.7:
                        arcs[id(cut)] = _arc_side(glyph, cut)
                    glyph, label, score, canvas = cut, cut_label, cut_score, cut_canvas
        # Blob is wider than half its height: neither parentheses nor '1' are that wide (a detached arc end below '4' can otherwise read as '1').
        wide = glyph.width > 0.5 * glyph.height
        if label in ("(", ")", "1") and typical and (wide or glyph.height >= 1.15 * typical):
            # A '1' in a two-digit number overlapping a slash on the string below can fuse across 1–2 blank rows into a tall blob misread as a parenthesis;
            # if the largest ink component is itself a confident digit, use it.
            main = _largest_part(glyph)
            if main is not None and (0.7 if wide else 0.85) * typical <= main.height < 0.85 * glyph.height:
                main_label, main_score, main_canvas = _read_glyph(main, region, bank)
                if main_label is not None and main_label.isdigit() and main_score >= (0.7 if wide and main_label != "1" else 0.85):
                    glyph, label, score, canvas = main, main_label, main_score, main_canvas
        if label in ("(", ")", "1") and typical and glyph.height > 1.5 * typical:
            # Parentheses are only ~30% taller than digits; blobs >1.5x digit height are a '1' fused with a lower arc (tie, sl.) or string stub,
            # which templates misread as a parenthesis or '1' (later promoted to a faint parenthesis). Keep the top digit-height slice if it reads cleanly.
            cut = _below_arc(glyph, typical, upper=True)
            if cut is not None:
                cut_label, cut_score, cut_canvas = _read_glyph(cut, region, bank)
                if cut_label is not None and cut_label.isdigit() and cut_score >= 0.7:
                    glyph, label, score, canvas = cut, cut_label, cut_score, cut_canvas
        if label is None and typical and glyph.width > (0.9 if score >= 0.8 else 0.7) * typical:
            # Slash fused with a digit ("\2", "5/"): split vertically if one half is a slash and the other reads as a digit.
            pair = _split_slash(glyph, region, bank) if glyph.width > 0.9 * typical else None
            if pair is not None:
                read.extend(pair)
                continue
            cut_digit = _cut_digit(glyph, region, bank, typical)
            if cut_digit is not None:
                read.append(cut_digit)
                continue
            # Slash cutting diagonally through the following digit ("(5)\2"): cannot isolate a readable digit,
            # but immediately after a note with a full slash on its left half, attach the slash to the previous note
            # and leave the remainder unreadable (to be filled from the standard staff notehead if present).
            previous = read[-1][1] if read else None
            prefix = _slash_prefix(glyph, typical) if glyph.width > 0.9 * typical and previous is not None and (previous.isdigit() or previous == ")") else None
            if prefix is not None:
                read.append(prefix)
                read.append((glyph, None, score, canvas))
                continue
        body = _without_tails(glyph, typical) if label is None and typical and glyph.width >= 0.85 * typical else None
        if body is not None and body.height >= 0.85 * typical:
            body_label, body_score, body_canvas = _read_glyph(body, region, bank)
            if body_label is not None and body_label.isdigit() and body_score >= 0.7:
                glyph, label, score, canvas = body, body_label, body_score, body_canvas
        if label is None and _looks_like_x(glyph):
            # Dead-note 'X' crossed by a string line varies in stroke thickness and fails templates; detect by shape (two crossing diagonals).
            label, score = "X", 0.6
        if label is None and typical and glyph.width > 1.1 * typical:
            crossed = _x_beside(glyph, region, bank, typical)
            if crossed is not None:
                glyph, label, score, canvas = crossed
        if label is None:
            # Digit fused with a trailing slide line or string stub: re-read only the largest connected ink component.
            # Reject pieces shorter than half a digit height (a split right parenthesis leaves a '1'-like stub that would turn "(2)" into 21).
            main = _largest_part(glyph)
            if main is not None and main.height >= 0.5 * typical:
                main_label, main_score, main_canvas = _read_glyph(main, region, bank)
                # A short '1' is a slash fragment.
                if main_label is not None and main_label.isdigit() and not (main_label == "1" and main.height < 0.85 * typical):
                    glyph, label, score, canvas = main, main_label, main_score, main_canvas
        if label is None and bank is not tab_bank():
            # If the song-adapted bank has an ambiguous near-tie (e.g. a rare glyph), fall back to the generic bank.
            label, score, canvas = _read_glyph(glyph, region, tab_bank())
        # Low-confidence '1' or short (<80% height) '7' may be a rest, arc, or stem fragment sliced by a string line.
        scrap = typical and score < 0.8 and (label == "1" or label == "7" and glyph.height < 0.8 * typical)
        if label == "7" and _looks_like_rest(glyph) or scrap and _in_symbol(glyph, region, typical):
            label = "rest"
        read.append((glyph, label, score, canvas))
    # Faint parentheses are often misread as '1': a '1' notably taller than normal digits and adjacent to a digit is '(' on the left or ')' on the right.
    # Templates also frequently swap '(' and ')'; orient them by stroke curvature when detectable.
    if typical:
        brackets = [glyph.height for glyph, label, _score, _canvas in read if label in ("(", ")")]
        for index, (glyph, label, score, canvas) in enumerate(read):
            digits = [read[other][0].height for other in (index - 1, index + 1) if 0 <= other < len(read) and (read[other][1] or "").isdigit()]
            # When a measure only contains a single "(5)", `typical` comes from the parentheses; match the paired parenthesis height above adjacent digits.
            pair = bool(brackets and digits) and glyph.height >= max(0.9 * max(brackets), 1.15 * max(digits))
            tall_one = label == "1" and (glyph.height >= 1.15 * typical or pair)
            # Parentheses stacked in a chord lose their tips where they touch, and run on over the next string like a symbol.
            clipped = label in (None, "rest") and bool(digits) and 0.95 * typical <= glyph.height and glyph.width <= 0.45 * glyph.height
            if label not in ("(", ")") and not tall_one and not clipped:
                continue
            after = read[index + 1][1] if index + 1 < len(read) else None
            before = read[index - 1][1] if index else None
            # A tall '1' can only be a parenthesis when next to a digit, parenthesis, or unreadable blob (parenthesized digits are often very faint).
            neighbours = [read[other][1] for other in (index - 1, index + 1) if 0 <= other < len(read)]
            beside = any(item is None or item.isdigit() or item in ("(", ")") for item in neighbours)
            side = _paren_side(glyph, typical, 0.06 if clipped else 0.1) if label != "1" or beside else None
            if side is not None:
                read[index] = (glyph, side, score, canvas)
            elif label != "1" and len(read) == 1 and glyph.height <= 1.1 * typical and not _in_symbol(glyph, region, typical):
                # Parentheses never stand alone and are taller and curved; a straight vertical stroke at digit height is a wide-footed '1'.
                read[index] = (glyph, "1", score, canvas)
            elif tall_one and after is not None and after.isdigit():
                read[index] = (glyph, "(", score, canvas)
            elif tall_one and before is not None and before.isdigit():
                read[index] = (glyph, ")", score, canvas)
        # An unreadable blob bracketed by '(' and ')' must be a fret number; re-classify with a relaxed threshold.
        for index in range(1, len(read) - 1):
            glyph, label, score, canvas = read[index]
            if label is None and read[index - 1][1] == "(" and read[index + 1][1] == ")":
                digit, digit_score, _margin = classify(canvas, bank, narrow=_narrow(glyph))
                if digit is not None and digit.isdigit() and digit_score >= 0.5:
                    read[index] = (glyph, digit, digit_score, canvas)
    # Digits in one number share the same height; a '1' >20% shorter than the following digit is a steep slide slash (e.g. grace-note "4/6").
    for index, (glyph, label, score, canvas) in enumerate(read[:-1]):
        following = read[index + 1]
        if label == "1" and (following[1] or "").isdigit() and glyph.height < 0.8 * following[0].height:
            slash = _slash_direction(glyph)
            if slash is not None:
                read[index] = (glyph, slash, 0.0, canvas)
    segments, slides, leading = _segments(read)
    split_segments: list[list[tuple[_Glyph, str | None, float, np.ndarray]]] = []
    split_slides: list[tuple[str, float] | None] = []
    graces: list[_Glyph] = []
    for segment, slide in zip(segments, slides):
        pieces = _split_run(segment)
        split_segments.extend(pieces)
        split_slides.extend([None] * (len(pieces) - 1) + [slide])
        if len(pieces) == 2 == len(segment):
            first, second = segment[0][0], segment[1][0]
            if (second.x0 + second.x1 - first.x0 - first.x1) / 2.0 < max(first.height, second.height):
                graces.append(first)
    segments, slides = split_segments, split_slides
    notes: list[FretNote] = []
    for index, segment in enumerate(segments):
        note = _segment_note(segment, string)
        if note is None:
            continue
        # Slash following this note: connects to the next note if one follows, otherwise slide-out.
        if slides[index] is not None:
            note.slide, note.slide_x = slides[index]
            note.legato = note.slide_x in joined
        note.arc = next((arcs[id(item[0])] for item in segment if id(item[0]) in arcs), None)
        digits = [item[:2] for item in segment if item[1] is not None and item[1].isdigit()]
        # Exclude parenthesized tied notes (parentheses inflate height) and 1–2 px slivers (barline/string fragments).
        # True grace-note digits scale down proportionally (aspect ratio >= 1.4, or >= 1.15 with width < 0.6*typical for bold '4');
        # ordinary digits clipped by a string line or playhead lose height without narrowing.
        # Soft edges add a row: a slightly taller digit still counts when it is clearly narrow ('1' always is).
        note.small = bool(
            typical
            and digits
            and not note.paren
            and all(
                glyph.height < (0.85 if label != "1" and glyph.width < 0.6 * typical else 0.8) * typical
                and glyph.width >= max(3, int(0.2 * typical))
                and (glyph.height >= 1.3 * glyph.width or 1.15 * glyph.width <= glyph.height and glyph.width < 0.6 * typical)
                for glyph, label in digits
            )
        ) or any(glyph is grace for glyph, _label in digits for grace in graces)
        # Erasing stems takes the straight middle of a parenthesis with it and leaves an upright sliver on either side of the number.
        posts = [glyph for glyph in group if typical and glyph.width < 0.15 * typical and glyph.height >= 0.75 * typical]
        if any(0 <= note.left - post.x1 <= 0.35 * typical for post in posts) and any(0 <= post.x0 - note.right <= 0.35 * typical for post in posts):
            note.paren = True
        if not notes:
            note.slide_in = leading
        notes.append(note)
    for note in notes[:-1]:
        note.slide_next = note.slide is not None
    return notes


def onsets(notes: list[FretNote], spacing: float) -> list[Onset]:
    """Group notes within half a staff space horizontally on distinct strings into simultaneous chord onsets."""
    groups: list[Onset] = []
    # A grace digit squeezed against its main digit stands hardly left of the chord it leads into.
    graces = {id(note) for note in notes if note.small and any(not item.small and item.string == note.string and 0 < item.x - note.x <= spacing for item in notes)}
    for note in sorted(notes, key=lambda item: (id(item) not in graces, item.x)):
        if groups:
            last = groups[-1]
            if abs(note.x - last.x) <= 0.5 * spacing and all(item.string != note.string for item in last.notes) and (id(note) in graces) == (id(last.notes[0]) in graces):
                last.notes.append(note)
                last.x = float(np.mean([item.x for item in last.notes]))
                continue
        groups.append(Onset(x=note.x, notes=[note]))
    for group in groups:
        group.notes.sort(key=lambda item: item.string)
    return sorted(groups, key=lambda group: group.x)


def vote_frets(readings: list[list[FretNote]], spacing: float) -> list[FretNote]:
    """Read the same measure across multiple video frames and vote by position.

    Readings on the same string within 0.6 staff spaces belong to one note; keep a note only if
    detected in at least half of the frames (filtering single-frame missing strokes and background
    fragments). Fret value is chosen by confidence-weighted voting; parentheses and slides by majority.
    """
    if len(readings) <= 1:
        return list(readings[0]) if readings else []
    pooled = sorted(
        ((frame, note) for frame, notes in enumerate(readings) for note in notes),
        key=lambda item: (item[1].string, item[1].x),
    )
    clusters: list[list[tuple[int, FretNote]]] = []
    for frame, note in pooled:
        if clusters:
            last = clusters[-1]
            centre = float(np.median([item.x for _f, item in last]))
            # One frame holding both a grace note and its main note a digit apart: two notes, not two readings of one.
            both = any(other == frame and item.small and not note.small for other, item in last)
            if last[0][1].string == note.string and abs(note.x - centre) <= 0.6 * spacing and not both:
                last.append((frame, note))
                continue
        clusters.append([(frame, note)])
    voted: list[FretNote] = []
    for cluster in clusters:
        frames = {frame for frame, _note in cluster}
        # Require at least half of the frames; with only 2 frames and 1 hit, demand high confidence (thin background verticals often read as '1' in one frame).
        if len(frames) * 2 < len(readings):
            continue
        if len(readings) == 2 and len(frames) == 1 and max(note.score for _f, note in cluster) < 0.8:
            continue
        weights: dict[int, float] = {}
        for _frame, note in cluster:
            weights[note.fret] = weights.get(note.fret, 0.0) + max(note.score, 0.3)
        fret = max(weights, key=lambda value: weights[value])
        members = [note for _frame, note in cluster if note.fret == fret]
        best = max(members, key=lambda note: note.score)
        paren = sum(note.paren for _f, note in cluster) * 2 > len(cluster)
        slides = [note.slide for _f, note in cluster if note.slide]
        slide = max(slides, key=slides.count) if len(slides) * 2 >= len(cluster) else None
        slide_next = slide is not None and sum(note.slide_next for _f, note in cluster) * 2 >= len(cluster)
        ins = [note.slide_in for _f, note in cluster if note.slide_in]
        slide_in = max(ins, key=ins.count) if len(ins) * 2 >= len(cluster) else None
        small = sum(note.small for _f, note in cluster) * 2 > len(cluster)
        arcs = [note.arc for _f, note in cluster if note.arc]
        arc = max(arcs, key=arcs.count) if len(arcs) * 2 >= len(cluster) else None
        dead = sum(note.dead for _f, note in cluster) * 2 > len(cluster)
        voted.append(
            FretNote(
                string=best.string,
                fret=fret,
                x=float(np.median([note.x for note in members])),
                left=best.left,
                right=best.right,
                score=best.score,
                paren=paren,
                slide=slide,
                slide_next=slide_next,
                slide_in=slide_in,
                slide_x=float(np.median([note.slide_x for _f, note in cluster if note.slide_x is not None])) if slide and any(note.slide_x is not None for _f, note in cluster) else None,
                dead=dead,
                arc=arc,
                small=small,
                legato=sum(note.legato for _f, note in cluster) * 2 > len(cluster),
                slur_next=sum(note.slur_next for _f, note in cluster) * 2 > len(cluster),
                canvases=best.canvases,
                others=tuple(value for value in weights if value != fret),
                weak=len(frames) * 2 == len(readings),
                slide_weak=slide is not None and len(slides) * 2 == len(cluster),
            )
        )
    # If a slash sits directly on another note on the same string, it was a detached diagonal stroke of a '7', not a slide.
    for note in voted:
        if note.slide and note.slide_x is not None and any(
            other is not note and other.string == note.string and abs(other.x - note.slide_x) <= 0.35 * spacing for other in voted
        ):
            note.slide, note.slide_next, note.slide_x = None, False, None
    return sorted(voted, key=lambda note: (note.x, note.string))


def fill_frets(voted: list[FretNote], extra: list[FretNote], spacing: float, min_score: float = 0.7) -> list[FretNote]:
    """Fill in notes detected on the cleaned measure image that were missed by multi-frame voting (digits occluded by background art or the playhead in raw frames).

    Additive only: existing notes within 0.6 staff spaces on the same string are preserved,
    and low-confidence cleaned-image detections are skipped.
    """
    # Glyph sizes on cleaned images are inaccurate (lines were redrawn), so filled notes are not marked as grace notes.
    # If the filled note's slash coincides with a voted note on the same string, drop the spurious slash.
    def cleaned(note: FretNote) -> FretNote:
        fake = note.slide_x is not None and any(other.string == note.string and abs(other.x - note.slide_x) <= 0.6 * spacing for other in voted)
        if fake:
            return replace(note, small=False, slide=None, slide_next=False, slide_x=None)
        return replace(note, small=False)

    # When raw frames are covered by background artwork, textures can yield low-confidence '1's (~0.6) with a majority of frames,
    # or occlude one digit of a two-digit fret (reading only '1' from '10'). When the cleaned image is highly confident (>= 0.85)
    # at the same spot, replace weak voted hits or partial-digit matches falling inside its horizontal span.
    sure = [note for note in extra if note.score >= 0.85]
    replaced = [
        note
        for note in voted
        if any(
            other.string == note.string
            and other.left - 0.6 * spacing <= note.x <= other.right + 0.6 * spacing
            # Do not replace when the cleaned image split a two-digit fret into two single digits (redrawn lines widened the gap): require at least as many digits.
            and len(str(other.fret)) >= len(str(note.fret))
            and (note.score < 0.75 or (note.fret != other.fret and str(note.fret) in str(other.fret)))
            for other in sure
        )
    ]
    voted = [note for note in voted if note not in replaced]
    for note in voted:
        if note.slide_weak and any(
            other.string == note.string and other.fret == note.fret and abs(other.x - note.x) <= 0.6 * spacing and other.slide is None
            for other in extra
        ):
            note.slide, note.slide_next, note.slide_x = None, False, None
    # Notes detected in exactly half of the frames (1 of 2 frames) that cannot be confirmed with high confidence at the same fret on the cleaned image are likely background texture.
    voted = [
        note
        for note in voted
        if not note.weak
        or any(other.string == note.string and other.fret == note.fret and abs(other.x - note.x) <= 0.6 * spacing and other.score >= 0.85 for other in extra)
    ]
    added = [
        cleaned(note)
        for note in extra
        # Skip glyphs falling inside an existing two-digit fret (redrawn string lines can split a wide-tracked two-digit fret into two numbers).
        if note.score >= min_score
        and not any(other.string == note.string and (abs(other.x - note.x) <= 0.6 * spacing or other.left <= note.right and note.left <= other.right) for other in voted)
    ]
    # Conversely, if raw frames misread a following digit (e.g. diagonal stroke of '7') as a slash and the cleaned image recovered a note there, drop the slash.
    for note in voted:
        if note.slide and note.slide_x is not None and any(
            other.string == note.string and abs(other.x - note.slide_x) <= 0.35 * spacing for other in added
        ):
            note.slide, note.slide_next, note.slide_x = None, False, None
    return sorted(voted + added, key=lambda note: (note.x, note.string))

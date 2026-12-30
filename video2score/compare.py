"""Compare recognition output against ground truth (notation-software PDF or MusicXML) measure by measure.

`python -m video2score compare --job <id> --reference <pdf>` writes details to `<job>/compare.txt`.

Measures three criteria:
- Frets: longest common subsequence of time-ordered `"string:fret"` tokens per measure;
- Rhythm: exact match of per-measure duration sequences (rests prefixed with `r`);
- Notes: notes matching in both duration and fret.
Parenthesized tied notes are not counted as differences; trailing padding rests we insert on underfull measures are included in the comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from fractions import Fraction
from pathlib import Path

from video2score.reference import RefMeasure, read_reference
from video2score.tabscore import ScoreMeasure, ScoreNote, read_job


@dataclass
class Comparison:
    measures: int = 0
    matched: int = 0
    missing: list[int] = field(default_factory=list)
    extra: list[int] = field(default_factory=list)
    frets: int = 0
    frets_right: int = 0
    notes: int = 0
    notes_right: int = 0
    rhythm_exact: int = 0
    all_exact: int = 0
    lines: list[str] = field(default_factory=list)

    def summary(self) -> str:
        def rate(a: int, b: int) -> str:
            return f"{a}/{b}（{100 * a / b:.1f}%）" if b else "0/0"

        return "\n".join(
            [
                f"标准答案 {self.measures} 小节（不含合并休止），对上号的 {rate(self.matched, self.measures)}",
                f"品位 {rate(self.frets_right, self.frets)}",
                f"音（时值 + 品位都对）{rate(self.notes_right, self.notes)}",
                f"节奏整小节全对 {rate(self.rhythm_exact, self.matched)}，品位和节奏都全对 {rate(self.all_exact, self.matched)}",
                f"识别结果里缺的小节号：{_ranges(self.missing) or '无'}",
                f"识别结果里多出的小节号：{_ranges(self.extra) or '无'}",
            ]
        )


def compare(ours: list[ScoreMeasure], reference: list[RefMeasure]) -> Comparison:
    result = Comparison()
    mine: dict[int, ScoreMeasure] = {}
    for measure in _numbered(ours):
        mine.setdefault(measure.number, measure)
        # Expand multirest measures into individual whole-measure rests (MusicXML answers represent them bar by bar).
        for k in range(1, measure.rests_after + 1):
            mine.setdefault(measure.number + k, ScoreMeasure(measure.number + k, [ScoreNote(measure.meter, rest=True)], measure.meter, measure.strings))
    wanted = {measure.number for measure in reference if measure.count == 1}
    multirest = {n for measure in reference if measure.count > 1 for n in range(measure.number, measure.number + measure.count)}
    result.extra = sorted(n for n in mine if n not in wanted and n not in multirest)
    for ref in reference:
        if ref.count > 1:
            continue
        result.measures += 1
        ref_events = [_event_token(e.duration, e.rest, [(f.string, f.fret) for f in e.frets]) for e in ref.events]
        ref_frets = [f"{f.string}:{f.fret if f.fret is not None else 'x'}" for e in ref.events for f in sorted(e.frets, key=lambda f: f.string)]
        ref_notes = [token for token, e in zip(ref_events, ref.events) if not e.rest]
        result.frets += len(ref_frets)
        result.notes += len(ref_notes)
        measure = mine.get(ref.number)
        if measure is None:
            result.missing.append(ref.number)
            continue
        result.matched += 1
        our_events = [
            _event_token(n.duration, n.rest or not n.frets, [(f.string, None if f.dead else f.fret) for f in n.frets])
            for n in measure.notes
        ]
        our_frets = [
            f"{f.string}:{'x' if f.dead else f.fret}"
            for n in measure.notes
            if not n.rest
            for f in sorted(n.frets, key=lambda f: f.string)
        ]
        our_notes = [token for token, n in zip(our_events, measure.notes) if not (n.rest or not n.frets)]
        fret_hits = _lcs(ref_frets, our_frets)
        note_hits = _lcs(ref_notes, our_notes)
        result.frets_right += fret_hits
        result.notes_right += note_hits
        rhythm_same = [t.split("|")[0] for t in ref_events] == [t.split("|")[0] for t in our_events]
        result.rhythm_exact += rhythm_same
        exact = ref_events == our_events
        result.all_exact += exact
        if not exact:
            result.lines.append(
                f"第 {ref.number} 小节（PDF 第 {ref.page} 页）"
                + ("" if rhythm_same else " 节奏不同")
                + ("" if fret_hits == len(ref_frets) == len(our_frets) else " 品位不同")
                + f"\n  答案：{' '.join(ref_events)}\n  识别：{' '.join(our_events)}"
                + ("".join(f"\n  备注：{issue}" for issue in measure.issues))
            )
    return result


def _numbered(measures: list[ScoreMeasure]) -> list[ScoreMeasure]:
    """Fill missing measure numbers sequentially from the preceding measure (advancing past multirests);
    if leading measures lack numbers, count backward from the first detected number."""
    first = next((index for index, measure in enumerate(measures) if measure.number is not None), None)
    if first is not None:
        for index in range(first - 1, -1, -1):
            measures[index].number = max(1, measures[index + 1].number - 1 - measures[index].rests_after)
    last: int | None = None
    for measure in measures:
        if measure.number is None and last is not None:
            measure.number = last + 1
        if measure.number is not None:
            last = measure.number + measure.rests_after
    return [measure for measure in measures if measure.number is not None]


def _event_token(duration, rest: bool, frets: list[tuple[int, int | None]]) -> str:
    text = ("r" if rest else "") + str(duration)
    if rest:
        return text
    return text + "|" + "+".join(f"{s}:{f if f is not None else 'x'}" for s, f in sorted(frets))


def _lcs(a: list[str], b: list[str]) -> int:
    return sum(block.size for block in SequenceMatcher(a=a, b=b, autojunk=False).get_matching_blocks())


def _ranges(numbers: list[int]) -> str:
    parts: list[str] = []
    for n in sorted(numbers):
        if parts and "-" not in parts[-1].split(",")[-1] and int(parts[-1]) == n - 1:
            parts[-1] = f"{parts[-1]}-{n}"
        elif parts and "-" in parts[-1] and int(parts[-1].split("-")[1]) == n - 1:
            parts[-1] = f"{parts[-1].split('-')[0]}-{n}"
        else:
            parts.append(str(n))
    return ",".join(parts)


def run_compare(job_dir: Path, pdf: Path) -> Comparison:
    result = compare(read_job(job_dir), read_reference(pdf))
    text = result.summary() + "\n\n" + "\n\n".join(result.lines) + "\n"
    (job_dir / "compare.txt").write_text(text, encoding="utf-8")
    return result


@dataclass
class Structure:
    """Content-aligned structural diff: missing measures, extra measures, and how many extras are adjacent duplicates."""

    expected: int = 0
    ours: int = 0
    missing: list[int] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)
    duplicates: int = 0
    # Trailing extra bars identical to the last matched bar (video looped the final sustained measure), equivalent to the reference.
    tail_repeats: int = 0

    def summary(self) -> str:
        return (
            f"原谱 {self.expected} 小节，拼出 {self.ours} 小节；"
            f"丢了 {len(self.missing)} 个：{_ranges(self.missing) or '无'}；"
            f"多出 {len(self.extra)} 个（其中 {self.duplicates} 个是和邻格一样的重复）"
            + (f"：{'，'.join(self.extra[:12])}" if self.extra else "")
            + (f"；结尾另有 {self.tail_repeats} 格重复最后一小节（等效）" if self.tail_repeats else "")
        )


def align_structure(ours: list[ScoreMeasure], reference: list[RefMeasure]) -> Structure:
    """Align reference and recognized measure sequences by content (allowing insertions and deletions).

    Because printed measure numbers may be misread, similarity relies primarily on time-ordered `"string:fret"`
    sequences per measure with a small bonus for matching measure numbers. Multirests are expanded into empty bars.
    Finds the highest-scoring global alignment via dynamic programming.
    """
    ref_units: list[tuple[int, list[str]]] = []
    for measure in reference:
        if measure.count > 1:
            ref_units.extend((measure.number + k, []) for k in range(measure.count))
        else:
            tokens = [f"{f.string}:{f.fret if f.fret is not None else 'x'}" for e in measure.events for f in sorted(e.frets, key=lambda f: f.string)]
            ref_units.append((measure.number, tokens))
    our_units: list[tuple[int | None, list[str]]] = []
    for measure in ours:
        tokens = [
            f"{f.string}:{'x' if f.dead else f.fret}"
            for n in measure.notes
            if not n.rest
            for f in sorted(n.frets, key=lambda f: f.string)
        ]
        our_units.append((measure.number, tokens))
        our_units.extend(
            ((measure.number + k + 1) if measure.number is not None else None, []) for k in range(measure.rests_after)
        )

    def similarity(a: tuple[int | None, list[str]], b: tuple[int | None, list[str]]) -> float:
        if not a[1] and not b[1]:
            value = 0.8
        elif not a[1] or not b[1]:
            value = 0.0
        else:
            value = 2.0 * _lcs(a[1], b[1]) / (len(a[1]) + len(b[1]))
        if a[0] is not None and a[0] == b[0]:
            value += 0.3
        return value

    gap = 0.35
    n, m = len(ref_units), len(our_units)
    score = [[0.0] * (m + 1) for _ in range(n + 1)]
    move = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        score[i][0], move[i][0] = -gap * i, "up"
    for j in range(1, m + 1):
        score[0][j], move[0][j] = -gap * j, "left"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            options = (
                # Prefer one deletion + one insertion (-0.7) over pairing two completely dissimilar bars (score 0).
                (score[i - 1][j - 1] + similarity(ref_units[i - 1], our_units[j - 1]) - 0.8, "diag"),
                (score[i - 1][j] - gap, "up"),
                (score[i][j - 1] - gap, "left"),
            )
            score[i][j], move[i][j] = max(options)
    result = Structure(expected=n, ours=m)
    i, j = n, m
    extra_units: list[int] = []
    paired: dict[int, int] = {}
    while i > 0 or j > 0:
        step = move[i][j]
        if step == "diag":
            paired[j - 1] = i - 1
            i, j = i - 1, j - 1
        elif step == "up":
            result.missing.append(ref_units[i - 1][0])
            i -= 1
        else:
            extra_units.append(j - 1)
            j -= 1
    result.missing.sort()
    # Contiguous extra bars at the end identical to the last matched measure: video repeated the final sustained bar, not a true extra.
    trailing = sorted(extra_units)
    matched_last = max(paired, default=None)
    while (
        trailing
        and trailing[-1] == m - 1 - result.tail_repeats
        and matched_last is not None
        and paired[matched_last] == n - 1
        and trailing[-1] > matched_last
        and our_units[trailing[-1]][1] == our_units[matched_last][1]
    ):
        trailing.pop()
        result.tail_repeats += 1
    for index in trailing:
        unit = our_units[index]
        neighbours = [our_units[k] for k in (index - 1, index + 1) if 0 <= k < m]
        duplicate = bool(unit[1]) and any(unit[1] == other[1] for other in neighbours)
        result.duplicates += duplicate
        result.extra.append(f"第 {index + 1} 格（号 {unit[0] if unit[0] is not None else '?'}）" + ("重复" if duplicate else ""))
    return result


# Technique keys mapped to report labels; ties and slides count only their start events.
_MARK_NAMES = {
    "tie-start": "延音线",
    "slide-start": "滑音（两音之间）",
    "scoop": "滑入",
    "doit": "向上滑出",
    "falloff": "向下滑出",
    "hammer": "击弦",
    "pull": "勾弦",
    "staccato": "跳音",
    "accent": "重音（>）",
    "strong-accent": "重音（^）",
    "grace": "装饰音",
    "dead": "闷音",
    "slap": "拍弦",
    "pop": "勾弦（pop）",
    "palm": "闷音（P.M.）",
    "bend-0.5": "推弦 0.5",
    "bend-1": "推弦 1",
    "bend-1.5": "推弦 1.5",
    "bend-2": "推弦 2",
    "vibrato": "揉弦",
    "fermata": "延长记号",
}


@dataclass
class XmlComparison:
    """Item-by-item comparison between exported MusicXML and reference MusicXML: core notes/rhythm, techniques, and score markings."""

    core: Comparison = field(default_factory=Comparison)
    # Technique key -> [true positives, false negatives, false positives]
    marks: dict[str, list[int]] = field(default_factory=dict)
    tuning: tuple[tuple[int, ...] | None, tuple[int, ...] | None] = (None, None)
    keys: list[int] = field(default_factory=lambda: [0, 0])  # [matched, total]
    meters: list[int] = field(default_factory=lambda: [0, 0])
    tempo: tuple[float | None, float | None] = (None, None)
    repeats: list[int] = field(default_factory=lambda: [0, 0, 0])  # Repeat barlines (with count): [hit, miss, extra]

    def summary(self) -> str:
        lines = [self.core.summary()]
        tuning_ok = "对" if self.tuning[0] == self.tuning[1] else f"不对（我们 {self.tuning[0]}，答案 {self.tuning[1]}）"
        ours, answer = self.tempo
        if ours == answer:
            tempo_ok = "对"
        elif ours is not None and answer is not None and abs(ours - answer) <= 2:
            # When tempo is not printed in the video and estimated from duration, within +-2 BPM counts as approximate match.
            tempo_ok = f"约对（我们 {ours:g}，答案 {answer:g}）"
        else:
            tempo_ok = f"不对（我们 {ours}，答案 {answer}）"
        lines.append(f"调弦{tuning_ok}；速度{tempo_ok}；调号 {self.keys[0]}/{self.keys[1]} 小节对；拍号 {self.meters[0]}/{self.meters[1]} 小节对")
        parts = []
        for name, label in _MARK_NAMES.items():
            hit, miss, false = self.marks.get(name, [0, 0, 0])
            if hit or miss or false:
                parts.append(f"{label} {hit}/{hit + miss}" + (f"（多 {false}）" if false else ""))
        lines.append("技巧（找到/答案里有）：" + ("，".join(parts) or "无"))
        hit, miss, false = self.repeats
        if hit or miss or false:
            lines.append(f"反复线（找到/答案里有）：{hit}/{hit + miss}" + (f"（多 {false}）" if false else ""))
        return "\n".join(lines)


def compare_xml(ours_path: Path, answer_path: Path) -> XmlComparison:
    from video2score.refxml import expands_like, read_musicxml, read_tuning, repeat_marks

    # Our measure numbers come from the video without repeat expansion; expand the answer only if the video draws unfolded repeats.
    expand = expands_like(ours_path, answer_path)
    ours = read_musicxml(ours_path, expand=False)
    answer = read_musicxml(answer_path, expand=expand)
    result = XmlComparison(core=_compare_ref(ours, answer), tuning=(read_tuning(ours_path), read_tuning(answer_path)))
    # When the video renders unfolded repeats, no repeat barlines appear on screen, so ignore repeat marks in the answer.
    found, wanted = repeat_marks(ours_path), set() if expand else repeat_marks(answer_path)
    result.repeats = [len(found & wanted), len(wanted - found), len(found - wanted)]
    mine = {measure.number: measure for measure in ours}
    result.tempo = (next((m.tempo for m in ours if m.tempo), None), next((m.tempo for m in answer if m.tempo), None))
    our_key = answer_key = None
    our_meter = answer_meter = None
    for measure in answer:
        other = mine.get(measure.number)
        answer_key = measure.key if measure.key is not None else answer_key
        answer_meter = measure.meter or answer_meter
        if other is None:
            continue
        our_key = other.key if other.key is not None else our_key
        our_meter = other.meter or our_meter
        result.keys[1] += 1
        result.keys[0] += (our_key or 0) == (answer_key or 0)
        result.meters[1] += 1
        result.meters[0] += repr(our_meter) == repr(answer_meter)  # Compare exact numerator/denominator: 6/8 and 3/4 have equal duration but differ as time signatures
        wanted, found = _mark_positions(measure), _mark_positions(other)
        for name in _MARK_NAMES:
            a, b = wanted.get(name, []), found.get(name, [])
            hit = sum(min(a.count(x), b.count(x)) for x in set(a))
            counts = result.marks.setdefault(name, [0, 0, 0])
            counts[0] += hit
            counts[1] += len(a) - hit
            counts[2] += len(b) - hit
    for measure in ours:
        if measure.number not in {m.number for m in answer}:
            for name, positions in _mark_positions(measure).items():
                result.marks.setdefault(name, [0, 0, 0])[2] += len(positions)
    return result


def _mark_positions(measure: RefMeasure) -> dict[str, list[Fraction]]:
    """Return onset positions of each technique category within a measure (multiple marks may share an onset)."""
    positions: dict[str, list[Fraction]] = {}
    onset = Fraction(0)
    for event in measure.events:
        for mark in event.marks:
            if mark in _MARK_NAMES:
                positions.setdefault(mark, []).append(onset)
        positions.setdefault("grace", []).extend([onset] * event.graces)
        positions.setdefault("dead", []).extend(onset for fret in event.frets if fret.fret is None and not event.rest)
        onset += event.duration
    return positions


def _compare_ref(ours: list[RefMeasure], reference: list[RefMeasure]) -> Comparison:
    """Variant of `compare()` where both sides are `RefMeasure` lists (reading back our exported MusicXML)."""
    result = Comparison()
    mine = {measure.number: measure for measure in ours}
    wanted = {measure.number for measure in reference}
    result.extra = sorted(n for n in mine if n not in wanted)
    for ref in reference:
        result.measures += 1
        ref_events = _rest_measure(ref) or [_event_token(e.duration, e.rest, [(f.string, f.fret) for f in e.frets]) for e in ref.events]
        ref_frets = [f"{f.string}:{f.fret if f.fret is not None else 'x'}" for e in ref.events for f in sorted(e.frets, key=lambda f: f.string)]
        ref_notes = [token for token, e in zip(ref_events, ref.events) if not e.rest]
        result.frets += len(ref_frets)
        result.notes += len(ref_notes)
        measure = mine.get(ref.number)
        if measure is None:
            result.missing.append(ref.number)
            continue
        result.matched += 1
        our_events = _rest_measure(measure) or [
            _event_token(e.duration, e.rest or not e.frets, [(f.string, f.fret) for f in e.frets]) for e in measure.events
        ]
        our_frets = [f"{f.string}:{f.fret if f.fret is not None else 'x'}" for e in measure.events if not e.rest for f in sorted(e.frets, key=lambda f: f.string)]
        our_notes = [token for token, e in zip(our_events, measure.events) if not (e.rest or not e.frets)]
        fret_hits = _lcs(ref_frets, our_frets)
        result.frets_right += fret_hits
        result.notes_right += _lcs(ref_notes, our_notes)
        rhythm_same = [t.split("|")[0] for t in ref_events] == [t.split("|")[0] for t in our_events]
        result.rhythm_exact += rhythm_same
        exact = ref_events == our_events
        result.all_exact += exact
        if not exact:
            result.lines.append(
                f"第 {ref.number} 小节"
                + ("" if rhythm_same else " 节奏不同")
                + ("" if fret_hits == len(ref_frets) == len(our_frets) else " 品位不同")
                + f"\n  答案：{' '.join(ref_events)}\n  识别：{' '.join(our_events)}"
            )
    return result


def _rest_measure(measure: RefMeasure) -> list[str] | None:
    """Collapse whole-measure rests into a single rest token of total duration regardless of subdivision (e.g., whole + quarter in 5/4)."""
    if measure.events and all(event.rest for event in measure.events):
        return [_event_token(sum((event.duration for event in measure.events), Fraction(0)), True, [])]
    return None

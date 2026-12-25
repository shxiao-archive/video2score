"""按五线谱符头核对 TAB：从符头音高推品位（X 音、读不出的品位）、读不出调弦字母时推调弦、核对曲中改调。

由 tabscore 再导出。
"""

from __future__ import annotations

from collections import Counter
from video2score.tabscore_model import _STEPS, TUNINGS, Marks, ScoreMeasure, _measure_keys, standard_tuning


# 核对曲中改调：一根弦上不受这次改调影响的单音至少这么多，才拿它们定这根弦的基准。
_KEY_REFERENCE = 3


def _check_key_changes(measures: list[ScoreMeasure], start: int, bass: bool, tuning: tuple[int, ...] | None = None) -> None:
    """曲中印的新调号要和 TAB 对得上，对不上就当没印（measure.fifths 置 None）。

    小节开头符干朝下的音符（符干加符尾）会被认成一个降号；横向滚动的谱没有行首重印，认错一次后面就全错。
    从左往右扫，当前调号随撤销或接受更新：从改调处到下一次印了别的调号为止，取单音（筛法和 tuning_from_heads 一样），
    每个单音按旧、新调号各算一次“记谱音高 − 品位”（就是这根弦的空弦音）。
    两个调号算得一样的音（音名不受这次改调影响）给出这根弦的基准；不够时用调弦字母读出的调弦，没有就不看这根弦。
    受影响的音看哪个调号和基准对得上，旧调号明显占优（领先超过两倍标准差）才撤销，证据不够就保留。
    """
    current = start
    for index, measure in enumerate(measures):
        new = measure.fifths
        if new is None or new == current:
            continue
        end = next((later for later in range(index + 1, len(measures)) if measures[later].fifths not in (None, new)), len(measures))
        samples: list[tuple[int, int, int]] = []  # (弦, 旧调号算的空弦音, 新调号算的空弦音)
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
    """闷音在 TAB 上只写 X，没有品位：按五线谱上符头的高度推（GP 照这个音高画 x 符头；同一小节前面有一样高的音时
    照抄它的品，临时升降号也就跟着带上了），推不出时用同一小节里同一根弦上离它最近的音。"""
    if isinstance(keys, int):
        keys = [keys] * len(measures)
    for measure, fifths in zip(measures, keys):
        for index, note in enumerate(measure.notes):
            for fret in note.frets:
                if not fret.dead or fret.fret:
                    continue
                guess = None
                if note.staff_y is not None and len(note.frets) == 1:
                    # 同一小节前面同一根弦上、符头一样高的音：临时升降号管到小节末，照抄它的品。
                    same = [
                        item.fret
                        for other in reversed(measure.notes[:index])
                        if other.staff_y is not None and abs(other.staff_y - note.staff_y) < 0.3
                        for item in other.frets
                        if item.string == fret.string and not item.dead
                    ]
                    # 临时升降号管到小节末：前面一样高的 X 印过的也算。
                    natural = any(
                        other.altered and other.staff_y is not None and abs(other.staff_y - note.staff_y) < 0.3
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
    """几帧把同一个数字读成两样（背景盖住一笔，9 像 7）、按把握投票选出的那个和五线谱符头对不上，
    而另一样照符头和调号算正好相等：用对得上的。只差一个半音的不动，多半是临时升降号（不认）。"""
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
# 一根弦至少有这么多单音，才拿来核对调弦。
_TUNE_SAMPLES = 20


def _fret_from_head(staff_y: float, string: int, tuning: tuple[int, ...], fifths: int, bass: bool, dead: bool = False, natural: bool = False) -> int | None:
    """符头在五线谱上的位置（从第一线往下数几个线距）→ 记谱音高 → 实际音高（低八度）→ 这根弦上的品位。
    natural：左边印着临时升降号；调号给这个音升降过时它是还原号，按还原后的音高算。
    dead（闷音）：GP 的 X 大多画在空弦的音高上，比空弦还低的不可能：低一两个半音是还原号没认出来，或者
    X 和还原号粘在一起、量低了半格，就是空弦。"""
    fret = _written_from_head(staff_y, 0 if natural else fifths, bass) - 12 - tuning[min(string, len(tuning)) - 1]
    if dead and -2 <= fret < 0:
        return 0
    return fret if 0 <= fret <= 24 else None


def _written_from_head(staff_y: float, fifths: int, bass: bool) -> int:
    """符头高度和调号 → 记谱音高（MIDI）。临时升降号还不认。"""
    # 第一线：低音谱号 A3，高音谱号 F5（音名序号, 八度）。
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
    """调弦字母读不出时，拿五线谱核对 TAB：单音的记谱音高 − 12 − 品位就是这根弦的空弦音，每根弦各自投票。

    临时升降号还不认，带升降号的音会偏一个半音，所以每根弦要单音够多、第一名领先第二名超过两倍标准差才算看清了。
    升降号全写成临时记号的谱（没印调号、满是升号）多数音都偏，看音名能分出来，见里面的 raised_by_accidentals。
    再按调弦的规律合起来：上面几根弦一致（整体平移 0 到 −2 个半音），最低弦和它们一样或再低两个半音（Drop）；
    只看清最低弦时，降 0、1 个半音是整体平移，降 2 个半音以上当 Drop。对不上规律、调号没读出来、没有五线谱，都返回 None。
    """
    if marks.key is None or not measures:
        return None
    strings = max(measure.strings for measure in measures)
    standard = standard_tuning(strings, marks.bass)
    if standard is None:
        return None
    bass = marks.bass if marks.bass is not None else min(standard) < 36

    def natural(pitch: int, fifths: int) -> bool:
        return pitch % 12 in {7 * step % 12 for step in range(fifths - 1, fifths + 6)}

    def raised_by_accidentals() -> bool:
        """投票选出的调弦是不是低了半音：多数音左边印着升号，符头看着就比实际低半音。

        升号不会写在升完还是调内音的音上（C 大调里没有升 E、升 B）；真调低了半音的话，调内七个音都会出现，这样的音该占七分之二。
        高出半音的那一批（没印升号的音）反过来也要对得上：照选出的调弦它们得是印了降号的音，里面却有降了还是调内音的（降 C、降 F）。
        两样都清楚才算；只用少数几个音的谱（五声音阶的低音线）看不出来，照旧信投票。
        """
        gaps = [(off - (low if string == strings else shift), written, fifths) for string, off, written, fifths in heads]
        chosen = [natural(written + 1, fifths) for gap, written, fifths in gaps if gap == 0]
        above = [natural(written - 1, fifths) for gap, written, fifths in gaps if gap == 1]
        return (
            len(chosen) >= _TUNE_SAMPLES
            and sum(chosen) <= 0.05 * len(chosen)
            and len(above) >= max(_TUNE_SAMPLES, 0.15 * len(chosen))
            and sum(above) >= 0.1 * len(above)
        )

    votes: list[Counter] = [Counter() for _ in range(strings)]
    heads: list[tuple[int, int, int, int]] = []  # (弦, 偏几个半音, 符头的记谱音高, 调号)
    for measure, fifths in zip(measures, _measure_keys(measures, marks.key)):
        for note in measure.notes:
            # 只要单音：和弦的符头配不准弦；延音、装饰音、闷音不算。
            if note.rest or note.grace or note.tie_from_previous or note.staff_y is None or len(note.frets) != 1:
                continue
            fret = note.frets[0]
            if fret.dead or fret.paren or not 1 <= fret.string <= strings:
                continue
            written = _written_from_head(note.staff_y, fifths, bass)
            off = written - 12 - fret.fret - standard[fret.string - 1]
            votes[fret.string - 1][off] += 1
            heads.append((fret.string, off, written, fifths))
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
            return None
        low = shift if lowest is None else lowest
    elif lowest is not None and -4 <= lowest <= 0:
        shift, low = (lowest, lowest) if lowest >= -1 else (lowest + 2, lowest)
    else:
        return None
    if shift < 0 and raised_by_accidentals():
        shift, low = shift + 1, low + 1
    return tuple(pitch + shift for pitch in standard[:-1]) + (standard[-1] + low,)


# 符头和 TAB 差这么多半音才提醒：临时升降号不认，差 1、2 个半音很常见；48 首统计里差 3 个以上的才有漏认的十位数。
_HEAD_GAP = 3


def _check_heads(measures: list[ScoreMeasure], marks: Marks) -> None:
    """逐音核对：TAB 品位算出的记谱音高和五线谱符头差太多，记进这一小节的 issues。只提醒，不改品位和音高。

    只看单音（和弦、闷音、括号音、装饰音、延音后半截都跳过）。正好差整八度的不报：八度记号还不认，这种多半是谱面写高/低了八度。
    """
    if not measures:
        return
    strings = max(measure.strings for measure in measures)
    tuning = marks.tuning or standard_tuning(strings, marks.bass) or TUNINGS[4]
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

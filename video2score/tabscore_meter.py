"""合谱后按小节核对拍号和时值：选拍号、补齐或修正对不上拍号的小节、展开多小节休止和单小节反复、去掉多读的延音尾巴。

由 tabscore 再导出。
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
    """视频结尾常把最后一个音延着多放好几个小节（TAB 上一格格都是同一个带括号的音），原谱到它前面就结束了。
    结尾连着 least 个以上这样的小节、被延着的那个音上又印着延长记号（原谱在这里收尾）就都去掉，最后一个真小节的音也不再延出去。
    一两个延音小节可能是真的长音，留着；没有延长记号的是原谱自己写的长音（一直连到终止线），也留着。"""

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
    """每小节挑一种读法：票数多的优先；票数一样时，挑时值总和和前后小节一样的（整首的拍号很稳定），
    再挑总和是规整拍号的，最后信参考帧。"""

    def clean(measure: ScoreMeasure) -> bool:
        return measure.meter in _METERS

    first = [max(options, key=lambda item: (item[0], clean(item[1])))[1] for options in candidates]
    chosen: list[ScoreMeasure] = []
    # 前面最近印过的拍号：9/8 这种不在"规整拍号"里，但这一段的小节都该是它。
    current: Fraction | None = None
    # 一个拍号都没读到之前：六成以上的小节都是同一个规整拍号，就拿它比。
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
        if signature:
            current = signature
        if current is not None:
            context = {current}
        order = {id(measure): position for position, (_votes, measure) in enumerate(options)}
        # 知道前面印过的拍号时，时值总和对得上它的读法优先于票数：背景很花的小节，几帧原图常一起漏掉同一个音，
        # 只有清洗图读全了。票数最多的读法按拍号修得好（多一个附点、少一个休止这种）就还用它：
        # 少数帧碰巧凑满一小节的读法，内容常常更乱。
        top = max(options, key=lambda item: (item[0], -order[id(item[1])]))[1]
        target = current if current is not None else usual

        def twin(measure: ScoreMeasure) -> bool:
            # 音一样多、最多一个音的时值不同：不是凑巧凑满的，是同一小节里某一帧读对了那个音（少数了一道符杠、多认了一个休止）。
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


def _repairable(measure: ScoreMeasure, meter: Fraction) -> bool:
    """这种读法超出拍号、按拍号修正以后正好对上（少了的只能补休止，漏掉的音补不回来，不算修得好）。"""
    if measure.meter <= meter:
        return False
    fixed = _fit_meter([replace(note) for note in measure.notes], meter)
    return fixed is not None and sum((note.duration for note in fixed[0] if not note.grace), Fraction(0)) == meter


def _meter_outvoted(measures: list[ScoreMeasure], sounding: list[bool], index: int, new: Fraction, old: Fraction, window: int = 10) -> bool:
    """新拍号之后（到下一个印拍号的小节为止、最多 window 个有音的小节）：至少 3 个，过半时值仍是旧拍号，
    是新拍号的不到它们一半，就是读错了。窗口有限：混拍曲短暂换拍、换回时的拍号没读到，后面一长串旧拍号不该把它否掉。"""
    totals = []
    for later, heard in zip(measures[index + 1 :], sounding[index + 1 :]):
        if later.signature:
            break
        if heard:
            totals.append(later.meter)
            if len(totals) >= window:
                break
    # 紧跟着的有音小节就是新拍号：真换了拍（换回去的拍号可能没读到），不否。
    if len(totals) < 3 or totals[0] == new:
        return False
    old_count, new_count = totals.count(old), totals.count(new)
    return old_count * 2 > len(totals) and new_count * 2 < old_count


def _settle_meters(measures: list[ScoreMeasure], covered: Sequence[bool] = ()) -> None:
    """每小节的拍号。不足的补休止。

    谱上印了拍号（GP 每次换拍号都印）就只在印拍号的小节换；印了但没读出来，用这一小节的时值总和。
    第一个读出来的拍号之前（谱头的拍号常挤在谱号、调号后面没读到），以及一个都没读到时：
    时值总和是规整拍号就用它，否则沿用最常见的拍号。只有休止的小节是整小节休止，不拿它的时值定拍号。
    covered 标出开头被固定的谱头盖住的小节：少的时值在前面。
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
        if (
            measure.signature
            and measure.signature not in (total, following)
            and (total == current or (following == current and abs(total - measure.signature) > abs(total - current)))
        ):
            # 读到的拍号和这一小节、下一小节的时值都对不上，而时值正好是原来的拍号：多半是背景里的粗笔画，不换拍。
            measure.issues.append(f"读到拍号 {measure.signature}，和时值 {total} 对不上，没采用")
        elif index > 0 and measure.signature and measure.signature != current and _meter_outvoted(measures, sounding, index, measure.signature, current):
            # 误读的拍号常把读错的那个音删掉，这一小节时值反倒对上了：看后面的小节还是不是原来的拍号。
            measure.issues.append(f"读到拍号 {measure.signature}，后面的小节还是 {current}，没采用")
        elif (
            index > 0
            and measure.signature == current != total
            and total in _METERS
            and index + 1 < len(measures)
            and measures[index + 1].signature == current
        ):
            # 拍号没变不会印，下一小节又印了一遍原来的：这一小节临时换了拍，印的数字读错了（被延音线横穿的 2 像 4），按时值算。
            measure.issues.append(f"读到拍号 {current}，和时值 {total} 对不上、下一小节又印了 {current}：按时值算")
            current = total
        elif measure.signature:
            current = measure.signature
        elif measure.new_meter and total in _METERS:
            current = total
        elif index < first and sounding[index] and total in _METERS and (total == current or total == following or total == common):
            current = total
        measure.meter = current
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
            # X 形符头分不出四分和二分（GP 画得一样）：小节最后一个四分闷音，补上缺的时值正好成二分（附点二分、全音符），就是它长，不补休止。
            last.duration, last.kind, last.dots = longer
            measure.issues.append(f"时值不足 {total}，最后的闷音按 {longer[0]} 算")
        elif measure.notes and total < current:
            # 延到下一小节的音一定顶到小节线：缺的时值补在它（连同紧挨在前面的装饰音）前面，补在后面会隔断延音线。
            at = len(measure.notes)
            if index < len(covered) and covered[index]:
                at = 0
            elif not last.rest and last.frets and last.tie_to_next and last.tuplet is None:
                at -= 1
                while at > 0 and measure.notes[at - 1].grace:
                    at -= 1
            lone = len(measure.notes) == 1 and last.rest and not last.placeholder
            measure.notes[at:at] = _rest_notes(current - total)
            # 整小节只有一个休止符：就是整小节休止（有的谱在复拍子里画成二分休止的样子），不是漏了音。
            if not lone:
                measure.issues.append(f"时值不足 {total}，补了休止")
        elif total > current:
            measure.issues.append(f"时值超出：{total} > {current}")
        if not measure.notes:
            measure.notes.append(ScoreNote(current, rest=True, kind="whole"))


def _fit_meter(notes: list[ScoreNote], meter: Fraction) -> tuple[list[ScoreNote], str] | None:
    """一小节的时值超出拍号：依次试几种改动，正好填满就用。返回改好的音符和改了什么；都不行返回 None。

    1. 去掉占位休止（五线谱上多认出的符头）；只有一个音、它自己就填满一小节的，休止全去掉；
    2. 连着符杠、却读成四分或更长的音改成八分（符杠连着的音不会比八分长）；
    以下几种只在恰好一处能填满时才改：
    3. 去掉一个附点；4. 去掉一个休止；5. 连着三个一样长的音改成三连音；6. 把一个音减半（少数了一道符杠）。
    """

    def total(items: list[ScoreNote]) -> Fraction:
        return sum((note.duration for note in items if not note.grace), Fraction(0))

    main = [index for index, note in enumerate(notes) if not note.grace]
    # 1. 占位休止一起去掉。
    trial = [note for note in notes if not note.placeholder]
    if len(trial) < len(notes) and total(trial) == meter:
        return trial, "去掉五线谱上多认出的音"
    # 1b. 只有一个音、它自己就填满一小节：读到的休止都是假的（行首调号的升降号）。
    alone = [index for index in main if not notes[index].rest]
    if len(alone) == 1 and notes[alone[0]].duration == meter:
        return [note for index, note in enumerate(notes) if note.grace or index == alone[0]], "去掉和全音符挤在一起的休止"
    # 2. 符杠连着的长音。
    linked = set()
    for a, b in zip(main, main[1:]):
        if notes[a].beam_next and not notes[a].rest and not notes[b].rest:
            linked.update((a, b))
    long_linked = [index for index in linked if _base(notes[index]) >= Fraction(1, 4)]
    if long_linked:
        trial = [_with_base(note, Fraction(1, 8)) if index in long_linked else note for index, note in enumerate(notes)]
        if total(trial) == meter:
            return trial, "符杠连着的音改成八分"
    # 2b. 看不到符杠（符头、符干被挡住，按 TAB 补出来的）、读成四分以上、又紧挨着八分或十六分音符的音：多半也在那组符杠下。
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
    """一格合并休止印的号是 n，下一格是 m，这一格就代表 m-n 个小节的休止。

    开头那格常带谱号、拍号，号读不出来；它若全是休止，就当作从第 1 小节开始。
    最后一格、或者下一格的号没有旁证时，读谱表上方印的粗体小节数（digits：每格的数字字形）。
    前后号推得出小节数的合并休止，它们的字形先学成这首曲子的模板。
    rests 标出图上有合并休止粗横杠的格：开头那格带谱号、拍号时，那些符号可能被读成了音，照样当休止。
    cut 标出粗体小节数上半截被切掉的格：只剩它可看时照读，但要提醒。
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
    # 整小节休止格里长度已经定了的（一小节，或者已经按号展开）：往后推号时才能跨过它。
    settled: set[int] = set()
    for index, measure in enumerate(measures):
        if silent[index]:
            # 全是休止：一格整小节休止。占位的零碎休止（误读的大号数字、拍号）不保留。
            measure.notes = [ScoreNote(measure.meter, rest=True, kind="whole")]
        if index + 1 >= len(measures) or not silent[index]:
            continue
        # 这一格和下一格的号：没读出来的，从前（后）面最近一个有号的格按格数推（中间隔着的都得是普通的一小节，
        # 隔着别的整小节休止就数不清了）。
        number = _number_near(measures, silent, settled, index)
        reference = _next_numbered(measures, silent, index + 1)
        if number is None or reference is None:
            continue
        ref_index, ref_number = reference
        following = ref_number - (ref_index - index - 1)
        if following - number <= 1:
            settled.add(index)
            continue
        # 下一格的号可能读错（见过最后一格读成 511 的）：后面再一个有号的格得比它大（连着几格合并休止时不一定只大 1），
        # 才按它展开；已经是最后一格时，只信小的间隔。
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
    # 最后一格合并休止没有下一格的号可推。它的号常被结尾的小节线、画面边缘截掉（比如 177 只剩 "77"）：按前面的号推。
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
            # 没有粗横杠，上面的数字又就是它自己的号：是印得粗的小节号，普通的一小节休止。
            continue
        if count is not None:
            measures[index].rests_after = count - 1
            if cut[index]:
                measures[index].issues.append(f"合并休止印的小节数上半截被切掉了，先按 {count} 小节写，请核对")
        else:
            measures[index].issues.append("合并休止没有展开：下一格的号没有旁证，印的小节数也没读出来")
    for index, measure in enumerate(measures):
        # 印的小节数和按号推的一样：确实是合并休止，把粗横杠、大号数字误读成音符时留下的提醒不要。
        if measure.rests_after and measure.issues and index < len(digits) and read_multirest(digits[index], learned, cut[index]) == measure.rests_after + 1:
            measure.issues = [issue for issue in measure.issues if classify_issue(issue).code.startswith("multirest_")]


def _copy_similes(measures: list[ScoreMeasure], similes: list[int]) -> None:
    """小节反复记号（% 重复前一小节，// 重复前两小节，见 tidy.simile_mark）：照抄前面那一（两）格的音和拍号。
    格上读出来的音是记号笔画误读的，不要。"""
    # shortcut: 按格数往前数，前面隔着合并休止（一格代表几小节）时会抄错；真遇到再按展开后的小节数数。
    for index, lag in enumerate(similes):
        if lag and index >= lag:
            source = measures[index - lag]
            measures[index].notes = deepcopy(source.notes)
            measures[index].meter = source.meter
            measures[index].issues = []


def _number_near(measures: list[ScoreMeasure], silent: list[bool], settled: set[int], index: int) -> int | None:
    """这一格的号：读出来了就用；没读出来时，往前找最近一个有号的格按格数推。
    中间（含那一格）有长度没定的整小节休止就数不清，返回 None。"""
    if measures[index].number is not None:
        return measures[index].number
    for other in range(index - 1, -1, -1):
        if silent[other] and other not in settled:
            return None
        if measures[other].number is not None:
            return measures[other].number + measures[other].rests_after + (index - other)
    return None


def _next_numbered(measures: list[ScoreMeasure], silent: list[bool], start: int) -> tuple[int, int] | None:
    """从 start 往后第一个有号的格 (下标, 号)；中间隔着整小节休止（长度不知道）就返回 None。"""
    for other in range(start, len(measures)):
        if measures[other].number is not None:
            return other, measures[other].number
        if silent[other]:
            return None
    return None


def _learn_rest_digits(measures: list[ScoreMeasure], digits: list[list[np.ndarray]]) -> dict[str, np.ndarray]:
    """已经按前后号展开的合并休止：小节数已知，每位数字的字形按数字取平均，做成这首曲子的模板。"""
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

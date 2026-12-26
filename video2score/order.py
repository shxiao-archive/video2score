"""用小节号整理追踪出来的序列：定号、拆开误并、合并重复、按号排序。

号是额外的依据，不是必需的。读不出号的槽位保持追踪给出的位置，跟着它前面的槽位走。
"""

from __future__ import annotations

import bisect
import itertools
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import cv2
import numpy as np

from video2score.measures import Measure, loosely_same, same_measure
from video2score.ocr import Bank, Reading, adapted_bank, generic_bank, read_measure
from video2score.tabrhythm import multirest_digits, read_multirest
from video2score.tidy import rest_bar
from video2score.track import MAX_OBSERVATIONS, Slot

# 挪动位置、合并槽位这类动作，只用这么有把握的号。
CONFIDENT = 0.70
# 同号的两个槽位隔着不超过这么多个，才当作追踪收重了。
_MERGE_REACH = 4
# 号读得这么准时，同号合并不再要求长相一致。
_SURE_MERGE = 0.80
# 挪到号该在的位置时，最多比后面的小节晚出现这么多秒。
_LATE = 10.0
# 比骨架上最大的号大出这么多、后面又没有号可比的，当误读。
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
    """rows：追踪时每帧里左右紧挨着的几格（Tracker.rows）。"""
    if not slots:
        return slots, Summary(0, 0, 0, 0, 0, 0)
    readings = _heed_right(slots, _read_all(slots, generic_bank()))
    _vote_all(slots, readings)
    samples = _trusted_samples(slots, readings)
    if samples:
        readings = _heed_right(slots, _read_all(slots, adapted_bank(samples)))
        _vote_all(slots, readings)
    if _unnumbered(slots):
        for slot in slots:
            slot.number, slot.number_score = None, 0.0
        readings = {key: [None] * len(found) for key, found in readings.items()}
    _heed_pinned(slots, readings)
    settled = _agree_in_rows(slots, rows)
    proven = {slot.id: slot.number for slot in slots if slot.id in settled}
    slots, split = _split(slots, readings, settled)
    misread_first = _clear_late_first(slots) + _clear_twin_numbers(slots)
    # 先按号排好，追踪收重的两份才会挨在一起，再合并。
    slots, moved, misread = _reorder(slots)
    slots, merged, cleared = _merge(slots)
    slots, absorbed = _absorb(slots, readings)
    slots, tucked = _tuck_tail(slots)
    slots, faded = _drop_faded(slots)
    slots, dropped = _drop_redundant(slots, proven)
    merged += absorbed + tucked + faded + dropped
    _fill_from_neighbours(slots, readings)
    cleared += _clear_outliers(slots)
    read = sum(1 for slot in slots if slot.number is not None)
    return slots, Summary(read, len(slots), moved, merged, split, cleared + misread + misread_first)


def _unnumbered(slots: list[Slot]) -> bool:
    """谱上没印小节号：四格以上读出了号、八成以上是同一个号（小节开头还原号、升号的竖笔都读成 1）；
    真的小节号一个号只在一小节上。或者四十格以上的谱，读出号的不到二十分之一：只在行首印号的谱也有五六分之一。
    零星几个误读留着的话，前后的格会照它们去重，整首只剩一二十格。"""
    read = Counter(slot.number for slot in slots if slot.number is not None)
    if len(slots) >= 40 and read.total() < 0.05 * len(slots):
        return True
    return read.total() >= 4 and max(read.values()) >= 0.8 * read.total()


# 第 1 小节总在最开头出现；比最早的槽位晚这么多秒还读成 1 的，是截断的号（11、21 只剩 1）。
_FIRST_WITHIN = 3.0


def _clear_late_first(slots: list[Slot]) -> int:
    """读成 1、却是截断的号的清掉：出现得晚；或者和附近一个号以 1 开头、结尾的槽位（17）长得一模一样。"""
    earliest = min(slot.first_seconds for slot in slots)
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
        if twin or slot.first_seconds > earliest + _FIRST_WITHIN:
            slot.number, slot.number_score = None, 0.0
            cleared += 1
    return cleared


def _clear_twin_numbers(slots: list[Slot]) -> int:
    """同一帧同一行里一起露面、左右隔开的两格是两个小节，号不会一样：把握小的那个是误读（3 读成 1），清掉。

    不清的话最长递增子序列可能挑中误读的那份当骨架，真的那份反被当误读清掉，前面的小节跟着被当成多余的删掉。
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
    """a、b 至少在两帧里一起看到过，每帧都在同一行、左右不重叠，号是各自读出来的。
    只有一帧的不算：翻页、滚动那一帧追踪可能把同一小节接到了旁边的位置上。
    不同行的不算：翻页时行尾截断的小节会在下一行开头再印一遍，是同一小节。
    这一帧两格读数（号和把握）一模一样的不算：行首谱号、调号被当成小节线切下来的一截，和后面那截是同一小节，号是同一处读的。"""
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
    """比前一格大出一截、又接不上后面的号是误读（最后一格的 174 读成 511），清掉，交给前后去补。"""
    cleared = 0
    changed = True
    # 末尾连着几个误读（701、811）时，清掉后面的，前面的才会露出来：反复做到没有可清的。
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
    """补漏：整理好的序列里号断了档（32 后面直接是 36），到只出现过一两帧的碎片里找。

    高亮在小节间移动、翻页时，同一小节常被拆成几个只有一两帧的碎片，被当成残影丢了。
    号正好落在断档里、出现的时间也在前后两格之间的碎片，同号的合成一个补进去。只增加，不改动已有的。
    opening：整理以前追踪到的第一格（整理时合并会挤掉最早几帧的观测）。
    """
    if not fragments:
        return slots, 0
    fragments, whole = _replace_covered(slots, fragments)
    bank = generic_bank()
    found: dict[int, list[Slot]] = {}
    # 结尾接着往下编的号本身就是旁证，门槛低一些（见过读出 0.6997 的）。
    trailing: dict[int, list[Slot]] = {}
    unread: list[tuple[int | None, Slot]] = []
    for fragment in fragments:
        number, score = _vote([read_measure(item, bank) for item in fragment.observations])
        if number is not None and score >= CONFIDENT:
            found.setdefault(number, []).append(fragment)
        if number is not None and score >= 0.6:
            trailing.setdefault(number, []).append(fragment)
        # 读得没把握（0.6～0.7）的也算没读出号：不然两头都不收，夹在断档里的那一格补不进去。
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
                # 整屏翻页时缺的那一小节常只在滚动中途整格露出一帧，号又被光标压住读不出来。
                # 只缺一个号、又正好夹在前一格最后一次出现和后一格第一次出现之间的无号碎片，就是它；只读出那个号的头或尾（12 只剩 1）也算。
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
    # 结尾：谱带最后一屏常只露一两帧就淡出（见过最后两小节只完整出现了两帧）。碎片里号正好接着最后一格往下编、
    # 至少看到两帧、出现在最后一格之后不久的，依次补到末尾；号断了就停。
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
    # 开头：横向滚动谱的第 1 小节常只露几帧就滚走了。和第一格在同一帧里、紧贴在它左边的碎片，号就是它的前一个。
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


def _replace_covered(slots: list[Slot], fragments: list[Slot]) -> tuple[list[Slot], int]:
    """翻页后开头被固定谱头盖住的小节（每一帧都在画面左沿，见 _is_tail），碎片里有它的整格（measures.join_turn 拼的）：换成整格的画面。
    整格接在前一小节的右线后面，靠这个认是哪一格，它的号常压在接缝、光标上读不出。返回剩下的碎片、换了几格。"""
    edge = min(item.left for slot in slots for item in slot.observations)
    # 拼出来的整格后半在下一屏，右线一定伸出画面右沿；没伸出去的碎片是被色框边之类截出来的一段。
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
    """多数表决。只有一次读数时，它得和所有其他读数都不冲突才算。"""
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
) -> dict[int, list[np.ndarray]]:
    return harvest([slot.number for slot in slots], [readings[id(slot)] for slot in slots])


def harvest(
    numbers: list[int | None],
    readings: list[list[Reading | None]],
) -> dict[int, list[np.ndarray]]:
    """从这段视频里收可信的字形，做专属模板。

    两种来源：
    - 前后号正好连续（差 1）的槽位，它读出的字形；
    - 前后分别是 n-1 和 n+1 的槽位，它只能是 n。读错了也照收，按位数对上。
      通用模板认错的字体（比如 GP 的 8 总被认成 2）就是这样学会的。
    """
    samples: dict[int, list[np.ndarray]] = {}

    def add(number: int, found: list[Reading | None]) -> None:
        text = str(number)
        for item in found:
            if item is None or len(item.canvases) != len(text):
                continue
            for digit, canvas in zip(text, item.canvases):
                samples.setdefault(int(digit), []).append(canvas)

    for index, number in enumerate(numbers):
        before = numbers[index - 1] if index > 0 else None
        after = numbers[index + 1] if index + 1 < len(numbers) else None
        if before is not None and after is not None and after - before == 2:
            add(before + 1, readings[index])
            continue
        if number is None:
            continue
        if before == number - 1 or after == number + 1:
            add(number, [item for item in readings[index] if item is not None and item.number == number])
    return samples


def _heed_right(slots: list[Slot], readings: dict[int, list[Reading | None]]) -> dict[int, list[Reading | None]]:
    """去掉和同一帧里右边紧挨着那格对不上的读数：右边那格清楚地是 3，这格自己别的帧也读得出 2，
    这一帧读成 1 就是误读（光标的竖线压在号上）。在表决以前做，不然误读会把票数打平、把一格拆成两格。"""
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


# 按钉住的“#29”数出来的“第几小节”，至少要这么多帧。
_PINNED_VOTES = 3


def _heed_pinned(slots: list[Slot], readings: dict[int, list[Reading | None]]) -> None:
    """画面上钉着“#29”的谱（Slot.ordinals）：每帧都读一遍，比印在小节线上的小号可靠，用它定号，和它不同的读数去掉。

    整首都说得通才用：有 4 格以上，号一格比一格大（偶尔一格收成两份、号相同，留给 _merge 合并），读得准的小节号和它不同的没有相同的多。
    和弦名（“#m7”）也会被读成钉住的号，它们要么一直是同一个号，要么和小节号对不上。
    小节线上根本没印号的谱，还原号、符干也会零星读成 1、7：八成以上的格都数得出来、读得准的不到四分之一格时，不拿它们否决。"""
    pinned: list[tuple[Slot, int]] = []
    for slot in slots:
        number, votes = slot.ordinals.most_common(1)[0] if slot.ordinals else (0, 0)
        if votes >= _PINNED_VOTES and 2 * votes > slot.ordinals.total():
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


def _agree_in_rows(slots: list[Slot], rows: Iterable[tuple[int, ...]]) -> set[int]:
    """同一行里左右紧挨着的格，号一格加一（合并休止除外）。一行里两格以上的号照这个对得上时，这一行的号就算读准了：
    没读出号的格按它定号；读得没把握（_SURE_MERGE 以下）、又和左右邻格都对不上的号，和只是头尾出了错的号，改过来。

    追踪收重的格常读不出号，不定号的话会被拿去填后面的断档，内容放错格还没有提醒。返回号读准了的格的 id。
    """
    settled: set[int] = set()
    known = {slot.id: slot for slot in slots}
    rests = {slot.id for slot in slots if is_multirest(slot.latest)}
    # 合并休止后面的号接不上，从那儿断开。不在 slots 里的（只露过一两帧的碎片）留着占位。
    runs: set[tuple[int, ...]] = set()
    for row in rows:
        start = 0
        for end, key in enumerate(row, start=1):
            if key in rests or end == len(row):
                runs.add(row[start:end])
                start = end
    # 左右邻格的号正好差 1 的，这个号有旁证。
    backed = {
        key
        for run in runs
        for a, b in zip(run, run[1:])
        if a in known and b in known and known[a].number is not None and known[b].number == known[a].number + 1
        for key in (a, b)
    }

    def base_of(run: tuple[int, ...]) -> tuple[int, int, int] | None:
        """(几格支持, 其中原样对上的几格, 第一格的号)。号的头尾出了错的（115 读成 5）也算支持。支持一样多的有两种时，
        原样对上的格数不少、又更少用“多读出一位”来解释的那种才算（4、5、16、117 是 114～117，不是 14～17），否则分不出。
        都没有“多读出一位”时，两格以上原样对上的胜过靠截断凑数的。
        全曲第一行从开头起算：有两格以上原样对上的小号时，不要靠一个大号加几个“截断的号”凑出来的
        （2、1、6 是 2～6，不是一个误读的 141 带出来的 137～146：剩一两位的号差不多和什么大号都对得上）。"""
        read = [(place, known[key].number) for place, key in enumerate(run) if key in known and known[key].number is not None]
        votes = []
        for base in {number - place for place, number in read}:
            exact = sum(number == base + place for place, number in read)
            cut = sum(_truncated(number, base + place) for place, number in read)
            extra = sum(number != base + place and _same_or_extra(number, base + place) for place, number in read)
            votes.append((exact + cut + extra, exact, -extra, base))
        votes.sort(reverse=True)
        # 大半靠“多读出一位”凑的，抵不过两格以上原样对上、一格也不用这么解释的：
        # 178、179、180、811、182、83 是 178～183，不是一个截断的 83 带出来的 78～83。
        firm = max((item[1] for item in votes if item[1] >= 2 and item[2] == 0), default=0)
        votes = [item for item in votes if item[1] >= firm or -2 * item[2] <= item[0]]
        if slots[0].id in run:
            early = [item for item in votes if item[3] <= _BEYOND and item[1] >= 2 and item[2] == 0]
            votes = [item for item in votes if not early or item[3] <= _BEYOND or item[1] >= early[0][1]]
        if not votes or votes[0][0] < 2:
            return None
        solid = votes[0][1] >= 2 and votes[0][2] == 0
        if any(item[0] == votes[0][0] and item[2] >= votes[0][2] and not (solid and item[1] < votes[0][1]) for item in votes[1:]):
            return None
        return votes[0][0], votes[0][1], votes[0][3]

    def misread(key: int, number: int) -> bool:
        """这一格读出的号不是 number，而且改得：只是头尾出了错，或者读得没把握、左右邻格又都不给它作证。"""
        slot = known[key]
        return slot.number not in (None, number) and (_ends_of(slot.number, number) or (slot.number_score < _SURE_MERGE and key not in backed))

    # 支持多的一行先定（一样多时先定原样对上的格多的），定下来的号再给别的行作证。
    waiting = {run for run in runs if len(run) > 1}
    while waiting:
        ranked = [(*found, run) for run in waiting if (found := base_of(run)) is not None]
        if not ranked:
            break
        _votes, _exact, base, run = max(ranked)
        waiting.discard(run)
        due = dict(zip(run, itertools.count(base)))
        # 读错了、这就要改过来的号不算占着（4 读成 1，真的第 1 小节还等着这个号）。
        held = {known[key].number for key in run if key in known and not misread(key, due[key])}
        for number, key in enumerate(run, start=base):
            slot = known.get(key)
            # 只见过截断画面的不定号：定了会顶掉后面才露全的那一份。
            if slot is None or all(item.cut for item in slot.observations):
                continue
            if number < 1:
                # 第 1 小节前面的预备小节不印号：读出来的是排练框、速度里的数字。
                if slot.number is not None and slot.number_score < _SURE_MERGE:
                    slot.number, slot.number_score = None, 0.0
                continue
            if slot.number != number:
                if number in held:
                    continue
                if slot.number is not None and not misread(key, number):
                    continue
                slot.number, slot.number_score = number, _SURE_MERGE
            # 自己就读对了、又有旁证的，比照着邻格定出来的更可信（_longest_increasing 只认 _SURE_MERGE 以上的）。
            elif slot.number_score <= _SURE_MERGE:
                slot.number_score = _SURE_MERGE + 0.05
            settled.add(key)
    return settled


def _ends_of(read: int, number: int) -> bool:
    """读数就是这个号，或者只是头尾出了错：截得只剩一头（115 读成 5、15），或多读出一位（5 读成 15）。"""
    return _truncated(read, number) or _same_or_extra(read, number)


def _split(slots: list[Slot], readings: dict[int, list[Reading | None]], settled: Iterable[int] = ()) -> tuple[list[Slot], int]:
    """一个槽位里清楚地读到两个不同的号（各至少两票），是追踪时把几个小节的观测混在了一起。

    按号分组：号已经有别的槽位的，这组观测并给那个槽位；号没有主人的，另立一个槽位。
    追踪只会把挨着的小节混在一起：号的主人在前后 4 格以外的（134 读成 31）是误读，这组观测留在原槽位，
    不分给远处的主人（分过去会顶掉那个小节的 latest）。settled：号读准了的格，里面只是头尾出了错的读数（70 读成 701）也留在原槽位。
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
        # 要拆出去的号一回都没读准（翻页拖影里 51 读成 52，把握 0.6 上下）：说明不了观测混在了一起。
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
                # 拖影画面不给有停稳画面的格子（见 Slot.absorb）。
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
    """最后一行收了两遍：号读得出的最后一格已经和前面那份并成一个，同一行里没读出号的几格却还留在它后面。
    同一帧里它们排在最后一格前面，不会是结尾后面的小节：从右往左和前面长得一样的格并起来，没有的放回最后一格前面。"""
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
    """播完淡出时小节线先淡没了，末尾几格连成一格：没有号、左右边界正好是刚才画面上两格的左线和右线，去掉。返回剩下的、去掉几格。"""
    last = max((index for index, slot in enumerate(slots) if slot.number is not None), default=len(slots))

    def runs_together(piece: Measure) -> bool:
        near = 0.3 * piece.spacing
        page = [slot.latest for slot in slots[: last + 1] if slot.latest.row == piece.row and 0 < piece.seconds - slot.latest.seconds <= 2.0]
        starts = any(abs(item.left - piece.left) <= near and item.right < piece.right - near for item in page)
        return starts and any(abs(item.right - piece.right) <= near and item.left > piece.left + near for item in page)

    kept = [slot for index, slot in enumerate(slots) if index <= last or not runs_together(slot.latest)]
    return kept, len(slots) - len(kept)


def _drop_redundant(slots: list[Slot], proven: Mapping[int, int | None] = MappingProxyType({})) -> tuple[list[Slot], int]:
    """两个有号槽位 p、q 之间最多只能有 q-p-1 个小节；多出来的无号槽位是收重的，去掉。

    p 若是多小节休止（谱线中间一道粗横杠），它至少占两个号（p、p+1），中间最多只能有 q-p-2 个小节
    （占几个号要等读出它印的小节数才知道："2" 只占两个号，后面那一小节还是空着的）。
    去掉时先去长相和两边对得上的，再去只有截断观测的，再去出现帧数少的。
    """
    # 最后几格有号、却比前一格早出现很久：谱按顺序露出来，结尾的小节不会先露面。是前面某一小节收重的一份、
    # 号读大了才排到最后（68 读成 118，还会空出一串号被补成空小节），去掉。
    tail = len(slots)
    while tail >= 2 and slots[tail - 1].number is not None and slots[tail - 1].first_seconds + _LATE < slots[tail - 2].first_seconds:
        tail -= 1
    drop: set[int] = set(range(tail, len(slots)))
    numbered = [index for index, slot in enumerate(slots[:tail]) if slot.number is not None]
    if numbered:
        drop.update(_leading_surplus(slots, numbered[0]))
        # 最后一个有号槽位后面的无号槽位：比它早出现很久的不会是结尾的小节（谱是按顺序露出来的），
        # 是追踪收重、号又没读出来的一份（整页视图里行首小节的号印在谱号后面，常读不出），排序时落到了最后。
        last = slots[numbered[-1]]
        drop.update(index for index in range(numbered[-1] + 1, len(slots)) if slots[index].first_seconds + _LATE < last.first_seconds)
        # 播完又倒回开头重放：结尾后面出现、长得像开头那一小节的无号槽位，连同它后面的，都是重放。
        # 重放时画面上压着光标，追踪没能并回去，只能按“大体一致”比（开头小节带谱号、拍号，和别的小节差得远）。
        replay = next(
            (index for index in range(numbered[-1] + 1, len(slots)) if slots[index].first_seconds > last.first_seconds and loosely_same(slots[0].latest, slots[index].latest)),
            None,
        )
        if replay is not None:
            drop.update(range(replay, len(slots)))
        # 倒回开头后画面右边又被盖住一条，某一小节只剩半格，和原来那份长得不像，排序时号也清掉了：
        # 按同一行左右邻格定准过它的号（proven），而这个号已经有了，就是重复的。
        taken = {slots[index].number for index in numbered}
        drop.update(index for index in range(numbered[-1] + 1, len(slots)) if proven.get(slots[index].id) in taken)
    for left, right in zip(numbered, numbered[1:]):
        run = list(range(left + 1, right))
        if not run:
            continue
        before, after = slots[left], slots[right]
        assert before.number is not None and after.number is not None

        def alike(index: int) -> bool:
            # 和它并排露过面的，长得再像也是另一个小节。
            slot = slots[index]
            return any(loosely_same(end.latest, slot.latest) and not _apart(end, slot) for end in (before, after))

        def redundancy(index: int) -> tuple[int, int, int]:
            # 只有被谱面框截断的观测的，是翻页前露了半截的那一份，先去。
            whole = any(not item.cut for item in slots[index].observations)
            return (0 if alike(index) else 1, int(whole), slots[index].seen)

        if is_multirest(before.latest):
            # 和两边长得一样的是追踪收重的，都去掉；长得不一样的才按 q-p-2 的空位留。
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
    """第一个有号的槽位（号 n）前面最多只能有 n-1 个小节。多出来的无号槽位里，先去和它长得一样的
    （片头就露出来、号被谱号挡住的同一小节：观测并给它），再去出现得晚的。
    和它在同一行里一起露面的不是收重的：第 1 小节前面的预备小节，不占号。"""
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
    """多小节休止：第一组谱线中间有一道又粗又长的横杠。横杠正压在中线上；四个十六分音符的粗连音横杠也够长，但偏在一边。"""
    from video2score.measures import PAD_ABOVE

    count = measure.layout[0][0] if measure.layout else 0
    if count != 5 or len(measure.lines) < 5:
        return False
    spacing = measure.spacing
    middle = int(round(PAD_ABOVE * spacing + measure.lines[2]))
    # 粗横杠这几行里，墨迹连续铺开小节宽度的四分之一以上（号数大时小节宽、横杠相对短）。
    return all(
        rest_bar(measure.darkness >= 150, middle - reach, middle + reach + 1, 0.25 * measure.width, thick * spacing, spacing)
        for reach, thick in ((int(spacing), 0.4), (int(round(0.4 * spacing)), 0.45))
    )


def _printed_rests(slot: Slot) -> int | None:
    """合并休止那一格上面印的小节数（多数帧读出来的）。"""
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
    """没定出号的槽位，按前后的号补：

    - 读数里恰好有一个落在前后两个号之间，就是它（平票时这样裁决：87 和 822，取 87）；
    - 前后号正好差 2、中间只有它一个，读不出也只能是中间那个号；
    - 连着几个没号的格，前后号之间正好空出这么多个号（68、空、空、71）：依次补上。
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


def _merge(slots: list[Slot]) -> tuple[list[Slot], int, int]:
    """号相同、长相也对得上、又挨得近的，是同一个小节被收了两次，合成一个。

    追踪收重的两份总在附近；隔得远的同号多半是误读（48 读成 42），只把把握小的那个清掉号，不合并。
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
        # 号是唯一的。挨得近、号又读得很准，长相对不上（音符动画、背景）也是同一个小节。
        sure = min(earlier.number_score, slot.number_score) >= _SURE_MERGE
        if near and ((confident and loosely_same(earlier.latest, slot.latest)) or sure):
            tail, whole = sorted((earlier, slot), key=lambda item: item.latest.left)
            if not whole.glimpsed and _is_tail(tail.latest, whole.latest, edge):
                # 和整格的混着清洗，音会洗掉或者错位；按拖影格算，合并时就不要它的画面。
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


def _is_tail(tail: Measure, whole: Measure, edge: int) -> bool:
    """tail 在画面左沿（edge，花括号可能占掉两个多线距）、whole 在别处完整露过面，两格的右半截像、左半截不像：
    翻页后行首只露出上一屏最后一格的尾巴（前面可能还压着固定的谱头），或者和前一格连成了一格。"""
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
    """没定出号的槽位，若有一次观测清楚读到了紧挨着的槽位的号，就是那个小节收重的一份，并进去。

    这种槽位多半只看到过号被截掉、被遮住的几帧，表决不出号。
    """
    result: list[Slot] = []
    absorbed = 0
    owners = {slot.number: slot for slot in slots if slot.number is not None}
    for index, slot in enumerate(slots):
        if slot.number is not None:
            result.append(slot)
            continue
        # 挨着就是很强的证据，读数把握低一点、多读出一位（10 读成 101）也认。
        heard = {
            item.number
            for item in readings.get(id(slot), [])
            if item is not None and item.score >= 0.6
        }
        neighbours = [result[-1]] if result else []
        if index + 1 < len(slots):
            neighbours.append(slots[index + 1])
        # 号对得上还不够，长相也要对得上：误读的号（102 读成 101）会把真小节并掉。
        # 同一帧里两个都看到过，就是两个小节（长得一样的整小节休止，号又被水印盖住时只能靠这个分）。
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
        # 读到的号全都已有别的槽位、长相也和其中之一对得上：这是追踪时把几个小节的观测混在一起的多余槽位。
        # 前后号之间正好缺一个、读到的是它的残段（170 和 172 之间读成 1）：是缺的那一格，不是多余的。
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
    """两个槽位在同一帧里都有观测：追踪时每帧的每个小节只归一个槽位，所以它们是两个小节。"""
    return not {item.frame for item in a.observations}.isdisjoint(item.frame for item in b.observations)


def _shown_before(a: Slot, b: Slot) -> bool | None:
    """同一帧里 a 排在 b 前面（上一行，或同一行的左边）。没在同一帧里一起看到过返回 None。"""
    seen = {item.frame: item for item in a.observations}
    for item in b.observations:
        other = seen.get(item.frame)
        if other is not None:
            return (other.row, other.left) < (item.row, item.left)
    return None


def _same_or_extra(read: int, number: int) -> bool:
    """读数就是这个号，或者只是在前后多读出一位（旁边的笔画被当成了数字）。"""
    text, want = str(read), str(number)
    return text == want or (len(text) == len(want) + 1 and (text.startswith(want) or text.endswith(want)))


def _truncated(read: int, number: int) -> bool:
    """读数是这个号截掉头或尾剩下的部分（17 只剩 1、157 只剩 57）。"""
    text, want = str(read), str(number)
    return len(text) < len(want) and (want.startswith(text) or want.endswith(text))


def _reorder(slots: list[Slot]) -> tuple[list[Slot], int, int]:
    """按号的最长递增子序列定骨架；不在骨架上的有号槽位，号没被占又有把握就挪到号该在的位置，否则当误读清掉号。

    没有号的槽位和它前面那个槽位绑成一块一起挪。
    """
    numbered = [index for index, slot in enumerate(slots) if slot.number is not None]
    keep = set(_longest_increasing([(slots[index].number, slots[index].number_score) for index in numbered]))
    spine = {numbered[position] for position in keep}
    taken = {slots[index].number for index in spine}
    # 每个号现在在哪个槽位上（下标）。收重的一份要挪到它旁边。
    holder = {slots[index].number: index for index in spine}
    # 骨架上的合并休止占着它到下一个骨架号之间的所有号：落在这里面的号是误读（112 截成 12）。
    covered: list[tuple[int, int]] = []
    ordered_spine = sorted(spine)
    for index, following in zip(ordered_spine, ordered_spine[1:]):
        if is_multirest(slots[index].latest):
            covered.append((slots[index].number, slots[following].number))
    spine_times = sorted((slots[index].number, slots[index].first_seconds) for index in spine)
    multirests = {start for start, _end in covered}
    blocks: list[tuple[float, list[Slot]]] = []
    # 骨架上每个号所在的块，和原来排在它前面的收重的几份（各连着跟在后面的无号槽位）。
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
        # 一个小节不会比它后面的小节晚出现很久（谱是先露出来再播到）：晚得多的是截断的号（21 只剩 1）。
        following = next((seconds for value, seconds in spine_times if value > number), None)
        too_late = following is not None and slot.first_seconds > following + _LATE
        # 比骨架上最大的号还大出一截：没有后一小节可比时间，多半是误读（181 读成 811），不能挪到最后。
        beyond = following is None and bool(spine_times) and number > spine_times[-1][0] + _BEYOND
        too_late = too_late or beyond
        # 同一帧里排在骨架上某格后面（右边、下一行）的，号比它大；排在前面的比它小。对不上是误读（148 读成 142）。
        disordered = any(
            (shown := _shown_before(slots[other], slot)) is not None and (slots[other].number >= number if shown else slots[other].number <= number)
            for other in spine
            if abs(other - index) <= _MERGE_REACH * 2
        )
        too_late = too_late or disordered
        # 骨架正好缺一个号，缺口前后各两格的号都连着，缺口里没有别的有号槽位，读数和缺的号位数相同、只差一位数字，
        # 又不在缺口前后各 2 格（这 4 个号）的范围内：是缺的那个小节读错了一位（44 读成 41），不挪。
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
            # 号已经有了、这一份又读得很准：是追踪收重的一份，挪到同号的旁边等合并。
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
    # 原来在同号那一份前面收重的，紧接在它后面、它带着的无号槽位前面：合并时留的是同号那一份的观测，
    # 跟在它后面的无号槽位（下一小节没印号）也不会被挤到这几份前头。
    for number, groups in early.items():
        holder_block[number][1:1] = [slot for members in groups for slot in members]
        for members in groups:
            members.clear()
    blocks.sort(key=lambda block: block[0])
    return [slot for _key, members in blocks for slot in members], moved, misread


def _longest_increasing(values: list[tuple[int, float]]) -> list[int]:
    """号严格递增的最长子序列，返回下标。一样长时取读得准（_SURE_MERGE 以上）的格数多的，再一样留后收的那份：
    把握的高低说明不了画面好坏，被背景截断的一份号也能读得很准。"""
    best: list[tuple[int, int, int, int, int]] = []  # 长度、读得准的格数、号（负）、下标、前一个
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
    """相邻两个有号槽位之间跳过的号。多小节休止也会出现在这里，只供核对。"""
    numbers = [slot.number for slot in slots if slot.number is not None]
    return [[a, b] for a, b in zip(numbers, numbers[1:]) if b - a > 1]

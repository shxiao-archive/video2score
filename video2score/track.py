"""跨帧追踪小节。同一个小节在很多帧里出现，只占一个槽位。

判断"是不是同一个小节"不只看长相：贝斯谱里一连八小节 `4 4 4 4` 很常见，
按长相去重会把它们并成一个。这里先求相邻两帧之间整体移了多少（横滚、下滚或不动），
再按位置对应。长相一样、位置对不上的，是新的小节。

取帧要够密，让相邻两帧之间的位移小于半个小节。这样多个位移都能对上时，取最小的那个就对。
翻页或原地换段时位移对不上，再拿本帧开头和已收序列的末尾比，接上重叠的部分。
"""

from __future__ import annotations

import copy
import hashlib
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from video2score.measures import (
    FrameMeasures,
    Measure,
    labels_agree,
    loosely_same,
    same_measure,
)
from video2score.ocr import above_label, read_measure

# 每个槽位最多留几次观测。横滚时尽量留下不同位置的，背景不同，投票才去得掉插画。
MAX_OBSERVATIONS = 6
# 翻页时和已收序列末尾比较的范围。
_TAIL = 48
# 对不上时往前找几帧。
_HISTORY = 8
# 盖着固定谱头的视图，不是同一屏的最多往前找这么多帧（闪过一两帧坏画面时用）。
_PANEL_HISTORY = 2
# 钉在画面上的号（“#29”）两次读数之间最多往后走这么多小节。
_PINNED_STEP = 40
# 小节号读得这么有把握时，号不同就一定不是同一个小节。
_SURE = 0.75


@dataclass
class Slot:
    id: int
    observations: list[Measure] = field(default_factory=list)
    seen: int = 0
    first_seconds: float = 0.0
    # 读出的小节号和把握（0~1）。order.arrange 填写。
    number: int | None = None
    number_score: float = 0.0
    # 画面全是滚动中途补看来的（Tracker.add 的 glimpse）。
    glimpsed: bool = False
    # 按画面上钉住的“#29”（FrameMeasures.pinned）数出来的“第几小节”，每帧一票。
    ordinals: Counter = field(default_factory=Counter)

    def absorb(self, other: "Slot") -> None:
        """把收重了的另一格并进来。只有滚动中途拖影画面的那一格不给这一格画面；这一格只有拖影画面时换成对方的。"""
        self.seen += other.seen
        if other.glimpsed and not self.glimpsed:
            return
        if self.glimpsed and not other.glimpsed:
            self.observations.clear()
            self.glimpsed = False
        # 被谱面框截断的观测（Measure.cut）让位给完整的观测。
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
            # 半截的谱行整行出现以后，半截的画面都不要了；整行收过的，不再换成半截的。
            if measure.clipped:
                return
            kept.clear()
            self.seen, self.first_seconds = 1, measure.seconds
        if len(kept) < 2:
            kept.append(measure)
            return
        # 位置和时间都和之前差不多时，只替换最后一次，保证 latest 总是最新的。
        # 原地不动的小节（整页翻的谱）背景动画也在变，隔一阵的帧一样有用。
        moved = min(_apart(measure, item) for item in kept[:-1])
        if moved >= max(12.0, measure.spacing):
            if len(kept) < MAX_OBSERVATIONS:
                kept.append(measure)
                return
            # 满了就挤掉和别人最近的那一个，留下的位置、时间尽量分散。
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


# 时间差折算成位移：隔一秒算挪了这么多像素。
_PIXELS_PER_SECOND = 20.0


def _apart(a: Measure, b: Measure) -> float:
    """两次观测差多远：位置差加上折算的时间差。"""
    return abs(a.left - b.left) + abs(a.top - b.top) + _PIXELS_PER_SECOND * abs(a.seconds - b.seconds)


@dataclass
class Transition:
    """相邻两帧之间怎么对上的。kind 是 motion、tail 或 new。"""

    seconds: float
    kind: str
    offset: tuple[float, float] = (0.0, 0.0)
    matched: int = 0
    added: int = 0


class Tracker:
    def __init__(self) -> None:
        self.slots: list[Slot] = []
        self.transitions: list[Transition] = []
        # 最近几帧，带着它比前一帧挪了多少（只记翻页途中补看的帧，别的记 None）。和上一帧对不上时（转场、闪过一帧放大画面），再往前找。
        self._history: list[tuple[FrameMeasures, list[Slot], tuple[float, float] | None]] = []
        # 近几帧各自的累计位移（和 _history 一一对应）；接不上位移的一帧（翻页、转场）换一个段号重新从 0 算。
        self._places: list[tuple[int, float, float]] = []
        # 上一次读到的钉住的号；它只读到过一次时，另记它前面那个号。
        self._pinned: int | None = None
        self._pinned_before: int | None = None
        # 色框停在没收到的一格上（露了一半）的那些帧的时刻，见 unseen_bars。
        self._unseen: list[float] = []
        # 整页视图里页面中仍有完整谱行没被收进来的那些帧的时刻，见 uncollected_page_rows。
        self._uncollected_rows: list[float] = []
        self._spacings: list[float] = []
        # 见过半截的谱行（Measure.clipped）：这是一行行往上翻的谱。
        self._stacked = False
        # 最近一次看到正在弹的那一小节（Measure.playing）在哪个槽位。
        self._playing: Slot | None = None
        self._next_id = 0
        # 每帧每行里左右紧挨着的几格（槽位 id，从左到右），一样的只记一次。号一格加一，order 拿它给读不出号的格定号。
        self.rows: set[tuple[int, ...]] = set()
        # 读过的号：号那块逐字节一样时结果也一样（画面停着时常见），只记号和把握。
        self._readings: dict[bytes, tuple[int, float] | None] = {}

    def add(self, current: FrameMeasures, glimpse: bool = False) -> list[Slot]:
        """收下一帧，返回这一帧每个小节对应的槽位（按阅读顺序）。

        glimpse：滚动中途补看的帧。滚动中有拖影，画面只给还没有停稳画面的槽位用（只在滚动中途整格露出的小节）；
        已有停稳画面的槽位只记一次看到。之后停稳的帧看到它时，换掉补看来的画面。不然拖影会挤掉停稳时的画面，读错音、读错号。"""
        if not current.measures:
            return []
        if self._zoomed(current):
            self.transitions.append(Transition(current.frame.seconds, "zoom"))
            return []
        measures = current.measures
        # 钉住的号只会往后走，一次不会走很远；别的是读错了，不用。
        # 退回去的号接得上再前面那个、上一个号又只读到过一次：读错的是上一个（63 读成 83，后面的 63、67 就都不认了）。
        if current.pinned is not None:
            for base in (self._pinned, self._pinned_before):
                if base is None and self._pinned is None or base is not None and base <= current.pinned <= base + _PINNED_STEP:
                    self._pinned_before = base if current.pinned != base else None
                    self._pinned = current.pinned
                    break
            else:
                current.pinned = None
        if current.beat is not None and not glimpse and not any(measure.left <= current.beat < measure.right for measure in measures):
            self._unseen.append(current.frame.seconds)
        if current.uncollected_rows and not glimpse:
            self._uncollected_rows.append(current.frame.seconds)
        for measure in measures:
            reading = self._read(measure)
            if reading is not None:
                measure.number, measure.number_score = reading
        assigned: list[Slot | None] = [None] * len(measures)
        kind = "new"
        offset = (0.0, 0.0)
        # 往前找时，跳过的那几帧已经挪了多少。只算翻页途中补看的帧：连续滚动的视频在普通帧之间也会往回跳（反复）。
        travelled: tuple[float, float] | None = (0.0, 0.0)
        place = (len(self.transitions), 0.0, 0.0)
        # 盖着固定谱头的横向视图翻屏时把正在弹的那一小节挪到最左边，只往后走，一屏常常只有一小节：
        # 隔了几帧又露出来的同一个样子，是后面一模一样的另一小节。只往回找到这一屏开头（和上一帧有同一格的帧），再早的不找。
        latest = {slot.id for slot in self._history[-1][1]} if self._history else set()
        # 弹到哪儿了（色框），按累计位移换算，一段里取走得最远的。钉着号的谱不用它，有反复时号靠得住。
        played: dict[int, float] = {}
        for (previous, _slots, _step), before in zip(self._history, self._places):
            if previous.beat is not None and self._pinned is None:
                played[before[0]] = max(played.get(before[0], -np.inf), previous.beat - before[1])
        self._stacked = self._stacked or any(measure.clipped for measure in measures)
        passed = self._passed(measures)
        for back, ((previous, previous_slots, step), before) in enumerate(zip(reversed(self._history), reversed(self._places))):
            if current.panel and back >= _PANEL_HISTORY and latest.isdisjoint(slot.id for slot in previous_slots):
                break
            beat = played[before[0]] + before[1] if before[0] in played else None
            motion = _match_motion(previous, previous_slots, current, travelled, glimpse, beat, passed, _cursors(previous, current))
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
        for measure, slot in zip(measures, final):
            if glimpse and slot.seen and not slot.glimpsed:
                slot.seen += 1
                continue
            if not glimpse and slot.glimpsed:
                slot.observations.clear()
            slot.glimpsed = glimpse
            slot.observe(measure)
            if measure.playing:
                self._playing = slot
        self._history.append((current, final, offset if kind == "motion" and glimpse else None))
        self._places.append(place)
        del self._history[:-_HISTORY], self._places[:-_HISTORY]
        return final

    def trial(self, first: int | None = None) -> Tracker:
        """试着往里加帧用的副本，原来的不动。观测和近几帧画面里的图追踪时只读不改，和原来的共用：
        整个深拷贝要把攒下的观测图再复制一份，收尾时内存一下多出几百 MB。
        first：接着要加的是第几帧，近几帧里不比它早的去掉（已经开的槽位和次数留着）。"""
        holders = [measure for slot in self.slots for measure in slot.observations]
        for found, slots, _step in self._history:
            holders += [found.frame, *found.measures, *(measure for slot in slots for measure in slot.observations)]
        shared = {id(value): value for item in holders for value in vars(item).values() if isinstance(value, np.ndarray)}
        copied = copy.deepcopy(self, shared)
        while first is not None and copied._history and copied._history[-1][0].frame.index >= first:
            copied._history.pop()
            copied._places.pop()
        return copied

    def _passed(self, measures: list[Measure]) -> list[set[int]]:
        """measures 每一格不会落到哪些槽位上（id）：正在弹的小节只往后走，它和它后面的格不会是已经弹过去的。
        一行行往上翻的谱，相邻几行常一模一样，翻页后看着像没动，只有正在弹的小节从行尾跳回了行首。
        上次弹到的那一小节末尾有粗线（反复线）的，可能真跳回去了，不算。"""
        found: list[set[int]] = [set() for _measure in measures]
        now = next((index for index, measure in enumerate(measures) if measure.playing), None)
        if self._stacked and now is not None and self._playing is not None and not _thick_end(self._playing.latest):
            before = {slot.id for slot in self.slots[: self.slots.index(self._playing)]}
            found[now] = before
            found[now + 1 :] = [before | {self._playing.id}] * (len(measures) - now - 1)
        return found

    def _read(self, measure: Measure) -> tuple[int, float] | None:
        """read_measure 的号和把握，号那块（连它上面一截、谱行开头那块）逐字节一样时直接用上次的。"""
        key = hashlib.blake2b(repr(measure.spacing).encode(), digest_size=16)
        for patch in (measure.label, measure.label_valid, above_label(measure)[0], measure.head_label, measure.head_label_valid):
            key.update(b"-" if patch is None else repr((patch.shape, patch.dtype.str)).encode() + patch.tobytes())
        digest = key.digest()
        if digest not in self._readings:
            reading = read_measure(measure)
            self._readings[digest] = None if reading is None else (reading.number, reading.score)
        return self._readings[digest]

    def _zoomed(self, current: FrameMeasures) -> bool:
        """线距和前面多数帧差得多：缩放动画、画中画，整帧不参与追踪。
        只是其中几个小节差得多（背景里一道道等距的横条也被当成了谱行）时，丢掉那几个，其余照常追踪。"""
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
        """没对上的小节开新槽位，插在本帧里它前面那个已知小节之后。那后面还有本帧没认出来的已知小节
        （滚动中少一根小节线，两格连成了一格），按前几帧的位置排在它左边的，也要越过去。"""
        added = 0
        # 前几帧里的小节按累计位移换算到本帧的 (top, left)。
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
                    # 本帧开头就出现的新小节（往回滚时）放在第一个已知小节之前。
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
        """整体位移对上了，却有小节对不上上一帧：上一帧里它被播放光标切成了两半、被遮住了，或者滚动中途拖影少了一根
        小节线、和旁边一格连成了一格。按累计位移往前几帧找同一位置、长相一样的小节，接到它的槽位上。"""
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
        """读出号的配对里只有不一样的、没有一样的：一屏只有两三格时，几十格以前的一段常和新的一屏一模一样，
        号读得不太准（每一对都不够 numbers_conflict）也看得出是另一段。"""
        pairs = [
            _same_number(slot.latest.number, measure.number)
            for slot, measure in zip(slots, measures)
            if slot.latest.number is not None and measure.number is not None and min(slot.latest.number_score, measure.number_score) >= _READ
        ]
        return bool(pairs) and not any(pairs)

    def _match_tail(self, measures: list[Measure], single: bool = True, passed: list[set[int]] | None = None) -> list[Slot | None] | None:
        """翻页后，本帧开头若接着已收序列的末尾，重叠的部分对上已有槽位。

        至少要连着对上两个小节。只对上一个时，多半是新页恰好以一样的小节开头。single：整帧只有一个小节时，对上一个也算。
        passed：每一格不会落到哪些槽位上，见 _passed。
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
            ) and not self._other_numbers(tail[start : start + span], measures):
                if best is None or span > best[1]:
                    best = (start, span)
        if best is None and single and len(measures) == 1:
            # 整帧只有一个小节（片头、淡入淡出以后）：和末尾某个槽位位置一样、长相一样，就是它又出现了。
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
    """这一帧里同一行、前一格的右边就是后一格的左边的，连成一串。"""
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
    """按钉住的号，第一整格是第几小节：号是最左边露了半截的那一小节的，第一整格是下一个；左边没有露半截的，就是第一整格的。"""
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
) -> tuple[tuple[float, float], list[Slot | None]] | None:
    """求两帧之间的整体位移，按位移把本帧小节对到上一帧的槽位。对不上返回 None。

    travelled：previous 之后、本帧之前跳过的那几帧已经挪了多少（None 是不知道）。
    glimpse：本帧是滚动中途补看的，有拖影。
    beat：到 previous 为止弹到了哪一列（previous 的坐标），不知道是 None。
    passed：每一格不会落到哪些槽位上，见 Tracker._passed。
    cursor：播放光标在两帧里各在哪一列，见 _cursors。"""
    old = previous.measures
    new = current.measures
    spacing = current.spacing
    tol_x = max(6.0, 0.4 * spacing)
    tol_y = max(4.0, 0.5 * spacing)
    candidates: list[tuple[float, float]] = []
    # 每一对长得像不像只算一次，下面挨个试位移时还要查。每个小节的缩略图只膨胀一次（cache）。
    cache: dict = {}
    alike = [[same_measure(a, b, cache) for b in new] for a in old]
    for i, a in enumerate(old):
        for j, b in enumerate(new):
            if alike[i][j]:
                candidates.append((float(b.left - a.left), b.top - a.top))
    if not candidates:
        return None
    # 两边最左一格的号都读得很准、后来的大 jump：号一格加一，它该落在前一屏的第 jump 格上。
    jump = new[0].number - old[0].number if numbers_conflict(old[0], new[0]) else 0
    run_old, run_new = _number_run(old), _number_run(new)
    # 相近的位移只算一次。
    offsets: list[tuple[float, float]] = []
    for candidate in sorted(candidates, key=lambda item: abs(item[0]) + abs(item[1])):
        if all(abs(candidate[0] - o[0]) > tol_x or abs(candidate[1] - o[1]) > tol_y for o in offsets):
            offsets.append(candidate)
    # 翻页滚动是单向的：回头拿更早的一帧比时，跳过的那几帧已经挪远了，总位移在这个方向上至少要走到一半。
    # 不然拍弦这类一连几小节长得一样的谱，翻页时会只挪一点点就和翻页前的几格对上，新的几小节被并掉。
    # 滚动中途有拖影，号常读错（125 读成 121、把握 0.64）：拿号去否位移时只认读得很准的。
    read = _SURE if glimpse else _READ
    ahead = travelled if travelled is not None and abs(travelled[0]) + abs(travelled[1]) > tol_x + tol_y else None
    best: tuple[tuple[bool, int, int, int, float], tuple[float, float]] | None = None
    for dx, dy in offsets:
        if ahead is not None and dx * ahead[0] + dy * ahead[1] < 0.5 * (ahead[0] ** 2 + ahead[1] ** 2):
            continue
        # 翻屏把下一小节挪到最左边，它和这一屏里的某一小节一模一样时，长相分不出挪了几格：按错的位移算，弹奏位置会倒退。
        # shortcut: 不认同一屏里往回跳的反复，见到这种视图又带反复记号、没有号的视频时再看反复线。
        if beat is not None and current.beat is not None and current.beat < beat + dx - 2.0 * spacing:
            continue
        still = abs(dx) <= tol_x and abs(dy) <= tol_y
        support = 0
        conflicts = 0
        expected = 0
        # 两边都读出了号（读得不太准也算）的配对里，号一样的和不一样的各几对。
        agree = disagree = 0
        # 有一格两边都清楚读出同一个号（两位以上，截剩一位的分不出是哪格）；号没读出来、只是号那块图对不上的有几对。
        proven = False
        blurred = 0
        # 位置、长相都对上，号却读得很准又不一样（numbers_conflict）的配对：不算进 support，单独数。
        refuted = 0
        # 钉着“#29”时，最左边配上的那一对，两边数出来的“第几小节”差多少。只看最左边的：少认一根小节线，它后面的都差一格。
        slip = 0
        # 两屏各自连成一串的号（_number_run），按这个位移有一对对不上。
        misnumbered = False
        # 正在弹的那一格（或它后面的）落回了已经弹过去的格子上。
        rewound = False
        used: set[int] = set()
        for j, b in enumerate(new):
            left = b.left - dx
            top = b.top - dy
            # 贴着画面边的那一格，上一帧里不一定收得到；真收到了的照样拿来比，只是不强求。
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
                    # 画面没动时不拿槽位的号去否：静止时光标压着号，180 也会读成 130、把握 0.74。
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
        # 翻屏的位移只靠一个长得像的小节撑着时，拿播放光标核对：按这个位移算光标倒退了，新屏上的就是另一个长得像的小节。
        if support == 1 and not still and cursor is not None and cursor[1] < cursor[0] + dx - 2.0 * spacing:
            continue
        # 两小节一循环的段落、一长串空小节，长相分不出错开了几格。
        if slip >= 2 or rewound and not agree:
            continue
        # 往回走的位移只靠一个长得一样的小节撑着：反复段里两种小节交替出现（A B A B），翻页时很容易碰巧对上一个，不算。
        forward = dx <= tol_x and dy <= tol_y
        if not forward and support < 2:
            continue
        # 滚动中的拖影、压在彩色背景上的淡号，图常对不上：已经有一格的号证明就是这个位移时，这些不算冲突。
        if proven and not disagree and not refuted:
            conflicts -= blurred
        # 音符都对得上、小节号却大半对不上：是换成了一段长得一样的新小节，不是没动。
        # 挪动了的位移，正好一半对不上也不要：整页翻到一段一样的反复（比如 100~101 和 102~103 一模一样）时，
        # 新页常正好能挪一下对上两个小节，号只读准了一个。
        if conflicts * 2 > support or (conflicts and conflicts * 2 == support and not still):
            continue
        # 谱面很小（线距七八个像素）时号读得都不太准，单看哪一对都不够"一定不同"；但真是同一批小节的话，
        # 两边读出的号大多该一样。读出号的配对里不一样的有两对以上、还比一样的多，就是翻到了一段长得一样的新小节
        # （整页视图里第 1 页末尾和第 2 页开头是同一段，翻页时被当成往上挪了一行，一整页小节被并掉）。
        # 只管挪动了的位移：画面没动时号常读得不准（有的视频静止的几帧里号一半读错），不能拿它否掉"没动"。
        # 画面没动时要更硬的证据：三对以上读出的号全不一样（整页翻过去，小节线恰好落在原处、节奏型又一样）。
        # 光标压着号只会读错一两个，其余还对得上。
        if disagree >= 2 and disagree > agree and (not still or (disagree >= 3 and agree == 0)):
            continue
        # 号很小、大多读不出来时（一行四小节、整行换成一模一样的反复，小节线落在原处），常常只有一格读准了号。
        # 有一格读得很准又不一样、没有一格读出一样的号：也是换了一行。
        if still and refuted and agree == 0:
            continue
        # 每行只有第一格印号、后面几格长得一样（一串整小节休止）：41～44 翻到 45～48，看上去像没动，或者只挪了一格（往回挪也算）。
        if jump >= 2 and agree == 0 and _lands_short(old, new[0], dx, dy, jump, tol_x, tol_y):
            continue
        # 谱是往左、往上走的。往回走的位移只在没有别的解释时才用。
        # 然后对上的越多越好，小节号冲突的越少越好（音符一样的相邻小节靠它分开）；
        # 再一样时位移越小越好（取帧够密时，真位移不到半个小节）。
        rank = (forward, -slip, support - conflicts, -conflicts, -(abs(dx) + abs(dy)))
        if best is None or rank > best[0]:
            best = (rank, (dx, dy))
    if best is None:
        return None
    dx, dy = best[1]
    still = abs(dx) <= tol_x and abs(dy) <= tol_y
    # 位移定了以后，落在同一位置的小节放宽来认：背景动画、音符弹跳、
    # 小节线差几像素都会让长相差一点，但位置和整体都对得上，就是同一个。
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
            # 一边的小节线偶尔差几像素。左右区间大部分重合就算同一位置。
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
    """两帧里播放光标各在哪一列：细彩线里去掉两帧都在原处的（彩色的谱头线），各剩一道才算。"""
    moved = [
        [x for x in frame.tinted_lines if all(abs(x - y) > 2.0 for y in other.tinted_lines)]
        for frame, other in ((previous, current), (current, previous))
    ]
    return (moved[0][0], moved[1][0]) if len(moved[0]) == len(moved[1]) == 1 else None


def _thick_end(measure: Measure) -> bool:
    """右小节线带一道粗线（反复线、终止线）：贴着它的一个线距里，从上到下贯穿五线谱的墨有近半个线距宽。双细线没这么宽。"""
    x, spacing = measure.right - measure.origin[0], measure.spacing
    top = measure.top - measure.origin[1]
    staff = measure.darkness[int(top) : int(top + 3 * spacing), int(x - spacing) : int(x + 0.5 * spacing)] >= 128
    return int((staff.mean(axis=0) >= 0.9).sum()) >= max(4, 0.45 * spacing)


def _number_run(measures: list[Measure]) -> dict[int, int]:
    """一屏里读出来的号正好一格加一（两个以上、没有一个例外）：返回第几格是几号，只到头尾两个读出来的号为止。
    单看一格把握不够时（122～125 翻到 126～129，每格的音又都一样），连成一串就很确凿。读错一个、中间有合并休止、
    小节线多认少认，都连不成一串，不下结论。被压住一位的（118 读成 18，147 读成 14）按最大的那个号补齐。"""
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
    """同一行里按这个位移，新一屏最左那格前面走过了几格，比号差（jump）少两格以上（小节线偶尔多认、少认一根，差一格不算）。
    走过的有合并休止时号本来就会跳，不下结论；整行都走过了的也不下结论。"""
    from video2score.order import is_multirest

    if max(abs(dy), abs(old[0].top - first.top)) > tol_y:
        return False
    row = [item for item in old if item.row == old[0].row]
    passed = [item for item in row if item.left + dx < first.left - tol_x]
    return len(passed) < len(row) and len(passed) <= jump - 2 and not any(is_multirest(item) for item in passed)


def numbers_conflict(left: Measure, right: Measure) -> bool:
    """两边都清楚地读到了小节号，而且号不同：一定不是同一个小节。"""
    if left.number is None or right.number is None or _same_number(left.number, right.number):
        return False
    return min(left.number_score, right.number_score) >= _SURE


def slot_conflict(slot: Slot, measure: Measure) -> bool:
    """槽位里读得最准的那次号和这个小节的号冲突。只比最近一次不够：翻页后那次常没读出号，
    长得像的和弦小节（一排三音和弦）就被并进了号早已读清楚的另一个小节。
    取的是好几帧里最准的一次，门槛用 _numbers_differ 的 0.7：有的视频号一直只读到 0.7 出头。
    位数不同不算：小节线、光标压住一位时 118 常读成 11、把握还有 0.8，分不出是不是同一个号。"""
    read = [item for item in slot.observations if item.number is not None]
    if not read or measure.number is None:
        return False
    best = max(read, key=lambda item: item.number_score)
    return len(str(best.number)) == len(str(measure.number)) and _numbers_differ(best, measure)


def _numbers_differ(left: Measure, right: Measure) -> bool:
    """两边的号都读得还算有把握（不到"一定不是同一个"那么准）、又不一样：算一处冲突。
    反复段里一模一样的小节翻页后正好落在原来的位置上，小节号是唯一能分开它们的东西。
    门槛 0.7：0.6 时两个一样的相邻小节的号读得含糊，被当成冲突，同一小节的位移没对上，丢了一个。"""
    if left.number is None or right.number is None or _same_number(left.number, right.number):
        return False
    return min(left.number_score, right.number_score) >= 0.7


def _same_number(left: int, right: int) -> bool:
    """号一样，或一边被截掉了前面的位（165 读成 65：滚动中途前一位常被小节线、光标压住）。"""
    return str(left).endswith(str(right)) or str(right).endswith(str(left))


# 比较配对的号是否一致时，读数要有这么有把握才算"读出了号"。
_READ = 0.6


def _numbers_same(left: Measure, right: Measure) -> bool:
    """两边的号都读出来了（0.6 以上）、而且一样：小节号那一块的图对不上（背景插画透过来、帧帧在变）也不算冲突。
    两次碰巧读成同一个错号的很少，门槛比 _numbers_differ 低。"""
    if left.number is None or left.number != right.number:
        return False
    return min(left.number_score, right.number_score) >= 0.6


def _was_visible(previous: FrameMeasures, left: float, right: float, top: float, tol_y: float) -> bool:
    """按这个位移倒推回去，上一帧里这个小节应当完整可见吗。

    小节线贴着画面边缘时检测不到，那个小节在上一帧里本来就不会被收，要留出一个线距。
    """
    x0, _y0, x1, _y1 = previous.box
    margin = previous.spacing
    if left < x0 + margin or right > x1 - margin:
        return False
    return any(abs(row - top) <= tol_y for row in previous.rows)


def unseen_bars(tracker: Tracker) -> list[float]:
    """正在弹、画面里却始终没露全的小节：各在视频第几秒。小节比一屏还宽时，前半在这一屏、后半在下一屏，收不到整格。
    连着三帧以上才算，翻屏那一两帧不算。"""
    runs: list[list[float]] = []
    for seconds in tracker._unseen:
        if runs and seconds - runs[-1][-1] <= 0.7:
            runs[-1].append(seconds)
        else:
            runs.append([seconds])
    return [round(run[0], 1) for run in runs if len(run) >= 3]


def uncollected_page_rows(tracker: Tracker) -> list[float]:
    """整页视图里连续两帧以上仍有完整谱行未被收录的时刻（秒），只用于整首提醒。"""
    runs: list[list[float]] = []
    for seconds in tracker._uncollected_rows:
        if runs and seconds - runs[-1][-1] <= 0.7:
            runs[-1].append(seconds)
        else:
            runs.append([seconds])
    return [round(run[0], 1) for run in runs if len(run) >= 2]


def ordered_slots(tracker: Tracker, min_seen: int = 3) -> list[Slot]:
    """最终的小节序列。

    只出现过一两帧的多半是翻页、转场时的残影；线距和全曲差很多的，是缩放动画里的画面；
    始终只露出半截谱行的（Measure.clipped），整行出现时另有槽位或者从没弹到。都不收。
    """
    kept = [slot for slot in tracker.slots if slot.seen >= min_seen and not slot.latest.clipped]
    if not kept:
        return kept
    typical = float(np.median([slot.latest.spacing for slot in kept]))
    # 追踪收重的小节在 order.arrange 里按读出的小节号合并。
    return [slot for slot in kept if abs(slot.latest.spacing - typical) <= 0.12 * typical]


def fragments(tracker: Tracker, min_seen: int = 3) -> list[Slot]:
    """只出现过一两帧的槽位（ordered_slots 不收的那些），线距和全曲一致的。留给 order.rescue 补漏。"""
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

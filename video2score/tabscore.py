"""把小节库里的五线谱节奏和 TAB 品位合在一起，写成带弦、品的 MusicXML。

Guitar Pro 8 和 MuseScore 都能导入 MusicXML，再从里面导出 .gp 和 MIDI。
"""

from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Callable, Sequence
from xml.sax.saxutils import escape

import cv2
import numpy as np

from video2score.images import read_gray
from video2score.header import key_signature
from video2score.inkcheck import tab_digit_ink
from video2score.measures import ABOVE_OVERLAP
from video2score.rhythm import (
    BASE, Event, _without_staff_lines, dashed_stem_event, fermatas, has_accidental, link_added, read_staff_rhythm, staff5, stem_event, whole_event,
)
from video2score.tab import (
    Bank,
    FretNote,
    Onset,
    adapted_tab_bank,
    bass_attacks,
    legato_letters,
    bends,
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
from video2score.tab_marks import loose_exits
from video2score.tabrhythm import multirest_digits, read_multirest, read_tab_rhythm, rest_digits_cut, time_signature
from video2score.tidy import geometry, has_multirest, simile_mark

# 下面这些名字搬到了子模块；这里照样导出，原来的导入路径都还能用。
from video2score.tabscore_model import (  # noqa: F401
    _ALTERS, _REST_PIECES, _STEPS, BASS_6, DIVISIONS, TUNINGS, Marks, ScoreMeasure, ScoreNote,
    _kind, _measure_keys, _rest_notes, _time, standard_tuning,
)
from video2score.tabscore_tuning import (  # noqa: F401
    _KEY_REFERENCE, _LETTERS, _SHARP_ORDER, _TUNE_SAMPLES, _check_key_changes, _fret_from_head,
    _HEAD_GAP, _check_heads, _settle_dead_frets, _settle_split_votes, _written_from_head, tuning_from_heads,
)
from video2score.tabscore_meter import (  # noqa: F401
    _METERS, _base, _choose, _copy_similes, _drop_held_tail, _expand_multirests, _fit_meter,
    _learn_rest_digits, _meter_outvoted, _next_numbered, _number_near, _repairable, _settle_meters,
    _with_base,
)
from video2score.tabscore_link import (  # noqa: F401
    _clear_tied, _from_reserve, _link_across_bars, _link_arcs, _link_bends, _link_filled, _link_slides, _link_ties, _link_vibrato, _merge_slurs,
    _PAIRS, _pair, _repair_pairs, _score_note, _slide_owners, _tie_arcs, _x_frets,
)
from video2score.tabscore_xml import (  # noqa: F401
    _LEVELS, _articulations_xml, _attributes, _beams, _mark_xml, _note_xml, _ornaments_xml, _spell,
    _stems, _technical_xml, write_musicxml, written_numbers,
)


@dataclass(frozen=True)
class _LoadedMeasure:
    """小节库里单小节的加载结果，替掉原来的无名五元组。"""

    record: dict
    images: list[np.ndarray]
    tab: object
    staff: object
    clean: np.ndarray | None


@dataclass
class MeasureFacts:
    """Phase 1（看图）提取出的单小节结构事实，供 Phase 2（assemble_score）使用。"""

    multirest_digits: list[np.ndarray] = field(default_factory=list)
    multirest_cut: bool = False
    has_multirest: bool = False
    simile: int = 0
    has_tab_ink: bool = False
    # 行首的谱头固定盖在画面左边，盖住了这一小节的开头。
    covered: bool = False


def _clean_measure_view(image: np.ndarray, record: dict, left: int | None = None, right: int | None = None):
    """按 measures.json 的一条记录构造 CleanMeasure 视图（集中一处拼装）。"""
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


def job_bass(job_dir: Path) -> bool | None:
    """作业 manifest 里记的乐器（run --instrument、界面上选的）。旧作业没记，返回 None。"""
    path = job_dir / "manifest.json"
    if not path.is_file():
        return None
    instrument = json.loads(path.read_text(encoding="utf-8")).get("instrument")
    return {"bass": True, "guitar": False}.get(instrument)


def score_marks(job_dir: Path) -> Marks:
    """读乐谱开头的调弦字母（measures/prefix.png）、第一小节行首的调号、上方的速度。

    谱号、调号单独一段印在反复线前面时，这一段并在前缀图里（measures._header_only），调号从前缀图读。
    谱号被裁在画面外、前缀图里只剩调号的，两个以上升降号才认（没有谱号作证，一个可能是乐器名的笔画）。
    """
    from video2score.header import _header_end, key_fifths
    from video2score.marks import read_tempo, read_tuning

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
        head = None  # 前缀图里没有谱号：只有乐器名、调弦字母
    if tab is not None and prefix is not None:
        standard = standard_tuning(len(tab.lines), marks.bass)
        if standard is not None:
            # 调弦字母在谱号左边。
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
    # 清洗图上 "=" 的细横常被多帧投票投掉：几张原图也各读一遍，取最多的。
    top = float(first["staff_top"]) + float(first["lines"][0])
    paths = [first["image"], first.get("raw"), *(first.get("raws") or [])]
    images = [read_gray(job_dir / path) for path in paths if path]
    spacing = float(first["spacing"])
    tempos = [found for image in images if image is not None and (found := read_tempo(image, top, spacing, tuple(first["bars"][:2]))) is not None]
    above_path = job_dir / "measures" / "tempo.png"
    if not tempos and above_path.is_file():
        # 速度印得高、小节图上沿把它截断了：读横跨上沿另截的那一条（旧作业没有这张图）。条的下沿在小节图上沿往下 ABOVE_OVERLAP 个线距。
        above = read_gray(above_path)
        extra = above.shape[0] - round(ABOVE_OVERLAP * spacing) if above is not None else 0
        found = read_tempo(above, top + extra, spacing, tuple(first["bars"][:2]), reach=above.shape[0] / spacing + 6.0) if above is not None else None
        tempos = [found] if found is not None else []
    if not tempos and len(library) > 1:
        # “Moderate ♩ = 181” 比第一小节宽，伸进了第二小节：两格在小节线处拼起来再读。
        second = library[1]
        right = [read_gray(job_dir / path) for path in (second["image"], second.get("raw"), *(second.get("raws") or [])) if path]
        shift = round(float(second["staff_top"]) + float(second["lines"][0]) - top)
        for image, other in zip(images, right):
            if image is None or other is None or shift:
                continue
            height = min(image.shape[0], other.shape[0])
            joined = np.hstack([image[:height, : int(first["bars"][1])], other[:height, int(second["bars"][0]) :]])
            found = read_tempo(joined, top, spacing, (int(first["bars"][0]), joined.shape[1]))
            tempos += [found] if found is not None else []
    marks.tempo = Counter(tempos).most_common(1)[0][0] if tempos else None
    return marks


def _prefix_meter(job_dir: Path, record: dict) -> Fraction | None:
    """第一小节左边前缀图里印的拍号：谱头单独一段印在反复线前面，或者谱号被裁在画面外。"""
    path = job_dir / "measures" / "prefix.png"
    image, staff = read_gray(path) if path.is_file() else None, staff5(record)
    start = _staff_start(image, list(staff.lines), staff.spacing) if image is not None and staff is not None else None
    if start is None:
        return None
    return time_signature((255 - image >= 110).astype(np.uint8), staff, (start, image.shape[1]), reach=image.shape[1] / staff.spacing, tall=1.0)[0]


def _staff_start(image: np.ndarray, lines: list[float], spacing: float) -> int | None:
    """五线谱上下各一个线距里第一列有墨的地方（行首的竖线或谱号）；没有墨返回 None。
    最左边是连着五线谱和 TAB 的大括号时，从它右边两个半线距内的行首竖线算起。"""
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
    """Phase 1 结尾：一次性从每小节干净图里提取合并休止数字、小节反复记号和休止格 TAB 墨迹，供纯推理阶段使用。"""
    facts: list[MeasureFacts] = []
    for measure, item, start in zip(measures, loaded, starts):
        record = item.record
        clean = read_gray(job_dir / record["image"])
        if clean is None:
            facts.append(MeasureFacts())
            continue
        spacing = float(record["spacing"])
        top = float(record["staff_top"]) + float(record["lines"][0])
        bars = (int(record["bars"][0]), int(record["bars"][-1]))
        digits = multirest_digits(clean, top, spacing, bars)
        cut = rest_digits_cut(clean, item.images, top, spacing, bars)
        geo = geometry(record["staff_top"], tuple(record["lines"]), record["layout"], record["kind"], spacing, bars[0], bars[1])
        ink = (255.0 - clean.astype(np.float32)) / 255.0
        has_rest = has_multirest(ink, geo)
        simile = simile_mark(ink, geo)
        tab_ink = False
        if not has_rest and not simile and all(note.rest or not note.frets or note.placeholder for note in measure.notes):
            check_start = start
            if measure.signature and (tab := item.tab) is not None:
                # 有的软件在 TAB 上也印拍号，它的两个数字不是漏了的音。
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
    """Phase 2（纯乐理与结构推理，不读任何图片或磁盘）：把逐格读出的候选音符组装为完整乐谱。

    顺序契约（经 70 首基线对调实测验证）：
    - 滑音与弧线四步强依赖顺序：_link_across_bars → _link_slides → _link_arcs → _merge_slurs；
    - _link_vibrato 必须在 _copy_similes / _expand_multirests / _drop_held_tail 之后，
      因为“下一个发声的音”要在单小节反复、多小节休止、去尾延音定型后才确定。
    """
    def record(stage: str) -> None:
        if trace is not None:
            trace(stage, measures)

    for measure, fact in zip(measures, facts):
        if fact.has_multirest:
            # 粗横杠、大号数字会被认成音：合并休止格里没有音，先清掉，免得去连线、按符头补品位。
            measure.notes, measure.meter = [], Fraction(0)
    _link_ties(measures)
    record("link_ties")
    # 滑音与弧线强顺序组：不可任意调换。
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
    # 揉弦配到下一个发声的音：放在抄单小节反复、按符头补音、去掉结尾延音小节之后，“下一个音”才是最后写出去的那个。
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
    """读一个作业的小节库，返回每小节的音符。progress 定期收到进度（也是取消的机会）。

    分为两半：Phase 1 读图提取每小节候选读数与结构事实；Phase 2（assemble_score）纯乐理推理，不碰图片。
    marks 是 score_marks 读出的谱面记号；调弦字母没读出时，这里按五线谱和 TAB 核对补上（tuning_from_heads），
    调用方接着拿它写 MusicXML，补占位音、推闷音和写出的调弦就是同一套。
    """
    say = progress or (lambda _text: None)
    library = json.loads((job_dir / "measures.json").read_text(encoding="utf-8"))
    loaded: list[_LoadedMeasure] = []
    for record in library:
        # 参考帧在前，后面是另外几帧（和参考帧对齐过）；每帧各读一遍再投票。
        paths = [record.get("raw") or record["image"]] + list(record.get("raws") or [])
        images = [read_gray(job_dir / path) for path in paths]
        images = [image for image in images if image is not None]
        clean = read_gray(job_dir / record["image"]) if record.get("raw") else None
        loaded.append(_LoadedMeasure(record, images, tab_staff(record), staff5(record), clean))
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
        # 没选乐器：6 条线以上的 TAB 当吉他（高音谱号），否则贝斯（低音谱号）。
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
        if image is not None and staff is not None and ending_bracket(image, staff.lines[0], staff.spacing, tuple(record["bars"])):
            measure.issues.append("上方印着房子记号（1.、2. 各走各的结尾），没写进谱里，请核对")
        later = loaded[index + 1] if index + 1 < len(loaded) else None
        if end and later is not None and images and later.images:
            from video2score.marks import read_repeat_times

            # 几帧各读一遍取最多的。没印“Nx”就是两遍。
            tops = (float(record["staff_top"]), float(later.record["staff_top"]))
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
    facts = _extract_facts(job_dir, loaded, measures, starts)
    if marks is None:
        marks = score_marks(job_dir)
    _tempo_changes(measures, loaded, marks.tempo)
    return assemble_score(measures, library, marks, facts, opening=opening, bass=bass, trace=trace)


def estimate_tempo(measures: list[ScoreMeasure]) -> int | None:
    """画面里没印速度时，按每格第一次出现在画面上的时间估速度（每分钟四分音符数，取整）。

    横向滚动、整页翻的谱都是一行（一页）一起换上来，换的时刻比播放到那儿早一个大致固定的提前量，
    所以"时间差 ÷ 拍数差"就是每拍的秒数。每格的起始拍按拍号累加（合并休止按展开后的小节数）。
    同一时刻出现的一批只取最前面那格；长得像的反复小节被合成了一格，时间取的是最早那次、出现帧数特别多，不用。
    每个点和后面 20 个点配对（拍数、时间都增加的），取中位数（Theil–Sen），不怕个别翻页晚了、反复跳回去。

    单拍子（3/4、5/4）和复拍子（6/8、9/8、12/8）混着用的曲子，换拍号时有两种走法：八分音符一样长（按四分音符数），
    或者拍子一样长（复拍子的一拍是附点四分音符）。两种都算一遍，取视频时间对得更齐的那种；
    速度按开头那个拍号的拍子折成四分音符（复拍子的附点四分 = 1.5 个四分音符），和 Guitar Pro 一样。
    点太少、或估出来不像速度（30~300 以外）时返回 None。
    """
    seen = sorted(measure.seen for measure in measures if measure.seen and measure.seconds is not None)
    if not seen:
        return None
    limit = 3 * seen[len(seen) // 2]
    fits = [_fit_tempo(measures, limit, lambda meter: Fraction(1))]
    if len({_compound(measure.meter) for measure in measures}) > 1:
        # 拍子一样长：复拍子按附点四分音符算一拍；开头是复拍子时，折回四分音符要乘 1.5。
        scale = Fraction(3, 2) if _compound(measures[0].meter) else Fraction(1)
        pulse = _fit_tempo(measures, limit, lambda meter: (Fraction(2, 3) if _compound(meter) else Fraction(1)) * scale)
        if pulse is not None and fits[0] is not None and pulse[1] < 0.8 * fits[0][1]:
            fits = [pulse]
    if fits[0] is None:
        return None
    tempo = int(round(60.0 / fits[0][0]))
    return tempo if 30 <= tempo <= 300 else None


def _compound(meter: Fraction | None) -> bool:
    """复拍子：6/8、9/8、12/8 这样（按印出来的拍号：八分、十六分音符为一拍单位，拍数是 3 的倍数且不止 3 拍）。"""
    if meter is None:
        return False
    beats, beat_type = _time(meter)
    return beat_type in (8, 16) and beats % 3 == 0 and beats > 3


def _fit_tempo(measures: list[ScoreMeasure], limit: int, weight) -> tuple[float, float] | None:
    """按 weight（每个四分音符折成几拍，随拍号变）累加起始拍，做 Theil–Sen：返回 (每拍秒数, 散布)。
    散布是两两配对得出的每拍秒数的四分位距 ÷ 中位数：越小，说明这样数拍子和视频时间越对得上。"""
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
    """第一个有五线谱的小节开头印的调号（升号数为正、降号数为负）。"""
    for item in loaded:
        record, images, staff, clean = item.record, item.images, item.staff, item.clean
        if staff is None or not images:
            continue
        image = clean if clean is not None else images[0]
        found = key_signature(image, list(staff.lines), staff.spacing, record["bars"][0], record["bars"][-1], bass)
        if found is None and clean is not None:
            # 清洗图上升号的竖笔偶尔在谱线处断开：一半以上的原图认出同一个调号也算。
            votes = Counter(
                item[0]
                for frame in images
                if (item := key_signature(frame, list(staff.lines), staff.spacing, record["bars"][0], record["bars"][-1], bass)) is not None
            ).most_common(1)
            return votes[0][0] if votes and votes[0][1] * 2 > len(images) else None
        return found[0] if found is not None else None
    return None


def _upscaled(job_dir: Path) -> bool:
    """这个作业的谱面是不是放大过才识别的（survey 判断的小谱面模式，记在 manifest 里）。"""
    path = job_dir / "manifest.json"
    if not path.is_file():
        return False
    mode = json.loads(path.read_text(encoding="utf-8")).get("sampling", {}).get("mode") or {}
    return float(mode.get("scale", 1.0)) > 1.0


def _without_cursor(image: np.ndarray, staff, tab, bars: Sequence[int]) -> np.ndarray:
    """播放光标（同一列上贯穿五线谱、又贯穿 TAB，上下都伸出一截的竖线；只有一两帧原图时投票去不掉）压着音：
    按两边的邻列补回去，明显比光标黑的像素是底下的符头、数字，留着。小节线、符干都不会上下都伸出谱表。"""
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
        # 光标两边各有一两列半深的边，各列深浅不一样。
        x0, x1 = first - 2, end + 2
        level = np.median(dark[above, x0:x1], axis=0)
        beside = np.minimum(dark[:, x0 - 1], dark[:, min(x1, dark.shape[1] - 1)])[:, None]
        patch = dark[:, x0:x1]
        patch[:] = np.where(patch > level + 25, patch, np.minimum(patch, beside))
    return (255 - dark).astype(image.dtype) if len(edges) else image


def _flag_tail(images: list[np.ndarray], tab, fret: FretNote) -> bool:
    """第一弦上的数字其实是 TAB 上方节奏符尾的尖：真的数字骑在弦上，弦下面还有半个字；符尾的尖整个在弦上方，弦从它底下连着过去。"""
    line = tab.lines[0]
    rows = slice(int(round(line + 0.12 * tab.spacing)), int(round(line + 0.35 * tab.spacing)) + 1)
    return fret.string == 1 and sum(bool(((255 - image[rows, fret.left : fret.right + 1]) >= 110).any()) for image in images) * 2 < len(images)


def _right_paren(fret: FretNote, frets: list[FretNote], spacing: float) -> bool:
    """带括号的数字右边，同一根弦上不到一个线距又冒出来的 1：是它的右括号。"""
    return fret.fret == 1 and not fret.dead and any(other.paren and other.string == fret.string and 0 < fret.x - other.x <= spacing for other in frets)


def _printed_rest(image: np.ndarray, staff, tab, x: float) -> bool:
    """有的软件在 TAB 上也印休止符，八分休止像个 7：同一列上 TAB 里有和五线谱上休止符一模一样的字形，就不是品位。"""
    spacing = staff.spacing
    ink = (255 - image) >= 110
    wide = int(round(0.7 * spacing))
    x0, y0 = int(round(x)) - wide, int(round(staff.lines[1] - 0.6 * spacing))
    glyph = _without_staff_lines(ink, list(staff.lines), spacing)[y0 : int(round(staff.lines[3] + 0.8 * spacing)), max(0, x0) : x0 + 2 * wide]
    region = _without_staff_lines(ink, list(tab.lines), tab.spacing)[int(tab.top - 0.5 * tab.spacing) : int(tab.bottom + 0.5 * tab.spacing), max(0, x0 - 4) : x0 + 2 * wide + 4]
    if not glyph.any() or glyph.shape[0] > region.shape[0] or glyph.shape[1] > region.shape[1]:
        return False
    # 一样的字形相关度在 0.8 以上，数字和休止符不到 0.5。
    return float(cv2.matchTemplate(region.astype(np.float32), glyph.astype(np.float32), cv2.TM_CCOEFF_NORMED).max()) >= 0.7


def _voted_stem(frames: list[np.ndarray], staff, bars: tuple[int, int], x: float, limit: tuple[float, float]) -> Event | None:
    """参考帧（第一张）上有符干时每帧都量，取多数帧的读法：背景里的暗影只在一两帧里压着符尾，时值和符头高度都会量错。一样多时信符杠符尾少的
    （影子只会添墨），还一样信参考帧。"""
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
) -> list[tuple[int, ScoreMeasure]]:
    """一小节几帧各读一遍，返回不同的读法和各自的票数（参考帧的读法排在最前）。

    品位先按位置投票合成一份；节奏每帧一种读法，最后在 _choose 里结合前后小节挑。
    """
    bars = tuple(record["bars"])
    number = record.get("number")
    if tab is None or not images:
        return [(1, ScoreMeasure(number, [], Fraction(1), 4, issues=["没有 TAB" if images else "小节图读不出"]))]
    image = images[0]
    readings = [read_frets(frame, tab, bank, bars=bars) for frame in images]
    frets = vote_frets(readings, tab.spacing)
    if clean is not None and clean.shape == image.shape:
        readings.append(read_frets(clean, tab, bank, bars=bars))
        frets = fill_frets(frets, readings[-1], tab.spacing)
        drop_ghost_slides(clean, tab, frets, (bars[0], bars[-1]))
    # 没过投票的零星读数留着：五线谱上有音、投票结果里这儿没数字时拿来用（播放高亮盖住了大半帧）。
    reserve = [note for reading in readings for note in reading]
    mark_arcs(image, tab, frets, bars=(bars[0], bars[-1]))
    if clean is not None and clean.shape == image.shape:
        # 参考帧被背景盖住时 "sl."、弧线常看不出来：清洗图（逐像素投票合成）上再找一遍，只补不删。
        mark_arcs(clean, tab, frets, bars=(bars[0], bars[-1]))
    loose_exits(images, clean if clean is not None and clean.shape == image.shape else None, tab, frets, (bars[0], bars[-1]))
    letters = [bass_attacks(frame, tab, (bars[0], bars[-1])) for frame in images + ([clean] if clean is not None and clean.shape == image.shape else [])]
    legato_letters(frets, letters, tab.spacing)
    if staff is not None:
        frets = [fret for fret in frets if not _flag_tail(images, tab, fret) and not _right_paren(fret, frets, tab.spacing)]
    groups = onsets(frets, tab.spacing)
    if staff is None:
        # 纯 TAB（Guitar Pro 那种）：节奏记号画在 TAB 下面。
        results = [read_tab_rhythm(frame, tab, bars, groups) for frame in images]
        # TAB 上方的记号（揉弦、推弦、拍勾弦字母、跳音点）和五线谱 + TAB 时一样按帧投票，清洗图也算一帧。
        frames = images + ([clean] if clean is not None and clean.shape == image.shape else [])
        trusted = len(frames) > len(images)
        waves = [vibratos(frame, tab, (bars[0], bars[-1])) for frame in frames]
        dots = [[(x, "staccato") for x in staccato_dots(frame, tab, (bars[0], bars[-1]))] for frame in frames]
        arrows = _vote_bends([bends(frame, tab, bank, (bars[0], bars[-1])) for frame in frames], tab.spacing)
        out: list[tuple[int, ScoreMeasure]] = []
        for votes, found in _distinct(results, lambda result: tuple((e.duration, e.rest, bool(e.notes)) for e in result.events)):
            notes = [_score_note(event, event.notes) for event in found.events]
            _attacks(notes, letters, tab.spacing, trusted=letters[-1] if trusted else None)
            _attacks(notes, dots, tab.spacing, trusted=None, kinds=("staccato",))
            _vibrato_notes(notes, waves, tab.spacing)
            total = sum((note.duration for note in notes), Fraction(0))
            measure = ScoreMeasure(number, notes, total, tab.strings, issues=list(found.issues))
            measure.signature, measure.new_meter = found.meter, found.signature_seen
            measure.bends = [(x, amount, tab.spacing) for x, amount in arrows]
            out.append((votes, measure))
        return out
    # 五线谱开头的拍号：两个粗体数字常被当成空心符头（全音符）。读出来了才用，读不出的多半不是拍号。
    # 几帧各读一遍，一半以上的帧读出同一个拍号才用。
    readings = [time_signature(((255 - frame) >= 110).astype(np.uint8), staff, bars, reach=9.0, tall=1.0) for frame in images]
    if all(found is None for found, _span in readings) and (
        _header_end_of(record, image) is not None or key_signature(image, list(staff.lines), staff.spacing, bars[0], bars[-1], bass) is not None
    ):
        # 行首小节的拍号在谱号、调号后面（四个升号以后离小节线快 10 个线距；谱号可能被裁在画面外）：放远一些再找一次。
        readings = [time_signature(((255 - frame) >= 110).astype(np.uint8), staff, bars, reach=13.0, tall=1.0) for frame in images]
    meters = [found for found, _span in readings]
    votes_for = [found for found in meters if found is not None and found <= Fraction(7, 4)]
    meter = None
    if votes_for and len(votes_for) * 2 >= len(meters):
        # 票数一样多时信参考帧（排在最前）。
        meter = max(votes_for, key=lambda found: (votes_for.count(found), found == meters[0]))
    span = next((found_span for found, found_span in readings if found == meter), None)
    margin = 0.5 * staff.spacing
    if meter is not None and span is not None:
        groups = [group for group in groups if not span[0] - margin <= group.x <= span[1] + margin]
    limit = (0, tab.top - 1.2 * tab.spacing)
    # 符干被窗口切到时读图窗口最多扩到这里：TAB 上沿之上 0.3 个线距（整页视图五线谱和 TAB 只隔三个多线距）。
    reach = (0, tab.top - 0.3 * tab.spacing)
    # 小节开头印的调号（行首、行中转调）：记下来，升降号那一段不读音。
    key = key_signature(clean if clean is not None and clean.shape == image.shape else image, list(staff.lines), staff.spacing, bars[0], bars[-1], bass)
    if start is None and key is not None and key[0] == opening:
        # 行首模板没对上，开头那个调号却在，它左边又认得出谱号：也是行首，粗体的 T、A、B 会被读成 1、8。
        # 谱号比调号还靠右的不是行首：背景线条粘着音符也会像谱号。
        clef = _header_end_of(record, clean if clean is not None and clean.shape == image.shape else image)
        start = clef if clef is not None and clef <= key[1] else None
    if key is None and clean is not None and opening is not None:
        # 清洗图上没认出调号（多帧合成时升号的竖笔偶尔对不齐）：一半以上的原图认出开头那个调号，就是行首重印的调号。
        # 别的调号不这样补：小节线后面紧挨着的八分音符（竖的符干加符尾）在几帧原图里会像个降号。
        found = [key_signature(frame, list(staff.lines), staff.spacing, bars[0], bars[-1], bass) for frame in images]
        same = [item for item in found if item is not None and item[0] == opening]
        if len(same) * 2 > len(images):
            key = max(same, key=lambda item: item[1])
    elif key is not None and clean is not None and abs(key[0]) == 1 and key[0] != opening and len(images) >= 3:
        # 清洗图上认出只有一个升降号的别的调号：一半以上的原图也认出它才算。小节线后面紧挨着的八分音符在清洗图上也会像个降号。
        # 两个以上的不这样查：原图上调号常被光标、高亮压住，真的转调多半帧认不出。
        found = [key_signature(frame, list(staff.lines), staff.spacing, bars[0], bars[-1], bass) for frame in images]
        if sum(item is not None and item[0] == key[0] for item in found) * 2 <= len(images):
            key = None
    if start is not None:
        # 行首谱号那一段 TAB 上的字母（T、A、B）不是品位。调号范围不算：误认的调号会吃掉真的品位。
        groups = [group for group in groups if group.x > start]
    if key is not None and any(group.x < key[1] + _KEY_TAB_GAP * staff.spacing for group in groups):
        # TAB 上调号底下和紧挨着的地方不会有品位：有就是小节开头的音符（符干加符尾像降号），不是调号。
        key = None
    if key is not None:
        start = max(start or 0, key[1])
    # 清洗图也当一帧读：只有一两帧原图时，原图上被背景盖住的音清洗图上常常是好的。
    frames = images + ([clean] if clean is not None and clean.shape == image.shape else [])
    results = [read_staff_rhythm(frame, staff, bars, limit=limit, thick=thick, reach=reach) for frame in frames]
    rests = [event.x for event in results[0] if event.rest and event.duration < Fraction(1, 2)]
    groups = [group for group in groups if not any(abs(x - group.x) <= 0.5 * tab.spacing and _printed_rest(image, staff, tab, x) for x in rests)]
    # 跳音的小点、重音记号、X 形符头按帧投票：背景里的碎块、连线的尖头只在一两帧里像个孤立的小点。重音取多数帧认出的那种。
    for attribute, absent in (("staccato", False), ("accent", None), ("x_head", False)):
        marked = [[(event.x, getattr(event, attribute)) for event in found if getattr(event, attribute)] for found in results]
        for found in results:
            for event in found:
                near = [next((value for x, value in frame if abs(x - event.x) < 0.5 * staff.spacing), None) for frame in marked]
                seen = [value for value in near if value]
                # X 有时整个音都没认出来：没认出这个音的帧不投票。
                voters = len(results) if attribute != "x_head" else sum(any(abs(other.x - event.x) < 0.5 * staff.spacing and not other.rest for other in frame) for frame in results)
                setattr(event, attribute, Counter(seen).most_common(1)[0][0] if len(seen) * 2 > voters else absent)
    # 和弦有几个符头：只让把这个音读成同样时值的帧投票，别的帧在这儿认出的是符尾、背景。一样多时取少的。
    counts = [
        Counter(other.heads for frame in results for other in frame if other.duration == event.duration and abs(other.x - event.x) < 0.5 * staff.spacing)
        for found in results for event in found
    ]
    for event, seen in zip((event for found in results for event in found), counts):
        event.heads = max(seen, key=lambda number: (seen[number], -number))
    waves = [vibratos(frame, tab, (bars[0], bars[-1])) for frame in frames]
    holds = [fermatas(frame, staff, (bars[0], bars[-1])) for frame in frames]
    ceiling = staff.bottom + 0.6 * staff.spacing
    arrows = _vote_bends([bends(frame, tab, bank, (bars[0], bars[-1]), ceiling) for frame in frames], tab.spacing)
    out = []
    direct: dict[int, int] = {}  # 每种读法有几处 TAB 上的音直接认出了符头
    for votes, events in _distinct(results, lambda found: tuple((e.duration, e.rest) for e in found), positions=lambda found: [e.x for e in found]):
        if meter is not None and span is not None:
            events = [event for event in events if not span[0] - margin <= event.x <= span[1] + margin]
            if any(event.x > span[1] for event in events) and not any(x < span[0] for x in [event.x for event in events if not event.rest] + [group.x for group in groups]):
                # 拍号印在所有的音、休止前面：左边没有音，那儿的“休止”是谱号、降号。拍号后面什么都没有的是行尾的提示拍号，不管。
                events = [event for event in events if event.x > span[1]]
        if start is not None:
            # 行首的谱号、调号那一段：升降号常被认成休止符。
            events = [event for event in events if event.x > start]
        for tip, _amount in arrows:
            # 推弦在五线谱上画成推到的音：被推的音右边一个小符头（常带还原号、升号），正对着 TAB 上的箭头。
            # 从被推的音到箭头尖右边一点，这一段认出来的"休止符"是它们。
            bent = max((event.x for event in events if not event.rest and event.x < tip), default=None)
            if bent is not None:
                events = [event for event in events if not (event.rest and bent < event.x <= tip + 0.5 * staff.spacing)]
        notes, issues = _pair(
            events, groups, tab.spacing, staff, lambda x: _voted_stem(frames, staff, bars, x, limit) or whole_event(image, staff, x, reach) or dashed_stem_event(image, staff, bars, x, limit),
            [note for note in reserve if start is None or note.x > start],
            link=lambda known, added: link_added(image, known, added, staff.spacing),
        )
        for note in notes:
            if note.frets and note.x is not None and note.staff_y is not None and all(fret.dead for fret in note.frets):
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
        measure.bends = [(x, amount, tab.spacing) for x, amount in arrows]
        direct[id(measure)] = sum(any(not event.rest and abs(event.x - group.x) <= 0.5 * tab.spacing for event in events) for group in groups)
        out.append((votes, measure))
    # 闷音的 X 在选中的那种读法里没量出高度时，用别的读法量到的。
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
    # 票数一样多时先用认出符头多的那种（靠 TAB 位置补出来的音不知道符杠连着谁）；还一样就信参考帧。
    out.sort(key=lambda item: -direct[id(item[1])])
    return out


def _attacks(
    notes: list[ScoreNote],
    letters: list[list[tuple[float, str]]],
    spacing: float,
    trusted: list[tuple[float, str]] | None = None,
    kinds: tuple[str, ...] = ("slap", "pop", "palm"),
) -> None:
    """拍弦、勾弦：TAB 上方正对着音的 S / P，一半以上的帧都看到才算（背景里的碎块只在一两帧里像个字母）；
    清洗图（逐像素投票合成的）上看到的直接算：原帧里 P 常和叠在下面的 "H"、弧线粘成一块认不出。
    击弦、勾弦弧线上的 "H"、"P" 印在两个音中间，离音 0.5 个线距以上，不算。"""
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
    """拍弦、勾弦的 S / P 印在五线谱上方（不在 TAB 上方）的谱。整首一起看才定，不然小节号、和弦名里像 S、P 的字会混进来：

    每格一半以上的帧都看到的字母，按横坐标配上最近的音；S、P 各有 4 个以上，字高一样（差 12% 以内），
    而且字母和音的左右错位是同一个数（字母常比符头偏右一点，同一首里每个都偏一样多，差 0.2 个线距以内）的占八成以上，
    才算这首的拍勾弦印在这里。击勾弦弧线上的 "P" 印在两个音中间，错位对不上，不算。
    上头被小节图上沿切了一点的（高音上面的字母）不参加定整首，定下来以后剩六成半以上高的也收。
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


def _tempo_changes(measures: list[ScoreMeasure], loaded: list[_LoadedMeasure], tempo: int | None) -> None:
    """中途印的 "♩ = 数字"：一半以上的帧读出同一个数、和前面的速度不一样，就提醒一句（谱里只写开头的速度）。"""
    from video2score.marks import read_tempo

    for index, (measure, item) in enumerate(zip(measures, loaded)):
        staff = item.staff or item.tab
        if index == 0 or staff is None or not item.images:
            continue
        spacing = float(item.record["spacing"])
        read = Counter(read_tempo(image, staff.top, spacing, tuple(item.record["bars"])) for image in item.images)
        value, votes = read.most_common(1)[0]
        if value is None or 2 * votes <= len(item.images) or value == tempo:
            continue
        tempo = value
        measure.issues.append(f"这里印着速度 {value}，只写了开头的速度，请自己改")


def _vote_bends(readings: list[list[tuple[float, float]]], spacing: float) -> list[tuple[float, float]]:
    """推弦箭头按位置投票：一半以上的帧在 0.6 个线距以内看到才算，幅度取最多的读法。"""
    pooled = sorted((x, amount) for frame in readings for x, amount in frame)
    clusters: list[list[tuple[float, float]]] = []
    for item in pooled:
        if clusters and item[0] - clusters[-1][-1][0] <= 0.6 * spacing:
            clusters[-1].append(item)
        else:
            clusters.append([item])
    out = []
    for cluster in clusters:
        if len(cluster) * 2 > len(readings):
            amounts = [amount for _x, amount in cluster]
            out.append((float(np.median([x for x, _a in cluster])), max(amounts, key=amounts.count)))
    return out


def _vibrato_notes(notes: list[ScoreNote], waves: list[list[tuple[float, float]]], spacing: float) -> None:
    """揉弦：波浪线左端正对着的那个音（左右 0.8 个线距以内），一半以上的帧都看到才算。
    波浪线底下的延音（括号音，常在下一小节）也算揉弦：GP 在延音上照样写揉弦。"""
    if not waves:
        return
    for note in notes:
        if note.rest or not (note.frets or note.tie_from_previous):
            continue
        # 延音在 TAB 上常不写数字：按符头的位置看。
        x = note.frets[0].x if note.frets else note.x

        def under(left: float, right: float) -> bool:
            return abs(left - x) <= 0.8 * spacing or (note.tie_from_previous and left - 0.8 * spacing <= x <= right)

        seen = sum(any(under(left, right) for left, right in frame) for frame in waves)
        if seen * 2 > len(waves):
            note.marks.add("vibrato")


def _fermata_notes(notes: list[ScoreNote], holds: list[list[float]], spacing: float, trusted: list[float] | None = None) -> None:
    """延长记号归横坐标最近的那个音（1.5 个线距以内），一半以上的帧或清洗图上看到才算。"""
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
    """每一格里行首那一段（谱号、调号）结束的列：用最前面几格切出的行首模板去对（和排版时认行首小节一样），对不上是 None。"""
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
        # 只有切出行首那一段的那一格自己对得上，又不是第一格：切出来的不是谱头，是小节开头的音。
        starts = [None] * len(starts)
    return [start if start is not None else _sticky_clef(item) for start, item in zip(starts, loaded)]


def _sticky_clef(item: _LoadedMeasure) -> int | None:
    """行首的谱头固定盖在画面左边时，翻页后第一小节从它底下露出来：格子里头还有一条连着五线谱和 TAB 的竖线，后面跟着谱号。
    返回谱号结束的列。左边线本身就是这条竖线的是普通的行首，不归这里管。"""
    from video2score.header import _clef_end

    image, staff, tab = item.clean if item.clean is not None else (item.images[0] if item.images else None), item.staff, item.tab
    if image is None or staff is None or tab is None:
        return None
    left, right = int(item.record["bars"][0]), int(item.record["bars"][-1])
    x0 = left + int(round(0.5 * staff.spacing))
    band = (255 - image[int(staff.top) : int(tab.bottom), x0 : left + int(4 * staff.spacing)]) >= 110
    whole = np.flatnonzero(band.mean(axis=0) >= 0.97) if band.size else np.array([], int)
    end = _clef_end(image, list(staff.lines), staff.spacing, x0 + int(whole[-1]), right) if whole.size else None
    # 谱号右边还有两个点；后面的音，中心离谱号总有大半个线距。更近的是被谱头盖得只剩一条边的数字。
    return end + int(round(0.8 * staff.spacing)) if end is not None else None


def _cut_merged(loaded: list[_LoadedMeasure]) -> list[_LoadedMeasure]:
    """截图时一格里混进了后一小节（那条小节线在五线谱上被画面里的东西挡住了，只在 TAB 上看得见）：
    这一格比一般的小节宽得多、TAB 中间有一条贯穿所有弦线的竖线、后一格正好是下一个号，就只留竖线左边那段。"""
    widths = [item.record["bars"][-1] - item.record["bars"][0] for item in loaded]
    if not widths:
        return loaded
    typical = float(np.median(widths))
    out: list[_LoadedMeasure] = []
    for index, item in enumerate(loaded):
        record, images, tab, staff, clean = item.record, item.images, item.tab, item.staff, item.clean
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
        out.append(_LoadedMeasure(record, images, tab, staff, clean))
    return out


def _inner_bar(image: np.ndarray, tab, left: int, right: int) -> int | None:
    """TAB 第一弦到最后一弦之间、九成以上的行都有墨的细竖线（不挨着两边的小节线）。"""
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
    thin = [group for group in groups if len(group) <= 4]
    return int(round(np.mean(thin[0]))) if thin else None


def _header_end_of(record: dict, image: np.ndarray) -> int | None:
    """行首小节里谱号、调号结束的列（没有谱号是 None）。"""
    from video2score.header import _header_end

    try:
        return _header_end(_clean_measure_view(image, record))
    except (IndexError, ValueError):
        return None


def _distinct(results: list, key, positions=None) -> list[tuple[int, object]]:
    """不同的读法和票数，按第一次出现的先后（参考帧最前）。

    给了 positions（每种读法里各个音的横坐标）时，同一种读法的几帧里挑各音位置离中位数最近的那帧当代表：
    时值序列一样、却有一帧把别处的墨认成了音、漏掉了真的那个，不能因为它是参考帧就用它。"""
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
            chosen = members[int(np.argmin(deviation))]
        out.append((len(members), results[chosen]))
    return out


def _notes_from_heads(measures: list[ScoreMeasure], marks: Marks) -> None:
    """五线谱上有音、TAB 上没读出数字、又接不上前一个音（占位休止）：按符头在五线谱上的高度推出音高，
    放在同一小节里前后最近那个音所在的弦上（品位 0~24 才用）；整小节时值对得上拍号时才补，对不上的多半是多认的符头。
    前一个音是推弦的：这是推上去以后延着的音（GP 在 TAB 上不写数字，五线谱上画推到的音高），接成推弦那个音的延音。"""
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
        tuning = marks.tuning if marks.tuning and len(marks.tuning) == strings else standard_tuning(strings, marks.bass) or TUNINGS[4]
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
                # 五线谱上看到了延音弧线、和前一个音一样高：是前一个音的延音（前一个音自己可能也是刚按符头补的）。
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
                # 整小节就这一个音：挑离前后小节的把位最近的弦。
                hand = float(np.median([item.fret for item in neighbours]))
                candidates.sort(key=lambda string: abs((_fret_from_head(note.staff_y, string, tuning, fifths, bass) or 99) - hand))
            # 前后小节里弹过同一个音高的，照用它的弦和品。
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


# 调号右端到 TAB 上第一个品位至少隔这么多个线距（第一个音的符头在调号后面）。
_KEY_TAB_GAP = 1.0


def summary(measures: list[ScoreMeasure]) -> dict[str, int]:
    notes = sum(len([n for n in m.notes if not n.rest]) for m in measures)
    return {
        "measures": len(measures),
        "notes": notes,
        "measures_with_issues": sum(1 for m in measures if m.issues),
    }

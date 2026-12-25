"""一次转换：取视频 → 逐帧切小节 → 追踪去重 → 清洗 → 重新排版成 PDF。"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import cv2
import numpy as np

from video2score.images import read_gray, write_image
from video2score.clean import CleanMeasure, render_above, render_prefix, render_slot
from video2score.frames import frames_between, iter_frames, video_info
from video2score.header import Header, content_start, erase_label_after_header, extract_header
from video2score.issues import build_entry, classify_issue
from video2score.tidy import geometry, has_multirest
from video2score.jobs import Cancelled, MANIFEST_VERSION, check_formats, load_manifest, new_job_dir, relative_to_job, replace_text, save_manifest
from video2score.layout import layout_rows, paginate, write_pdf
from video2score.measures import PAD_ABOVE, FrameMeasures, MeasureFinder, join_turn
from video2score.paths import UPLOADS_DIR
from video2score.ocr import read_measure
from video2score.order import arrange, gaps, rescue
from video2score.tabscore import ScoreMeasure, estimate_tempo, read_job, score_marks, write_musicxml, written_numbers
from video2score.tabscore import summary as tab_summary
from video2score.source import classify_source, fetch_video
from video2score.survey import survey
from video2score.track import Slot, Tracker, fragments, ordered_slots, summary, uncollected_page_rows, unseen_bars
from video2score.videoinfo import VideoInfo, lookup

# 取帧间隔。要让相邻两帧之间谱面的位移小于半个小节。
DEFAULT_SAMPLE_EVERY = 0.33


@dataclass
class Options:
    notation: str | None = None
    start_sec: float = 0.0
    end_sec: float | None = None
    sample_every: float = DEFAULT_SAMPLE_EVERY
    ratios: tuple[float | None, float | None, float | None, float | None] = (None, None, None, None)
    debug: bool = False
    # 除了 score.musicxml 另外导出的格式："gp"、"gpx"、"gp5"、"pdf"（按识别结果重新排版的谱）。
    exports: tuple[str, ...] = ()
    # 本地视频的原视频链接：用来查曲名、原唱，页脚印上出处。
    link: str | None = None
    # 乐器："bass" 或 "guitar"（用户选的）。None 是没选：按 TAB 线数猜，6 弦贝斯会被当成吉他。
    instrument: str | None = None
    # False：截图谱做完就停，不读 TAB、不导出（调用方随后自己调 write_tab_score，比如基准测试要换曲名、拿读出的小节）。
    tab: bool = True


def run(
    source: str,
    options: Options | None = None,
    *,
    progress: Callable[[str], None] | None = None,
) -> Path:
    options = options or Options()
    check_formats(options.exports)
    if options.instrument not in (None, "bass", "guitar"):
        raise ValueError(f"乐器只能是 bass 或 guitar：{options.instrument}")
    say = progress or (lambda _text: None)
    kind, ref = classify_source(source)
    job_dir = new_job_dir()
    manifest: dict[str, Any] = {
        "version": MANIFEST_VERSION,
        "source": {"type": kind, "ref": ref},
        "status": "running",
        "pid": os.getpid(),
        "artifacts": {},
    }
    if options.instrument:
        manifest["instrument"] = options.instrument
    # 一开始就写下来：进程半路被杀，界面上还能看见这个作业。
    save_manifest(job_dir, manifest, strict=False)
    try:
        if is_pdf(kind, ref):
            _run_pdf(job_dir, manifest, Path(ref), options, say)
        else:
            _run_video(job_dir, manifest, source, kind, options, say)
        save_manifest(job_dir, manifest)
        return job_dir
    except Cancelled:
        # 用户不要了：不留半截作业。刚关掉的文件可能还被杀毒软件占着，没删干净就等一下再删。
        for _ in range(20):
            shutil.rmtree(job_dir, ignore_errors=True)
            if not job_dir.exists():
                break
            time.sleep(0.05)
        raise
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        manifest.pop("pid", None)
        save_manifest(job_dir, manifest, strict=False)
        raise


def is_pdf(kind: str, ref: str) -> bool:
    return kind == "local" and Path(ref).suffix.lower() == ".pdf"


def _rescan_tail(tracker: Tracker, found: Iterable[FrameMeasures], first: int | None = None) -> list[Slot]:
    """补看结尾的几帧，返回要接在最后一格后面的小节。原有的槽位不动。
    first：补看从第几帧开始；它前面的采样帧才接得上（追踪认定谱只往前走，更早的帧不能接在后面）。

    只收补看帧里出现在原来最后一格右边、补看后够次数的：谱面淡出时同一屏的小节常认不出来、
    另起了槽位，它们排在中间或开头，多看几帧也会凑够次数。原有槽位也不收淡出帧的观测，免得被换成淡掉的画面。
    """
    kept = ordered_slots(tracker)
    if not kept:
        return []
    known = {slot.id for slot in kept}
    trial = tracker.trial(first)
    following: set[int] = set()
    for item in found:
        ids = [slot.id for slot in trial.add(item)]
        if kept[-1].id in ids:
            following.update(ids[ids.index(kept[-1].id) + 1 :])
    return [slot for slot in ordered_slots(trial) if slot.id in following and slot.id not in known]


def _open_tail(video: Path, finder: MeasureFinder, slots: list[Slot]) -> list[Slot]:
    """视频在最后一小节露全之前就切走：最后一格右边谱线一直延到画面边上，收尾线始终没进画面。
    这时把最后一格右边到画面边上这一段收作截断的最后一格（只露出一小截的不收）。
    结尾翻回前面某一页的不收：这一行里读得清的号（两格以上）全是前面收过的。"""
    seen = slots[-1].latest
    with contextlib.closing(frames_between(video, seen.frame, seen.frame + 1)) as frames:
        found = next((finder(frame, open_end=True) for frame in frames), None)
    # 只看最后一行：上面几行右边延到边上的谱线在下一行接着。
    if found is None or any(measure.row > seen.row for measure in found.measures):
        return []
    row = [measure for measure in found.measures if measure.row == seen.row]
    owned = Counter(slot.latest.number for slot in slots if slot.latest.number is not None and slot.latest.number_score >= 0.7)
    clear = [reading.number for measure in row if not measure.cut and (reading := read_measure(measure)) is not None and reading.score >= 0.7]
    if len(clear) >= 2 and all(owned[number] >= 2 for number in clear):
        return []
    tolerance = max(3.0, 0.3 * seen.spacing)
    whole = [measure.right - measure.left for measure in row if not measure.cut]
    for measure in row:
        if (
            measure.cut
            and abs(measure.left - seen.right) <= tolerance
            and whole
            and measure.right - measure.left >= 0.6 * float(np.median(whole))
            and all(other.right <= seen.right + tolerance for other in row if other is not measure)
        ):
            return [Slot(-10_000, [measure], seen=1, first_seconds=measure.seconds)]
    return []


def page_turned(before: FrameMeasures, after: FrameMeasures) -> bool:
    """两帧的小节大半对不上：画面挪过了（翻页、滚动）。光标挡住一道小节线不算。

    按整个小节（左右两道线都在原位）比，不按单道线：滚动后碰巧有一两道线落回原来的横坐标很常见。"""
    tolerance = max(3.0, 0.3 * after.spacing)
    kept = sum(
        1
        for measure in after.measures
        if any(abs(measure.left - old.left) <= tolerance and abs(measure.right - old.right) <= tolerance for old in before.measures)
    )
    return kept < 0.5 * len(after.measures)


def _last_bar(found: FrameMeasures) -> int:
    return max(measure.right for measure in found.measures)


def moved(before: FrameMeasures, after: FrameMeasures) -> bool:
    """两帧挨着的帧之间谱面挪了：后一帧的小节线大半不在前一帧的小节线上。
    谱带淡出时小节线只会消失、不会挪，留下的都还在原处。只看位置不看长相：快速滚动时一帧就挪近一个小节宽，长相对不准。"""
    tolerance = max(3.0, 0.3 * after.spacing)
    old = [x for measure in before.measures for x in (measure.left, measure.right)]
    new = {x for measure in after.measures for x in (measure.left, measure.right)}
    stayed = sum(1 for x in new if any(abs(x - y) <= tolerance for y in old))
    return stayed < 0.5 * len(new)


def _run_video(job_dir: Path, manifest: dict[str, Any], source: str, kind: str, options: Options, say: Callable[[str], None]) -> None:
    say("取视频……")
    video = fetch_video(source, kind, job_dir / "download", say)
    video_of(manifest, options.link, say)
    fps, frame_count = video_info(video)
    say("看谱面是哪一种……")
    mode = survey(video, start_sec=options.start_sec, end_sec=options.end_sec, ratios=options.ratios)
    say(f"  {mode.describe()}")
    tracker = Tracker()
    finder = MeasureFinder(options.ratios, mode.scale, mode.layout == "page")
    sampled = 0
    # 最后一次找到谱面的帧，和它之后第一个没找到的采样帧。
    last_seen: int | None = None
    gone: int | None = None
    say("逐帧找小节……")
    # closing：半路取消时马上关掉视频文件，不然 Windows 上删不掉作业目录。
    with contextlib.closing(iter_frames(video, sample_every=options.sample_every, start_sec=options.start_sec, end_sec=options.end_sec)) as frames, contextlib.closing(finder.scan(frames)) as scanned:
        previous: FrameMeasures | None = None
        still = False  # 上两次采样之间画面没动
        turning = False  # 正在逐帧补看一次翻页（翻页滚动可能跨好几个采样间隔，一直补看到画面停下）
        # 翻页途中的帧（补看的帧标 True）：停稳在新的一页上才收。片尾动画谱面散开、飞走时也像翻页，
        # 但停不下来、谱面就没了，那时补看的帧扔掉，不然残影会攒够次数变成小节。
        pending: list[tuple[FrameMeasures, bool]] = []
        # 翻页前停稳的最后一帧。翻页停稳后和新一页的第一帧一起记到 turned，等新一页快翻走时再拼被画面边缘截断的那一小节
        # （measures.join_turn）：刚翻过来时光标常压在新一页开头，两页重叠的正是那一小块。先拿快翻走的那帧拼，拼不上（谱面淡出）再拿第一帧。
        before_turn: FrameMeasures | None = None
        turned: tuple[FrameMeasures, FrameMeasures] | None = None
        # 这一页停稳的帧里小节线收到最右边的那帧：光标正压在小节线上的那帧，那条线会被当成光标去掉。
        steady: FrameMeasures | None = None
        joined: list[Slot] = []

        def join() -> None:
            if turned is None:
                return
            left, right = turned[0].measures[-1], turned[1].measures[0]
            if left.number is not None and right.number == left.number + 1 and min(left.number_score, right.number_score) >= 0.7:
                return  # 两页的号接得上，没有哪一格被截断
            piece = join_turn(turned[0], steady or previous, finder) or join_turn(*turned, finder)
            if piece is not None:
                joined.append(Slot(-1 - len(joined), [piece], seen=1, first_seconds=piece.seconds))

        for frame, found in scanned:
            sampled += 1
            settled = found is not None
            if found is not None and previous is not None:
                jumped = page_turned(previous, found)
                if jumped:
                    join()
                    turned = None
                if jumped and still and not turning:
                    before_turn = steady or previous
                turning = jumped and (still or turning)
                if turning:
                    # 整屏翻页时翻页前最右边那一小节只露半截，翻页后又出了画面，只有滚动中途的几帧整格露出来：逐帧补看。
                    with contextlib.closing(frames_between(video, previous.frame.index + 1, frame.index)) as between:
                        middles = [seen for _, seen in finder.scan(between) if seen is not None]
                    # 只有补看的帧里谱面确实在挪才算翻页滚动：谱带淡出时小节线一条条消失，也会大半对不上，
                    # 那时逐帧补看只会把残影攒成小节（拆开结尾的合并休止）。
                    chain = [previous, *middles, found]
                    turning = any(moved(a, b) for a, b in zip(chain, chain[1:]))
                    pending.extend((seen, True) for seen in (middles if turning else []))
                settled = not jumped
                if not jumped and still and found.measures and (steady is None or page_turned(steady, found) or _last_bar(found) >= _last_bar(steady)):
                    steady = found
                elif jumped:
                    steady = None
                still = not jumped
            if found is not None and turning:
                pending.append((found, False))
            else:
                for seen, glimpse in pending:
                    if settled or not glimpse:
                        tracker.add(seen, glimpse=glimpse)
                if pending and settled and found is not None and before_turn is not None:
                    turned = before_turn, found
                before_turn = None
                pending = []
                if found is not None:
                    tracker.add(found)
            if found is not None:
                previous = found
                last_seen, gone = frame.index, None
            else:
                # 谱面没了（转场、黑屏）：“停着”“正在翻页”都作废，不然谱面回来时整段空白会被当成翻页逐帧补看。
                still = turning = False
                if last_seen is not None and gone is None:
                    gone = frame.index
            if sampled % 100 == 0 and frame_count:
                say(f"  {frame.index / frame_count:.0%}  已收 {len(tracker.slots)} 个小节")
        join()
        for seen, glimpse in pending:
            if not glimpse:
                tracker.add(seen)
    late: list[Slot] = []
    if last_seen is not None and gone is not None:
        # 视频常在最后一小节刚整格露出来时就切走，采样帧前后那几帧才看得到它：最后一次采样的前后两段都逐帧补看
        # （只看后一段的话，采样正好落在切走前一两帧时，这一格凑不够次数）。
        # 前一段从追踪收下的倒数第二帧往后看，翻页时已经补看过的不重复数。
        tracked = [item[0].frame.index for item in tracker._history[-2:]]
        first = last_seen + 1
        if len(tracked) == 2 and tracked[1] == last_seen:
            first = max(tracked[0], last_seen - max(1, int(round(options.sample_every * fps)))) + 1
        with contextlib.closing(frames_between(video, first, gone)) as frames:
            unseen = (frame for frame in frames if frame.index != last_seen)
            late = _rescan_tail(tracker, (found for _, found in finder.scan(unseen) if found is not None), first)
    manifest["sampling"] = {
        "every": options.sample_every,
        "frames": sampled,
        "fps": round(fps, 3),
        "polarity": finder.polarity,
        "mode": mode.to_json(),
        "transitions": summary(tracker),
    }
    slots = ordered_slots(tracker) + late
    if slots:
        slots += _open_tail(video, finder, slots)
    if not slots:
        raise RuntimeError("没有找到完整的小节。请确认画面里有谱线和小节线，或用 --crop-* 指定谱面区域。")
    say("读小节号……")
    opening = slots[0]
    slots, numbering = arrange(slots, tracker.rows)
    # 号断了档的地方，到只出现过一两帧的碎片里找回来。
    late_ids = {slot.id for slot in late}
    slots, rescued = rescue(slots, [slot for slot in fragments(tracker) if slot.id not in late_ids] + joined, opening)
    manifest["numbers"] = {
        "read": numbering.read,
        "total": numbering.total,
        "moved": numbering.moved,
        "merged": numbering.merged,
        "split": numbering.split,
        "cleared": numbering.cleared,
        "rescued": rescued,
        "jumps": gaps(slots),
    }
    manifest["unseen"] = unseen_bars(tracker)
    manifest["uncollected_rows"] = uncollected_page_rows(tracker)
    if options.debug:
        _write_debug(job_dir, tracker, slots)
    # 调试输出是最后一个用到追踪观测的：写完就放掉这些整帧大小的图，再到 _finish 里读 TAB。
    tracker.slots.clear()
    tracker.transitions.clear()
    tracker._history.clear()
    tracker._places.clear()
    tracker._spacings.clear()
    _finish(job_dir, manifest, slots, options, say)


def _run_pdf(job_dir: Path, manifest: dict[str, Any], pdf: Path, options: Options, say: Callable[[str], None]) -> None:
    """PDF：只收打谱软件导出的矢量谱（有五线谱），直接读文字和线条。只有 TAB 的、截图拼的、扫描的按图识别不如转视频，不做。"""
    from video2score.vectorpdf import is_vector_score

    if not pdf.is_file():
        raise FileNotFoundError(f"找不到 {pdf}")
    if not is_vector_score(pdf):
        raise RuntimeError("只支持打谱软件导出的矢量 PDF（Guitar Pro、MuseScore）。只有 TAB 的谱、截图谱、扫描件请改用原视频转。")
    video_of(manifest, options.link, say)
    _run_vector(job_dir, manifest, pdf, options, say)


def _run_vector(job_dir: Path, manifest: dict[str, Any], pdf: Path, options: Options, say: Callable[[str], None]) -> None:
    """矢量谱：score.pdf 就是原 PDF；小节库只记每小节的号、页、方框（没有识别问题要配图，不裁小节图）。"""
    from video2score.reference import read_reference

    say("读矢量谱……")
    measures = read_reference(pdf, expand=False)
    if not measures:
        raise RuntimeError("PDF 里没有读到小节。")
    shutil.copyfile(pdf, job_dir / "score.pdf")
    records = [{"index": index, "number": measure.number, "page": measure.page, "box": [round(value, 1) for value in measure.box or ()]} for index, measure in enumerate(measures, start=1)]
    library = job_dir / "measures.json"
    library.write_text(json.dumps(records, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    manifest["pages"] = max(measure.page for measure in measures)
    manifest["vector"] = True
    manifest["notation"] = options.notation or ("staff+tab" if any(measure.strings for measure in measures) else "staff")
    manifest["measures"] = len(measures)
    manifest["artifacts"] = {"pdf": "score.pdf", "library": relative_to_job(job_dir, library)}
    manifest["status"] = "captured"
    manifest.pop("pid")
    _tab_and_export(job_dir, manifest, options, say)


def _clean_slots(slots: list[Slot], say: Callable[[str], None]) -> list[CleanMeasure]:
    """清洗各槽位（最多 4 线程并行，按原顺序返回，限制在途数量避免峰值内存抬高并及时响应取消）。"""
    total = len(slots)
    workers = min(4, total, os.cpu_count() or 1)
    if workers <= 1:
        cleaned: list[CleanMeasure] = []
        for index, slot in enumerate(slots):
            if index % 10 == 0:
                say(f"清洗 {index}/{total}……")
            cleaned.append(render_slot(slot))
        return cleaned
    window = workers * 2
    cleaned = []
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        pending = [pool.submit(render_slot, slots[i]) for i in range(min(window, total))]
        next_submit = len(pending)
        for index in range(total):
            if index % 10 == 0:
                say(f"清洗 {index}/{total}……")
            cleaned.append(pending.pop(0).result())
            if next_submit < total:
                pending.append(pool.submit(render_slot, slots[next_submit]))
                next_submit += 1
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    return cleaned


def _finish(job_dir: Path, manifest: dict[str, Any], slots: list[Slot], options: Options, say: Callable[[str], None]) -> None:
    """排好序、定了号的小节 → 清洗、小节库、截图谱 PDF，再读 TAB、导出。"""
    title, artist, credit = score_info(manifest)
    cleaned = _clean_slots(slots, say)
    library = _save_library(job_dir, slots, cleaned)
    # 乐谱最开头第一小节左边的乐器名、调弦字母。
    prefix = render_prefix(slots)
    if prefix is not None:
        write_image(job_dir / _PREFIX, prefix)
    # 第一小节图上面再高一点的一条：速度记号印得高、小节图截不全时读速度用。
    above = render_above(slots)
    if above is not None:
        write_image(job_dir / _TEMPO, above)
    say("排版……")
    pdf_path = job_dir / "score.pdf"
    pages = write_score_pdf(pdf_path, cleaned, [slot.number for slot in slots], title, prefix, artist, credit)
    manifest["notation"] = options.notation or _notation(cleaned)
    manifest["measures"] = len(slots)
    manifest["pages"] = len(pages)
    manifest["artifacts"] = {
        "pdf": relative_to_job(job_dir, pdf_path),
        "library": relative_to_job(job_dir, library),
        "measures": "measures",
    }
    if prefix is not None:
        manifest["artifacts"]["prefix"] = _PREFIX
    manifest["status"] = "captured"
    manifest.pop("pid")
    # 截图谱和小节图都写好了。读 TAB 用不到槽位观测和排好的图，先放掉，read_job 再从磁盘读自己要的。
    for slot in slots:
        slot.observations.clear()
    cleaned.clear()
    prefix = None
    above = None
    pages = None
    _tab_and_export(job_dir, manifest, options, say)


def _tab_and_export(job_dir: Path, manifest: dict[str, Any], options: Options, say: Callable[[str], None]) -> None:
    # 截图谱已经有了：后面哪一步出错都不算整个作业失败，记一句，界面和命令行都会提示。
    if "tab" not in manifest["notation"] or not options.tab:
        return
    # 读 TAB 时 job_bass、_upscaled 从磁盘读 manifest：先存下抓完小节的状态（仍标进行中，界面不列半成品），和事后重读一致。
    save_manifest(job_dir, {**manifest, "status": "running", "pid": os.getpid()}, strict=False)
    try:
        say("读 TAB 和节奏……")
        write_tab_score(job_dir, manifest, progress=say)
    except Exception as exc:
        manifest["error"] = f"读 TAB 没完成：{exc}"
        return
    if options.exports:
        say("导出 " + "、".join(options.exports) + "……")
        try:
            export_score(job_dir, manifest, options.exports)
        except Exception as exc:
            manifest["export_error"] = f"导出没完成：{exc}"


def skipped_measures(measures: list[ScoreMeasure]) -> list[tuple[int, int]]:
    """号断了档的地方：(从第几小节, 到第几小节) 视频里没读到，谱里缺了。合并休止占的号不算。"""
    numbered = [(index, measure) for index, measure in enumerate(measures) if measure.number is not None]
    skipped = []
    for position, (index, measure) in enumerate(numbered[:-1]):
        following_index, following = numbered[position + 1]
        between = measures[index:following_index]
        expected = measure.number + sum(1 + item.rests_after for item in between)
        # 整小节休止格后面的断档，是没展开的合并休止，它自己已经列为问题了。
        if following.number <= expected or any(all(note.rest for note in item.notes) for item in between):
            continue
        # 号可能读错（见过读成 511 的）：后面还有号的，得比它大；已经是最后一个号时，只信小的间隔。
        after = numbered[position + 2][1].number if position + 2 < len(numbered) else None
        if (after is not None and after > following.number) or (after is None and following.number - expected <= 16):
            skipped.append((expected, following.number - 1))
    return skipped


def write_tab_score(job_dir: Path, manifest: dict[str, Any], title: str | None = None, progress: Callable[[str], None] | None = None) -> list[ScoreMeasure]:
    """读小节库里的 TAB 和节奏，写 score.musicxml；有问题的小节列进 tab_issues.txt（界面用的 tab_issues.json 带小节图）。
    返回读出的小节（和再调一次 read_job 得到的一样）。

    曲名、原唱、出处（视频作者和链接）按作业的视频信息写；给了 title 就用它当曲名。
    """
    found, artist, credit = score_info(manifest)
    path = job_dir / "score.musicxml"
    where = "PDF" if manifest.get("vector") else "视频"
    tempo_override = int(manifest["tempo_override"]) if manifest.get("tempo_override") else None
    if manifest.get("vector"):
        # 矢量谱：重新读一遍 score.pdf（就是原 PDF），速度、调弦、演奏法都从矢量里来。
        from video2score.vectorpdf import write_score

        if progress:
            progress("读矢量谱……")
        measures, tempo = write_score(job_dir / "score.pdf", path, title or found, artist, credit, tempo_override=tempo_override)
        tempo_text = [] if tempo else ["速度：PDF 里没印"]
    else:
        marks = score_marks(job_dir)
        measures = read_job(job_dir, progress, marks)
        if tempo_override:
            marks.tempo = tempo_override
            marks.tempo_estimated = False
        elif marks.tempo is None:
            # 没读到速度记号（多半是没印）：按每格出现在画面上的时间估一个。
            marks.tempo = estimate_tempo(measures)
            marks.tempo_estimated = marks.tempo is not None
        write_musicxml(path, measures, title=title or found, marks=marks, artist=artist, rights=credit)
        tempo_text = [f"速度：没读到速度记号（可能没印），按视频时间估成 {marks.tempo}"] if marks.tempo_estimated else []
    tempo_text += self_check(path, measures)
    # 没读到号的（有的谱根本没印），写它在 score.musicxml 里的号。
    numbers = [number if measure.number is None else measure.number for number, measure in zip(written_numbers(measures), measures)]
    issues = [
        f"第 {number} 小节：{issue}"
        for number, measure in zip(numbers, measures)
        for issue in measure.issues
    ]
    # 整首的提醒排在前面：没有对应的小节图。
    overall_entries: list[dict[str, Any]] = []
    for text in tempo_text:
        overall_entries.append(build_entry([text], scope="song"))
    for first, last in skipped_measures(measures):
        text = (
            f"第 {first} 小节：{where}里没读到，谱里缺了这一小节，请对照{where}补上"
            if first == last
            else f"第 {first}~{last} 小节：{where}里没读到，谱里缺了这几小节，请对照{where}补上"
        )
        overall_entries.append(build_entry([text], scope="song"))
    for seconds in manifest.get("unseen", []):
        text = f"视频 {int(seconds) // 60} 分 {int(seconds) % 60} 秒弹的那一小节始终没露全，谱里缺了这一小节，请对照视频补上"
        overall_entries.append(build_entry([text], scope="song", seconds=float(seconds)))
    for seconds in manifest.get("uncollected_rows", []):
        text = f"视频 {int(seconds) // 60} 分 {int(seconds) % 60} 秒页面里还有没收进来的谱行，可能漏了小节，请对照视频核对"
        overall_entries.append(build_entry([text], scope="song", seconds=float(seconds)))
    inferred = _inferred_number_warning(job_dir, manifest, numbers)
    if inferred is not None:
        inferred_text, inferred_bars = inferred
        overall_entries.append(build_entry([inferred_text], scope="song", extra={"bars": inferred_bars}))
    overall = [entry["issues"][0] for entry in overall_entries]
    (job_dir / "tab_issues.txt").write_text("\n".join(overall + issues) + "\n", encoding="utf-8")
    listed = list(overall_entries)
    listed += [
        build_entry(
            measure.issues,
            number=number,
            image=measure.image,
            raw=measure.raw,
            seconds=measure.seconds,
            scope="measure",
        )
        for number, measure in zip(numbers, measures)
        if measure.issues
    ]
    replace_text(job_dir / "tab_issues.json", json.dumps(listed, ensure_ascii=False, indent=1) + "\n")
    manifest["tab"] = tab_summary(measures)
    manifest["artifacts"]["musicxml"] = relative_to_job(job_dir, path)
    manifest["artifacts"]["tab_issues"] = "tab_issues.txt"
    manifest["status"] = "omr_done"
    manifest.pop("error", None)
    return measures


def _inferred_number_warning(job_dir: Path, manifest: dict[str, Any], numbers: list[int]) -> tuple[str, list[int]] | None:
    """印有小节号的谱里，若超过两成小节的号没读准（number_score < 0.75 或空，多为邻格推算），
    发出整首提醒并列出对应小节号。整首没印号的谱不报。"""
    if manifest.get("vector"):
        return None
    path = job_dir / "measures.json"
    if not path.is_file():
        return None
    library = json.loads(path.read_text(encoding="utf-8"))
    if len(library) < 8 or not any(record.get("number") is not None for record in library):
        return None
    inferred_indices = [
        index
        for index, record in enumerate(library)
        if record.get("number") is None or float(record.get("number_score") or 0.0) < 0.75
    ]
    if len(inferred_indices) / len(library) <= 0.20:
        return None
    bars = [numbers[index] if index < len(numbers) else index + 1 for index in inferred_indices]
    preview = "、".join(str(bar) for bar in bars[:12]) + ("……" if len(bars) > 12 else "")
    percent = round(100 * len(inferred_indices) / len(library))
    text = f"全曲 {len(inferred_indices)}/{len(library)} 个小节的小节号多半是推出来的（{percent}%），可能有丢格或内容放错格，请重点核对小节：{preview}"
    return text, bars


def self_check(path: Path, measures: list[ScoreMeasure]) -> list[str]:
    """写好的 MusicXML 按不看答案的规则再查一遍（xmldiff.check_musicxml：时值守恒、两行谱一一对应、成对记号、闷音写法）。
    问题记到对应小节的 issues 上（多小节休止写成几个小节，按文件里的小节顺序对回去）；对不上小节的返回成整首的提醒。"""
    import xml.etree.ElementTree as ET

    from video2score.xmldiff import check_musicxml

    try:
        problems = check_musicxml(path)
        numbers = iter(item.get("number") for item in ET.parse(path).getroot().iter("measure"))
        owner: dict[str | None, ScoreMeasure] = {}
        for measure in measures:
            for _ in range(1 + measure.rests_after):
                owner[next(numbers, None)] = measure
    except Exception as exc:  # 自检出错不能挡住导出
        return [f"MusicXML 自检没做完：{exc}"]
    overall: list[str] = []
    for number, text in problems:
        measure = owner.get(number)
        if measure is None:
            overall.append(f"第 {number} 小节：MusicXML 自检：{text}")
        elif "时值" in text and any(classify_issue(issue).code == "meter_overflow" for issue in measure.issues):
            continue  # 时值超出已经列过了
        elif f"MusicXML 自检：{text}" not in measure.issues:
            measure.issues.append(f"MusicXML 自检：{text}")
    return overall


def export_score(job_dir: Path, manifest: dict[str, Any], formats: tuple[str, ...] | list[str], title: str | None = None) -> list[Path]:
    """从 score.musicxml 导出 Guitar Pro 文件（score.gp / .gpx / .gp5）和重新排版的 PDF（score_engraved.pdf）。"""
    from video2score.engrave import musicxml_to_pdf
    from video2score.gpfile import export

    source = job_dir / "score.musicxml"
    if not source.is_file():
        raise RuntimeError("还没有 score.musicxml：先识别 TAB（只有五线谱的谱还不能导出）。")
    check_formats(formats)
    artifacts = manifest.setdefault("artifacts", {})
    written = export(source, list(formats), job_dir, "score", title)
    # 边写边记：后面打印 PDF 失败时，已经写好的 Guitar Pro 文件不丢。
    for path in written:
        artifacts[path.suffix[1:]] = relative_to_job(job_dir, path)
    if "pdf" in formats:
        written.append(musicxml_to_pdf(source, job_dir / "score_engraved.pdf"))
        artifacts["engraved_pdf"] = relative_to_job(job_dir, written[-1])
    manifest.pop("export_error", None)
    return written


def _notation(measures: list[CleanMeasure]) -> str:
    kinds = Counter(measure.kind for measure in measures)
    return kinds.most_common(1)[0][0]


# 乐谱开头那一段（乐器名、调弦字母）存在小节库里。
_PREFIX = "measures/prefix.png"
_TEMPO = "measures/tempo.png"


def write_score_pdf(
    path: Path,
    cleaned: list[CleanMeasure],
    numbers: list[int | None],
    title: str,
    prefix: np.ndarray | None = None,
    artist: str = "",
    credit: str = "",
) -> list:
    """排版写 PDF：每行开头放谱号、调号（小节自带的切掉），上方印这一行第一小节的号；
    第一行最前面放乐谱开头的乐器名、调弦字母（prefix，和第一小节同一线距、同样的行）。
    首页写曲名、原唱，每页页脚写出处（credit：视频作者和链接）。"""
    header = extract_header(cleaned)
    opening = None
    if prefix is not None and cleaned:
        opening = Header(image=prefix, spacing=cleaned[0].spacing, staff_top=PAD_ABOVE * cleaned[0].spacing)
    starts = [content_start(measure, header) if header is not None else None for measure in cleaned]
    for measure, start in zip(cleaned, starts):
        if start is not None:
            erase_label_after_header(measure, start)
    rests = [_is_multirest(measure) for measure in cleaned]
    pages = paginate(layout_rows(cleaned, header=header, starts=starts, numbers=fill_numbers(numbers, rests), opening=opening))
    write_pdf(path, pages, title=title, artist=artist, credit=credit)
    return pages


def _is_multirest(measure: CleanMeasure) -> bool:
    """干净图里五线谱中线上有合并休止的粗横杠。"""
    geo = geometry(measure.staff_top, measure.lines, measure.layout, measure.kind, measure.spacing, measure.left_bar, measure.right_bar)
    return has_multirest((255.0 - measure.image.astype(np.float32)) / 255.0, geo)


def fill_numbers(numbers: list[int | None], rests: list[bool] | None = None) -> list[int | None]:
    """读不出的号按前一个号 +1 补上。第一格读不出时算第 1 小节（开头那格带谱号，号常读不出；
    它也常是合并休止，按后面的号往回推会推错）。

    rests 标出哪几格是合并休止：它后面那格不知道跳了几个号，不按 +1 补，改从后面读到的号往回推。
    """
    filled = list(numbers)
    rests = rests or [False] * len(filled)
    if filled and filled[0] is None and any(value is not None and value > 1 for value in filled):
        filled[0] = 1
    for index in range(1, len(filled)):
        if filled[index] is None and filled[index - 1] is not None and not rests[index - 1]:
            filled[index] = filled[index - 1] + 1
    for index in range(len(filled) - 2, -1, -1):
        if filled[index] is None and filled[index + 1] is not None and not rests[index]:
            filled[index] = max(1, filled[index + 1] - 1)
    return filled


def rewrite_pdf(job_dir: Path, link: str | None = None) -> Path:
    """用小节库里已经清洗好的图重新排版（不重跑视频）。"""
    manifest = load_manifest(job_dir)
    if manifest.get("vector"):
        raise RuntimeError("这个作业是矢量 PDF 转的，score.pdf 就是原谱，不用重新排版。")
    video_of(manifest, link)
    title, artist, credit = score_info(manifest)
    library = json.loads((job_dir / "measures.json").read_text(encoding="utf-8"))
    cleaned = [
        CleanMeasure(
            image=read_gray(job_dir / record["image"]),
            spacing=float(record["spacing"]),
            staff_top=float(record["staff_top"]),
            lines=tuple(record["lines"]),
            layout=tuple(tuple(item) for item in record["layout"]),
            kind=record["kind"],
            left_bar=int(record["bars"][0]),
            right_bar=int(record["bars"][1]),
        )
        for record in library
    ]
    missing = [record["image"] for record, item in zip(library, cleaned) if item.image is None]
    if missing:
        raise RuntimeError(f"小节图缺失或损坏：{'、'.join(missing[:5])}")
    path = job_dir / "score.pdf"
    prefix = read_gray(job_dir / _PREFIX) if (job_dir / _PREFIX).is_file() else None
    pages = write_score_pdf(path, cleaned, [record.get("number") for record in library], title, prefix, artist, credit)
    manifest["pages"] = len(pages)
    save_manifest(job_dir, manifest)
    return path


def video_of(manifest: dict[str, Any], link: str | None = None, say: Callable[[str], None] | None = None) -> VideoInfo | None:
    """作业的视频信息。manifest 里存了就直接用；没存（或另给了原视频链接 link）就按来源查一次，存进 manifest。

    本地视频没给链接时没有可查的。查不到不报错（谱照样出，只是没有曲名、出处）。
    """
    source = manifest["source"]
    if link is None and source.get("video"):
        return VideoInfo.from_dict(source["video"])
    try:
        kind, ref = classify_source(link) if link else (source["type"], source["ref"])
        info = lookup(kind, ref)
    except Exception as exc:
        if say is not None:
            say(f"没查到视频信息：{exc}")
        return None
    if info is not None:
        source["video"] = info.to_dict()
    return info


def score_info(manifest: dict[str, Any]) -> tuple[str, str, str]:
    """(曲名, 原唱, 出处)。界面上改过的曲名、原唱（manifest 的 title、artist）优先；
    没有视频信息时曲名按来源（文件夹名、链接），原唱和出处空着。"""
    source = manifest["source"]
    info = VideoInfo.from_dict(source["video"]) if source.get("video") else None
    if info is None:
        title, artist, credit = _title(source["type"], source["ref"]), "", ""
    else:
        title, artist, credit = info.song or info.title or _title(source["type"], source["ref"]), info.artist, info.credit()
    return manifest.get("title") or title, manifest.get("artist", artist), credit


def _title(kind: str, ref: str) -> str:
    if kind != "local":
        return ref
    path = Path(ref)
    # 界面上拖进来的视频存在上传目录里：用文件名（不带扩展名）。
    if path.parent == UPLOADS_DIR:
        return path.stem
    # source.mp4、video.mp4 这种通用名没意义，用所在文件夹名（一般是曲名）。
    if path.stem.split("-")[0].lower() in ("source", "video"):
        return path.parent.parent.name if path.parent.name == "download" else path.parent.name
    return path.name


def _save_library(job_dir: Path, slots: list[Slot], cleaned: list[CleanMeasure]) -> Path:
    """每个小节一张干净的图，外加 measures.json：下一步识别 TAB、五线谱时从这里读。"""
    measure_dir = job_dir / "measures"
    measure_dir.mkdir(exist_ok=True)
    records: list[dict[str, Any]] = []
    for index, (slot, measure) in enumerate(zip(slots, cleaned), start=1):
        name = f"{index:04d}.png"
        write_image(measure_dir / name, measure.image)
        raw_name = f"{index:04d}_raw.png"
        if measure.raw is not None:
            write_image(measure_dir / raw_name, measure.raw)
        extra_names = [f"{index:04d}_raw{k}.png" for k in range(1, len(measure.extra_raws) + 1)]
        for extra_name, extra in zip(extra_names, measure.extra_raws):
            write_image(measure_dir / extra_name, extra)
        records.append(
            {
                "index": index,
                "image": f"measures/{name}",
                "raw": f"measures/{raw_name}" if measure.raw is not None else None,
                "raws": [f"measures/{extra_name}" for extra_name in extra_names],
                "kind": measure.kind,
                "layout": [list(item) for item in measure.layout],
                "spacing": round(measure.spacing, 2),
                "staff_top": round(measure.staff_top, 1),
                "lines": [round(line, 1) for line in measure.lines],
                "bars": [measure.left_bar, measure.right_bar],
                "number": slot.number,
                "number_score": round(slot.number_score, 3),
                "seen": slot.seen,
                "first_seconds": round(slot.first_seconds, 2),
            }
        )
    path = job_dir / "measures.json"
    path.write_text(json.dumps(records, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


def _write_debug(job_dir: Path, tracker: Tracker, slots: list[Slot]) -> None:
    """帧间对应记录，以及每个小节的小节号区域拼图（用来肉眼检查顺序）。"""
    debug = job_dir / "debug"
    debug.mkdir(exist_ok=True)
    lines = [
        f"{item.seconds:8.2f} {item.kind:6s} offset=({item.offset[0]:.0f},{item.offset[1]:.0f}) "
        f"matched={item.matched} added={item.added}"
        for item in tracker.transitions
    ]
    (debug / "transitions.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cells: list[np.ndarray] = []
    for index, slot in enumerate(slots, start=1):
        cell = np.full((48, 110), 255, np.uint8)
        label = next((item.label for item in reversed(slot.observations) if item.label is not None), None)
        if label is not None:
            image = 255 - label
            scaled = cv2.resize(image, (100, max(1, int(image.shape[0] * 100 / image.shape[1]))))[:32]
            cell[14 : 14 + scaled.shape[0], 5 : 5 + scaled.shape[1]] = scaled
        read = "?" if slot.number is None else str(slot.number)
        cv2.putText(cell, f"{index}: {read}", (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, 0, 1)
        cells.append(cell)
    # 每个小节号区域另存一张，方便核对和做识别测试用的样本。
    label_dir = debug / "labels"
    label_dir.mkdir(exist_ok=True)
    for index, slot in enumerate(slots, start=1):
        item = next((m for m in reversed(slot.observations) if m.label is not None), None)
        if item is not None:
            write_image(label_dir / f"{index:04d}_sp{item.spacing:.1f}.png", 255 - item.label)
    per_row = 16
    rows = []
    for start in range(0, len(cells), per_row):
        chunk = cells[start : start + per_row]
        chunk += [np.full((48, 110), 255, np.uint8)] * (per_row - len(chunk))
        rows.append(np.hstack(chunk))
    if rows:
        write_image(debug / "labels.png", np.vstack(rows))

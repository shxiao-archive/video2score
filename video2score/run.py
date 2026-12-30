"""End-to-end conversion pipeline: fetch video -> slice measures per frame -> track & deduplicate -> clean -> typeset PDF."""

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
from video2score.frames import Frame, frames_between, iter_frames, spread_frames, video_info
from video2score.header import Header, content_start, erase_label_after_header, extract_header
from video2score.issues import build_entry, classify_issue
from video2score.tidy import geometry, has_multirest
from video2score.jobs import Cancelled, MANIFEST_VERSION, check_formats, load_manifest, new_job_dir, relative_to_job, replace_text, save_manifest
from video2score.layout import layout_rows, paginate, write_pdf
from video2score.measures import PAD_ABOVE, FrameMeasures, MeasureFinder, join_screens, under_cursor
from video2score.paths import UPLOADS_DIR
from video2score.ocr import read_measure
from video2score.order import arrange, gaps, pinned_choice, rescue
from video2score.tabscore import ScoreMeasure, estimate_tempo, read_job, score_marks, write_musicxml, written_numbers
from video2score.tabscore import summary as tab_summary
from video2score.source import classify_source, fetch_video
from video2score.survey import survey
from video2score.track import Slot, Tracker, fragments, ordered_slots, summary, uncollected_page_rows, unseen_bars
from video2score.videoinfo import VideoInfo, lookup

# Frame sampling interval (seconds); chosen so score displacement between adjacent samples is under half a measure.
DEFAULT_SAMPLE_EVERY = 0.33
# Sampled frames without a whole measure kept for stitching (about 8 s): a measure wider than the screen can fill several screens, while blackouts last longer.
_BLIND = 24


@dataclass
class Options:
    notation: str | None = None
    start_sec: float = 0.0
    end_sec: float | None = None
    sample_every: float = DEFAULT_SAMPLE_EVERY
    ratios: tuple[float | None, float | None, float | None, float | None] = (None, None, None, None)
    debug: bool = False
    # Additional export formats besides score.musicxml: "gp", "gpx", "gp5", "pdf" (re-engraved from recognized notation).
    exports: tuple[str, ...] = ()
    # Original video URL for local files: used to look up song title/artist and print attribution in the footer.
    link: str | None = None
    # User-selected instrument: "bass" or "guitar". When None, inferred from TAB string count (6-string bass defaults to guitar).
    instrument: str | None = None
    # If False, stop after generating the screenshot PDF without reading TAB or exporting (e.g., benchmarks calling write_tab_score separately).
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
    # Persist immediately so the job remains visible in the UI even if the process is killed mid-run.
    save_manifest(job_dir, manifest, strict=False)
    try:
        if is_pdf(kind, ref):
            _run_pdf(job_dir, manifest, Path(ref), options, say)
        else:
            _run_video(job_dir, manifest, source, kind, options, say)
        save_manifest(job_dir, manifest)
        return job_dir
    except Cancelled:
        # Clean up cancelled jobs so no partial artifacts remain; retry briefly in case antivirus holds a recently closed file.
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
    """Rescan trailing frames and return newly observed measures to append after the last slot without mutating existing slots.
    `first`: starting frame index of the rescan; only prior sampled frames can connect (tracker assumes monotonic forward progress).

    Only keep slots appearing to the right of the previous final measure that accumulate enough observations: during fade-out,
    earlier measures on the same screen often fail to match and spawn spurious slots mid-page. Existing slots also ignore
    fade-out frames so their clean observations aren't degraded.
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
    """Handle videos that cut away before the final measure fully enters frame: staff lines extend to the right edge
    without a closing barline. Capture the trailing segment as a truncated final measure (unless too narrow).
    Skip if the ending loops back to an earlier page (2+ clearly read measure numbers in this system already appear earlier)."""
    seen = slots[-1].latest
    with contextlib.closing(frames_between(video, seen.frame, seen.frame + 1)) as frames:
        found = next((finder(frame, open_end=True) for frame in frames), None)
    # Inspect only the bottom system; upper systems whose lines hit the right edge continue on the next system.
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
    """Return True if most measures changed position between frames (page turn or scroll), ignoring a cursor blocking one barline.

    Match whole measures (both left and right barlines preserved) rather than individual barlines, since a few barlines often
    coincidentally align at old x-coordinates after scrolling."""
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
    """Return True if the score shifted between adjacent frames (most barlines in `after` no longer align with `before`).
    During fade-out, barlines vanish in place without moving. Compares positions only, since fast scrolls can shift nearly a full measure per frame."""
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
    if mode.layout == "band":
        with contextlib.closing(spread_frames(video, 24, options.start_sec, options.end_sec)) as spread:
            finder.learn_paper(spread)
    sampled = 0
    # Last sampled frame with a detected score and the first subsequent sampled frame without one.
    last_seen: int | None = None
    gone: int | None = None
    say("逐帧找小节……")
    # closing() ensures the video handle closes immediately on cancellation so Windows can delete the job directory.
    with contextlib.closing(iter_frames(video, sample_every=options.sample_every, start_sec=options.start_sec, end_sec=options.end_sec)) as frames, contextlib.closing(finder.scan(frames)) as scanned:
        previous: FrameMeasures | None = None
        still = False  # Score remained stationary between the last two samples
        turning = False  # Currently backfilling frames across a page turn (which may span multiple sampling intervals until settled)
        # Buffered frames during a turn (backfilled frames tagged True): committed only once a new page settles.
        # Outro animations that scatter/fly the score away also look like a turn, so discarding unsettled backfilled frames avoids ghost measures.
        pending: list[tuple[FrameMeasures, bool]] = []
        # Last and first settled frame before a turn. Once the new page settles, paired with its first frame in `turned` to stitch
        # any edge-truncated measure via measures.join_screens just before the next turn (the cursor often sits at the start of a fresh page;
        # try the last settled frame first, falling back to the first frame if the score fades out).
        before_turn: tuple[FrameMeasures, FrameMeasures | None] | None = None
        turned: tuple[tuple[FrameMeasures, FrameMeasures | None], list[Frame], FrameMeasures] | None = None
        # Latest frames since `previous` without any whole measure: a wide measure may cover the whole screen.
        blind: list[Frame] = []
        # First settled frame on the current page.
        opened: FrameMeasures | None = None
        # Settled frame on the current page whose detected barlines reach farthest right (when a cursor sits on a barline, that barline is dropped).
        steady: FrameMeasures | None = None
        joined: list[Slot] = []

        def join() -> None:
            if turned is None:
                return
            (before, early), between, after = turned
            left, right = before.measures[-1], after.measures[0]
            if left.number is not None and right.number == left.number + 1 and min(left.number_score, right.number_score) >= 0.7:
                return  # Adjacent page numbers are contiguous; no measure was truncated
            late = steady or previous
            for chain, item in [(between, late), (between, after)] + [([], late)] * bool(between):
                bars, proven = join_screens(before, chain, item, finder)
                # Across frames without a whole measure (possibly a blackout) only a proven overlap counts.
                if bars and (proven or not between):
                    break
            else:
                return
            shots = [bars]
            if any(under_cursor(bar) for bar in bars) and ((early or before) is not before or item is not after):
                # The first settled frames show the same stretch with the colored cursor elsewhere, so cleaning can vote it out. Without a cursor a second view only adds noise.
                shots.append(join_screens(early or before, chain, after, finder)[0])
            beside = left.slot, item.measures[0].slot
            for index, bar in enumerate(bars):
                near = 0.3 * bar.spacing
                views = [shot[index] for shot in shots if len(shot) == len(bars)]
                views = [view for view in views if abs(view.left - bar.left) <= near and abs(view.right - bar.right) <= near]
                joined.append(Slot(-1 - len(joined), views, seen=1, first_seconds=bar.seconds, between=beside, proven=proven))

        for frame, found in scanned:
            sampled += 1
            settled = found is not None
            if found is not None and previous is not None:
                jumped = page_turned(previous, found)
                page = steady or previous, opened
                if jumped:
                    join()
                    turned = opened = None
                elif opened is None:
                    opened = found
                if jumped and still and not turning:
                    before_turn = page
                turning = jumped and (still or turning)
                if turning:
                    # During a full-screen turn, the rightmost measure before the turn may only appear whole mid-scroll: backfill frame-by-frame.
                    with contextlib.closing(frames_between(video, previous.frame.index + 1, frame.index)) as between:
                        middles = [seen for _, seen in finder.scan(between) if seen is not None]
                    # Confirm actual scroll motion across backfilled frames: during band fade-out, barlines disappear one by one and also trigger `jumped`,
                    # and backfilling those would accumulate ghost fragments (e.g., splitting a trailing multirest).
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
                    turned = before_turn, [], found
                before_turn = None
                pending = []
                if found is not None:
                    tracker.add(found)
                    if blind and jumped:
                        turned = page, blind, found
            if found is not None:
                previous, blind = found, []
                last_seen, gone = frame.index, None
            else:
                # Score disappeared (transition/blackout): reset `still` and `turning` so a returning score isn't backfilled across the gap.
                still = turning = False
                if previous is not None:
                    blind = [*blind[1 - _BLIND :], frame]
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
        # Videos often cut away right as the final measure fully appears, making it visible only in frames around `last_seen`:
        # backfill both before and after `last_seen` (scanning only after misses measures when `last_seen` lands 1-2 frames before cutoff).
        # Start after the second-to-last tracked frame to avoid double-counting frames already backfilled during a turn.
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
    # Recover missing measure numbers from short 1-2 frame fragments.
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
    manifest["unseen"] = unseen_bars(tracker, slots)
    manifest["uncollected_rows"] = uncollected_page_rows(tracker)
    if options.debug:
        _write_debug(job_dir, tracker, slots)
    # Debug output is the last consumer of tracker observations: free these frame-sized arrays before reading TAB in _finish.
    tracker.slots.clear()
    tracker.transitions.clear()
    tracker._history.clear()
    tracker._places.clear()
    tracker._spacings.clear()
    _finish(job_dir, manifest, slots, options, say)


def _run_pdf(job_dir: Path, manifest: dict[str, Any], pdf: Path, options: Options, say: Callable[[str], None]) -> None:
    """Handle PDF input: only vector scores with standard notation exported by engraving software are accepted, reading text and vector geometry directly.
    TAB-only, screenshot-stitched, or scanned PDFs are rejected since video capture yields better results."""
    from video2score.vectorpdf import is_vector_score

    if not pdf.is_file():
        raise FileNotFoundError(f"找不到 {pdf}")
    if not is_vector_score(pdf):
        raise RuntimeError("只支持打谱软件导出的矢量 PDF（Guitar Pro、MuseScore）。只有 TAB 的谱、截图谱、扫描件请改用原视频转。")
    video_of(manifest, options.link, say)
    _run_vector(job_dir, manifest, pdf, options, say)


def _run_vector(job_dir: Path, manifest: dict[str, Any], pdf: Path, options: Options, say: Callable[[str], None]) -> None:
    """Vector PDF workflow: keep the original PDF as score.pdf and store only measure numbers, pages, and boxes in measures.json (no cropped measure PNGs)."""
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
    """Clean all slots (up to 4 worker threads in original order, bounding in-flight tasks to cap peak memory and stay responsive to cancellation)."""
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
    """Take ordered, numbered slots -> clean, save measure library, build screenshot PDF, then read TAB and export."""
    title, artist, credit = score_info(manifest)
    cleaned = _clean_slots(slots, say)
    library = _save_library(job_dir, slots, cleaned)
    # Instrument name and tuning letters to the left of the opening measure.
    prefix = render_prefix(slots)
    if prefix is not None:
        write_image(job_dir / _PREFIX, prefix)
    # Extra strip above the opening measure so high-positioned tempo markings remain intact for tempo OCR.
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
    # Screenshot PDF and measure PNGs are now on disk; release in-memory observations and rendered images before read_job loads what it needs.
    for slot in slots:
        slot.observations.clear()
    cleaned.clear()
    prefix = None
    above = None
    pages = None
    _tab_and_export(job_dir, manifest, options, say)


def _tab_and_export(job_dir: Path, manifest: dict[str, Any], options: Options, say: Callable[[str], None]) -> None:
    # Screenshot PDF is already complete: failures below are recorded as warnings rather than failing the whole job.
    if "tab" not in manifest["notation"] or not options.tab:
        return
    # TAB reading helpers (job_bass, _upscaled) read manifest.json from disk: save the captured state (still marked running so UI doesn't list an unfinished job).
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
    """Find gaps in measure numbering: `(first_missing, last_missing)` ranges not read from the source, excluding measures covered by multirests."""
    numbered = [(index, measure) for index, measure in enumerate(measures) if measure.number is not None]
    skipped = []
    for position, (index, measure) in enumerate(numbered[:-1]):
        following_index, following = numbered[position + 1]
        between = measures[index:following_index]
        expected = measure.number + sum(1 + item.rests_after for item in between)
        # A gap after a whole-measure rest represents an unexpanded multirest, which is already flagged on that measure.
        if following.number <= expected or any(all(note.rest for note in item.notes) for item in between):
            continue
        # Guard against misread numbers (e.g., 511): require the next numbered measure to be larger, or cap the gap at 16 at the end.
        after = numbered[position + 2][1].number if position + 2 < len(numbered) else None
        if (after is not None and after > following.number) or (after is None and following.number - expected <= 16):
            skipped.append((expected, following.number - 1))
    return skipped


def write_tab_score(job_dir: Path, manifest: dict[str, Any], title: str | None = None, progress: Callable[[str], None] | None = None) -> list[ScoreMeasure]:
    """Read TAB and rhythm from the measure library and write `score.musicxml`, plus `tab_issues.txt` and UI-facing `tab_issues.json`.
    Returns the recognized measures (matching a subsequent `read_job` call).

    Title, artist, and attribution come from the job's video metadata unless `title` is explicitly supplied.
    """
    found, artist, credit = score_info(manifest)
    path = job_dir / "score.musicxml"
    where = "PDF" if manifest.get("vector") else "视频"
    tempo_override = int(manifest["tempo_override"]) if manifest.get("tempo_override") else None
    if manifest.get("vector"):
        # Vector PDF: re-parse score.pdf (the original PDF) for tempo, tuning, and articulations directly from vector data.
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
            # No printed tempo marking detected: estimate BPM from measure screen-entry timestamps.
            marks.tempo = estimate_tempo(measures)
            marks.tempo_estimated = marks.tempo is not None
        write_musicxml(path, measures, title=title or found, marks=marks, artist=artist, rights=credit)
        tempo_text = [f"速度：没读到速度记号（可能没印），按视频时间估成 {marks.tempo}"] if marks.tempo_estimated else []
    tempo_text += self_check(path, measures)
    # Fall back to the sequential number written in score.musicxml when a measure has no printed number.
    numbers = [number if measure.number is None else measure.number for number, measure in zip(written_numbers(measures), measures)]
    issues = [
        f"第 {number} 小节：{issue}"
        for number, measure in zip(numbers, measures)
        for issue in measure.issues
    ]
    # Song-level warnings come first (no associated measure image).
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
    """For numbered scores, emit a song-level warning listing affected measure numbers if > 20% of measures have
    low-confidence or missing numbers (`number_score < 0.75` or None, typically inferred from neighbors). Skipped for unnumbered scores."""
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
    """Run reference-free validation (`xmldiff.check_musicxml`: duration conservation, staff/TAB alignment, paired notations, dead-note encoding) on the written MusicXML.
    Attach measure-level issues to the corresponding `ScoreMeasure` (mapping expanded multirest measures back in file order); return unmapped issues as song-level warnings."""
    import xml.etree.ElementTree as ET

    from video2score.xmldiff import check_musicxml

    try:
        problems = check_musicxml(path)
        numbers = iter(item.get("number") for item in ET.parse(path).getroot().iter("measure"))
        owner: dict[str | None, ScoreMeasure] = {}
        for measure in measures:
            for _ in range(1 + measure.rests_after):
                owner[next(numbers, None)] = measure
    except Exception as exc:  # Self-check errors must not block export
        return [f"MusicXML 自检没做完：{exc}"]
    overall: list[str] = []
    for number, text in problems:
        measure = owner.get(number)
        if measure is None:
            overall.append(f"第 {number} 小节：MusicXML 自检：{text}")
        elif "时值" in text and any(classify_issue(issue).code == "meter_overflow" for issue in measure.issues):
            continue  # Duration overflow is already reported
        elif f"MusicXML 自检：{text}" not in measure.issues:
            measure.issues.append(f"MusicXML 自检：{text}")
    return overall


def export_score(job_dir: Path, manifest: dict[str, Any], formats: tuple[str, ...] | list[str], title: str | None = None) -> list[Path]:
    """Export Guitar Pro files (`score.gp` / `.gpx` / `.gp5`) and re-engraved PDF (`score_engraved.pdf`) from `score.musicxml`."""
    from video2score.engrave import musicxml_to_pdf
    from video2score.gpfile import export

    source = job_dir / "score.musicxml"
    if not source.is_file():
        raise RuntimeError("还没有 score.musicxml：先识别 TAB（只有五线谱的谱还不能导出）。")
    check_formats(formats)
    artifacts = manifest.setdefault("artifacts", {})
    written = export(source, list(formats), job_dir, "score", title)
    # Record each exported file as it completes so Guitar Pro outputs are preserved even if PDF engraving fails afterward.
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


# Opening prefix (instrument name, tuning letters) and tempo strip stored inside the measure library.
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
    """Typeset and write the screenshot PDF: prepend clef/key header to each system (cropping per-measure duplicates) and print the system's first measure number above;
    place the opening instrument/tuning prefix before the first system (same staff spacing and rows as measure 1).
    Write title and artist on page 1, and source attribution (`credit`) in every page footer."""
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
    """Return True if the cleaned image has a thick multirest bar centered on the middle line of the standard staff."""
    geo = geometry(measure.staff_top, measure.lines, measure.layout, measure.kind, measure.spacing, measure.left_bar, measure.right_bar)
    return has_multirest((255.0 - measure.image.astype(np.float32)) / 255.0, geo)


def fill_numbers(numbers: list[int | None], rests: list[bool] | None = None) -> list[int | None]:
    """Fill unreadable measure numbers by incrementing +1 from the predecessor. Default an unreadable first measure to 1
    (measure 1 carries a clef that often obscures its number, and may also be a multirest so backward inference would be wrong).

    `rests` marks multirest measures: because the measure count skipped after a multirest is unknown, do not increment past it—infer backward from subsequent numbers instead.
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
    """Re-typeset `score.pdf` from already-cleaned measure images in the library without re-running video capture."""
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
    """Return cached video metadata for a job, or fetch and store it in `manifest` using the source (or explicit `link`).

    Local videos without a `link` have nothing to look up. Lookup failures are non-fatal (score generation proceeds without title/credit).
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
    """Return `(title, artist, credit)`. User-edited `title`/`artist` in `manifest` take precedence;
    without video metadata, derive the title from the source (folder name or URL) and leave artist and credit empty."""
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
    # Videos dropped into the UI live in UPLOADS_DIR: use the filename stem.
    if path.parent == UPLOADS_DIR:
        return path.stem
    # Generic stems like source.mp4 / video.mp4 carry no song info; fall back to the enclosing folder name.
    if path.stem.split("-")[0].lower() in ("source", "video"):
        return path.parent.parent.name if path.parent.name == "download" else path.parent.name
    return path.name


def _save_library(job_dir: Path, slots: list[Slot], cleaned: list[CleanMeasure]) -> Path:
    """Save one cleaned PNG per measure plus `measures.json` for downstream TAB and standard-notation recognition."""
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
        # State in force where the pinned header ends, i.e. before anything printed in this measure itself.
        for name, votes in (("pinned_key", slot.pinned_keys), ("pinned_meter", slot.pinned_meters)):
            if (choice := pinned_choice(votes)) is not None:
                records[-1][name] = choice
    path = job_dir / "measures.json"
    path.write_text(json.dumps(records, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


def _write_debug(job_dir: Path, tracker: Tracker, slots: list[Slot]) -> None:
    """Dump frame-to-frame transition logs and a contact sheet of measure-number patches for visual ordering inspection."""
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
    # Save each measure-number patch individually for manual verification and OCR test sampling.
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

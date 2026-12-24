"""在"视频 + 标准答案"配对上跑一遍，看拼出来的小节全不全、干净图有没有丢音符、识别对不对。

python -m video2score bench-pdf                                   全部（复用每个视频最近一次的作业）
python -m video2score bench-pdf --rerun                           重新跑视频
python -m video2score bench-pdf <曲名> <曲名>                      只跑这几首（jobs/_user_test 下的文件夹名）
python -m video2score bench-pdf --pdf                             改成从原谱 PDF（GP 导出的矢量谱）转
python -m video2score bench-pdf --jobs=6                          几首同时跑（每首一个新进程，内存峰值就是这一首的），输出照旧按曲名顺序
python -m video2score bench-pdf --against=<基线.json> [--exact]    和上次基线逐首对比，有退步（或 --exact 下有字节变化）返回非零
python -m video2score bench-pdf --from-jobs=<作业目录>             在临时目录里用已有小节图重读 TAB，不改动原作业目录
python -m video2score bench-pdf --snapshot=<作业目录>              只读统计已有作业目录并写基线 JSON，不重跑
python -m video2score bench-pdf --diff <旧.json> <新.json>         直接对比两份已保存的基线 JSON

测试集在 jobs/_user_test/<曲名>/：标准答案（MusicXML 优先，.musicxml 或 GP8 导出的 .xml；没有就用 Guitar Pro 导出的原谱 PDF；只有 .gp 时只比小节数），
加上视频（source-1080.mp4 或 source.mp4；没有的话按 source.txt 里的 B 站链接下载成 source.mp4）。每首的明细写到作业目录的 compare.txt。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2

from video2score.compare import align_structure, compare, compare_xml
from video2score.frames import video_info
from video2score.inkcheck import check_job
import video2score.jobs as jobs
from video2score.jobs import JOBS_DIR, load_manifest, save_manifest
from video2score.reference import read_reference
from video2score.refxml import expands_like
from video2score.run import Options, run, write_tab_score
from video2score.xmldiff import _NAMES as _XML_NAMES, run_diff

TEST_DIR = JOBS_DIR / "_user_test"

_TEMPO_RE = re.compile(r'<sound[^>]*\btempo="([\d.]+)"')


class _PhaseTimer:
    """Collect phase timings from the same progress stream shown by the app."""

    _PHASES = ("取视频", "逐帧找小节", "读小节号", "清洗", "排版", "读 TAB 和节奏", "导出")

    def __init__(self) -> None:
        self.started = time.perf_counter()
        self.phase_started = self.started
        self.phase: str | None = None
        self.phases: dict[str, float] = {}

    def __call__(self, text: str) -> None:
        now = time.perf_counter()
        value = text.strip()
        phase = next((name for name in self._PHASES if value.startswith(name)), None)
        if phase is not None and phase != self.phase:
            if self.phase is not None:
                self.phases[self.phase] = self.phases.get(self.phase, 0.0) + now - self.phase_started
            self.phase = phase
            self.phase_started = now

    def finish(self) -> dict[str, object]:
        now = time.perf_counter()
        if self.phase is not None:
            self.phases[self.phase] = self.phases.get(self.phase, 0.0) + now - self.phase_started
        return {
            "seconds": round(now - self.started, 3),
            "phases": {name: round(value, 3) for name, value in self.phases.items()},
        }


def _flag_value(args: list[str], name: str) -> str | None:
    prefix = f"{name}="
    for index, arg in enumerate(args):
        if arg.startswith(prefix):
            return arg[len(prefix) :]
        if arg == name and index + 1 < len(args):
            return args[index + 1]
    return None


def _strip_flags(args: list[str]) -> list[str]:
    """去掉所有选项和它们紧跟的值，只留位置参数（曲名，或 --diff 后的两个 JSON 路径）。"""
    valued = {"--jobs", "--against", "--from-jobs", "--snapshot", "--out", "--jobs-dir", "--test-dir"}
    out: list[str] = []
    skip = False
    for arg in args:
        if skip:
            skip = False
            continue
        if arg in valued:
            skip = True
            continue
        if arg.startswith("--"):
            continue
        out.append(arg)
    return out


def main(argv: list[str] | None = None) -> int:
    global JOBS_DIR, TEST_DIR
    args = list(sys.argv[1:] if argv is None else argv)
    exact = "--exact" in args
    positional = _strip_flags(args)
    if "--diff" in args:
        if len(positional) != 2:
            print("用法：bench-pdf --diff <基线.json> <新结果.json> [--exact]", file=sys.stderr)
            return 2
        return _print_comparison(Path(positional[0]), Path(positional[1]), exact=exact)

    jobs_dir_arg = _flag_value(args, "--jobs-dir")
    if jobs_dir_arg:
        jobs.JOBS_DIR = JOBS_DIR = Path(jobs_dir_arg).resolve()
        TEST_DIR = JOBS_DIR / "_user_test"
    test_dir_arg = _flag_value(args, "--test-dir")
    if test_dir_arg:
        TEST_DIR = Path(test_dir_arg).resolve()

    rerun = "--rerun" in args
    workers = max(1, int(_flag_value(args, "--jobs") or 1))
    against = _flag_value(args, "--against")
    from_jobs = _flag_value(args, "--from-jobs")
    snapshot = _flag_value(args, "--snapshot")
    out_path = _flag_value(args, "--out")
    wanted = set(positional)

    if exact and not against:
        print("--exact 要和 --against <基线.json> 或 --diff 一起用。", file=sys.stderr)
        return 2

    if "--pdf" in args:
        return _pdf_bench(wanted)

    songs: list[tuple[Path, list[Path]]] = []
    for folder in sorted(TEST_DIR.iterdir()):
        if not folder.is_dir() or (wanted and folder.name not in wanted):
            continue
        # 标准答案：有 MusicXML 用 MusicXML（逐音校对过），没有再读原谱 PDF。
        # GP8 导出的 MusicXML 扩展名是 .xml。
        answers = sorted(folder.glob("*.musicxml")) or sorted(folder.glob("*.xml")) or sorted(folder.glob("*.pdf")) or sorted(folder.glob("*.gp"))
        if answers:
            songs.append((folder, answers))

    if snapshot:
        latest = _latest_jobs(Path(snapshot).resolve())
        mode = "snapshot"
    elif from_jobs:
        latest = _latest_jobs(Path(from_jobs).resolve())
        mode = "from_jobs"
    else:
        latest = {} if rerun else _latest_jobs(JOBS_DIR)
        mode = "rerun" if rerun else "reuse"

    metrics: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mode": mode,
        "rerun": rerun,
        "workers": workers,
        "wanted": sorted(wanted),
        "songs": {},
    }
    if workers == 1:
        for folder, answers in songs:
            song_metrics: dict[str, Any] = {}
            print(_one(folder, answers, mode, latest, song_metrics), flush=True)
            metrics["songs"][folder.name] = song_metrics
        _report_peaks({os.getpid(): _peak_memory()})
    else:
        # 要下载的视频先在这里一首一首下好；时长最长的先交出去，最后不会只剩一首长的在跑。
        lengths = []
        for folder, _answers in songs:
            try:
                video = _video(folder)
                fps, count = video_info(video)
                lengths.append((count / fps, video.stat().st_size))
            except Exception:  # 子进程里再找一次视频，出错照常记到这一首
                lengths.append((0.0, 0))
        # 每个进程只用一个线程：几个进程同时跑，各自再开满线程只会互相抢核。要在建进程之前设，子进程导入 numpy 时读。
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["OMP_NUM_THREADS"] = "1"
        rows: list[str | None] = [None] * len(songs)
        peaks: dict[int, int | None] = {}
        printed = 0
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(str(JOBS_DIR), str(TEST_DIR)), max_tasks_per_child=1) as pool:
            order = sorted(range(len(songs)), key=lambda index: lengths[index], reverse=True)
            futures = {pool.submit(_one_in_worker, *songs[index], mode, latest): index for index in order}
            for future in as_completed(futures):
                index = futures[future]
                try:
                    rows[index], pid, peak, song_metrics = future.result()
                    peaks[pid] = peak
                    song_metrics["peak_mb"] = round(peak / 2**20) if peak else None
                    metrics["songs"][songs[index][0].name] = song_metrics
                except Exception as exc:  # 进程整个挂了（比如内存不够被杀）：没跑完的每首都记出错
                    rows[index] = f"{songs[index][0].name}: 出错 {exc!r}"
                    metrics["songs"][songs[index][0].name] = {"status": "error", "error": repr(exc)}
                while printed < len(rows) and rows[printed] is not None:
                    print(rows[printed], flush=True)
                    printed += 1
        _report_peaks(peaks)

    written = _write_metrics(metrics, Path(out_path) if out_path else None)
    if against:
        return _print_comparison(Path(against), written, exact=exact)
    # 没有基线可比：至少每首都得跑成，曲名打错（一首都没有）也算失败。
    return 0 if songs and all(song.get("status") == "ok" for song in metrics["songs"].values()) else 1


def _init_worker(jobs_dir: str, test_dir: str) -> None:
    """子进程是重新导入的模块：作业目录按父进程当时的设置（可能被换到别处）再设一遍。"""
    global JOBS_DIR, TEST_DIR
    jobs.JOBS_DIR = JOBS_DIR = Path(jobs_dir)
    TEST_DIR = Path(test_dir)
    cv2.setNumThreads(1)


def _one_in_worker(folder: Path, answers: list[Path], mode: str, latest: dict[str, Path]) -> tuple[str, int, int | None, dict[str, Any]]:
    song_metrics: dict[str, Any] = {}
    return _one(folder, answers, mode, latest, song_metrics), os.getpid(), _peak_memory(), song_metrics


def _stage_reread_copy(source_job: Path) -> tuple[tempfile.TemporaryDirectory[str], Path, Path | None]:
    """在临时目录里给已有作业建一份轻量化只读副本（图片目录用 junction/symlink，不复制图片、不改原目录）。"""
    temp = tempfile.TemporaryDirectory(prefix="v2s-bench-")
    staged = Path(temp.name) / source_job.name
    staged.mkdir()
    for name in ("manifest.json", "measures.json", "score.pdf"):
        src = source_job / name
        if src.is_file():
            shutil.copy2(src, staged / name)
    linked: Path | None = None
    src_measures = source_job / "measures"
    if src_measures.is_dir():
        dst_measures = staged / "measures"
        if sys.platform == "win32":
            import _winapi

            _winapi.CreateJunction(str(src_measures), str(dst_measures))
        else:
            os.symlink(src_measures, dst_measures, target_is_directory=True)
        linked = dst_measures
    return temp, staged, linked


def _cleanup_stage(temp: tempfile.TemporaryDirectory[str] | None, linked: Path | None) -> None:
    if linked is not None and linked.exists():
        # 先断开目录联接再删临时目录，避免影响原作业里的 measures/。
        linked.unlink()
    if temp is not None:
        temp.cleanup()


def _one(
    folder: Path,
    answers: list[Path],
    mode: str,
    latest: dict[str, Path],
    metrics: dict[str, Any] | None = None,
) -> str:
    """跑一首、和答案比，返回要打印的那几行。"""
    started = time.time()
    temp_stage: tempfile.TemporaryDirectory[str] | None = None
    linked_measures: Path | None = None
    try:
        video = _video(folder)
        source_job = None if mode == "rerun" else _find_job(latest, folder, video)
        instrument = _instrument(answers[0])
        timer = None
        measures = None
        if mode == "snapshot":
            if source_job is None:
                raise FileNotFoundError("基线作业目录里找不到这首的作业")
            job_dir = source_job
            manifest = load_manifest(job_dir)
        elif mode == "from_jobs":
            if source_job is None:
                raise FileNotFoundError("源作业目录里找不到这首的作业")
            temp_stage, job_dir, linked_measures = _stage_reread_copy(source_job)
            manifest = load_manifest(job_dir)
            manifest.setdefault("artifacts", {})
            manifest["instrument"] = instrument
            measures = write_tab_score(job_dir, manifest, title=folder.name, progress=None)
            save_manifest(job_dir, manifest)
        else:
            job_dir = source_job
            if job_dir is None:
                # 和界面、命令行的步骤一样：先抓小节，再读 TAB（run 里 _tab_and_export 也只调 write_tab_score）。
                # 读 TAB 放到 run 返回后、同一进程里做：直接拿到读出的小节比结构，不用再读一遍。
                timer = _PhaseTimer()
                job_dir = run(str(video), Options(instrument=instrument, tab=False), progress=timer)
                timer("读 TAB 和节奏……")
            # 复用作业时也按现在的识别代码重新读 TAB、导出 MusicXML（不用重跑视频）。
            manifest = load_manifest(job_dir)
            manifest.setdefault("artifacts", {})
            manifest["instrument"] = instrument
            try:
                measures = write_tab_score(job_dir, manifest, title=folder.name, progress=timer)
            except Exception as exc:
                manifest["error"] = f"读 TAB 没完成：{exc}"
                save_manifest(job_dir, manifest, strict=False)
                raise
            save_manifest(job_dir, manifest)

        timing = timer.finish() if timer is not None else {"reused": mode != "rerun", "seconds": round(time.time() - started, 3)}
        if metrics is not None:
            metrics.update(timing)
            metrics["job"] = job_dir.name
            metrics["status"] = "ok"
            metrics["measures"] = _measure_count(job_dir, measures)
            metrics["issues_count"], metrics["issues_sha256"] = _issues_digest(job_dir)
            metrics["musicxml_sha256"] = _file_sha256(job_dir / "score.musicxml")
            metrics["tempo"] = _read_xml_tempo(job_dir / "score.musicxml")
            if mode in ("rerun", "snapshot"):
                metrics["measures_sha256"] = _measures_png_sha256(job_dir / "measures")

        if answers[0].suffix.lower() == ".gp":
            # 没有读 .gp 的代码，只比小节数：丢没丢小节一眼能看出来。
            ours_bars = sum(1 + item.rests_after for item in measures) if measures is not None else _xml_bar_count(job_dir / "score.musicxml")
            ans_bars = _gp_bars(answers[0])
            bars = f"小节数 答案 {ans_bars} / 我们 {ours_bars}"
            ink = check_job(job_dir)
            if metrics is not None:
                metrics.update({"answer_kind": "gp", "answer_measures": ans_bars, "bars": ours_bars})
            if mode not in ("snapshot", "from_jobs"):
                (job_dir / "compare.txt").write_text(f"{bars}\n{ink.summary()}\n", encoding="utf-8")
            return f"{folder.name}（{job_dir.name}，{time.time() - started:.0f} 秒）\n  {bars}\n  {ink.summary()}"

        xml = answers[0].suffix.lower() in (".musicxml", ".xml")
        reference = read_reference(answers[0], expands_like(job_dir / "score.musicxml", answers[0]) if xml else True)
        structure = align_structure(measures, reference) if measures is not None else None
        direct = None
        if xml:
            result = compare_xml(job_dir / "score.musicxml", answers[0])
            core = result.core
            lines = core.lines
            # 再直接对照两个 XML 的原文（双谱表、符杠、符干、闷音、拍号的写法），明细写 xmldiff.txt。
            diff_out = None if mode in ("snapshot", "from_jobs") else (job_dir / "xmldiff.txt")
            direct = run_diff(job_dir / "score.musicxml", answers[0], diff_out)
        else:
            if measures is None:
                from video2score.tabscore import read_job

                measures = read_job(job_dir)
            result = compare(measures, reference)
            core = result
            lines = result.lines
        ink = check_job(job_dir)
        if metrics is not None:
            metrics.update(
                {
                    "answer_kind": "musicxml" if xml else "pdf",
                    "answer_measures": core.measures,
                    "matched": core.matched,
                    "all_exact": core.all_exact,
                    "rhythm_exact": core.rhythm_exact,
                    "frets_right": core.frets_right,
                    "frets": core.frets,
                    "notes_right": core.notes_right,
                    "notes": core.notes,
                    "missing": list(core.missing),
                    "extra": list(core.extra),
                }
            )
            if xml:
                hit, _miss, false = result.repeats
                ours_tempo, answer_tempo = result.tempo
                metrics["marks"] = {
                    "调号对的小节": result.keys[0],
                    "拍号对的小节": result.meters[0],
                    "反复线对的": hit,
                    "多出的反复线": -false,
                    "调弦对": int(result.tuning[0] == result.tuning[1]),
                    "速度对": int(ours_tempo == answer_tempo or None not in (ours_tempo, answer_tempo) and abs(ours_tempo - answer_tempo) <= 2),
                    "写了几行谱": sum(ours for ours, _answer in direct.roles.values()),
                }
            if direct is not None:
                metrics["differing"] = list(direct.differing)
                metrics["absent"] = list(direct.absent)
                metrics["xml_counts"] = {
                    role: {key: value[1] for key, value in items.items() if value[1]}
                    for role, items in direct.counts.items()
                }
    except Exception as exc:  # 一首出错不影响别的
        if metrics is not None:
            metrics["status"] = "error"
            metrics["error"] = str(exc)
        return f"{folder.name}: 出错 {exc}"
    finally:
        _cleanup_stage(temp_stage, linked_measures)

    header_parts = ([structure.summary()] if structure is not None else []) + [ink.summary(), result.summary()]
    if mode not in ("snapshot", "from_jobs"):
        report = "\n".join(header_parts) + "\n\n" + "\n\n".join(lines) + "\n"
        (job_dir / "compare.txt").write_text(report, encoding="utf-8")
    return (
        f"{folder.name}（{job_dir.name}，{time.time() - started:.0f} 秒）\n  "
        + "\n  ".join(part.replace("\n", "\n  ") for part in header_parts)
        + ("\n  " + direct.summary().replace("\n", "\n  ") if direct is not None else "")
    )


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _issues_digest(job_dir: Path) -> tuple[int, str | None]:
    path = job_dir / "tab_issues.txt"
    if not path.is_file():
        return 0, None
    raw = path.read_bytes()
    lines = [line for line in raw.decode("utf-8", errors="replace").splitlines() if line.strip()]
    return len(lines), hashlib.sha256(raw).hexdigest()


def _measures_png_sha256(folder: Path) -> str | None:
    if not folder.is_dir():
        return None
    digest = hashlib.sha256()
    files = sorted(folder.glob("*.png"), key=lambda item: item.name)
    if not files:
        return None
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _measure_count(job_dir: Path, measures: list[Any] | None) -> int:
    path = job_dir / "measures.json"
    if path.is_file():
        return len(json.loads(path.read_text(encoding="utf-8")))
    return len(measures) if measures is not None else 0


def _xml_bar_count(path: Path) -> int:
    if not path.is_file():
        return 0
    return path.read_text(encoding="utf-8", errors="replace").count("<measure ")


def _read_xml_tempo(path: Path) -> str | None:
    if not path.is_file():
        return None
    match = _TEMPO_RE.search(path.read_text(encoding="utf-8", errors="replace"))
    return match[1] if match else None


def _bar_sort_key(value: str) -> tuple[int, str]:
    digits = re.match(r"(\d+)", value)
    return (int(digits[1]) if digits else 0, value)


def compare_snapshots(base: dict[str, Any], current: dict[str, Any], *, exact: bool = False) -> dict[str, Any]:
    """逐首对比两份基准快照，返回变化明细和是否退步。"""
    base_songs: dict[str, Any] = base.get("songs") or {}
    curr_songs: dict[str, Any] = current.get("songs") or {}
    if current.get("wanted"):  # 只跑了指定的几首：基线里别的歌不算缺
        base_songs = {name: song for name, song in base_songs.items() if name in current["wanted"]}
    only_base = sorted(set(base_songs) - set(curr_songs))
    only_curr = sorted(set(curr_songs) - set(base_songs))
    common = sorted(set(base_songs) & set(curr_songs))

    changed: list[dict[str, Any]] = []
    regressed: list[str] = []
    same = 0
    totals = {
        "all_exact": [0, 0],
        "matched": [0, 0],
        "differing": [0, 0],
        "issues": [0, 0],
    }

    for name in common:
        old, new = base_songs[name], curr_songs[name]
        old_err = old.get("status") == "error"
        new_err = new.get("status") == "error"
        if old_err or new_err:
            if old_err != new_err or old.get("error") != new.get("error"):
                entry = {"song": name, "reasons": [f"状态：{old.get('error') or '正常'} → {new.get('error') or '正常'}"], "regressed": new_err}
                changed.append(entry)
                if new_err:
                    regressed.append(name)
            else:
                changed.append({"song": name, "reasons": [f"两边都出错，没比：{new.get('error')}"], "regressed": False})
            continue

        totals["all_exact"][0] += int(old.get("all_exact") or 0)
        totals["all_exact"][1] += int(new.get("all_exact") or 0)
        totals["matched"][0] += int(old.get("matched") or 0)
        totals["matched"][1] += int(new.get("matched") or 0)
        totals["differing"][0] += len(old.get("differing") or [])
        totals["differing"][1] += len(new.get("differing") or [])
        totals["issues"][0] += int(old.get("issues_count") or 0)
        totals["issues"][1] += int(new.get("issues_count") or 0)

        reasons: list[str] = []
        is_regressed = False

        if old.get("measures") != new.get("measures"):
            reasons.append(f"格 {old.get('measures')}→{new.get('measures')}")
        if old.get("all_exact") != new.get("all_exact") or old.get("matched") != new.get("matched"):
            reasons.append(f"全对 {old.get('all_exact')}/{old.get('matched')}→{new.get('all_exact')}/{new.get('matched')}")
            if (new.get("all_exact") or 0) < (old.get("all_exact") or 0) or (new.get("matched") or 0) < (old.get("matched") or 0):
                is_regressed = True
        old_missing, new_missing = set(old.get("missing") or []), set(new.get("missing") or [])
        old_extra, new_extra = set(old.get("extra") or []), set(new.get("extra") or [])
        if new_missing - old_missing:
            reasons.append(f"新缺号 {sorted(new_missing - old_missing)}")
            is_regressed = True
        if new_extra - old_extra:
            reasons.append(f"新多号 {sorted(new_extra - old_extra)}")
            is_regressed = True

        old_diff, new_diff = set(old.get("differing") or []), set(new.get("differing") or [])
        fixed = sorted(old_diff - new_diff, key=_bar_sort_key)
        broken = sorted(new_diff - old_diff, key=_bar_sort_key)
        if fixed or broken:
            part = f"差别 {len(old_diff)}→{len(new_diff)}"
            if fixed:
                part += f" 修好 {fixed}"
            if broken:
                part += f" 新错 {broken}"
                is_regressed = True
            reasons.append(part)

        count_ups: list[str] = []
        old_marks, new_marks = old.get("marks") or {}, new.get("marks") or {}
        for key in old_marks:  # 每一项都是越大越好；旧基线没记的不比
            ov, nv = old_marks[key], new_marks.get(key, 0)
            if nv != ov:
                reasons.append(f"{key} {abs(ov)}→{abs(nv)}")
                is_regressed = is_regressed or nv < ov

        old_counts = old.get("xml_counts") or {}
        new_counts = new.get("xml_counts") or {}
        for role in sorted(set(old_counts) | set(new_counts)):
            label = "五线谱" if role == "notation" else "TAB"
            o_role = old_counts.get(role) or {}
            n_role = new_counts.get(role) or {}
            for key in sorted(set(o_role) | set(n_role)):
                ov, nv = int(o_role.get(key) or 0), int(n_role.get(key) or 0)
                if nv > ov:
                    count_ups.append(f"{label} {_XML_NAMES.get(key, key)} {ov}→{nv}")
        if count_ups:
            reasons.append("逐项变多：" + "，".join(count_ups))
            is_regressed = True

        if old.get("tempo") != new.get("tempo"):
            reasons.append(f"速度 {old.get('tempo') or '-'}→{new.get('tempo') or '-'}")
        if old.get("issues_count") != new.get("issues_count") or old.get("issues_sha256") != new.get("issues_sha256"):
            reasons.append(f"提醒 {old.get('issues_count')}→{new.get('issues_count')}" + ("（文字有变）" if old.get("issues_sha256") != new.get("issues_sha256") else ""))
            if exact:
                is_regressed = True
        if exact and (not new.get("musicxml_sha256") or old.get("musicxml_sha256") != new.get("musicxml_sha256")):
            reasons.append("score.musicxml 字节有变" if old.get("musicxml_sha256") and new.get("musicxml_sha256") else "score.musicxml 没有可比的")
            is_regressed = True
        if exact and old.get("measures_sha256") and new.get("measures_sha256") and old.get("measures_sha256") != new.get("measures_sha256"):
            reasons.append("measures/*.png 字节有变")
            is_regressed = True

        if reasons:
            changed.append({"song": name, "reasons": reasons, "regressed": is_regressed})
            if is_regressed:
                regressed.append(name)
        else:
            same += 1

    return {
        "common": len(common),
        "same": same,
        "only_base": only_base,
        "only_curr": only_curr,
        "changed": changed,
        "regressed": regressed,
        "totals": totals,
        "exact": exact,
    }


def _print_comparison(base_path: Path, current_path: Path, *, exact: bool = False) -> int:
    base = json.loads(base_path.read_text(encoding="utf-8"))
    current = json.loads(current_path.read_text(encoding="utf-8"))
    diff = compare_snapshots(base, current, exact=exact)
    print(f"\n=== 回归对比（{'严格逐字节' if exact else '准确率'}）：{base_path.name} → {current_path.name} ===", flush=True)
    if diff["only_base"]:
        print(f"仅基线有（{len(diff['only_base'])}）：{', '.join(diff['only_base'])}", flush=True)
    if diff["only_curr"]:
        print(f"仅本次有（{len(diff['only_curr'])}）：{', '.join(diff['only_curr'])}", flush=True)
    for item in diff["changed"]:
        tag = "[退步]" if item["regressed"] else "[变化]"
        print(f"  {tag} {item['song']}：{'；'.join(item['reasons'])}", flush=True)
    t = diff["totals"]
    print(
        f"汇总：共比 {diff['common']} 首，完全一致 {diff['same']} 首，变化 {len(diff['changed'])} 首，退步 {len(diff['regressed'])} 首；"
        f"全对 {t['all_exact'][0]}→{t['all_exact'][1]}/{t['matched'][1]}，有差别小节 {t['differing'][0]}→{t['differing'][1]}，"
        f"提醒行 {t['issues'][0]}→{t['issues'][1]}",
        flush=True,
    )
    if not diff["common"]:
        print("一首都没比到：检查曲名、作业目录和基线。", flush=True)
        return 2
    return 1 if diff["regressed"] or diff["only_base"] else 0


def _peak_memory() -> int | None:
    """本进程到现在为止的内存峰值。Windows 用 PeakWorkingSetSize，macOS/Linux 用 rusage。"""
    if sys.platform != "win32":
        try:
            import resource

            value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            return value if sys.platform == "darwin" else value * 1024
        except (ImportError, OSError):
            return None
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t)
            for name in (
                "PeakWorkingSetSize",
                "WorkingSetSize",
                "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage",
                "PagefileUsage",
                "PeakPagefileUsage",
            )
        ]

    counters = Counters(cb=ctypes.sizeof(Counters))
    current = ctypes.windll.kernel32.GetCurrentProcess
    current.restype = wintypes.HANDLE
    info = ctypes.windll.psapi.GetProcessMemoryInfo
    info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    return counters.PeakWorkingSetSize if info(current(), ctypes.byref(counters), counters.cb) else None


def _report_peaks(peaks: dict[int, int | None]) -> None:
    """每个进程的内存峰值打到 stderr，不混进比对结果。"""
    known = sorted((peak for peak in peaks.values() if peak), reverse=True)
    if known:
        text = "、".join(f"{peak / 2**20:.0f}" for peak in known)
        print(f"内存峰值（MB，每个进程）：{text}；最大 {known[0] / 2**20:.0f}", file=sys.stderr, flush=True)


def _write_metrics(metrics: dict[str, Any], out_path: Path | None = None) -> Path:
    """把基准指标写到 jobs/_bench（或指定路径），避免混入作业产物和比较结果。"""
    if out_path is not None:
        path = out_path
        path.parent.mkdir(parents=True, exist_ok=True)
    else:
        folder = JOBS_DIR / "_bench"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"bench-metrics-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"指标：{path}", file=sys.stderr, flush=True)
    return path


def _pdf_bench(wanted: set[str]) -> int:
    """PDF 输入：每首的原谱 PDF 转一遍，和 MusicXML 答案比。"""
    for folder in sorted(TEST_DIR.iterdir()):
        answers = sorted(folder.glob("*.musicxml")) or sorted(folder.glob("*.xml"))
        if not folder.is_dir() or (wanted and folder.name not in wanted) or not answers:
            continue
        for pdf in sorted(folder.glob("*.pdf"))[:1]:
            started = time.time()
            try:
                job_dir = run(str(pdf), Options(), progress=None)
                result = compare_xml(job_dir / "score.musicxml", answers[0])
                text = result.summary().replace("\n", "\n  ")
            except Exception as exc:
                text = f"出错 {exc}"
            print(f"{folder.name}（{time.time() - started:.0f} 秒）\n  {text}", flush=True)
    return 0


def _instrument(answer: Path) -> str:
    """测试时替用户选乐器：MusicXML 答案按调弦（最低弦低于 C2 是贝斯），别的答案都是贝斯谱。"""
    from video2score.refxml import read_tuning

    tuning = read_tuning(answer) if answer.suffix.lower() in (".musicxml", ".xml") else None
    return "guitar" if tuning and min(tuning) >= 36 else "bass"


def _gp_bars(path: Path) -> int:
    with zipfile.ZipFile(path) as archive:
        return archive.read("Content/score.gpif").count(b"<MasterBar>")


def _video(folder: Path) -> Path:
    for name in ("source-1080.mp4", "source.mp4"):
        if (folder / name).is_file():
            return folder / name
    others = sorted(folder.glob("*.mp4"))
    if others:
        return others[0]
    link = folder / "source.txt"
    if not link.is_file():
        raise FileNotFoundError(f"{folder} 里没有视频，也没有 source.txt")
    from video2score.fetch import download_bilibili

    return download_bilibili(link.read_text(encoding="utf-8").strip(), folder / "source.mp4")


def _latest_jobs(root: Path | None = None) -> dict[str, Path]:
    """每个视频（source.ref 或所在曲名目录）最近一次跑完的作业。整个作业目录只扫一遍。"""
    folder = root or JOBS_DIR
    found: dict[str, Path] = {}
    if not folder.is_dir():
        return found
    for job_dir in sorted(folder.glob("2*")):
        try:
            manifest = load_manifest(job_dir)
        except Exception:
            continue
        ref = manifest.get("source", {}).get("ref")
        if ref and (job_dir / "measures.json").is_file():
            found[ref] = job_dir
            found[f"name:{Path(ref).parent.name}"] = job_dir
    return found


def _find_job(latest: dict[str, Path], folder: Path, video: Path) -> Path | None:
    return latest.get(str(video.resolve())) or latest.get(f"name:{folder.name}")


if __name__ == "__main__":
    raise SystemExit(main())

"""在"视频 + 标准答案"配对上跑一遍，看拼出来的小节全不全、干净图有没有丢音符、识别对不对。

python -m video2score bench-pdf                  全部（复用每个视频最近一次的作业）
python -m video2score bench-pdf --rerun          重新跑视频
python -m video2score bench-pdf <曲名> <曲名>     只跑这几首（jobs/_user_test 下的文件夹名）
python -m video2score bench-pdf --pdf            改成从原谱 PDF（GP 导出的矢量谱）转
python -m video2score bench-pdf --jobs=6         几首同时跑（每首一个进程），输出照旧按曲名顺序

测试集在 jobs/_user_test/<曲名>/：标准答案（MusicXML 优先，.musicxml 或 GP8 导出的 .xml；没有就用 Guitar Pro 导出的原谱 PDF；只有 .gp 时只比小节数），
加上视频（source-1080.mp4 或 source.mp4；没有的话按 source.txt 里的 B 站链接下载成 source.mp4）。每首的明细写到作业目录的 compare.txt。
"""

from __future__ import annotations

import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2

from video2score.compare import align_structure, compare, compare_xml
from video2score.inkcheck import check_job
import video2score.jobs as jobs
from video2score.frames import video_info
from video2score.jobs import JOBS_DIR, load_manifest, save_manifest
from video2score.reference import read_reference
from video2score.refxml import expands_like
from video2score.run import Options, run, write_tab_score
from video2score.xmldiff import run_diff

TEST_DIR = JOBS_DIR / "_user_test"


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    rerun = "--rerun" in args
    workers = max(1, int(next((arg.split("=", 1)[1] for arg in args if arg.startswith("--jobs=")), 1)))
    wanted = {arg for arg in args if not arg.startswith("--")}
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
    latest = {} if rerun else _latest_jobs()
    if workers == 1:
        for folder, answers in songs:
            print(_one(folder, answers, rerun, latest), flush=True)
        _report_peaks({os.getpid(): _peak_memory()})
        return 0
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
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(str(JOBS_DIR),)) as pool:
        order = sorted(range(len(songs)), key=lambda index: lengths[index], reverse=True)
        futures = {pool.submit(_one_in_worker, *songs[index], rerun, latest): index for index in order}
        for future in as_completed(futures):
            index = futures[future]
            try:
                rows[index], pid, peak = future.result()
                peaks[pid] = peak
            except Exception as exc:  # 进程整个挂了（比如内存不够被杀）：没跑完的每首都记出错
                rows[index] = f"{songs[index][0].name}: 出错 {exc!r}"
            while printed < len(rows) and rows[printed] is not None:
                print(rows[printed], flush=True)
                printed += 1
    _report_peaks(peaks)
    return 0


def _init_worker(jobs_dir: str) -> None:
    """子进程是重新导入的模块：作业目录按父进程当时的设置（可能被换到别处）再设一遍。"""
    global JOBS_DIR
    jobs.JOBS_DIR = JOBS_DIR = Path(jobs_dir)
    cv2.setNumThreads(1)


def _one_in_worker(folder: Path, answers: list[Path], rerun: bool, latest: dict[str, Path]) -> tuple[str, int, int | None]:
    return _one(folder, answers, rerun, latest), os.getpid(), _peak_memory()


def _one(folder: Path, answers: list[Path], rerun: bool, latest: dict[str, Path]) -> str:
    """跑一首、和答案比，返回要打印的那几行。"""
    started = time.time()
    try:
        video = _video(folder)
        job_dir = None if rerun else latest.get(str(video.resolve()))
        instrument = _instrument(answers[0])
        if job_dir is None:
            # 只做到截图谱：TAB 下面按曲名读一次就够了，不用读两遍。
            job_dir = run(str(video), Options(instrument=instrument, tab=False), progress=None)
        # 每次按现在的识别代码重新导出 MusicXML（不用重跑视频），再拿导出的文件和答案比。
        manifest = load_manifest(job_dir)
        manifest.setdefault("artifacts", {})
        manifest["instrument"] = instrument
        try:
            measures = write_tab_score(job_dir, manifest, title=folder.name)
        except Exception as exc:
            # 和 run 里读 TAB 失败时一样，把原因记进 manifest，这一首照样记为出错。
            manifest["error"] = f"读 TAB 没完成：{exc}"
            save_manifest(job_dir, manifest, strict=False)
            raise
        save_manifest(job_dir, manifest)
        if answers[0].suffix.lower() == ".gp":
            # 没有读 .gp 的代码，只比小节数：丢没丢小节一眼能看出来。
            bars = f"小节数 答案 {_gp_bars(answers[0])} / 我们 {sum(1 + item.rests_after for item in measures)}"
            ink = check_job(job_dir)
            (job_dir / "compare.txt").write_text(f"{bars}\n{ink.summary()}\n", encoding="utf-8")
            return f"{folder.name}（{job_dir.name}，{time.time() - started:.0f} 秒）\n  {bars}\n  {ink.summary()}"
        xml = answers[0].suffix.lower() in (".musicxml", ".xml")
        reference = read_reference(answers[0], expands_like(job_dir / "score.musicxml", answers[0]) if xml else True)
        structure = align_structure(measures, reference)
        direct = None
        if answers[0].suffix.lower() in (".musicxml", ".xml"):
            result = compare_xml(job_dir / "score.musicxml", answers[0])
            lines = result.core.lines
            # 再直接对照两个 XML 的原文（双谱表、符杠、符干、闷音、拍号的写法），明细写 xmldiff.txt。
            direct = run_diff(job_dir / "score.musicxml", answers[0], job_dir / "xmldiff.txt")
        else:
            result = compare(measures, reference)
            lines = result.lines
        ink = check_job(job_dir)
    except Exception as exc:  # 一首出错不影响别的
        return f"{folder.name}: 出错 {exc}"
    report = structure.summary() + "\n" + ink.summary() + "\n" + result.summary() + "\n\n" + "\n\n".join(lines) + "\n"
    (job_dir / "compare.txt").write_text(report, encoding="utf-8")
    return (
        f"{folder.name}（{job_dir.name}，{time.time() - started:.0f} 秒）\n  {structure.summary()}\n  {ink.summary()}\n  "
        + result.summary().replace("\n", "\n  ")
        + ("\n  " + direct.summary().replace("\n", "\n  ") if direct is not None else "")
    )


def _peak_memory() -> int | None:
    """本进程到现在为止的内存峰值（字节，Windows 的 PeakWorkingSetSize）。别的系统返回 None。"""
    if sys.platform != "win32":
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
        print(f"内存峰值（MB，每个进程）：{text}；合计 {sum(known) / 2**20:.0f}", file=sys.stderr, flush=True)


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


def _latest_jobs() -> dict[str, Path]:
    """每个视频（source.ref）最近一次跑完的作业。整个作业目录只扫一遍。"""
    found: dict[str, Path] = {}
    for job_dir in sorted(JOBS_DIR.glob("2*")):
        try:
            manifest = load_manifest(job_dir)
        except Exception:
            continue
        ref = manifest.get("source", {}).get("ref")
        if ref and (job_dir / "measures.json").is_file():
            found[ref] = job_dir
    return found


if __name__ == "__main__":
    raise SystemExit(main())

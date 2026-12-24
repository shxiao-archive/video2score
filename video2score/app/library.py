"""历史作业：列表、详情（含识别摘要）、改曲名、文件、有问题的小节、打开文件夹、删除（移到回收站）、
清理视频下载缓存、清空回收站。"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any

from video2score.issues import normalize_entry
from video2score.jobs import load_manifest, replace_text, save_manifest
from video2score.paths import JOBS_DIR, TRASH_DIR, UPLOADS_DIR

# 作业目录名：年月日-时分秒-4 位十六进制。jobs/ 下以 _ 开头的是测试集、回收站这类，不是作业。
_JOB_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{4}")

# manifest 里的产物，按界面上的顺序；(名称, 下载时文件名的后缀)。
FILES = {
    "engraved_pdf": ("排版 PDF", ".pdf"),
    "pdf": ("截图谱 PDF", "（截图谱）.pdf"),
    "musicxml": ("MusicXML", ".musicxml"),
    "gp": ("GP（.gp）", ".gp"),
    "gpx": ("GP6（.gpx）", ".gpx"),
    "gp5": ("GP5（.gp5）", ".gp5"),
}
STATUS = {"captured": "只有截图谱", "omr_done": "完成", "failed": "失败", "running": "没跑完"}
_DONE = ("captured", "omr_done")


def job_dir(job_id: str) -> Path:
    if not _JOB_ID.fullmatch(job_id or ""):
        raise FileNotFoundError(f"找不到作业：{job_id}")
    path = JOBS_DIR / job_id
    if not (path / "manifest.json").is_file():
        raise FileNotFoundError(f"找不到作业：{job_id}")
    return path


def list_jobs() -> list[dict[str, Any]]:
    """所有作业，新的在前。本程序正在跑的不列（进度在"进行中"里）；别的 running 是跑到一半被杀的，列出来能删。

    shortcut: 只认本进程的 pid，命令行正在跑的作业这里也显示"没跑完"，要两边同时用再改成查进程是否活着。
    """
    if not JOBS_DIR.is_dir():
        return []
    found = []
    for path in sorted(JOBS_DIR.iterdir(), key=lambda item: item.name, reverse=True):
        if not _JOB_ID.fullmatch(path.name) or not (path / "manifest.json").is_file():
            continue
        try:
            manifest = load_manifest(path)
            if manifest.get("status") == "running" and manifest.get("pid") == os.getpid():
                continue
            found.append(summary(path, manifest))
        except Exception:  # 坏掉的 manifest 不影响别的作业
            continue
    return found


def summary(path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    from video2score.run import score_info

    title, artist, credit = score_info(manifest)
    video = manifest["source"].get("video") or {}
    artifacts = manifest.get("artifacts") or {}
    files = [
        {"key": key, "label": label, "path": artifacts[key]}
        for key, (label, _suffix) in FILES.items()
        if artifacts.get(key) and (path / artifacts[key]).is_file()
    ]
    return {
        "id": path.name,
        "title": title or path.name,
        "artist": artist,
        "credit": credit,
        "link": video.get("link") or (manifest["source"]["ref"] if manifest["source"]["type"] != "local" else ""),
        "created": _created(path.name),
        "status": manifest.get("status"),
        "status_text": STATUS.get(manifest.get("status"), manifest.get("status")),
        "error": manifest.get("error") or manifest.get("export_error"),
        "measures": manifest.get("measures"),
        "issues": sum(not item["minor"] and not item["checked"] for item in issues(path)),
        "files": files,
        "can_export": (path / "score.musicxml").is_file(),
        "reread": reread_problem(path, manifest),  # None：能重新识别；否则是不能的原因
        "can_retry": manifest.get("status") in ("failed", "running"),
        "cache": _size(cache_dir(path, manifest)),
    }


def detail(job_id: str) -> dict[str, Any]:
    path = job_dir(job_id)
    manifest = load_manifest(path)
    data = summary(path, manifest)
    data["issue_list"] = _attach_neighbors(path, issues(path))
    data["info"] = score_summary(path, manifest)
    data["layout"] = (manifest.get("sampling") or {}).get("mode", {}).get("layout")
    data["tempo_override"] = manifest.get("tempo_override")
    return data


def reread_problem(path: Path, manifest: dict[str, Any]) -> str | None:
    """不能重新识别的原因；能就 None。重新识别只读存下的小节图（矢量谱读 score.pdf），不重跑视频。"""
    if manifest.get("status") not in _DONE:
        return "这首没转完，请用“重试”。"
    if "tab" not in (manifest.get("notation") or ""):
        return "这首只认出了五线谱（没有 TAB），重新识别也读不了。"
    if manifest.get("vector"):
        return None if (path / "score.pdf").is_file() else "原 PDF（score.pdf）不在了，请重新转谱。"
    if not (path / "measures.json").is_file() or not (path / "measures").is_dir():
        return "作业里没有小节图（measures 文件夹），请重新转谱。"
    return None


_STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_ALTER = {-1: "♭", 1: "♯"}


def score_summary(path: Path, manifest: dict[str, Any]) -> list[list[str]]:
    """详情里的识别摘要：[(名称, 内容)]，按 score.musicxml 读；旧作业、只有截图谱的作业只给 manifest 里有的。"""
    rows: list[list[str]] = []
    instrument = {"bass": "贝斯", "guitar": "吉他"}.get(manifest.get("instrument") or "")
    xml = path / "score.musicxml"
    try:
        root = ET.parse(xml).getroot() if xml.is_file() else None
    except ET.ParseError:
        root = None
    if root is None:
        if instrument:
            rows.append(["乐器", instrument])
        if manifest.get("measures"):
            rows.append(["小节数", str(manifest["measures"])])
        return rows
    strings = sorted(
        (int(item.get("line") or 0), item.findtext("tuning-step") or "", int(item.findtext("tuning-alter") or 0), int(item.findtext("tuning-octave") or 0))
        for item in root.iter("staff-tuning")
    )
    midi = [_STEPS.get(step, 0) + alter + 12 * (octave + 1) for _line, step, alter, octave in strings]
    if not instrument and midi:
        instrument = "贝斯" if min(midi) < 36 else "吉他"
    if instrument:
        rows.append(["乐器", instrument])
    if strings:
        rows.append(["调弦", " ".join(step + _ALTER.get(alter, "") for _line, step, alter, _octave in strings) + f"（{len(strings)} 弦）"])
    # 第 2 行 TAB 的调号、拍号（number="2"）是重复的。
    keys = _distinct(int(item.findtext("fifths") or 0) for item in root.iter("key") if item.get("number") in (None, "1"))
    if keys:
        rows.append(["调号", " → ".join("无升降号" if fifths == 0 else f"{abs(fifths)} 个{'升' if fifths > 0 else '降'}号" for fifths in keys)])
    times = _distinct(f"{item.findtext('beats')}/{item.findtext('beat-type')}" for item in root.iter("time") if item.get("number") in (None, "1"))
    if times:
        rows.append(["拍号", "、".join(times)])
    tempo = next((item.get("tempo") for item in root.iter("sound") if item.get("tempo")), None)
    rows.append(["速度", f"♩ = {tempo}" if tempo else "没读到"])
    part = root.find("part")
    rows.append(["小节数", str(len(part.findall("measure")) if part is not None else manifest.get("measures") or 0)])
    return rows


def _distinct(values: Any) -> list[Any]:
    return list(dict.fromkeys(values))


def rename(job_id: str, title: str, artist: str) -> dict[str, Any]:
    """改曲名、原唱：存进 manifest（score_info 优先用），并改 score.musicxml 的抬头（以后导出的 GP、排版 PDF 跟着变）。
    曲名空着就恢复成按视频信息自动取的。"""
    title, artist = title.strip(), artist.strip()
    if len(title) > 200 or len(artist) > 200:
        raise ValueError("曲名、原唱都不能超过 200 个字。")
    path = job_dir(job_id)
    manifest = load_manifest(path)
    if title:
        manifest["title"] = title
    else:
        manifest.pop("title", None)
    manifest["artist"] = artist
    xml = path / "score.musicxml"
    if xml.is_file():
        from video2score.run import score_info

        _retitle(xml, *score_info(manifest)[:2])
    save_manifest(path, manifest, strict=manifest.get("status") != "running")  # 没跑完的也能改名
    return summary(path, manifest)


def _retitle(xml: Path, title: str, artist: str) -> None:
    """只换 MusicXML 的 work-title 和 composer，别的原样（GP 的处理指令、声明和 DOCTYPE 都留着）。"""
    from video2score.refxml import parse_musicxml

    text = xml.read_text(encoding="utf-8")
    head = text[: text.index("<score-partwise")]
    root = parse_musicxml(xml)
    work = root.find("work")
    if work is None:
        work = ET.Element("work")
        work.tail = "\n  "
        root.insert(0, work)
    work_title = work.find("work-title")
    if work_title is None:
        work_title = ET.SubElement(work, "work-title")
    work_title.text = title
    ident = root.find("identification")
    creator = None if ident is None else next((item for item in ident.findall("creator") if item.get("type") in ("composer", "artist")), None)
    if artist:
        if ident is None:
            ident = ET.Element("identification")
            ident.tail = work.tail
            root.insert(list(root).index(work) + 1, ident)
        if creator is None:
            creator = ET.Element("creator", type="composer")
            ident.insert(0, creator)
        creator.text = artist
    elif creator is not None:
        ident.remove(creator)
        if not len(ident):
            root.remove(ident)
    replace_text(xml, head + ET.tostring(root, encoding="unicode") + "\n")


_REVIEW_FILE = "review_state.json"


def _review_key(entry: dict[str, Any]) -> str:
    """稳定的核对勾选键：按小节图路径（或全曲位置）+ 提醒类别组合，不按会变的小节号；出现新类别提醒时自动回到未核对。
    没有时间的整首提醒带上文字：同一类可以有好几条（缺第 3 小节、缺第 9 小节）。"""
    codes = ",".join(sorted({str(item.get("code") or "other") for item in entry.get("items") or []}))
    if entry.get("scope") == "song" or entry.get("number") is None:
        sec = entry.get("seconds")
        return f"song|{codes}|{sec if isinstance(sec, (int, float)) else ' '.join(entry.get('issues') or [])[:200]}"
    anchor = entry.get("image") or f"bar:{entry.get('number')}"
    return f"{anchor}|{codes}"


def load_review_state(path: Path) -> set[str]:
    state_file = path / _REVIEW_FILE
    if not state_file.is_file():
        return set()
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
    except Exception:
        return set()
    checked = data.get("checked") if isinstance(data, dict) else None
    return {str(item) for item in checked} if isinstance(checked, list) else set()


def set_reviewed(job_id: str, key: str, checked: bool) -> dict[str, Any]:
    key = (key or "").strip()
    if not key or len(key) > 300:
        raise ValueError("核对项标识无效。")
    path = job_dir(job_id)
    state = load_review_state(path)
    if checked:
        state.add(key)
    else:
        state.discard(key)
    replace_text(path / _REVIEW_FILE, json.dumps({"checked": sorted(state)}, ensure_ascii=False, indent=1) + "\n")
    remaining = sum(not item["minor"] and not item["checked"] for item in issues(path))
    return {"key": key, "checked": key in state, "remaining": remaining}


def set_tempo_override(job_id: str, tempo: int) -> int:
    """保存手动修正的速度（只用于原谱未印速度、由程序估算的情况）；重新识别时沿用。"""
    if not isinstance(tempo, int) or isinstance(tempo, bool) or not 20 <= tempo <= 320:
        raise ValueError("速度请填 20 到 320 之间的整数。")
    path = job_dir(job_id)
    manifest = load_manifest(path)
    manifest["tempo_override"] = tempo
    save_manifest(path, manifest)
    return tempo


def _attach_neighbors(path: Path, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """给带小节图的提醒补上前后相邻小节的图路径和号，方便界面一眼看出丢格或串格。"""
    lib_path = path / "measures.json"
    if not lib_path.is_file():
        return items
    try:
        records = json.loads(lib_path.read_text(encoding="utf-8"))
    except Exception:
        return items
    by_image = {record.get("image"): index for index, record in enumerate(records) if record.get("image")}
    enriched: list[dict[str, Any]] = []
    for item in items:
        row = dict(item)
        idx = by_image.get(item.get("image"))
        if idx is not None:
            if idx > 0:
                prev_rec = records[idx - 1]
                row["prev_image"] = prev_rec.get("image")
                row["prev_number"] = prev_rec.get("number") or prev_rec.get("index")
            if idx + 1 < len(records):
                next_rec = records[idx + 1]
                row["next_image"] = next_rec.get("image")
                row["next_number"] = next_rec.get("number") or next_rec.get("index")
        enriched.append(row)
    return enriched


def issues(path: Path) -> list[dict[str, Any]]:
    """有问题的小节：tab_issues.json（带小节图与结构化字段）；旧作业缺少字段或只有 tab_issues.txt 时自动补齐。"""
    try:
        found = json.loads((path / "tab_issues.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):  # 旧作业没有；写坏了的也退回读 txt，别让整首从列表里消失
        text = path / "tab_issues.txt"
        if not text.is_file():
            return []
        found = [{"number": None, "image": None, "issues": [line]} for line in text.read_text(encoding="utf-8").splitlines() if line.strip()]
    checked = load_review_state(path)
    out: list[dict[str, Any]] = []
    for raw_item in found:
        entry = normalize_entry(raw_item)
        key = _review_key(entry)
        entry["review_key"] = key
        entry["checked"] = key in checked
        out.append(entry)
    return out


def job_file(job_id: str, relative: str) -> Path:
    """作业目录里的一个文件；不许跳出作业目录。"""
    root = job_dir(job_id).resolve()
    path = (root / relative).resolve()
    if root not in path.parents or not path.is_file():
        raise FileNotFoundError(relative)
    return path


def download_name(job_id: str, key: str) -> str:
    """下载时的文件名：曲名加后缀（去掉文件名里不能用的字符）。"""
    from video2score.run import score_info

    title = score_info(load_manifest(job_dir(job_id)))[0]
    title = re.sub(r'[\\/:*?"<>|\r\n]+', " ", title).strip()[:80] or job_id
    return title + FILES.get(key, ("", ""))[1]


def open_folder(job_id: str) -> None:
    path = job_dir(job_id)
    if sys.platform == "win32":
        os.startfile(path)  # noqa: S606 —— 打开资源管理器
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def _own_upload(path: Path) -> Path | None:
    """只有这个作业在用的上传视频；别的作业也在用（或者看不清）就返回 None。"""
    source = load_manifest(path)["source"]
    video = Path(source["ref"])
    if source["type"] != "local" or video.parent.resolve() != UPLOADS_DIR.resolve() or not video.is_file():
        return None
    for other in JOBS_DIR.iterdir():
        if other == path or not _JOB_ID.fullmatch(other.name) or not (other / "manifest.json").is_file():
            continue
        try:
            if load_manifest(other)["source"]["ref"] == source["ref"]:
                return None
        except Exception:
            return None
    return video


def remove(job_id: str, move_upload: bool = False) -> Path:
    """删除作业：整个目录移到回收站（trash/），需要时可以拿回来。move_upload：拖进来的视频没别人用，也一起移过去。"""
    path = job_dir(job_id)
    upload = _own_upload(path) if move_upload else None
    target = _to_trash(path, path.name)
    if upload is not None:
        (target / "upload").mkdir()
        try:
            upload.rename(target / "upload" / upload.name)
        except OSError:  # 视频正开着：留在 uploads/，作业照样删
            (target / "upload").rmdir()
    return target


def _to_trash(path: Path, name: str) -> Path:
    """移进回收站，重名的加 -1、-2……"""
    TRASH_DIR.mkdir(parents=True, exist_ok=True)
    target = TRASH_DIR / name
    suffix = 1
    while target.exists():
        target = TRASH_DIR / f"{name}-{suffix}"
        suffix += 1
    # 整个改名，不用 shutil.move：里面有文件正开着时它会改成复制再删，删到一半停下。
    try:
        path.rename(target)
    except PermissionError as exc:
        raise PermissionError("有文件正被别的程序打开（比如 PDF 阅读器），请关掉再试。") from exc
    return target


def cache_dir(path: Path, manifest: dict[str, Any]) -> Path | None:
    """作业下载下来的视频（download/）：只在抓帧时用，转完（小节图存好了）就用不着了，重新识别、导出都不读它。
    本地视频不复制进作业，没有这个文件夹；没转完的留着。"""
    folder = path / "download"
    if manifest["source"]["type"] == "local" or manifest.get("status") not in _DONE or folder.is_symlink() or not folder.is_dir():
        return None
    return folder


def clear_cache(busy: set[str] | frozenset[str] = frozenset()) -> int:
    """把转完的作业里下载的视频移进回收站（trash/<作业号>-download），返回移了多少字节；清空回收站才真腾出空间。
    busy 里的作业（有任务在做）跳过。"""
    moved = 0
    if not JOBS_DIR.is_dir():
        return 0
    for path in JOBS_DIR.iterdir():
        if not _JOB_ID.fullmatch(path.name) or path.name in busy or not (path / "manifest.json").is_file():
            continue
        try:
            folder = cache_dir(path, load_manifest(path))
        except Exception:
            continue
        if folder is not None:
            size = _size(folder)
            _to_trash(folder, f"{path.name}-download")
            moved += size
    return moved


def _size(folder: Path | None) -> int:
    return sum(file.stat().st_size for file in folder.rglob("*") if file.is_file()) if folder is not None else 0


def empty_trash() -> int:
    """真删回收站里的东西，返回腾出了多少字节。"""
    if not TRASH_DIR.is_dir():
        return 0
    freed = 0
    for item in TRASH_DIR.iterdir():
        if item.is_dir():
            freed += _size(item)
            shutil.rmtree(item)
        else:
            freed += item.stat().st_size
            item.unlink()
    return freed


def _created(name: str) -> str:
    try:
        return datetime.strptime(name[:15], "%Y%m%d-%H%M%S").strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return ""

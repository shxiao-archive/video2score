"""Job history: listing, details (with recognition summary), renaming, artifacts,
flagged measures, opening folders, deletion (move to trash), clearing video download caches,
and emptying trash."""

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

# Job directory name: YYYYMMDD-HHMMSS-4 hex chars. Directories under jobs/ starting with _ (test sets, trash, etc.) are not jobs.
_JOB_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{4}")

# Manifest artifacts in UI display order: (label, download filename suffix).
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
    """All jobs, newest first. Jobs running in this process are excluded (shown under "In Progress");
    other running jobs were interrupted mid-run and are listed so they can be deleted.

    shortcut: Only checks the current process PID, so jobs running from the CLI also appear as "unfinished";
    if concurrent CLI + web UI usage is needed later, check whether the PID is still alive instead.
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
        except Exception:  # A corrupted manifest must not break listing other jobs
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
        "reread": reread_problem(path, manifest),  # None if re-recognition is available; otherwise the reason it is not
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
    """Reason re-recognition cannot run, or None if it can. Re-recognition reads saved measure images (or score.pdf for vector scores) without reprocessing the video."""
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
    """Recognition summary for job details: [(label, value)] read from score.musicxml; legacy or bitmap-only jobs fall back to manifest fields."""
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
    # Key and time signatures on the second staff (TAB, number="2") are duplicates.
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
    """Rename title and artist: store in manifest (preferred by score_info) and update the score.musicxml header so future GP and engraved PDF exports follow.
    An empty title resets to the title inferred from video metadata."""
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
    save_manifest(path, manifest, strict=manifest.get("status") != "running")  # Allow renaming unfinished jobs as well
    return summary(path, manifest)


def _retitle(xml: Path, title: str, artist: str) -> None:
    """Update only work-title and composer in MusicXML, leaving everything else intact (including GP processing instructions, XML declaration, and DOCTYPE)."""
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
    """Stable review checkbox key: based on the measure image path (or song-level position) plus the set of issue codes,
    rather than mutable measure numbers; if a new issue category appears, it automatically resets to unchecked.
    Song-level alerts without timestamps include the text so multiple alerts of the same type (e.g., missing bar 3 vs. bar 9) stay distinct."""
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
    """Save a manual tempo override (used when the original score has no printed tempo and it was estimated); preserved across re-recognition."""
    if not isinstance(tempo, int) or isinstance(tempo, bool) or not 20 <= tempo <= 320:
        raise ValueError("速度请填 20 到 320 之间的整数。")
    path = job_dir(job_id)
    manifest = load_manifest(path)
    manifest["tempo_override"] = tempo
    save_manifest(path, manifest)
    return tempo


def _attach_neighbors(path: Path, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach adjacent previous/next measure image paths and numbers to measure-level alerts so missing or shifted bars are easy to spot in the UI."""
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
    """Flagged measures from tab_issues.json (with measure images and structured fields); fills in missing fields or falls back to tab_issues.txt for legacy jobs."""
    try:
        found = json.loads((path / "tab_issues.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):  # Missing in legacy jobs; fall back to txt if corrupted so the job still appears in the list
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
    """Resolve a file inside the job directory without allowing path traversal outside it."""
    root = job_dir(job_id).resolve()
    path = (root / relative).resolve()
    if root not in path.parents or not path.is_file():
        raise FileNotFoundError(relative)
    return path


def download_name(job_id: str, key: str) -> str:
    """Build the download filename: score title plus suffix (stripping invalid filename characters)."""
    from video2score.run import score_info

    title = score_info(load_manifest(job_dir(job_id)))[0]
    title = re.sub(r'[\\/:*?"<>|\r\n]+', " ", title).strip()[:80] or job_id
    return title + FILES.get(key, ("", ""))[1]


def open_folder(job_id: str) -> None:
    path = job_dir(job_id)
    if sys.platform == "win32":
        os.startfile(path)  # noqa: S606 -- open in File Explorer
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def _own_upload(path: Path) -> Path | None:
    """Return the uploaded video used exclusively by this job, or None if another job also references it (or cannot be inspected)."""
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
    """Delete a job by moving its directory to trash/ so it can be recovered if needed. If move_upload is True, also move an unshared uploaded video."""
    path = job_dir(job_id)
    upload = _own_upload(path) if move_upload else None
    target = _to_trash(path, path.name)
    if upload is not None:
        (target / "upload").mkdir()
        try:
            upload.rename(target / "upload" / upload.name)
        except OSError:  # Video is currently open: leave it in uploads/ and still delete the job
            (target / "upload").rmdir()
    return target


def _to_trash(path: Path, name: str) -> Path:
    """Move path into trash/, appending -1, -2, ... on name collisions."""
    TRASH_DIR.mkdir(parents=True, exist_ok=True)
    target = TRASH_DIR / name
    suffix = 1
    while target.exists():
        target = TRASH_DIR / f"{name}-{suffix}"
        suffix += 1
    # Rename atomically instead of shutil.move: if a file inside is open, shutil.move copies then fails halfway through deleting.
    try:
        path.rename(target)
    except PermissionError as exc:
        raise PermissionError("有文件正被别的程序打开（比如 PDF 阅读器），请关掉再试。") from exc
    return target


def cache_dir(path: Path, manifest: dict[str, Any]) -> Path | None:
    """Downloaded video directory (download/): only needed during frame capture; unused once measure images are saved (re-recognition and export do not read it).
    Local videos are not copied into the job and have no download/ folder; unfinished jobs keep theirs."""
    folder = path / "download"
    if manifest["source"]["type"] == "local" or manifest.get("status") not in _DONE or folder.is_symlink() or not folder.is_dir():
        return None
    return folder


def clear_cache(busy: set[str] | frozenset[str] = frozenset()) -> int:
    """Move downloaded video caches of completed jobs to trash/<job_id>-download and return total bytes moved; space is reclaimed when trash is emptied.
    Jobs in busy (currently active) are skipped."""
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
    """Permanently delete everything in trash/ and return the number of bytes freed."""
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

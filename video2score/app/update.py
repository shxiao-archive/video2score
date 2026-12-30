"""Auto-update (packaged builds only): checks the latest GitHub release on startup (or when
"Check for Updates" is clicked); clicking "Update" downloads the platform archive (resumable if
interrupted), verifies sha256, extracts it to data/update/, and spawns the new binary
(`--apply-update <app_dir> <old_pid>`) to wait for the old process to exit, swap files, and relaunch.

- Replaces only files present in the new archive (exe + _internal, .app, README/license), leaving data/ and other files untouched.
- Renames old files to .old before copying new ones and removes .old afterward; rolls back and relaunches the old version on error.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable

from video2score import __version__, paths

log = logging.getLogger("video2score")

REPO = "shxiao-archive/video2score"
STAGE = paths.DATA_DIR / "update"
_CHUNK = 1 << 20


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.lstrip("v").split("."))


def asset_name(version: str) -> str:
    """Matches the archive filename produced by packaging/build.py: video2score-<version>-<windows|macos>-<x64|arm64>.zip."""
    system = "windows" if sys.platform == "win32" else "macos"
    arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
    return f"video2score-{version}-{system}-{arch}.zip"


def latest() -> dict[str, Any] | None:
    """Return the latest GitHub release newer than the current version with a matching platform asset ({version, url, size, sha256, page}), or None."""
    request = urllib.request.Request(
        f"https://api.github.com/repos/{REPO}/releases/latest",
        headers={"Accept": "application/vnd.github+json", "User-Agent": f"video2score/{__version__}"},
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        release = json.loads(response.read().decode("utf-8"))
    version = str(release.get("tag_name") or "").lstrip("v")
    try:
        if _version(version) <= _version(__version__):
            return None
    except ValueError:
        return None
    asset = next((item for item in release.get("assets") or [] if item.get("name") == asset_name(version)), None)
    digest = str((asset or {}).get("digest") or "")
    if asset is None or not digest.startswith("sha256:"):
        return None
    return {"version": version, "url": asset["browser_download_url"], "size": int(asset.get("size") or 0), "sha256": digest[7:], "page": release.get("html_url") or ""}


def tidy(keep: str | None = None) -> None:
    """Remove files in data/update/; keep specifies a filename glob to preserve, such as "*.part" for resumable downloads."""
    if STAGE.is_dir():
        for item in STAGE.iterdir():
            if not (keep and item.is_file() and item.match(keep)):
                _remove(item)


def download(info: dict[str, Any], progress: Callable[[float], None]) -> Path:
    """Download (resuming from .part if interrupted), verify sha256, extract, and return the new app directory data/update/video2score/."""
    # Include sha256 prefix in filename so switching version or platform never resumes into a different archive.
    part = STAGE / f"{info['sha256'][:16]}.part"
    tidy(keep=part.name)
    STAGE.mkdir(parents=True, exist_ok=True)
    resumed = _fetch(info, part, progress)
    with part.open("rb") as handle:
        ok = hashlib.file_digest(handle, "sha256").hexdigest() == info["sha256"]
    if not ok:
        part.unlink()
        if resumed:  # Resumed chunk may be corrupted: redownload once from scratch (no .part remains, so no infinite recursion)
            return download(info, progress)
        raise ValueError("下载的新版本校验不对（可能没下完整），请重试。")
    archive = part.replace(STAGE / "package.zip")
    if sys.platform == "darwin":
        # ditto preserves symlinks and executable permissions inside .app (zipfile drops them).
        subprocess.run(["ditto", "-x", "-k", str(archive), str(STAGE)], check=True)
    else:
        with zipfile.ZipFile(archive) as handle:
            handle.extractall(STAGE)
    archive.unlink()
    root = STAGE / "video2score"
    if not _executable(root).is_file():
        raise ValueError("新版本的包里没找到程序。")
    return root


def _fetch(info: dict[str, Any], part: Path, progress: Callable[[float], None]) -> bool:
    """Download the archive to part, sending a Range header if a partial file exists. Returns whether the download resumed."""
    size = int(info.get("size") or 0)
    start = part.stat().st_size if part.is_file() else 0
    if start and (not size or start > size):
        part.unlink()
        start = 0
    if start and start == size:
        return True
    headers = {"User-Agent": f"video2score/{__version__}"}
    if start:
        headers["Range"] = f"bytes={start}-"
    try:
        response = urllib.request.urlopen(urllib.request.Request(info["url"], headers=headers), timeout=30)
    except urllib.error.HTTPError as exc:
        if exc.code != 416 or not start:  # 416: server rejected the byte range; restart from scratch
            raise
        part.unlink()
        return _fetch(info, part, progress)
    with response:
        resumed = bool(start) and _resumes(response, start, size)
        total = size or int(response.headers.get("Content-Length") or 0)
        done = start if resumed else 0
        with part.open("ab" if resumed else "wb") as handle:
            while chunk := response.read(_CHUNK):
                handle.write(chunk)
                done += len(chunk)
                if total:
                    progress(min(done / total, 1.0))
    return resumed


_CONTENT_RANGE = re.compile(r"bytes (\d+)-\d+/(\d+|\*)")


def _resumes(response: Any, start: int, size: int) -> bool:
    """Only resume when the server actually returns 206 starting at start with matching total size; otherwise overwrite from byte 0."""
    match = _CONTENT_RANGE.fullmatch(str(response.headers.get("Content-Range") or "").strip())
    return response.status == 206 and match is not None and int(match[1]) == start and match[2] == str(size)


def _executable(root: Path) -> Path:
    if sys.platform == "darwin":
        return root / "video2score.app" / "Contents" / "MacOS" / "video2score"
    return root / "video2score.exe"


def hand_over(root: Path) -> None:
    """Hand off to the new binary so it waits for this process to exit, swaps files, and relaunches. Caller exits immediately after."""
    command = [str(_executable(root)), "--apply-update", str(paths.APP_ROOT), str(os.getpid())]
    if sys.platform == "win32":
        subprocess.Popen(command, creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP, close_fds=True)
    else:
        subprocess.Popen(command, start_new_session=True, close_fds=True)


def apply(target: Path, pid: int, source: Path | None = None) -> None:
    """(Run inside the new binary) Wait for the old process to exit, swap files from source into target, and relaunch target."""
    source = source or paths.APP_ROOT
    _wait_exit(pid)
    moved: list[tuple[Path, Path]] = []
    try:
        for item in sorted(source.iterdir()):
            if item.name == "data":
                continue
            dest = target / item.name
            if dest.exists() or dest.is_symlink():
                old = dest.with_name(dest.name + ".old")
                _remove(old)
                _retry(lambda: dest.rename(old))
                moved.append((old, dest))
            if item.is_dir():
                shutil.copytree(item, dest, symlinks=True)
            else:
                shutil.copy2(item, dest)
    except Exception:
        log.exception("更新失败，换回旧版本")
        for old, dest in reversed(moved):
            _retry(lambda dest=dest: _remove(dest))
            _retry(lambda old=old, dest=dest: old.rename(dest))
        raise
    else:
        log.info("已更新到 %s", __version__)
        # New files are already in place: if an .old file is locked (e.g. by antivirus), leave it for the next update rather than rolling back into a half-deleted old install.
        for old, _dest in moved:
            try:
                _remove(old)
            except OSError as exc:
                log.warning("旧文件没删掉：%s", exc)
    finally:
        _launch(target)


def _wait_exit(pid: int, timeout: float = 60) -> None:
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if handle:
            kernel.WaitForSingleObject(handle, int(timeout * 1000))
            kernel.CloseHandle(handle)
        time.sleep(1)  # Antivirus or OS may briefly hold locks on files of the exited process
        return
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            os.kill(pid, 0)
        except OSError:
            return
        time.sleep(0.5)


def _retry(action: Callable[[], Any], tries: int = 30) -> None:
    for attempt in range(tries):
        try:
            action()
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(1)


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists() or path.is_symlink():
        path.unlink(missing_ok=True)


def _launch(target: Path) -> None:
    if sys.platform == "darwin":
        subprocess.Popen(["open", str(target / "video2score.app")])
    elif sys.platform == "win32":
        subprocess.Popen([str(target / "video2score.exe")], creationflags=subprocess.CREATE_NEW_CONSOLE, close_fds=True)

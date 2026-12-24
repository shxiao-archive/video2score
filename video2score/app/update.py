"""自动更新（只对打包好的程序）：启动时（或点"检查更新"时）查 GitHub 上的最新发布，界面上点"更新"后下载本平台的包
（断了下次接着下）、核对 sha256、
解压到 data/update/，再用新包里的程序（`--apply-update <程序目录> <旧进程 id>`）等旧进程退出、换掉程序文件、重新打开。

- 只换新包里有的那些文件（exe + _internal、.app、说明和许可证），data/ 和别的东西不动。
- 换的时候先把旧文件改名成 .old，新文件放好再删；中途出错就改回去，照样重新打开旧版本。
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
    """和 packaging/build.py 打出来的包同名：video2score-<版本>-<windows|macos>-<x64|arm64>.zip。"""
    system = "windows" if sys.platform == "win32" else "macos"
    arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
    return f"video2score-{version}-{system}-{arch}.zip"


def latest() -> dict[str, Any] | None:
    """GitHub 上比当前新、且有本平台包的发布：{version, url, size, sha256, page}；没有就 None。"""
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
    """清掉 data/update/ 里的东西；keep 是要留下的文件名（glob），如续传用的 "*.part"。"""
    if STAGE.is_dir():
        for item in STAGE.iterdir():
            if not (keep and item.is_file() and item.match(keep)):
                _remove(item)


def download(info: dict[str, Any], progress: Callable[[float], None]) -> Path:
    """下载（断了下次从 .part 接着下）、核对 sha256、解压，返回新包里的程序目录 data/update/video2score/。"""
    # 文件名带 sha256：换了版本或平台的包，不会续到别的包上。
    part = STAGE / f"{info['sha256'][:16]}.part"
    tidy(keep=part.name)
    STAGE.mkdir(parents=True, exist_ok=True)
    resumed = _fetch(info, part, progress)
    with part.open("rb") as handle:
        ok = hashlib.file_digest(handle, "sha256").hexdigest() == info["sha256"]
    if not ok:
        part.unlink()
        if resumed:  # 接上的那截可能是坏的：整包重下一次（这次没有 .part，不会再进这里）
            return download(info, progress)
        raise ValueError("下载的新版本校验不对（可能没下完整），请重试。")
    archive = part.replace(STAGE / "package.zip")
    if sys.platform == "darwin":
        # ditto 保留 .app 里的符号链接和可执行权限（zipfile 会丢）。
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
    """把包下到 part；已有一截就带 Range 接着下。返回是不是接着上次下的。"""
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
        if exc.code != 416 or not start:  # 416：服务器不认这一截，从头下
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
    """服务器真从 start 接着给、总长也对得上（206 + Content-Range）才续；否则它给的是整包，从头写。"""
    match = _CONTENT_RANGE.fullmatch(str(response.headers.get("Content-Range") or "").strip())
    return response.status == 206 and match is not None and int(match[1]) == start and match[2] == str(size)


def _executable(root: Path) -> Path:
    if sys.platform == "darwin":
        return root / "video2score.app" / "Contents" / "MacOS" / "video2score"
    return root / "video2score.exe"


def hand_over(root: Path) -> None:
    """让新包里的程序接手：等这个进程退出后换文件、重新打开。调用方随后退出。"""
    command = [str(_executable(root)), "--apply-update", str(paths.APP_ROOT), str(os.getpid())]
    if sys.platform == "win32":
        subprocess.Popen(command, creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP, close_fds=True)
    else:
        subprocess.Popen(command, start_new_session=True, close_fds=True)


def apply(target: Path, pid: int, source: Path | None = None) -> None:
    """（在新包里的程序里跑）等旧进程退出，把 source（新包目录）里的东西换进 target，最后打开 target 里的程序。"""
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
        # 新文件都已换好：旧文件删不掉（被杀毒软件占着）只留着，下次更新再删。这时回滚会换回已经删了一半的旧版本。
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
        time.sleep(1)  # 杀毒软件等可能还占着刚退出的文件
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

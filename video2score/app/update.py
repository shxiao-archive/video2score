"""自动更新（只对打包好的程序）：启动时查 GitHub 上的最新发布，界面上点"更新"后下载本平台的包、核对 sha256、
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
import shutil
import subprocess
import sys
import time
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


def download(info: dict[str, Any], progress: Callable[[float], None]) -> Path:
    """下载、核对 sha256、解压，返回新包里的程序目录 data/update/video2score/。"""
    shutil.rmtree(STAGE, ignore_errors=True)
    STAGE.mkdir(parents=True)
    archive = STAGE / "package.zip"
    digest = hashlib.sha256()
    request = urllib.request.Request(info["url"], headers={"User-Agent": f"video2score/{__version__}"})
    with urllib.request.urlopen(request, timeout=30) as response, archive.open("wb") as handle:
        total = int(response.headers.get("Content-Length") or info.get("size") or 0)
        done = 0
        while chunk := response.read(_CHUNK):
            handle.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            if total:
                progress(done / total)
    if digest.hexdigest() != info["sha256"]:
        raise ValueError("下载的新版本校验不对（可能没下完整），请重试。")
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
        for old, _dest in moved:
            _remove(old)
        log.info("已更新到 %s", __version__)
    except Exception:
        log.exception("更新失败，换回旧版本")
        for old, dest in reversed(moved):
            _remove(dest)
            old.rename(dest)
        raise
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

"""Resolve user-provided video sources into a local video file: local path, Bilibili URL/BV ID, or YouTube/other sites via yt-dlp."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from video2score.fetch import _BVID_RE, download_bilibili, percent_steps


def classify_source(source: str) -> tuple[str, str]:
    """Return `(kind, ref)` where `kind` is one of `'local'`, `'bilibili'`, or `'url'`."""
    text = source.strip().strip('"')
    if not text:
        raise ValueError("缺少视频来源。")
    path = Path(text)
    if path.exists():
        if not path.is_file():
            raise ValueError(f"不是文件：{path}")
        return "local", str(path.resolve())
    lowered = text.lower()
    # Non-standard Bilibili pages (bangumi, live streams) lack a BV ID and cannot use fetch.py; delegate to yt-dlp.
    if _BVID_RE.fullmatch(text) or "b23.tv" in lowered or ("bilibili.com" in lowered and _BVID_RE.search(text)):
        return "bilibili", text
    if lowered.startswith(("http://", "https://")):
        return "url", text
    raise FileNotFoundError(f"找不到视频文件，也不是链接：{text}")


def fetch_video(source: str, kind: str, download_dir: Path, progress: Callable[[str], None] | None = None) -> Path:
    """Use local files directly; download Bilibili via fetch.py; delegate YouTube and other sites to yt-dlp (emitting percentage download progress)."""
    if kind == "local":
        return Path(source.strip().strip('"')).resolve()
    if kind == "bilibili":
        return download_bilibili(_expand_short_link(source.strip()), download_dir / "video.mp4", progress)
    return _download_with_ytdlp(source.strip(), download_dir, progress)


def ytdlp_options() -> dict[str, Any]:
    """Shared yt-dlp options: suppress console progress; configure Node as JS runtime for YouTube signature deciphering (bundled first, then PATH).
    Proxies follow system settings (HTTP(S)_PROXY env vars or Windows/macOS system proxy)."""
    from video2score.paths import node

    options: dict[str, Any] = {
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        # YouTube often returns 403 mid-stream on large single-request downloads: fetch in 10 MB chunks with retries.
        "http_chunk_size": 10 * 1024 * 1024,
        "retries": 10,
        "fragment_retries": 10,
    }
    runner = node()
    if runner is not None:
        options["js_runtimes"] = {"node": {"path": runner}}
    return options


def _expand_short_link(source: str) -> str:
    """Resolve b23.tv short links via redirect since they do not contain a BV ID."""
    if _BVID_RE.search(source) or "b23.tv" not in source.lower():
        return source
    from curl_cffi import requests

    response = requests.Session(impersonate="chrome124", retry=2).get(source, allow_redirects=True, timeout=20)
    return str(response.url)


def _download_with_ytdlp(url: str, download_dir: Path, progress: Callable[[str], None] | None = None) -> Path:
    """Download video track only, preferring H.264 because OpenCV fails on AV1 and some VP9 streams."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError("缺少 yt-dlp。请执行 pip install -r requirements.txt。") from exc
    download_dir.mkdir(parents=True, exist_ok=True)
    options = {
        **ytdlp_options(),
        "format": (
            "bestvideo[vcodec^=avc1][height<=1080]/"
            "bestvideo[height<=1080]/best[height<=1080]/best"
        ),
        "outtmpl": str(download_dir / "video.%(ext)s"),
    }
    if progress is not None:
        report = percent_steps(progress)

        def hook(status: dict[str, Any]) -> None:
            total = status.get("total_bytes") or status.get("total_bytes_estimate")
            if status.get("status") == "downloading" and total:
                report(status.get("downloaded_bytes") or 0, total)

        options["progress_hooks"] = [hook]
    with yt_dlp.YoutubeDL(options) as downloader:
        info = downloader.extract_info(url, download=True)
        path = Path(downloader.prepare_filename(info))
    if not path.is_file():
        found = sorted(download_dir.glob("video.*"))
        if not found:
            raise RuntimeError(f"yt-dlp 没有下载到视频：{url}")
        path = found[0]
    return path

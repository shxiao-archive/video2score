"""Video metadata (title, author, link) and derived song title/artist: song and artist go into score headers,
while video author and link are printed in every page footer as source credit.

- Bilibili: view API provides title and uploader (uses the same WBI-signed endpoint as the web client because
  unsigned requests get HTTP 412 when logged out); Bilibili's audio recognition (`bgm_info` in player API) supplies song and artist.
- Other sites: yt-dlp provides title/uploader plus `track` and `artist` on music videos.
- When BGM metadata is unavailable, falls back to parsing the video title via `song_from_title`.
"""

from __future__ import annotations

import hashlib
import re
import time
import unicodedata
import urllib.parse
from dataclasses import asdict, dataclass
from typing import Any

from video2score.fetch import _api_headers, bvid_from_source, part_from_source

_VIEW = "https://api.bilibili.com/x/web-interface/view?bvid={bvid}"
_WBI_VIEW = "https://api.bilibili.com/x/web-interface/wbi/view?{query}"
_NAV = "https://api.bilibili.com/x/web-interface/nav"
# WBI signing key permutation: reorder the two key strings from the nav API and take the first 32 chars (matching Bilibili web).
_MIXIN = (
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35, 27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13,
    37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4, 22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
)
_PLAYER = "https://api.bilibili.com/x/player/v2?bvid={bvid}&cid={cid}"
_BGM = "https://api.bilibili.com/x/copyright-music-publicity/bgm/detail?music_id={music_id}"
_TAGS = "https://api.bilibili.com/x/tag/archive/tags?bvid={bvid}"


@dataclass
class VideoInfo:
    link: str
    title: str = ""  # Video title
    author: str = ""  # Video creator (uploader / channel)
    song: str = ""  # Song title
    artist: str = ""  # Original artist (singer / band)

    def credit(self) -> str:
        """Footer credit line printed on each page containing the localized prefix, creator name, and video URL."""
        return "视频：" + "  ".join(item for item in (self.author, self.link) if item)

    def to_dict(self) -> dict[str, str]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VideoInfo:
        return cls(**{key: str(data.get(key) or "") for key in ("link", "title", "author", "song", "artist")})


def lookup(kind: str, ref: str) -> VideoInfo | None:
    """Look up video metadata by source type; returns None for local files."""
    if kind == "bilibili":
        from video2score.source import _expand_short_link

        return bilibili_info(_expand_short_link(ref))
    if kind == "url":
        return ytdlp_info(ref)
    return None


def bilibili_info(source: str) -> VideoInfo:
    from curl_cffi import requests

    bvid = bvid_from_source(source)
    session = requests.Session(impersonate="chrome124", retry=2)
    session.get("https://www.bilibili.com/", timeout=20)
    headers = _api_headers(bvid)
    try:
        view = _data(session.get(_WBI_VIEW.format(query=_wbi_sign(session, headers, {"bvid": bvid})), headers=headers, timeout=20), "视频信息")
    except Exception:
        view = _data(session.get(_VIEW.format(bvid=bvid), headers=headers, timeout=20), "视频信息")
    # Multi-part videos: the main title is often a collection name, while the part name is the song; look up BGM for this part's cid.
    part = part_from_source(source)
    pages = view.get("pages") or []
    page = pages[part - 1] if part <= len(pages) else {}
    info = VideoInfo(
        link=f"https://www.bilibili.com/video/{bvid}/" + (f"?p={part}" if part > 1 else ""),
        title=str((len(pages) > 1 and page.get("part")) or view.get("title") or ""),
        author=str((view.get("owner") or {}).get("name") or ""),
    )
    # Missing song/artist is non-fatal (parsed from title below) as long as creator and link are present.
    try:
        player = _data(session.get(_PLAYER.format(bvid=bvid, cid=page.get("cid") or view.get("cid")), headers=headers, timeout=20), "播放器信息")
        bgm = player.get("bgm_info") or {}
        if bgm.get("music_id"):
            detail = _data(session.get(_BGM.format(music_id=bgm["music_id"]), headers=headers, timeout=20), "背景音乐")
            info.song = str(detail.get("music_title") or "")
            info.artist = ", ".join(part.strip() for part in str(detail.get("origin_artist") or "").split(",") if part.strip())
    except Exception:
        pass
    if not info.song:
        try:
            tags = [str(item.get("tag_name") or "") for item in _list(session.get(_TAGS.format(bvid=bvid), headers=headers, timeout=20))]
        except Exception:
            tags = []
        info.song, info.artist = song_from_title(info.title, tags)
    return info


def _wbi_sign(session: Any, headers: dict[str, str], params: dict[str, Any]) -> str:
    """Append `wts` (timestamp) and `w_rid` (WBI signature) to query params and return the encoded query string."""
    images = (_body(session.get(_NAV, headers=headers, timeout=20), "nav", allow_error=True) or {}).get("wbi_img") or {}
    raw = "".join(str(images.get(name) or "").rsplit("/", 1)[-1].split(".")[0] for name in ("img_url", "sub_url"))
    if len(raw) < 64:
        raise RuntimeError("没拿到 WBI 密钥")
    mixin = "".join(raw[index] for index in _MIXIN)[:32]
    signed = dict(sorted({**params, "wts": int(time.time())}.items()))
    query = urllib.parse.urlencode(signed)
    return query + "&w_rid=" + hashlib.md5((query + mixin).encode("utf-8")).hexdigest()


def ytdlp_info(url: str) -> VideoInfo:
    import yt_dlp

    from video2score.source import ytdlp_options

    with yt_dlp.YoutubeDL(ytdlp_options()) as downloader:
        data = downloader.extract_info(url, download=False)
    info = VideoInfo(
        link=str(data.get("webpage_url") or url),
        title=str(data.get("title") or ""),
        author=str(data.get("uploader") or data.get("channel") or ""),
        song=str(data.get("track") or ""),
        artist=str(data.get("artist") or data.get("creator") or ""),
    )
    if not info.song:
        info.song, info.artist = song_from_title(info.title, [str(tag) for tag in data.get("tags") or []])
    return info


def song_from_title(title: str, tags: list[str], online: bool = True) -> tuple[str, str]:
    """Extract `(song, artist)` from a video title.

    After stripping bracketed section tags (`【...】`, `[...]`) and emoji: if `《...》` quotes are present,
    take the quoted text as the song title; if split on `" / "`, accept an adjacent `"song / artist"` pair only
    when confirmed by either video tags (band/singer names are often tagged) or MusicBrainz (when `online=True`).
    Otherwise use the cleaned title as the song name and leave artist blank (prefer blank over guessing wrong).
    """
    text = re.sub(r"【[^】]*】|\[[^\]]*\]", " ", title)
    # Strip emoji (e.g. hearts) that most score fonts cannot render.
    text = " ".join("".join(" " if unicodedata.category(char) in ("So", "Cs") or 0xFE00 <= ord(char) <= 0xFE0F else char for char in text).split())
    named = re.search(r"《([^》]+)》", text)
    if named:
        return named.group(1).strip(), ""
    parts = [part.strip() for part in re.split(r"\s+/\s+", text) if part.strip()]
    known = {_plain(tag) for tag in tags if tag.strip()}
    if len(parts) >= 2 and _plain(parts[1]) in known:
        return parts[0], parts[1]
    if online:
        for song, artist in list(zip(parts, parts[1:]))[:3]:
            if _musicbrainz_has(song, artist):
                return song, artist
    return text, ""


_MUSICBRAINZ = "https://musicbrainz.org/ws/2/recording?{query}"


def _musicbrainz_has(song: str, artist: str) -> bool:
    """Check whether MusicBrainz has a recording of `song` by `artist` (whitespace-insensitive, case-insensitive). Returns False on error or miss.

    MusicBrainz enforces a 1 req/s rate limit and requires a contactable User-Agent.
    """
    import json
    import urllib.request

    from video2score import __version__

    query = urllib.parse.urlencode({"query": f'recording:"{song}" AND artist:"{artist}"', "fmt": "json", "limit": 5})
    request = urllib.request.Request(
        _MUSICBRAINZ.format(query=query), headers={"User-Agent": f"video2score/{__version__} ( https://github.com/shxiao-archive/video2score )"}
    )
    time.sleep(1.0)
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            found = json.loads(response.read().decode("utf-8")).get("recordings") or []
    except Exception:
        return False
    return any(
        _plain(item.get("title") or "") == _plain(song)
        and any(_plain(credit.get("name") or "") == _plain(artist) for credit in item.get("artist-credit") or [])
        for item in found
        if int(item.get("score") or 0) >= 90
    )


def _plain(text: str) -> str:
    return "".join(text.split()).casefold()


def _data(response: Any, label: str) -> dict:
    data = _body(response, label)
    return data if isinstance(data, dict) else {}


def _list(response: Any) -> list:
    data = _body(response, "标签")
    return data if isinstance(data, list) else []


def _body(response: Any, label: str, allow_error: bool = False) -> Any:
    """Extract the API response `data`. With `allow_error=True`, returns `data` even on non-zero code (e.g., nav returns -101 when logged out but still includes WBI keys)."""
    if response.status_code != 200:
        raise RuntimeError(f"{label} HTTP {response.status_code}")
    body = response.json()
    if not allow_error and body.get("code") not in (0, None):
        raise RuntimeError(f"{label}：{body.get('message') or body.get('code')}")
    return body.get("data")

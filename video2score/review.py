"""On-demand review image generator: stitches one inspection image per flagged measure in `tab_issues.json`
(measure number, video timestamp, alert text, recognized notes, raw image, and cleaned image).

Not part of the default pipeline and does not invoke alphaTab or a browser; run via `video2score review --job <job>`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from video2score.images import read_gray, write_image
from video2score.ocr import _FONT_DIRS
from video2score.xmldiff import _read

# Candidate CJK-capable fonts, tried in order.
_CJK_FONTS = ("msyh.ttc", "simhei.ttf", "simsun.ttc", "NotoSansCJK-Regular.ttc", "NotoSansSC-Regular.otf", "wqy-microhei.ttc", "PingFang.ttc", "Hiragino Sans GB.ttc")
_WIDTH = 900
_FONT_SIZE = 18


def _font():
    from PIL import ImageFont

    for name in _CJK_FONTS:
        for folder in _FONT_DIRS:
            if not folder.is_dir():
                continue
            path = folder / name if (folder / name).is_file() else next(folder.rglob(name), None)
            if path is not None:
                try:
                    return ImageFont.truetype(str(path), _FONT_SIZE)
                except OSError:
                    continue
    # shortcut: falls back to Pillow's built-in font when no CJK font is found (Chinese renders as tofu); bundle a font if needed on such hosts.
    return ImageFont.load_default()


def _clock(seconds) -> str | None:
    if not isinstance(seconds, (int, float)):
        return None
    whole = int(seconds)
    return f"{whole // 60}:{whole % 60:02d}"


def notes_text(measure) -> str:
    """Format recognized TAB notes in a measure by onset: "string/fret", chords joined with '+', and rests with the localized rest label."""
    groups: list[tuple[tuple, list[str]]] = []
    for note in sorted(measure.staves.get("tab", []), key=lambda item: (item.onset, item.grace)):
        f = note.features
        text = "休" if f["rest"] else f"{f['string']}/{f['fret']}" + ("x" if f.get("notehead") == "x" else "")
        if groups and groups[-1][0] == (note.onset, note.grace):
            groups[-1][1].append(text)
        else:
            groups.append(((note.onset, note.grace), [text]))
    return " ".join("+".join(texts) for _key, texts in groups) or "（没有音）"


def _wrap(draw, text: str, font, width: int) -> list[str]:
    lines, line = [], ""
    for char in text:
        if draw.textlength(line + char, font=font) > width and line:
            lines.append(line)
            line = ""
        line += char
    return lines + [line]


def _header(lines: list[str], width: int, font) -> np.ndarray:
    from PIL import Image, ImageDraw

    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    wrapped = [part for text in lines for part in _wrap(probe, text, font, width - 20)]
    step = _FONT_SIZE + 6
    canvas = Image.new("L", (width, step * len(wrapped) + 16), 255)
    draw = ImageDraw.Draw(canvas)
    for index, text in enumerate(wrapped):
        draw.text((10, 8 + index * step), text, fill=0, font=font)
    return np.array(canvas)


def _pad(image: np.ndarray, width: int) -> np.ndarray:
    out = np.full((image.shape[0] + 10, width), 255, np.uint8)
    out[5 : 5 + image.shape[0], : min(width, image.shape[1])] = image[:, :width]
    return out


def write_review(job_dir: Path, out: Path | None = None) -> list[Path]:
    """Stitch a review image for each flagged measure with an image into `out` (default `<job>/review/`), returning written paths."""
    listed = json.loads((job_dir / "tab_issues.json").read_text(encoding="utf-8"))
    score = job_dir / "score.musicxml"
    measures = _read(score, False) if score.is_file() else {}
    if out is None:
        out = job_dir / "review"
        # Default folder holds only review images: clear stale PNGs so fixed measures do not linger; leave custom --out untouched.
        for old in out.glob("*.png"):
            old.unlink()
    font = _font()
    written = []
    for item in listed:
        if item.get("number") is None or not item.get("image"):
            continue
        images = [(label, read_gray(job_dir / item[key])) for key, label in (("raw", "原图"), ("image", "干净图")) if item.get(key)]
        # Upscale narrow measures by an integer factor (nearest-neighbor) so details stay crisp.
        images = [(label, np.kron(image, np.ones((k, k), np.uint8))) for label, image in images if image is not None for k in [min(4, max(1, _WIDTH // 3 // image.shape[1]))]]
        width = max([_WIDTH] + [image.shape[1] for _label, image in images])
        # shortcut: looks up MusicXML by the measure number from tab_issues; if detected numbers were non-contiguous and renumbered in MusicXML, falls back to "not found".
        measure = measures.get(str(item["number"]))
        lines = [f"第 {item['number']} 小节" + (f"  视频 {_clock(item.get('seconds'))}" if _clock(item.get("seconds")) else "")]
        lines += [f"· {text}" for text in item.get("issues") or []]
        lines.append("识别出的音（弦/品）：" + (notes_text(measure) if measure is not None else "MusicXML 里找不到这一小节"))
        parts = [_header(lines, width, font)]
        for label, image in images:
            parts += [_header([label], width, font), _pad(image, width)]
        path = out / f"{int(item['number']):04d}.png"
        if path in written:
            # Duplicate measure number (printed numbers jumped backward in video): append index to avoid overwriting.
            path = out / f"{int(item['number']):04d}-{len(written)}.png"
        out.mkdir(parents=True, exist_ok=True)
        write_image(path, np.vstack(parts))
        written.append(path)
    return written

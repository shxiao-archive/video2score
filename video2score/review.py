"""按需生成核对图：tab_issues.json 里每个要核对的小节拼一张图（小节号、视频时间、提醒、识别出的音、原图、干净图）。

不进默认转谱流程，也不调 alphaTab / 浏览器；`video2score review --job <作业>` 才跑。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from video2score.images import read_gray, write_image
from video2score.ocr import _FONT_DIRS
from video2score.xmldiff import _read

# 能显示中文的字体，按顺序找第一个有的。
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
    # shortcut: 找不到中文字体时用 Pillow 自带字体，中文会显示成方框；要在这种机器上用再带一份字体。
    return ImageFont.load_default()


def _clock(seconds) -> str | None:
    if not isinstance(seconds, (int, float)):
        return None
    whole = int(seconds)
    return f"{whole // 60}:{whole % 60:02d}"


def notes_text(measure) -> str:
    """一小节 TAB 行识别出的音，按拍点排：“弦/品”，同一拍的和弦用 + 连，休止写“休”。"""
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
    """给作业里每个有小节图的提醒拼一张核对图，写到 out（默认作业目录的 review/），返回写出的图。"""
    listed = json.loads((job_dir / "tab_issues.json").read_text(encoding="utf-8"))
    score = job_dir / "score.musicxml"
    measures = _read(score, False) if score.is_file() else {}
    if out is None:
        out = job_dir / "review"
        # 默认目录只放核对图：上次的先清掉，免得已经修好的小节还留着图。--out 指的目录不动。
        for old in out.glob("*.png"):
            old.unlink()
    font = _font()
    written = []
    for item in listed:
        if item.get("number") is None or not item.get("image"):
            continue
        images = [(label, read_gray(job_dir / item[key])) for key, label in (("raw", "原图"), ("image", "干净图")) if item.get(key)]
        # 窄小节放大到看得清（整数倍、最近邻，不糊）。
        images = [(label, np.kron(image, np.ones((k, k), np.uint8))) for label, image in images if image is not None for k in [min(4, max(1, _WIDTH // 3 // image.shape[1]))]]
        width = max([_WIDTH] + [image.shape[1] for _label, image in images])
        # shortcut: 按 tab_issues 里的小节号去 MusicXML 里找；读出的小节号不连续时 MusicXML 会改号，可能对不上，那时摘要写“找不到”。
        measure = measures.get(str(item["number"]))
        lines = [f"第 {item['number']} 小节" + (f"  视频 {_clock(item.get('seconds'))}" if _clock(item.get("seconds")) else "")]
        lines += [f"· {text}" for text in item.get("issues") or []]
        lines.append("识别出的音（弦/品）：" + (notes_text(measure) if measure is not None else "MusicXML 里找不到这一小节"))
        parts = [_header(lines, width, font)]
        for label, image in images:
            parts += [_header([label], width, font), _pad(image, width)]
        path = out / f"{int(item['number']):04d}.png"
        if path in written:
            # 小节号重了（视频印的号回跳）：后面的加序号，不覆盖前面的。
            path = out / f"{int(item['number']):04d}-{len(written)}.png"
        out.mkdir(parents=True, exist_ok=True)
        write_image(path, np.vstack(parts))
        written.append(path)
    return written

"""Re-engrave recognition results into a typeset PDF (standard staff + TAB, Guitar Pro layout).

Exports to a Guitar Pro file (`gpfile.py`), then invokes alphaTab (open-source Guitar Pro score
renderer run in Node via `video2score/alphatab/render.mjs`) to produce SVG chunks: one for the
title block and one per system. This module paginates them onto A4 pages (never splitting a system
across pages), adds a "page/total" footer and a left-aligned source credit (video creator and link
from the score copyright field), and prints to PDF via Puppeteer (`video2score/alphatab/print.mjs`)
driving headless Chrome (MuPDF cannot render SVGs with embedded fonts).

Packaged video2score bundles Node, alphaTab, Puppeteer, and a pinned chrome-headless-shell so PDFs
are identical across machines. When running from source, run `npm install` once in
`video2score/alphatab` (requires Node.js); fetch the matching chrome-headless-shell via
`python packaging/build.py --browser`, or fall back to local Chrome.
Intermediate files (including the browser profile directory) are created in a temporary folder next
to the output PDF and deleted afterward rather than using the system temp directory.
"""

from __future__ import annotations

import base64
import html
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from video2score.paths import ALPHATAB, BUNDLED_BROWSER, RESOURCES, node

RENDERER = ALPHATAB
FONT_WIDTHS = RESOURCES / "font_widths.json"
_FONT = RENDERER / "node_modules" / "@coderline" / "alphatab" / "dist" / "font" / "Bravura.woff2"
# alphaTab layout width (px) and bars per system; scaled to A4 (794 x 1123 px at 96 dpi) with 15 mm side margins.
RENDER_WIDTH = 900
BARS_PER_ROW = 4
_PAGE_WIDTH, _PAGE_HEIGHT = 794, 1123
_MARGIN_X, _MARGIN_TOP, _MARGIN_BOTTOM = 57, 40, 55
# When running from source without chrome-headless-shell, fall back to local Chrome (may be per-user install).
# Edge does not work: on Windows since v154, msedge.exe is a launcher shim that exits after spawning the real browser, breaking Puppeteer attachment.
_BROWSERS = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
)
_BROWSER_NAMES = ("chrome", "google-chrome", "chromium", "chromium-browser")


def find_browser() -> str | None:
    """Locate the browser for PDF printing: SCORE_BROWSER env var first, then bundled chrome-headless-shell, then local Chrome."""
    configured = os.environ.get("SCORE_BROWSER")
    if configured and Path(configured).is_file():
        return configured
    if BUNDLED_BROWSER.is_file():
        return str(BUNDLED_BROWSER)
    for path in _BROWSERS:
        path = os.path.expandvars(path)
        if Path(path).is_file():
            return path
    for name in _BROWSER_NAMES:
        found = shutil.which(name)
        if found:
            return found
    return None


# Fonts used by alphaTab engraving (score text, TAB digits) mapped to local font filenames.
_FONT_FILES = {
    "Arial": ("arial.ttf", "Arial.ttf", "LiberationSans-Regular.ttf", "DejaVuSans.ttf"),
    "Georgia": ("georgia.ttf", "Georgia.ttf", "DejaVuSerif.ttf"),
    "Times New Roman": ("times.ttf", "Times New Roman.ttf", "LiberationSerif-Regular.ttf", "DejaVuSerif.ttf"),
}


def font_widths() -> dict[str, dict]:
    """Measure character widths (0x20-0xFE) at 11 px for common fonts and pass them to alphaTab.

    alphaTab cannot measure text widths in Node and defaults to 8 px per glyph: narrow glyphs like
    parentheses or 'X' become overly wide, pushing slide lines far away from "(12)".
    Measure accurately at a large size using local font files and scale back down; omit missing fonts
    so alphaTab falls back to its default estimate.
    """
    from PIL import ImageFont

    folders = [
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
        Path("/usr/share/fonts"),
        Path("/Library/Fonts"),
        Path("/System/Library/Fonts/Supplemental"),
    ]
    size = 1100
    out: dict[str, dict] = {}
    for family, names in _FONT_FILES.items():
        font = None
        for name in names:
            for folder in folders:
                candidates = [folder / name] + (list(folder.rglob(name)) if folder.is_dir() and not (folder / name).is_file() else [])
                found = next((path for path in candidates if path.is_file()), None)
                if found is not None:
                    font = ImageFont.truetype(str(found), size)
                    break
            if font is not None:
                break
        if font is None:
            continue
        ascent, descent = font.getmetrics()
        out[family] = {
            "widths": [round(font.getlength(chr(code)) * 11 / size, 3) for code in range(0x20, 0xFF)],
            "height": round((ascent + descent) / size, 3),
        }
    return out


def frozen_font_widths() -> dict[str, dict]:
    """Load precomputed font widths (resources/font_widths.json, generated by `python -m video2score glyphs`); measure locally if absent."""
    if FONT_WIDTHS.is_file():
        return json.loads(FONT_WIDTHS.read_text(encoding="utf-8"))
    return font_widths()


def _scratch(folder: Path) -> tempfile.TemporaryDirectory:
    """Create a temporary directory inside folder (avoiding system temp), cleaned up on exit."""
    folder.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=folder, prefix="tmp-", ignore_cleanup_errors=True)


def _run_node(command: list[str], failure: str) -> None:
    """Run a Node script; append the tail of its output on failure so errors are actionable rather than just "exit code 1"."""
    result = subprocess.run(command, cwd=RENDERER, capture_output=True, timeout=300)
    if result.returncode != 0:
        output = (result.stdout + result.stderr).decode("utf-8", errors="replace").strip().splitlines()[-15:]
        raise RuntimeError(failure + ("\n" + "\n".join(output) if output else ""))


def render_chunks(gp_file: Path, width: int = RENDER_WIDTH, bars_per_row: int = BARS_PER_ROW) -> dict:
    """Invoke alphaTab to render chunks: {width, height, chunks: [{y, height, svg}]}, ordered top to bottom."""
    runner = node()
    if runner is None:
        raise RuntimeError("导出 PDF 要用 Node.js 跑 alphaTab：没找到 node，请先安装 Node.js。")
    if not _FONT.is_file():
        raise RuntimeError(f"还没装 alphaTab：先在 {RENDERER} 里运行一次 npm install。")
    gp_file = Path(gp_file).resolve()
    with _scratch(gp_file.parent) as folder:
        out = Path(folder) / "chunks.json"
        widths = Path(folder) / "fonts.json"
        widths.write_text(json.dumps(frozen_font_widths()), encoding="utf-8")
        _run_node([runner, str(RENDERER / "render.mjs"), str(gp_file), str(out), str(width), str(bars_per_row), str(widths)], "alphaTab 排版失败。")
        return json.loads(out.read_text(encoding="utf-8"))


def paginate(chunks: list[dict], scale: float) -> list[list[dict]]:
    """Paginate SVG chunks onto A4 pages sequentially without splitting a system; chunks taller than a page get their own page."""
    room = _PAGE_HEIGHT - _MARGIN_TOP - _MARGIN_BOTTOM
    pages: list[list[dict]] = [[]]
    used = 0.0
    for chunk in chunks:
        height = chunk["height"] * scale
        if pages[-1] and used + height > room:
            pages.append([])
            used = 0.0
        pages[-1].append(chunk)
        used += height
    return [page for page in pages if page]


def page_html(chunks: list[dict], width: int, credit: str = "") -> str:
    """Build an A4-paginated HTML document: scales score chunks to content width, with page/total on the right footer (matching GP export) and clickable source credit on the left."""
    scale = (_PAGE_WIDTH - 2 * _MARGIN_X) / width
    pages = paginate(chunks, scale)
    font = base64.b64encode(_FONT.read_bytes()).decode("ascii")
    body = []
    for number, page in enumerate(pages, start=1):
        blocks = "".join(_scaled_svg(chunk, width, scale) for chunk in page)
        source = f'<div class="source">{_linked(credit)}</div>' if credit else ""
        body.append(f'<section class="page"><div class="score">{blocks}</div>{source}<div class="footer">{number}/{len(pages)}</div></section>')
    return (
        '<!doctype html><html><head><meta charset="utf-8"><style>'
        f"@font-face {{ font-family: 'alphaTab'; src: url(data:font/woff2;base64,{font}) format('woff2'); }}"
        "@page { size: A4; margin: 0 } html, body { margin: 0; background: white }"
        f".page {{ position: relative; width: {_PAGE_WIDTH}px; height: {_PAGE_HEIGHT}px; overflow: hidden; page-break-after: always }}"
        ".page:last-child { page-break-after: auto }"
        f".score {{ position: absolute; left: {_MARGIN_X}px; top: {_MARGIN_TOP}px }}"
        ".score svg { display: block; overflow: visible }"
        ".at { font-family: 'alphaTab'; font-size: 34px; font-style: normal; font-weight: normal; line-height: 1 }"
        f".footer {{ position: absolute; right: {_MARGIN_X}px; bottom: 30px; font: 11px Georgia, 'Times New Roman', serif }}"
        f".source {{ position: absolute; left: {_MARGIN_X}px; right: {_MARGIN_X + 60}px; bottom: 30px; font: 9px Arial, 'Microsoft YaHei', sans-serif; color: #555;"
        " white-space: nowrap; overflow: hidden; text-overflow: ellipsis }"
        ".source a { color: inherit; text-decoration: none }"
        "</style></head><body>" + "".join(body) + _FIT_TEXT + "</body></html>"
    )


# alphaTab does not wrap titles: shrink any text element wider than the score viewBox before printing so long titles stay within page margins.
_FIT_TEXT = """<script>
for (const svg of document.querySelectorAll('.score svg')) {
  const width = svg.viewBox.baseVal.width;
  for (const text of svg.querySelectorAll('text')) {
    const box = text.getBBox();
    if (box.width > width) {
      text.style.fontSize = (parseFloat(getComputedStyle(text).fontSize) * width / box.width * 0.98) + 'px';
    }
  }
}
</script>"""


def _linked(text: str) -> str:
    """Escape text as HTML and turn embedded URLs into clickable anchor links."""
    parts = re.split(r"(https?://\S+)", text)
    return "".join(
        f'<a href="{html.escape(part)}">{html.escape(part)}</a>' if index % 2 else html.escape(part) for index, part in enumerate(parts)
    )


def _scaled_svg(chunk: dict, width: int, scale: float) -> str:
    """Add a viewBox to each alphaTab SVG chunk and scale it to content width (avoiding CSS transform, which gets clipped when printing)."""
    svg = chunk["svg"]
    height = float(chunk["height"])
    start = svg.index("<svg")
    end = svg.index(">", start)
    head = svg[start:end]
    for name in ("width", "height"):
        head = re.sub(rf'\s{name}="[^"]*"', "", head)
    head += f' viewBox="0 0 {width} {height:g}" width="{width * scale:.2f}" height="{height * scale:.2f}"'
    return svg[:start] + head + svg[end:]


def gp_to_pdf(gp_file: Path, pdf: Path, browser: str | None = None) -> Path:
    """Engrave a Guitar Pro file (.gp / .gpx / .gp5) and print it to PDF."""
    browser = browser or find_browser()
    if browser is None:
        raise RuntimeError(
            "导出 PDF 要用无界面 Chrome 打印：没找到浏览器。请运行 python packaging/build.py --browser 下载，"
            "或安装 Chrome，或用环境变量 SCORE_BROWSER 指定。"
        )
    runner = node()
    if runner is None:
        raise RuntimeError("导出 PDF 要用 Node.js：没找到 node，请先安装 Node.js。")
    if not (RENDERER / "node_modules" / "puppeteer-core").is_dir():
        raise RuntimeError(f"还没装 Puppeteer：先在 {RENDERER} 里运行一次 npm install。")
    rendered = render_chunks(gp_file)
    document = page_html(rendered["chunks"], int(rendered["width"]) or RENDER_WIDTH, str(rendered.get("copyright") or ""))
    pdf = pdf.resolve()
    with _scratch(pdf.parent) as folder:
        page = Path(folder) / "score.html"
        page.write_text(document, encoding="utf-8")
        # Print to a temporary file in the same directory first; replace the target PDF only on success.
        printed = Path(folder) / "score.pdf"
        _run_node([runner, str(RENDERER / "print.mjs"), str(page), str(printed), browser, str(Path(folder) / "profile")], "浏览器打印 PDF 失败。")
        if not printed.is_file():
            raise RuntimeError("浏览器打印 PDF 失败：没有生成文件。")
        os.replace(printed, pdf)
    return pdf


def musicxml_to_pdf(musicxml: Path, pdf: Path, browser: str | None = None) -> Path:
    """Convert MusicXML to .gp (identical to exported Guitar Pro files) and engrave it to PDF."""
    from video2score.gpfile import read_score, write_gp

    pdf = Path(pdf).resolve()
    with _scratch(pdf.parent) as folder:
        gp_file = Path(folder) / "score.gp"
        write_gp(gp_file, read_score(musicxml))
        return gp_to_pdf(gp_file, pdf, browser)

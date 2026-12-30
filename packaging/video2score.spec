# PyInstaller build spec (onedir). Invoked by packaging/build.py — do not run directly, as build.py prepares Node in build/node and the browser in build/chrome first.
#
# Bundle layout (resolved by paths.py):
#   _internal/ (on macOS: video2score.app/Contents/Frameworks and Resources)
#     resources/            glyphs.npz, font_widths.json, gp_template/
#     web/                  Web UI index.html, app.js, style.css
#     alphatab/             render.mjs, print.mjs, node_modules (alphaTab, Puppeteer)
#     node/node(.exe)       Bundled Node.js binary
#     chrome/               Pinned chrome-headless-shell for printing PDFs (on macOS, bypasses PyInstaller
#                           and is copied verbatim by build.py into video2score.app/Contents/Resources/chrome/)
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH).parent
PACKAGE = ROOT / "video2score"
NODE = ROOT / "build" / "node" / ("node.exe" if sys.platform == "win32" else "node")
CHROME = ROOT / "build" / "chrome"
ICONS = ROOT / "packaging" / "icons"

datas = [
    (str(PACKAGE / "resources"), "resources"),
    (str(PACKAGE / "gp_template"), "resources/gp_template"),
    (str(PACKAGE / "app" / "web"), "web"),
    (str(PACKAGE / "alphatab" / "render.mjs"), "alphatab"),
    (str(PACKAGE / "alphatab" / "print.mjs"), "alphatab"),
    (str(PACKAGE / "alphatab" / "package.json"), "alphatab"),
    (str(PACKAGE / "alphatab" / "node_modules"), "alphatab/node_modules"),
]
if sys.platform == "win32":
    # Bundle the entire directory verbatim: the executable requires the adjacent .pak, icudtl.dat, and shared libraries.
    # On macOS, PyInstaller rewrites dylib load paths (which breaks Google's signed libraries), so build.py copies it separately.
    datas.append((str(CHROME), "chrome"))
binaries = [(str(NODE), "node")]
hiddenimports = collect_submodules("video2score") + collect_submodules("yt_dlp")
# These packages lack built-in PyInstaller hooks: collect their data files and shared libraries explicitly.
for package in ("curl_cffi", "pymupdf", "certifi", "qrcode", "yt_dlp_ejs"):
    found = collect_all(package)
    datas += found[0]
    binaries += found[1]
    hiddenimports += found[2]

analysis = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "matplotlib", "IPython", "pytest", "onnxruntime", "scipy", "pandas", "PyInstaller"],
    noarchive=False,
)
pyz = PYZ(analysis.pure)
exe = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="video2score",
    icon=str(ICONS / ("video2score.ico" if sys.platform == "win32" else "video2score.icns")),
    # Keep a console window on Windows to show the URL and logs (closing it exits the app). macOS .app has no console; users quit from the web UI.
    console=sys.platform != "darwin",
    upx=False,
)
collected = COLLECT(exe, analysis.binaries, analysis.datas, name="video2score", upx=False)

if sys.platform == "darwin":
    from video2score import __version__

    app = BUNDLE(
        collected,
        name="video2score.app",
        icon=str(ICONS / "video2score.icns"),
        bundle_identifier="io.github.shxiao-archive.video2score",
        version=__version__,
        info_plist={
            "CFBundleDisplayName": "video2score",
            "CFBundleShortVersionString": __version__,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "11.0",
        },
    )

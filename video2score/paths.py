"""Filesystem layout for development and packaged builds.

- Running from source (dev): jobs live in `jobs/`, Bilibili cookie in repo root, and web UI uploads/trash/logs in `jobs/_uploads`, `jobs/_trash`, `jobs/_logs`.
- Packaged build: all user data lives under `video2score/data/` (`jobs`, `uploads`, `trash`, `config`, `logs`) without writing outside it;
  bundled assets (templates, alphaTab, web UI, Node, chrome-headless-shell) live inside the bundle. Deleting `video2score/` cleanly uninstalls everything.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

APP_NAME = "video2score"
FROZEN = bool(getattr(sys, "frozen", False))
PACKAGE = Path(__file__).resolve().parent


def _app_root() -> Path:
    if not FROZEN:
        return PACKAGE.parent
    executable = Path(sys.executable).resolve()
    # macOS: video2score/video2score.app/Contents/MacOS/video2score -> video2score/
    if executable.parent.name == "MacOS" and executable.parents[1].name == "Contents":
        return executable.parents[3]
    return executable.parent


APP_ROOT = _app_root()

if FROZEN:
    BUNDLE = Path(getattr(sys, "_MEIPASS", APP_ROOT))
    DATA_DIR = APP_ROOT / "data"
    JOBS_DIR = DATA_DIR / "jobs"
    UPLOADS_DIR = DATA_DIR / "uploads"
    TRASH_DIR = DATA_DIR / "trash"
    CONFIG_DIR = DATA_DIR / "config"
    LOGS_DIR = DATA_DIR / "logs"
    COOKIE_PATH = CONFIG_DIR / "bilibili_cookie.txt"
    RESOURCES = BUNDLE / "resources"
    GP_TEMPLATE = RESOURCES / "gp_template"
    ALPHATAB = BUNDLE / "alphatab"
    WEB = BUNDLE / "web"
    BUNDLED_NODE = BUNDLE / "node" / ("node.exe" if os.name == "nt" else "node")
    if sys.platform == "darwin":
        # On macOS, the browser is placed verbatim under video2score.app/Contents/Resources/chrome/ (see packaging/build.py).
        BUNDLED_BROWSER = Path(sys.executable).resolve().parents[1] / "Resources" / "chrome" / "chrome-headless-shell"
    else:
        BUNDLED_BROWSER = BUNDLE / "chrome" / "chrome-headless-shell.exe"
else:
    BUNDLE = PACKAGE
    DATA_DIR = APP_ROOT / "jobs"
    JOBS_DIR = DATA_DIR
    UPLOADS_DIR = DATA_DIR / "_uploads"
    TRASH_DIR = DATA_DIR / "_trash"
    CONFIG_DIR = APP_ROOT
    LOGS_DIR = DATA_DIR / "_logs"
    COOKIE_PATH = APP_ROOT / "bilibili_cookie.txt"
    RESOURCES = PACKAGE / "resources"
    GP_TEMPLATE = PACKAGE / "gp_template"
    ALPHATAB = PACKAGE / "alphatab"
    WEB = PACKAGE / "app" / "web"
    BUNDLED_NODE = PACKAGE / "alphatab" / "node" / ("node.exe" if os.name == "nt" else "node")
    # In development, `python packaging/build.py --browser` downloads the same pinned version here (gitignored).
    BUNDLED_BROWSER = PACKAGE / "alphatab" / "chrome" / ("chrome-headless-shell.exe" if os.name == "nt" else "chrome-headless-shell")


def node() -> str | None:
    """Locate Node for alphaTab: prefer the bundled binary, then fall back to PATH."""
    if BUNDLED_NODE.is_file():
        return str(BUNDLED_NODE)
    return shutil.which("node")


def translocated() -> bool:
    """Return True if macOS App Translocation moved an unsigned, quarantined .app into a random read-only mount where sibling data/ is unreachable."""
    return FROZEN and sys.platform == "darwin" and "/AppTranslocation/" in str(Path(sys.executable).resolve())

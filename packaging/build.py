"""Build portable video2score packages: python packaging/build.py -> dist/video2score-<version>-<windows|macos>-<x64|arm64>.zip

Run on the target platform (PyInstaller does not cross-compile); see .github/workflows/release.yml for CI. Requirements:
- Python with requirements.txt and requirements-build.txt installed;
- npm (to install alphaTab and Puppeteer; the bundled Node binary is downloaded separately).

Steps: download pinned Node and chrome-headless-shell binaries and verify SHA-256 -> npm ci for alphaTab and Puppeteer ->
PyInstaller build -> bundle README, license, and third-party notices -> run self-test (--selftest) -> package into zip.
Intermediate files live in build/, and final archives are written to dist/.

python packaging/build.py --browser downloads only chrome-headless-shell into video2score/alphatab/chrome/
(for exporting engraved PDFs during local development, using the same version as packaged builds).
"""

from __future__ import annotations

import hashlib
import io
import json
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from video2score import __version__  # noqa: E402

NODE_VERSION = "v24.21.0"  # Node LTS
# chrome-headless-shell (Google Chrome for Testing) used for printing PDFs. Google does not publish SHA-256 hashes,
# so these were computed locally after verifying the download server's MD5; recompute all three when bumping the version.
BROWSER_VERSION = "155.0.8059.39"
BROWSER_SHA256 = {
    "win64": "20798f7c51a22def0b3d02e526a8f52e7ee2c7eddcde9d81a4c23f618e8b5436",
    "mac-arm64": "b3e093c06001c41e68decbc8dd4a62f9efe4bf4e4dd247a686ea531863448d75",
    "mac-x64": "6338a784c691f42dd1ed6aeeef650171c7d72cf74bdb8450d0079864e72a8074",
}
BROWSER_LOCALES = {"en-US.pak", "zh-CN.pak", "zh-TW.pak", "ja.pak"}
BUILD = ROOT / "build"
DIST = ROOT / "dist"
APP = "video2score"


def main() -> int:
    system, arch = _platform()
    if "--browser" in sys.argv[1:]:
        target = _browser(system, arch, ROOT / "video2score" / "alphatab" / "chrome")
        print(f"Downloaded: {target}", flush=True)
        return 0
    print(f"Building {APP} {__version__} ({system}-{arch})", flush=True)
    for name in ("glyphs.npz", "font_widths.json"):
        if not (ROOT / "video2score" / "resources" / name).is_file():
            raise SystemExit(f"Missing video2score/resources/{name}: run `python -m video2score glyphs` on Windows first")
    _node(system, arch)
    _browser(system, arch, BUILD / "chrome")
    _alphatab()
    _pyinstaller()
    release = _assemble(system)
    _selftest(release, system)
    archive = _zip(release, f"{APP}-{__version__}-{system}-{arch}", system)
    print(f"Done: {archive}", flush=True)
    return 0


def _platform() -> tuple[str, str]:
    system = {"win32": "windows", "darwin": "macos"}.get(sys.platform)
    if system is None:
        raise SystemExit("Packaging is only supported on Windows or macOS.")
    machine = platform.machine().lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "x64"
    return system, arch


# ---------------------------------------------------------------- Node


def _node(system: str, arch: str) -> Path:
    """Download the official Node archive (verified against SHASUMS256.txt) and extract the node binary to build/node/."""
    target = BUILD / "node" / ("node.exe" if system == "windows" else "node")
    stamp = target.with_suffix(".version")
    if target.is_file() and stamp.is_file() and stamp.read_text().strip() == f"{NODE_VERSION}-{arch}":
        return target
    platform_name = "win" if system == "windows" else "darwin"
    name = f"node-{NODE_VERSION}-{platform_name}-{arch}" + (".zip" if system == "windows" else ".tar.gz")
    base = f"https://nodejs.org/dist/{NODE_VERSION}/"
    print(f"Downloading {name}", flush=True)
    sums = _download(base + "SHASUMS256.txt").decode("ascii")
    expected = next((line.split()[0] for line in sums.splitlines() if line.endswith("  " + name)), None)
    if expected is None:
        raise SystemExit(f"{name} not found in SHASUMS256.txt")
    data = _download(base + name)
    if hashlib.sha256(data).hexdigest() != expected:
        raise SystemExit(f"SHA-256 mismatch for {name}")
    folder = name.rsplit(".zip", 1)[0].rsplit(".tar.gz", 1)[0]
    target.parent.mkdir(parents=True, exist_ok=True)
    if system == "windows":
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            target.write_bytes(archive.read(f"{folder}/node.exe"))
            (target.parent / "LICENSE").write_bytes(archive.read(f"{folder}/LICENSE"))
    else:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            target.write_bytes(archive.extractfile(f"{folder}/bin/node").read())
            (target.parent / "LICENSE").write_bytes(archive.extractfile(f"{folder}/LICENSE").read())
        target.chmod(0o755)
    stamp.write_text(f"{NODE_VERSION}-{arch}\n")
    return target


def _browser(system: str, arch: str, folder: Path) -> Path:
    """Download the pinned chrome-headless-shell archive, verify SHA-256, and extract into folder (stripping the top-level directory)."""
    platform_name = "win64" if system == "windows" else f"mac-{arch}"
    executable = folder / ("chrome-headless-shell.exe" if system == "windows" else "chrome-headless-shell")
    stamp = folder / "VERSION.txt"
    # Include the retained locale list so older extractions (with all locales) are re-extracted.
    version = f"{BROWSER_VERSION}-{platform_name}-" + ",".join(sorted(BROWSER_LOCALES))
    if executable.is_file() and stamp.is_file() and stamp.read_text().strip() == version:
        return executable
    name = f"chrome-headless-shell-{platform_name}"
    url = f"https://storage.googleapis.com/chrome-for-testing-public/{BROWSER_VERSION}/{platform_name}/{name}.zip"
    print(f"Downloading {name} {BROWSER_VERSION}", flush=True)
    data = _download(url)
    if hashlib.sha256(data).hexdigest() != BROWSER_SHA256[platform_name]:
        raise SystemExit(f"SHA-256 mismatch for {name}.zip")
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for member in archive.infolist():
            relative = member.filename.split("/", 1)[1] if "/" in member.filename else ""
            if not relative or member.is_dir():
                continue
            # Keep only these UI locale packs: PDF printing does not use UI chrome, but CJK titles pick fallback fonts
            # based on system locale, and dropping zh/ja alters glyph selection.
            if relative.startswith("locales/") and Path(relative).name not in BROWSER_LOCALES:
                continue
            path = folder / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(member))
            # zipfile does not restore Unix permissions: preserve executable and shared-library modes on macOS.
            mode = member.external_attr >> 16
            if mode & 0o777:
                path.chmod(mode & 0o777)
    stamp.write_text(version + "\n")
    return executable


def _download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=300) as response:
        return response.read()


# ---------------------------------------------------------------- alphaTab & PyInstaller


def _alphatab() -> None:
    npm = shutil.which("npm")
    if npm is None:
        raise SystemExit("npm not found: required to install alphaTab and Puppeteer (included with Node.js).")
    print("npm ci (alphaTab, Puppeteer)", flush=True)
    subprocess.run([npm, "ci", "--no-audit", "--no-fund"], cwd=ROOT / "video2score" / "alphatab", check=True)


def _pyinstaller() -> None:
    print("PyInstaller", flush=True)
    subprocess.run(
        [
            sys.executable, "-m", "PyInstaller", str(ROOT / "packaging" / "video2score.spec"),
            "--noconfirm", "--clean", "--distpath", str(BUILD / "dist"), "--workpath", str(BUILD / "work"),
        ],
        cwd=ROOT,
        check=True,
    )


# ---------------------------------------------------------------- Assembly


def _assemble(system: str) -> Path:
    """Assemble build/release/video2score/: app (exe + _internal, or .app), README.md, LICENSE.txt, THIRD_PARTY_NOTICES.txt."""
    release = BUILD / "release" / APP
    if release.exists():
        shutil.rmtree(release)
    release.mkdir(parents=True)
    if system == "windows":
        shutil.copytree(BUILD / "dist" / APP, release, dirs_exist_ok=True)
    else:
        # Preserve symlinks inside the .app bundle.
        app = release / f"{APP}.app"
        shutil.copytree(BUILD / "dist" / f"{APP}.app", app, symlinks=True)
        # Copy the browser verbatim into Resources (bypassing PyInstaller so Google's signatures stay intact),
        # then ad-hoc re-sign the whole .app so macOS does not report a broken resource seal ("app is damaged").
        shutil.copytree(BUILD / "chrome", app / "Contents" / "Resources" / "chrome", symlinks=True)
        subprocess.run(["codesign", "--force", "--sign", "-", str(app)], check=True)
        subprocess.run(["codesign", "--verify", "--deep", "--strict", str(app)], check=True)
    shutil.copy2(ROOT / "packaging" / "README.md", release / "README.md")
    license_file = ROOT / "LICENSE.txt"
    if license_file.is_file():
        shutil.copy2(license_file, release / "LICENSE.txt")
    else:
        print("Warning: LICENSE.txt not found in repository root; omitting project license from package.", flush=True)
    (release / "THIRD_PARTY_NOTICES.txt").write_text(_notices(), encoding="utf-8")
    return release


def _notices() -> str:
    """Build THIRD_PARTY_NOTICES.txt covering bundled Python packages (with dependencies), Node.js, chrome-headless-shell, alphaTab, Puppeteer, and the Bravura font."""
    parts = [
        f"{APP} {__version__} includes the third-party software listed below, under their respective licenses.\n"
    ]
    seen: set[str] = set()
    queue = [line.split("==")[0].split(">=")[0].strip() for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]
    queue += ["certifi", "cffi"]
    while queue:
        name = queue.pop(0)
        key = name.lower().replace("_", "-")
        if key in seen:
            continue
        seen.add(key)
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        for requirement in dist.requires or []:
            if "extra ==" not in requirement:
                queue.append(requirement.split(";")[0].split("[")[0].split("<")[0].split(">")[0].split("=")[0].split("!")[0].split("~")[0].strip())
        meta = dist.metadata
        license_name = meta.get("License-Expression") or meta.get("License") or ""
        if len(license_name) > 80 or not license_name:
            license_name = next((value.split("::")[-1].strip() for value in meta.get_all("Classifier") or [] if value.startswith("License ::")), "See full license text below")
        texts = [
            file for file in dist.files or []
            if any(word in file.name.upper() for word in ("LICENSE", "LICENCE", "COPYING", "NOTICE", "AUTHORS")) and file.suffix.lower() in ("", ".txt", ".md", ".rst")
        ]
        body = "\n\n".join(_read(dist.locate_file(file)) for file in texts)
        parts.append(_section(f"{meta['Name']} {dist.version}", license_name, meta.get("Home-page") or "", body))
    node_license = BUILD / "node" / "LICENSE"
    parts.append(_section(f"Node.js {NODE_VERSION}", "MIT (and licenses of bundled components)", "https://nodejs.org/", _read(node_license)))
    parts.append(
        _section(
            f"chrome-headless-shell {BROWSER_VERSION} (Chromium, Chrome for Testing)",
            "BSD-3-Clause (and licenses of bundled components, see full text below)",
            "https://developer.chrome.com/blog/chrome-for-testing",
            _read(BUILD / "chrome" / "LICENSE.headless_shell"),
        )
    )
    # npm packages: alphaTab (MPL-2.0), Puppeteer (Apache-2.0), and their dependencies, collected from package.json and license files.
    modules = ROOT / "video2score" / "alphatab" / "node_modules"
    for manifest in sorted(modules.glob("*/package.json")) + sorted(modules.glob("@*/*/package.json")):
        info = json.loads(manifest.read_text(encoding="utf-8"))
        texts = [path for path in sorted(manifest.parent.iterdir()) if path.is_file() and path.name.upper().startswith(("LICENSE", "LICENCE", "NOTICE", "COPYING"))]
        homepage = info.get("homepage") or ""
        body = "\n\n".join(_read(path) for path in texts)
        parts.append(_section(f"{info['name']} {info.get('version', '')}", str(info.get("license") or "See full license text below"), homepage, body))
    parts.append(_section("Bravura music font (bundled with alphaTab)", "SIL Open Font License 1.1", "https://github.com/steinbergmedia/bravura", ""))
    return "\n".join(parts)


def _section(title: str, license_name: str, url: str, body: str) -> str:
    rule = "=" * 78
    return f"\n{rule}\n{title}\nLicense: {license_name}\n{url}\n{rule}\n\n{body.strip()}\n"


def _read(path: Path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


# ---------------------------------------------------------------- Self-test & Archiving


def _selftest(release: Path, system: str) -> None:
    executable = release / (f"{APP}.exe" if system == "windows" else f"{APP}.app/Contents/MacOS/{APP}")
    print("Self-test", flush=True)
    subprocess.run([str(executable), "--selftest"], check=True, timeout=600)
    # Do not include the data/ directory (logs) created next to the app during self-test.
    shutil.rmtree(release / "data", ignore_errors=True)


def _zip(release: Path, name: str, system: str) -> Path:
    DIST.mkdir(exist_ok=True)
    archive = DIST / f"{name}.zip"
    archive.unlink(missing_ok=True)
    if system == "macos":
        # ditto preserves symlinks and executable permissions inside .app (Python's zipfile drops them).
        subprocess.run(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", str(release), str(archive)], check=True)
    else:
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as handle:
            for path in sorted(release.rglob("*")):
                handle.write(path, Path(APP) / path.relative_to(release))
    return archive


if __name__ == "__main__":
    raise SystemExit(main())

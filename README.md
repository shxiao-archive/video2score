<p align="center"><img src="packaging/icons/video2score.png" width="96" alt="video2score Logo"></p>

<h1 align="center">video2score</h1>

<p align="center">Automatically transcribe scrolling bass and guitar tab videos into crisp PDF sheet music, Guitar Pro, and MusicXML files.</p>

<p align="center">
  <a href="LICENSE.txt"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://github.com/shxiao-archive/video2score/releases/latest"><img src="https://img.shields.io/github/v/release/shxiao-archive/video2score" alt="Latest Release"></a>
</p>

<p align="center"><strong>English</strong> | <a href="README.zh-CN.md">简体中文</a></p>

---

## Key Features

- **Denoised Stitched PDF**: Tracks measures across frames and applies per-pixel median voting to strip out playback cursors, highlight overlays, and animated backgrounds, producing clean, uniform A4 sheet music.
- **Notation & Technique Recognition**: Reads TAB frets, standard notation note durations, and performance techniques including hammer-ons/pull-offs, bends, slides, dead notes, and bass slap/pop.
- **Multi-Format Export**: Exports denoised screenshot PDFs, vector-engraved PDFs, MusicXML, and Guitar Pro (`.gp` / `.gpx` / `.gp5`) files.
- **Ready Out of the Box**: Ships as a portable desktop package with a lightweight local Web UI—no Python or Node.js setup required.

---

## Quick Start

### Option 1: Download the Portable Package (Recommended)

Download the archive for your platform from **[Releases](https://github.com/shxiao-archive/video2score/releases/latest)**, extract it, and run directly:

| Platform | Architecture | Filename |
|---|---|---|
| **Windows** | x64 | `video2score-<version>-windows-x64.zip` |
| **macOS** | Apple Silicon (M-series) | `video2score-<version>-macos-arm64.zip` |
| **macOS** | Intel x64 | `video2score-<version>-macos-x64.zip` |

**How to Use**:
1. **Launch the app**: Double-click `video2score.exe` on Windows or `video2score.app` on macOS. The Web UI will open automatically in your browser.
2. **Submit a job**: Paste a video URL (Bilibili URL / BV ID / YouTube URL), drop in a local video file, or drop in a vector PDF score exported from Guitar Pro or MuseScore (must include standard notation; TAB-only scores, screenshot PDFs, and scans are not yet supported). Choose your export formats and start transcription.
3. **Get your files**: Once finished, view and download the generated files in your score library. For low-confidence measures, open the review view to inspect them side by side with the raw frames.

---

### Option 2: Run from Source (Developers)

#### Prerequisites
- Python 3.13 (used for both development and packaging)
- Node.js 22.12 or later (required for engraved PDF export)
- Windows or macOS recommended

#### Installation & Launch
```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
# For engraved PDF export, also install alphaTab & Puppeteer and download chrome-headless-shell (one-time setup)
cd video2score/alphatab; npm install; cd ../..
python packaging/build.py --browser

# 3. Start the local Web UI
python -m video2score app

# Or run directly from the CLI
python -m video2score run --source "<video URL, local video, or PDF path>" --export pdf,gp
```

---

## FAQ

- **macOS says the developer cannot be verified?**  
  On first launch, right-click `video2score.app` in Finder, choose **Open**, and click **Open** again in the confirmation dialog.
- **YouTube downloads are slow or failing?**  
  Make sure your network can reach YouTube. If you use a proxy, enable system-wide proxy mode and try again.
- **Low video resolution on Bilibili affecting recognition accuracy?**  
  Use the Bilibili login button in the top-right corner of the Web UI and scan the QR code with the Bilibili mobile app. Signing in unlocks higher-resolution video streams for better recognition accuracy.
- **Where is transcription data stored?**  
  All generated data is stored under the `data/` directory (`jobs/`, `uploads/`, `trash/`, etc.) inside the application folder. Deleting the entire `video2score` folder removes everything cleanly.
- **Deleted scores still taking up disk space?**  
  Deleting a score moves it to the recycle bin first; use the **Empty Trash** action next to your score list to reclaim disk space. Recent versions automatically delete downloaded videos once transcription completes; for older jobs, use the **Clean Video Cache** action to move cached videos to the recycle bin (scores and measure images are preserved).
- **Can I re-recognize older scores with a newer version?**  
  Open the score's detail page and trigger **Re-recognize**. There is no need to re-download the video; previously exported formats will be re-exported while earlier files are renamed and preserved.
- **Will re-exporting overwrite files I edited in Guitar Pro?**  
  No. Existing files are kept in the job folder with a timestamped suffix (e.g., `score.20261101-120000.gp`).
- **How do I select a specific part of a multi-part Bilibili video?**  
  Paste a URL with `?p=N` to select part `N`; without it, part 1 is downloaded by default.

---

## Developer Documentation

For pipeline algorithms, module design, data contracts, and test benchmarks, see:
- **[Full Design Specification](docs/SPECIFICATION.md)**: Spatio-temporal tracking, OCR template matching, music-theory decision matrices, data contracts, and compliance details.
- **[Architecture Quick Reference](docs/ARCHITECTURE.md)**: Core pipeline, notation decision cheat sheet, key edge-case handling principles, file & artifact layout, and common commands.

---

## Copyright & Disclaimer

- Scores transcribed by this tool are intended strictly for personal study, research, and practice.
- Generated score footers include the original video author and source link by default. Please respect the rights of transcribers and copyright holders; commercial use or unauthorized redistribution is strictly prohibited.
- If the original creator or publisher offers an official score for purchase, please buy the official version to support their work.

---

## License

The source code of this project is released under the [MIT License](LICENSE.txt).

Standalone release packages bundle third-party components (for example, PyMuPDF under AGPL-3.0). See `THIRD_PARTY_NOTICES.txt` in the release archive for full license texts and attribution details.

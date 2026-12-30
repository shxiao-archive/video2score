# video2score

Convert scrolling notation videos (bass and guitar staff + TAB) from Bilibili, YouTube, and other video sites into:

- **Capture PDF**: clean sheet music stitched from video frames;
- **MusicXML & Guitar Pro files** (`.gp` / `.gpx` / `.gp5`), ready to import into Guitar Pro 8;
- **Engraved PDF**: typeset sheet music rendered from the recognized score.

No Python or Node.js installation required—just unzip and run.

## Launching

- **Windows**: Double-click `video2score.exe`. A console window opens showing the server address and logs, and the web UI opens automatically in your browser. Close the console window or click Quit in the web UI when done.
- **macOS**: Double-click `video2score.app` to open the web UI automatically in your browser. Click Quit in the web UI when done.
  - On first launch, macOS may warn that the developer cannot be verified: **Right-click → Open** in Finder, then click Open.
  - If a banner at the top says the app is running from a temporary read-only location, move the entire `video2score` folder somewhere else (such as Applications or Documents) and reopen it, or run the command shown in the banner in Terminal.

If your browser does not open automatically, copy the URL printed in the console window (`http://127.0.0.1:...`) into your browser.

## Usage

1. Paste a video URL (Bilibili URL, BV ID, YouTube URL, or another supported video URL), or drag and drop a local video file onto the page. When dropping a local video, you can optionally enter the original video URL to fill in the song title, artist, and footer credit.
2. Select the output formats you want and start the conversion. Progress is displayed in the active tasks section; a song typically takes one to several minutes.
3. Finished scores appear in the score list: click any file to download or open it, and use the review button to inspect measures with low-confidence recognition (with cropped screenshots) so you can double-check them against the video in Guitar Pro.
4. Use the Bilibili login button in the top-right corner to scan a QR code with the mobile app for higher-resolution downloads and better recognition accuracy.

For YouTube videos, ensure YouTube is reachable from your machine; if you use a proxy, enable your system proxy before converting.

## Where Files Are Stored

Everything stays inside the `video2score` folder—nothing is written elsewhere:

```text
video2score/
  data/jobs/      One folder per score
  data/uploads/   Local video files dropped into the UI
  data/trash/     Deleted scores and videos used only by them (recoverable until emptied)
  data/config/    Bilibili login credentials
  data/logs/      Runtime logs (helpful when reporting issues)
```

- **Free up space**: Clicking the Empty Trash button next to the score list permanently deletes everything in `data/trash/`.
- **Uninstall**: Delete the entire `video2score` folder.
- **Upgrade**: When a new version is available, a banner appears at the top of the page. Click Update & Restart to download, install, and relaunch automatically while keeping everything in `data/` (requires access to GitHub). You can also upgrade manually by unzipping the new release and copying your old `data/` folder into it.

## Copyright

Converted scores are for personal study and practice only. Every page footer prints the original video creator and URL. Please respect transcribers' work—do not resell converted scores or pass them off as original work.

Third-party software bundled with this application and their licenses are listed in `THIRD_PARTY_NOTICES.txt`.

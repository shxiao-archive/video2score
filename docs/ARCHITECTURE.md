**English** | [简体中文](ARCHITECTURE.zh-CN.md)

# Scrolling-Score Video Transcription Pipeline (Architecture Quick Reference)

> For full design details and specifications, see [SPECIFICATION.md](SPECIFICATION.md).

---

## 1. Core Pipeline

```text
Video source
  │  survey.survey         --> Sample frames to detect score layout (scrolling band / page view) and test-read to decide upscaling; full-width multi-system vertically scrolling sheets also count as page view
  ▼
Per frame (default: 1 frame every 0.33 s)
  │  frames.score_box      --> Locate the score region (full-page sheet or horizontal scrolling band)
  │  staff.find_systems    --> Find 4/5/6 evenly spaced staff lines, pair standard staff with TAB, locate barlines
  │  measures              --> Crop complete measures bounded by barlines on both sides; extract measure-number regions
  ▼
track.Tracker              --> Compute global inter-frame shift and match measures to existing slots
  │  ocr / numbers         --> Local-contrast binarization, projection segmentation, grayscale template matching for measure numbers
  │  order.arrange         --> Split false merges, sort by longest increasing subsequence, fill missing numbers, prune outliers
  │  clean.render_slot     --> Sub-frame alignment, color cursor removal, faint-stroke darkening (lift_faint), multi-frame median voting, staff-line redrawing
  ▼
layout / header            --> Normalize staff space, align system widths, output score.pdf
  │  tab / rhythm / marks  --> Read frets, stem/beam/tuplet durations, and performance techniques
  │  tabscore              --> Apply time-signature conservation fixes, assemble dual-staff score → score.musicxml
  ▼
gpfile / engrave           --> Export .gp / .gpx / .gp5 and engrave PDF via alphaTab
```

Measure scanning (`MeasureFinder.scan`) uses 2 worker threads to pre-process upcoming frames and collects results in original order: if a white-on-black polarity guess turns out wrong, that frame is recomputed immediately, producing byte-identical output to sequential processing. Cleaning (`run._clean_slots`) runs up to 4 worker threads in parallel and collects results in original order (`clean` uses sorting for the median instead of the non-thread-safe `warnings.catch_warnings`), remaining byte-identical to serial execution. Importing `measures` configures two process-wide settings: a 0.5 ms thread switch interval (down from the 5 ms default to avoid main-thread stalls) and single-threaded OpenCV (images are small, so OpenCV multithreading mostly spins and contends with the worker threads); these only affect speed, never output.

The `tab`, `rhythm`, and `tabscore` modules are split into submodules by responsibility (see SPECIFICATION 2.2), while the top-level modules continue re-exporting all names so imports like `from video2score.tab import ...` remain unchanged.

PDF input (see SPECIFICATION 2.4):

```text
PDF (vector score exported from notation software; must include standard staff) --> vectorpdf / reference (outline-drawn symbols are matched back to glyphs via outline): read text & lines directly --> score.musicxml --> export
```

---

## 2. Core Notation Decision Cheat Sheet

| Symbol | Decision Rule (in Staff-Space $S_p$ Units) | MusicXML Output |
|---|---|---|
| **Time Signature** | Two stacked bold digits at the start of a measure; denominator restricted to 2/4/8/16, bottom edge near the lowest staff line | `<time>` |
| **Key Signature** | Immediately following the clef: sharp = twin vertical strokes (spacing $<0.6 S_p$), flat = single vertical stroke with round belly; first accidental may be up to $2.5 S_p$ from the clef ($4 S_p$ over blank paper); initial key signature is preferentially read from the system prefix image (clef/key may precede an opening repeat barline); mid-piece key changes must agree with TAB—reverted if the prior key fits significantly better (`tabscore_tuning._check_key_changes`) | `<key>` |
| **Repeat Sign** | Thick-and-thin double vertical barline with symmetric dots in the spaces, required on both standard staff and TAB (`tab_marks.repeat_signs`); "Nx" above a closing repeat barline is read as the repeat count (`marks.read_repeat_times`), defaulting to 2 if omitted | `<barline><repeat>` |
| **Simile Mark** | A thick slash angled at 35°–65° and height $\ge 1.5 S_p$ at matching positions on both standard staff and TAB (`tidy.simile_mark`); centered = `%`, straddling a barline = `//` (half visible in each adjacent measure) | Copy notes from previous 1 (or 2) measure(s) |
| **Tuning** | Read the rightmost letter on each string from the system prefix image and match within $\pm 2$ semitones of standard tuning; standard tuning is determined by instrument (`run --instrument bass\|guitar` or Web UI option, stored in manifest) and string count. When letters cannot be read, `read_job` falls back to per-string voting from standard-staff noteheads and TAB frets (`tuning_from_heads`; when sharps are all written as accidentals, corrects the downward semitone bias by note name or by the accidentals seen—see SPEC 6.1). A printed `"Capo. fret N"` raises every open string by N semitones (`marks.read_capo`) | `<staff-tuning>` |
| **Tempo** | `"♩ = number"` above measure 1 (within $6.5 S_p$ above the staff; skips `c.`/`ca.` after `=`), locating `=` first then reading the digits to its right; if unreadable, falls back to the tempo strip spanning the top edge of measure images (`measures/tempo.png`); newly printed mid-piece tempos emit an issue alert only and are not written into the score (`tabscore._tempo_changes`) | `<sound tempo>` |
| **Fret** | Locate digits near string lines, erase stems and barlines, and reconnect strokes split by string lines; bold digits >20% taller than string spacing are read after measuring the song-wide glyph size (`tab_glyph._large_digits`); vertically touching chord digits are split midway between the two strings (`tab_glyph._part_stacked`); ambiguous 0/5/6/9 digits are resolved by loop shape (`tab_segment._by_shape`); long digit runs are split for most uniform character spacing (falling back to gap-based splitting when combinations explode); tall blobs where `1` merges with an underlying arc are cropped to one digit height and re-read; wide-spaced two-digit numbers check for an intervening string line; rests, arcs, and stem fragments drawn inside TAB are excluded (`tab_segment._in_symbol`) | `<string>` / `<fret>` |
| **Parenthesized Tie** | Parenthesized digit on TAB; left/right parentheses are identified by curvature, and low-score digits enclosed by a matched pair are accepted with a relaxed threshold | Tie without re-attacking the note |
| **Dead Note (Mute)** | `X` on TAB; crossed X notehead on the standard staff with no filled/hollow core; when finding stems from TAB, if there are 0 beams/flags at the top and exactly 1 at the bottom unconnected to neighboring stems, with an `X` to the left of the bottom end and none to the right of the top end, classify as a quarter note with the notehead at the bottom (that single stroke is an arm of the X); otherwise count both ends and take the larger; newly added notes are also checked for beam connections with neighbors (`rhythm.link_added`) | `<notehead>x</notehead>` |
| **Slide** | Slanted line segment; classified as slide-in vs. slide-out by vertical offset and horizontal distance between the slanted stroke's midpoint on the standard staff and the preceding/following noteheads; accompanied by `"sl."` or an arc indicates a legato slide | `<slide>` / `<slur>` |
| **Hammer-on / Pull-off** | Inter-note arc (thick in the middle, tapered at both ends); ascending fret = hammer-on, descending fret = pull-off | `<hammer-on>` / `<pull-off>` |
| **Grace Note** | Smaller digit on TAB (height-to-width ratio $\ge 1.3$, relaxed to 1.15 for bold fonts based on width), or smaller notehead on standard staff (`rhythm_heads._small_head`, `stem_event` returns duration 0), or an `X` notehead on standard staff with an isolated flag and stem $\le 2.3 S_p$ (`rhythm._GRACE_STEM`); `H`/`P` above an arc is not mistaken for a tuplet numeral | `<grace slash="yes"/>` |
| **Staccato** | Isolated solid round dot $0.5 \sim 2 S_p$ on the opposite side of the notehead, or right beyond the stem end or its beam (`rhythm_heads._tip_dot`) | `<staccato/>` |
| **Accent** | `^` (pointing outward) or `>` (pointing right) at $0.75 \sim 4.5 S_p$ on the opposite side of the notehead | `<strong-accent/>` / `<accent/>` |
| **Slap / Pop** | `"S"` (slap) or `"P"` (pop) directly above a note on TAB; `P` requires an upper loop on the right of the vertical stem and an open lower segment (ignoring bottom serif). Letters printed above the standard staff are also recognized, decided song-wide: at least 4 occurrences of each letter, uniform height, and consistent horizontal offset from notes (`tabscore._staff_letters`) | `<?GP <root><bass-attack...>>` |
| **Bend** | Vertical solid arrow above TAB, or an arrow hooked to the right of the fret number (`tab_glyph.bend_hooks`); small numeral above gives bend amount, a full tone with an alert if none is printed | `<bend-alter>` |
| **Palm Mute** | `P.M.` above TAB marks the note below; with a dashed line behind it, every note under the line, also across barlines (`tab_marks.palm_spans`) | `<play><mute>palm</mute></play>` |
| **Strum Slash (TAB-only)** | Slash on top of a stem inside the TAB: the previous chord struck again (`tabrhythm._slashed`) | Copied chord |
| **Beams / Flags** | Thick horizontal ink strokes joined to stem ends (thickness $\approx 0.45 S_p$); full-column vertical lines are cursors and excluded; when a stem tip sits flush against the crop window edge, expand outward by $1.5 S_p$ and re-read (lower bound capped at $0.3 S_p$ above TAB top); at most 3 beams/flags counted, measuring a 3rd beam pressed against the window edge all the way through | Beam grouping; lone short hook written as `forward hook` |
| **Tuplet** | Tall, narrow single digit outside the staff (width $\le 0.9 \times$ height); without an upper bracket, if there is adjacent digit ink or the nearest stem is $> 1.2 S_p$ away, treat it as a line-start measure number instead | `<tuplet>` |

---

## 3. Key Edge-Case Handling Principles

- **Measure-number conflict**: When both sides have clearly read numbers that disagree, refuse to match and discard that shift. When at least one slot matches clearly with no conflicting numbers, an unread slot whose image mismatches does not count as a conflict; when appending across a page turn, reject the stitch if all readable numbers disagree (`track`).
- **Numbering origin**: Priority order is pinned `"#29"` (`order._heed_pinned`) > counting along a score that scrolls by less than a screen (`order._count_along`) > same-row cross-checking (`order._agree_in_rows`) > single-slot readings. Pickup measures before measure 1 have no number, while MusicXML still numbers consecutively from 1, so the opening may be offset by a few measures from the on-screen numbering.
- **Highlight outline box**: Black bounding boxes around the currently playing measure are excluded from barline detection (`staff._beside_outline`) and erased from the grayscale image before cropping (`measures._erase_outline`).
- **Full-screen numbering**: When a screen's numbers form a consecutive run, reject shifts that conflict with the previous screen's consecutive run (`track._number_run`). A clipped half-row at the bottom edge of a scrolling band serves only as a tracking reference (`Measure.clipped`) and emits no measures; identical consecutive rows are disambiguated by the currently playing measure (`Measure.playing`) or playback cursor.
- **Anti-false-merge ordering**: Before voting on measure numbers, drop readings inconsistent with the immediately adjacent measure on the right in the same frame (`order._heed_right`); after voting, when 2+ measures in the same row increment by +1 consistently, assign numbers to missing or misread measures in that row (`order._agree_in_rows`); slot splitting only assigns within 4 measures; if the skeleton is missing only a single number and a slot's reading differs by just one digit, do not relocate it for merging (`order._split` / `_reorder`).
- **Cursor slicing notes**: When a measure fails to match the previous frame, search back a few recent frames at the same position for an intact measure; thin vertical lines protruding above and below the staff lines are treated as cursors (even if the protrusion is briefly occluded by noteheads or ledger lines), not barlines.
- **Page-turn truncated measures**: Find the horizontal overlap in the staff-line region between pre-turn and post-turn frames, stitch them into one image, and crop out the split measure (`measures.join_screens`) for gap filling. This also handles upscaled scores and post-turn frames with a faint clef/header on the left (overlap computed to the right of the header); a post-turn measure whose start is covered by a pinned header is stitched the same way, replacing the occluded crop with the complete stitched image (`order._replace_covered`). A measure wider than the screen is stitched the same way, chained over frames without a whole measure; if the overlap alone proves the shift, it is placed between its two neighbors without needing measure numbers (`order._place_stitched`), otherwise the gap and the "never fully visible" warning (`track.unseen_bars`) stay.
- **Measure 1 beside a pinned header**: When only a centered whole-measure rest is visible to the right of a pinned header, infer the left boundary from the rest position and capture it as a measure (`measures._rest_left`).
- **Ledger-line false positives**: Dense low-register ledger lines are sparser and consist of shorter segments; dubious 6-line groups are downgraded in favor of a shifted 5-line group.
- **Faint middle or outer staff line**: When only 4 standard-staff lines are detected with a 2-space gap in the middle, lower the threshold and restore the 5th line if a thin line exists centered in the gap (never extrapolating outside). When a TAB sits below, an outermost line continuously covered by beams is also restored (`staff.find_staves`, `staff._row_filled`).
- **False noteheads outside the staff**: Noteheads outside the staff require every ledger line to pass through the notehead center (preventing false positives from `8va` or tempo `♩`); "whole notes" within $1 S_p$ of another note are accidental holes and are dropped (`rhythm_heads._ledgered` / `rhythm._drop_crowded_wholes`).
- **Augmentation dots and arc thickness**: Dot centers are accepted only within $0.95 S_p$ above and $0.4 S_p$ below the notehead (dots are not written underneath noteheads), and dots touching vertical strokes are searched only within $\pm 0.95 S_p$ vertically (`rhythm_heads._dots`). Arc thickness is measured along outer arc length for standard-staff ties, and by width for TAB hammer-on/pull-off arcs—very thin arcs ($\le 0.16 S_p$ by arc length, with `H`/`P` touching the apex) are also accepted (`tab_marks._arcs`).
- **Ties on head-filled notes**: Notes missing on TAB and filled in from standard-staff noteheads are tied if a tie arc exists on the standard staff and the preceding note has the same pitch (`tabscore._notes_from_heads`).
- **5-string TAB disambiguation**: When two stacked 5-line staves differ in staff spacing by >15%, the wider-spaced one is TAB; when only one 5-line staff is present and ambiguous, pass `--notation tab`. TAB may also be printed above the standard staff: capture keeps the printed orientation, and `tabscore.read_job` rearranges each measure (`_staff_first`) before reading.
- **Cleaned-image fallback and arbitration**: After multi-frame raw voting, re-read the cleaned image. Missed notes are filled whenever the cleaned image reads them confidently; when raw voting is uncertain or only one digit of a two-digit fret was read, the cleaned image replaces the result only if its confidence at that position is $\ge 0.85$—otherwise it only fills gaps without overwriting.
- **Time-signature conservation fixes**: When a measure's duration exceeds the time signature, try in order: removing misread rests, converting beamed quarter notes to eighth notes, applying a single triplet, or correcting augmentation dots.
- **Small-size and 32nd rests**: Quarter and eighth rests only ~60%+ of normal size are accepted only if centered vertically in the staff and matching shape; 16th-rest knobs are compared in thickness against the slanted stem, reconnecting segments cut during line removal; three knobs indicate a 32nd rest, which may sit inside a beamed group (`rhythm._rests` / `_knobs` / `_three_knobs`).
- **Semi-transparent bands and dim headers**: Crop box extends up to the visible top edge of the scrolling band (at most $10 S_p$); when more than one-fifth of the background is dark, recompute contrast relative to the background (`measures._veiled_ground`). When the picture behind the band is still, the paper level is learnt from frames spread over the video (`MeasureFinder.learn_paper`). A dim header pinned on the left has its contrast restored first before fixed-header handling (`measures._dim_header`), and when the first full measure immediately follows the header, the pinned number belongs to it (`FrameMeasures.pinned_whole`); its key and time signature are voted per measure and used in score assembly to place changes hidden under the header (`pinned_key` / `pinned_meter` in `measures.json`).
- **Techniques on head-filled notes**: Notes filled in from standard-staff noteheads are subsequently linked to the preceding note on the same string for slides, hammer-ons, and pull-offs (`tabscore_link._link_filled`).
- **Preserving gaps inside two-digit frets**: When redrawing TAB string lines, leave the gap blank between wide-spaced two-digit numbers if no string line existed there in the raw image (`tidy._join_wide_digits`).
- **Standard-staff X noteheads**: Detected by four diagonal arms and four gaps; if TAB prints a fret number, preserve the fret and mark it as muted (`rhythm_heads._x_shaped` / `tabscore_link._x_frets`).
- **Soft/blurry staff lines**: Remove soft lines before counting flags and dots; merge twin faint edges into a single stem, and exclude flags from notehead detection (`rhythm._without_soft_lines` / `_soft_stems` / `_on_flag`).
- **Reprinted-digit ties**: Notes on the same string and fret with arcs on both sides are linked as ties (including chords); disabled when the majority of ties in the piece omit reprinted digits (`tabscore_link._link_ties`).
- **Per-voice chord ties**: A tie flag is either a bool (every voice) or a set of strings. Held chord voices omitted on TAB are restored from the preceding note when notehead height and staff arc agree, and MusicXML writes ties per voice (`tabscore_link._link_ties` / `ScoreNote.tied_in` / `tied_out`).
- **Bold-font rhythm & TAB arcs/slide-outs**: Exclude slanted-stem feet from rest knobs, thick double flags from noteheads, and naturals from rests (`rhythm._knobs` / `_drop_flag_heads` / `_rests`); TAB arcs cover above/below digits (`tab_marks._arcs`), underslung below string lines (`_slung_ties`), and over stem tops (`_stem_arcs`); slide-out slashes slightly detached from digits are detected by frame voting plus cleaned-image check (`tab_marks.loose_exits`).
- **Stems in time signatures & natural boxes**: An ink column extending from the middle of the staff to outside the staff is a stem, not a time signature (`tabrhythm._stem_through`); a natural box with thin extensions rising on the left and descending on the right is not a notehead (`rhythm_heads._accidental_box`).
- **Ties over the barline**: Incoming tie arcs are traced and erased before re-reading a time signature they cross (`tabrhythm._without_ties`); arc ends, flags, and dots next to a string line are not slides (`_Glyph.stray`).
- **Playback cursor, sticky clef, and downward grace notes**: Vertical lines spanning both standard staff and TAB are inpainted from neighboring columns before reading (`tabscore._without_cursor`); when a sticky header covers a measure's opening, missing duration is padded at the front of the measure (`tabscore._sticky_clef`); downward-stemmed grace notes are rotated 180° and measured like upward small noteheads (`Event.small`).
- **Temporary meter change**: When the read time signature did not change, the measure's actual duration matches a different meter, and the following measure explicitly reprints the original time signature, treat this measure as the alternate meter (`tabscore_meter._settle_meters`).
- **Outvoted false time-signature change**: Reject a newly read time signature if most subsequent non-empty measures remain in the old meter and the immediately following measure does not match the new meter (`tabscore_meter._meter_outvoted`).
- **Missing-measure alerts**: Gaps in measure numbering are listed at the top of `tab_issues` without auto-filling (except numbers spanned by multi-measure rests or misread numbers).
- **Preserve screenshot PDF on downstream failure**: Once the stitched screenshot PDF is generated, TAB recognition or export failures only record `error` / `export_error` rather than failing the job; the CLI still exits with code 1.

---

## 4. File & Artifact Layout

```text
jobs/<id>/
├── manifest.json              # Job metadata and artifact index
├── measures.json              # Measure catalog: coordinates, staff-line metrics, number confidence
├── measures/
│   ├── 0001.png               # Cleaned & redrawn measure image
│   ├── 0001_raw.png           # Best reference raw frame (plus raw1... auxiliary voting frames)
│   ├── prefix.png             # System prefix image (clef, tuning letters)
│   └── tempo.png              # Tempo strip above measure 1 (absent in legacy jobs)
├── score.pdf                  # Denoised stitched screenshot PDF
├── score.musicxml             # Recognized standard staff + TAB
├── score.gp / .gpx / .gp5     # Guitar Pro files (older exports renamed on re-export: score.<mtime>.gp)
└── tab_issues.json / .txt     # Suspicious-measure list (including export self-checks and notehead/TAB cross-check alerts); song-wide alerts at top (estimated tempo, missing measures); review --job builds review sheets on demand in review/
```

---

## 5. Common Commands

```powershell
# 1. Basic transcription
python -m video2score run --source "<video URL / BV ID / local file>" [--instrument bass|guitar] [--export pdf,gp,gp5]

# 2. Launch local Web UI
python -m video2score app [--port 17865] [--no-browser]
# Packaged builds check GitHub latest release on startup (app/update.py), with manual re-check via the top-bar update button. Clicking "Update & Restart" downloads the platform archive (resuming unfinished .part files via HTTP Range, falling back to full download if unsupported), verifies sha256, swaps application files via the new bundle's binary (leaving data/ untouched), and relaunches. Source runs only prompt to pull new code.
# Detail page: recognition summary (tuning, key, tempo, time signature, measure count, instrument), editable title/artist (saved to manifest title/artist, synced to MusicXML header, PDF re-engraved in background), and "Re-recognize" (same as the `tab` command, re-exporting previous formats). Issues are filterable by severity and split into "Needs Review" and "Auto-fixed (Optional)", supporting reviewed checkboxes, prev/next measure comparison, timestamp jump, and estimated-tempo override. Failed or interrupted jobs can be retried, moving the old job to trash on success.
# After Web UI transcription finishes, downloaded videos (download/) are removed automatically; for older jobs, use "Clean Video Cache" in the score library to move cached videos to trash. CLI and bench do not delete videos.

# 3. Re-layout PDF for an existing job (no video re-download)
python -m video2score pdf --job <job_id> [--link "<original video URL>"]

# 4. Re-run TAB recognition only for an existing job
python -m video2score tab --job <job_id> [--export gp,pdf]

# 5. Multi-format export
python -m video2score export --job <job_id> --to gp,gpx,gp5,pdf [--out <output_dir>]

# 6. Regression & benchmark suites (tests and fixtures are local to developers)
python -m unittest discover -s tests
python -m video2score.bench
python -m video2score bench-pdf [--rerun] [--jobs=N] [--pdf]
python -m video2score bench-pdf --rerun --jobs=6 --against <baseline.json>   # Compare per-song against baseline; non-zero exit on regression
python -m video2score bench-pdf --snapshot <jobs_dir> --out <baseline.json>  # Save a baseline snapshot from existing jobs
```

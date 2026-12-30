// Engrave a Guitar Pro file into standard notation + TAB (Guitar Pro layout) using alphaTab, outputting SVG chunks for the header and each system.
// Usage: node render.mjs <input.gp> <output.json> [width_px] [bars_per_row] [font_widths.json]
// Outputs {width, height, copyright, chunks: [{y, height, svg}]}; pagination is handled by video2score/engrave.py (keeping systems intact across page breaks),
// which also stamps the copyright/credit line in every page footer instead of rendering it here.
//
// Uses only alphaTab's public settings and API without patching its code:
// - Adds "sl." beat text on beats with a legato slide (shown in Guitar Pro scores, not drawn by alphaTab);
// - Font widths: alphaTab cannot measure text in Node and falls back to 8 px/char; engrave.py measures system fonts and passes them in.
import fs from 'fs';
import * as alphaTab from '@coderline/alphatab';

const [input, output, widthText, barsText, fontsFile] = process.argv.slice(2);
if (fontsFile && fs.existsSync(fontsFile)) {
  const fonts = JSON.parse(fs.readFileSync(fontsFile, 'utf8'));
  for (const [family, data] of Object.entries(fonts)) {
    alphaTab.platform.FontSizes.FontSizeLookupTables.set(family, new alphaTab.platform.FontSizeDefinition(data.widths, data.height));
  }
}
const settings = new alphaTab.Settings();
settings.core.engine = 'svg';
settings.core.enableLazyLoading = false;
settings.display.layoutMode = alphaTab.LayoutMode.Page;
settings.display.staveProfile = alphaTab.StaveProfile.ScoreTab;
settings.display.barsPerRow = Number(barsText || 4);
settings.display.justifyLastSystem = false;
// Guitar Pro renders measure numbers in black (alphaTab defaults to red).
settings.display.resources.barNumberColor = new alphaTab.model.Color(0, 0, 0, 255);
settings.notation.elements.set(alphaTab.NotationElement.ScoreCopyright, false);

const score = alphaTab.importer.ScoreLoader.loadScoreFromBytes(new Uint8Array(fs.readFileSync(input)), settings);
// Collapse consecutive empty measures into a multi-measure rest (matching Guitar Pro PDF exports).
score.stylesheet.multiTrackMultiBarRest = true;
score.stylesheet.perTrackMultiBarRest = new Set([0]);
// Label beats containing a legato slide with "sl.".
for (const track of score.tracks) {
  for (const staff of track.staves) {
    for (const bar of staff.bars) {
      for (const voice of bar.voices) {
        for (const beat of voice.beats) {
          if (!beat.text && beat.notes.some((note) => note.slideOutType === alphaTab.model.SlideOutType.Legato)) {
            beat.text = 'sl.';
          }
        }
      }
    }
  }
}
const renderer = new alphaTab.rendering.ScoreRenderer(settings);
renderer.width = Number(widthText || 950);
const chunks = [];
renderer.partialRenderFinished.on((result) => {
  if (result.renderResult) {
    chunks.push({ y: result.y, height: result.height, svg: result.renderResult });
  }
});
renderer.error.on((error) => {
  console.error(String(error));
  process.exit(1);
});
renderer.renderFinished.on((result) => {
  chunks.sort((a, b) => a.y - b.y);
  fs.writeFileSync(output, JSON.stringify({ width: result.totalWidth, height: result.totalHeight, copyright: score.copyright, chunks }));
});
renderer.renderScore(score, [0]);

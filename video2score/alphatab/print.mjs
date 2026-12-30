// Print an engraved HTML document to PDF using headless Chrome (invoked by video2score/engrave.py).
// Usage: node print.mjs <input.html> <output.pdf> <browser_executable> <user_data_dir>
// The browser is normally the bundled chrome-headless-shell, or a local Chrome installation when running from source.
// Page size and margins follow the HTML @page rule (A4, zero margin); page numbers and credits are already rendered in the HTML, so browser headers/footers are disabled.
// The caller supplies userDataDir (inside a temporary directory next to the output PDF) so nothing is written to system temp directories.
import path from 'path';
import { pathToFileURL } from 'url';
import puppeteer from 'puppeteer-core';

const [input, output, executablePath, userDataDir] = process.argv.slice(2);
// chrome-headless-shell only supports the legacy headless mode (called 'shell' in Puppeteer); full Chrome uses the new headless mode.
const shell = path.basename(executablePath).toLowerCase().startsWith('chrome-headless-shell');
const browser = await puppeteer.launch({
  executablePath,
  headless: shell ? 'shell' : true,
  userDataDir,
  args: ['--no-first-run', '--no-default-browser-check', '--disable-extensions', '--disable-sync', '--disable-background-networking', '--disable-gpu'],
});
try {
  const page = await browser.newPage();
  await page.goto(pathToFileURL(input).href, { waitUntil: 'load', timeout: 120000 });
  // Wait for embedded alphaTab fonts to finish loading (the inline script that shrinks long titles already ran before load).
  await page.evaluate(() => document.fonts.ready);
  await page.pdf({ path: output, preferCSSPageSize: true, printBackground: true, displayHeaderFooter: false, timeout: 120000 });
} finally {
  await browser.close();
}

// Shared helpers for still/sheet/render scripts: start server + headless Chromium page running the engine.
import { createRequire } from 'node:module';
import fs from 'node:fs';
import path from 'node:path';
import { startServer, ROOT } from './server.js';
const require = createRequire(import.meta.url);
const { chromium } = require('playwright');

export { ROOT };
export const SCRATCH = process.env.AC_SCRATCH || '/tmp/claude-0/s/885931896818/scratchpad/3d';
export const GL_ARGS = ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--disable-gpu-sandbox', '--js-flags=--max-old-space-size=4096'];

export function parseArgs(argv = process.argv.slice(2)) {
  const a = {};
  for (let i = 0; i < argv.length; i++) {
    if (argv[i].startsWith('--')) {
      const k = argv[i].slice(2);
      const v = argv[i + 1] && !argv[i + 1].startsWith('--') ? argv[++i] : true;
      a[k] = v;
    }
  }
  return a;
}

/** build/timeline.json (teammate's, from audio) or the stub src/stub_timeline.json until it exists. */
// AC_TIMELINE=stub forces the stub (engine demos); AC_TIMELINE=<path relative to ROOT> picks another file.
export const TL_OVERRIDE = process.env.AC_TIMELINE || '';
const tlPath = () => TL_OVERRIDE === 'stub' ? 'src/stub_timeline.json' : TL_OVERRIDE;
export function loadTimeline() {
  const real = path.join(ROOT, 'build', 'timeline.json');
  const file = tlPath() ? path.join(ROOT, tlPath()) : fs.existsSync(real) ? real : path.join(ROOT, 'src', 'stub_timeline.json');
  const tl = JSON.parse(fs.readFileSync(file, 'utf8'));
  tl.fps = tl.fps || 30; tl.width = tl.width || 1080; tl.height = tl.height || 1920;
  if (tl.duration == null) tl.duration = Math.max(...tl.shots.map((s) => s.end));
  return tl;
}

/** Resolve a time from --t or --shot/--p (p = 0..1 through the shot). */
export function resolveTime(tl, { t, shot, p }) {
  if (shot) {
    const s = tl.shots.find((x) => x.id === shot);
    if (!s) throw new Error('unknown shot ' + shot);
    const pp = p === undefined ? 0.5 : parseFloat(p);
    return Math.min(s.end - 1 / tl.fps, s.start + pp * (s.end - s.start));
  }
  return parseFloat(t ?? 0);
}

/** Launch an engine page. Returns { browser, page, capture(t, type, q) -> Buffer, close() }. */
export async function openEngine({ scale = 1, msaa = 4, server = null, log = true } = {}) {
  const srv = server || await startServer(0);
  const browser = await chromium.launch({ args: GL_ARGS });
  const page = await browser.newPage({ viewport: { width: 400, height: 400 }, deviceScaleFactor: 1 });
  page.on('console', (m) => { if (log && (m.type() === 'error' || m.type() === 'warning')) { const tx = m.text(); if (!/GPU stall|GL Driver Message|PCFSoft|Automatic fallback|Failed to load resource/.test(tx)) console.error('[page]', m.type(), tx); } });
  page.on('pageerror', (e) => console.error('[pageerror]', e.message));
  await page.goto(`${srv.url}?scale=${scale}&msaa=${msaa}${tlPath() ? '&tl=' + encodeURIComponent('/' + tlPath()) : ''}`);
  await page.waitForFunction(() => window.engineReady !== undefined);
  await page.evaluate(() => window.engineReady);
  return {
    browser, page, server: srv,
    async capture(t, type = 'jpeg', q = 0.93) {
      const url = await page.evaluate(([t, type, q]) => window.captureFrame(t, type, q), [t, type, q]);
      return Buffer.from(url.slice(url.indexOf(',') + 1), 'base64');
    },
    async captureShot(id, tl, dur = 4, type = 'png', q = 0.93, extra = {}) {
      const url = await page.evaluate(([id, tl, dur, type, q, extra]) => window.captureShot(id, tl, dur, type, q, extra), [id, tl, dur, type, q, extra]);
      return Buffer.from(url.slice(url.indexOf(',') + 1), 'base64');
    },
    async close() { await browser.close(); if (!server) srv.close(); },
  };
}

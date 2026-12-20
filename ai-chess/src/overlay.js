// 2D overlay layer (owned by the 2D lead). Drawn LAST every frame by main.js, as a pure function of time + timeline data:
//   letterbox (animated picture box), left sidebar (five AI marks + labels, red speaker circle, fade-out),
//   red flashes (picture box + sidebar, not the letterbox), one-word dialogue captions (two bands),
//   the s09 title card words, and the outro comic captions.
//
// Engine contract (main.js calls, all optional):
//   await initOverlay(timeline, { W, H, scale })          once, before the first frame (fonts + script fallback)
//   drawOverlay(g2d, { W, H, scale, t, tl, dur, shot, box, timeline, frame, placeholder })   every frame, LAST
//   drawPlaceholder(g2d, W, H, entry, tl, box)            label for shots whose 3D module is missing
//
// Data sources (first found wins), so build/timeline.json from the audio lead drops in without code changes:
//   words:   timeline.words[] ({w|word|text, start, end}) -> timeline.shots[].words[] -> provisional (story/script.json lines,
//            words spread evenly over each line's window; title words from line.word_starts)
//   overlay: timeline.overlay -> story/script.json .overlay        outro: timeline.outro_captions -> script.json .outro_captions
// All drawing is in 1080×1920 design pixels (scaled by W/1080).
import { drawMark, MARK_COLORS, MARK_LABELS } from './kit/marks.js';

const FONT_FILES = [
  ['Montserrat', '/node_modules/@fontsource/montserrat/files/montserrat-latin-800-normal.woff2', '800'],
  ['Inter', '/node_modules/@fontsource/inter/files/inter-latin-700-normal.woff2', '700'],
  ['Comic Neue', '/node_modules/@fontsource/comic-neue/files/comic-neue-latin-700-normal.woff2', '700'],
];

// ------------------------------------------------------------------ layout constants (measured on the reference, 1080×1920)
export const LAYOUT = {
  sidebar: { x: 0, y: 455, w: 219, h: 1011, fill: '#F8FAFA' },
  // mark centre / nominal size, label baseline / centre x / target width (font size is fitted to the width)
  groups: {
    chatgpt: { mx: 107.5, my: 525, ms: 117, lx: 107, ly: 639, lw: 158, circle: 555 },
    deepseek: { mx: 115, my: 731, ms: 119, lx: 109.5, ly: 825, lw: 189, circle: 772 },
    claude: { mx: 107.5, my: 934, ms: 120, lx: 107.5, ly: 1046, lw: 119, circle: 959 },
    gemini: { mx: 107.5, my: 1148, ms: 120, lx: 106.5, ly: 1253, lw: 117, circle: 1166 },
    grok: { mx: 107, my: 1334, ms: 136, lx: 106, ly: 1444, lw: 86, circle: 1352 },
  },
  circle: { x: 107, r: 121, width: 5, color: '#DB1818' },
  caption: { size: 94, color: '#E8E8E8', glow: 'rgba(0,0,0,0.62)', blur: 22, dy: 2, x: 540 },
  title: { size: 128, baseline: 1037, color: '#E8E8E8' },
  outro: { size: 37, boxH: 48, padX: 13, baselineUp: 8, color: '#F4F4F4' },
};

// red flash envelope: peak-normalised strength vs seconds after the flash (measured frame by frame on the reference, 60 fps)
const FLASH_ENV = [[0, 0.54], [0.033, 1.0], [0.067, 1.0], [0.1, 0.96], [0.133, 0.88], [0.167, 0.82], [0.2, 0.79], [0.267, 0.74],
  [0.333, 0.67], [0.4, 0.645], [0.467, 0.61], [0.533, 0.555], [0.6, 0.51], [0.667, 0.46], [0.733, 0.405], [0.8, 0.365],
  [0.867, 0.32], [0.933, 0.29], [1.0, 0.25], [1.2, 0.18], [1.6, 0.0]];

let SCRIPT = null;      // story/script.json (fallback data)
let CFG = null, CFG_KEY = '';

export async function initOverlay(timeline) {
  await Promise.all(FONT_FILES.map(async ([fam, url, w]) => {
    try { const f = new FontFace(fam, `url(${url})`, { weight: w }); await f.load(); document.fonts.add(f); } catch (e) { console.warn('font', fam, e); }
  }));
  try { const r = await fetch('/story/script.json'); if (r.ok) SCRIPT = await r.json(); } catch (e) { /* optional */ }
  CFG = null;
}

// ------------------------------------------------------------------ helpers
const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
const lerp = (a, b, k) => a + (b - a) * k;
function interp(table, x) {
  if (x <= table[0][0]) return table[0][1];
  for (let i = 1; i < table.length; i++) {
    if (x <= table[i][0]) { const [x0, y0] = table[i - 1], [x1, y1] = table[i]; return lerp(y0, y1, (x - x0) / (x1 - x0)); }
  }
  return table[table.length - 1][1];
}

/** Caption text as the reference shows it: uppercase, straight apostrophes kept, other punctuation dropped. */
export function captionText(w) {
  return String(w).toUpperCase().replace(/[’‘`]/g, "'").replace(/[^A-Z0-9'\-]/g, '').replace(/^'+|'+$/g, '');
}

/** Provisional per-word times from script lines: words spread over the line window, weighted by length. */
export function provisionalWords(script) {
  const out = [];
  for (const L of script.lines || []) {
    const toks = L.text.split(/\s+/).filter(Boolean);
    let starts;
    if (L.word_starts && L.word_starts.length === toks.length) starts = L.word_starts.slice();
    else {
      const wts = toks.map((t) => captionText(t).length + 2);
      const tot = wts.reduce((a, b) => a + b, 0);
      let acc = 0;
      starts = wts.map((wv) => { const s = L.start + (L.end - L.start) * acc / tot; acc += wv; return s; });
      // h11: the last word (MATE) lands on the slam
      if (L.id === 'h11') starts[starts.length - 1] = 32.57;
    }
    toks.forEach((tk, i) => out.push({ w: tk, start: +starts[i].toFixed(4), end: +(i + 1 < toks.length ? starts[i + 1] : L.end).toFixed(4), line: L.id, speaker: L.speaker }));
  }
  return out;
}

function buildConfig(timeline) {
  const sc = SCRIPT || {};
  const ov = timeline.overlay || sc.overlay || {};
  const outro = (timeline.outro_captions && (timeline.outro_captions.items || timeline.outro_captions)) || (sc.outro_captions && sc.outro_captions.items) || [];
  let words = Array.isArray(timeline.words) && timeline.words.length ? timeline.words : null;
  if (!words) { const ws = (timeline.shots || []).flatMap((s) => s.words || []); if (ws.length) words = ws; }
  if (!words) words = provisionalWords(sc);
  words = words.map((w) => ({ text: captionText(w.w ?? w.word ?? w.text ?? ''), start: +w.start, end: +(w.end ?? w.start + 0.3), line: w.line, speaker: w.speaker }))
    .filter((w) => w.text).sort((a, b) => a.start - b.start);
  // title card window: shot s09 (or a 'title' shot), else script line n7
  const tShot = (timeline.shots || []).find((s) => s.id === 's09' || s.type === 'title');
  const n7 = (sc.lines || []).find((l) => l.style === 'title_card');
  const titleWin = tShot ? [tShot.start, tShot.end] : n7 ? [n7.start, n7.end] : [-1, -1];
  const isTitle = (w) => w.line ? w.line === (n7 && n7.id) : (w.start >= titleWin[0] - 0.02 && w.start < titleWin[1] - 0.02);
  const title = words.filter(isTitle);
  const dia = words.filter((w) => !isTitle(w));
  // hold each word until the next word starts (hard switches); after a pause > 1 s, until its own end + 0.25 s
  for (let i = 0; i < dia.length; i++) {
    const n = dia[i + 1];
    dia[i].off = n && n.start - dia[i].start < 1.2 ? n.start : Math.max(dia[i].end, dia[i].start + 0.2) + 0.25;
  }
  for (let i = 0; i < title.length; i++) title[i].off = title[i + 1] ? title[i + 1].start : titleWin[1];
  const pb = ov.picture_box || [{ from: 0, to: 18.02, box: [0, 326, 1080, 1288] },
    { from: 18.02, to: 18.27, top_keys: [326, 343, 379, 408, 419], to_box: [0, 420, 1080, 1080] },
    { from: 18.27, to: 99, box: [0, 420, 1080, 1080] }];
  const sb = ov.sidebar || { visible: [0, 18.27], fade_out: [18.12, 18.27], circle: [] };
  const cap = ov.caption || { band_a: { until: 18.53, baseline_y: 1565 }, band_b: { from: 18.53, baseline_y: 1651 } };
  return { words: dia, title, titleWin, outro, pb, sb, cap, flashes: ov.red_flashes || [], shots: timeline.shots || [] };
}

function config(timeline) {
  const ws = timeline.words || [];
  const key = `${(timeline.shots || []).length}|${ws.length}|${ws.map((w) => (w.w ?? w.word ?? w.text ?? '') + w.start).join(',')}|${timeline.duration}|${!!SCRIPT}|${timeline.__source || ''}`;
  if (!CFG || key !== CFG_KEY) { CFG = buildConfig(timeline); CFG_KEY = key; }
  return CFG;
}

/** Visible picture box at time t (design px): { x, y, w, h }. Exported for shots that need it. */
export function pictureBoxAt(t, cfg = CFG) {
  const pb = cfg ? cfg.pb : null;
  if (!pb) return { x: 0, y: 326, w: 1080, h: 1288 };
  for (const seg of pb) {
    if (t >= seg.from && t < seg.to) {
      if (seg.box) { const [x, y, w, h] = seg.box; return { x, y, w, h }; }
      // animated: top follows top_keys evenly over the window, bottom crops symmetrically in proportion
      const prev = pb[pb.indexOf(seg) - 1]; const nb = seg.to_box;
      const fb = prev && prev.box ? prev.box : [0, 326, 1080, 1288];
      const keys = seg.top_keys || [fb[1], nb[1]];
      const p = clamp((t - seg.from) / (seg.to - seg.from)) * (keys.length - 1);
      const i = Math.min(keys.length - 2, Math.floor(p));
      const top = lerp(keys[i], keys[i + 1], p - i);
      const k = (top - fb[1]) / (nb[1] - fb[1] || 1);
      const bot = lerp(fb[1] + fb[3], nb[1] + nb[3], k);
      return { x: 0, y: top, w: 1080, h: bot - top };
    }
  }
  const last = pb[pb.length - 1]; const b = last.box || last.to_box; return { x: b[0], y: b[1], w: b[2], h: b[3] };
}

/** Red-flash strength 0..1 at time t (0 outside flashes; a flash ends at the cut that ends its shot). */
export function flashAt(t, cfg = CFG) {
  if (!cfg) return 0;
  let k = 0;
  for (const f of cfg.flashes) {
    if (t < f) continue;
    const sh = cfg.shots.find((s) => f >= s.start && f < s.end);
    if (sh && t >= sh.end) continue;
    k = Math.max(k, interp(FLASH_ENV, t - f));
  }
  return k;
}

// ------------------------------------------------------------------ pieces
const labelSize = new Map();
function drawSidebar(g, t, cfg, alpha) {
  const S = LAYOUT.sidebar;
  g.save();
  g.globalAlpha = alpha;
  g.fillStyle = S.fill;
  g.fillRect(S.x, S.y, S.w, S.h);
  for (const [name, L] of Object.entries(LAYOUT.groups)) {
    drawMark(g, name, L.mx, L.my, L.ms);
    let fs = labelSize.get(name);
    if (!fs) { g.font = '700 40px Inter'; fs = 40 * L.lw / g.measureText(MARK_LABELS[name]).width; labelSize.set(name, fs); }
    g.font = `700 ${fs.toFixed(2)}px Inter`;
    g.fillStyle = MARK_COLORS[name].label;
    g.textAlign = 'center';
    g.textBaseline = 'alphabetic';
    g.fillText(MARK_LABELS[name], L.lx, L.ly);
  }
  const c = (cfg.sb.circle || []).find((c) => t >= c.from && t < c.to);
  if (c && LAYOUT.groups[c.who]) {
    const C = LAYOUT.circle;
    g.strokeStyle = C.color;
    g.lineWidth = C.width;
    g.beginPath();
    g.arc(C.x, LAYOUT.groups[c.who].circle, C.r, 0, Math.PI * 2);
    g.stroke();
  }
  g.restore();
}

function applyFlash(g, k, box, sideAlpha, s) {
  // per-pixel red grade inside the picture box; the sidebar (drawn under it) gets a lighter hue shift
  const x0 = Math.round(box.x * s), y0 = Math.round(box.y * s), w = Math.round(box.w * s), h = Math.round(box.h * s);
  if (w <= 0 || h <= 0) return;
  const img = g.getImageData(x0, y0, w, h);
  const d = img.data;
  const S = LAYOUT.sidebar;
  const sx1 = Math.round((S.x + S.w) * s), sy0 = Math.round(S.y * s) - y0, sy1 = Math.round((S.y + S.h) * s) - y0;
  const cx = w / 2, cy = h / 2;
  for (let y = 0; y < h; y++) {
    const ry = (y - cy) / (h / 2);
    const inSideRow = sideAlpha > 0 && y >= sy0 && y < sy1;
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const r = d[i], gg = d[i + 1], b = d[i + 2];
      let R, G, B;
      if (inSideRow && x + x0 < sx1) {
        const mn = Math.min(r, gg, b), mx = Math.max(r, gg, b);
        R = 0.5 * r + 130;
        G = 0.86 * mn - 0.25 * (mx - mn);
        B = G + 2;
      } else {
        const rx = (x - cx) / (w / 2);
        const v = 0.6 + 0.45 * (rx * rx + ry * ry);
        // highlight-preserving red grade fitted to the reference (black -> 130,2,2; grey 170 -> 200,45,47; white stays white)
        let gn = gg / 255, bn = b / 255, rn = r / 255;
        gn *= gn; gn *= gn; gn *= gn; bn *= bn; bn *= bn; bn *= bn; rn *= rn; rn *= rn; rn *= rn;   // ^8
        R = 0.42 * r + 130 * v + 160 * rn;
        G = 0.15 * gg + 255 * gn;
        B = 0.16 * b + 255 * bn;
      }
      d[i] = r + (R - r) * k; d[i + 1] = gg + (G - gg) * k; d[i + 2] = b + (B - b) * k;
    }
  }
  g.putImageData(img, x0, y0);
}

function glowText(g, text, x, y, size, color, blur = LAYOUT.caption.blur) {
  g.save();
  g.font = `800 ${size}px Montserrat`;
  g.textAlign = 'center';
  g.textBaseline = 'alphabetic';
  g.fillStyle = color;
  g.shadowColor = LAYOUT.caption.glow;
  g.shadowBlur = blur * g.getTransform().a;
  g.shadowOffsetY = LAYOUT.caption.dy * g.getTransform().a;
  g.fillText(text, x, y);
  g.shadowColor = 'rgba(0,0,0,0.35)'; // second, tighter pass deepens the glow right at the letter edges
  g.shadowBlur = blur * 0.4 * g.getTransform().a;
  g.fillText(text, x, y);
  g.restore();
}

function drawCaption(g, t, cfg) {
  if (t >= cfg.titleWin[0] && t < cfg.titleWin[1]) return;
  const w = cfg.words.find((w) => t >= w.start && t < w.off);
  if (!w) return;
  const base = cfg.cap.band_b && t >= cfg.cap.band_b.from ? cfg.cap.band_b.baseline_y : cfg.cap.band_a.baseline_y;
  glowText(g, w.text, LAYOUT.caption.x, base, LAYOUT.caption.size, LAYOUT.caption.color);
}

function drawTitle(g, t, cfg) {
  if (!(t >= cfg.titleWin[0] && t < cfg.titleWin[1])) return;
  const w = cfg.title.find((w) => t >= w.start && t < w.off);
  if (!w) return;
  glowText(g, w.text, 540, LAYOUT.title.baseline, LAYOUT.title.size, LAYOUT.title.color, 18);
}

function drawOutro(g, t, cfg, box) {
  const it = cfg.outro.find((c) => t >= c.start && t < c.end);
  if (!it) return;
  const O = LAYOUT.outro;
  g.save();
  g.font = `700 ${O.size}px "Comic Neue"`;
  const text = it.text.toUpperCase();
  const tw = g.measureText(text).width;
  const bw = tw + 2 * O.padX, bot = box.y + box.h;
  g.fillStyle = '#000';
  g.fillRect(Math.round(540 - bw / 2), bot - O.boxH, Math.round(bw), O.boxH);
  g.fillStyle = it.color || O.color;
  g.textAlign = 'center';
  g.textBaseline = 'alphabetic';
  g.fillText(text, 540, bot - O.baselineUp);
  g.restore();
}

// ------------------------------------------------------------------ main hook
export function drawOverlay(g, info) {
  const { W, H, t, timeline } = info;
  if (!timeline || info.shot?.test) return;
  const cfg = config(timeline);
  const s = W / 1080;
  g.save();
  g.setTransform(s, 0, 0, s, 0, 0);
  g.globalAlpha = 1;
  // 1. letterbox: black outside the visible picture box
  const pbx = pictureBoxAt(t, cfg);
  g.fillStyle = '#000';
  if (pbx.y > 0) g.fillRect(0, 0, 1080, pbx.y);
  if (pbx.y + pbx.h < 1920) g.fillRect(0, pbx.y + pbx.h, 1080, 1920 - pbx.y - pbx.h);
  // 2. sidebar
  const [v0, v1] = cfg.sb.visible || [0, 18.27];
  const [f0, f1] = cfg.sb.fade_out || [v1, v1];
  let sideA = t >= v0 && t < v1 ? 1 : 0;
  if (sideA && t >= f0) sideA = 1 - clamp((t - f0) / (f1 - f0));
  if (sideA > 0) drawSidebar(g, t, cfg, sideA);
  // 3. red flash over picture box + sidebar
  const k = flashAt(t, cfg);
  if (k > 0.002) { g.setTransform(1, 0, 0, 1, 0, 0); applyFlash(g, k, pbx, sideA, s); g.setTransform(s, 0, 0, s, 0, 0); }
  // 4. text
  drawCaption(g, t, cfg);
  drawTitle(g, t, cfg);
  drawOutro(g, t, cfg, pbx);
  g.restore();
}

export function drawPlaceholder(g, W, H, entry, tl, box) {
  g.save();
  g.fillStyle = 'rgba(0,0,0,0.55)';
  g.fillRect(box.x, box.y + box.h / 2 - 50 * (W / 1080), box.w, 100 * (W / 1080));
  g.fillStyle = '#ffd27a';
  g.font = `700 ${Math.round(44 * W / 1080)}px sans-serif`;
  g.textAlign = 'center'; g.textBaseline = 'middle';
  g.fillText(`[${entry.id}] missing shot`, W / 2, box.y + box.h / 2);
  g.restore();
}

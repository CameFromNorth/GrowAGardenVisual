// Pixel-art helpers: deterministic per-pixel noise fills, colour jitter, and our own simplified pixel drawings
// (screen images for the monitor heads). Everything is drawn in code; no external images.
import * as THREE from 'three';
import { hash01 } from './core.js';

/** '#rrggbb' -> [r,g,b] 0..255 */
export function rgb(hex) {
  if (typeof hex === 'string' && hex[0] === '#') {
    const h = hex.length === 4 ? hex.slice(1).split('').map((c) => c + c).join('') : hex.slice(1, 7);
    return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
  }
  if (typeof hex === 'string' && hex.startsWith('rgb')) return hex.match(/[\d.]+/g).slice(0, 3).map(Number);
  const c = new THREE.Color(hex); const o = {}; c.getRGB(o, THREE.SRGBColorSpace); return [o.r * 255, o.g * 255, o.b * 255].map(Math.round);
}
export function toCss([r, g, b], a = 1) { return a >= 1 ? `rgb(${r | 0},${g | 0},${b | 0})` : `rgba(${r | 0},${g | 0},${b | 0},${a})`; }
/** Multiply-brighten a hex colour; k<1 darker. Returns css. */
export function shadeC(hex, k) { const [r, g, b] = rgb(hex); return toCss([Math.min(255, r * k), Math.min(255, g * k), Math.min(255, b * k)]); }
export function mixC(a, b, t) { const A = rgb(a), B = rgb(b); return toCss(A.map((v, i) => v + (B[i] - v) * t)); }

/**
 * Fill a rect of "skin pixels" with a base colour + deterministic per-pixel brightness jitter (block-game texture
 * look). amt = ±fraction. step = pixel size in the current transform (1 = one skin pixel, 0.5 = half pixels).
 */
export function noiseRect(g, x, y, w, h, hex, { amt = 0.06, seed = 1, step = 1, a = 1 } = {}) {
  const [r, gg, b] = rgb(hex);
  for (let j = 0; j < h; j += step) for (let i = 0; i < w; i += step) {
    const k = 1 + (hash01(seed, Math.floor((x + i) / step), Math.floor((y + j) / step)) - 0.5) * 2 * amt;
    g.fillStyle = toCss([Math.min(255, r * k), Math.min(255, gg * k), Math.min(255, b * k)], a);
    g.fillRect(x + i, y + j, Math.min(step, w - i), Math.min(step, h - j));
  }
}
export function px(g, x, y, hex, w = 1, h = 1) { g.fillStyle = hex; g.fillRect(x, y, w, h); }

// ------------------------------------------------------------------ screen images (16×16 unless noted)
// Each drawer: (g, w, h, t) paints a w×h pixel image. Black (#000/#050807) = unlit screen.
const SCREENS = {};
export function registerScreen(name, def) { SCREENS[name] = def; }
export function screenDef(name) { return SCREENS[name]; }
export function screenNames() { return Object.keys(SCREENS); }

const ring = (g, cx, cy, rOut, rIn, colFn) => {
  for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) {
    const dx = x + 0.5 - cx, dy = y + 0.5 - cy, d = Math.hypot(dx, dy);
    const c = colFn(x, y, d, Math.atan2(dy, dx));
    if (c) { g.fillStyle = c; g.fillRect(x, y, 1, 1); }
  }
};

// "knot" mark (our simplified pixel drawing of the ChatGPT mark): a six-lobed ring around a dark hole,
// two greens for the interlaced feel. Sits a little high-left of centre like on a monitor.
registerScreen('gpt', {
  bg: '#07100d', size: 12, draw(g) {
    // six-lobed ring with a square hole; thin darker "interlace" seams spiralling between the lobes
    for (let y = 0; y < 12; y++) for (let x = 0; x < 12; x++) {
      const dx = x + 0.5 - 6, dy = y + 0.5 - 6, d = Math.hypot(dx, dy), a = Math.atan2(dy, dx);
      const rOut = 5.25 + 0.7 * Math.max(0, Math.cos(6 * a + 0.4));
      if (d > rOut) continue;
      if (Math.abs(dx) < 1.1 && Math.abs(dy) < 1.1) continue;
      const seam = Math.abs(((a + d * 0.32 + 0.2) / (Math.PI / 3)) % 1 - 0.5) > 0.44 && d > 1.8 && d < rOut - 0.6;
      const outer = d > rOut - 0.75;
      g.fillStyle = seam ? '#23a862' : outer ? '#3ad07f' : '#55e597';
      g.fillRect(x, y, 1, 1);
    }
  },
});
registerScreen('gpt_alert', {
  bg: '#030806', size: 16, draw(g) {
    g.save(); g.scale(16 / 12, 16 / 12); SCREENS.gpt.draw(g); g.restore();
    g.fillStyle = '#020403'; g.fillRect(5, 4, 6, 8);
    g.fillStyle = '#ecfff4'; g.fillRect(6, 5, 1.5, 4); g.fillRect(8.5, 5, 1.5, 4); g.fillRect(6, 10, 1.5, 1.2); g.fillRect(8.5, 10, 1.5, 1.2);
  },
});
registerScreen('alert', { bg: '#030806', size: 16, draw(g) { g.fillStyle = '#ecfff4'; g.fillRect(4, 3, 3, 7); g.fillRect(9, 3, 3, 7); g.fillRect(4, 11, 3, 2); g.fillRect(9, 11, 3, 2); } });
registerScreen('question', { bg: '#030806', size: 16, draw(g) { g.fillStyle = '#7af2b4'; [[5, 3, 6, 2], [10, 4, 2, 3], [8, 7, 3, 2], [7, 9, 2, 2], [7, 12, 2, 2], [4, 4, 2, 2]].forEach((r) => g.fillRect(...r)); } });
// generic eyes (colour param): two tall blocks
const eyes = (col, h = 4, y = 6) => ({ bg: '#05070a', size: 16, draw(g) { g.fillStyle = col; g.fillRect(4, y, 3, h); g.fillRect(9, y, 3, h); } });
registerScreen('eyes_green', eyes('#7af2b4'));
registerScreen('eyes_blink', eyes('#7af2b4', 1, 8));
registerScreen('eyes_happy', { bg: '#05070a', size: 16, draw(g) { g.fillStyle = '#7af2b4'; [[4, 7, 1, 1], [5, 6, 2, 1], [7, 7, 1, 1], [9, 7, 1, 1], [10, 6, 2, 1], [12, 7, 1, 1]].forEach((r) => g.fillRect(r[0], r[1], r[2], r[3])); } });
registerScreen('eyes_amber', eyes('#ffb43a'));
registerScreen('eyes_blue', eyes('#7fb6ff'));
// DeepSeek in the reference: two tall saturated-blue bars on a dark navy screen
registerScreen('ds_eyes', { bg: '#080c18', size: 16, draw(g) { g.fillStyle = '#2f7dff'; g.fillRect(4.5, 5, 2, 5); g.fillRect(9.5, 5, 2, 5); g.fillStyle = '#7fb4ff'; g.fillRect(4.5, 5, 2, 1); g.fillRect(9.5, 5, 2, 1); } });
registerScreen('ds_blink', { bg: '#080c18', size: 16, draw(g) { g.fillStyle = '#2f7dff'; g.fillRect(4.5, 8, 2, 1); g.fillRect(9.5, 8, 2, 1); } });
registerScreen('claude_blink', { bg: '#05070a', size: 16, draw(g) { g.fillStyle = '#ffb43a'; g.fillRect(4, 9, 3, 1); g.fillRect(9, 9, 3, 1); } });
// rainbow tile grid (Gemini's screen in the reference: 6×5 soft pastel cells, diagonal hue sweep)
registerScreen('rainbow', {
  bg: '#000', size: 24, draw(g, w, h) {
    const cols = ['#ff5a6e', '#ff9c3a', '#ffe14a', '#55dd66', '#4aa8ff', '#b06bff', '#ff5ad2'];
    const cw = 4, ch = 4.8;
    for (let j = 0; j < 5; j++) for (let i = 0; i < 6; i++) {
      g.fillStyle = cols[(i + j * 2 + 7) % 7];
      g.fillRect(Math.round(i * cw), Math.round(j * ch), cw, Math.ceil(ch));
    }
  },
});
// Gemini mark: a four-point sparkle with a blue->violet->rose gradient
registerScreen('gemini', {
  bg: '#06060c', size: 16, draw(g) {
    for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) {
      const dx = Math.abs(x + 0.5 - 8), dy = Math.abs(y + 0.5 - 8);
      const s = Math.pow(dx / 7, 0.55) + Math.pow(dy / 7, 0.55);
      if (s > 1.08) continue;
      const k = (x + y) / 30;
      g.fillStyle = mixC(mixC('#4b8dff', '#9b6bff', Math.min(1, k * 1.6)), '#ff6b8f', Math.max(0, k - 0.6) * 2);
      g.fillRect(x, y, 1, 1);
    }
  },
});
// whale (our drawing of the DeepSeek mark): side-view whale, tail up-left, eye dot
registerScreen('whale', {
  bg: '#03060c', size: 16, draw(g) {
    const B = '#5a8dff', D = '#3d6be8', W = '#e9f1ff';
    const rows = [
      '................',
      '................',
      '.B..............',
      '.BB.............',
      '..BB....BBBBB...',
      '...BB.BBBBBBBBB.',
      '....BBBBBBBBBBBB',
      '....BBBBBBBBBWBB',
      '.....BBBBBBBBBBB',
      '.....DBBBBBBBBBD',
      '......DBBBBBBBD.',
      '.......DDDDDDD..',
      '................',
    ];
    rows.forEach((r, y) => [...r].forEach((c, x) => { if (c !== '.') { g.fillStyle = c === 'B' ? B : c === 'D' ? D : W; g.fillRect(x, y + 1, 1, 1); } }));
  },
});
registerScreen('x', { bg: '#050505', size: 16, draw(g) { g.fillStyle = '#f2f2f2'; for (let i = 0; i < 10; i++) { g.fillRect(3 + i, 3 + i, 2, 1); g.fillRect(11 - i, 3 + i, 2, 1); } } });
registerScreen('heart', { bg: '#060304', size: 16, draw(g) { g.fillStyle = '#ff4d6d'; ['..XX...XX..', '.XXXX.XXXX.', 'XXXXXXXXXXX', 'XXXXXXXXXXX', '.XXXXXXXXX.', '..XXXXXXX..', '...XXXXX...', '....XXX....', '.....X.....'].forEach((r, y) => [...r].forEach((c, x) => c === 'X' && g.fillRect(x + 2, y + 4, 1, 1))); } });
registerScreen('off', { bg: '#020303', size: 16, draw() {} });
registerScreen('check', { bg: '#030806', size: 16, draw(g) { g.fillStyle = '#7af2b4'; [[3, 8], [4, 9], [5, 10], [6, 11], [7, 10], [8, 9], [9, 8], [10, 7], [11, 6], [12, 5]].forEach(([x, y]) => g.fillRect(x, y, 2, 2)); } });

/** Paint a named screen into a canvas (size from the def). Returns the canvas. */
export function paintScreen(name, t = 0) {
  const def = SCREENS[name] || SCREENS.off;
  const n = def.size || 16;
  const c = document.createElement('canvas'); c.width = n; c.height = n;
  const g = c.getContext('2d');
  g.fillStyle = def.bg || '#000'; g.fillRect(0, 0, n, n);
  def.draw(g, n, n, t);
  return c;
}

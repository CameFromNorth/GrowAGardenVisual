// 2D chess-board cutaway kit (owned by the 2D lead). Pure canvas-2D, deterministic, a pure function of shot-local time.
//
// Look (matched to the reference cutaways): grey/charcoal squares lit by a spotlight that follows the subject (cam lx, ly, lr; teal grade), bloom, grain, thin gold frame, black
// surround with drifting dust/sparkles, slight perspective (top edge narrower) + slow in-plane rotation, flat icon pieces
// (white with thick black outline / charcoal black), glowing square highlights, laser-glow arrows that draw on, rings,
// piece slides (ease-in-out), captures with a sparkle, zoom/pan camera, piece lift + slam with gold shockwave + debris.
//
// A shot is a small data script:
//   import { boardShot, sq } from '../kit/board2d.js';
//   export default boardShot({ id: 's05', start: 2.133, box: 'early', fen: '...',
//     clip: (t) => ({ x, y, w, h }) | null,            // design-px region the board image is confined to (null = picture box)
//     cam: [ { t, cx, cy, size, rot, tilt, ease } ],    // board units (a8 corner = 0,0; 1 square = 1); size = squares across the view width
//     events: [ ... ] });                               // times in ABSOLUTE film seconds (converted with `start`)
// Events (all optional fields have defaults):
//   { type:'move', t, from:'c4', to:'d4', dur:0.25 }                    slide (captures whatever stands on `to` on arrival)
//   { type:'hl', sq:'e2', color:'cyan'|'dimcyan'|'amber'|'orange'|'brown'|'red'|'kingbox'|'tealdark', t, off, fade:0.08 }
//   { type:'arrow', from, to, color:'red'|'yellow', t, dur:0.45, off }  laser arrow drawing on from `from` to `to`
//   { type:'ring', sq, color:'red'|'cyan', t, off, pulse:true }
//   { type:'punish', sq, t }                                            red flash beat: hot glow + expanding ring + sparks
//   { type:'diag', from, to, color:'cyan', t, dur:0.3, settle:0.5, alpha, keys:[[absT,mult]..], off }  soft light beam along a diagonal
//   { type:'lift', sq, to, t, up:[t0,t1], hover:[t1,t2], slam:t3, scale:1.5, height:1.15 }  lifts, hovers above `to`, slams with overshoot
//   { type:'shatter', sq, t }                                           piece on sq bursts into dark shards (at the slam)
//   { type:'shock', sq, t, color:'gold' }                               expanding ring + sparks + camera shake
//   { type:'remove', sq, t }                                            piece disappears (no effect)
// The module returned by boardShot() is a regular engine shot (empty 3D scene, all drawing in overlay()) and also exposes
// `drawFrame(g, tl, rectPx)` so a 3D shot can dissolve into the board's first frame.

// ------------------------------------------------------------------ math helpers
const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
const lerp = (a, b, k) => a + (b - a) * k;
const easeIO = (x) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);
const easeOut = (x) => 1 - Math.pow(1 - x, 3);
const easeIn = (x) => x * x * x;
const smooth = (x) => x * x * (3 - 2 * x);
function hash(n) { const s = Math.sin(n * 127.1 + 311.7) * 43758.5453; return s - Math.floor(s); }

/** 'e2' -> board coords of the square's centre (a8 top-left corner = 0,0). */
export function sq(name) {
  const f = name.charCodeAt(0) - 97, r = parseInt(name[1], 10);
  return { x: f + 0.5, y: 8 - r + 0.5 };
}
export function parseFEN(fen) {
  const rows = fen.split(' ')[0].split('/');
  const out = {};
  rows.forEach((row, ri) => {
    let f = 0;
    for (const ch of row) {
      if (/\d/.test(ch)) f += +ch;
      else { out[String.fromCharCode(97 + f) + (8 - ri)] = ch; f++; }
    }
  });
  return out;
}

// ------------------------------------------------------------------ colours (sampled from the reference frames)
export const COLORS = {
  light: '#B9B7AF', lightSpot: '#E6E5DC', dark: '#36373C', darkSpot: '#4A4B51',
  frameDark: '#5E4824', frameMid: '#B8862E', frameLight: '#F0C560',
  cyan: '#25BFB2', cyanGlow: '#3FF2E2', amber: '#F8A42A', amberEdge: '#D9871E', orange: '#E9862A',
  red: '#F21B0A', redGlow: '#FF3A1A', yellow: '#FFDC1E', yellowGlow: '#FF9A10', gold: '#FFC93C',
  whitePiece: '#FFFFFF', whiteLine: '#111214', blackPiece: '#2B2C33', blackLine: '#0E0F12', blackDetail: '#676A76',
};

// ------------------------------------------------------------------ piece glyphs (our own vector designs, 100×100 box, base at y≈88)
function rr(p, x, y, w, h, r) { p.roundRect(x, y, w, h, r); }
const GLYPH = {
  p(p) { rr(p, 25, 76, 50, 12, 4); p.moveTo(31, 77); p.bezierCurveTo(34, 64, 40, 58, 42, 50); p.lineTo(58, 50); p.bezierCurveTo(60, 58, 66, 64, 69, 77); p.closePath(); rr(p, 35, 44, 30, 9, 4.5); p.moveTo(63, 31); p.arc(50, 31, 13, 0, Math.PI * 2); },
  r(p) {
    rr(p, 20, 77, 60, 11, 3); rr(p, 26, 68, 48, 10, 2);
    p.moveTo(33, 69); p.lineTo(35, 42); p.lineTo(65, 42); p.lineTo(67, 69); p.closePath();
    rr(p, 27, 33, 46, 10, 2);
    p.moveTo(27, 35); p.lineTo(27, 14); p.lineTo(37, 14); p.lineTo(37, 21); p.lineTo(45, 21); p.lineTo(45, 14); p.lineTo(55, 14); p.lineTo(55, 21); p.lineTo(63, 21); p.lineTo(63, 14); p.lineTo(73, 14); p.lineTo(73, 35); p.closePath();
  },
  b(p) {
    rr(p, 22, 78, 56, 10, 4);
    p.moveTo(35, 79); p.bezierCurveTo(38, 71, 42, 67, 42, 62); p.lineTo(58, 62); p.bezierCurveTo(58, 67, 62, 71, 65, 79); p.closePath();
    rr(p, 35, 55, 30, 9, 4.5);
    p.moveTo(50, 15); p.bezierCurveTo(35, 26, 29, 38, 33, 47); p.bezierCurveTo(35, 53, 42, 57, 50, 57); p.bezierCurveTo(58, 57, 65, 53, 67, 47); p.bezierCurveTo(71, 38, 65, 26, 50, 15); p.closePath();
    p.moveTo(56, 11); p.arc(50, 11, 6, 0, Math.PI * 2);
  },
  n(p) {
    rr(p, 22, 78, 58, 10, 3);
    p.moveTo(32, 79);
    p.bezierCurveTo(31, 68, 38, 60, 47, 53);      // chest up to the throat
    p.bezierCurveTo(40, 53, 33, 58, 26, 60);      // under the jaw
    p.bezierCurveTo(19, 62, 14, 56, 17, 50);      // muzzle
    p.bezierCurveTo(21, 42, 29, 34, 34, 27);      // nose bridge
    p.lineTo(35, 15); p.lineTo(43, 21);           // ear
    p.bezierCurveTo(60, 19, 74, 32, 77, 50);      // crown and mane
    p.bezierCurveTo(79, 63, 76, 72, 74, 79);
    p.closePath();
  },
  q(p) {
    rr(p, 20, 78, 60, 10, 3);
    p.moveTo(25, 79); p.lineTo(20, 34); p.lineTo(35, 55); p.lineTo(35, 28); p.lineTo(46, 52); p.lineTo(50, 23); p.lineTo(54, 52); p.lineTo(65, 28); p.lineTo(65, 55); p.lineTo(80, 34); p.lineTo(75, 79); p.closePath();
    for (const [x, y] of [[20, 30], [35, 24], [50, 18], [65, 24], [80, 30]]) { p.moveTo(x + 5.5, y); p.arc(x, y, 5.5, 0, Math.PI * 2); }
  },
  k(p) {
    rr(p, 20, 78, 60, 10, 3);
    p.moveTo(27, 79); p.bezierCurveTo(14, 66, 15, 46, 31, 43); p.bezierCurveTo(40, 42, 46, 49, 50, 58); p.bezierCurveTo(54, 49, 60, 42, 69, 43); p.bezierCurveTo(85, 46, 86, 66, 73, 79); p.closePath();
    p.moveTo(43, 58); p.bezierCurveTo(43, 46, 45, 38, 50, 33); p.bezierCurveTo(55, 38, 57, 46, 57, 58); p.closePath();
    p.rect(46.5, 9, 7, 24); p.rect(40, 15, 20, 7);
  },
};
// interior detail strokes (drawn in the outline colour on white pieces, a light grey on black pieces)
const DETAIL = {
  p: [], r: [[34, 42, 66, 42], [33, 68, 67, 68]],
  b: [[56, 30, 46, 42], [34, 63, 66, 63]],
  n: [['eye', 34, 34, 2.6], ['curve', 46, 24, 64, 40, 58, 66]],
  q: [[24, 70, 76, 70]],
  k: [[24, 70, 76, 70]],
};
const pathCache = new Map();
function glyphPath(type) {
  let p = pathCache.get(type);
  if (!p) { p = new Path2D(); GLYPH[type](p); pathCache.set(type, p); }
  return p;
}
/** Draw a piece glyph (FEN char) centred on (0,0) with the square size `size` px (current transform applies). */
export function drawPiece(g, ch, size, opts = {}) {
  const type = ch.toLowerCase(), white = ch === ch.toUpperCase();
  const k = (size * (opts.scale ?? 0.97)) / 100;
  const P = glyphPath(type);
  g.save();
  g.scale(k, k);
  g.translate(-50, -52);
  g.lineJoin = 'round'; g.lineCap = 'round';
  const line = white ? COLORS.whiteLine : COLORS.blackLine;
  // soft drop shadow + outline silhouette (stroke under fill gives a clean outer outline only)
  if (opts.shadow !== false) {
    g.shadowColor = 'rgba(0,0,0,0.55)'; g.shadowBlur = 6 * k * (opts.shadowScale ?? 1); g.shadowOffsetX = 1.5 * k; g.shadowOffsetY = 3.5 * k;
  }
  g.strokeStyle = line; g.lineWidth = white ? 9 : 8;
  g.stroke(P);
  g.shadowColor = 'transparent';
  g.fillStyle = opts.fill || (white ? COLORS.whitePiece : COLORS.blackPiece);
  g.fill(P, 'nonzero');
  if (!white) { // black pieces: a faint lighter rim just inside the outline, like the reference set
    g.save(); g.clip(P); g.strokeStyle = 'rgba(120,124,138,0.55)'; g.lineWidth = 3; g.stroke(P); g.restore();
  }
  g.strokeStyle = white ? line : COLORS.blackDetail;
  g.lineWidth = white ? 3.6 : 3.2;
  for (const d of DETAIL[type]) {
    g.beginPath();
    if (d[0] === 'eye') { g.fillStyle = white ? line : COLORS.blackDetail; g.arc(d[1], d[2], d[3], 0, Math.PI * 2); g.fill(); continue; }
    if (d[0] === 'curve') { g.moveTo(d[1], d[2]); g.quadraticCurveTo(d[3], d[4], d[5], d[6]); g.stroke(); continue; }
    g.moveTo(d[0], d[1]); g.lineTo(d[2], d[3]); g.stroke();
  }
  g.restore();
}

// ------------------------------------------------------------------ camera
// light fields per key: lx, ly = lit spot centre (board units, default the camera centre), lr = spot radius in squares
// (default 0.62 × size), teal = 0..1 amount of the darker teal corner grade.
const lightDefaults = (k) => ({ lx: k.lx ?? k.cx, ly: k.ly ?? k.cy, lr: k.lr ?? 0.62 * k.size, teal: k.teal ?? 0 });
function camAt(keys, t) {
  if (t <= keys[0].t) return { ...keys[0], ...lightDefaults(keys[0]) };
  for (let i = 1; i < keys.length; i++) {
    const a0 = keys[i - 1], b0 = keys[i];
    if (t <= b0.t) {
      const a = { ...a0, ...lightDefaults(a0) }, b = { ...b0, ...lightDefaults(b0) };
      const e = b.ease === 'out' ? easeOut : b.ease === 'in' ? easeIn : b.ease === 'linear' ? (x) => x : easeIO;
      const k = e((t - a.t) / (b.t - a.t || 1));
      const o = {};
      for (const f of ['cx', 'cy', 'size', 'rot', 'tilt', 'lx', 'ly', 'lr', 'teal']) o[f] = lerp(a[f] ?? 0, b[f] ?? a[f] ?? 0, k);
      // zoom interpolates in log space (constant perceived speed)
      o.size = Math.exp(lerp(Math.log(a.size), Math.log(b.size), k));
      return o;
    }
  }
  const z = keys[keys.length - 1];
  return { ...z, ...lightDefaults(z) };
}

// ------------------------------------------------------------------ board state at time t (pure)
function stateAt(spec, t) {
  const pos = { ...spec.pieces };
  const moving = [], ghosts = [];
  for (const e of spec.moves) {
    if (t < e.t) continue;
    const dur = e.dur ?? 0.25;
    const p = clamp((t - e.t) / dur);
    const ch = pos[e.from] ?? e.piece;
    if (p >= 1) {
      if (pos[e.to] && pos[e.to] !== ch) ghosts.push({ sq: e.to, ch: pos[e.to], t0: e.t + dur });
      delete pos[e.from]; pos[e.to] = ch;
    } else {
      delete pos[e.from];
      const a = sq(e.from), b = sq(e.to), k = easeIO(p);
      moving.push({ ch, x: lerp(a.x, b.x, k), y: lerp(a.y, b.y, k), to: e.to });
    }
  }
  for (const e of spec.removes) if (t >= e.t) delete pos[e.sq];
  return { pos, moving, ghosts };
}

// ------------------------------------------------------------------ highlight / effect drawing in board space (1 unit = 1 square)
function hlAlpha(e, t) {
  const fade = e.fade ?? 0.08;
  if (t < e.t) return 0;
  let a = clamp((t - e.t) / fade);
  if (e.off != null) a *= 1 - clamp((t - e.off) / (e.fadeOut ?? 0.15));
  return a * (e.alpha ?? 1);
}
function drawHighlight(g, e, a, t, U) {
  const c = sq(e.sq), x = c.x - 0.5, y = c.y - 0.5;
  g.save();
  g.globalAlpha = a;
  switch (e.color) {
    case 'cyan':
      g.shadowColor = COLORS.cyanGlow; g.shadowBlur = 0.35 * U;
      g.fillStyle = COLORS.cyan; g.fillRect(x, y, 1, 1);
      g.shadowBlur = 0; g.fillStyle = 'rgba(160,255,245,0.18)'; g.fillRect(x + 0.06, y + 0.06, 0.88, 0.88);
      break;
    case 'dimcyan': g.fillStyle = 'rgba(28,140,130,0.78)'; g.fillRect(x, y, 1, 1); break;
    case 'tealdark': g.fillStyle = 'rgba(16,92,86,0.85)'; g.fillRect(x, y, 1, 1); break;
    case 'amber':
      g.shadowColor = 'rgba(255,170,40,0.9)'; g.shadowBlur = 0.3 * U;
      g.fillStyle = COLORS.amber; g.fillRect(x, y, 1, 1);
      g.shadowBlur = 0; g.strokeStyle = COLORS.amberEdge; g.lineWidth = 0.05; g.strokeRect(x + 0.05, y + 0.05, 0.9, 0.9);
      g.strokeStyle = 'rgba(255,230,150,0.9)'; g.lineWidth = 0.02; g.strokeRect(x + 0.015, y + 0.015, 0.97, 0.97);
      break;
    case 'orange': g.fillStyle = COLORS.orange; g.fillRect(x, y, 1, 1); break;
    case 'brown': g.fillStyle = 'rgba(120,82,40,0.9)'; g.fillRect(x, y, 1, 1); break;
    case 'red':
      g.shadowColor = COLORS.redGlow; g.shadowBlur = 0.3 * U;
      g.fillStyle = COLORS.red; g.fillRect(x, y, 1, 1);
      break;
    case 'darkred': g.fillStyle = 'rgba(170,30,30,0.85)'; g.fillRect(x, y, 1, 1); break;
    case 'kingbox': {
      const pulse = 0.85 + 0.15 * Math.sin((t - e.t) * 6);
      g.fillStyle = 'rgba(110,235,245,0.55)'; g.fillRect(x, y, 1, 1);
      g.shadowColor = COLORS.cyanGlow; g.shadowBlur = 0.45 * U * pulse;
      g.strokeStyle = '#8FFBFF'; g.lineWidth = 0.055; g.strokeRect(x + 0.03, y + 0.03, 0.94, 0.94);
      g.shadowBlur = 0.15 * U; g.strokeStyle = '#E8FFFF'; g.lineWidth = 0.02; g.strokeRect(x + 0.03, y + 0.03, 0.94, 0.94);
      break;
    }
  }
  g.restore();
}

function arrowGeom(e) { const a = sq(e.from), b = sq(e.to); return { a, b, L: Math.hypot(b.x - a.x, b.y - a.y), ang: Math.atan2(b.y - a.y, b.x - a.x) }; }
function drawArrow(g, e, t, U) {
  if (t < e.t) return;
  const dur = e.dur ?? 0.45;
  const p = easeOut(clamp((t - e.t) / dur));
  let a = 1; if (e.off != null) a = 1 - clamp((t - e.off) / 0.15);
  if (a <= 0) return;
  const geo = arrowGeom(e);
  const ext = e.startExt ?? 0;
  const A = { x: geo.a.x - Math.cos(geo.ang) * ext, y: geo.a.y - Math.sin(geo.ang) * ext };
  const L = geo.L + ext, ang = geo.ang;
  const red = e.color === 'red';
  const head = red ? 0.32 : 0.3, hw = red ? 0.17 : 0.17, sw = red ? 0.075 : 0.075;
  const tip = Math.max(0.001, L * p - (e.endInset ?? 0.12));
  g.save();
  g.globalAlpha = a;
  g.translate(A.x, A.y); g.rotate(ang);
  const shaftEnd = Math.max(0, tip - head * 0.85);
  const col = red ? '#FF1A0A' : COLORS.yellow, glow = red ? 'rgba(255,40,20,0.95)' : 'rgba(255,150,20,0.95)';
  // outer laser glow
  for (const [bl, al] of [[0.5, 0.6], [0.2, 0.9]]) {
    g.shadowColor = glow; g.shadowBlur = bl * U;
    g.fillStyle = col; g.globalAlpha = a * al;
    g.fillRect(0, -sw / 2, shaftEnd, sw);
  }
  g.globalAlpha = a;
  g.shadowBlur = 0.12 * U;
  g.fillStyle = col;
  g.fillRect(0, -sw / 2, shaftEnd + 0.01, sw);
  if (red) { g.shadowBlur = 0; g.fillStyle = 'rgba(255,190,170,0.85)'; g.fillRect(0, -sw * 0.18, shaftEnd, sw * 0.36); }
  // head
  if (p > 0.15) {
    g.shadowColor = glow; g.shadowBlur = 0.35 * U;
    g.fillStyle = col;
    g.beginPath(); g.moveTo(tip, 0); g.lineTo(tip - head, -hw); g.lineTo(tip - head, hw); g.closePath(); g.fill();
    if (!red) { // hot orange glow at the tip
      const gr = g.createRadialGradient(tip, 0, 0, tip, 0, 0.45);
      gr.addColorStop(0, 'rgba(255,130,20,0.75)'); gr.addColorStop(1, 'rgba(255,90,0,0)');
      g.shadowBlur = 0; g.fillStyle = gr; g.globalCompositeOperation = 'lighter'; g.fillRect(tip - 0.45, -0.45, 0.9, 0.9);
    }
  }
  g.restore();
}

function drawRing(g, e, t, U) {
  if (t < e.t) return;
  let a = clamp((t - e.t) / 0.1) * (e.alpha ?? 1); if (e.off != null) a *= 1 - clamp((t - e.off) / 0.15);
  if (a <= 0) return;
  const c = sq(e.sq);
  const red = (e.color || 'red') === 'red';
  const ph = (t - e.t);
  const r = 0.36 + (e.pulse === false ? 0 : 0.03 * Math.sin(ph * 7));
  g.save();
  g.globalAlpha = a;
  // inner radial glow
  const gr = g.createRadialGradient(c.x, c.y, 0, c.x, c.y, 0.5);
  gr.addColorStop(0, red ? 'rgba(255,60,40,0.55)' : 'rgba(80,255,240,0.45)'); gr.addColorStop(1, 'rgba(255,0,0,0)');
  g.fillStyle = gr; g.fillRect(c.x - 0.5, c.y - 0.5, 1, 1);
  g.shadowColor = red ? COLORS.redGlow : COLORS.cyanGlow; g.shadowBlur = 0.25 * U;
  g.strokeStyle = red ? '#FF4A2A' : '#7FFFF4'; g.lineWidth = 0.06;
  g.beginPath(); g.arc(c.x, c.y, r, 0, Math.PI * 2); g.stroke();
  g.lineWidth = 0.02; g.globalAlpha = a * 0.6;
  g.beginPath(); g.arc(c.x, c.y, r * 0.72, 0, Math.PI * 2); g.stroke();
  g.restore();
}

// piecewise-linear multiplier from [[t, a], ...] (shot-local times)
function keyed(keys, t) {
  if (!keys || !keys.length) return 1;
  if (t <= keys[0][0]) return keys[0][1];
  for (let i = 1; i < keys.length; i++) if (t <= keys[i][0]) {
    const [t0, a0] = keys[i - 1], [t1, a1] = keys[i];
    return lerp(a0, a1, smooth(clamp((t - t0) / (t1 - t0 || 1))));
  }
  return keys[keys.length - 1][1];
}
// a soft light beam along a diagonal: wide low-opacity glow over the diagonal's squares + a brighter thin core.
// Draws on from `from` toward `to` over `dur` (0.3 s), peaks, then settles to `settle` (0.5) of full strength.
// `alpha` scales it; `keys` [[absT, mult], ...] dims / pulses it over time.
function drawDiag(g, e, t, U) {
  if (t < e.t) return;
  const dt = t - e.t, dur = e.dur ?? 0.3;
  const p = easeOut(clamp(dt / dur));
  const settle = e.settle ?? 0.5;
  let a = dt < dur ? 1 : lerp(1, settle, smooth(clamp((dt - dur) / 0.7)));
  if (e.off != null) a *= 1 - clamp((t - e.off) / 0.2);
  a *= (e.alpha ?? 1) * keyed(e.keys, t);
  if (a <= 0.002) return;
  const A = sq(e.from), B = sq(e.to);
  const x1 = lerp(A.x, B.x, p), y1 = lerp(A.y, B.y, p);
  const gold = e.color === 'gold';
  const rgb = gold ? '255,200,80' : '70,240,230';
  g.save();
  g.globalCompositeOperation = 'lighter';
  g.lineCap = 'round';
  // the beam is strongest at the bishop and a little softer toward the head
  // soft profile without blur filters (cheap): many additive strokes of growing width -> smooth falloff to the edges
  const beamGrad = (alpha) => {
    const gr = g.createLinearGradient(A.x, A.y, x1 + 1e-4, y1 + 1e-4);
    gr.addColorStop(0, `rgba(${rgb},${alpha})`); gr.addColorStop(0.85, `rgba(${rgb},${alpha * 0.8})`); gr.addColorStop(1, `rgba(${rgb},${alpha * 0.45})`);
    return gr;
  };
  const N = 12;
  for (let i = 1; i <= N; i++) {
    const w = 1.1 * (i / N) ** 1.6;
    g.strokeStyle = beamGrad(0.042 * a); g.lineWidth = w;
    g.beginPath(); g.moveTo(A.x, A.y); g.lineTo(x1, y1); g.stroke();
  }
  g.shadowBlur = 0;
  const core = gold ? '255,240,200' : '215,255,252';
  const cg = g.createLinearGradient(A.x, A.y, x1 + 1e-4, y1 + 1e-4);
  cg.addColorStop(0, `rgba(${core},${0.24 * a})`); cg.addColorStop(1, `rgba(${core},${0.12 * a})`);
  g.strokeStyle = cg; g.lineWidth = 0.022; g.beginPath(); g.moveTo(A.x, A.y); g.lineTo(x1, y1); g.stroke();
  // travelling head while drawing on
  if (dt < dur + 0.15) {
    const h = (1 - clamp((dt - dur) / 0.15)) * a;
    const hg = g.createRadialGradient(x1, y1, 0, x1, y1, 0.45);
    hg.addColorStop(0, `rgba(${core},${0.7 * h})`); hg.addColorStop(1, `rgba(${rgb},0)`);
    g.fillStyle = hg; g.fillRect(x1 - 0.45, y1 - 0.45, 0.9, 0.9);
  }
  g.restore();
}

function drawPunish(g, e, t, U) {
  // red flash beat on a square: solid red square (drawn as hl), hot white/red bloom, expanding ring, sparks
  if (t < e.t) return;
  const dt = t - e.t;
  const c = sq(e.sq);
  g.save();
  g.globalCompositeOperation = 'lighter';
  const hot = Math.max(0, 1 - dt / 1.0);
  const gr = g.createRadialGradient(c.x, c.y, 0, c.x, c.y, 1.6);
  gr.addColorStop(0, `rgba(255,225,215,${0.9 * hot})`); gr.addColorStop(0.35, `rgba(255,70,50,${0.45 * hot})`); gr.addColorStop(1, 'rgba(255,0,0,0)');
  g.fillStyle = gr; g.fillRect(c.x - 1.6, c.y - 1.6, 3.2, 3.2);
  g.globalCompositeOperation = 'source-over';
  // two expanding rings
  for (const [d0, sp] of [[0, 1], [0.12, 0.8]]) {
    const q = dt - d0; if (q < 0) continue;
    const r = 0.45 + easeOut(clamp(q / 0.7)) * 0.9 * sp;
    const a = 1 - clamp(q / 0.75);
    if (a <= 0) continue;
    g.globalAlpha = a;
    g.shadowColor = 'rgba(255,40,30,1)'; g.shadowBlur = 0.3 * U;
    g.strokeStyle = 'rgba(255,90,70,1)'; g.lineWidth = 0.05;
    g.beginPath(); g.arc(c.x, c.y, r, 0, Math.PI * 2); g.stroke();
  }
  // sparks
  g.shadowBlur = 0.08 * U; g.shadowColor = 'rgba(255,255,255,1)';
  for (let i = 0; i < 18; i++) {
    const ang = hash(i + e.t * 13) * Math.PI * 2, sp = 0.8 + hash(i * 3.1) * 1.4;
    const q = dt * sp; const a = 1 - clamp(dt / (0.5 + hash(i * 7.7) * 0.5));
    if (a <= 0) continue;
    const r0 = 0.3 + q * 0.9, r1 = r0 + 0.06 + 0.05 * hash(i);
    g.globalAlpha = a; g.strokeStyle = '#FFF2E6'; g.lineWidth = 0.018;
    g.beginPath(); g.moveTo(c.x + Math.cos(ang) * r0, c.y + Math.sin(ang) * r0); g.lineTo(c.x + Math.cos(ang) * r1, c.y + Math.sin(ang) * r1); g.stroke();
  }
  g.restore();
}

function drawCaptureSparkle(g, gh, t, U) {
  const dt = t - gh.t0; if (dt < 0 || dt > 0.45) return;
  const c = sq(gh.sq);
  g.save();
  // the captured piece shrinks/fades out quickly under the arriving piece
  g.globalAlpha = 1 - clamp(dt / 0.12);
  if (g.globalAlpha > 0) { g.translate(c.x, c.y); g.scale((1 - dt * 2) / U, (1 - dt * 2) / U); drawPiece(g, gh.ch, U, { shadow: false }); }
  g.restore();
  g.save();
  g.globalCompositeOperation = 'lighter';
  for (let i = 0; i < 10; i++) {
    const ang = hash(i * 1.7 + gh.t0) * Math.PI * 2, r = 0.2 + dt * (1.2 + hash(i * 2.3));
    const a = (1 - dt / 0.45) * 0.9;
    g.fillStyle = `rgba(255,255,240,${a})`;
    g.beginPath(); g.arc(c.x + Math.cos(ang) * r, c.y + Math.sin(ang) * r, 0.025 + 0.02 * hash(i), 0, Math.PI * 2); g.fill();
  }
  g.restore();
}

// ------------------------------------------------------------------ the frame renderer
const canvases = new Map();
function scratch(key, w, h) {
  let c = canvases.get(key);
  if (!c) { c = document.createElement('canvas'); canvases.set(key, c); }
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  return c;
}

/**
 * Render the board cutaway for shot-local time t into `rect` (output px) of context `out`.
 * spec: normalised spec from boardShot(); opts: { scale (output px per design px), alpha }
 */
export function renderBoard(out, spec, t, rect, opts = {}) {
  const s = opts.scale ?? 1;
  const cam = camAt(spec.cam, t);
  // shake (from shock events)
  let shx = 0, shy = 0;
  for (const e of spec.shocks) {
    const dt = t - e.t;
    if (dt >= 0 && dt < 0.5) { const a = (1 - dt / 0.5) ** 2 * (e.shake ?? 22) * s; shx += a * (hash(Math.floor(t * 60) + 1) - 0.5) * 2; shy += a * (hash(Math.floor(t * 60) + 7) - 0.5) * 2; }
  }
  const Rw = Math.round(rect.w), Rh = Math.round(rect.h);
  const m = 0.14;
  const Fw = Math.round(Rw * (1 + 2 * m)), Fh = Math.round(Rh * (1 + 2 * m));
  const F = scratch('flat', Fw, Fh);
  const g = F.getContext('2d');
  g.setTransform(1, 0, 0, 1, 0, 0);
  g.clearRect(0, 0, Fw, Fh);
  const U = Rw / cam.size;                 // px per square (flat layer)
  const rot = (cam.rot * Math.PI) / 180;
  const k = cam.tilt ?? 0.1;
  // flat transform: board -> F
  g.translate(Fw / 2 + shx, Fh / 2 + shy);
  g.rotate(rot);
  g.scale(U, U);
  g.translate(-cam.cx, -cam.cy);

  // --- board frame, as in the reference: dark gap at the board edge, thin gold band, dark band, faint outer brown line,
  // then the black surround (the frame is lit by the same spot, see the falloff pass below)
  g.save();
  g.shadowColor = 'rgba(255,170,60,0.10)'; g.shadowBlur = 0.3 * U;
  g.fillStyle = '#000'; g.fillRect(-0.15, -0.15, 8.3, 8.3);
  g.restore();
  g.fillStyle = 'rgba(120,92,40,0.75)'; g.fillRect(-0.142, -0.142, 8.284, 8.284);   // outer thin line
  g.fillStyle = '#0A0907'; g.fillRect(-0.13, -0.13, 8.26, 8.26);                    // dark band
  const fg = g.createLinearGradient(-0.1, -0.1, 8.1, 8.1);
  fg.addColorStop(0, COLORS.frameMid); fg.addColorStop(0.3, COLORS.frameLight); fg.addColorStop(0.55, COLORS.frameDark);
  fg.addColorStop(0.8, COLORS.frameMid); fg.addColorStop(1, COLORS.frameLight);
  g.fillStyle = fg; g.fillRect(-0.1, -0.1, 8.2, 8.2);                               // gold band
  g.fillStyle = 'rgba(255,236,170,0.45)'; g.fillRect(-0.088, -0.088, 8.176, 0.012); g.fillRect(-0.088, -0.088, 0.012, 8.176); // bevel highlight
  g.fillStyle = '#0B0A08'; g.fillRect(-0.035, -0.035, 8.07, 8.07);                  // dark gap

  // --- squares lit by a spotlight that follows the subject (cam.lx/ly); values sampled from the reference:
  // bright grade: light squares ~250 at the spot falling to ~125 at its edge, dark squares blue-grey charcoal ~(84,86,96) -> (30,31,36);
  // teal corner grade (s18 from 22 s, s20, s22): light ~150 -> 100, dark (72,77,90) -> teal-tinted (30,37,39).
  const L = { x: cam.lx, y: cam.ly, r: Math.max(1.6, cam.lr) };
  const T = clamp(cam.teal ?? 0);
  const mix = (A, B) => `rgb(${A.map((v, i) => Math.round(lerp(v, B[i], T))).join(',')})`;
  const lightStops = [[0, [252, 252, 247], [156, 156, 150]], [0.22, [240, 239, 232], [146, 146, 140]], [0.5, [196, 195, 188], [126, 126, 120]],
    [0.78, [150, 149, 143], [108, 108, 103]], [1, [118, 117, 112], [92, 92, 88]]];
  const darkStops = [[0, [86, 88, 98], [74, 79, 92]], [0.35, [66, 67, 75], [52, 58, 66]], [0.7, [44, 45, 51], [38, 46, 49]], [1, [29, 30, 35], [28, 36, 38]]];
  const lightP = new Path2D(), darkP = new Path2D();
  for (let r = 0; r < 8; r++) for (let f = 0; f < 8; f++) ((r + f) % 2 === 0 ? lightP : darkP).rect(f, r, 1.002, 1.002);
  const lg = g.createRadialGradient(L.x, L.y, 0, L.x, L.y, L.r);
  for (const [o, A, B] of lightStops) lg.addColorStop(o, mix(A, B));
  g.fillStyle = lg; g.fill(lightP);
  const dg = g.createRadialGradient(L.x, L.y, 0, L.x, L.y, L.r);
  for (const [o, A, B] of darkStops) dg.addColorStop(o, mix(A, B));
  g.fillStyle = dg; g.fill(darkP);
  // beyond the spot radius everything (squares and frame) keeps falling off toward black
  const vg = g.createRadialGradient(L.x, L.y, L.r * 0.9, L.x, L.y, L.r * 2.4);
  vg.addColorStop(0, 'rgba(0,0,0,0)'); vg.addColorStop(1, 'rgba(0,0,0,0.72)');
  g.fillStyle = vg; g.fillRect(-0.2, -0.2, 8.4, 8.4);

  // --- highlights (in event order)
  for (const e of spec.hls) { const a = hlAlpha(e, t); if (a > 0) drawHighlight(g, e, a, t, U); }
  for (const e of spec.diags) drawDiag(g, e, t, U);
  for (const e of spec.punishes) drawPunish(g, e, t, U);
  for (const e of spec.rings) drawRing(g, e, t, U);

  // --- pieces
  const st = stateAt(spec, t);
  const lifted = new Set(spec.lifts.filter((l) => t >= (l.flip ? Math.min(l.flip[0], l.up[0]) : l.up[0])).map((l) => l.sq));
  const landed = new Set(spec.lifts.filter((l) => t >= l.slam).map((l) => l.to));
  const shattered = new Set(spec.shatters.filter((e) => t >= e.t).map((e) => e.sq));
  for (const [name, ch] of Object.entries(st.pos)) {
    if (lifted.has(name) || shattered.has(name)) continue;
    const c = sq(name);
    g.save(); g.translate(c.x, c.y); g.rotate(-rot * (spec.uprightPieces ? 1 : 0)); g.scale(1 / U, 1 / U);
    drawPiece(g, ch, U); g.restore();
  }
  for (const gh of st.ghosts) drawCaptureSparkle(g, gh, t, U);
  for (const mv of st.moving) {
    g.save(); g.translate(mv.x, mv.y); g.scale(1 / U, 1 / U); drawPiece(g, mv.ch, U, { shadowScale: 1.6 }); g.restore();
  }
  // a landed lifted piece is drawn on the board again
  for (const l of spec.lifts) if (t >= l.slam + LAND_OVERSHOOT) {
    const c = sq(l.to);
    g.save(); g.translate(c.x, c.y); g.scale(1 / U, 1 / U); drawPiece(g, l.ch, U); g.restore();
  }
  for (const e of spec.arrows) drawArrow(g, e, t, U);

  // --- composite: background, then perspective warp of the flat layer, then screen-space FX
  out.save();
  out.globalAlpha = opts.alpha ?? 1;
  out.beginPath(); out.rect(rect.x, rect.y, Rw, Rh); out.clip();
  out.fillStyle = '#000'; out.fillRect(rect.x, rect.y, Rw, Rh);
  const haze = out.createRadialGradient(rect.x + Rw * 0.5, rect.y + Rh * 0.45, 0, rect.x + Rw * 0.5, rect.y + Rh * 0.45, Math.max(Rw, Rh) * 0.75);
  haze.addColorStop(0, 'rgba(38,42,56,0.55)'); haze.addColorStop(1, 'rgba(0,0,0,0)');
  out.fillStyle = haze; out.fillRect(rect.x, rect.y, Rw, Rh);
  // keystone warp in horizontal strips: dest row d (rel. centre) <- source row v = d / (1 + k d / Rh), width / w
  const cy = Rh / 2, step = 2;
  out.imageSmoothingQuality = 'high';
  for (let y = 0; y < Rh; y += step) {
    const d = y - cy;
    const v = d / (1 + (k * d) / Rh);
    const w = 1 - (k * v) / Rh;
    const v2 = (d + step) / (1 + (k * (d + step)) / Rh);
    const sy = Fh / 2 + v, sh = Math.max(0.5, v2 - v);
    const dw = Fw / w;
    out.drawImage(F, 0, sy, Fw, sh + 0.6, rect.x + Rw / 2 - dw / 2, rect.y + y, dw, step + 0.6);
  }
  // projection board -> output px (used by screen-space effects)
  const project = (bx, by, lift = 0) => {
    const dx = bx - cam.cx, dy = by - cam.cy;
    const fx = (dx * Math.cos(rot) - dy * Math.sin(rot)) * U + shx, fy = (dx * Math.sin(rot) + dy * Math.cos(rot)) * U + shy;
    const w = 1 - (k * fy) / Rh;
    return { x: rect.x + Rw / 2 + fx / w, y: rect.y + cy + fy / w - lift, s: U / w };
  };
  // lifted pieces (scale up toward the camera, cyan glow) + slam
  for (const l of spec.lifts) drawLift(out, l, t, project, rot);
  for (const e of spec.shatters) drawShatter(out, e, t, project);
  for (const e of spec.shocks) drawShock(out, e, t, project);
  bloomPass(out, F, Fw, Fh, m, rect, Rw, Rh, opts.alpha ?? 1);
  drawDust(out, t, rect, s, spec.dust ?? 1);
  grainPass(out, rect, Rw, Rh, s, t);
  out.restore();
  return { cam, project };
}

// soft bloom on bright areas: 1/8-res copy of the (unwarped) board layer, keep only what is above ~0.72 luminance,
// blur at low res, screen it back (the keystone offset of a blurred glow is invisible, and we avoid reading the output)
function bloomPass(out, F, Fw, Fh, m, rect, Rw, Rh, alpha) {
  const d = 8, w = Math.max(4, Math.round(Rw / d)), h = Math.max(4, Math.round(Rh / d));
  const B = scratch('bloom', w, h); const b = B.getContext('2d', { willReadFrequently: true });
  b.setTransform(1, 0, 0, 1, 0, 0); b.clearRect(0, 0, w, h);
  b.imageSmoothingQuality = 'medium';
  b.fillStyle = '#000'; b.fillRect(0, 0, w, h);
  const ox = (Fw - Rw) / 2, oy = (Fh - Rh) / 2;
  b.drawImage(F, ox, oy, Rw, Rh, 0, 0, w, h);
  const img = b.getImageData(0, 0, w, h), p = img.data;
  for (let i = 0; i < p.length; i += 4) {
    const l = 0.3 * p[i] + 0.59 * p[i + 1] + 0.11 * p[i + 2];
    const k = clamp((l - 185) / 70);
    p[i] *= k; p[i + 1] *= k; p[i + 2] *= k;
  }
  b.putImageData(img, 0, 0);
  // blur at low resolution (cheap), then scale up onto the frame
  const B2 = scratch('bloom2', w, h), b2 = B2.getContext('2d');
  const B3 = scratch('bloom3', w, h), b3 = B3.getContext('2d');
  b2.setTransform(1, 0, 0, 1, 0, 0); b2.clearRect(0, 0, w, h); b2.filter = 'blur(2px)'; b2.drawImage(B, 0, 0); b2.filter = 'none';
  b3.setTransform(1, 0, 0, 1, 0, 0); b3.clearRect(0, 0, w, h); b3.filter = 'blur(5px)'; b3.drawImage(B, 0, 0); b3.filter = 'none';
  out.save();
  out.globalCompositeOperation = 'screen';
  out.imageSmoothingQuality = 'high';
  out.globalAlpha = 0.42 * alpha; out.drawImage(B2, rect.x, rect.y, Rw, Rh);
  out.globalAlpha = 0.3 * alpha; out.drawImage(B3, rect.x, rect.y, Rw, Rh);
  out.restore();
}

// faint film grain: a fixed noise tile, offset per frame (deterministic)
let GRAIN = null;
function grainPass(out, rect, Rw, Rh, s, t) {
  if (!GRAIN) {
    // signed noise stored as white / black pixels with small alpha, so plain source-over blending applies it (cheap)
    GRAIN = document.createElement('canvas'); GRAIN.width = GRAIN.height = 256;
    const c = GRAIN.getContext('2d'); const img = c.createImageData(256, 256);
    for (let i = 0; i < 256 * 256; i++) {
      const n = (hash(i * 0.731 + 5.1) + hash(i * 1.913 + 2.3) - 1);   // triangular, -1..1
      const v = n > 0 ? 255 : 0;
      img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = v; img.data[i * 4 + 3] = Math.round(Math.abs(n) * 255);
    }
    c.putImageData(img, 0, 0);
  }
  const f = Math.floor(t * 30 + 1000);
  const ox = Math.floor(hash(f * 1.37) * 256), oy = Math.floor(hash(f * 2.91) * 256);
  out.save();
  out.globalAlpha = 0.085;
  const pat = out.createPattern(GRAIN, 'repeat');
  const gs = Math.max(1, s * 1.5);
  pat.setTransform(new DOMMatrix([gs, 0, 0, gs, rect.x - ox * gs, rect.y - oy * gs]));
  out.fillStyle = pat; out.fillRect(rect.x, rect.y, Rw, Rh);
  out.restore();
}

// lift / hover / slam of a piece, matched to the reference knight: it rises off its square while drifting toward the
// target, hovers ABOVE the target's row (its base clear of the king, ~1.1 squares up on screen, ~1.5× square size), drops
// in on the slam and lands with a scale overshoot (≈1.25× → 1×) over LAND_OVERSHOOT s.
const LAND_OVERSHOOT = 0.16;
function drawLift(out, l, t, project, rot) {
  const t0 = l.flip ? Math.min(l.flip[0], l.up[0]) : l.up[0];
  if (t < t0 || t >= l.slam + LAND_OVERSHOOT) return;
  const a = sq(l.sq), b = sq(l.to);
  const mid = { x: lerp(a.x, b.x, 0.45), y: lerp(a.y, b.y, 0.45) - 0.3 };
  const S = l.scale ?? 1.5, H = l.height ?? 1.15;
  let x, y, sc, lift, aura;
  if (t < l.up[0]) { x = a.x; y = a.y; sc = 1; lift = 0; aura = 0.15; }
  else if (t < l.up[1]) { const p = easeOut(clamp((t - l.up[0]) / (l.up[1] - l.up[0]))); x = lerp(a.x, mid.x, p); y = lerp(a.y, mid.y, p); sc = lerp(1, S, p); lift = p; aura = 0.45; }
  else if (t < l.hover[1]) { const p = easeIO(clamp((t - l.hover[0]) / (l.hover[1] - l.hover[0]))); x = lerp(mid.x, b.x, p); y = lerp(mid.y, b.y, p); sc = S + 0.04 * Math.sin((t - l.hover[0]) * 9); lift = 1 - 0.06 * Math.sin(p * Math.PI); aura = 0.45; }
  else if (t < l.slam) { const p = easeIn(clamp((t - l.hover[1]) / (l.slam - l.hover[1]))); x = b.x; y = b.y; sc = lerp(S, 1.25, p); lift = 1 - p; aura = 0.45; }
  else { const p = easeOut(clamp((t - l.slam) / LAND_OVERSHOOT)); x = b.x; y = b.y; sc = lerp(1.25, 1, p); lift = 0; aura = 0.45 * (1 - p); }
  const P = project(x, y);
  const size = P.s * sc;
  out.save();
  out.translate(P.x, P.y - lift * H * P.s);
  out.rotate(rot * 0.4);
  // flip turn at the start (the piece spins once like a coin, as the reference knight does)
  if (l.flip && t >= l.flip[0] && t < l.flip[1]) out.scale(Math.cos(((t - l.flip[0]) / (l.flip[1] - l.flip[0])) * Math.PI * 2), 1);
  const gr = out.createRadialGradient(0, 0, size * 0.2, 0, 0, size * 0.95);
  gr.addColorStop(0, `rgba(60,240,230,${aura})`); gr.addColorStop(1, 'rgba(60,240,230,0)');
  out.fillStyle = gr; out.fillRect(-size, -size, 2 * size, 2 * size);
  out.shadowColor = 'rgba(70,250,240,0.9)'; out.shadowBlur = size * (t < l.up[0] ? 0.08 : 0.2);
  drawPiece(out, l.ch, size, { shadow: false });
  out.restore();
}

// the struck piece bursts into grey shards: big near the piece, flung out and up, gone within ~0.4 s
function drawShatter(out, e, t, project) {
  const dt = t - e.t; if (dt < 0 || dt > 0.5) return;
  const c = sq(e.sq); const P = project(c.x, c.y);
  out.save();
  for (let i = 0; i < 30; i++) {
    const ang = -Math.PI / 2 + (hash(i * 2.9 + 1) - 0.5) * Math.PI * 1.9;
    const near = hash(i * 7.1) < 0.55;                         // most shards stay close to the piece
    const sp = (near ? 0.6 + 0.9 * hash(i * 5.3) : 1.6 + 2.2 * hash(i * 5.3)) * P.s;
    const q = easeOut(clamp(dt / 0.45));
    const x = P.x + Math.cos(ang) * (0.25 * P.s + sp * q), y = P.y + Math.sin(ang) * (0.25 * P.s + sp * q) + 1.2 * P.s * dt * dt;
    const r = (near ? 0.09 + 0.1 * hash(i * 1.3) : 0.04 + 0.05 * hash(i * 1.3)) * P.s;
    const a = 1 - clamp((dt - 0.12) / (near ? 0.2 : 0.3));
    if (a <= 0) continue;
    out.save();
    out.globalAlpha = a;
    out.translate(x, y); out.rotate(dt * (5 + 9 * hash(i)) + i);
    out.fillStyle = i % 3 === 0 ? '#A3A7AE' : i % 3 === 1 ? '#5C6068' : '#7D818A';
    out.strokeStyle = 'rgba(235,238,245,0.7)'; out.lineWidth = Math.max(1, r * 0.1);
    out.beginPath(); out.moveTo(-r, -r * 0.4); out.lineTo(r * 0.7, -r * 0.8); out.lineTo(r, r * 0.5); out.lineTo(-r * 0.3, r * 0.7); out.closePath(); out.fill(); out.stroke();
    out.restore();
  }
  out.restore();
}

// impact: hot white-yellow flash at the centre (short), one thin gold ring racing out to ~2.6 squares and fading slowly,
// a second fainter ring, and a spray of small gold/white spark particles
function drawShock(out, e, t, project) {
  const dt = t - e.t; if (dt < 0 || dt > 1.0) return;
  const c = sq(e.sq); const P = project(c.x, c.y);
  out.save();
  out.globalCompositeOperation = 'lighter';
  const fl = Math.max(0, 1 - dt / 0.16);
  if (fl > 0) {
    const R = P.s * 0.95;
    const gr = out.createRadialGradient(P.x, P.y, 0, P.x, P.y, R);
    gr.addColorStop(0, `rgba(255,255,250,${fl})`); gr.addColorStop(0.3, `rgba(255,246,190,${0.85 * fl})`);
    gr.addColorStop(0.6, `rgba(255,200,80,${0.4 * fl})`); gr.addColorStop(1, 'rgba(255,170,40,0)');
    out.fillStyle = gr; out.fillRect(P.x - R, P.y - R, 2 * R, 2 * R);
  }
  for (const [d0, reach, w, life] of [[0, 2.6, 1, 0.85], [0.05, 1.7, 0.6, 0.5]]) {
    const q = dt - d0; if (q < 0) continue;
    const r = P.s * (0.45 + easeOut(clamp(q / 0.55)) * reach);
    const a = (1 - clamp(q / life)) ** 1.4;
    if (a <= 0) continue;
    out.globalAlpha = a;
    out.shadowColor = 'rgba(255,180,40,1)'; out.shadowBlur = P.s * 0.12;
    out.strokeStyle = '#F5B53A'; out.lineWidth = Math.max(1.5, P.s * 0.022 * w);
    out.beginPath(); out.arc(P.x, P.y, r, 0, Math.PI * 2); out.stroke();
    out.shadowBlur = 0; out.strokeStyle = 'rgba(255,240,190,0.8)'; out.lineWidth = Math.max(1, P.s * 0.007 * w);
    out.beginPath(); out.arc(P.x, P.y, r, 0, Math.PI * 2); out.stroke();
  }
  out.shadowBlur = 0;
  for (let i = 0; i < 70; i++) {
    const ang = hash(i * 3.3 + 9) * Math.PI * 2, sp = (0.9 + 2.2 * hash(i * 4.1)) * P.s;
    const life = 0.35 + 0.55 * hash(i * 6.2);
    const a = 1 - clamp(dt / life);
    if (a <= 0) continue;
    const rr = P.s * 0.35 + sp * easeOut(clamp(dt / 0.7));
    const x = P.x + Math.cos(ang) * rr, y = P.y + Math.sin(ang) * rr + 0.4 * P.s * dt * dt;
    out.globalAlpha = a * (0.6 + 0.4 * hash(i * 9.9));
    out.fillStyle = i % 3 ? '#FFD86A' : '#FFFFFF';
    const pr = Math.max(1.2, P.s * (0.008 + 0.01 * hash(i)));
    out.fillRect(x - pr, y - pr, 2 * pr, 2 * pr);
  }
  out.restore();
}

function drawDust(out, t, rect, s, amount) {
  out.save();
  out.globalCompositeOperation = 'lighter';
  const N = Math.round(70 * amount);
  for (let i = 0; i < N; i++) {
    const sp = 8 + 22 * hash(i * 9.1);
    const x = rect.x + ((hash(i * 1.3) * rect.w + t * sp * s * (hash(i * 2.2) - 0.4)) % rect.w + rect.w) % rect.w;
    const y = rect.y + ((hash(i * 4.7) * rect.h - t * sp * s * 0.6) % rect.h + rect.h) % rect.h;
    const tw = 0.5 + 0.5 * Math.sin(t * (1.5 + 3 * hash(i * 3.9)) + i);
    const big = hash(i * 8.3) > 0.88;
    const r = (big ? 2.2 + 2 * hash(i) : 0.8 + 1.2 * hash(i * 5.5)) * s;
    const a = (big ? 0.25 : 0.55) * tw;
    if (big) {
      const gr = out.createRadialGradient(x, y, 0, x, y, r * 3);
      gr.addColorStop(0, `rgba(255,255,245,${a})`); gr.addColorStop(1, 'rgba(255,255,245,0)');
      out.fillStyle = gr; out.fillRect(x - r * 3, y - r * 3, r * 6, r * 6);
    } else { out.fillStyle = `rgba(255,255,250,${a})`; out.beginPath(); out.arc(x, y, r, 0, Math.PI * 2); out.fill(); }
  }
  out.restore();
}

// ------------------------------------------------------------------ shot module factory
export const BOXES = { early: { x: 0, y: 326, w: 1080, h: 1288 }, late: { x: 0, y: 420, w: 1080, h: 1080 } };
/** The inner letterbox the reference uses for its board clips in the early (1288-tall) box. */
export const EARLY_CLIP = { x: 0, y: 510, w: 1080, h: 864 };

export function normaliseSpec(o) {
  const T = (x) => (x == null ? x : x - (o.start ?? 0));
  const ev = (o.events || []).map((e) => {
    const c = { ...e };
    for (const f of ['t', 'off', 'slam']) if (c[f] != null) c[f] = T(c[f]);
    for (const f of ['up', 'hover', 'flip']) if (c[f]) c[f] = c[f].map(T);
    if (c.keys) c.keys = c.keys.map(([kt, ka]) => [T(kt), ka]);
    return c;
  });
  const pieces = parseFEN(o.fen);
  const by = (ty) => ev.filter((e) => e.type === ty).sort((a, b) => a.t - b.t);
  const lifts = by('lift').map((l) => ({ ...l, ch: l.ch || pieces[l.sq] }));
  return {
    pieces, moves: by('move'), removes: by('remove'), hls: by('hl'), arrows: by('arrow'), rings: by('ring'), punishes: by('punish'),
    diags: by('diag'), lifts, shatters: by('shatter'), shocks: by('shock'),
    cam: (o.cam || [{ t: o.start ?? 0, cx: 4, cy: 4, size: 9, rot: 0, tilt: 0.1 }]).map((k) => ({ ...k, t: T(k.t) })),
    spot: o.spot, dust: o.dust, clip: o.clip, start: o.start ?? 0, uprightPieces: false,
  };
}

/** Build an engine shot module for a board cutaway. */
export function boardShot(o) {
  const spec = normaliseSpec(o);
  const boxSpec = typeof o.box === 'string' ? BOXES[o.box] : o.box || BOXES.early;
  const drawFrame = (g, tl, rectPx, scale = 1, alpha = 1) => renderBoard(g, spec, tl, rectPx, { scale, alpha });
  return {
    id: o.id,
    box: boxSpec,
    spec,
    drawFrame,
    build(ctx) {
      const { THREE } = ctx;
      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0x000000);
      const camera = new THREE.PerspectiveCamera(40, ctx.aspect, 0.1, 10);
      return {
        scene, camera,
        post: { dof: false, bloomStrength: 0, vignette: 0, grain: 0 },
        update() {},
        overlay(g, tl, dur, c) {
          const s = c.scale;
          const box = c.box; // output px
          let clip = spec.clip ? spec.clip(tl + spec.start, tl) : null;
          const r = clip ? { x: clip.x * s, y: clip.y * s, w: clip.w * s, h: clip.h * s } : { x: box.x, y: box.y, w: box.w, h: box.h };
          g.save();
          g.setTransform(1, 0, 0, 1, 0, 0);
          g.fillStyle = '#000'; g.fillRect(box.x, box.y, box.w, box.h);
          renderBoard(g, spec, tl, r, { scale: s });
          g.restore();
        },
      };
    },
  };
}

/**
 * The reference's "wrong move" cutaway, beat for beat: tight on the moving piece (origin cyan) → pull back → target cyan →
 * slide → moved piece's square turns red just before the flash → at the flash the clip opens to the full picture box,
 * the camera is wide on the whole board and keeps pulling out while the refutation plays.
 * o: { id, start, end, fen, from, to, flash, close:{cx,cy,rot}, mid:{cx,cy,size,rot}, times:{target, move, red}, after:[events], wide }
 */
export function wrongMoveShot(o) {
  const S = o.start, F = o.flash, T = o.times;
  const a = sq(o.from);
  const cl = o.close || {};
  const mid = o.mid;
  // flash framing measured on the reference: at the flash the view opens to ~9.2 squares across, then eases out to the
  // whole board, straight, ~11 squares across, centred right of the box centre so the board clears the sidebar.
  const wide = o.wide || { cx: 3.0, cy: 4.3, size: 11, rot: -0.5 };
  const b = sq(o.to);
  const lit = { lx: b.x, ly: b.y, lr: 6.5 };   // during the flash the light sits on the blunder square
  return boardShot({
    id: o.id, start: S, box: 'early', fen: o.fen,
    clip: (abs) => (abs >= F - 0.004 ? null : EARLY_CLIP),
    cam: [
      { t: S, cx: cl.cx ?? a.x, cy: cl.cy ?? a.y, size: cl.size ?? 2.4, rot: cl.rot ?? -14, tilt: 0.14, lx: a.x, ly: a.y },
      { t: S + 0.45, ...mid, tilt: 0.13, ease: 'out', lx: lerp(a.x, b.x, 0.5), ly: lerp(a.y, b.y, 0.5) },
      { t: F - 0.01, cx: mid.cx + (mid.drift ?? 0.15), cy: mid.cy, size: mid.size * 0.93, rot: mid.rot + 1.5, tilt: 0.13, ease: 'linear', lx: b.x, ly: b.y },
      { t: F, cx: lerp(b.x, wide.cx, 0.8), cy: lerp(b.y, wide.cy, 0.8), size: 9.2, rot: wide.rot - 1.5, tilt: 0.08, ease: 'linear', ...lit },
      { t: o.end, ...wide, tilt: 0.06, ease: 'out', ...lit },
    ],
    events: [
      ...(o.originHl === false ? [] : [{ type: 'hl', sq: o.from, color: 'cyan', t: S - 0.05, off: T.red - 0.12 }]),
      { type: 'hl', sq: o.to, color: 'cyan', t: T.target, off: T.red },
      { type: 'move', from: o.from, to: o.to, t: T.move, dur: o.moveDur ?? 0.2 },
      { type: 'hl', sq: o.to, color: 'red', t: T.red },
      { type: 'punish', sq: o.to, t: F },
      { type: 'ring', sq: o.to, color: 'red', t: F + 0.05 },   // the blunder square + ring stay the main read
      ...(o.after || []),
    ],
  });
}

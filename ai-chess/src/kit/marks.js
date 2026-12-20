// The five AI marks (ChatGPT, DeepSeek, Claude, Gemini, Grok) — our own clean vector renditions, drawn in canvas code.
// Owned by the 2D lead. The 3D lead may import it for monitor faces:
//   import { drawMark, markCanvas, MARK_COLORS } from '../kit/marks.js';
//   drawMark(g2d, 'chatgpt', cx, cy, size, { color })   // size = nominal mark height in px (sidebar uses ~120)
//   markCanvas('claude', 256, { color: '#fff', bg: null }) -> HTMLCanvasElement (e.g. for a THREE.CanvasTexture)
// All marks are centred on (cx, cy) and fit roughly in a size×size box (DeepSeek is wider than tall).

export const MARK_COLORS = {
  chatgpt: { mark: '#3DBB51', label: '#359048' },
  deepseek: { mark: '#4D6BFE', label: '#1B3891' },
  claude: { mark: '#EE8127', label: '#DC6E25' },
  gemini: { mark: '#4A7DF0', label: '#1742A3' },
  grok: { mark: '#121414', label: '#101212' },
};

export const MARK_LABELS = { chatgpt: 'ChatGPT', deepseek: 'DeepSeek', claude: 'Claude', gemini: 'Gemini', grok: 'Grok' };

// ---------------------------------------------------------------- ChatGPT: six woven rounded links around a hexagonal eye
// Each link is a stadium offset from the centre and twisted; links are drawn in turn, each clearing what lies under
// it, so the crossings read as an over/under weave (drawn on an offscreen canvas, so it works on any background).
const KNOT = { d: 0.5, phi: -30, w: 0.5, len: 1.04, lw: 0.12, scale: 0.98 };
const knotCache = new Map();
function chatgpt(g, s, color) {
  const px = Math.ceil(s * 1.25);
  const key = px + color;
  let c = knotCache.get(key);
  if (!c) {
    c = document.createElement('canvas');
    c.width = c.height = px;
    const k = c.getContext('2d');
    const u = (s / 2) * KNOT.scale;
    k.translate(px / 2, px / 2);
    k.lineJoin = 'round';
    const link = (i) => {
      k.save();
      k.rotate((i * Math.PI) / 3);
      k.translate(0, -KNOT.d * u);
      k.rotate((KNOT.phi * Math.PI) / 180);
      const W = KNOT.w * u, L = KNOT.len * u;
      k.beginPath();
      k.roundRect(-L / 2, -W / 2, L, W, W / 2);
      k.restore();
    };
    for (let j = 0; j < 7; j++) {   // 7th pass redraws link 0 partially so the weave closes
      const i = j % 6;
      if (j === 6) { k.save(); k.beginPath(); k.rect(-u * 1.5, -u * 1.5, u * 1.5, u * 3); k.clip(); }
      link(i);
      k.globalCompositeOperation = 'destination-out';   // the link hides what is under it -> woven look
      k.fill();
      k.globalCompositeOperation = 'source-over';
      k.strokeStyle = color;
      k.lineWidth = KNOT.lw * u;
      k.stroke();
      if (j === 6) k.restore();
    }
    knotCache.set(key, c);
  }
  g.drawImage(c, -px / 2, -px / 2);
}

// ---------------------------------------------------------------- DeepSeek: a leaping whale (body arc, raised tail fluke, white mouth stripe, eye)
function deepseek(g, s, color) {
  // design box 100 x 74, centred
  const k = (s * 1.12) / 100; // the whale is wider than tall (133x98 at s=120 → width ≈ 1.1 s)
  g.save();
  g.scale(k, k);
  g.translate(-50, -38);
  g.fillStyle = color;
  g.beginPath();
  g.moveTo(5, 42);
  g.bezierCurveTo(3, 20, 20, 8, 40, 9);
  g.bezierCurveTo(58, 10, 66, 22, 74, 25);
  g.bezierCurveTo(80, 27, 83, 21, 82, 14);         // tail stem rises
  g.bezierCurveTo(79, 11, 75, 10, 72, 11);          // lower lobe of the fluke (left)
  g.bezierCurveTo(76, 4, 84, 2, 88, 6);
  g.bezierCurveTo(90, 2, 95, -1, 99, 0);            // upper lobe tip
  g.bezierCurveTo(97, 6, 94, 11, 91, 15);
  g.bezierCurveTo(95, 30, 92, 50, 80, 62);          // back of the tail into the belly
  g.bezierCurveTo(70, 72, 58, 75, 46, 75);
  g.bezierCurveTo(36, 75, 28, 73, 22, 70);
  g.bezierCurveTo(10, 64, 5, 54, 5, 42);
  g.closePath();
  g.fill();
  // white mouth / belly stripe (a curved cut that opens the "C")
  g.fillStyle = '#ffffff';
  g.beginPath();
  g.moveTo(11, 33);
  g.bezierCurveTo(18, 48, 40, 55, 66, 49);
  g.bezierCurveTo(70, 48, 72, 50, 69, 53);
  g.bezierCurveTo(60, 62, 48, 66, 36, 66);
  g.bezierCurveTo(22, 66, 12, 56, 10, 44);
  g.bezierCurveTo(9, 40, 9, 36, 11, 33);
  g.closePath();
  g.fill();
  // eye
  g.beginPath(); g.arc(62, 33, 3.8, 0, Math.PI * 2); g.fill();
  g.fillStyle = color;
  g.beginPath(); g.arc(62.8, 33.4, 1.8, 0, Math.PI * 2); g.fill();
  // small tail-side notch (the whale's lower jaw line) under the eye
  g.strokeStyle = '#ffffff'; g.lineWidth = 2.2; g.lineCap = 'round';
  g.beginPath(); g.moveTo(70, 42); g.quadraticCurveTo(76, 44, 80, 40); g.stroke();
  g.restore();
}

// ---------------------------------------------------------------- Claude: hand-drawn orange starburst (12 tapered rays of uneven length)
const CLAUDE_RAYS = [
  [-90, 1.00], [-62, 0.86], [-33, 0.98], [-4, 0.84], [24, 1.00], [53, 0.88],
  [83, 1.00], [112, 0.86], [141, 0.98], [170, 0.86], [199, 1.00], [229, 0.86],
];
function claude(g, s, color) {
  const u = s / 2;
  g.fillStyle = color;
  for (const [deg, len] of CLAUDE_RAYS) {
    const a = (deg * Math.PI) / 180;
    const r0 = 0.10 * u, r1 = len * u;
    const w0 = 0.05 * u, w1 = 0.105 * u; // slightly wider toward the tip, round tip
    const cx = Math.cos(a), cy = Math.sin(a), nx = -cy, ny = cx;
    g.beginPath();
    g.moveTo(cx * r0 + nx * w0, cy * r0 + ny * w0);
    g.lineTo(cx * (r1 - w1) + nx * w1, cy * (r1 - w1) + ny * w1);
    g.arc(cx * (r1 - w1), cy * (r1 - w1), w1, a + Math.PI / 2, a - Math.PI / 2, true);
    g.lineTo(cx * r0 - nx * w0, cy * r0 - ny * w0);
    g.closePath();
    g.fill();
  }
  g.beginPath(); g.arc(0, 0, 0.17 * u, 0, Math.PI * 2); g.fill();
}

// ---------------------------------------------------------------- Gemini: four-point sparkle with a multi-colour gradient
function starPath(g, u) {
  const c = 0.16; // concavity control (0 = very sharp inner corners)
  g.beginPath();
  g.moveTo(0, -u);
  g.bezierCurveTo(c * u, -0.47 * u, 0.47 * u, -c * u, u, 0);
  g.bezierCurveTo(0.47 * u, c * u, c * u, 0.47 * u, 0, u);
  g.bezierCurveTo(-c * u, 0.47 * u, -0.47 * u, c * u, -u, 0);
  g.bezierCurveTo(-0.47 * u, -c * u, -c * u, -0.47 * u, 0, -u);
  g.closePath();
}
function gemini(g, s, color, opts) {
  const u = (s / 2) * 1.13;
  g.save();
  starPath(g, u);
  if (opts.flat) { g.fillStyle = color; g.fill(); g.restore(); return; }
  g.clip();
  const cg = g.createConicGradient(-Math.PI / 2, 0, 0);
  cg.addColorStop(0.00, '#EE3B32');   // red top
  cg.addColorStop(0.16, '#8A63E6');
  cg.addColorStop(0.27, '#3D86F6');   // blue right
  cg.addColorStop(0.45, '#2EA9A0');
  cg.addColorStop(0.52, '#24A851');   // green bottom
  cg.addColorStop(0.66, '#9CBB2A');
  cg.addColorStop(0.76, '#FBBC04');   // yellow left
  cg.addColorStop(0.88, '#F6772A');
  cg.addColorStop(1.00, '#EE3B32');
  g.fillStyle = cg;
  g.fillRect(-u, -u, 2 * u, 2 * u);
  const rg = g.createRadialGradient(0.08 * u, 0.02 * u, 0, 0.08 * u, 0.02 * u, 0.62 * u);
  rg.addColorStop(0, 'rgba(62,126,248,1)');
  rg.addColorStop(0.55, 'rgba(62,126,248,0.75)');
  rg.addColorStop(1, 'rgba(62,126,248,0)');
  g.fillStyle = rg;
  g.fillRect(-u, -u, 2 * u, 2 * u);
  g.restore();
}

// ---------------------------------------------------------------- Grok: a broken ring crossed by a long tapered slash
function grok(g, s, color) {
  const u = s / 2;
  g.strokeStyle = color;
  g.fillStyle = color;
  g.lineCap = 'butt';
  g.lineWidth = 0.17 * u;
  const R = 0.62 * u;
  // the ring is opened where the slash passes (upper right and lower left)
  g.beginPath(); g.arc(0, 0, R, (-25 * Math.PI) / 180, (122 * Math.PI) / 180); g.stroke();
  g.beginPath(); g.arc(0, 0, R, (160 * Math.PI) / 180, (300 * Math.PI) / 180); g.stroke();
  // slash: tapered blade from lower-left to upper-right, crossing the ring
  const a = (-42 * Math.PI) / 180;
  const dx = Math.cos(a), dy = Math.sin(a), nx = -dy, ny = dx;
  const L0 = -1.02 * u, L1 = 1.0 * u, w = 0.075 * u;
  g.beginPath();
  g.moveTo(dx * L0, dy * L0);
  g.lineTo(dx * -0.1 * u + nx * w, dy * -0.1 * u + ny * w);
  g.lineTo(dx * L1, dy * L1);
  g.lineTo(dx * -0.1 * u - nx * w, dy * -0.1 * u - ny * w);
  g.closePath();
  g.fill();
}

const DRAW = { chatgpt, deepseek, claude, gemini, grok };

/** Draw a mark centred at (cx, cy). size ≈ mark height in px. opts.color overrides the brand colour (opts.flat for gemini). */
export function drawMark(g, name, cx, cy, size, opts = {}) {
  const f = DRAW[name];
  if (!f) return;
  g.save();
  g.translate(cx, cy);
  f(g, size, opts.color || MARK_COLORS[name].mark, opts);
  g.restore();
}

/** A square canvas with the mark centred (transparent unless opts.bg). Handy for THREE.CanvasTexture. */
export function markCanvas(name, px = 256, opts = {}) {
  const c = document.createElement('canvas');
  c.width = c.height = px;
  const g = c.getContext('2d');
  if (opts.bg) { g.fillStyle = opts.bg; g.fillRect(0, 0, px, px); }
  drawMark(g, name, px / 2, px / 2, px * (opts.fill ?? 0.8), opts);
  return c;
}

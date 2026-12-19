// Painted anime-style faces drawn on 2D canvas, cached per (style, expression, blink, look).
import * as THREE from 'three';
import { canvasTex, shade } from './core.js';

/**
 * Expression table. Fields:
 *  open: eye openness 0..1 (upper-lid position), lower: lower-lid raise 0..1,
 *  arcs: 'happy' (^ ^ closed smiling eyes) | 'closed' (calm closed) | null,
 *  browY: brow offset px (+ = up), browTilt: inner-end tilt (+ = inner up => sad/worried, - = angry),
 *  pupil: pupil/iris scale, sparkle: extra highlights, tears: 0..1, mouth: shape id, blushBoost
 */
export const EXPRESSIONS = {
  neutral:    { open: 0.92, lower: 0.05, browY: 0, browTilt: 0, pupil: 1.0, mouth: 'soft' },
  happy:      { open: 0.85, lower: 0.25, browY: 6, browTilt: 0.05, pupil: 1.0, mouth: 'smile', blushBoost: 0.3 },
  laugh:      { arcs: 'happy', browY: 10, browTilt: 0.1, mouth: 'laugh', blushBoost: 0.5 },
  smirk:      { open: 0.6, lower: 0.2, browY: -2, browTilt: -0.25, pupil: 0.95, mouth: 'smirk', browAsym: 10 },
  sad:        { open: 0.7, lower: 0.1, browY: 4, browTilt: 0.45, pupil: 1.0, mouth: 'frown', look: [0, 0.35] },
  tearful:    { open: 0.82, lower: 0.18, browY: 8, browTilt: 0.55, pupil: 1.05, mouth: 'wobble', tears: 1, sparkle: 1, look: [0, 0.2] },
  scared:     { open: 1.0, lower: 0.0, browY: 16, browTilt: 0.4, pupil: 0.62, mouth: 'scaredOpen' },
  awe:        { open: 1.0, lower: 0.0, browY: 14, browTilt: 0.15, pupil: 1.12, sparkle: 1, mouth: 'o', blushBoost: 0.25 },
  cold:       { open: 0.52, lower: 0.12, browY: -6, browTilt: -0.4, pupil: 0.8, mouth: 'flat' },
  stern:      { open: 0.6, lower: 0.1, browY: -8, browTilt: -0.5, pupil: 0.85, mouth: 'frownFlat' },
  determined: { open: 0.86, lower: 0.15, browY: -4, browTilt: -0.35, pupil: 1.0, mouth: 'firm', sparkle: 1 },
  closed:     { arcs: 'closed', browY: 2, browTilt: 0.1, mouth: 'soft' },
  pale:       { open: 1.0, lower: 0.0, browY: 12, browTilt: 0.35, pupil: 0.55, mouth: 'scaredOpen', pale: 1 },
  surprised:  { open: 1.0, lower: 0.0, browY: 18, browTilt: 0.05, pupil: 0.85, mouth: 'o' },
};
EXPRESSIONS['eyes-closed'] = EXPRESSIONS.closed;

/**
 * Add/replace an expression at runtime (other modules may also mutate EXPRESSIONS directly; this module
 * never resets it). Fields as in the table above; unknown `mouth` ids fall back to 'soft'.
 * Textures are cached per name, so register before the first frame that uses the name.
 */
export function registerExpression(name, def) { EXPRESSIONS[name] = def; return def; }

const S = 512;

/**
 * style = { id, skin, iris, brow, lash, freckles, blush, lashes(bool), eyeSize(1), eyeSpacing(1),
 *           eyeY(0), age:'kid'|'adult'|'old', mouthW(1) }
 */
export function faceTexture(style, exprName = 'neutral', blink = false, look = [0, 0]) {
  const e = EXPRESSIONS[exprName] || EXPRESSIONS.neutral;
  const lx = Math.round((look[0] + (e.look ? e.look[0] : 0)) * 2) / 2;
  const ly = Math.round((look[1] + (e.look ? e.look[1] : 0)) * 2) / 2;
  const key = `face:${style.id}:${exprName}:${blink ? 1 : 0}:${lx},${ly}`;
  return canvasTex(key, S, S, (g) => drawFace(g, style, e, blink, [lx, ly]), { anisotropy: 8 });
}

function drawFace(g, st, e, blink, look) {
  const skin = st.skin || '#f2c7a5';
  // skin base with very soft vertical shading
  const bg = g.createLinearGradient(0, 0, 0, S);
  const pale = e.pale ? 0.12 : 0;
  bg.addColorStop(0, shade(skin, 1.04 + pale));
  bg.addColorStop(0.75, shade(skin, 1.0 + pale));
  bg.addColorStop(1, shade(skin, 0.9 + pale));
  g.fillStyle = bg; g.fillRect(0, 0, S, S);
  if (e.pale) { g.fillStyle = 'rgba(170,190,200,0.22)'; g.fillRect(0, 0, S, S); }

  const kid = st.age !== 'adult' && st.age !== 'old';
  const eyeS = (st.eyeSize || 1) * (kid ? 1.12 : 0.86);
  const sp = (kid ? 100 : 92) * (st.eyeSpacing || 1);
  const ey = 292 + (st.eyeY || 0) + (kid ? 0 : -14);
  const browCol = st.brow || '#5a3220';
  const lashCol = st.lash || '#2a1810';

  // blush & freckles
  const blushA = Math.min(1, (st.blush ?? (kid ? 0.35 : 0.12)) + (e.blushBoost || 0));
  if (blushA > 0) {
    for (const sx of [-1, 1]) {
      const cx = 256 + sx * (sp + 22), cy = ey + 70;
      const gr = g.createRadialGradient(cx, cy, 2, cx, cy, 52);
      gr.addColorStop(0, `rgba(240,110,110,${0.55 * blushA})`);
      gr.addColorStop(1, 'rgba(240,110,110,0)');
      g.fillStyle = gr; g.fillRect(cx - 60, cy - 60, 120, 120);
    }
  }
  if (st.freckles) {
    g.fillStyle = shade(skin, 0.62);
    const pts = [[-1, 0, 0], [-1, 18, 10], [-1, -16, 12], [-1, 6, 24], [-1, 26, -4], [-1, -6, -10]];
    for (const sx of [-1, 1]) for (const [, dx, dy] of pts) {
      g.beginPath(); g.arc(256 + sx * (sp + 4) + sx * dx * 1.2, ey + 66 + dy, 4.2, 0, Math.PI * 2); g.fill();
    }
  }
  if (st.age === 'old') { // wrinkles
    g.strokeStyle = shade(skin, 0.72); g.lineWidth = 3; g.lineCap = 'round';
    for (const sx of [-1, 1]) {
      g.beginPath(); g.moveTo(256 + sx * (sp + 52), ey - 6); g.lineTo(256 + sx * (sp + 66), ey + 4); g.stroke();
      g.beginPath(); g.moveTo(256 + sx * (sp + 50), ey + 12); g.lineTo(256 + sx * (sp + 64), ey + 22); g.stroke();
      g.beginPath(); g.moveTo(256 + sx * 40, ey + 92); g.quadraticCurveTo(256 + sx * 52, ey + 120, 256 + sx * 48, ey + 140); g.stroke();
    }
    g.beginPath(); g.moveTo(206, 150); g.lineTo(306, 150); g.stroke();
    g.beginPath(); g.moveTo(216, 168); g.lineTo(296, 168); g.stroke();
  }

  // nose: tiny soft shadow
  g.fillStyle = shade(skin, 0.8);
  g.beginPath(); g.ellipse(256 + 3, ey + 62, 6, 4, 0, 0, Math.PI * 2); g.fill();

  // eyes
  for (const sx of [-1, 1]) drawEye(g, 256 + sx * sp, ey, sx, eyeS, st, e, blink, look, lashCol);

  // brows
  g.strokeStyle = browCol; g.lineCap = 'round';
  g.lineWidth = (kid ? 13 : 15) * (st.browW || 1);
  for (const sx of [-1, 1]) {
    const by = ey - 86 * eyeS - (e.browY || 0) - (sx === 1 ? (e.browAsym || 0) : 0);
    const inner = 256 + sx * (sp - 44), outer = 256 + sx * (sp + 46);
    const tilt = (e.browTilt || 0) * 40;
    g.beginPath();
    g.moveTo(inner, by - tilt);
    g.quadraticCurveTo((inner + outer) / 2, by - 12 - tilt * 0.3, outer, by + 6 + tilt * 0.2);
    g.stroke();
  }

  // tears
  if (e.tears) {
    for (const sx of [-1, 1]) {
      const cx = 256 + sx * (sp - 10), cy = ey + 40 * eyeS;
      const gr = g.createLinearGradient(cx, cy, cx, cy + 120);
      gr.addColorStop(0, 'rgba(170,225,255,0.95)'); gr.addColorStop(1, 'rgba(170,225,255,0)');
      g.fillStyle = gr;
      g.beginPath(); g.moveTo(cx - 7, cy); g.quadraticCurveTo(cx - 10, cy + 70, cx - 2, cy + 120);
      g.lineTo(cx + 6, cy + 120); g.quadraticCurveTo(cx + 8, cy + 60, cx + 7, cy); g.fill();
    }
  }

  // mouth
  drawMouth(g, e.mouth || 'soft', 256, ey + 104 + (kid ? 0 : 10), (st.mouthW || 1) * (kid ? 1 : 1.1), skin);
}

function drawEye(g, cx, cy, sx, sc, st, e, blink, look, lashCol) {
  const rx = 46 * sc, ry = 58 * sc;
  if (blink || e.arcs) {
    g.strokeStyle = lashCol; g.lineWidth = 11 * sc; g.lineCap = 'round';
    g.beginPath();
    if (e.arcs === 'happy' && !blink) {
      g.moveTo(cx - rx, cy + 10); g.quadraticCurveTo(cx, cy - ry * 0.95, cx + rx, cy + 10);
    } else {
      g.moveTo(cx - rx, cy + 4); g.quadraticCurveTo(cx, cy + ry * 0.55, cx + rx, cy + 4);
      // lashes flick at outer corner
      g.moveTo(cx + sx * rx, cy + 4); g.lineTo(cx + sx * (rx + 14 * sc), cy - 4);
    }
    g.stroke();
    return;
  }
  const open = e.open ?? 0.92;
  const lidTop = cy - ry + (1 - open) * ry * 1.6;      // y of upper lid edge
  const lidBot = cy + ry - (e.lower || 0) * ry * 0.6;
  g.save();
  // eye shape clip (rounded almond-ish)
  g.beginPath();
  g.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
  g.clip();
  g.beginPath(); g.rect(cx - rx - 2, lidTop, rx * 2 + 4, lidBot - lidTop); g.clip();
  // sclera
  g.fillStyle = '#fbfbff'; g.fillRect(cx - rx, cy - ry, rx * 2, ry * 2);
  // iris
  const ps = e.pupil ?? 1;
  const ix = cx + look[0] * 14 * sc, iy = cy + 6 * sc + look[1] * 14 * sc;
  const irx = 36 * sc * Math.min(1.12, ps * 1.0 + 0.02), iry = 46 * sc * Math.min(1.12, ps);
  const iris = st.iris || '#6b7f99';
  const ig = g.createLinearGradient(ix, iy - iry, ix, iy + iry);
  ig.addColorStop(0, shade(iris, 0.35)); ig.addColorStop(0.45, shade(iris, 0.8)); ig.addColorStop(1, shade(iris, 1.35));
  g.fillStyle = ig; g.beginPath(); g.ellipse(ix, iy, irx, iry, 0, 0, Math.PI * 2); g.fill();
  // iris ring
  g.strokeStyle = shade(iris, 0.3); g.lineWidth = 4 * sc; g.stroke();
  // pupil
  g.fillStyle = '#120c10'; g.beginPath(); g.ellipse(ix, iy - 2, irx * 0.45 * ps, iry * 0.5 * ps, 0, 0, Math.PI * 2); g.fill();
  // upper-lid shadow on sclera
  const sg = g.createLinearGradient(0, lidTop, 0, lidTop + 26 * sc);
  sg.addColorStop(0, 'rgba(60,40,60,0.35)'); sg.addColorStop(1, 'rgba(60,40,60,0)');
  g.fillStyle = sg; g.fillRect(cx - rx, lidTop, rx * 2, 30 * sc);
  // highlights
  g.fillStyle = 'rgba(255,255,255,0.97)';
  g.beginPath(); g.ellipse(ix + sx * 0 + 12 * sc, iy - 18 * sc, 13 * sc, 16 * sc, 0.3, 0, Math.PI * 2); g.fill();
  g.beginPath(); g.arc(ix - 13 * sc, iy + 20 * sc, 6 * sc, 0, Math.PI * 2); g.fill();
  if (e.sparkle) {
    g.beginPath(); g.arc(ix - 16 * sc, iy - 6 * sc, 5 * sc, 0, Math.PI * 2); g.fill();
    g.beginPath(); g.arc(ix + 16 * sc, iy + 14 * sc, 3.5 * sc, 0, Math.PI * 2); g.fill();
  }
  if (e.tears) { // wet lower rim
    g.fillStyle = 'rgba(200,235,255,0.55)';
    g.fillRect(cx - rx, lidBot - 12 * sc, rx * 2, 12 * sc);
  }
  g.restore();
  // upper lash line (thick, follows lid)
  g.strokeStyle = lashCol; g.lineCap = 'round'; g.lineWidth = 10 * sc;
  const half = Math.sqrt(Math.max(0, 1 - Math.pow((lidTop - cy) / ry, 2))) * rx;
  const w = Math.max(half, rx * 0.75);
  g.beginPath();
  g.moveTo(cx - w - 2, lidTop + 8 * sc);
  g.quadraticCurveTo(cx, lidTop - 10 * sc * (lidTop < cy - ry * 0.6 ? 1 : 0.2), cx + w + 2, lidTop + 8 * sc);
  g.stroke();
  if (st.lashes) { // girl's outer flick lashes
    g.lineWidth = 7 * sc;
    g.beginPath(); g.moveTo(cx + sx * (w - 4), lidTop + 6 * sc); g.lineTo(cx + sx * (w + 16 * sc), lidTop - 8 * sc); g.stroke();
    g.beginPath(); g.moveTo(cx + sx * (w - 14), lidTop + 2 * sc); g.lineTo(cx + sx * (w + 4 * sc), lidTop - 14 * sc); g.stroke();
  }
  // lower lid hint
  g.lineWidth = 3.5 * sc; g.strokeStyle = 'rgba(90,50,50,0.55)';
  g.beginPath(); g.moveTo(cx - rx * 0.55, lidBot + 2); g.quadraticCurveTo(cx, lidBot + 7, cx + rx * 0.55, lidBot + 2); g.stroke();
}

function drawMouth(g, kind, cx, cy, w, skin) {
  const ink = '#4a2020';
  const inner = '#7a2630';
  g.lineCap = 'round'; g.lineJoin = 'round';
  g.strokeStyle = ink; g.lineWidth = 7;
  const W = 34 * w;
  switch (kind) {
    case 'smile':
      g.beginPath(); g.moveTo(cx - W, cy - 4); g.quadraticCurveTo(cx, cy + 22, cx + W, cy - 4); g.stroke(); break;
    case 'laugh': {
      g.fillStyle = inner;
      g.beginPath(); g.moveTo(cx - W * 1.2, cy - 8); g.quadraticCurveTo(cx, cy - 4, cx + W * 1.2, cy - 8);
      g.quadraticCurveTo(cx + W * 0.8, cy + 46, cx, cy + 48); g.quadraticCurveTo(cx - W * 0.8, cy + 46, cx - W * 1.2, cy - 8);
      g.fill(); g.stroke();
      g.fillStyle = '#ffffff'; g.fillRect(cx - W * 0.85, cy - 6, W * 1.7, 9);
      g.fillStyle = '#e8737a'; g.beginPath(); g.ellipse(cx, cy + 34, W * 0.5, 9, 0, 0, Math.PI * 2); g.fill();
      break;
    }
    case 'smirk':
      g.beginPath(); g.moveTo(cx - W * 0.7, cy + 4); g.quadraticCurveTo(cx + W * 0.2, cy + 10, cx + W * 0.95, cy - 10); g.stroke(); break;
    case 'frown':
      g.beginPath(); g.moveTo(cx - W * 0.8, cy + 10); g.quadraticCurveTo(cx, cy - 8, cx + W * 0.8, cy + 10); g.stroke(); break;
    case 'frownFlat':
      g.beginPath(); g.moveTo(cx - W * 0.8, cy + 6); g.quadraticCurveTo(cx, cy - 2, cx + W * 0.8, cy + 6); g.stroke(); break;
    case 'wobble':
      g.beginPath(); g.moveTo(cx - W * 0.8, cy + 8);
      for (let i = 1; i <= 6; i++) g.lineTo(cx - W * 0.8 + (W * 1.6 * i) / 6, cy + 8 - (i % 2 ? 7 : 0) - Math.sin((i / 6) * Math.PI) * 6);
      g.stroke(); break;
    case 'scaredOpen':
      g.fillStyle = inner; g.beginPath(); g.ellipse(cx, cy + 10, W * 0.45, 16, 0, 0, Math.PI * 2); g.fill(); g.stroke(); break;
    case 'o':
      g.fillStyle = inner; g.beginPath(); g.ellipse(cx, cy + 8, 14, 18, 0, 0, Math.PI * 2); g.fill(); g.stroke(); break;
    case 'flat':
      g.beginPath(); g.moveTo(cx - W * 0.7, cy + 4); g.lineTo(cx + W * 0.7, cy + 4); g.stroke(); break;
    case 'firm':
      g.beginPath(); g.moveTo(cx - W * 0.7, cy + 4); g.quadraticCurveTo(cx, cy + 8, cx + W * 0.7, cy + 2); g.stroke(); break;
    case 'soft':
    default:
      g.beginPath(); g.moveTo(cx - W * 0.6, cy + 2); g.quadraticCurveTo(cx, cy + 12, cx + W * 0.6, cy + 2); g.stroke(); break;
  }
}

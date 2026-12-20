// Edit (outro) helpers — owned by the edit lead. 2D picture-box effects drawn from a shot's overlay(g, tl, dur, ctx)
// hook (after the 3D image is composited into the box, before the 2D overlay layer), plus frame-based timing.
//
// Everything is a pure function of its arguments (deterministic per frame).
//   F(ctx)                       absolute frame number (float) on the 30 fps timeline
//   kf(keys, f)                  keyframes on frame numbers: [[frame, value, ease?], ...] (ease names from core.ease)
//   grab(g, box)                 copy of the box region (offscreen canvas, reused)
//   flash(g, box, a, col)        solid fill over the box
//   zoomBlur(g, box, {amount, cx, cy, n, rot})   radial (and rotational) blur of the box image
//   dirBlur(g, box, {dx, dy, n})                 directional motion blur (dx, dy in box fractions)
//   filterBox(g, box, filter, a)                 redraw the box image through a CSS filter (invert, threshold-ish ...)
//   threshold(g, box, {invert, level})           hard black/white version of the box image
//   speedLines(g, box, {...})                    radial manga speed lines
//   rgbSplit(g, box, px)                         chromatic offset (red/blue fringes)
import { ease, clamp, lerp, hash01 } from './core.js';

export const FPS = 30;
export const F = (ctx) => ctx.t * FPS;

/** keyframes on frame numbers. keys: [[f, v, easeName?]]; value number or array */
export function kf(keys, f) {
  if (f <= keys[0][0]) return keys[0][1];
  for (let i = 1; i < keys.length; i++) {
    if (f <= keys[i][0]) {
      const [f0, v0] = keys[i - 1], [f1, v1, e] = keys[i];
      const fn = typeof e === 'function' ? e : ease[e || 'inOutCubic'];
      const k = fn(clamp((f - f0) / (f1 - f0 || 1)));
      return Array.isArray(v0) ? v0.map((x, j) => lerp(x, v1[j], k)) : lerp(v0, v1, k);
    }
  }
  return keys[keys.length - 1][1];
}
export const ramp = (f, f0, f1, fn = 'inOutCubic') => (typeof fn === 'function' ? fn : ease[fn])(clamp((f - f0) / (f1 - f0)));

const pool = new Map();
function scratch(name, w, h) {
  let c = pool.get(name);
  if (!c) { c = document.createElement('canvas'); pool.set(name, c); }
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  return c;
}
/** copy of the picture-box region (do not keep across frames) */
export function grab(g, box, name = 'grab') {
  const c = scratch(name, box.w, box.h);
  const cg = c.getContext('2d');
  cg.setTransform(1, 0, 0, 1, 0, 0); cg.globalAlpha = 1; cg.globalCompositeOperation = 'copy'; cg.filter = 'none';
  cg.drawImage(g.canvas, box.x, box.y, box.w, box.h, 0, 0, box.w, box.h);
  cg.globalCompositeOperation = 'source-over';
  return c;
}
function clipBox(g, box) { g.save(); g.beginPath(); g.rect(box.x, box.y, box.w, box.h); g.clip(); }

export function flash(g, box, a = 1, col = '#f6f9fa') {
  if (a <= 0.001) return;
  g.save(); g.globalAlpha = clamp(a); g.fillStyle = col; g.fillRect(box.x, box.y, box.w, box.h); g.restore();
}

/** radial zoom blur: amount = max extra scale of the farthest layer (0.2 = 20 %), centre in box fractions; rot = radians spread */
export function zoomBlur(g, box, { amount = 0.15, cx = 0.5, cy = 0.5, n = 10, rot = 0, mix = 1 } = {}) {
  if (Math.abs(amount) < 0.002 && Math.abs(rot) < 0.002) return;
  const src = grab(g, box);
  const acc = scratch('zacc', box.w, box.h), ag = acc.getContext('2d');
  ag.setTransform(1, 0, 0, 1, 0, 0); ag.globalCompositeOperation = 'source-over'; ag.globalAlpha = 1;
  ag.clearRect(0, 0, box.w, box.h);
  const px = cx * box.w, py = cy * box.h;
  for (let i = 0; i < n; i++) {
    const k = i / (n - 1);
    const s = 1 + amount * k, r = rot * (k - 0.5);
    ag.globalAlpha = 1 / (i + 1);
    ag.setTransform(1, 0, 0, 1, 0, 0);
    ag.translate(px, py); ag.rotate(r); ag.scale(s, s); ag.translate(-px, -py);
    ag.drawImage(src, 0, 0);
  }
  ag.setTransform(1, 0, 0, 1, 0, 0); ag.globalAlpha = 1;
  clipBox(g, box); g.globalAlpha = clamp(mix); g.drawImage(acc, box.x, box.y); g.restore();
}

/** directional blur (dx, dy = total smear as box fractions) */
export function dirBlur(g, box, { dx = 0.05, dy = 0, n = 9, mix = 1 } = {}) {
  if (Math.hypot(dx, dy) < 0.002) return;
  const src = grab(g, box);
  const acc = scratch('dacc', box.w, box.h), ag = acc.getContext('2d');
  ag.setTransform(1, 0, 0, 1, 0, 0); ag.globalAlpha = 1; ag.globalCompositeOperation = 'source-over';
  ag.drawImage(src, 0, 0);
  for (let i = 1; i < n; i++) {
    const k = i / (n - 1) - 0.5;
    ag.globalAlpha = 1 / (i + 1);
    ag.drawImage(src, k * dx * box.w, k * dy * box.h);
  }
  ag.globalAlpha = 1;
  clipBox(g, box); g.globalAlpha = clamp(mix); g.drawImage(acc, box.x, box.y); g.restore();
}

export function filterBox(g, box, filter, a = 1) {
  const src = grab(g, box);
  clipBox(g, box); g.globalAlpha = a; g.filter = filter; g.drawImage(src, box.x, box.y); g.filter = 'none'; g.restore();
}
/** hard two-tone version of the image (level 0..1 = luminance cut). invert: white shapes on black */
export function threshold(g, box, { invert = false, level = 0.5, a = 1 } = {}) {
  const c = Math.round(60);
  const shift = (0.5 - level) * 100; // brightness shift so the cut sits at `level`
  filterBox(g, box, `grayscale(1) brightness(${100 + shift}%) contrast(${c * 100}%)${invert ? ' invert(1)' : ''}`, a);
}

/** chromatic split: red shifted left, blue right (px at 1080 scale) */
export function rgbSplit(g, box, px = 6, scale = 1) {
  if (px < 0.3) return;
  const src = grab(g, box), d = px * scale;
  clipBox(g, box);
  g.globalCompositeOperation = 'lighter'; g.globalAlpha = 0.5;
  g.filter = 'sepia(1) saturate(8) hue-rotate(-50deg) brightness(0.6)'; g.drawImage(src, box.x - d, box.y);
  g.filter = 'sepia(1) saturate(8) hue-rotate(170deg) brightness(0.6)'; g.drawImage(src, box.x + d, box.y);
  g.filter = 'none'; g.restore();
}

/**
 * radial speed lines (manga). seed changes the pattern (use the frame number for flicker).
 *   col line colour, n lines, inner (fraction of half-diagonal where lines start, ±jitter), width (px at 1080)
 *   cx, cy centre (box fractions), a alpha, len (0..1 fraction of the radius span the line covers)
 */
export function speedLines(g, box, { seed = 1, col = '#000', n = 90, inner = 0.28, jitter = 0.22, width = 9, cx = 0.5, cy = 0.5, a = 1, len = 1, scale = 1, blur = 0 } = {}) {
  const R = Math.hypot(box.w, box.h) * 0.62;
  const X = box.x + cx * box.w, Y = box.y + cy * box.h;
  clipBox(g, box);
  g.globalAlpha = a; g.fillStyle = col;
  if (blur) g.filter = `blur(${blur * scale}px)`;
  for (let i = 0; i < n; i++) {
    const ang = (i / n) * Math.PI * 2 + (hash01(seed, i, 1) - 0.5) * (Math.PI * 2 / n) * 1.6;
    const r0 = R * (inner + jitter * hash01(seed, i, 2));
    const r1 = lerp(r0, R * 1.05, len * (0.6 + 0.4 * hash01(seed, i, 4)));
    const w = width * scale * (0.25 + 1.1 * hash01(seed, i, 3));
    const ca = Math.cos(ang), sa = Math.sin(ang), nx = -sa, ny = ca;
    g.beginPath();
    g.moveTo(X + ca * r0, Y + sa * r0);
    g.lineTo(X + ca * r1 + nx * w, Y + sa * r1 + ny * w);
    g.lineTo(X + ca * r1 - nx * w, Y + sa * r1 - ny * w);
    g.closePath(); g.fill();
  }
  g.filter = 'none';
  g.restore();
}

/** vignette / darken the whole box by a (0..1) */
export function dim(g, box, a) { flash(g, box, a, '#000'); }

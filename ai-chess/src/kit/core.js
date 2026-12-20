// Core helpers: deterministic RNG, math/easing, keyframes, sub-cuts,
// shared geometry/material caches and canvas-texture helpers.
// Everything here is pure / deterministic (no Math.random, no wall clock).
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';

// ---------------------------------------------------------------- RNG
/** Hash any string/number to a 32-bit unsigned int. */
export function hash(x) {
  const s = String(x);
  let h = 2166136261 >>> 0;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
  h ^= h >>> 13; h = Math.imul(h, 0x5bd1e995); h ^= h >>> 15;
  return h >>> 0;
}
/** Seeded RNG (mulberry32). rng() -> [0,1). Extra helpers attached. */
export function makeRng(seed = 1) {
  let a = (typeof seed === 'number' ? seed : hash(seed)) >>> 0;
  const r = () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  r.range = (lo, hi) => lo + (hi - lo) * r();
  r.int = (lo, hi) => Math.floor(lo + (hi - lo + 1) * r());
  r.pick = (arr) => arr[Math.floor(r() * arr.length) % arr.length];
  r.sign = () => (r() < 0.5 ? -1 : 1);
  r.chance = (p) => r() < p;
  return r;
}
/** Stateless hash noise in [0,1) for integer-ish inputs. */
export function hash01(...xs) { return hash(xs.join(',')) / 4294967296; }

// ---------------------------------------------------------------- math
export const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
export const lerp = (a, b, t) => a + (b - a) * t;
export const invLerp = (a, b, x) => clamp((x - a) / (b - a));
export const remap = (x, a, b, c, d) => lerp(c, d, invLerp(a, b, x));
export const smoothstep = (a, b, x) => { const t = invLerp(a, b, x); return t * t * (3 - 2 * t); };
export const fract = (x) => x - Math.floor(x);
export const TAU = Math.PI * 2;
export const DEG = Math.PI / 180;

/** Smooth 1D value noise, deterministic, ~[-1,1]. */
export function noise1(x, seed = 0) {
  const i = Math.floor(x), f = x - i;
  const a = hash01(i, seed) * 2 - 1, b = hash01(i + 1, seed) * 2 - 1;
  const u = f * f * (3 - 2 * f);
  return a + (b - a) * u;
}
/** Fractal noise (2 octaves) for organic wobble. */
export const wobble = (t, seed = 0, freq = 1) => noise1(t * freq, seed) * 0.66 + noise1(t * freq * 2.13, seed + 7) * 0.34;

// ---------------------------------------------------------------- easing
export const ease = {
  linear: (t) => t,
  inQuad: (t) => t * t, outQuad: (t) => 1 - (1 - t) * (1 - t),
  inOutQuad: (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2),
  inCubic: (t) => t * t * t, outCubic: (t) => 1 - Math.pow(1 - t, 3),
  inOutCubic: (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2),
  outQuart: (t) => 1 - Math.pow(1 - t, 4),
  inOutSine: (t) => -(Math.cos(Math.PI * t) - 1) / 2,
  outSine: (t) => Math.sin((t * Math.PI) / 2),
  inExpo: (t) => (t === 0 ? 0 : Math.pow(2, 10 * t - 10)),
  outExpo: (t) => (t === 1 ? 1 : 1 - Math.pow(2, -10 * t)),
  outBack: (t, s = 1.70158) => 1 + (s + 1) * Math.pow(t - 1, 3) + s * Math.pow(t - 1, 2),
  outElastic: (t) => (t === 0 || t === 1 ? t : Math.pow(2, -10 * t) * Math.sin((t * 10 - 0.75) * (2 * Math.PI / 3)) + 1),
};

/** tween(t, t0, t1, from, to, easeFn) – value at time t, clamped. Works on numbers or arrays/Vector3. */
export function tween(t, t0, t1, from, to, fn = ease.inOutCubic) {
  const k = fn(invLerp(t0, t1, t));
  if (typeof from === 'number') return lerp(from, to, k);
  if (from.isVector3) return from.clone().lerp(to, k);
  return from.map((v, i) => lerp(v, to[i], k));
}

/**
 * Keyframe track: keys = [[t, value, easeName?], ...] sorted by t. value may be
 * number, array, or THREE.Vector3. Returns value at time t (holds at ends).
 * The ease of a key applies to the segment *arriving* at that key.
 */
export function keyframes(keys, t) {
  if (t <= keys[0][0]) return clone(keys[0][1]);
  for (let i = 1; i < keys.length; i++) {
    if (t <= keys[i][0]) {
      const [t0, v0] = keys[i - 1], [t1, v1, e] = keys[i];
      const fn = typeof e === 'function' ? e : ease[e || 'inOutCubic'];
      return mixVal(v0, v1, fn((t - t0) / (t1 - t0 || 1)));
    }
  }
  return clone(keys[keys.length - 1][1]);
}
function clone(v) { return typeof v === 'number' ? v : v.isVector3 ? v.clone() : v.slice(); }
function mixVal(a, b, k) {
  if (typeof a === 'number') return lerp(a, b, k);
  if (a.isVector3) return a.clone().lerp(b, k);
  return a.map((x, i) => lerp(x, b[i], k));
}

/**
 * Sub-cuts inside one shot. cuts = [0, 0.45, 1] style boundaries in normalized
 * shot time (0..1) OR absolute seconds if `absolute` is true. Returns
 * { index, t: local seconds inside the cut, p: 0..1 progress inside cut, dur }.
 */
export function subCut(tLocal, dur, bounds, absolute = false) {
  const b = absolute ? bounds : bounds.map((x) => x * dur);
  for (let i = 0; i < b.length - 1; i++) {
    if (tLocal < b[i + 1] || i === b.length - 2) {
      const d = b[i + 1] - b[i];
      const tt = clamp(tLocal - b[i], 0, d);
      return { index: i, t: tt, p: d > 0 ? tt / d : 0, dur: d };
    }
  }
}

/** Damped spring response to a step at t=0 (0 -> 1), stateless. */
export function spring(t, freq = 4, damp = 0.35) {
  if (t <= 0) return 0;
  const w = TAU * freq;
  return 1 - Math.exp(-damp * w * t) * Math.cos(w * Math.sqrt(1 - damp * damp) * t);
}

// ---------------------------------------------------------------- caches
const geoCache = new Map();
/** Shared rounded box geometry (cached by dims). r = bevel radius. */
export function rbox(w, h, d, r = 0.06, seg = 2) {
  const k = `rb${w.toFixed(3)},${h.toFixed(3)},${d.toFixed(3)},${r.toFixed(3)},${seg}`;
  let g = geoCache.get(k);
  if (!g) { g = r > 0 ? new RoundedBoxGeometry(w, h, d, seg, r) : new THREE.BoxGeometry(w, h, d); geoCache.set(k, g); }
  return g;
}
export function cachedGeo(key, make) {
  let g = geoCache.get(key);
  if (!g) { g = make(); geoCache.set(key, g); }
  return g;
}
const matCache = new Map();
/**
 * Shared MeshStandardMaterial by params. mat(0xff0000), mat('#abc', {emissive:..})
 * Do NOT mutate returned materials per-shot; use mat.unique(...) for animated ones.
 */
export function mat(color, opts = {}) {
  const key = 'std' + String(color) + JSON.stringify(opts, (k, v) => (v && v.isTexture ? v.uuid : v));
  let m = matCache.get(key);
  if (!m) {
    m = new THREE.MeshStandardMaterial({ color, roughness: 0.78, metalness: 0.0, ...opts });
    matCache.set(key, m);
  }
  return m;
}
mat.unique = (color, opts = {}) => new THREE.MeshStandardMaterial({ color, roughness: 0.78, metalness: 0, ...opts });
/** Emissive (unlit-looking, bloom-friendly) basic material. intensity>1 => blooms. */
export function glowMat(color, intensity = 2, opts = {}) {
  const key = 'glow' + String(color) + intensity + JSON.stringify(opts);
  let m = matCache.get(key);
  if (!m) {
    const c = new THREE.Color(color).multiplyScalar(intensity);
    m = new THREE.MeshBasicMaterial({ color: c, toneMapped: true, ...opts });
    matCache.set(key, m);
  }
  return m;
}

// ---------------------------------------------------------------- canvas textures
const texCache = new Map();
/**
 * Cached CanvasTexture. draw(ctx2d, w, h) paints it. opts: {srgb=true, repeat:[x,y], filter}
 */
export function canvasTex(key, w, h, draw, opts = {}) {
  let t = texCache.get(key);
  if (t) return t;
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const g = c.getContext('2d');
  draw(g, w, h);
  t = new THREE.CanvasTexture(c);
  if (opts.srgb !== false) t.colorSpace = THREE.SRGBColorSpace;
  if (opts.repeat) { t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(opts.repeat[0], opts.repeat[1]); }
  t.anisotropy = opts.anisotropy || 4;
  if (opts.nearest) { t.magFilter = THREE.NearestFilter; }
  t.needsUpdate = true;
  texCache.set(key, t);
  return t;
}
/** Normal map from a height canvas drawer (grayscale, white = high). */
export function normalTexFromHeight(key, w, h, drawHeight, strength = 2, repeat) {
  return canvasTex(key, w, h, (g) => {
    const c = document.createElement('canvas'); c.width = w; c.height = h;
    const hg = c.getContext('2d'); drawHeight(hg, w, h);
    const src = hg.getImageData(0, 0, w, h).data;
    const out = g.createImageData(w, h);
    const H = (x, y) => src[(((y + h) % h) * w + ((x + w) % w)) * 4] / 255;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const dx = (H(x + 1, y) - H(x - 1, y)) * strength;
      const dy = (H(x, y + 1) - H(x, y - 1)) * strength;
      const l = Math.hypot(dx, dy, 1);
      const i = (y * w + x) * 4;
      out.data[i] = (-dx / l * 0.5 + 0.5) * 255;
      out.data[i + 1] = (dy / l * 0.5 + 0.5) * 255;
      out.data[i + 2] = (1 / l * 0.5 + 0.5) * 255;
      out.data[i + 3] = 255;
    }
    g.putImageData(out, 0, 0);
  }, { srgb: false, repeat });
}
/** Radial soft glow texture (white center -> transparent). */
export function glowTex() {
  return canvasTex('glowtex', 128, 128, (g, w, h) => {
    const gr = g.createRadialGradient(w / 2, h / 2, 0, w / 2, h / 2, w / 2);
    gr.addColorStop(0, 'rgba(255,255,255,1)');
    gr.addColorStop(0.18, 'rgba(255,255,255,0.65)');
    gr.addColorStop(0.45, 'rgba(255,255,255,0.18)');
    gr.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = gr; g.fillRect(0, 0, w, h);
  }, { srgb: false });
}

/** Shade a hex colour: f<1 darker, f>1 lighter. Returns css string. */
export function shade(hex, f) {
  const c = new THREE.Color(hex);
  if (f < 1) c.multiplyScalar(f); else c.lerp(new THREE.Color(1, 1, 1), f - 1);
  return '#' + c.getHexString();
}
/** Lighten/darken by HSL lightness offset (keeps hue; good for hair/cloth variants). */
export function tint(hex, dl, ds = 0) {
  const c = new THREE.Color(hex); c.offsetHSL(0, ds, dl); return '#' + c.getHexString();
}
export const css = (hex) => '#' + new THREE.Color(hex).getHexString();

/** Rounded rect path helper for 2D canvas. */
export function rrect(g, x, y, w, h, r) {
  g.beginPath();
  g.moveTo(x + r, y); g.lineTo(x + w - r, y); g.quadraticCurveTo(x + w, y, x + w, y + r);
  g.lineTo(x + w, y + h - r); g.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  g.lineTo(x + r, y + h); g.quadraticCurveTo(x, y + h, x, y + h - r);
  g.lineTo(x, y + r); g.quadraticCurveTo(x, y, x + r, y); g.closePath();
}

/** Put a mesh with shadows on/off conveniently. */
export function mesh(geo, material, { cast = true, receive = true } = {}) {
  const m = new THREE.Mesh(geo, material);
  m.castShadow = cast; m.receiveShadow = receive;
  return m;
}

/** Simple orbit/look camera helper: place camera at pos looking at target, with roll (rad). */
export function aimCamera(cam, pos, target, roll = 0) {
  cam.position.copy(pos);
  cam.up.set(0, 1, 0);
  cam.lookAt(target);
  if (roll) cam.rotateZ(roll);
  cam.updateMatrixWorld();
}

/**
 * Frame a subject: camera at `pos`, aimed so that world point `subject` lands at normalized screen
 * position (sx, sy) where (0,0) = top-left, (0.5,0.5) = centre. Use sy≈0.36-0.42 for faces in a
 * vertical frame (caption band sits at ~0.55-0.70). Call after setting fov/aspect.
 */
export function aimAt(cam, pos, subject, { sx = 0.5, sy = 0.4, roll = 0 } = {}) {
  cam.position.copy(pos); cam.up.set(0, 1, 0);
  cam.lookAt(subject);
  cam.updateProjectionMatrix();
  const ty = Math.tan((cam.fov * Math.PI) / 360);
  const tx = ty * cam.aspect;
  const ay = Math.atan((1 - 2 * sy) * ty); // subject above centre => pitch camera down
  const ax = Math.atan((2 * sx - 1) * tx);
  cam.rotateY(ax);
  cam.rotateX(-ay);
  if (roll) cam.rotateZ(roll);
  cam.updateMatrixWorld();
  // autofocus: record the subject's view depth; post.js focuses there unless the shot sets post.dof.focus
  const vz = -_af.copy(subject).applyMatrix4(cam.matrixWorldInverse).z;
  if (vz > 0) cam.userData.focus = vz;
}
const _af = new THREE.Vector3();
/** Set the camera's autofocus distance to a world point (view depth) without moving the camera. */
export function focusOn(cam, point) {
  cam.updateMatrixWorld();
  const vz = -_af.copy(point).applyMatrix4(cam.matrixWorldInverse).z;
  if (vz > 0) cam.userData.focus = vz;
  return vz;
}

export const V3 = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);

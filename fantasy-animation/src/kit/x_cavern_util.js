// Helpers for the cavern + dragon: 2D noise, loft / tapered-tube geometry, painted textures
// (dragon scales, rusted iron, cave rock, runes), giant chain links laid along curves.
// Everything deterministic (seeded) and built once.
import * as THREE from 'three';
import { makeRng, hash, hash01, canvasTex, normalTexFromHeight, TAU, clamp, lerp, smoothstep } from './core.js';

// ---------------------------------------------------------------- noise
/** Smooth 2D value noise in ~[-1,1]. */
export function noise2(x, y, seed = 0) {
  const ix = Math.floor(x), iy = Math.floor(y), fx = x - ix, fy = y - iy;
  const h = (a, b) => hash01(a, b, seed) * 2 - 1;
  const u = fx * fx * (3 - 2 * fx), v = fy * fy * (3 - 2 * fy);
  const a = h(ix, iy), b = h(ix + 1, iy), c = h(ix, iy + 1), d = h(ix + 1, iy + 1);
  return lerp(lerp(a, b, u), lerp(c, d, u), v);
}
export function fbm2(x, y, seed = 0, oct = 3) {
  let s = 0, a = 0.5, f = 1, n = 0;
  for (let i = 0; i < oct; i++) { s += noise2(x * f, y * f, seed + i * 17) * a; n += a; a *= 0.5; f *= 2.03; }
  return s / n;
}

// ---------------------------------------------------------------- loft geometry
/**
 * Loft a list of cross-sections (each an array of N THREE.Vector3, same N, same winding) into a
 * closed-ring surface. uRepeat along the sections, vRepeat around. Caps fan to the centroid.
 */
export function loftGeometry(sections, { capStart = true, capEnd = true, uRepeat = 1, vRepeat = 1 } = {}) {
  const S = sections.length, N = sections[0].length;
  const pos = [], uv = [], idx = [];
  const cents = sections.map((s) => s.reduce((a, p) => a.add(p), new THREE.Vector3()).multiplyScalar(1 / N));
  const us = [0];
  for (let i = 1; i < S; i++) us.push(us[i - 1] + cents[i].distanceTo(cents[i - 1]));
  const L = us[S - 1] || 1;
  for (let s = 0; s < S; s++) {
    for (let i = 0; i <= N; i++) {
      const p = sections[s][i % N];
      pos.push(p.x, p.y, p.z); uv.push((us[s] / L) * uRepeat, (i / N) * vRepeat);
    }
  }
  const row = N + 1;
  for (let s = 0; s < S - 1; s++) for (let i = 0; i < N; i++) {
    const a = s * row + i, b = a + 1, c = a + row, d = c + 1;
    idx.push(a, c, b, b, c, d);
  }
  const cap = (s, flip) => {
    // separate ring vertices with planar UVs (avoids a radial smear of the texture)
    const ci = pos.length / 3; const c = cents[s];
    pos.push(c.x, c.y, c.z); uv.push(0.5, 0.5);
    const sc = 0.04 * Math.max(uRepeat, vRepeat, 1);
    for (let i = 0; i < N; i++) { const p = sections[s][i]; pos.push(p.x, p.y, p.z); uv.push(0.5 + (p.x - c.x) * sc, 0.5 + (p.y - c.y) * sc); }
    for (let i = 0; i < N; i++) {
      const a = ci + 1 + i, b = ci + 1 + ((i + 1) % N);
      if (flip) idx.push(ci, a, b); else idx.push(ci, b, a);
    }
  };
  if (capStart) cap(0, true);
  if (capEnd) cap(S - 1, false);
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

/**
 * Tapered tube along a curve: radius(s) (s 0..1) and optional squash [sx,sy](s) in the frame.
 * Returns loft geometry. radial = segments around, steps = along.
 */
export function taperTube(curve, radius, { steps = 40, radial = 12, uRepeat = 1, vRepeat = 1, squash = null, capStart = true, capEnd = true, bump = null, up = new THREE.Vector3(0, 1, 0) } = {}) {
  const sections = [];
  const P = new THREE.Vector3(), T = new THREE.Vector3(), Nn = new THREE.Vector3(), B = new THREE.Vector3();
  for (let i = 0; i <= steps; i++) {
    const s = i / steps;
    curve.getPointAt(s, P); curve.getTangentAt(s, T).normalize();
    // frame: N = up projected perpendicular to T (stable for our mostly-horizontal tubes)
    Nn.copy(up).addScaledVector(T, -up.dot(T));
    if (Nn.lengthSq() < 1e-4) Nn.set(1, 0, 0).addScaledVector(T, -T.x);
    Nn.normalize(); B.crossVectors(T, Nn).normalize();
    const r = typeof radius === 'function' ? radius(s) : radius;
    const sq = squash ? squash(s) : [1, 1];
    const sec = [];
    for (let j = 0; j < radial; j++) {
      const a = (j / radial) * TAU;
      const bm = bump ? bump(s, a) : 1;
      const x = Math.cos(a) * r * sq[0] * bm, y = Math.sin(a) * r * sq[1] * bm;
      sec.push(P.clone().addScaledVector(B, x).addScaledVector(Nn, y));
    }
    sections.push(sec);
  }
  return loftGeometry(sections, { uRepeat, vRepeat, capStart, capEnd });
}

// ---------------------------------------------------------------- textures
/** Overlapping dragon scales: kind 'map' (dark scales, gold rims), 'emis' (gold rims only), 'height'. */
function drawScales(g, w, h, kind, seed = 3) {
  const r = makeRng(seed);
  g.fillStyle = kind === 'map' ? '#0d0f12' : '#000'; g.fillRect(0, 0, w, h);
  const cols = 8, rows = 10, sw = w / cols, sh = h / rows;
  for (let j = rows + 1; j >= -1; j--) {
    for (let i = -1; i <= cols; i++) {
      const cx = (i + (j % 2 ? 0.5 : 0)) * sw, cy = j * sh;
      for (const ox of [0, -w, w]) for (const oy of [0, h, -h]) {
        const x = cx + ox, y = cy + oy;
        if (x < -sw || x > w + sw || y < -sh * 1.6 || y > h + sh) continue;
        const v = r();
        g.beginPath();
        // shield-shaped scale pointing down (+y)
        g.moveTo(x - sw * 0.56, y - sh * 0.15);
        g.quadraticCurveTo(x - sw * 0.6, y + sh * 0.85, x, y + sh * 1.25);
        g.quadraticCurveTo(x + sw * 0.6, y + sh * 0.85, x + sw * 0.56, y - sh * 0.15);
        g.closePath();
        if (kind === 'map') {
          const gr = g.createLinearGradient(x, y - sh * 0.2, x, y + sh * 1.2);
          const base = v < 0.15 ? [34, 30, 46] : v < 0.3 ? [22, 34, 40] : [26, 28, 34];
          gr.addColorStop(0, `rgb(${base[0] * 0.5},${base[1] * 0.5},${base[2] * 0.5})`);
          gr.addColorStop(0.6, `rgb(${base[0]},${base[1]},${base[2]})`);
          gr.addColorStop(1, `rgb(${base[0] * 1.5},${base[1] * 1.4},${base[2] * 1.3})`);
          g.fillStyle = gr; g.fill();
          g.lineWidth = 2.2 + v * 1.5; g.strokeStyle = `rgba(${200 + v * 40},${140 + v * 30},${50},0.85)`; g.stroke();
        } else if (kind === 'emis') {
          g.fillStyle = '#000'; g.fill();
          const k = v < 0.35 ? 0.35 : 0.85;
          g.lineWidth = 2.0; g.strokeStyle = `rgba(255,${170 + v * 40},70,${k})`; g.stroke();
        } else {
          const gr = g.createRadialGradient(x, y + sh * 0.2, 1, x, y + sh * 0.6, sw * 0.8);
          gr.addColorStop(0, '#fff'); gr.addColorStop(0.8, '#888'); gr.addColorStop(1, '#222');
          g.fillStyle = gr; g.fill();
          g.lineWidth = 2; g.strokeStyle = '#111'; g.stroke();
        }
      }
    }
  }
}
export const scaleTex = () => canvasTex('dragonScales', 512, 512, (g, w, h) => drawScales(g, w, h, 'map'), { repeat: [1, 1] });
export const scaleEmis = () => canvasTex('dragonScalesE', 512, 512, (g, w, h) => drawScales(g, w, h, 'emis'), { repeat: [1, 1] });
export const scaleNorm = () => normalTexFromHeight('dragonScalesN', 512, 512, (g, w, h) => drawScales(g, w, h, 'height'), 3, [1, 1]);

/** Rusted iron (tile). */
export const rustTex = () => canvasTex('rustIron', 512, 256, (g, w, h) => {
  const r = makeRng(91);
  g.fillStyle = '#3b302b'; g.fillRect(0, 0, w, h);
  for (let i = 0; i < 2200; i++) {
    const x = r() * w, y = r() * h, s = 2 + r() * 14;
    const v = r();
    g.fillStyle = v < 0.45 ? `rgba(${120 + r() * 60},${55 + r() * 30},${20},${0.12 + r() * 0.2})`
      : v < 0.75 ? `rgba(25,20,20,${0.15 + r() * 0.2})` : `rgba(${90 + r() * 30},${70},${60},${0.1 + r() * 0.15})`;
    g.beginPath(); g.ellipse(x, y, s, s * (0.4 + r() * 0.8), r() * 3, 0, TAU); g.fill();
  }
  // vertical rust streaks
  for (let i = 0; i < 60; i++) {
    const x = r() * w, y = r() * h, l = 20 + r() * 80;
    const gr = g.createLinearGradient(x, y, x, y + l);
    gr.addColorStop(0, 'rgba(160,80,30,0.35)'); gr.addColorStop(1, 'rgba(160,80,30,0)');
    g.fillStyle = gr; g.fillRect(x, y, 2 + r() * 4, l);
  }
}, { repeat: [1, 1] });
export const rustNorm = () => normalTexFromHeight('rustIronN', 256, 128, (g, w, h) => {
  const r = makeRng(92);
  g.fillStyle = '#888'; g.fillRect(0, 0, w, h);
  for (let i = 0; i < 900; i++) { const v = r() < 0.5 ? 40 : 200; g.fillStyle = `rgba(${v},${v},${v},0.25)`; g.beginPath(); g.arc(r() * w, r() * h, 1 + r() * 5, 0, TAU); g.fill(); }
}, 2.5, [1, 1]);

/** Rune strip emissive for chain links: gold glyphs along u, both sides (v 0.25 / 0.75). */
export const runeTex = () => canvasTex('chainRunes', 512, 128, (g, w, h) => {
  const r = makeRng(7);
  g.fillStyle = '#000'; g.fillRect(0, 0, w, h);
  g.strokeStyle = '#ffffff'; g.lineCap = 'round'; g.lineJoin = 'round';
  for (const vy of [0.25, 0.75]) {
    for (let i = 0; i < 9; i++) {
      const cx = (i + 0.5) * (w / 9), cy = vy * h, s = h * 0.17;
      g.lineWidth = 3.2;
      g.beginPath();
      const n = 3 + Math.floor(r() * 3);
      let px = cx + (r() - 0.5) * s, py = cy - s;
      g.moveTo(px, py);
      for (let k = 0; k < n; k++) { px = cx + (r() - 0.5) * s * 1.6; py = cy - s + (k + 1) * (2 * s / n); g.lineTo(px, py); }
      g.stroke();
      if (r() < 0.6) { g.beginPath(); g.arc(cx, cy, s * 0.45, 0, TAU); g.stroke(); }
      g.beginPath(); g.moveTo(cx - s * 0.6, cy + (r() - 0.5) * s); g.lineTo(cx + s * 0.6, cy + (r() - 0.5) * s); g.stroke();
    }
  }
}, { repeat: [1, 1] });

/** Cave rock (dark blue-grey strata + cracks). */
function drawRock(g, w, h, height) {
  const r = makeRng(height ? 55 : 54);
  g.fillStyle = height ? '#777' : '#2a2f3a'; g.fillRect(0, 0, w, h);
  for (let i = 0; i < 1600; i++) {
    const x = r() * w, y = r() * h, s = 3 + r() * 22;
    const v = r();
    if (height) g.fillStyle = `rgba(${v < 0.5 ? 0 : 255},${v < 0.5 ? 0 : 255},${v < 0.5 ? 0 : 255},0.07)`;
    else g.fillStyle = v < 0.5 ? `rgba(15,18,26,${0.15 + r() * 0.2})` : v < 0.85 ? `rgba(70,78,96,${0.1 + r() * 0.15})` : `rgba(60,70,110,${0.15})`;
    g.beginPath(); g.ellipse(x, y, s, s * (0.3 + r() * 0.5), (r() - 0.5) * 0.4, 0, TAU); g.fill();
    if (x < s) { g.beginPath(); g.ellipse(x + w, y, s, s * 0.5, 0, 0, TAU); g.fill(); }
  }
  // cracks
  g.strokeStyle = height ? 'rgba(0,0,0,0.8)' : 'rgba(8,10,16,0.75)';
  for (let i = 0; i < 26; i++) {
    let x = r() * w, y = r() * h; g.lineWidth = 1 + r() * 2.5; g.beginPath(); g.moveTo(x, y);
    for (let k = 0; k < 7; k++) { x += (r() - 0.5) * 50; y += (r() - 0.3) * 30; g.lineTo(x, y); }
    g.stroke();
  }
}
export const rockTex = (rep = [1, 1], key = 'a') => canvasTex('caveRock' + key, 512, 512, (g, w, h) => drawRock(g, w, h, false), { repeat: rep });
export const rockNorm = (rep = [1, 1], key = 'a') => normalTexFromHeight('caveRockN' + key, 256, 256, (g, w, h) => drawRock(g, w, h, true), 2.5, rep);

// ---------------------------------------------------------------- chains
class StadiumCurve extends THREE.Curve {
  constructor(len, rad) { super(); this.len = len; this.rad = rad; }
  getPoint(t, target = new THREE.Vector3()) {
    // closed loop in the XY plane, long axis X: straight (len) + semicircle + straight + semicircle
    const L = this.len, R = this.rad, P = 2 * L + TAU * R;
    let d = t * P;
    if (d < L) return target.set(-L / 2 + d, R, 0);
    d -= L;
    if (d < Math.PI * R) { const a = Math.PI / 2 - d / R; return target.set(L / 2 + Math.cos(a) * R, Math.sin(a) * R, 0); }
    d -= Math.PI * R;
    if (d < L) return target.set(L / 2 - d, -R, 0);
    d -= L;
    const a = -Math.PI / 2 - d / R; return target.set(-L / 2 + Math.cos(a) * R, Math.sin(a) * R, 0);
  }
}
/** Link dimensions for a chain of a given scale (scale 1: outer length 8.5 m, width 5.3 m). */
export function linkDims(scale = 1) {
  const L = 3.2 * scale, R = 1.9 * scale, rb = 0.75 * scale;
  return { L, R, rb, pitch: L + 2 * (R - rb) + 0.25 * scale, outerLen: L + 2 * (R + rb), outerW: 2 * (R + rb) };
}
export function linkGeometry(scale = 1) {
  const d = linkDims(scale);
  return new THREE.TubeGeometry(new StadiumCurve(d.L, d.R), 56, d.rb, 10, true);
}

const _m4 = new THREE.Matrix4(), _q = new THREE.Quaternion(), _q2 = new THREE.Quaternion(), _s = new THREE.Vector3();
const _x = new THREE.Vector3(1, 0, 0), _z = new THREE.Vector3(0, 0, 1);
/**
 * Lay chain links along a curve. Returns list of {pos, quat} transforms (link long axis = tangent,
 * alternating 90° twist). opts: scale, seed, start (0..1), end, sag twist jitter.
 */
export function chainTransforms(curve, { scale = 1, seed = 1, start = 0, end = 1, up = new THREE.Vector3(0, 1, 0) } = {}) {
  const d = linkDims(scale);
  const total = curve.getLength() * (end - start);
  const n = Math.max(1, Math.floor(total / d.pitch));
  const out = [];
  const r = makeRng(hash('chain' + seed));
  const T = new THREE.Vector3(), P = new THREE.Vector3(), N = new THREE.Vector3(), B = new THREE.Vector3();
  const base = r() * TAU;
  for (let i = 0; i < n; i++) {
    const u = start + ((i + 0.5) / n) * (end - start);
    curve.getPointAt(u, P); curve.getTangentAt(u, T).normalize();
    N.copy(up).addScaledVector(T, -up.dot(T)); if (N.lengthSq() < 1e-4) N.set(1, 0, 0); N.normalize();
    B.crossVectors(T, N);
    // basis: X = tangent, Y = N (or B for alternate links), Z = cross
    const twist = (i % 2 ? Math.PI / 2 : 0) + (r() - 0.5) * 0.12 + base * 0;
    const Y = N.clone().multiplyScalar(Math.cos(twist)).addScaledVector(B, Math.sin(twist));
    const Z = new THREE.Vector3().crossVectors(T, Y);
    _m4.makeBasis(T, Y, Z);
    const q = new THREE.Quaternion().setFromRotationMatrix(_m4);
    out.push({ pos: P.clone(), quat: q, i, u });
  }
  return out;
}

/** Catenary-ish curve between a and b with sag (m) and optional extra mid points. */
export function sagCurve(a, b, sag, steps = 12) {
  const pts = [];
  for (let i = 0; i <= steps; i++) {
    const s = i / steps;
    const p = new THREE.Vector3().lerpVectors(a, b, s);
    p.y -= sag * 4 * s * (1 - s) * (1 + 0.15 * (1 - 2 * s) * (1 - 2 * s) * 0);
    pts.push(p);
  }
  return new THREE.CatmullRomCurve3(pts, false, 'centripetal');
}

let _chainMats = null;
/** Shared chain materials: { iron, rune } (rune material's emissiveIntensity is driven by setRuneGlow). */
export function chainMaterials() {
  // Not cached across shots on purpose: rune glow is animated per shot.
  const map = rustTex(); const nm = rustNorm();
  const iron = new THREE.MeshStandardMaterial({ color: 0xe0cfc0, map, normalMap: nm, normalScale: new THREE.Vector2(0.6, 0.6), roughness: 0.7, metalness: 0.25 });
  const rmap = runeTex();
  const rune = new THREE.MeshStandardMaterial({ color: 0xe0cfc0, map, normalMap: nm, normalScale: new THREE.Vector2(0.6, 0.6), roughness: 0.7, metalness: 0.25, emissive: 0xffc24a, emissiveMap: rmap, emissiveIntensity: 0.15 });
  return { iron, rune };
}

/**
 * Build instanced chain meshes from a list of transforms groups. Every `runeEvery`-th link uses
 * the rune material. Returns { group, count }.
 */
export function buildChainMeshes(transformLists, mats, { scale = 1, runeEvery = 3, cast = false } = {}) {
  const geo = linkGeometry(scale);
  const all = transformLists.flat();
  const runeList = all.filter((t, k) => runeEvery && (t.i % runeEvery === 1));
  const ironList = all.filter((t) => !(runeEvery && (t.i % runeEvery === 1)));
  const group = new THREE.Group();
  for (const [list, m] of [[ironList, mats.iron], [runeList, mats.rune]]) {
    if (!list.length) continue;
    const im = new THREE.InstancedMesh(geo, m, list.length);
    list.forEach((tr, k) => { _m4.compose(tr.pos, tr.quat, _s.set(1, 1, 1)); im.setMatrixAt(k, _m4); });
    im.instanceMatrix.needsUpdate = true; im.castShadow = cast; im.receiveShadow = false;
    im.frustumCulled = false;
    group.add(im);
  }
  return { group, count: all.length };
}

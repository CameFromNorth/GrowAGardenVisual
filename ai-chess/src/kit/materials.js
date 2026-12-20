// PBR materials library: procedural, tileable albedo + normal + roughness maps (generated once per page,
// cached), stylised (clean, slightly chunky) rather than photoreal noise.
//
//   import { mat, applyEnv, worldUV } from './materials.js';
//   const m = mat.planks({ color: '#8a5a34', repeat: [2, 1] });   // cached: same opts => same instance
//   applyEnv(scene, { intensity: 0.35 });                         // night-sky / warm-ground reflections
//
// Albedo maps are near-neutral "detail" (≈0.75–1.0) multiplied by material.color, so any colour shares one
// texture set. Exceptions: paper with a pattern (colours baked), glassWarm (emissive gradient, UV 0..1 per face).
// One texture tile ≈ 1 m for planks/timber/wood/plaster/stone/roof/bark/snow/ice, ≈ 1.2 m for cobble (≈ 8×8 setts),
// ≈ 0.25 m for iron/gold, ≈ 5 cm for cloth. Box/primitive UVs are 0..1 per face, so either pass `repeat`
// or call `worldUV(geometry, metresPerTile)` once on the geometry (box-projected world-scale UVs).
import * as THREE from 'three';

const N_DEFAULT = 512;

// ------------------------------------------------------------------ deterministic tileable noise
function ih(x, y, s) { // integer hash -> [0,1)
  let h = Math.imul(x | 0, 374761393) ^ Math.imul(y | 0, 668265263) ^ Math.imul(s | 0, 2147483647);
  h = Math.imul(h ^ (h >>> 13), 1274126177); h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}
const mod = (a, p) => ((a % p) + p) % p;
const sstep = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);
/** value noise with integer periods px, py (tileable on [0,px)×[0,py)). */
function vn(x, y, px, py, s) {
  const xi = Math.floor(x), yi = Math.floor(y), fx = x - xi, fy = y - yi;
  const x0 = mod(xi, px), x1 = mod(xi + 1, px), y0 = mod(yi, py), y1 = mod(yi + 1, py);
  const u = fx * fx * (3 - 2 * fx), v = fy * fy * (3 - 2 * fy);
  const a = ih(x0, y0, s), b = ih(x1, y0, s), c = ih(x0, y1, s), d = ih(x1, y1, s);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}
/** fbm on uv in [0,1): base periods px,py, octaves oct. returns ~[0,1]. */
function fbm(u, v, px, py, oct, s) {
  let sum = 0, amp = 0.5, tot = 0;
  for (let o = 0; o < oct; o++) { sum += amp * vn(u * px, v * py, px, py, s + o * 31); tot += amp; amp *= 0.5; px *= 2; py *= 2; }
  return sum / tot;
}
/** Tileable jittered-grid Voronoi: n×m cells. Returns {f1, f2, id, cx, cy} (distances in cell units). */
function voronoi(u, v, n, m, s, jit = 0.8, out = {}) {
  const x = u * n, y = v * m, xi = Math.floor(x), yi = Math.floor(y);
  let f1 = 9, f2 = 9, id = 0;
  for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
    const cx = xi + i, cy = yi + j, wx = mod(cx, n), wy = mod(cy, m);
    const px = cx + 0.5 + (ih(wx, wy, s) - 0.5) * jit, py = cy + 0.5 + (ih(wx, wy, s + 7) - 0.5) * jit;
    const dx = x - px, dy = y - py;
    // slightly squarish metric => chunky setts
    const d = Math.pow(Math.pow(Math.abs(dx), 3) + Math.pow(Math.abs(dy), 3), 1 / 3);
    if (d < f1) { f2 = f1; f1 = d; id = wx + wy * n; } else if (d < f2) f2 = d;
  }
  out.f1 = f1; out.f2 = f2; out.id = id; return out;
}

// ------------------------------------------------------------------ texture building
function field(N) { return { N, h: new Float32Array(N * N), a: new Float32Array(N * N * 3), r: new Float32Array(N * N).fill(1), m: null }; }
function blurH(F, passes = 1) { // small box blur (wrap) of height to soften aliasing
  const { N, h } = F; const t = new Float32Array(N * N);
  for (let p = 0; p < passes; p++) {
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) t[y * N + x] = (h[y * N + mod(x - 1, N)] + 2 * h[y * N + x] + h[y * N + mod(x + 1, N)]) * 0.25;
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) h[y * N + x] = (t[mod(y - 1, N) * N + x] + 2 * t[y * N + x] + t[mod(y + 1, N) * N + x]) * 0.25;
  }
}
function toTex(data, N, srgb) {
  const t = new THREE.DataTexture(data, N, N, THREE.RGBAFormat, THREE.UnsignedByteType);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true;
  t.anisotropy = 4; t.flipY = false;
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  t.needsUpdate = true;
  return t;
}
/** F -> { map, normalMap, roughnessMap, metalnessMap? } ; strength = normal steepness (height units per pixel). */
function bake(F, strength) {
  const { N, h, a, r } = F;
  const A = new Uint8Array(N * N * 4), NM = new Uint8Array(N * N * 4), R = new Uint8Array(N * N * 4);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const i = y * N + x, o = i * 4;
    A[o] = clamp01(a[i * 3]) * 255; A[o + 1] = clamp01(a[i * 3 + 1]) * 255; A[o + 2] = clamp01(a[i * 3 + 2]) * 255; A[o + 3] = 255;
    const dx = (h[y * N + mod(x + 1, N)] - h[y * N + mod(x - 1, N)]) * strength;
    const dy = (h[mod(y + 1, N) * N + x] - h[mod(y - 1, N) * N + x]) * strength;
    const l = Math.hypot(dx, dy, 1);
    // DataTexture rows: y=0 is v=0 (flipY false). +v up in tangent space => green = -dHeight/dv
    NM[o] = (-dx / l * 0.5 + 0.5) * 255; NM[o + 1] = (-dy / l * 0.5 + 0.5) * 255; NM[o + 2] = (1 / l * 0.5 + 0.5) * 255; NM[o + 3] = 255;
    const rv = clamp01(r[i]) * 255; R[o] = rv; R[o + 1] = rv; R[o + 2] = rv; R[o + 3] = 255;
  }
  return { map: toTex(A, N, true), normalMap: toTex(NM, N, false), roughnessMap: toTex(R, N, false) };
}
const setA = (F, i, v, cr = 1, cg = 1, cb = 1) => { F.a[i * 3] = v * cr; F.a[i * 3 + 1] = v * cg; F.a[i * 3 + 2] = v * cb; };

// ------------------------------------------------------------------ generators (uv in [0,1), pixel index i)
function each(F, fn) { const { N } = F; for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) fn((x + 0.5) / N, (y + 0.5) / N, y * N + x, x, y); }

function woodLines(u, v, s, across, along, warp) { // grain value 0..1 (1 = light earlywood, dips = thin dark latewood lines)
  const w = (fbm(u, v, 2, 1, 3, s) - 0.5) * warp * 2.2 + (fbm(u, v, 6, 2, 2, s + 5) - 0.5) * warp * 0.6;
  const x = u * across + w + Math.sin(v * Math.PI * 2 + s) * 0.3;
  const ring = Math.floor(x), f = x - ring;
  const wid = 0.1 + 0.18 * ih(ring, 3, s); // latewood band width varies per ring
  const late = sstep(1 - wid - 0.08, 1 - wid, f) * (1 - sstep(0.96, 1.0, f));
  const fibre = fbm(u, v, 96, along, 2, s + 9);
  const tone = 0.9 + 0.1 * ih(ring, 5, s);
  return clamp01(tone * (1 - 0.55 * late) + (fibre - 0.5) * 0.18);
}

const GEN = {
  planks(F, s) { // 5 vertical boards per tile, gaps, end seams, knots
    const B = 5, N = F.N, gap = 2.6 / N;
    const knots = [];
    for (let b = 0; b < B; b++) { const r = (k) => ih(b, k, s + 101); if (r(1) < 0.75) knots.push([b, (b + 0.3 + r(2) * 0.4) / B, r(3), 0.010 + r(4) * 0.012]); }
    each(F, (u, v, i) => {
      const bu = u * B, b = Math.floor(bu), lu = bu - b;
      const tone = 0.80 + 0.2 * ih(b, 0, s), hueW = ih(b, 9, s);
      const seamV = ih(b, 2, s), dvSeam = Math.abs(((v - seamV + 1.5) % 1) - 0.5) * 2; // 0 at seam
      const seamD = Math.min(Math.abs(v - seamV), 1 - Math.abs(v - seamV));
      const edgeD = Math.min(lu, 1 - lu) / B; // in uv
      // knots
      let kd = 0, warp = 0;
      for (const k of knots) if (k[0] === b) {
        const dx = (u - k[1]), dy = Math.min(Math.abs(v - k[2]), 1 - Math.abs(v - k[2])) * 0.45;
        const d = Math.hypot(dx, dy); kd = Math.max(kd, 1 - sstep(k[3] * 0.35, k[3] * 0.6, d)); warp += (k[3] * k[3] * 5) / (d + k[3] * 0.7) * Math.sign(dx) * Math.exp(-d / (k[3] * 4));
      }
      const g = woodLines(u + warp * 0.5, v + b * 0.37, s + b, B * 4 + b, 6, 1.2);
      const bevel = sstep(0, 0.010, edgeD) * sstep(0, 0.006, seamD);
      let hgt = 0.15 + 0.7 * bevel + (g - 0.5) * 0.05 - kd * 0.06 + (lu - 0.5) * (lu - 0.5) * -0.15;
      let al = tone * (0.74 + 0.26 * g) * (1 - 0.45 * kd);
      al *= 0.86 + 0.14 * fbm(u, v, 2, 4, 3, s + 50); // soft weathering
      if (edgeD < gap) { hgt = 0; al = 0.16; }
      else if (seamD < 0.003) { hgt = 0.05; al *= 0.4; }
      al *= 0.75 + 0.25 * bevel;
      F.h[i] = hgt;
      setA(F, i, al, 1.0 + 0.04 * g, 0.98, 0.92 - 0.06 * hueW - 0.05 * g);
      F.r[i] = edgeD < gap ? 1 : 0.86 + 0.12 * (1 - g);
    });
  },
  timber(F, s) { // dark structural beam: coarse grain, cracks
    each(F, (u, v, i) => {
      const g = woodLines(u, v, s, 7, 4, 1.6);
      const cr = fbm(u, v, 12, 1, 3, s + 3); const crack = 1 - sstep(0.004, 0.014, Math.abs(cr - 0.5));
      const ck = crack * sstep(0.5, 0.68, fbm(u, v, 3, 2, 2, s + 8));
      const blot = fbm(u, v, 4, 4, 4, s + 11);
      F.h[i] = 0.5 + (g - 0.5) * 0.18 + (blot - 0.5) * 0.25 - ck * 0.45;
      const al = (0.66 + 0.26 * g) * (0.78 + 0.3 * blot) * (1 - 0.6 * ck);
      setA(F, i, al, 1.0, 0.97, 0.93);
      F.r[i] = 0.82 + 0.18 * blot;
    });
  },
  wood(F, s) { // smooth fine grain (furniture, shafts)
    each(F, (u, v, i) => {
      const g = woodLines(u, v, s, 10, 8, 0.8);
      const b = fbm(u, v, 3, 3, 3, s + 4);
      F.h[i] = 0.5 + (g - 0.5) * 0.06 + (b - 0.5) * 0.06;
      setA(F, i, (0.76 + 0.24 * g) * (0.9 + 0.12 * b), 1.02, 0.98, 0.92);
      F.r[i] = 0.62 + 0.18 * (1 - g);
    });
  },
  plaster(F, s) {
    each(F, (u, v, i) => {
      const lo = fbm(u, v, 3, 3, 5, s), hi = fbm(u, v, 24, 24, 3, s + 1), tr = fbm(u, v, 6, 9, 3, s + 2);
      const stain = sstep(0.5, 0.85, fbm(u, v, 2, 2, 3, s + 3));
      F.h[i] = lo * 0.55 + hi * 0.25 + sstep(0.45, 0.6, tr) * 0.2;
      setA(F, i, (0.88 + 0.08 * lo + 0.04 * hi) * (1 - 0.06 * stain), 1.0, 0.99 - 0.01 * stain, 0.97 - 0.03 * stain);
      F.r[i] = 0.88 + 0.12 * hi;
    });
  },
  stone(F, s) { // ashlar: 4 rows x 2 blocks, running bond, mortar
    const R = 4, C = 2, mor = 0.012;
    each(F, (u, v, i) => {
      const row = Math.floor(v * R), lv = v * R - row;
      const off = row % 2 ? 0.5 : 0; const cu = u * C + off, col = Math.floor(cu), lu = cu - col, colW = mod(col, C);
      const ex = Math.min(lu, 1 - lu) / C, ey = Math.min(lv, 1 - lv) / R; // uv distance to block edge
      const chip = (fbm(u, v, 16, 16, 2, s + 5) - 0.5) * 0.012;
      const e = Math.min(ex, ey) + chip;
      const tone = 0.78 + 0.22 * ih(colW, row, s), surf = fbm(u, v, 10, 10, 4, s + row * 3 + colW);
      const bev = sstep(mor, mor + 0.022, e);
      if (e < mor) { F.h[i] = 0.06 * fbm(u, v, 40, 40, 1, s); setA(F, i, 0.52, 1, 0.98, 0.95); F.r[i] = 1; return; }
      F.h[i] = 0.25 + 0.55 * Math.sqrt(bev) + (surf - 0.5) * 0.22;
      const al = tone * (0.8 + 0.25 * surf) * (0.82 + 0.18 * bev);
      setA(F, i, al, 1.0, 0.985, 0.96 + 0.06 * ih(colW, row, s + 3));
      F.r[i] = 0.78 + 0.22 * surf;
    });
  },
  cobble(F, s) { // ~8x8 rounded setts; F.wet => glossy tops
    const n = 8, o = {};
    each(F, (u, v, i) => {
      voronoi(u, v, n, n, s, 0.55, o);
      const edge = (o.f2 - o.f1) * 0.5; // cell units
      const dome = Math.sqrt(sstep(0.035, 0.28, edge));
      const tone = 0.72 + 0.28 * ih(o.id, 1, s), surf = fbm(u, v, 24, 24, 3, s + 2);
      const gap = edge < 0.035;
      F.h[i] = gap ? 0.02 : 0.15 + 0.75 * dome + (surf - 0.5) * 0.12;
      const al = gap ? 0.22 : tone * (0.78 + 0.22 * surf) * (0.7 + 0.3 * dome);
      setA(F, i, al, 1.0, 0.99, 0.97 + 0.05 * ih(o.id, 4, s));
      F.r[i] = gap ? 1 : 0.7 + 0.25 * surf - 0.15 * dome;
    });
  },
  roof(F, s) { // 8 rows of staggered shingles, 6 per row
    const R = 8, C = 6;
    each(F, (u, v, i) => {
      const fv = 1 - v; // v=1 is top of the tile in three's UV (top of a box face) -> rows run downwards
      const row = Math.floor(fv * R), f = fv * R - row; // f 0 = top of shingle (under previous), 1 = bottom edge
      const cu = u * C + (row % 2) * 0.5, col = Math.floor(cu), lu = cu - col, cw = mod(col, C);
      const len = 0.9 + 0.1 * ih(cw, row, s + 2);
      const cx = Math.abs(lu - 0.5) * 2; // 0 center .. 1 side
      const round = 1 - 0.18 * cx * cx * cx * cx; // rounded bottom corners
      const ff = f / (len * round);
      const side = Math.min(lu, 1 - lu);
      const surf = fbm(u, v, 30, 6, 3, s + row);
      const tone = 0.74 + 0.26 * ih(cw, row, s);
      let hgt, al, ro;
      if (ff > 1 || side < 0.025) { // gap / exposed under-layer
        hgt = 0.02; al = 0.22; ro = 1;
      } else {
        hgt = 0.15 + 0.75 * ff + (surf - 0.5) * 0.08 - (1 - sstep(0.0, 0.06, side)) * 0.2;
        const ao = sstep(0.0, 0.35, f);
        al = tone * (0.55 + 0.45 * ao) * (0.84 + 0.2 * surf);
        ro = 0.8 + 0.2 * surf;
      }
      F.h[i] = hgt; setA(F, i, al, 1, 0.98, 0.96); F.r[i] = ro;
    });
  },
  bark(F, s) { // deep vertical ridges
    each(F, (u, v, i) => {
      const w = fbm(u, v, 4, 2, 3, s) * 0.18;
      const rid = fbm(u + w, v, 10, 2, 4, s + 1);
      const ridge = 1 - Math.abs(rid * 2 - 1); // ridged
      const fine = fbm(u, v, 40, 10, 2, s + 2);
      const hgt = Math.pow(ridge, 1.6) * 0.85 + fine * 0.15;
      F.h[i] = hgt;
      setA(F, i, (0.42 + 0.58 * Math.pow(hgt, 0.8)) * (0.85 + 0.2 * fine), 1, 0.97, 0.93);
      F.r[i] = 0.85 + 0.15 * (1 - hgt);
    });
  },
  snow(F, s) {
    each(F, (u, v, i) => {
      const lo = fbm(u, v, 4, 4, 4, s), hi = fbm(u, v, 32, 32, 2, s + 1);
      F.h[i] = lo * 0.8 + hi * 0.2;
      const sp = ih(Math.floor(u * F.N), Math.floor(v * F.N), s + 9) < 0.006;
      const al = sp ? 1 : 0.9 + 0.08 * lo + 0.03 * hi;
      setA(F, i, al, 1, 1, 1);
      F.r[i] = sp ? 0.12 : 0.82 + 0.15 * hi;
    });
  },
  ice(F, s) {
    const o = {};
    each(F, (u, v, i) => {
      voronoi(u, v, 5, 5, s, 0.9, o);
      const crack = 1 - sstep(0.0, 0.02, (o.f2 - o.f1) * 0.5);
      const lo = fbm(u, v, 3, 3, 4, s + 1);
      F.h[i] = 0.5 + (lo - 0.5) * 0.3 - crack * 0.25;
      setA(F, i, 0.8 + 0.2 * lo + crack * 0.35, 1, 1, 1);
      F.r[i] = 0.5 + 0.5 * lo + crack * 0.5;
    });
  },
  metal(F, s) { // iron / gold: hammered dents, smudges, scratches
    each(F, (u, v, i) => {
      const dent = fbm(u, v, 6, 6, 3, s), sm = fbm(u, v, 3, 3, 4, s + 1);
      const sc = (1 - sstep(0.002, 0.007, Math.abs(fbm(u, v, 24, 3, 2, s + 2) - 0.5))) * sstep(0.55, 0.75, fbm(u, v, 3, 3, 2, s + 6));
      const rust = sstep(0.62, 0.8, fbm(u, v, 5, 5, 4, s + 3));
      F.h[i] = dent * 0.6 - sc * 0.02;
      F.a[i * 3] = (0.86 + 0.14 * sm + sc * 0.12) * (1 + 0.2 * rust); F.a[i * 3 + 1] = (0.86 + 0.14 * sm + sc * 0.12) * (1 - 0.05 * rust); F.a[i * 3 + 2] = (0.86 + 0.14 * sm + sc * 0.12) * (1 - 0.25 * rust);
      F.r[i] = 0.7 + 0.3 * sm - sc * 0.3 + rust * 0.3;
    });
  },
  cloth(F, s) { // plain weave, 24 threads per tile each way
    const T = 24;
    each(F, (u, v, i) => {
      const x = u * T, y = v * T, ix = Math.floor(x), iy = Math.floor(y), fx = x - ix, fy = y - iy;
      const warpTop = (ix + iy) % 2 === 0;
      const pw = Math.sin(fx * Math.PI), pf = Math.sin(fy * Math.PI); // thread cross-profiles
      const along = warpTop ? Math.sin(fy * Math.PI) : Math.sin(fx * Math.PI);
      const hgt = warpTop ? pw * (0.6 + 0.4 * along) : pf * (0.6 + 0.4 * along);
      const slub = fbm(u, v, 6, 6, 2, s);
      F.h[i] = hgt * 0.85 + slub * 0.15;
      setA(F, i, 0.86 + 0.12 * hgt + 0.04 * (slub - 0.5), 1, 1, 1);
      F.r[i] = 0.9 + 0.1 * (1 - hgt);
    });
  },
  paper(F, s, o) {
    const c1 = new THREE.Color(o.color ?? '#f2ead8'), c2 = new THREE.Color(o.color2 ?? (o.pattern === 'plain' || !o.pattern ? '#f2ead8' : '#f6f1e6'));
    c1.convertLinearToSRGB(); c2.convertLinearToSRGB();
    const pat = o.pattern || 'plain';
    each(F, (u, v, i) => {
      const fib = fbm(u, v, 48, 48, 2, s), lo = fbm(u, v, 3, 3, 3, s + 1);
      let k = 0;
      if (pat === 'stripes') { const d = mod((u + v) * 6, 1); k = sstep(0.0, 0.02, d - 0.5) * (1 - sstep(0.98, 1.0, d)); }
      else if (pat === 'dots') { const x = mod(u * 8 + (Math.floor(v * 8) % 2) * 0.5, 1) - 0.5, y = mod(v * 8, 1) - 0.5; k = 1 - sstep(0.16, 0.19, Math.hypot(x, y)); }
      const sh = 0.93 + 0.05 * lo + 0.03 * fib;
      F.a[i * 3] = (c1.r + (c2.r - c1.r) * k) * sh; F.a[i * 3 + 1] = (c1.g + (c2.g - c1.g) * k) * sh; F.a[i * 3 + 2] = (c1.b + (c2.b - c1.b) * k) * sh;
      F.h[i] = fib * 0.5 + lo * 0.3 + k * 0.05; F.r[i] = 0.9 + 0.1 * fib - k * 0.15;
    });
  },
  glassWarm(F, s) { // albedo is the emissive gradient (bright centre, softer edges, faint frosting)
    each(F, (u, v, i) => {
      const dx = (u - 0.5) * 2, dy = (v - 0.45) * 2;
      const d = Math.min(1, Math.pow(Math.pow(Math.abs(dx), 3) + Math.pow(Math.abs(dy), 3), 1 / 3));
      const fr = fbm(u, v, 6, 6, 3, s);
      const k = (0.5 + 0.5 * (1 - d * d)) * (0.9 + 0.1 * fr) * (1 - 0.35 * sstep(0.88, 1.0, d));
      F.a[i * 3] = k; F.a[i * 3 + 1] = k * (0.86 + 0.1 * (1 - d)); F.a[i * 3 + 2] = k * (0.7 + 0.2 * (1 - d));
      F.h[i] = fr * 0.3; F.r[i] = 0.5 + 0.5 * fr;
    });
  },
};

// ------------------------------------------------------------------ texture-set cache
const texSets = new Map();
function texSet(kind, seed, extra = {}, N = kind === 'cloth' ? 256 : N_DEFAULT) {
  const key = `${kind}|${seed}|${N}|${JSON.stringify(extra)}`;
  let t = texSets.get(key);
  if (!t) {
    const F = field(N);
    const gen = GEN[kind === 'iron' || kind === 'gold' ? 'metal' : kind];
    gen(F, 1000 + seed * 977, extra);
    if (BLUR[kind]) blurH(F, BLUR[kind]);
    t = bake(F, STRENGTH[kind] ?? 3);
    texSets.set(key, t);
  }
  return t;
}
const STRENGTH = { planks: 7, timber: 6, wood: 4, plaster: 4, stone: 8, cobble: 10, roof: 8, bark: 9, snow: 2.5, ice: 2, iron: 3, gold: 2, cloth: 5, paper: 1.2, glassWarm: 0.5 };
const BLUR = { cobble: 1, stone: 1, roof: 1, planks: 1, cloth: 0, bark: 1 };
const repCache = new Map();
function withRepeat(tex, rep) {
  if (!rep || (rep[0] === 1 && rep[1] === 1)) return tex;
  const k = tex.uuid + rep.join(',');
  let t = repCache.get(k);
  if (!t) { t = tex.clone(); t.repeat.set(rep[0], rep[1]); t.needsUpdate = true; repCache.set(k, t); }
  return t;
}

// ------------------------------------------------------------------ material definitions
const DEF = {
  planks: { color: '#8f6a48', rough: 0.85 },
  timber: { color: '#5a3d28', rough: 0.9 },
  wood: { color: '#8e6440', rough: 0.6 },
  plaster: { color: '#e6dccb', rough: 0.92 },
  stone: { color: '#8f8a84', rough: 0.85 },
  cobble: { color: '#77736f', rough: 0.75 },
  roof: { color: '#4a4f5c', rough: 0.85 },
  bark: { color: '#5a4636', rough: 0.95 },
  snow: { color: '#eef3fb', rough: 0.8, emissive: '#7f95c8', emissiveIntensity: 0.1 },
  ice: { color: '#2a3c52', rough: 0.14 },
  iron: { color: '#4a4a52', rough: 0.5, metal: 0.7 },
  gold: { color: '#e2b456', rough: 0.3, metal: 1 },
  cloth: { color: '#8a8a8a', rough: 0.95 },
  paper: { color: '#ffffff', rough: 0.9 },
  glassWarm: { color: '#20140a', rough: 0.25 },
  glass: { color: '#d8ecff', rough: 0.05 },
};

const matCache = new Map();
function build(kind, o = {}) {
  const key = kind + JSON.stringify(o);
  let m = matCache.get(key);
  if (m) return m;
  const d = DEF[kind];
  const seed = o.seed ?? 0, rep = o.repeat ?? [1, 1], wet = !!o.wet;
  const bump = o.bump ?? 1;
  if (kind === 'glass') {
    m = new THREE.MeshStandardMaterial({ color: o.color ?? d.color, roughness: o.rough ?? d.rough, metalness: 0.0, transparent: true, opacity: o.opacity ?? 0.25, depthWrite: false, envMapIntensity: 1.5 });
    if (o.env !== false) { const e = envTexture(); if (e) m.envMap = e; }
    if (o.emissive) { m.emissive = new THREE.Color(o.emissive); m.emissiveIntensity = o.emissiveIntensity ?? 0.3; }
    matCache.set(key, m); return m;
  }
  const extra = kind === 'paper' ? { color: o.color ?? '#f2ead8', color2: o.color2, pattern: o.pattern || 'plain' } : {};
  const ts = texSet(kind, seed, extra);
  const p = {
    color: kind === 'paper' ? '#ffffff' : (o.color ?? d.color),
    roughness: o.rough ?? d.rough,
    metalness: o.metal ?? d.metal ?? 0,
    map: withRepeat(ts.map, rep),
    normalMap: withRepeat(ts.normalMap, rep),
    roughnessMap: withRepeat(ts.roughnessMap, rep),
  };
  m = new THREE.MeshStandardMaterial(p);
  const ns = (o.normalScale ?? 1) * bump;
  m.normalScale.set(ns, ns);
  if (wet) { // darker albedo, glossy, slightly flatter normals
    m.color.multiplyScalar(0.72); m.roughness *= 0.42; m.normalScale.multiplyScalar(0.85); m.envMapIntensity = 1.6;
  }
  if (kind === 'glassWarm') {
    m.emissive = new THREE.Color(o.emissive ?? '#ffb45a');
    m.emissiveMap = p.map; m.map = null; m.color.set(o.color ?? d.color);
    m.emissiveIntensity = o.intensity ?? o.emissiveIntensity ?? 1.6;
  } else if (o.emissive ?? d.emissive) {
    m.emissive = new THREE.Color(o.emissive ?? d.emissive);
    m.emissiveIntensity = o.emissiveIntensity ?? d.emissiveIntensity ?? 1;
  }
  if (kind === 'iron' || kind === 'gold') m.envMapIntensity = o.envIntensity ?? 1.0;
  // reflective materials carry their own (procedural night) reflections even in scenes without applyEnv()
  if ((kind === 'iron' || kind === 'gold' || kind === 'ice' || wet) && o.env !== false) { const e = envTexture(); if (e) { m.envMap = e; if (kind === 'ice' || wet) m.envMapIntensity = o.envIntensity ?? 0.8; } }
  m.name = 'mat.' + kind;
  matCache.set(key, m);
  return m;
}

/** mat.<kind>(opts) -> cached MeshStandardMaterial. opts: { color, repeat:[u,v], rough, wet, seed, emissive,
 *  emissiveIntensity, bump (normal strength ×), metal, intensity (glassWarm), pattern/color2 (paper), opacity (glass) }. */
export const mat = {};
for (const k of Object.keys(DEF)) mat[k] = (opts) => build(k, opts || {});
/** Uncached copy (safe to animate). */
mat.unique = (kind, opts) => build(kind, opts || {}).clone();
/** Raw texture set { map, normalMap, roughnessMap } for custom materials. */
mat.textures = (kind, { seed = 0, repeat } = {}) => { const t = texSet(kind, seed); return { map: withRepeat(t.map, repeat), normalMap: withRepeat(t.normalMap, repeat), roughnessMap: withRepeat(t.roughnessMap, repeat) }; };

/**
 * Rewrite a geometry's UVs as box-projected world-scale coords (1 UV unit = `tile` metres) using the
 * dominant normal axis per vertex. Mutates and returns the geometry (call on your own geometry, not
 * shared cached ones unless they're used only with these materials).
 */
export function worldUV(geo, tile = 1, offset = [0, 0, 0]) {
  const p = geo.attributes.position, n = geo.attributes.normal;
  if (!n) geo.computeVertexNormals();
  const nn = geo.attributes.normal;
  const uv = new Float32Array(p.count * 2);
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i) + offset[0], y = p.getY(i) + offset[1], z = p.getZ(i) + offset[2];
    const ax = Math.abs(nn.getX(i)), ay = Math.abs(nn.getY(i)), az = Math.abs(nn.getZ(i));
    let u, v;
    if (ay >= ax && ay >= az) { u = x; v = -z * Math.sign(nn.getY(i) || 1); }
    else if (ax >= az) { u = -z * Math.sign(nn.getX(i)); v = y; }
    else { u = x * Math.sign(nn.getZ(i)); v = y; }
    uv[i * 2] = u / tile; uv[i * 2 + 1] = v / tile;
  }
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  return geo;
}

// ------------------------------------------------------------------ environment (reflections)
const envCache = new WeakMap();
/**
 * applyEnv(scene, { intensity=0.35, renderer }) — procedural night-sky / warm-ground PMREM as scene.environment
 * so metals, wet stone and ice reflect something. Lights diffuse surfaces a little too (keep intensity low).
 * Renderer is taken from opts.renderer or the last one passed to setEnvRenderer()/ctx (main.js registers it).
 */
let _renderer = null;
export function setEnvRenderer(r) { _renderer = r; }
export function applyEnv(scene, { intensity = 0.35, renderer, warm = 1, sky = 1 } = {}) {
  const tex = envTexture({ renderer, warm, sky });
  if (!tex) { console.warn('applyEnv: no renderer'); return null; }
  scene.environment = tex;
  scene.environmentIntensity = intensity;
  return tex;
}
/** The procedural night PMREM texture (cached per renderer); null if no renderer registered yet. */
export function envTexture({ renderer, warm = 1, sky = 1 } = {}) {
  const r = renderer || _renderer;
  if (!r) return null;
  let byKey = envCache.get(r); if (!byKey) { byKey = new Map(); envCache.set(r, byKey); }
  const k = `${warm}|${sky}`;
  let tex = byKey.get(k);
  if (!tex) {
    const es = new THREE.Scene();
    const sm = new THREE.ShaderMaterial({
      side: THREE.BackSide, depthWrite: false,
      uniforms: { uWarm: { value: warm }, uSky: { value: sky } },
      vertexShader: 'varying vec3 vP; void main(){ vP = position; gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.0); }',
      fragmentShader: `varying vec3 vP; uniform float uWarm, uSky;
        void main(){ vec3 d = normalize(vP); float y = d.y;
          vec3 top = vec3(0.03,0.05,0.13)*uSky, hor = vec3(0.16,0.2,0.36)*uSky, gnd = vec3(0.22,0.12,0.05)*uWarm;
          vec3 c = y > 0.0 ? mix(hor, top, pow(y, 0.55)) : mix(hor*0.6 + gnd*0.6, gnd*0.5, pow(-y, 0.5));
          // warm practical blobs around the horizon (windows/lanterns) and a cool moon
          float a = atan(d.z, d.x);
          float b = pow(max(0.0, 1.0 - abs(y - 0.05) * 5.0), 3.0) * (0.5 + 0.5 * sin(a * 7.0));
          c += vec3(1.6, 0.9, 0.35) * b * 0.9 * uWarm;
          c += vec3(0.7,0.8,1.0) * pow(max(0.0, dot(d, normalize(vec3(-0.5,0.6,-0.6)))), 200.0) * 6.0 * uSky;
          gl_FragColor = vec4(c, 1.0); }`,
    });
    es.add(new THREE.Mesh(new THREE.SphereGeometry(10, 32, 16), sm));
    const pm = new THREE.PMREMGenerator(r);
    tex = pm.fromScene(es, 0, 0.1, 100).texture;
    pm.dispose();
    byKey.set(k, tex);
  }
  return tex;
}

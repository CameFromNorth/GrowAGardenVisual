// Blocky toy-figure character rig + presets + pure-function poses.
//
// Units: metres-ish. An adult at scale 1 is ~2.1 tall; kids use scale ~0.8 and a
// bigger head. Character root sits at the FEET, faces +Z. Character's LEFT is +X.
//
//   const elin = makeCharacter('elin');           // preset
//   scene.add(elin.root);
//   elin.root.position.set(0,0,0); elin.root.rotation.y = ...;
//   // every frame (pure function of time):
//   elin.setPose(Poses.mix(Poses.idle(t), Poses.holdLantern(t), 1));
//   elin.setExpression('sad', t);       // handles blinking deterministically from t
//   elin.lookAt(worldPoint, 0.8);       // optional head aim after setPose
//
import * as THREE from 'three';
import { mat as PBR } from './materials.js';
import { cachedGeo, rbox, mat, canvasTex, shade, tint, makeRng, hash, hash01, clamp, lerp, TAU, mesh, noise1, smoothstep } from './core.js';

/** Add the woven-cloth micro-normal + roughness variation (materials.js) to a clothing material, keeping its
 *  painted albedo. Idempotent (cached materials are shared). rep = weave tiles per box face. */
function clothify(m, rep = 3, ns = 0.28) {
  if (!m || m.userData.clothified) return m;
  const t = PBR.textures('cloth', { repeat: [rep, rep] });
  m.normalMap = t.normalMap; m.roughnessMap = t.roughnessMap; m.normalScale.set(ns, ns);
  m.userData.clothified = true; m.needsUpdate = true;
  return m;
}
import { faceTexture } from './faces.js';

// ------------------------------------------------------------ dimensions
export const DIM = {
  legW: 0.35, thighH: 0.42, shinH: 0.40, legD: 0.37,
  torsoW: 0.74, torsoH: 0.74, torsoD: 0.38,
  armW: 0.32, upperArmH: 0.40, foreArmH: 0.40, armD: 0.33,
  headW: 0.64, headH: 0.6, headD: 0.6,
};
DIM.legH = DIM.thighH + DIM.shinH;
DIM.shoulderX = DIM.torsoW / 2 + DIM.armW / 2 + 0.01;
DIM.shoulderY = DIM.torsoH - 0.12;

// ------------------------------------------------------------ texture painters
function fabricNoise(g, w, h, base, seed, amt = 0.06) {
  g.fillStyle = base; g.fillRect(0, 0, w, h);
  const r = makeRng(seed);
  for (let i = 0; i < (w * h) / 60; i++) {
    const v = r() < 0.5 ? 0 : 255;
    g.fillStyle = `rgba(${v},${v},${v},${amt * r()})`;
    g.fillRect(r() * w, r() * h, 2 + r() * 3, 2 + r() * 3);
  }
}
/** Torso front painter for various outfits. o = outfit description */
function torsoFrontTex(o) {
  const key = 'torso:' + JSON.stringify(o);
  return canvasTex(key, 256, 256, (g, w, h) => {
    fabricNoise(g, w, h, o.shirt, hash(key));
    // shirt side shading
    const sg = g.createLinearGradient(0, 0, w, 0);
    sg.addColorStop(0, 'rgba(0,0,0,0.16)'); sg.addColorStop(0.2, 'rgba(0,0,0,0)'); sg.addColorStop(0.8, 'rgba(0,0,0,0)'); sg.addColorStop(1, 'rgba(0,0,0,0.16)');
    g.fillStyle = sg; g.fillRect(0, 0, w, h);
    if (o.vest) { // open vest panels
      g.fillStyle = o.vest; g.fillRect(0, 0, 80, h); g.fillRect(w - 80, 0, 80, h);
      g.fillStyle = 'rgba(0,0,0,0.25)'; g.fillRect(78, 0, 4, h); g.fillRect(w - 82, 0, 4, h);
    }
    if (o.neck !== 'none') { // V neckline with laces
      g.fillStyle = o.skin || '#f2c7a5';
      g.beginPath(); g.moveTo(w / 2 - 34, 0); g.lineTo(w / 2, 70); g.lineTo(w / 2 + 34, 0); g.fill();
      g.strokeStyle = shade(o.shirt, 0.55); g.lineWidth = 5;
      g.beginPath(); g.moveTo(w / 2 - 36, 0); g.lineTo(w / 2, 74); g.lineTo(w / 2 + 36, 0); g.stroke();
      if (o.laces) {
        g.strokeStyle = '#e8dcc0'; g.lineWidth = 3;
        for (let i = 0; i < 3; i++) { const y = 14 + i * 18, dx = 26 - i * 8; g.beginPath(); g.moveTo(w / 2 - dx, y); g.lineTo(w / 2 + dx, y + 10); g.moveTo(w / 2 + dx, y); g.lineTo(w / 2 - dx, y + 10); g.stroke(); }
      }
    }
    if (o.trim) { // trim (gown/robe)
      g.fillStyle = o.trim; g.fillRect(w / 2 - 9, 60, 18, h);
      g.fillRect(0, 0, w, 10);
    }
    if (o.apron) {
      g.fillStyle = o.apron; g.fillRect(w / 2 - 70, 96, 140, h);
      g.strokeStyle = shade(o.apron, 0.8); g.lineWidth = 3; g.strokeRect(w / 2 - 70, 96, 140, h);
      g.fillStyle = 'rgba(180,160,130,0.4)'; // flour smudges
      g.beginPath(); g.arc(w / 2 + 30, 160, 14, 0, TAU); g.fill();
      g.strokeStyle = o.apron; g.lineWidth = 6; g.beginPath(); g.moveTo(w / 2 - 66, 98); g.lineTo(w / 2 - 50, 0); g.moveTo(w / 2 + 66, 98); g.lineTo(w / 2 + 50, 0); g.stroke();
    }
    if (o.belt) {
      g.fillStyle = o.belt; g.fillRect(0, h - 38, w, 26);
      g.fillStyle = 'rgba(0,0,0,0.25)'; g.fillRect(0, h - 14, w, 3);
      g.fillStyle = o.buckle || '#c9a64a'; g.fillRect(w / 2 - 16, h - 42, 32, 34);
      g.fillStyle = o.belt; g.fillRect(w / 2 - 8, h - 34, 16, 18);
    }
    if (o.buttons) {
      g.fillStyle = o.buttons;
      for (let i = 0; i < 4; i++) { g.beginPath(); g.arc(w / 2, 100 + i * 34, 7, 0, TAU); g.fill(); }
    }
    if (o.patches) {
      const r = makeRng(hash(key) + 3);
      for (let i = 0; i < o.patches; i++) patch(g, r, w, h, o.shirt);
    }
  });
}
function patch(g, r, w, h, base, brown = false) {
  const big = brown ? 1.5 : 1;
  const pw = (34 + r() * 30) * big, ph = (30 + r() * 28) * big, x = 14 + r() * (w - pw - 28), y = 20 + r() * (h - ph - 40);
  g.save(); g.translate(x + pw / 2, y + ph / 2); g.rotate((r() - 0.5) * 0.4);
  g.fillStyle = brown ? ['#a8763f', '#4a2c18', '#8a5a34', '#5e4a2e'][Math.floor(r() * 4)] : shade(base, r() < 0.5 ? 0.72 : 1.22);
  g.fillRect(-pw / 2, -ph / 2, pw, ph);
  g.strokeStyle = brown ? '#2a170c' : 'rgba(240,225,190,0.9)'; g.lineWidth = brown ? 3.5 : 2.5; g.setLineDash(brown ? [7, 5] : [5, 4]);
  g.strokeRect(-pw / 2 + 4, -ph / 2 + 4, pw - 8, ph - 8);
  g.restore(); g.setLineDash([]);
}
function clothTex(base, seed, patches = 0, extra) {
  const key = `cloth:${base}:${seed}:${patches}:${extra || ''}`;
  return canvasTex(key, 256, 256, (g, w, h) => {
    fabricNoise(g, w, h, base, seed, 0.07);
    // vertical folds
    for (let i = 0; i < 5; i++) {
      const x = (i + 0.5) * (w / 5);
      const gr = g.createLinearGradient(x - 18, 0, x + 18, 0);
      gr.addColorStop(0, 'rgba(0,0,0,0)'); gr.addColorStop(0.5, 'rgba(0,0,0,0.12)'); gr.addColorStop(1, 'rgba(0,0,0,0)');
      g.fillStyle = gr; g.fillRect(x - 18, 0, 36, h);
    }
    if (extra === 'trimGold' || extra === 'trimSilver' || extra === 'fur') {
      g.fillStyle = extra === 'trimGold' ? '#e0b44c' : extra === 'trimSilver' ? '#d8dde8' : '#f1ece2';
      g.fillRect(0, h - 26, w, 26);
      if (extra === 'fur') { g.fillStyle = '#222'; for (let i = 0; i < 8; i++) g.fillRect(14 + i * 32, h - 18, 5, 9); }
    }
    const r = makeRng(seed + 11);
    for (let i = 0; i < patches; i++) patch(g, r, w, h, base, extra === 'patchedBrown');
  });
}

// ------------------------------------------------------------ presets
const SKINS = ['#f6d2b8', '#eec09a', '#d9a27a', '#b97f57', '#8d5a3b', '#f3c9a8', '#e4b08b'];
const HAIRS = ['#2b1d14', '#4a2c1a', '#6e4024', '#a0622d', '#c98d3e', '#e2c26a', '#1a1a1f', '#7a2e1d', '#d9d3c8'];
const CLOTH_POOR = ['#7a5a3a', '#5f6b4a', '#6a5040', '#4f5d6b', '#80684a', '#5a4a5f', '#7d4b3a', '#6b6f5e'];
const CLOTH_RICH = ['#c23b3b', '#2f6fd1', '#e0a326', '#7b3fb8', '#1f9c7a', '#d4558a', '#e86a2a', '#3c4fb8'];

export const PRESETS = {
  elin: {
    scale: 0.8, headScale: 1.2, legScale: 0.86,
    face: { id: 'elin', skin: '#f4cdb0', iris: '#8a96a8', brow: '#8c3f1e', lash: '#3a1e12', freckles: true, blush: 0.4, eyeSize: 1.08, lashes: true },
    hair: { style: 'messy', color: '#b8552a' },
    outfit: { shirt: '#8b8f96', laces: true, belt: '#4a3222', buckle: '#8d8d8d', patches: 0, skin: '#f4cdb0' },
    sleeve: '#8b8f96', pants: '#5a5260', boots: '#5b3d2a',
    cloak: { color: '#6e4a2c', patches: 6, hood: true },
  },
  bakerSon: {
    scale: 0.8, headScale: 1.2, girth: 1.18, legScale: 0.84,
    face: { id: 'baker', skin: '#f1c6a0', iris: '#6b4a2e', brow: '#5a3a22', blush: 0.6, eyeSize: 0.98 },
    hair: { style: 'curly', color: '#6a4325' },
    outfit: { shirt: '#d9a933', apron: '#f4efe4', skin: '#f1c6a0' },
    sleeve: '#d9a933', pants: '#6e5230', boots: '#4a3422',
    apron: '#f4efe4',
  },
  dukeDaughter: {
    scale: 0.8, headScale: 1.2, legScale: 0.88,
    face: { id: 'duke', skin: '#f7dcc8', iris: '#3d5fa8', brow: '#1d1820', lash: '#120d14', lashes: true, blush: 0.28, eyeSize: 1.02 },
    hair: { style: 'long', color: '#17141c' },
    outfit: { shirt: '#244ea8', trim: '#d5dbe6', neck: 'none' },
    sleeve: '#244ea8', pants: '#244ea8', boots: '#1c2a55',
    gown: { color: '#244ea8', trim: 'trimSilver' },
    circlet: '#d8dde8',
  },
  smallBoy: {
    scale: 0.6, headScale: 1.28, legScale: 0.84,
    face: { id: 'smallboy', skin: '#f7d6bd', iris: '#4f8a5a', brow: '#c99a3a', blush: 0.55, eyeSize: 1.12 },
    hair: { style: 'bowl', color: '#e3be5a' },
    outfit: { shirt: '#3f8a3a', belt: '#5a3a1e', laces: false, skin: '#f7d6bd' },
    sleeve: '#3f8a3a', pants: '#6b5638', boots: '#4a3422',
    scarf: '#c8282a',
  },
  // rich townskids who also get beasts / laugh at Elin (named so shots can reuse them consistently)
  richKid1: {
    scale: 0.8, headScale: 1.2, legScale: 0.86,
    face: { id: 'rk1', skin: '#e8b48c', iris: '#4a3a2a', brow: '#1d1510', blush: 0.35 },
    hair: { style: 'spiky', color: '#1d1612' },
    outfit: { shirt: '#c23b3b', belt: '#3d2a1c', buttons: '#e0b44c', skin: '#e8b48c' },
    sleeve: '#c23b3b', pants: '#2e2a3a', boots: '#2a1d14', cloak: { color: '#2b2f6b', patches: 0, hood: false },
  },
  richKid2: {
    scale: 0.78, headScale: 1.2, legScale: 0.86,
    face: { id: 'rk2', skin: '#f6d6c0', iris: '#6a4a9a', brow: '#a07a30', lashes: true, blush: 0.45 },
    hair: { style: 'bun', color: '#d9b04a' },
    outfit: { shirt: '#7b3fb8', trim: '#e0b44c', neck: 'none' },
    sleeve: '#7b3fb8', pants: '#7b3fb8', boots: '#3a2050', gown: { color: '#7b3fb8', trim: 'trimGold' },
  },
  richKid3: {
    scale: 0.8, headScale: 1.2, legScale: 0.86,
    face: { id: 'rk3', skin: '#b97f57', iris: '#3a2a1a', brow: '#1a1210', blush: 0.25 },
    hair: { style: 'curly', color: '#1a1414' },
    outfit: { shirt: '#1f9c7a', vest: '#145a48', belt: '#3d2a1c', skin: '#b97f57' },
    sleeve: '#1f9c7a', pants: '#3a3a4a', boots: '#2a1d14',
  },
  highPriest: {
    scale: 1.08, headScale: 1.0, slim: 0.86,
    face: { id: 'priest', skin: '#e9c9ae', iris: '#8fa2ad', brow: '#e8e8e8', age: 'old', blush: 0.0, eyeSize: 0.9 },
    hair: { style: 'sides', color: '#eeeeea' },
    outfit: { shirt: '#f3f0e8', trim: '#d9aa3d', neck: 'none' },
    sleeve: '#f3f0e8', pants: '#f3f0e8', boots: '#c9b27a',
    robe: { color: '#f3f0e8', trim: 'trimGold' },
    mitre: true, beard: { color: '#f2f2ee', long: true }, staff: true,
  },
  king: {
    scale: 1.05, headScale: 1.0, girth: 1.12,
    face: { id: 'king', skin: '#e2b08a', iris: '#4e3a2a', brow: '#2a2326', age: 'adult', blush: 0.1, eyeSize: 0.92 },
    hair: { style: 'short', color: '#2a2326' },
    outfit: { shirt: '#6b1420', belt: '#2a1a10', buckle: '#e0b44c', buttons: '#e0b44c', neck: 'none' },
    sleeve: '#6b1420', pants: '#3a1418', boots: '#2a1a12',
    mantle: { color: '#a3142a', fur: true },
    crown: true, beard: { color: '#2b2628', streak: '#8a8a8a' },
  },
};

// ------------------------------------------------------------ hair builders
/** Tapered lock: origin at the root (top), hangs along -Y, tip scaled by taper. */
function lockGeo(w, h, d, taper = 0.3) {
  return cachedGeo(`lock${w.toFixed(3)},${h.toFixed(3)},${d.toFixed(3)},${taper}`, () => {
    const g = new THREE.BoxGeometry(w, h, d, 1, 2, 1);
    g.translate(0, -h / 2, 0);
    const p = g.attributes.position;
    for (let i = 0; i < p.count; i++) {
      const y = p.getY(i), k = lerp(1, taper, -y / h);
      p.setX(i, p.getX(i) * k); p.setZ(i, p.getZ(i) * lerp(1, 0.7, -y / h));
    }
    g.computeVertexNormals();
    return g;
  });
}
function addHair(head, style, color, HW, HH, HD, rng) {
  const g = new THREE.Group();
  const m = mat(color, { roughness: 0.5 });
  const m2 = mat(tint(color, 0.07, 0.05), { roughness: 0.48 });
  const m3 = mat(tint(color, -0.07), { roughness: 0.56 });
  const add = (w, h, d, x, y, z, rx = 0, ry = 0, rz = 0, mm = m, r = 0.04) => {
    const b = mesh(rbox(w, h, d, r), mm); b.position.set(x, y, z); b.rotation.set(rx, ry, rz); g.add(b); return b;
  };
  const top = HH;
  if (style === 'none') return g;
  if (style !== 'sides') {
    // cap (curly: a darker under-layer the curls sit on; bowl: taller rounded dome)
    if (style === 'curly') add(HW + 0.02, 0.14, HD + 0.02, 0, top - 0.0, -0.01, 0, 0, 0, m3, 0.06);
    else if (style === 'bowl') add(HW + 0.1, 0.22, HD + 0.1, 0, top + 0.03, -0.0, 0, 0, 0, m, 0.1);
    else add(HW + 0.08, 0.16, HD + 0.08, 0, top + 0.02, -0.0, 0, 0, 0, m, 0.06);
    // back
    add(HW + 0.08, HH * 0.78, 0.12, 0, top - HH * 0.36, -HD / 2 - 0.03, 0, 0, 0, m, 0.04);
    // sides
    if (style !== 'curly') for (const s of [-1, 1]) add(0.1, HH * (style === 'long' ? 0.7 : 0.5), HD * 0.86, s * (HW / 2 + 0.03), top - HH * 0.25, -0.02, 0, 0, 0, m, 0.035);
  }
  const lock = (w, h, d, taper, x, y, z, rx, ry, rz, mm) => { const b = mesh(lockGeo(w, h, d, taper), mm); b.position.set(x, y, z); b.rotation.set(rx, ry, rz, 'YXZ'); g.add(b); return b; };
  if (style === 'messy') {
    // side-swept fringe: tapered locks hanging from the hairline, sweeping toward +x, tips near the brows
    const fr = [[-0.25, 0.23, 0.66, 0.2, m], [-0.1, 0.26, 0.5, 0.22, m2], [0.06, 0.24, 0.56, 0.21, m], [0.2, 0.19, 0.66, 0.18, m3], [0.3, 0.17, 0.2, 0.14, m]];
    fr.forEach(([x, h, rz, w, mm]) => lock(w, h, 0.1, 0.25, x, top + 0.07, HD / 2 + 0.03, -0.12, 0, rz, mm));
    // top tufts sticking up/out
    const tufts = [[-0.18, 0.08, 0.05, 2.7, 0.2, 0.5, m2], [0.12, 0.08, -0.05, 2.75, -0.3, -0.55, m], [0.0, 0.09, -0.2, 2.5, 0.0, 0.1, m3], [-0.3, 0.0, -0.12, 2.2, 0, 1.2, m], [0.3, 0.0, -0.02, 2.2, 0, -1.25, m2], [0.0, 0.02, -0.34, 1.9, 0, 0.2, m]];
    tufts.forEach(([x, y, z, rx, ry, rz, mm]) => lock(0.2, 0.22, 0.16, 0.2, x, top + y, z, rx, ry, rz, mm));
    // side locks over ears + nape
    for (const s of [-1, 1]) lock(0.14, 0.3, 0.16, 0.3, s * (HW / 2 + 0.04), top - HH * 0.25, HD * 0.16, 0.05, 0, s * 0.18, m3);
    for (const x of [-0.18, 0.0, 0.18]) lock(0.18, 0.22, 0.12, 0.3, x, top - HH * 0.62, -HD / 2 - 0.05, -0.25, 0, x * 1.2, m);
  } else if (style === 'curly') {
    // many small round curls on a shell over top/sides/back + a curly hairline row on the forehead
    const curlM = [m, m2, m3, m];
    for (let i = 0; i < 70; i++) {
      const a = rng() * TAU, up = Math.pow(rng(), 0.7);
      const shell = 1 - up * 0.35;
      const x = Math.cos(a) * (HW / 2 + 0.04) * shell, z = Math.sin(a) * (HD / 2 + 0.04) * shell - 0.01;
      const y = top - 0.2 + up * 0.32;
      if (z > HD * 0.25 && y < top - 0.02) continue; // keep the face clear
      const sz = 0.11 + rng() * 0.06;
      add(sz, sz, sz, x, y, z, rng() * 3, rng() * 3, rng() * 3, curlM[i % 4], sz * 0.45);
    }
    for (let i = 0; i < 7; i++) { const sz = 0.12 + rng() * 0.03; add(sz, sz, sz * 0.9, -0.27 + i * 0.09, top - 0.03 - (i % 2) * 0.04, HD / 2 + 0.02, rng(), rng(), rng(), i % 2 ? m2 : m, sz * 0.45); }
  } else if (style === 'long') {
    // center-parted fringe
    for (const s of [-1, 1]) add(HW / 2 + 0.02, 0.16, 0.09, s * (HW / 4 + 0.01), top - 0.04, HD / 2 + 0.03, 0, 0, s * -0.18, m, 0.04);
    // long back panel
    add(HW + 0.1, HH * 1.6, 0.13, 0, top - HH * 0.95, -HD / 2 - 0.04, -0.05, 0, 0, m, 0.05);
    // front strands over shoulders
    for (const s of [-1, 1]) add(0.13, HH * 1.25, 0.14, s * (HW / 2 + 0.04), top - HH * 0.8, HD * 0.12, 0, 0, s * 0.05, m2, 0.045);
  } else if (style === 'bowl') {
    // straight fringe of short locks to just above the brows (no brim), side curtains over the ears
    for (let i = 0; i < 7; i++) {
      const x = -0.3 + i * 0.1, h = 0.17 + (i % 2) * 0.03;
      lock(0.12, h, 0.09, 0.55, x, top + 0.03, HD / 2 + 0.035, -0.06, 0, (i - 3) * -0.04, i % 3 === 1 ? m2 : m);
    }
    for (const sd of [-1, 1]) for (let k = 0; k < 3; k++) lock(0.11, HH * 0.4, 0.17, 0.6, sd * (HW / 2 + 0.04), top + 0.02, HD * 0.3 - k * 0.2, 0, 0, sd * 0.06, k === 1 ? m2 : m);
  } else if (style === 'short') {
    add(HW + 0.06, 0.12, 0.08, 0, top - 0.04, HD / 2 + 0.01, 0, 0, 0, m, 0.04);
  } else if (style === 'bun') {
    add(HW + 0.06, 0.1, 0.08, 0, top - 0.05, HD / 2 + 0.01, 0, 0, 0, m, 0.04);
    add(0.26, 0.24, 0.24, 0, top + 0.12, -HD * 0.25, 0, 0, 0, m2, 0.1);
  } else if (style === 'spiky') {
    for (let i = 0; i < 7; i++) add(0.14, 0.2, 0.14, -0.25 + i * 0.085, top + 0.1, (i % 2) * -0.1, (rng() - 0.5) * 0.5, 0, (i - 3) * -0.12, i % 2 ? m2 : m, 0.03);
  } else if (style === 'sides') {
    for (const s of [-1, 1]) add(0.1, HH * 0.5, HD * 0.7, s * (HW / 2 + 0.03), top - HH * 0.45, -0.05, 0, 0, 0, m, 0.04);
    add(HW + 0.06, HH * 0.5, 0.1, 0, top - HH * 0.45, -HD / 2 - 0.03, 0, 0, 0, m, 0.04);
  }
  head.add(g);
  return g;
}

// ------------------------------------------------------------ cloth chain (cloak / mantle)
/**
 * A cape made of `n` hinged panels (each a Group pivoting at its top edge, nested), so pose values can
 * bend it along its length. Each panel shows its own slice of the cloth texture. Returns the panel groups.
 */
function buildCapeChain(parent, colorKey, tex, width, length, n, td, sides, thick = 0.06) {
  const segLen = length / n;
  const segs = [];
  let host = parent;
  for (let i = 0; i < n; i++) {
    const g = new THREE.Group(); g.position.y = i === 0 ? 0.02 : -segLen; host.add(g);
    const t = tex.clone(); t.repeat.set(1, 1 / n); t.offset.set(0, (n - 1 - i) / n); t.needsUpdate = true;
    const m = clothify(new THREE.MeshStandardMaterial({ map: t, roughness: 0.9 }), 3);
    const w = width * (1 + 0.06 * (i / (n - 1))); // slight flare toward the hem
    const panel = mesh(rbox(w, segLen + 0.09, thick, Math.min(0.03, thick / 2 - 0.005)), m); panel.position.y = -segLen / 2 + 0.015; g.add(panel);
    if (sides) for (const sd of [-1, 1]) { // side drapes, angled so their outer face reads from the front
      const d = mesh(rbox(0.05, segLen + 0.08, 0.26, 0.02), m);
      d.position.set(sd * (w / 2 - 0.03), -segLen / 2, 0.12); d.rotation.y = sd * 0.18; g.add(d);
    }
    segs.push(g); host = g;
  }
  return segs;
}

// ------------------------------------------------------------ factory
/**
 * makeCharacter(presetNameOrSpec, overrides?) -> Character
 * Spec fields: scale, headScale, girth, slim, face{...}, hair{style,color}, outfit{...},
 *  sleeve, pants, boots, cloak{color,patches,hood}, apron, gown{color,trim}, robe{color,trim},
 *  mantle{color,fur}, crown, mitre, circlet, scarf, beard{color,long,streak}, hat, staff
 */
export function makeCharacter(preset, overrides = {}) {
  const spec = { ...(typeof preset === 'string' ? PRESETS[preset] : preset), ...overrides };
  const name = typeof preset === 'string' ? preset : spec.name || 'custom';
  const rng = makeRng(hash(name + JSON.stringify(spec.face?.id || '') + (spec.seed || 0)));
  const D = DIM;
  const girth = spec.girth || 1, slim = spec.slim || 1, wmul = girth * slim;
  const hs = spec.headScale || 1;
  const skin = spec.face?.skin || '#f2c7a5';
  const skinM = mat(skin, { roughness: 0.62 });
  const sleeveM = clothify(mat(spec.sleeve || spec.outfit?.shirt || '#888', { roughness: 0.85, map: clothTex(spec.sleeve || '#888', 5) }), 3);
  const pantsM = clothify(mat(spec.pants || '#444', { roughness: 0.88, map: clothTex(spec.pants || '#444', 6) }), 3);
  const bootM = mat(spec.boots || '#3b2a1e', { roughness: 0.55 });

  const root = new THREE.Group(); root.name = 'char:' + name;
  const body = new THREE.Group(); root.add(body);
  const legScale = spec.legScale || 1;
  const hips = new THREE.Group(); hips.position.y = D.legH * legScale; body.add(hips);

  // legs (thigh + knee + shin/boot)
  const legs = {};
  for (const side of ['L', 'R']) {
    const sx = side === 'L' ? 1 : -1;
    const hip = new THREE.Group(); hip.position.set(sx * (D.legW / 2 + 0.005) * wmul, 0, 0); hip.scale.y = legScale; hips.add(hip);
    const thigh = mesh(rbox(D.legW * wmul, D.thighH + 0.06, D.legD * girth, 0.05), pantsM); thigh.position.y = -D.thighH / 2 + 0.03; hip.add(thigh);
    const knee = new THREE.Group(); knee.position.y = -D.thighH; hip.add(knee);
    const shin = mesh(rbox(D.legW * wmul * 0.98, D.shinH * 0.7, D.legD * girth * 0.98, 0.05), pantsM); shin.position.y = -D.shinH * 0.32; knee.add(shin);
    const boot = mesh(rbox(D.legW * wmul * 1.04, D.shinH * 0.42, D.legD * girth * 1.12, 0.06), bootM); boot.position.set(0, -D.shinH + D.shinH * 0.21, 0.02); knee.add(boot);
    legs[side] = { hip, knee, thigh, shin, boot };
  }

  // spine/torso
  const spine = new THREE.Group(); hips.add(spine);
  const tw = D.torsoW * wmul, td = D.torsoD * girth;
  const torsoFront = mat('#ffffff', { roughness: 0.85, map: torsoFrontTex({ ...(spec.outfit || { shirt: '#888' }), skin }) }); // painted details (laces, buttons, V-neck skin): no weave
  const torsoSide = clothify(mat(spec.outfit?.shirt || '#888', { roughness: 0.85, map: clothTex(spec.outfit?.shirt || '#888', 7) }));
  const torsoMats = [torsoSide, torsoSide, torsoSide, torsoSide, torsoFront, torsoSide];
  const torso = mesh(rbox(tw, D.torsoH, td, 0.07), torsoMats); torso.position.y = D.torsoH / 2; spine.add(torso);

  // neck + head
  const neck = new THREE.Group(); neck.position.y = D.torsoH; spine.add(neck);
  const headG = new THREE.Group(); headG.scale.setScalar(hs); neck.add(headG);
  const HW = D.headW, HH = D.headH, HDp = D.headD;
  const faceM = mat.unique('#ffffff', { roughness: 0.6 });
  const headMats = [skinM, skinM, skinM, skinM, faceM, skinM];
  const head = mesh(rbox(HW, HH, HDp, 0.13, 3), headMats); head.position.y = HH / 2 + 0.03; headG.add(head);
  const neckM = mesh(rbox(0.26, 0.1, 0.24, 0.03), skinM); neckM.position.y = 0.02; headG.add(neckM);
  const headTop = new THREE.Group(); headTop.position.y = 0.03; headG.add(headTop); // hair coords origin = head bottom

  addHair(headTop, spec.hair?.style || 'short', spec.hair?.color || '#3a2a1a', HW, HH, HDp, rng);

  // arms (upper + elbow + forearm/hand)
  const arms = {};
  for (const side of ['L', 'R']) {
    const sx = side === 'L' ? 1 : -1;
    const sh = new THREE.Group(); sh.position.set(sx * (tw / 2 + D.armW * girth / 2 + 0.01), D.shoulderY, 0); spine.add(sh); sh.userData.base = sh.position.clone();
    const aw = D.armW * Math.min(girth, 1.1), ad = D.armD * Math.min(girth, 1.1);
    const upper = mesh(rbox(aw, D.upperArmH + 0.14, ad, 0.06), sleeveM); upper.position.y = -D.upperArmH / 2 + 0.07; sh.add(upper);
    const elbow = new THREE.Group(); elbow.position.y = -D.upperArmH + 0.02; sh.add(elbow);
    const fore = mesh(rbox(aw * 0.98, D.foreArmH * 0.62, ad * 0.98, 0.06), sleeveM); fore.position.y = -D.foreArmH * 0.28; elbow.add(fore);
    const hand = mesh(rbox(aw * 0.9, D.foreArmH * 0.38, ad * 0.9, 0.07), skinM); hand.position.y = -D.foreArmH * 0.75; elbow.add(hand);
    const grip = new THREE.Group(); grip.position.set(0, -D.foreArmH * 0.82, 0.0); elbow.add(grip); // prop anchor
    for (const o of [upper, elbow, fore, hand, grip]) o.userData.y0 = o.position.y;
    arms[side] = { shoulder: sh, elbow, upper, fore, hand, grip };
  }

  // ---------------- accessories
  const acc = {};
  if (spec.cloak) {
    // Patched cloak: back cape + side drapes that frame the body from the front, a shoulder capelet,
    // and the hood bunched behind the neck. All parts hang from `acc.cape` (swings with pose.cape).
    const cm = clothify(mat('#ffffff', { roughness: 0.92, map: clothTex(spec.cloak.color, 21, spec.cloak.patches || 0, spec.cloak.patches ? 'patchedBrown' : undefined) }), 3, 0.4);
    const cape = new THREE.Group(); cape.position.set(0, D.torsoH - 0.02, -td / 2 - 0.03); spine.add(cape);
    const cw = tw + 2 * D.armW + 0.12;                    // wide enough to show past the arms
    const capeLen = D.torsoH + D.legH * (spec.legScale || 1) * 0.72;
    acc.capeSegs = buildCapeChain(cape, spec.cloak.color, cm.map, cw, capeLen, 6, td, true);
    // capelet over the shoulders (front band visible) + collar
    const capelet = mesh(rbox(cw - 0.06, 0.13, td + 0.16, 0.05), cm); capelet.position.set(0, D.torsoH - 0.01, 0.0); spine.add(capelet);
    for (const s of [-1, 1]) { const fl = mesh(rbox(0.26, 0.24, 0.06, 0.03), cm); fl.position.set(s * (tw / 2 - 0.1), D.torsoH - 0.18, td / 2 + 0.08); fl.rotation.z = s * 0.12; spine.add(fl); }
    if (spec.cloak.hood) {
      const hood = mesh(rbox(0.62, 0.3, 0.28, 0.1), cm); hood.position.set(0, D.torsoH + 0.06, -td / 2 - 0.12); hood.rotation.x = 0.35; spine.add(hood);
      const fold = mesh(rbox(0.46, 0.16, 0.22, 0.07), cm); fold.position.set(0, D.torsoH + 0.2, -td / 2 - 0.08); fold.rotation.x = -0.2; spine.add(fold);
    }
    // clasp
    const clasp = mesh(rbox(0.08, 0.08, 0.04, 0.015), PBR.iron({ color: '#9a9a9a', metal: 0.7, rough: 0.35 })); clasp.position.set(0, D.torsoH - 0.06, td / 2 + 0.11); spine.add(clasp);
    acc.cape = cape;
  }
  if (spec.mantle) {
    const cm = clothify(mat('#ffffff', { roughness: 0.8, map: clothTex(spec.mantle.color, 31, 0) }));
    const cape = new THREE.Group(); cape.position.set(0, D.torsoH - 0.02, -td / 2 - 0.04); spine.add(cape);
    acc.capeSegs = buildCapeChain(cape, spec.mantle.color, cm.map, tw + 0.3, D.torsoH + D.legH - 0.05, 4, td, false, 0.07);
    if (spec.mantle.fur) {
      const fm = mat('#ffffff', { roughness: 1, map: canvasTex('ermine', 128, 64, (g, w, h) => { g.fillStyle = '#f1ece2'; g.fillRect(0, 0, w, h); g.fillStyle = '#1c1a1a'; for (let i = 0; i < 9; i++) g.fillRect((i * 37) % w, ((i * 23) % (h - 14)) + 4, 5, 11); }) });
      const fur = mesh(rbox(tw + 0.42, 0.2, td + 0.24, 0.09), fm); fur.position.set(0, D.torsoH + 0.02, -0.02); spine.add(fur);
    }
    acc.cape = cape;
  }
  if (spec.apron) {
    const am = clothify(mat(spec.apron, { roughness: 0.95 }), 3);
    const ap = mesh(rbox(tw * 0.78, 0.5, 0.04, 0.02), am); ap.position.set(0, -0.22, td / 2 + 0.02); hips.add(ap);
    acc.apron = ap;
  }
  if (spec.gown || spec.robe) {
    const gs = spec.gown || spec.robe;
    const gm = clothify(mat('#ffffff', { roughness: spec.gown ? 0.55 : 0.8, map: clothTex(gs.color, 41, 0, gs.trim) }), 4, 0.25);
    const topR = tw * 0.62, botR = spec.gown ? tw * 1.0 : tw * 0.78;
    const skirt = mesh(new THREE.CylinderGeometry(topR, botR, D.legH + 0.06, 8, 1, false, Math.PI / 8), gm);
    skirt.position.y = -D.legH / 2 + 0.02; skirt.scale.z = 0.78 * girth; hips.add(skirt);
    acc.skirt = skirt;
    legs.L.thigh.visible = legs.R.thigh.visible = legs.L.shin.visible = legs.R.shin.visible = false;
    legs.L.boot.scale.set(0.9, 0.5, 0.9); legs.R.boot.scale.set(0.9, 0.5, 0.9);
    legs.L.boot.position.y += 0.08; legs.R.boot.position.y += 0.08;
  }
  if (spec.circlet) {
    const cm = PBR.gold({ color: spec.circlet, metal: 0.85, rough: 0.25 });
    const band = mesh(rbox(HW + 0.12, 0.045, HDp + 0.12, 0.02), cm); band.position.y = HH * 0.86; headTop.add(band);
    const gem = mesh(rbox(0.07, 0.07, 0.03, 0.015), new THREE.MeshStandardMaterial({ color: '#7fc8ff', emissive: '#5aa8ff', emissiveIntensity: 1.6 }));
    gem.position.set(0, HH * 0.86, HDp / 2 + 0.07); gem.rotation.z = Math.PI / 4; headTop.add(gem);
  }
  if (spec.crown) {
    const gold = PBR.gold({ color: '#e7b84a', metal: 0.9, rough: 0.28, emissive: '#3a2400', emissiveIntensity: 0.4 });
    const crown = new THREE.Group(); crown.position.y = HH + 0.08; headTop.add(crown);
    const ring = mesh(rbox(HW + 0.14, 0.12, HDp + 0.14, 0.03), gold); crown.add(ring);
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * TAU; const sp = mesh(rbox(0.09, 0.16, 0.06, 0.02), gold);
      const x = Math.cos(a) * (HW / 2 + 0.06), z = Math.sin(a) * (HDp / 2 + 0.06);
      sp.position.set(Math.max(-HW / 2 - 0.07, Math.min(HW / 2 + 0.07, x * 1.3)), 0.13, Math.max(-HDp / 2 - 0.07, Math.min(HDp / 2 + 0.07, z * 1.3)));
      sp.rotation.y = -a; crown.add(sp);
    }
    const ruby = mesh(rbox(0.09, 0.09, 0.04, 0.02), new THREE.MeshStandardMaterial({ color: '#ff2040', emissive: '#ff1030', emissiveIntensity: 1.5 }));
    ruby.position.set(0, 0, HDp / 2 + 0.08); ruby.rotation.z = Math.PI / 4; crown.add(ruby);
    acc.crown = crown;
  }
  if (spec.mitre) {
    const mt = canvasTex('mitre', 128, 256, (g, w, h) => {
      g.fillStyle = '#f6f3ea'; g.fillRect(0, 0, w, h);
      g.fillStyle = '#dcae45'; g.fillRect(0, h - 40, w, 40); g.fillRect(w / 2 - 12, 0, 24, h);
      g.fillStyle = '#b8323a'; g.fillRect(w / 2 - 6, 90, 12, 12);
    });
    const mm = mat('#ffffff', { map: mt, roughness: 0.5, emissive: '#221a08', emissiveIntensity: 0.3 });
    const mitre = mesh(new THREE.CylinderGeometry(0.12, 0.36, 0.6, 4, 1, false, Math.PI / 4), mm);
    mitre.scale.set(1, 1, 0.62); mitre.position.y = HH + 0.26; headTop.add(mitre);
    const tip = mesh(new THREE.ConeGeometry(0.13, 0.2, 4, 1), PBR.gold({ color: '#dcae45', metal: 0.7, rough: 0.3 })); tip.rotation.y = Math.PI / 4; tip.scale.z = 0.62; tip.position.y = HH + 0.66; headTop.add(tip);
    const band = mesh(rbox(HW + 0.1, 0.1, HDp * 0.7, 0.03), PBR.gold({ color: '#dcae45', metal: 0.7, rough: 0.3 })); band.position.y = HH + 0.02; headTop.add(band);
    acc.mitre = mitre;
  }
  if (spec.scarf) {
    const sm = clothify(mat(spec.scarf, { roughness: 0.9, map: clothTex(spec.scarf, 51) }), 3);
    const ring = mesh(rbox(tw * 0.78, 0.2, td + 0.14, 0.08), sm); ring.position.set(0, D.torsoH + 0.04, 0.02); spine.add(ring);
    const tail = mesh(rbox(0.18, 0.62, 0.08, 0.04), sm); tail.position.set(0.16, D.torsoH - 0.3, td / 2 + 0.06); tail.rotation.z = 0.08; spine.add(tail);
    const tail2 = mesh(rbox(0.18, 0.42, 0.08, 0.04), sm); tail2.position.set(-0.06, D.torsoH - 0.2, td / 2 + 0.1); tail2.rotation.z = -0.12; spine.add(tail2);
    acc.scarf = ring; acc.scarfTail = tail;
  }
  if (spec.beard) {
    const bm = mat('#ffffff', { roughness: 0.95, map: canvasTex('beard:' + spec.beard.color + (spec.beard.streak || ''), 128, 128, (g, w, h) => {
      g.fillStyle = spec.beard.color; g.fillRect(0, 0, w, h);
      const r = makeRng(9);
      for (let i = 0; i < 160; i++) { g.strokeStyle = r() < 0.5 ? shade(spec.beard.color, 0.82) : (spec.beard.streak && r() < 0.5 ? spec.beard.streak : shade(spec.beard.color, 1.15)); g.lineWidth = 2; const x = r() * w; g.beginPath(); g.moveTo(x, r() * h); g.lineTo(x + (r() - 0.5) * 6, r() * h); g.stroke(); }
    }) });
    // Beards start BELOW the mouth (mouth at ~y 0.14 on the face) so expressions stay readable.
    const mouthY = HH * 0.235;
    const bk = (w, h, d, x, y, z, rz = 0) => { const b = mesh(rbox(w, h, d, Math.min(0.05, w / 2 - 0.005, h / 2 - 0.005)), bm); b.position.set(x, y, z); b.rotation.z = rz; headTop.add(b); return b; };
    const zf = HDp / 2 + 0.05;
    // jaw sides (sideburns -> jaw) leave the cheeks/mouth clear
    for (const s2 of [-1, 1]) { bk(0.1, 0.34, HDp * 0.55, s2 * (HW / 2 + 0.02), HH * 0.3, 0.04); bk(0.12, 0.2, 0.12, s2 * (HW * 0.36), mouthY - 0.06, zf - 0.02, s2 * 0.25); }
    // moustache: two drooping halves above the mouth, gap in the middle
    for (const s2 of [-1, 1]) bk(0.15, 0.055, 0.07, s2 * 0.075, mouthY + 0.07, zf - 0.015, s2 * -0.28);
    if (spec.beard.long) { // long split beard from the chin
      bk(HW * 0.5, 0.16, 0.13, 0, mouthY - 0.12, zf);            // chin, just under the lower lip
      for (const s2 of [-1, 1]) bk(HW * 0.26, 0.62, 0.12, s2 * HW * 0.12, mouthY - 0.5, zf + 0.005, s2 * 0.06);
      bk(HW * 0.22, 0.3, 0.1, 0, mouthY - 0.92, zf + 0.01);       // tip
    } else { // full short beard around the chin
      bk(HW * 0.78, 0.2, 0.13, 0, mouthY - 0.12, zf);
      bk(HW * 0.5, 0.12, 0.12, 0, mouthY - 0.26, zf);
    }
    acc.beard = true;
  }
  if (spec.hat) {
    const hm = clothify(mat(spec.hat.color || '#5a3d2a', { roughness: 0.9 }), 3);
    if (spec.hat.kind === 'hood') {
      const h1 = mesh(rbox(HW + 0.16, HH * 0.75, HDp + 0.14, 0.12), hm); h1.position.set(0, HH * 0.68, -0.05); headTop.add(h1);
    } else if (spec.hat.kind === 'cap') {
      const h1 = mesh(rbox(HW + 0.1, 0.16, HDp + 0.1, 0.06), hm); h1.position.set(0, HH + 0.06, 0); headTop.add(h1);
      const brim = mesh(rbox(HW * 0.8, 0.04, 0.2, 0.02), hm); brim.position.set(0, HH - 0.0, HDp / 2 + 0.08); headTop.add(brim);
    } else if (spec.hat.kind === 'kerchief') {
      const h1 = mesh(rbox(HW + 0.1, 0.22, HDp + 0.1, 0.08), hm); h1.position.set(0, HH + 0.0, -0.02); headTop.add(h1);
    } else { // wide brim
      const h1 = mesh(rbox(HW * 0.9, 0.28, HDp * 0.9, 0.06), hm); h1.position.set(0, HH + 0.14, 0); headTop.add(h1);
      const brim = mesh(rbox(HW + 0.36, 0.05, HDp + 0.36, 0.02), hm); brim.position.set(0, HH + 0.01, 0); headTop.add(brim);
    }
  }

  root.scale.setScalar(spec.scale || 1);
  root.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });

  const ch = new Character(name, spec, { root, body, hips, spine, neck, headG, head, faceM, legs, arms, acc, rng });
  ch.setExpression('neutral', 0);
  ch.setPose({});
  return ch;
}

// ------------------------------------------------------------ Character class
const _q = new THREE.Quaternion(), _v = new THREE.Vector3(), _m = new THREE.Matrix4();
export class Character {
  constructor(name, spec, parts) {
    this.name = name; this.spec = spec;
    Object.assign(this, parts);
    this.faceStyle = { ...(spec.face || { id: name }) };
    this.blinkSeed = hash(name + (spec.seed || 0)) % 1000;
    this.expr = 'neutral';
    this.legScale = spec.legScale || 1;
    this.height = (DIM.legH * this.legScale + DIM.torsoH + DIM.headH * (spec.headScale || 1) + 0.05) * (spec.scale || 1);
  }
  /** Anchor groups for props: 'L' / 'R' hand grip (local -Y is along the forearm). */
  hand(side = 'R') { return this.arms[side].grip; }
  /** World-space position of the head centre (for camera aiming). */
  headWorld(target = new THREE.Vector3()) {
    this.root.updateMatrixWorld(true);
    return this.head.getWorldPosition(target);
  }
  /** World-space position of the face (slightly in front of head). */
  faceWorld(target = new THREE.Vector3()) {
    this.root.updateMatrixWorld(true);
    target.set(0, 0, DIM.headD / 2);
    return this.head.localToWorld(target);
  }
  /**
   * Set expression + deterministic blink. t = time in seconds (any consistent clock).
   * look = [x,y] pupil offset in -1..1 (x + = character's left / screen right when facing camera).
   */
  setExpression(name, t = 0, { look = [0, 0], blink = true } = {}) {
    this.expr = name;
    const b = blink && isBlinking(t, this.blinkSeed);
    const tex = faceTexture(this.faceStyle, name, b, look);
    if (this.faceM.map !== tex) { this.faceM.map = tex; this.faceM.needsUpdate = true; }
  }
  /** Apply a pose object (see Poses). Missing fields => rest. */
  setPose(p) {
    const P = (k, d = 0) => (p[k] ?? d);
    this.body.position.set(P('bodyX'), P('bodyY') - P('kneel') * (DIM.shinH * this.legScale - 0.02), P('bodyZ'));
    this.body.rotation.set(P('bodyRX'), P('bodyRY'), P('bodyRZ'));
    this.spine.rotation.set(P('spineX'), P('spineY'), P('spineZ'), 'YXZ');
    this.neck.rotation.set(P('headX'), P('headY'), P('headZ'), 'YXZ');
    for (const s of ['L', 'R']) {
      const a = p['arm' + s] || [0, 0, 0, 0];
      const sx = s === 'L' ? 1 : -1;
      // raise: forward (+) ; spread: outward (+) ; twist ; elbow bend (+ = forearm forward)
      this.arms[s].shoulder.rotation.set(-(a[0] || 0), sx * (a[2] || 0), sx * (0.03 + (a[1] || 0)), 'XZY');
      // shoulderUp (0..1): lift/widen the shoulder pivot (for overhead reaches); armStretch: lengthen the arm a bit
      const shU = P('shoulderUp'), base = this.arms[s].shoulder.userData.base;
      const rch = P('reach'); // 0..1: extra lift + length for clear overhead reaches (see holdLantern 'bothHigh')
      this.arms[s].shoulder.position.set(base.x + sx * 0.05 * shU, base.y + 0.13 * shU + 0.1 * rch, base.z);
      // stretch along the limb without non-uniform parent scale (which would skew the elbow angle)
      const A = this.arms[s], f = 1 + P('armStretch') + 0.55 * rch;
      A.upper.scale.y = f; A.upper.position.y = A.upper.userData.y0 * f; A.elbow.position.y = A.elbow.userData.y0 * f;
      A.fore.scale.y = f; A.fore.position.y = A.fore.userData.y0 * f;
      A.hand.position.y = A.hand.userData.y0 * (1 + (f - 1) * 0.85); A.grip.position.y = A.grip.userData.y0 * (1 + (f - 1) * 0.85);
      // grip 0..1: hands close into fists (shorter, slightly tilted) for holding props
      const gr = P('grip');
      this.arms[s].hand.scale.set(1 + 0.06 * gr, 1 - 0.25 * gr, 1 + 0.08 * gr);
      this.arms[s].hand.rotation.x = -0.25 * gr;
      this.arms[s].elbow.rotation.set(-(a[3] || 0), 0, 0);
      const l = p['leg' + s] || [0, 0, 0];
      this.legs[s].hip.rotation.set(-(l[0] || 0), 0, sx * (l[1] || 0));
      this.legs[s].knee.rotation.set(Math.max(0, l[2] || 0), 0, 0);
    }
    if (this.acc.cape) {
      // cape: total swing-back (rad) spread along the panels; capeCurl: extra bend toward the hem;
      // capeFlutter + capePhase: travelling wave (shot supplies the phase, e.g. t*12); capeUp 0..1: streams upward (falling)
      const cape = P('cape'), curl = P('capeCurl'), fl = P('capeFlutter'), ph = P('capePhase'), up = clamp(P('capeUp'), 0, 1);
      const segs = this.acc.capeSegs || [];
      const n = segs.length;
      const lean = Math.max(0, -(p.spineX || 0)) * 0.6;
      const rootA = 0.06 + lean + (n > 1 ? cape * 0.45 : cape) + fl * 0.08 * Math.sin(ph);
      this.acc.cape.rotation.x = lerp(rootA, 2.7 + fl * 0.1 * Math.sin(ph), up);
      for (let i = 1; i < n; i++) {
        const k = i / (n - 1);
        const a = (cape * 0.55) / (n - 1) + curl * 0.3 * k + fl * Math.sin(ph - i * 1.25) * (0.2 + 0.5 * k);
        const aUp = 0.12 * k + fl * 0.6 * Math.sin(ph - i * 1.25) * k;
        segs[i].rotation.x = lerp(a, aUp, up);
      }
    }
    if (this.acc.skirt) this.acc.skirt.rotation.x = (p.skirt ?? 0);
  }
  /** Turn the head toward a world point; weight 0..1. Call after setPose. Clamped to natural ranges. */
  lookAt(world, weight = 1) {
    this.root.updateMatrixWorld(true);
    const nw = this.neck.parent.matrixWorld;
    _m.copy(nw).invert();
    _v.copy(world).applyMatrix4(_m); // in spine space
    _v.y -= DIM.torsoH + DIM.headH * 0.5;
    const yaw = Math.atan2(_v.x, _v.z);
    const pitch = -Math.atan2(_v.y, Math.hypot(_v.x, _v.z));
    this.neck.rotation.y = lerp(this.neck.rotation.y, clamp(yaw, -1.1, 1.1), weight);
    this.neck.rotation.x = lerp(this.neck.rotation.x, clamp(pitch, -0.6, 0.7), weight);
  }
  /** Place at x,z on ground (y = groundY) facing yaw (rad, 0 = +Z). */
  place(x, z, yaw = 0, y = 0) { this.root.position.set(x, y, z); this.root.rotation.set(0, yaw, 0); return this; }
  /** Yaw that faces a world x,z point from current position. */
  yawTo(x, z) { return Math.atan2(x - this.root.position.x, z - this.root.position.z); }
}

/** Deterministic blinking: ~every 2.6–5 s, 0.13 s long. */
export function isBlinking(t, seed = 0) {
  const period = 3.4;
  const k = Math.floor(t / period + hash01(seed, 'ph'));
  const segStart = (k - hash01(seed, 'ph')) * period;
  const off = 0.3 + hash01(k, seed) * (period - 0.6);
  const dt = t - segStart - off;
  if (dt >= 0 && dt < 0.13) return true;
  // occasional double blink
  if (hash01(k, seed, 'd') < 0.2 && dt >= 0.24 && dt < 0.36) return true;
  return false;
}

// ------------------------------------------------------------ poses (pure functions)
const sin = Math.sin, cos = Math.cos;
/** Pose library. Each returns a pose object; combine with Poses.mix / Poses.add. */
export const Poses = {
  rest: () => ({}),
  /** breathing idle; seed varies phase; amp scales motion */
  idle(t, { seed = 0, amp = 1 } = {}) {
    const ph = hash01(seed) * TAU, b = sin(t * 2.1 + ph);
    const sway = noise1(t * 0.35, seed) * amp;
    return {
      bodyY: b * 0.008 * amp, spineX: 0.02 + b * 0.015 * amp, spineZ: sway * 0.025, spineY: noise1(t * 0.25, seed + 3) * 0.06 * amp,
      headX: -0.02 + noise1(t * 0.4, seed + 1) * 0.05 * amp, headY: noise1(t * 0.3, seed + 2) * 0.15 * amp, headZ: sway * 0.04,
      armL: [0.04 + b * 0.02 * amp, 0.06 + b * 0.015, 0, 0.12], armR: [0.04 - b * 0.02 * amp, 0.06 + b * 0.015, 0, 0.12],
      legL: [0, 0.02, 0], legR: [0, 0.02, 0],
    };
  },
  /** walk cycle; speed = cycles per second (~1.6 normal), amp 0..1 */
  walk(t, { speed = 1.6, amp = 1, seed = 0 } = {}) {
    const p = t * speed * TAU + hash01(seed) * TAU, s = sin(p);
    return {
      bodyY: Math.abs(cos(p)) * 0.05 * amp - 0.02, spineX: 0.06, spineY: s * 0.08 * amp,
      headY: -s * 0.05 * amp, headX: 0.0,
      armL: [-s * 0.55 * amp, 0.06, 0, 0.25 + Math.max(0, -s) * 0.3], armR: [s * 0.55 * amp, 0.06, 0, 0.25 + Math.max(0, s) * 0.3],
      legL: [s * 0.5 * amp, 0, Math.max(0, -cos(p)) * 0.6 * amp], legR: [-s * 0.5 * amp, 0, Math.max(0, cos(p)) * 0.6 * amp],
      cape: Math.abs(s) * 0.12 * amp + 0.08, capeFlutter: 0.06 * amp, capePhase: p * 1.0,
    };
  },
  /** run cycle (speed ~2.6) */
  run(t, { speed = 2.6, amp = 1, seed = 0 } = {}) {
    const p = t * speed * TAU + hash01(seed) * TAU, s = sin(p);
    return {
      bodyY: Math.abs(cos(p)) * 0.12 * amp - 0.06, spineX: 0.3 * amp, spineY: s * 0.12 * amp, headX: -0.2 * amp,
      armL: [-s * 1.0 * amp, 0.1, 0, 1.3], armR: [s * 1.0 * amp, 0.1, 0, 1.3],
      legL: [s * 0.9 * amp, 0, (0.3 + Math.max(0, -cos(p)) * 1.2) * amp], legR: [-s * 0.9 * amp, 0, (0.3 + Math.max(0, cos(p)) * 1.2) * amp],
      cape: 0.9 * amp + Math.abs(s) * 0.2, capeCurl: 0.5 * amp, capeFlutter: 0.22 * amp, capePhase: p * 1.6,
    };
  },
  /** raise arm(s) straight up. which: 'both'|'L'|'R'. amount 0..1 */
  raiseArms(t, { which = 'both', amount = 1, seed = 0 } = {}) {
    const w = sin(t * 3 + seed) * 0.05;
    const up = [2.95 * amount + w, 0.42 * amount, 0, 0.1];
    return { spineX: -0.08 * amount, headX: -0.2 * amount, shoulderUp: amount, armStretch: 0.16 * amount, armL: which !== 'R' ? up : undefined, armR: which !== 'L' ? up.slice() : undefined };
  },
  /** hold a lantern. hand 'R'|'L'; height 'low'|'chest'|'high'|'both' (both hands, in front of chest) */
  holdLantern(t, { hand = 'R', height = 'low', seed = 0 } = {}) {
    const b = Math.sin(t * 2.1 + hash01(seed) * TAU) * 0.02;
    const o = {};
    if (height === 'both') { // both hands together in front of the belly (lantern hangs from R grip)
      o.armL = [0.62 + b, -0.3, -1.5, 1.7]; o.armR = [0.62 + b, -0.3, -1.5, 1.7];
      o.headX = 0.2; o.spineX = 0.05;
      return o;
    }
    if (height === 'bothHigh') { // both hands lifting the lantern overhead
      // arms straight up beside the head, forearms folding inward ABOVE it: hands meet ~0.35 head-heights over the top
      o.armL = [3.08 + b, 0.1, -1.57, 1.15]; o.armR = [3.08 + b, 0.1, -1.57, 1.15];
      o.headX = -0.25; o.spineX = -0.06; o.shoulderUp = 1; o.armStretch = 0.15; o.reach = 1; o.grip = 1;
      return o;
    }
    const a = height === 'low' ? [0.32 + b, 0.08, 0, 0.55] : height === 'chest' ? [0.5 + b, 0.08, -0.55, 1.55] : [2.95 + b, 0.38, 0, 0.1];
    o['arm' + hand] = a;
    if (height === 'high') { o.headX = -0.3; o.spineX = -0.06; o.shoulderUp = 1; o.armStretch = 0.15; }
    return o;
  },
  /** point with an arm toward the front (raise ~1.5) or upward/downward */
  point(t, { hand = 'R', raise = 1.5, spread = 0 } = {}) {
    return { ['arm' + hand]: [raise + sin(t * 9) * 0.015, spread, 0, 0.05], spineY: (hand === 'R' ? 1 : -1) * 0.12 };
  },
  /** laughing shake (head back, shoulders bob, hands on belly) */
  laugh(t, { amp = 1, seed = 0 } = {}) {
    const f = sin(t * 18 + seed * 3) * amp;
    return {
      bodyY: Math.abs(f) * 0.02, spineX: -0.12 * amp + f * 0.03, headX: -0.3 * amp + f * 0.05, headZ: sin(t * 2 + seed) * 0.12 * amp,
      armL: [0.35, -0.25, 0, 1.3 + f * 0.08], armR: [0.35, -0.25, 0, 1.3 - f * 0.08],
    };
  },
  /** cheer: arms pump up and down */
  cheer(t, { amp = 1, seed = 0, speed = 3.2 } = {}) {
    const p = t * speed * TAU + hash01(seed) * TAU;
    const up = 2.55 + sin(p) * 0.3 * amp;
    return { bodyY: Math.max(0, sin(p)) * 0.06 * amp, spineX: -0.06, headX: -0.2, shoulderUp: 0.8, armStretch: 0.1, armL: [up, 0.62, 0, 0.35], armR: [up, 0.62, 0, 0.35] };
  },
  /** bow forward (amount 0..1) */
  bow(t, { amount = 1 } = {}) { return { spineX: 0.85 * amount, headX: 0.35 * amount, armL: [0.2 * amount, 0, 0, 0.2], armR: [0.2 * amount, 0, 0, 0.2] }; },
  /** kneel on both knees (amount 0..1). Body drops; shins lie on the ground. */
  kneel(t, { amount = 1 } = {}) {
    const k = amount;
    return {
      kneel: k,
      legL: [0.0, 0.04, 1.57 * k], legR: [0.0, 0.04, 1.57 * k], spineX: 0.1 * k,
    };
  },
  /** tremble overlay (add to another pose) */
  tremble(t, { amp = 1 } = {}) {
    const n = (k) => sin(t * 47 + k * 13) * 0.5 + sin(t * 31 + k * 7) * 0.5;
    return { bodyX: n(1) * 0.004 * amp, spineZ: n(2) * 0.01 * amp, headX: n(3) * 0.02 * amp, armL: [n(4) * 0.04 * amp, 0, 0, n(5) * 0.05 * amp], armR: [n(6) * 0.04 * amp, 0, 0, n(7) * 0.05 * amp] };
  },
  /** falling/tumbling: arms and legs flail, spin around body X (p 0..1 progress) */
  fall(t, { spin = 1 } = {}) {
    return {
      bodyRX: t * 0.8 * spin, bodyRZ: sin(t * 1.3) * 0.3,
      armL: [2.2 + sin(t * 5) * 0.4, 0.8, 0, 0.3], armR: [2.0 + sin(t * 5.5 + 1) * 0.4, 0.8, 0, 0.3],
      legL: [0.5 + sin(t * 4) * 0.3, 0.2, 0.6], legR: [-0.3 + sin(t * 4.4 + 1) * 0.3, 0.2, 0.3], cape: 1.6, capeUp: 0.85, capeFlutter: 0.35, capePhase: t * 9, headX: -0.3,
    };
  },
  /** hands clasped/hugging lantern at chest, head bowed (sad/shy) */
  clutch(t, { amount = 1 } = {}) { const a = [0.55 * amount, -0.3 * amount, -1.5 * amount, 2.0 * amount]; return { armL: a, armR: a.slice(), headX: 0.25 * amount, spineX: 0.08 * amount }; },
  /** shoulders slumped down (sad), amount 0..1 */
  slump(t, { amount = 1 } = {}) { return { spineX: 0.22 * amount, headX: 0.35 * amount, bodyY: -0.02 * amount, armL: [0.05, -0.02, 0, 0.05], armR: [0.05, -0.02, 0, 0.05] }; },

  /** weighted blend a*(1-w) + b*w (arms/legs arrays blended component-wise). Missing keys treated as 0. */
  mix(a, b, w) {
    const out = {};
    const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
    for (const k of keys) {
      const va = a[k], vb = b[k];
      if (Array.isArray(va) || Array.isArray(vb)) {
        const A = va || [0, 0, 0, 0], B = vb || [0, 0, 0, 0];
        out[k] = [0, 1, 2, 3].map((i) => lerp(A[i] || 0, B[i] || 0, w));
      } else out[k] = lerp(va || 0, vb || 0, w);
    }
    return out;
  },
  /** override: keys present in b replace a (per limb); useful to keep idle legs but take arms from another pose */
  over(a, b, w = 1) {
    const out = { ...a };
    for (const k of Object.keys(b)) {
      if (b[k] === undefined) continue;
      const va = a[k];
      if (Array.isArray(b[k])) { const A = va || [0, 0, 0, 0]; out[k] = [0, 1, 2, 3].map((i) => lerp(A[i] || 0, b[k][i] || 0, w)); }
      else out[k] = lerp(va || 0, b[k], w);
    }
    return out;
  },
  /** additive layer: a + b*w */
  add(a, b, w = 1) {
    const out = { ...a };
    for (const k of Object.keys(b)) {
      if (b[k] === undefined) continue;
      const va = a[k];
      if (Array.isArray(b[k])) { const A = va || [0, 0, 0, 0]; out[k] = [0, 1, 2, 3].map((i) => (A[i] || 0) + (b[k][i] || 0) * w); }
      else out[k] = (va || 0) + b[k] * w;
    }
    return out;
  },
};

// ------------------------------------------------------------ crowd
/**
 * randomTownsperson(seed, {child, rich, adult}) -> Character. Deterministic for a seed.
 */
export function randomTownsperson(seed, { child = false, rich = false } = {}) {
  const r = makeRng(hash('towns' + seed));
  const female = r() < 0.5;
  const skin = r.pick(SKINS);
  const hairC = child ? r.pick(HAIRS.slice(0, 8)) : r.pick(HAIRS);
  const pal = rich ? CLOTH_RICH : CLOTH_POOR;
  const shirt = r.pick(pal);
  const styleOpts = female ? ['long', 'bun', 'long', 'bowl', 'messy'] : ['short', 'curly', 'messy', 'spiky', 'bowl'];
  const spec = {
    name: 'towns' + seed, seed,
    scale: child ? r.range(0.72, 0.82) : r.range(0.95, 1.06), headScale: child ? 1.2 : 1.0, legScale: child ? 0.86 : 1,
    girth: child ? 1 : r.range(0.95, 1.18),
    face: { id: 'tp' + (seed % 23) + (child ? 'c' : 'a') + (female ? 'f' : 'm'), skin, iris: r.pick(['#5a4030', '#3e5f86', '#4f7a4a', '#6b6b6b', '#7a5a2a']), brow: shade(hairC, 0.8),
      lashes: female, freckles: r() < 0.2, blush: child ? 0.4 : 0.15, age: child ? 'kid' : (r() < 0.2 ? 'old' : 'adult'), eyeSize: child ? 1.02 : 0.95 },
    hair: { style: r.pick(styleOpts), color: hairC },
    outfit: { shirt, laces: r() < 0.5, belt: r() < 0.7 ? r.pick(['#3d2a1c', '#5a3d22', '#2a2a2a']) : undefined, vest: !rich && r() < 0.3 ? shade(r.pick(CLOTH_POOR), 0.8) : undefined, buttons: rich && r() < 0.6 ? '#e0b44c' : undefined, patches: !rich && r() < 0.3 ? 2 : 0, skin },
    sleeve: r() < 0.7 ? shirt : shade(shirt, 0.8), pants: r.pick(['#3e3a40', '#4b3a2a', '#2e3b4e', '#5a4a3a', '#3a4a3a']), boots: r.pick(['#3b2a1e', '#2a2018', '#4a3422']),
  };
  if (female && !child && r() < 0.5) spec.gown = { color: shirt, trim: rich ? 'trimGold' : undefined };
  if (r() < (child ? 0.12 : 0.3)) spec.hat = { kind: r.pick(['hood', 'cap', 'kerchief', 'brim']), color: r.pick(['#5a3d2a', '#3a4a5a', '#7a2a2a', '#d8cfb8', '#2f4a3a']) };
  if (!child && !female && r() < 0.3) spec.beard = { color: shade(hairC, 0.9) };
  if (r() < 0.25 && !spec.gown) spec.cloak = { color: r.pick(['#4a3a2a', '#2f3e52', '#5a2a2a', '#3a4a32']), patches: rich ? 0 : 1, hood: r() < 0.5 };
  if (child && rich && r() < 0.3) spec.scarf = r.pick(['#e8c040', '#4a90e0', '#e04a8a']);
  return makeCharacter(spec);
}

// ------------------------------------------------------------ prop grip helper
const _a = new THREE.Vector3(), _b = new THREE.Vector3(), _mid = new THREE.Vector3(), _dir = new THREE.Vector3(), _wq = new THREE.Quaternion(), _pq2 = new THREE.Quaternion(), _up = new THREE.Vector3(0, 1, 0);
/**
 * Place/orient a prop so the character's hand(s) hold it. Call every frame AFTER ch.setPose(...).
 *   gripProp(elin, broom, { hands: 'both', mode: 'shaft' })            // shaft (+Y of the prop) runs through both fists
 *   gripProp(elin, lantern.group, { hands: 'both', mode: 'aloft', lift: 0.5 }) // held upright on top of both hands
 *   gripProp(priest, staff, { hands: 'R', mode: 'shaft', dir: [0, 1, 0] })    // one hand, shaft pointing world-up
 * opts: hands 'both'|'L'|'R'; mode 'shaft' (prop +Y along the line between the hands, or along `dir` for one hand),
 *   'aloft' (prop upright, origin lifted `lift` m above the hands), 'hang' (prop upright, origin at the hands);
 *   slide: move the prop along its axis (m); yaw: extra spin about the prop axis (rad).
 * The prop may be parented anywhere (scene, hand, ...). Also sets nothing on the pose: add { grip: 1 } yourself.
 */
export function gripProp(ch, prop, { hands = 'both', mode = 'shaft', lift = 0, slide = 0, yaw = 0, dir = null } = {}) {
  ch.root.updateMatrixWorld(true);
  const hL = ch.arms.L.hand, hR = ch.arms.R.hand;
  if (hands === 'both') { hL.getWorldPosition(_a); hR.getWorldPosition(_b); _mid.copy(_a).add(_b).multiplyScalar(0.5); }
  else { (hands === 'L' ? hL : hR).getWorldPosition(_mid); }
  let q;
  if (mode === 'shaft') {
    if (dir) _dir.set(dir[0], dir[1], dir[2]).normalize();
    else if (hands === 'both') { _dir.copy(_a).sub(_b); if (_dir.y < 0) _dir.negate(); _dir.normalize(); }
    else { (hands === 'L' ? ch.arms.L.elbow : ch.arms.R.elbow).getWorldQuaternion(_wq); _dir.set(0, -1, 0).applyQuaternion(_wq).normalize(); }
    _wq.setFromUnitVectors(_up, _dir);
    q = _wq.clone().multiply(_pq2.setFromAxisAngle(_up, yaw + ch.root.rotation.y));
    _mid.addScaledVector(_dir, slide);
  } else {
    q = _wq.setFromAxisAngle(_up, ch.root.rotation.y + yaw).clone();
    if (mode === 'aloft') _mid.y += lift;
  }
  const parent = prop.parent;
  if (parent) { parent.updateMatrixWorld(true); parent.getWorldQuaternion(_pq2); prop.quaternion.copy(_pq2.invert().multiply(q)); prop.position.copy(parent.worldToLocal(_mid.clone())); }
  else { prop.quaternion.copy(q); prop.position.copy(_mid); }
  prop.updateMatrixWorld(true);
}

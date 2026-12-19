// Eldermoor town square at midnight. Reused by many shots.
//
//   const sq = buildSquare(ctx, { scene });   // adds itself + lights + fog + sky to scene
//   ... per frame: sq.update(t)               // fireflies, lanterns swing, flags, flicker
//
// Layout (metres, Y up): Great Tree trunk at origin; round stone dais (top at sq.daisTop, radius
// sq.daisRadius); square floor radius ~30; ring of timber houses r≈33-40; temple facade to the
// NORTH (-Z, door at z≈-33); royal keep + balcony to the EAST (+X, balcony at x≈33, y≈7.5);
// default "front" of the tree (where the child line stands) faces +Z (south). Moon is NW-high.
import * as THREE from 'three';
import { rbox, mat, mesh, canvasTex, normalTexFromHeight, makeRng, hash, TAU, shade, glowTex, noise1, clamp, lerp, hash01 } from './core.js';
import { makeParticles, makeGlowPoints, glowSprite, makeGodRay } from './fx.js';
import { makeBunting, makeStreetLamp, makeBanner, makeTorch, pendulum } from './props.js';
import { randomTownsperson, Poses } from './character.js';
import { M as SM, applyEnvSafe } from './x_square_mats.js';
import * as SET from './x_square_set.js';

export const SQUARE = {
  daisTop: 0.55, daisRadius: 6.2, trunkRadius: 2.3, squareRadius: 31,
  templeZ: -36, keepX: 36, balconyY: 7.6,
  moonDir: new THREE.Vector3(-0.45, 0.62, -0.64).normalize(),
};

// ------------------------------------------------------------------ textures
function cobbleDraw(g, w, h, heightMode) {
  const r = makeRng(77);
  g.fillStyle = heightMode ? '#000' : '#3b3a40'; g.fillRect(0, 0, w, h);
  const rows = 12, rh = h / rows;
  for (let j = 0; j < rows; j++) {
    let x = (j % 2) * rh * 0.5 - rh;
    while (x < w + rh) {
      const sw = rh * (0.8 + r() * 0.6);
      const cx = x + sw / 2, cy = j * rh + rh / 2;
      const draw = (ox, oy) => {
        if (heightMode) {
          const gr = g.createRadialGradient(cx + ox - 3, cy + oy - 3, 1, cx + ox, cy + oy, sw * 0.55);
          gr.addColorStop(0, '#fff'); gr.addColorStop(0.6, '#bbb'); gr.addColorStop(1, '#333');
          g.fillStyle = gr;
        } else {
          const v = 0.75 + r() * 0.5;
          const base = r() < 0.15 ? '#6a6058' : r() < 0.3 ? '#5c5f6b' : '#6d6c72';
          g.fillStyle = shade(base, v);
        }
        g.beginPath(); g.ellipse(cx + ox, cy + oy, sw / 2 - 2.5, rh / 2 - 2.5, (r() - 0.5) * 0.2, 0, TAU); g.fill();
      };
      draw(0, 0); if (cx > w - rh) draw(-w, 0); if (cx < rh) draw(w, 0);
      x += sw;
    }
  }
  if (!heightMode) { // grime/moss in cracks
    for (let i = 0; i < 400; i++) { g.fillStyle = `rgba(${r() < 0.3 ? '40,70,40' : '20,20,25'},${0.1 + r() * 0.15})`; g.fillRect(r() * w, r() * h, 3 + r() * 6, 2 + r() * 4); }
  }
}
const cobbleTex = (rep) => canvasTex('cobble', 512, 512, (g, w, h) => cobbleDraw(g, w, h, false), { repeat: [rep, rep] });
const cobbleNorm = (rep) => normalTexFromHeight('cobbleN', 512, 512, (g, w, h) => cobbleDraw(g, w, h, true), 3, [rep, rep]);

function stoneBlocksDraw(g, w, h, base = '#7a7470', rows = 8, seed = 5) {
  const r = makeRng(seed);
  g.fillStyle = shade(base, 0.55); g.fillRect(0, 0, w, h);
  const rh = h / rows;
  for (let j = 0; j < rows; j++) {
    let x = (j % 2) * -rh;
    while (x < w) {
      const bw = rh * (1.4 + r() * 1.2);
      g.fillStyle = shade(base, 0.8 + r() * 0.35);
      g.fillRect(x + 2, j * rh + 2, bw - 4, rh - 4);
      g.fillStyle = 'rgba(255,255,255,0.06)'; g.fillRect(x + 2, j * rh + 2, bw - 4, 3);
      x += bw;
    }
  }
}
const stoneTex = (key, base, rows, rep = [1, 1]) => canvasTex('stone:' + key, 256, 256, (g, w, h) => stoneBlocksDraw(g, w, h, base, rows, hash(key)), { repeat: rep });

const PLASTER = ['#efe1c4', '#ead7b0', '#f2e6d6', '#e7cfb8', '#dfe0d6', '#f0dcc0'];
const BEAM = ['#4a2e1e', '#3a2418', '#5a3a26'];
/** Timber-frame wall: colour + matching emissive (windows) texture. */
function timberTex(v) {
  const r0 = makeRng(hash('tw' + v));
  const plaster = PLASTER[v % PLASTER.length], beam = BEAM[v % BEAM.length];
  const lit = []; // window lit flags
  const nwin = 2 + (v % 2);
  for (let i = 0; i < nwin * 2; i++) lit.push(r0() < 0.78);
  const draw = (g, w, h, emissive) => {
    const r = makeRng(hash('tw' + v));
    if (emissive) { g.fillStyle = '#000'; g.fillRect(0, 0, w, h); }
    else {
      g.fillStyle = plaster; g.fillRect(0, 0, w, h);
      for (let i = 0; i < 300; i++) { g.fillStyle = `rgba(120,90,60,${r() * 0.07})`; g.fillRect(r() * w, r() * h, 4 + r() * 10, 4 + r() * 10); }
      g.fillStyle = beam;
      g.fillRect(0, 0, w, 14); g.fillRect(0, h - 14, w, 14); g.fillRect(0, h / 2 - 6, w, 12);
      for (let i = 0; i <= 4; i++) g.fillRect(i * (w / 4) - 6, 0, 12, h);
      g.lineWidth = 10; g.strokeStyle = beam;
      for (let i = 0; i < 4; i++) if ((i + v) % 2 === 0) { g.beginPath(); g.moveTo(i * w / 4, h / 2); g.lineTo((i + 1) * w / 4, h); g.moveTo((i + 1) * w / 4, h / 2); g.lineTo(i * w / 4, h); g.stroke(); }
    }
    // windows (two rows)
    let k = 0;
    for (let row = 0; row < 2; row++) for (let i = 0; i < nwin; i++) {
      const ww = 40, wh = 56;
      const cx = (i + 0.5) * (w / nwin), cy = row === 0 ? h * 0.25 : h * 0.73;
      const on = lit[k++];
      if (emissive) {
        if (on) { const gr = g.createLinearGradient(0, cy - wh / 2, 0, cy + wh / 2); gr.addColorStop(0, '#ffb24a'); gr.addColorStop(1, '#ffdf8a'); g.fillStyle = gr; }
        else g.fillStyle = '#000';
        g.fillRect(cx - ww / 2, cy - wh / 2, ww, wh);
        g.fillStyle = '#000'; g.fillRect(cx - 2, cy - wh / 2, 4, wh); g.fillRect(cx - ww / 2, cy - 2, ww, 4);
      } else {
        g.fillStyle = beam; g.fillRect(cx - ww / 2 - 7, cy - wh / 2 - 7, ww + 14, wh + 14);
        g.fillStyle = on ? '#ffc060' : '#1e2433'; g.fillRect(cx - ww / 2, cy - wh / 2, ww, wh);
        g.fillStyle = beam; g.fillRect(cx - 2, cy - wh / 2, 4, wh); g.fillRect(cx - ww / 2, cy - 2, ww, 4);
        // shutters
        g.fillStyle = ['#3d6b4a', '#7a3a2a', '#3a527a', '#6b5a2a'][(v + i) % 4];
        g.fillRect(cx - ww / 2 - 22, cy - wh / 2, 14, wh); g.fillRect(cx + ww / 2 + 8, cy - wh / 2, 14, wh);
        // flower box
        if ((i + row + v) % 3 === 0) { g.fillStyle = '#5a3a22'; g.fillRect(cx - ww / 2 - 4, cy + wh / 2 + 6, ww + 8, 8); g.fillStyle = ['#e04a5a', '#f0c040', '#d070e0'][v % 3]; for (let f = 0; f < 5; f++) g.fillRect(cx - ww / 2 + f * 10, cy + wh / 2, 6, 6); }
      }
    }
  };
  return {
    map: canvasTex('timber:' + v, 256, 256, (g, w, h) => draw(g, w, h, false)),
    emissiveMap: canvasTex('timberE:' + v, 256, 256, (g, w, h) => draw(g, w, h, true)),
  };
}
function groundFloorTex(v) {
  return {
    map: canvasTex('gfloor:' + v, 256, 128, (g, w, h) => {
      stoneBlocksDraw(g, w, h, ['#857c74', '#7a7a80', '#8a7a6a'][v % 3], 5, 30 + v);
      // door
      g.fillStyle = '#3a2416'; g.beginPath(); g.moveTo(w * 0.38, h); g.lineTo(w * 0.38, h * 0.3); g.quadraticCurveTo(w * 0.5, h * 0.05, w * 0.62, h * 0.3); g.lineTo(w * 0.62, h); g.fill();
      g.strokeStyle = '#24160e'; g.lineWidth = 3; for (let i = 1; i < 4; i++) { g.beginPath(); g.moveTo(w * (0.38 + i * 0.06), h * 0.25); g.lineTo(w * (0.38 + i * 0.06), h); g.stroke(); }
      g.fillStyle = '#c9a04a'; g.fillRect(w * 0.57, h * 0.62, 5, 5);
      // shop window
      if (v % 2 === 0) { g.fillStyle = '#ffc060'; g.fillRect(w * 0.08, h * 0.35, w * 0.22, h * 0.38); g.fillStyle = '#3a2416'; g.fillRect(w * 0.18, h * 0.35, 4, h * 0.38); }
      if (v % 3 === 0) { g.fillStyle = '#ffc060'; g.fillRect(w * 0.72, h * 0.35, w * 0.2, h * 0.38); g.fillStyle = '#3a2416'; g.fillRect(w * 0.81, h * 0.35, 4, h * 0.38); }
    }),
    emissiveMap: canvasTex('gfloorE:' + v, 256, 128, (g, w, h) => {
      g.fillStyle = '#000'; g.fillRect(0, 0, w, h);
      if (v % 2 === 0) { g.fillStyle = '#ffb24a'; g.fillRect(w * 0.08, h * 0.35, w * 0.22, h * 0.38); g.fillStyle = '#000'; g.fillRect(w * 0.18, h * 0.35, 4, h * 0.38); }
      if (v % 3 === 0) { g.fillStyle = '#ffb24a'; g.fillRect(w * 0.72, h * 0.35, w * 0.2, h * 0.38); g.fillStyle = '#000'; g.fillRect(w * 0.81, h * 0.35, 4, h * 0.38); }
    }),
  };
}
const ROOFS = ['#5a3a3a', '#3d4656', '#6b3b2a', '#4a4a52', '#7a4a32'];
function roofTex(v) {
  return canvasTex('roof:' + v, 128, 128, (g, w, h) => {
    const base = ROOFS[v % ROOFS.length];
    g.fillStyle = shade(base, 0.6); g.fillRect(0, 0, w, h);
    const r = makeRng(40 + v);
    for (let j = 0; j < 8; j++) for (let i = 0; i < 8; i++) {
      g.fillStyle = shade(base, 0.8 + r() * 0.4);
      const x = i * 16 + (j % 2) * 8;
      g.beginPath(); g.moveTo(x + 1, j * 16 + 1); g.lineTo(x + 15, j * 16 + 1); g.lineTo(x + 15, j * 16 + 12); g.quadraticCurveTo(x + 8, j * 16 + 17, x + 1, j * 16 + 12); g.fill();
    }
  }, { repeat: [3, 2] });
}

// ------------------------------------------------------------------ builders
function buildHouse(v, r) {
  const g = new THREE.Group();
  const w = 6 + r() * 3, d = 6 + r() * 2;
  const h1 = 3.2 + r() * 0.6, floors = 1 + (r() < 0.6 ? 1 : 0) + (r() < 0.25 ? 1 : 0), fh = 3.0;
  const gf = groundFloorTex(v % 6);
  const gm = new THREE.MeshStandardMaterial({ map: gf.map, emissiveMap: gf.emissiveMap, emissive: 0xffffff, emissiveIntensity: 1.6, roughness: 0.9 });
  const base = mesh(new THREE.BoxGeometry(w, h1, d), gm); base.position.y = h1 / 2; g.add(base);
  let y = h1;
  const tt = timberTex(v % 8);
  const tm = new THREE.MeshStandardMaterial({ map: tt.map, emissiveMap: tt.emissiveMap, emissive: 0xffffff, emissiveIntensity: 1.8, roughness: 0.92 });
  for (let f = 0; f < floors; f++) {
    const jw = w + 0.5 + f * 0.3, jd = d + 0.5 + f * 0.3;
    const fl = mesh(new THREE.BoxGeometry(jw, fh, jd), tm); fl.position.y = y + fh / 2; g.add(fl);
    const ledge = mesh(rbox(jw + 0.2, 0.25, jd + 0.2, 0.05), mat('#3a2418')); ledge.position.y = y + 0.05; g.add(ledge);
    y += fh;
  }
  // roof: two slabs + gables
  const rw = w + 1.4 + floors * 0.3, rd = d + 1.4 + floors * 0.3;
  const rh = rw * (0.55 + r() * 0.25);
  const slope = Math.atan2(rh, rw / 2), slabL = Math.hypot(rh, rw / 2) + 0.3;
  const rmat = mat('#ffffff', { map: roofTex(v), roughness: 0.8 });
  for (const s of [-1, 1]) {
    const slab = mesh(new THREE.BoxGeometry(slabL, 0.3, rd), rmat);
    slab.position.set(s * rw / 4, y + rh / 2, 0); slab.rotation.z = -s * slope; g.add(slab);
  }
  const shape = new THREE.Shape(); shape.moveTo(-rw / 2 + 0.6, 0); shape.lineTo(rw / 2 - 0.6, 0); shape.lineTo(0, rh - 0.4); shape.closePath();
  const gab = new THREE.ShapeGeometry(shape);
  const gmat = mat(PLASTER[v % PLASTER.length], { roughness: 0.95, side: THREE.DoubleSide });
  for (const s of [-1, 1]) { const gm2 = mesh(gab, gmat); gm2.position.set(0, y, s * (rd / 2 - 0.65)); g.add(gm2); }
  // gable beam + round window
  const beamM = mat('#3a2418');
  for (const s of [-1, 1]) {
    const b = mesh(rbox(0.25, rh * 0.9, 0.2, 0.03), beamM); b.position.set(0, y + rh * 0.4, s * (rd / 2 - 0.6)); g.add(b);
    const win = new THREE.Mesh(new THREE.CircleGeometry(0.45, 12), new THREE.MeshBasicMaterial({ color: new THREE.Color(2.4, 1.5, 0.6) }));
    win.position.set(0, y + rh * 0.35, s * (rd / 2 - 0.58)); if (s < 0) win.rotation.y = Math.PI; g.add(win);
  }
  // chimney
  if (r() < 0.8) {
    const ch = mesh(rbox(0.9, rh + 1.2, 0.9, 0.05), mat(shade('#7a6a60', 0.8 + r() * 0.3))); ch.position.set((r() - 0.5) * rw * 0.5, y + (rh + 1.2) / 2 - 0.2, (r() - 0.5) * rd * 0.4); g.add(ch);
  }
  g.userData = { w, d, height: y + rh };
  g.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
  return g;
}

function taperedTube(points, r0, r1, radial = 8, segs = 24, noiseAmt = 0.1, seed = 1) {
  const curve = new THREE.CatmullRomCurve3(points);
  const geo = new THREE.TubeGeometry(curve, segs, 1, radial, false);
  const pos = geo.attributes.position;
  const fr = curve.computeFrenetFrames(segs, false);
  const v = new THREE.Vector3();
  for (let i = 0; i <= segs; i++) {
    const u = i / segs;
    const c = curve.getPointAt(u);
    const rad = lerp(r0, r1, Math.pow(u, 0.8));
    for (let j = 0; j <= radial; j++) {
      const idx = i * (radial + 1) + j;
      v.fromBufferAttribute(pos, idx).sub(c);
      const a = (j / radial) * TAU;
      const n = 1 + noiseAmt * (noise1(a * 2 + u * 6, seed) + 0.5 * noise1(u * 15 + a * 3, seed + 9));
      v.normalize().multiplyScalar(rad * n).add(c);
      pos.setXYZ(idx, v.x, v.y, v.z);
    }
  }
  geo.computeVertexNormals();
  return geo;
}

function barkTex() {
  return canvasTex('bark', 256, 512, (g, w, h) => {
    g.fillStyle = '#4a3226'; g.fillRect(0, 0, w, h);
    const r = makeRng(12);
    for (let i = 0; i < 140; i++) {
      const x = r() * w, ww = 3 + r() * 10;
      g.fillStyle = r() < 0.5 ? `rgba(30,18,12,${0.3 + r() * 0.4})` : `rgba(120,90,70,${0.15 + r() * 0.25})`;
      g.beginPath(); g.moveTo(x, 0);
      for (let y = 0; y <= h; y += 32) g.lineTo(x + Math.sin(y * 0.02 + i) * 6, y);
      g.lineTo(x + ww, h); for (let y = h; y >= 0; y -= 32) g.lineTo(x + ww + Math.sin(y * 0.02 + i) * 6, y);
      g.fill();
    }
    for (let i = 0; i < 60; i++) { g.fillStyle = `rgba(70,110,60,${0.15 + r() * 0.2})`; g.beginPath(); g.ellipse(r() * w, r() * h, 6 + r() * 14, 4 + r() * 8, 0, 0, TAU); g.fill(); }
    for (let i = 0; i < 6; i++) { const x = r() * w, y = r() * h; g.fillStyle = 'rgba(25,14,10,0.5)'; g.beginPath(); g.ellipse(x, y, 7, 11, 0, 0, TAU); g.fill(); }
    for (let i = 0; i < 40; i++) { g.fillStyle = 'rgba(30,18,12,0.5)'; g.fillRect(r() * w, r() * h, 16 + r() * 30, 2 + r() * 2); }
  }, { repeat: [3, 2] });
}

function barkHeight(g, w, h) {
  g.fillStyle = '#808080'; g.fillRect(0, 0, w, h);
  const r = makeRng(13);
  for (let i = 0; i < 90; i++) {
    const x = r() * w, ww = 4 + r() * 12;
    g.fillStyle = r() < 0.6 ? '#202020' : '#e0e0e0';
    g.globalAlpha = 0.5;
    g.beginPath(); g.moveTo(x, 0);
    for (let y = 0; y <= h; y += 32) g.lineTo(x + Math.sin(y * 0.02 + i) * 6, y);
    g.lineTo(x + ww, h); for (let y = h; y >= 0; y -= 32) g.lineTo(x + ww + Math.sin(y * 0.02 + i) * 6, y);
    g.fill();
  }
  g.globalAlpha = 1;
  for (let i = 0; i < 6; i++) { // knots + horizontal cracks
    const x = r() * w, y = r() * h;
    const gr = g.createRadialGradient(x, y, 1, x, y, 14 + r() * 10); gr.addColorStop(0, '#101010'); gr.addColorStop(0.6, '#f0f0f0'); gr.addColorStop(1, 'rgba(128,128,128,0)');
    g.fillStyle = gr; g.beginPath(); g.ellipse(x, y, 16, 24, 0, 0, TAU); g.fill();
    g.fillStyle = '#202020'; g.fillRect(r() * w, r() * h, 20 + r() * 30, 3);
  }
}
const barkNorm = () => normalTexFromHeight('barkN', 256, 512, barkHeight, 4, [3, 2]);
function buildTree(r, opts) {
  const g = new THREE.Group();
  const bark = new THREE.MeshStandardMaterial({ map: barkTex(), normalMap: barkNorm(), normalScale: new THREE.Vector2(1.4, 1.4), roughness: 0.92, color: 0xc8b0a0 });
  // trunk: gnarled cylinder
  const H = 12.5, segs = 30, radial = 20;
  const trunkGeo = new THREE.CylinderGeometry(1, 1, H, radial, segs, true);
  trunkGeo.translate(0, H / 2, 0);
  const p = trunkGeo.attributes.position, v = new THREE.Vector3();
  for (let i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i);
    const y = v.y, u = y / H;
    const a = Math.atan2(v.z, v.x);
    let rad = lerp(SQUARE.trunkRadius * 1.05, 1.15, Math.pow(u, 0.6)) + Math.pow(Math.max(0, 0.16 - u) / 0.16, 2) * 1.0;
    rad *= 1 + 0.16 * noise1(a * 2.5 + u * 3, 3) + 0.1 * Math.sin(a * 5 + u * 9);
    const tw = u * 1.4;
    const ang = a + tw;
    const lean = Math.sin(u * 2.2) * 0.6;
    p.setXYZ(i, Math.cos(ang) * rad + lean, y, Math.sin(ang) * rad);
  }
  trunkGeo.computeVertexNormals();
  const trunk = mesh(trunkGeo, bark); g.add(trunk);
  const paths = []; // bough + root centre-lines (for snow caps / fairy lights)
  // roots
  const nRoots = 9;
  for (let i = 0; i < nRoots; i++) {
    const a = (i / nRoots) * TAU + r() * 0.3;
    const len = 4.5 + r() * 3.5;
    const pts = [
      new THREE.Vector3(Math.cos(a) * 1.6, 2.6, Math.sin(a) * 1.6),
      new THREE.Vector3(Math.cos(a) * 3.0, 1.0, Math.sin(a) * 3.0),
      new THREE.Vector3(Math.cos(a + 0.1) * (3.4 + len * 0.45), SQUARE.daisTop + 0.15, Math.sin(a + 0.1) * (3.4 + len * 0.45)),
      new THREE.Vector3(Math.cos(a + 0.18) * (3.2 + len), -0.4, Math.sin(a + 0.18) * (3.2 + len)),
    ];
    // keep the front (+Z, where the children stand) clearer: shorter roots there
    const front = Math.cos(a - Math.PI / 2) > 0.75;
    if (front) { pts[2].multiplyScalar(0.78); pts[2].y = SQUARE.daisTop + 0.1; pts[3].multiplyScalar(0.7); pts[3].y = 0.2; }
    g.add(mesh(taperedTube(pts, 0.85, 0.12, 9, 20, 0.07, i), bark));
    paths.push({ pts, r0: 0.85, r1: 0.12, root: true });
  }
  // Architecture: 7 thick boughs spread from the trunk, each carrying one distinct rounded canopy mass at
  // its tip (+ a smaller secondary mass on alternate boughs) and a modest crown mass; dark sky gaps between.
  const clusters = [], radii = [];
  const nBr = 7;
  const branchTips = [];
  for (let i = 0; i < nBr; i++) {
    const a = (i / nBr) * TAU + 0.35 + (r() - 0.5) * 0.25;
    const y0 = 6.4 + r() * 1.8;
    const len = 10 + r() * 2.5;
    const rise = 4.2 + r() * 1.6;
    const pts = [
      new THREE.Vector3(Math.cos(a) * 0.5, y0 - 0.6, Math.sin(a) * 0.5),
      new THREE.Vector3(Math.cos(a) * len * 0.3, y0 + rise * 0.35, Math.sin(a) * len * 0.3),
      new THREE.Vector3(Math.cos(a + 0.08) * len * 0.66, y0 + rise * 0.8, Math.sin(a + 0.08) * len * 0.66),
      new THREE.Vector3(Math.cos(a + 0.12) * len, y0 + rise, Math.sin(a + 0.12) * len),
    ];
    g.add(mesh(taperedTube(pts, 1.05, 0.28, 8, 18, 0.1, 20 + i), bark));
    paths.push({ pts, r0: 1.05, r1: 0.28 });
    branchTips.push(pts[3]);
    clusters.push(pts[3].clone().add(new THREE.Vector3(0, 1.3, 0))); radii.push(3.4 + r() * 0.6);
    if (i % 2 === 0) { // secondary branch + smaller mass between boughs
      const s0 = pts[1].clone().lerp(pts[2], 0.55);
      const sa = a + 0.45;
      const s1 = new THREE.Vector3(Math.cos(sa) * len * 0.62, y0 + rise + 1.6, Math.sin(sa) * len * 0.62);
      g.add(mesh(taperedTube([s0, s0.clone().lerp(s1, 0.5).add(new THREE.Vector3(0, 0.6, 0)), s1], 0.5, 0.15, 6, 10, 0.08, 40 + i), bark));
      clusters.push(s1.clone().add(new THREE.Vector3(0, 1.0, 0))); radii.push(2.4 + r() * 0.4);
    }
  }
  clusters.push(new THREE.Vector3(0.5, 15.8, -0.5)); radii.push(3.6);
  // leaves: instanced cubes with glowing teal->gold colours
  const leafGeo = rbox(1, 1, 1, 0.12, 1);
  const leafMat = new THREE.MeshStandardMaterial({ color: 0x1a2220, roughness: 0.55, emissive: 0xffffff, emissiveIntensity: 0.8 });
  leafMat.onBeforeCompile = (sh) => {
    sh.uniforms.uLeafGlow = leafUniform;
    sh.fragmentShader = 'uniform float uLeafGlow;\n' + sh.fragmentShader.replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\n totalEmissiveRadiance *= vColor.rgb * uLeafGlow;');
  };
  const leafUniform = { value: 1 };
  // Layered clusters: each cluster has its own jade/teal hue; cubes are dark underneath, bright on the
  // outer rim/top; gold highlights are grouped on the upper-outer side of some clusters (not speckled).
  const nPer = opts.leavesPerCluster || 58;
  const leaves = new THREE.InstancedMesh(leafGeo, leafMat, Math.round(radii.reduce((s2, R) => s2 + nPer * Math.pow(R / 3.2, 2) * 1.6, 0)) + clusters.length);
  const dummy = new THREE.Object3D();
  const HUES = ['#1fbf9c', '#25c8b6', '#2ab890', '#1aa8a0', '#3ccfa8'].map((h) => new THREE.Color(h));
  const gold = new THREE.Color('#ffc84a'), under = new THREE.Color('#06302e'), c = new THREE.Color();
  let k = 0;
  const leafPts = [];
  clusters.forEach((cp, ci) => {
    const R = radii[ci];
    const nHere = Math.round(nPer * Math.pow(R / 3.2, 2) * 1.6);
    const base = HUES[ci % HUES.length];
    const hasGold = ci % 3 === 0;
    const gdir = new THREE.Vector3(cp.x, 0, cp.z).normalize(); // gold faces outward/up
    for (let i = 0; i < nHere; i++) {
      const u = r(), th = r() * TAU, ph = Math.acos(2 * r() - 1);
      const rr = R * Math.pow(u, 0.22); // biased to the shell => clear rounded silhouette
      const lx = rr * Math.sin(ph) * Math.cos(th), lz = rr * Math.sin(ph) * Math.sin(th);
      const ly = Math.max(rr * Math.cos(ph) * 0.62, -R * 0.3); // flattened underside
      const x = cp.x + lx, y = cp.y + ly, z = cp.z + lz;
      dummy.position.set(x, y, z);
      dummy.rotation.set(r() * 0.6, r() * TAU, r() * 0.6);
      dummy.scale.setScalar((0.42 + r() * 0.32) * (R / 3.6));
      dummy.updateMatrix(); leaves.setMatrixAt(k, dummy.matrix);
      const hgt = ly / (R * 0.62);                  // -1 bottom .. 1 top
      const rim = rr / R;
      c.copy(base).lerp(under, clamp(0.55 - hgt * 0.6, 0, 0.85));
      let bright = (0.45 + 0.6 * rim) * (0.85 + 0.3 * r());
      if (hasGold && hgt > 0.25 && (lx * gdir.x + lz * gdir.z) / R > -0.1 && r() < 0.4) { c.copy(gold); bright = 0.9 + 0.5 * r(); }
      c.multiplyScalar(bright);
      leaves.setColorAt(k, c);
      if (i % 5 === 0) leafPts.push([x, y - 0.6, z]);
      k++;
    }
  });
  leaves.count = k;
  leaves.castShadow = false; leaves.receiveShadow = false;
  g.add(leaves);
  // canopy halo sprites (soft volumetric glow)
  const halos = [];
  for (let i = 0; i < clusters.length; i++) {
    const s = glowSprite(i % 3 ? 0x40e0b8 : 0xffc84a, radii[i] * 3.4, 0.07);
    s.position.copy(clusters[i]); g.add(s); halos.push(s);
  }
  { const big = glowSprite(0x7fe0b0, 50, 0.06); big.position.set(0, 12.5, 0); g.add(big); halos.push(big); }
  // hanging lanterns (instanced) from branch points
  const hangs = [];
  const nL = opts.treeLanterns ?? 46;
  for (let i = 0; i < nL; i++) {
    const cp = clusters[i % clusters.length];
    const R0 = radii[i % clusters.length];
    const a = r() * TAU, rr = (0.3 + r() * 0.6) * R0;
    const top = new THREE.Vector3(cp.x + Math.cos(a) * rr, cp.y - R0 * 0.3 - 0.1, cp.z + Math.sin(a) * rr);
    const len = 0.8 + r() * 2.6;
    hangs.push({ top, len, ph: r() * TAU, f: 0.5 + r() * 0.3 });
  }
  const capGeo = new THREE.ConeGeometry(0.28, 0.24, 4); capGeo.rotateY(Math.PI / 4);
  const glassGeo = rbox(0.34, 0.44, 0.34, 0.04, 1);
  const capIM = new THREE.InstancedMesh(capGeo, mat('#2a2622', { metalness: 0.5, roughness: 0.5 }), nL);
  const glassM = new THREE.MeshBasicMaterial({ color: new THREE.Color(3.2, 1.9, 0.7) });
  const glassIM = new THREE.InstancedMesh(glassGeo, glassM, nL);
  const ropeGeo = new THREE.BufferGeometry(); ropeGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(nL * 6), 3));
  const ropes = new THREE.LineSegments(ropeGeo, new THREE.LineBasicMaterial({ color: 0x1a1410 }));
  ropes.frustumCulled = false;
  g.add(capIM, glassIM, ropes);
  const lanternGlow = makeGlowPoints(hangs.map((h) => [h.top.x, h.top.y - h.len, h.top.z]), { colors: [0xffb04a, 0xffc060], size: 2.4, intensity: 1.6, flicker: 1, seed: 8, core: 0.2 });
  g.add(lanternGlow.points);
  const sparkles = makeParticles({ kind: 'sparkle', positions: leafPts, colors: [0xffffff, 0xffe9a0, 0x9ffff0], size: 0.22, intensity: 3.5, seed: 4 });
  g.add(sparkles.points);
  g.traverse((o) => { if (o.isMesh && o !== leaves && !o.isInstancedMesh) { o.castShadow = true; o.receiveShadow = true; } });

  if (false) { // (replaced by soft snow pillows in buildSquare)
    const snowM = SM.snow({ repeat: [2, 1] });
    for (const P of paths) {
      const n = P.pts.length;
      const sp = P.pts.map((p, i) => { const u = i / (n - 1); const rr = lerp(P.r0, P.r1, Math.pow(u, 0.8)); return p.clone().add(new THREE.Vector3(0, rr * (P.root ? 0.5 : 0.72), 0)); });
      if (P.root) sp[n - 1].y = Math.max(sp[n - 1].y, 0.05);
      const tube = new THREE.Mesh(taperedTube(sp, P.r0 * (P.root ? 0.66 : 0.58), P.r1 * (P.root ? 0.6 : 0.5), 8, 16, 0.12, 77), snowM);
      tube.scale.set(1, 1, 1); tube.receiveShadow = true; g.add(tube);
    }
  }
  const gp = lanternGlow.points.geometry.attributes.position;
  return {
    group: g, clusters, leafUniform, halos, hangs, trunk, paths,
    update(t, { glow = 1, swing = 1 } = {}) {
      leafUniform.value = glow * (0.92 + 0.08 * Math.sin(t * 0.8));
      halos.forEach((h, i) => { h.material.opacity = 0.07 * glow * (0.85 + 0.15 * Math.sin(t * 0.6 + i)); });
      const rp = ropeGeo.attributes.position;
      hangs.forEach((h, i) => {
        const ax = pendulum(t, 0.06 * swing, h.f, h.ph), az = pendulum(t, 0.05 * swing, h.f * 0.8, h.ph + 2);
        const bx = h.top.x + Math.sin(az) * h.len, by = h.top.y - Math.cos(ax) * Math.cos(az) * h.len, bz = h.top.z + Math.sin(ax) * h.len;
        dummy.position.set(bx, by - 0.24, bz); dummy.rotation.set(ax, 0, -az); dummy.scale.setScalar(1); dummy.updateMatrix();
        glassIM.setMatrixAt(i, dummy.matrix);
        dummy.position.set(bx, by + 0.06, bz); dummy.updateMatrix(); capIM.setMatrixAt(i, dummy.matrix);
        rp.setXYZ(i * 2, h.top.x, h.top.y, h.top.z); rp.setXYZ(i * 2 + 1, bx, by + 0.15, bz);
        gp.setXYZ(i, bx, by - 0.24, bz);
      });
      rp.needsUpdate = true; gp.needsUpdate = true;
      glassIM.instanceMatrix.needsUpdate = true; capIM.instanceMatrix.needsUpdate = true;
      lanternGlow.update(t); sparkles.update(t);
      sparkles.opacity = glow;
    },
  };
}

function buildDais() {
  const g = new THREE.Group();
  const dt = SQUARE.daisTop;
  const st = stoneTex('dais', '#625d58', 4, [10, 1]);
  const side = mat('#ffffff', { map: st, roughness: 0.9 });
  const topTex = canvasTex('daisTop', 512, 512, (gg, w, h) => {
    gg.fillStyle = '#5d5854'; gg.fillRect(0, 0, w, h);
    const r = makeRng(3);
    // radial flagstones
    for (let ring = 0; ring < 5; ring++) {
      const r0 = ring * 52, r1 = r0 + 52, n = 8 + ring * 6;
      for (let i = 0; i < n; i++) {
        const a0 = (i / n) * TAU, a1 = ((i + 1) / n) * TAU;
        gg.fillStyle = shade('#77726c', 0.75 + r() * 0.3);
        gg.beginPath(); gg.arc(w / 2, h / 2, r1 - 2, a0 + 0.01, a1 - 0.01); gg.arc(w / 2, h / 2, Math.max(0, r0 + 2), a1 - 0.01, a0 + 0.01, true); gg.fill();
      }
    }
    // carved rune ring
    gg.strokeStyle = '#d8b25a'; gg.lineWidth = 6; gg.beginPath(); gg.arc(w / 2, h / 2, 236, 0, TAU); gg.stroke();
    gg.lineWidth = 3; gg.beginPath(); gg.arc(w / 2, h / 2, 222, 0, TAU); gg.stroke();
    gg.font = 'bold 18px serif'; gg.fillStyle = '#d8b25a';
    for (let i = 0; i < 36; i++) { gg.save(); gg.translate(w / 2, h / 2); gg.rotate((i / 36) * TAU); gg.fillText('ᚠᚢᚦᚨᚱᚲ'[i % 6], -6, -224); gg.restore(); }
  });
  const runeE = canvasTex('daisTopE', 512, 512, (gg, w, h) => {
    gg.fillStyle = '#000'; gg.fillRect(0, 0, w, h);
    gg.strokeStyle = '#ffcf6a'; gg.lineWidth = 6; gg.beginPath(); gg.arc(w / 2, h / 2, 236, 0, TAU); gg.stroke();
    gg.lineWidth = 3; gg.beginPath(); gg.arc(w / 2, h / 2, 222, 0, TAU); gg.stroke();
    gg.font = 'bold 18px serif'; gg.fillStyle = '#ffcf6a';
    for (let i = 0; i < 36; i++) { gg.save(); gg.translate(w / 2, h / 2); gg.rotate((i / 36) * TAU); gg.fillText('ᚠᚢᚦᚨᚱᚲ'[i % 6], -6, -224); gg.restore(); }
  });
  const topM = new THREE.MeshStandardMaterial({ map: topTex, emissiveMap: runeE, emissive: 0xffffff, emissiveIntensity: 0.9, roughness: 0.85 });
  const R = SQUARE.daisRadius;
  const lower = mesh(new THREE.CylinderGeometry(R + 1.3, R + 1.5, dt * 0.5, 48), side); lower.position.y = dt * 0.25; g.add(lower);
  const lowerTop = mesh(new THREE.CircleGeometry(R + 1.3, 48), mat('#5f5b58', { roughness: 0.9 })); lowerTop.rotation.x = -Math.PI / 2; lowerTop.position.y = dt * 0.5 + 0.001; g.add(lowerTop);
  const upper = mesh(new THREE.CylinderGeometry(R, R + 0.1, dt, 48, 1, true), side); upper.position.y = dt / 2; g.add(upper);
  const top = mesh(new THREE.CircleGeometry(R, 64), topM); top.rotation.x = -Math.PI / 2; top.position.y = dt + 0.002; g.add(top);
  // rim stones
  const rimM = mat('#7a746e', { roughness: 0.85 });
  for (let i = 0; i < 40; i++) {
    const a = (i / 40) * TAU;
    const b = mesh(rbox(0.9, 0.1, 0.42, 0.04), rimM);
    b.position.set(Math.cos(a) * (R - 0.2), dt + 0.03, Math.sin(a) * (R - 0.2)); b.rotation.y = -a + Math.PI / 2; g.add(b);
  }
  g.userData.runeMat = topM;
  return g;
}

function buildTemple(r) {
  const g = new THREE.Group();
  const wallTex = stoneTex('temple', '#8f8a86', 10, [3, 3]);
  const wm = mat('#ffffff', { map: wallTex, roughness: 0.9 });
  const W = 22, H = 17, D = 3;
  const wall = mesh(new THREE.BoxGeometry(W, H, D), wm); wall.position.y = H / 2; g.add(wall);
  // gable
  const sh = new THREE.Shape(); sh.moveTo(-W / 2, 0); sh.lineTo(W / 2, 0); sh.lineTo(0, 7); sh.closePath();
  const gab = mesh(new THREE.ExtrudeGeometry(sh, { depth: D, bevelEnabled: false }), wm); gab.position.set(0, H, -D / 2); g.add(gab);
  // towers
  for (const s of [-1, 1]) {
    const tw = mesh(new THREE.BoxGeometry(6, 26, 6), wm); tw.position.set(s * (W / 2 + 2), 13, 0.5); g.add(tw);
    const sp = mesh(new THREE.ConeGeometry(4.6, 10, 4), mat('#3d4656', { roughness: 0.7 })); sp.rotation.y = Math.PI / 4; sp.position.set(s * (W / 2 + 2), 31, 0.5); g.add(sp);
    // tower lancet
    const tl = stainedPanel('tl' + s, 1.4, 4.5, 3); tl.position.set(s * (W / 2 + 2), 16, 3.52); g.add(tl);
  }
  // stained glass: rose window + lancets
  const rose = new THREE.Mesh(new THREE.CircleGeometry(3.6, 48), new THREE.MeshBasicMaterial({ map: roseTex(), color: new THREE.Color(2.2, 2.2, 2.2) }));
  rose.position.set(0, 12.2, D / 2 + 0.02); g.add(rose);
  const roseFrame = mesh(new THREE.TorusGeometry(3.7, 0.3, 8, 48), mat('#6e6a66')); roseFrame.position.copy(rose.position); g.add(roseFrame);
  for (let i = 0; i < 4; i++) {
    const x = (i - 1.5) * 4.4;
    if (Math.abs(x) < 3) continue;
    const p = stainedPanel('lan' + i, 1.8, 6, i); p.position.set(x, 6.2, D / 2 + 0.02); g.add(p);
  }
  // door arch with warm interior
  const doorShape = new THREE.Shape(); doorShape.moveTo(-2.2, 0); doorShape.lineTo(-2.2, 4); doorShape.absarc(0, 4, 2.2, Math.PI, 0, true); doorShape.lineTo(2.2, 0); doorShape.closePath();
  const door = new THREE.Mesh(new THREE.ShapeGeometry(doorShape, 16), new THREE.MeshBasicMaterial({ color: new THREE.Color(2.2, 1.3, 0.55) }));
  door.position.set(0, 0, D / 2 + 0.03); g.add(door);
  const arch = mesh(new THREE.TorusGeometry(2.45, 0.35, 6, 24, Math.PI), mat('#6e6a66')); arch.position.set(0, 4, D / 2 + 0.1); g.add(arch);
  for (const s of [-1, 1]) { const col = mesh(rbox(0.7, 4, 0.7, 0.05), mat('#6e6a66')); col.position.set(s * 2.45, 2, D / 2 + 0.1); g.add(col); }
  // steps
  for (let i = 0; i < 4; i++) { const st = mesh(new THREE.BoxGeometry(10 - i * 0.8, 0.28, 1.2), mat('#8a8580', { roughness: 0.9 })); st.position.set(0, 0.14 + i * 0.28 - 0.28 * 4 + 0.28 * 4, D / 2 + 4.2 - i * 1.0); st.position.y = 0.14 + i * 0.28; g.add(st); }
  // braziers flanking
  const torches = [];
  for (const s of [-1, 1]) { const tch = makeTorch({ light: false, seed: s + 3 }); tch.group.scale.setScalar(1.6); tch.group.position.set(s * 4.5, 1.2, D / 2 + 1.2); g.add(tch.group); torches.push(tch); }
  g.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
  return { group: g, torches };
}
function roseTex() {
  return canvasTex('rose', 512, 512, (g, w, h) => {
    const cols = ['#e83a3a', '#f2c23a', '#2f7de0', '#36b05a', '#b84ae0', '#f07a2a'];
    g.fillStyle = '#111'; g.fillRect(0, 0, w, h);
    const cx = w / 2, cy = h / 2;
    for (let ring = 4; ring >= 0; ring--) {
      const n = 6 + ring * 6;
      for (let i = 0; i < n; i++) {
        g.fillStyle = cols[(i + ring) % cols.length];
        g.beginPath(); g.moveTo(cx, cy); g.arc(cx, cy, 50 + ring * 48, (i / n) * TAU, ((i + 1) / n) * TAU); g.closePath(); g.fill();
      }
      g.strokeStyle = '#151515'; g.lineWidth = 7; g.beginPath(); g.arc(cx, cy, 50 + ring * 48, 0, TAU); g.stroke();
    }
    g.strokeStyle = '#151515'; g.lineWidth = 6;
    for (let i = 0; i < 24; i++) { g.beginPath(); g.moveTo(cx, cy); g.lineTo(cx + Math.cos((i / 24) * TAU) * 250, cy + Math.sin((i / 24) * TAU) * 250); g.stroke(); }
    g.fillStyle = '#ffe08a'; g.beginPath(); g.arc(cx, cy, 40, 0, TAU); g.fill();
  });
}
function stainedPanel(key, w, h, seed) {
  const tex = canvasTex('stained:' + seed, 128, 384, (g, W, H) => {
    const cols = ['#e83a3a', '#f2c23a', '#2f7de0', '#36b05a', '#b84ae0', '#f07a2a', '#30c0d0'];
    const r = makeRng(seed + 50);
    g.fillStyle = '#121212'; g.fillRect(0, 0, W, H);
    const cs = 24;
    for (let y = 0; y < H; y += cs) for (let x = 0; x < W; x += cs) { g.fillStyle = cols[Math.floor(r() * cols.length)]; g.fillRect(x + 2, y + 2, cs - 4, cs - 4); }
    // arch top mask
    g.globalCompositeOperation = 'destination-in';
    g.beginPath(); g.moveTo(0, H); g.lineTo(0, W / 2); g.arc(W / 2, W / 2, W / 2, Math.PI, 0); g.lineTo(W, H); g.closePath(); g.fill();
  });
  const m = new THREE.MeshBasicMaterial({ map: tex, color: new THREE.Color(2.0, 2.0, 2.0), transparent: true, alphaTest: 0.5 });
  const p = new THREE.Mesh(new THREE.PlaneGeometry(w, h), m);
  return p;
}

function buildKeep(r) {
  const g = new THREE.Group(); // local: facade faces +Z; we rotate it to face the tree
  const wm = mat('#ffffff', { map: stoneTex('keep', '#7d7a82', 12, [4, 3]), roughness: 0.9 });
  const W = 28, H = 16, D = 6;
  const wall = mesh(new THREE.BoxGeometry(W, H, D), wm); wall.position.y = H / 2; g.add(wall);
  for (let i = 0; i < 12; i++) { const m = mesh(new THREE.BoxGeometry(1.3, 1.2, D + 0.2), wm); m.position.set(-W / 2 + 1 + i * (W - 2) / 11, H + 0.6, 0); g.add(m); }
  for (const s of [-1, 1]) {
    const tw = mesh(new THREE.CylinderGeometry(3.6, 4, 24, 12), wm); tw.position.set(s * (W / 2 + 1), 12, 1); g.add(tw);
    const roof = mesh(new THREE.ConeGeometry(4.4, 8, 12), mat('#2f3e60', { roughness: 0.7 })); roof.position.set(s * (W / 2 + 1), 28, 1); g.add(roof);
    for (let k = 0; k < 3; k++) { const w = new THREE.Mesh(new THREE.PlaneGeometry(0.7, 1.4), new THREE.MeshBasicMaterial({ color: new THREE.Color(2.4, 1.4, 0.5) })); w.position.set(s * (W / 2 + 1), 8 + k * 5, 1 + 4.02); g.add(w); }
  }
  // balcony
  const by = SQUARE.balconyY;
  const slab = mesh(rbox(7, 0.5, 3, 0.08), mat('#8d8a90')); slab.position.set(0, by - 0.25, D / 2 + 1.5); g.add(slab);
  for (let i = 0; i < 5; i++) { const c = mesh(new THREE.ConeGeometry(0.5, 1.2, 4), mat('#8d8a90')); c.rotation.x = Math.PI; c.position.set(-3 + i * 1.5, by - 1.0, D / 2 + 1.5); g.add(c); }
  const railM = mat('#b0a8a0', { roughness: 0.8 });
  const rail = mesh(rbox(7, 0.18, 0.3, 0.05), railM); rail.position.set(0, by + 1.05, D / 2 + 2.85); g.add(rail);
  for (let i = 0; i < 13; i++) { const p = mesh(rbox(0.16, 1.0, 0.16, 0.04), railM); p.position.set(-3.3 + i * 0.55, by + 0.5, D / 2 + 2.85); g.add(p); }
  for (const s of [-1, 1]) { const sr = mesh(rbox(0.3, 0.18, 2.9, 0.05), railM); sr.position.set(s * 3.4, by + 1.05, D / 2 + 1.45); g.add(sr); }
  // door behind balcony (warm)
  const ds = new THREE.Shape(); ds.moveTo(-1.3, 0); ds.lineTo(-1.3, 2.4); ds.absarc(0, 2.4, 1.3, Math.PI, 0, true); ds.lineTo(1.3, 0); ds.closePath();
  // hall interior: dim warm gradient, darker toward the top, with a tapestry and open door leaves
  const hallTex = canvasTex('keepHall', 128, 256, (gg, w, h) => {
    const gr = gg.createLinearGradient(0, 0, 0, h); gr.addColorStop(0, '#08050a'); gr.addColorStop(0.45, '#3a1e0e'); gr.addColorStop(0.85, '#8a5224'); gr.addColorStop(1, '#a8682c');
    gg.fillStyle = gr; gg.fillRect(0, 0, w, h);
    gg.fillStyle = 'rgba(70,10,18,0.85)'; gg.fillRect(w * 0.32, h * 0.22, w * 0.36, h * 0.5);         // tapestry
    gg.fillStyle = 'rgba(150,110,40,0.5)'; gg.beginPath(); gg.arc(w / 2, h * 0.42, 11, 0, TAU); gg.fill();
    gg.fillStyle = 'rgba(70,10,18,0.85)'; gg.beginPath(); gg.moveTo(w * 0.32, h * 0.72); gg.lineTo(w / 2, h * 0.78); gg.lineTo(w * 0.68, h * 0.72); gg.fill();
    gg.fillStyle = 'rgba(0,0,0,0.5)'; gg.fillRect(0, h * 0.93, w, h * 0.07);
  });
  const door = new THREE.Mesh(new THREE.ShapeGeometry(ds, 12), new THREE.MeshBasicMaterial({ map: hallTex, color: new THREE.Color(0.8, 0.75, 0.7) }));
  { const uv = door.geometry.attributes.uv, pp = door.geometry.attributes.position; for (let i = 0; i < uv.count; i++) uv.setXY(i, (pp.getX(i) + 1.3) / 2.6, pp.getY(i) / 3.7); }
  door.position.set(0, by, D / 2 + 0.02); g.add(door);
  // reveal: deep jambs + moulded arch so the doorway reads recessed
  const jm = SM.stone({ color: '#7d7884', repeat: [1, 2] });
  for (const sx of [-1, 1]) { const j = new THREE.Mesh(new THREE.BoxGeometry(0.4, 2.4, 0.55), jm); j.position.set(sx * 1.5, by + 1.2, D / 2 + 0.27); j.castShadow = true; g.add(j); }
  for (let k = 0; k < 3; k++) { const ar = new THREE.Mesh(new THREE.TorusGeometry(1.5 + k * 0.14, 0.13, 6, 20, Math.PI), jm); ar.position.set(0, by + 2.4, D / 2 + 0.5 - k * 0.12); g.add(ar); }
  // open door leaves (planks + iron hinges) folded against the reveal
  const leafM = SM.planks({ color: '#5a3a24', repeat: [2, 1] });
  for (const sx of [-1, 1]) {
    const lf = new THREE.Mesh(new THREE.BoxGeometry(0.07, 2.35, 1.0), leafM); lf.position.set(sx * 1.24, by + 1.18, D / 2 + 0.55); lf.rotation.y = sx * 0.12; g.add(lf);
    for (const hy of [0.5, 1.9]) { const hg = new THREE.Mesh(new THREE.BoxGeometry(0.09, 0.07, 0.75), SM.iron({})); hg.position.set(sx * 1.2, by + hy, D / 2 + 0.5); hg.rotation.y = sx * 0.12; g.add(hg); }
  }
  // banners
  const banners = [];
  for (const s of [-1, 1]) { const b = makeBanner({ color: '#8e1b2a', emblem: '#e0b44c', w: 2.2, h: 6, seed: s }); b.group.position.set(s * 6, by + 5, D / 2 + 0.15); g.add(b.group); banners.push(b); }
  for (const s of [-1, 1]) { const b = makeBanner({ color: '#1b3a8e', emblem: '#e0b44c', w: 2, h: 5, seed: s + 4 }); b.group.position.set(s * 11, by + 4, D / 2 + 0.15); g.add(b.group); banners.push(b); }
  // torches beside the door
  const torches = [];
  for (const s of [-1, 1]) { const tch = makeTorch({ light: false, seed: s + 9 }); tch.group.position.set(s * 2.2, by + 1.6, D / 2 + 0.3); g.add(tch.group); torches.push(tch); }
  // gate below
  const gs = new THREE.Shape(); gs.moveTo(-2.5, 0); gs.lineTo(-2.5, 3); gs.absarc(0, 3, 2.5, Math.PI, 0, true); gs.lineTo(2.5, 0); gs.closePath();
  const gate = new THREE.Mesh(new THREE.ShapeGeometry(gs, 12), mat('#2a1d14')); gate.position.set(0, 0, D / 2 + 0.03); g.add(gate);
  g.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
  return { group: g, banners, torches, balconyLocal: new THREE.Vector3(0, by, D / 2 + 1.6) };
}

function buildMountains(r) {
  const g = new THREE.Group();
  const rockM = new THREE.MeshStandardMaterial({ color: '#2c3550', roughness: 1, flatShading: true });
  const snowM = new THREE.MeshStandardMaterial({ color: '#c8d4ee', roughness: 0.9, flatShading: true, emissive: '#1a2240', emissiveIntensity: 0.4 });
  for (let i = 0; i < 26; i++) {
    const a = (i / 26) * TAU + r() * 0.2;
    const d = 210 + r() * 120, h = 55 + r() * 95, rad = 50 + r() * 50;
    const geo = new THREE.ConeGeometry(rad, h, 6 + Math.floor(r() * 3), 3);
    const p = geo.attributes.position, v = new THREE.Vector3();
    for (let k = 0; k < p.count; k++) { v.fromBufferAttribute(p, k); if (v.y < h / 2 - 1) { v.x *= 1 + (r() - 0.5) * 0.3; v.z *= 1 + (r() - 0.5) * 0.3; v.y += (r() - 0.5) * h * 0.08; } p.setXYZ(k, v.x, v.y, v.z); }
    geo.computeVertexNormals();
    const m = new THREE.Mesh(geo, rockM); m.position.set(Math.cos(a) * d, h / 2 - 8, Math.sin(a) * d); m.rotation.y = r() * TAU; g.add(m);
    const cap = new THREE.Mesh(new THREE.ConeGeometry(rad * 0.3, h * 0.3, 6), snowM); cap.position.set(m.position.x, h - 8 - h * 0.15 + 0.5, m.position.z); cap.rotation.y = m.rotation.y; g.add(cap);
  }
  return g;
}

function buildSky() {
  const g = new THREE.Group();
  const skyM = new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false, fog: false,
    uniforms: { uMoon: { value: SQUARE.moonDir } },
    vertexShader: 'varying vec3 vD; void main(){ vD = normalize(position); gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.0); gl_Position.z = gl_Position.w; }',
    fragmentShader: `uniform vec3 uMoon; varying vec3 vD;
      void main(){ float y = vD.y; vec3 top = vec3(0.012,0.02,0.07); vec3 mid = vec3(0.05,0.06,0.17); vec3 hor = vec3(0.16,0.13,0.26);
        vec3 c = mix(hor, mid, smoothstep(0.0,0.25,y)); c = mix(c, top, smoothstep(0.25,0.9,y));
        float m = max(0.0, dot(normalize(vD), uMoon)); c += vec3(0.18,0.22,0.35)*pow(m,24.0) + vec3(0.05,0.07,0.12)*pow(m,4.0);
        if (y < 0.0) c = hor*0.6;
        gl_FragColor = vec4(c,1.0); }`,
  });
  const sky = new THREE.Mesh(new THREE.SphereGeometry(900, 32, 16), skyM); sky.renderOrder = -10; g.add(sky);
  // stars
  const r = makeRng(99), pos = [];
  for (let i = 0; i < 1600; i++) { const th = r() * TAU, y = 0.08 + Math.pow(r(), 0.7) * 0.92; const rr = Math.sqrt(1 - y * y); pos.push([Math.cos(th) * rr * 800, y * 800, Math.sin(th) * rr * 800]); }
  const stars = makeParticles({ kind: 'sparkle', positions: pos, colors: [0xffffff, 0xcfe0ff, 0xfff0d0], size: 2.2, sizeVar: 0.6, intensity: 1.6, core: 0.8, seed: 7 });
  stars.material.fog = false;
  // sparkle kind blinks too hard for stars; use static with flicker
  const stars2 = makeGlowPoints(pos, { colors: [0xffffff, 0xcfe0ff, 0xfff0d0], size: 2.4, intensity: 1.3, flicker: 2, seed: 7, core: 0.9 });
  g.add(stars2.points);
  // moon
  const moonTex = canvasTex('moon', 256, 256, (gg, w, h) => {
    const gr = gg.createRadialGradient(w * 0.45, h * 0.42, 10, w / 2, h / 2, w / 2);
    gr.addColorStop(0, '#fffdf0'); gr.addColorStop(0.85, '#e8e4d4'); gr.addColorStop(1, '#d8d2c0');
    gg.fillStyle = gr; gg.beginPath(); gg.arc(w / 2, h / 2, w / 2 - 2, 0, TAU); gg.fill();
    const rr = makeRng(5); for (let i = 0; i < 14; i++) { gg.fillStyle = `rgba(150,150,140,${0.15 + rr() * 0.2})`; gg.beginPath(); gg.arc(40 + rr() * 176, 40 + rr() * 176, 6 + rr() * 22, 0, TAU); gg.fill(); }
  });
  const moon = new THREE.Sprite(new THREE.SpriteMaterial({ map: moonTex, color: new THREE.Color(1.8, 1.8, 1.7), fog: false, depthWrite: false }));
  moon.position.copy(SQUARE.moonDir).multiplyScalar(700); moon.scale.setScalar(55); g.add(moon);
  const mg = glowSprite(0x9fb4ff, 260, 0.35); mg.material.fog = false; mg.position.copy(moon.position); g.add(mg);
  return { group: g, stars: stars2, sky };
}

// ------------------------------------------------------------------ main builder
/**
 * buildSquare(ctx, opts) -> handles.
 * opts: { scene (required: THREE.Scene to populate), houses=true, mountains=true, temple=true, keep=true,
 *   bunting=true, lamps=true, fireflies=true, treeLanterns=46, leavesPerCluster=44, shadowRadius=34,
 *   shadowCenter=[0,0,0], moonIntensity=1.1, exposureHint }
 */
export function buildSquare(ctx, opts = {}) {
  const o = { houses: true, mountains: true, temple: true, keep: true, bunting: true, lamps: true, fireflies: true, shadowRadius: 34, shadowCenter: [0, 0, 0], moonIntensity: 1.1, ...opts };
  const scene = o.scene;
  const r = makeRng(hash('square'));
  const root = new THREE.Group(); root.name = 'square';
  scene.add(root);
  scene.fog = new THREE.FogExp2(0x1e1a3c, 0.0065);
  scene.background = new THREE.Color(0x070a1a);

  // sky
  const sky = buildSky(); root.add(sky.group);
  // ground
  const groundM = new THREE.MeshStandardMaterial({ map: cobbleTex(46), normalMap: cobbleNorm(46), normalScale: new THREE.Vector2(0.8, 0.8), roughness: 0.78, color: 0x8c8682 });
  const ground = new THREE.Mesh(new THREE.CircleGeometry(70, 64), groundM); ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true; root.add(ground);
  // outer dark ground beyond houses
  const outer = new THREE.Mesh(new THREE.RingGeometry(69, 400, 32), new THREE.MeshStandardMaterial({ color: 0x1c2030, roughness: 1 })); outer.rotation.x = -Math.PI / 2; outer.position.y = -0.02; root.add(outer);
  // dais + tree
  const dais = buildDais(); root.add(dais);
  const tree = buildTree(r, o); root.add(tree.group);

  // temple (north)
  let temple = null;
  if (o.temple) { temple = buildTemple(r); temple.group.position.set(0, 0, SQUARE.templeZ); root.add(temple.group); }
  // keep (east), facing -X (toward the tree)
  let keep = null;
  if (o.keep) { keep = buildKeep(r); keep.group.position.set(SQUARE.keepX, 0, 0); keep.group.rotation.y = -Math.PI / 2; root.add(keep.group); }

  // ---------------- detailed set (modelled houses, cobbles, market, snow, fairy lights) — see x_square_set.js
  const detail = o.detail !== false, snowOn = o.snow !== false, market = o.market !== false && detail;
  const kit = SET.makeSquareKit();
  const fairy = o.fairyLights !== false ? new SET.FairyLights(11) : null;
  const obstacles = [];  // {x,z,r} keep-out circles for crowds (stalls, well, benches)
  const lampPos = [];
  for (let i = 0; i < 12; i++) { const a = (i / 12) * TAU + 0.26; const x = Math.sin(a) * 22, z = Math.cos(a) * 22; if (z < -20) continue; lampPos.push({ x, z, a }); }
  const STALLS = [{ a: -0.75 }, { a: 0.9 }, { a: -1.62 }, { a: -2.35 }].map((st, i) => ({ ...st, x: Math.sin(st.a) * 27.6, z: Math.cos(st.a) * 27.6, yaw: st.a + Math.PI, seed: i + 1 }));
  const WELL = { x: Math.sin(1.32) * 17.5, z: Math.cos(1.32) * 17.5 };
  const bare = [...lampPos.map((l) => ({ x: l.x, z: l.z, r: 3.2 })), ...STALLS.map((st) => ({ x: Math.sin(st.a) * 25, z: Math.cos(st.a) * 25, r: 3.4 })), { x: WELL.x, z: WELL.z, r: 2.6 }];
  const cov = SET.makeCoverage(snowOn ? bare : []);
  const covFn = snowOn ? cov : () => 0;
  if (market) { STALLS.forEach((st) => obstacles.push({ x: st.x, z: st.z, r: 2.6 }, { x: Math.sin(st.a) * 25.6, z: Math.cos(st.a) * 25.6, r: 1.4 })); obstacles.push({ x: WELL.x, z: WELL.z, r: 2.2 }); }
  let cobbles = null, groundSnow = null;
  if (detail && o.cobbles !== false) cobbles = SET.buildCobbles(root, { rIn: 7.7, rOut: 26, cov: covFn, exclude: market ? [{ x: WELL.x, z: WELL.z, r: 1.45 }] : [] });
  if (snowOn) {
    const trails = [[[-24, 8], [-15, 9], [-9, 12]], [[20, -6], [14, -3], [10.5, 2]], [[-6, -24], [-4, -16], [-3, -11]], [[6, 26], [3, 20], [1.5, 14]]];
    groundSnow = SET.buildGroundSnow(root, cov, { footprints: trails });
  }

  // houses ring (skip temple & keep sectors)
  const houses = [];
  const chimneys = [];
  const frontHouses = [];
  if (o.houses) {
    let v = 0;
    for (let a = 0; a < TAU; a += 0.0) {
      const x = Math.sin(a), z = Math.cos(a);
      const nearTemple = z < -0.82, nearKeep = x > 0.78;
      if (!nearTemple && !nearKeep) {
        const rad = 35 + r() * 3;
        let h;
        if (detail) { h = SET.buildHouseDetailed(v++, r, kit, fairy, { x: x * rad, z: z * rad, yaw: a + Math.PI }); frontHouses.push(h); }
        else { h = buildHouse(v++, r); h.position.set(x * rad, 0, z * rad); h.rotation.y = a + Math.PI; }
        root.add(h); houses.push(h);
        if (h.userData.chimneyTop) chimneys.push(h.userData.chimneyTop);
        a += (h.userData.w + 0.6) / rad;
      } else a += 0.12;
    }
    // second row behind (taller silhouettes)
    for (let i = 0; i < 26; i++) {
      const a = (i / 26) * TAU + 0.05;
      const x = Math.sin(a), z = Math.cos(a);
      if (z < -0.75 || x > 0.7) continue;
      let h;
      if (detail) h = SET.buildHouseDetailed(100 + i, r, kit, null, { x: x * 47, z: z * 47, yaw: a + Math.PI }, { lod: 1 });
      else { h = buildHouse(100 + i, r); h.scale.setScalar(1.1); h.position.set(x * 47, 0, z * 47); h.rotation.y = a + Math.PI; }
      root.add(h);
      if (h.userData.chimneyTop) chimneys.push(h.userData.chimneyTop);
    }
  }
  // mountains
  if (o.mountains) root.add(buildMountains(r));

  // street lamps ring
  const lamps = [];
  const hazes = [];
  if (o.lamps) {
    for (const lp of lampPos) {
      const L = makeStreetLamp({ light: false }); L.group.position.set(lp.x, 0, lp.z); L.group.rotation.y = lp.a + Math.PI / 2; root.add(L.group); lamps.push(L);
      L.group.updateMatrixWorld(true);
      const head = new THREE.Vector3(0.5, 3.12, 0).applyMatrix4(L.group.matrixWorld);
      if (snowOn) { kit.add('snow', null, [head.x, head.y + 0.08, head.z], [0, lp.a, 0], [0.42, 0.14, 0.42]); kit.add('snow', null, [lp.x, 3.27, lp.z], [0, 0, 0], [0.2, 0.08, 0.2]); kit.bar('snow', null, [lp.x, 3.2, lp.z], [head.x, 3.2, head.z], 0.1, 0.07); }
      if (detail) { const hz = makeGodRay({ from: [head.x, head.y - 0.2, head.z], to: [head.x, 0, head.z], r0: 0.18, r1: 2.0, color: 0xffc888, intensity: 0.16, seed: lp.a }); root.add(hz.mesh); hazes.push(hz); }
    }
  }
  // bunting: spokes from tree branches to houses + ring between lamps
  let bunting = null;
  const spokes = [];
  if (o.bunting) {
    const lines = [];
    for (let i = 0; i < 14; i++) {
      const a = (i / 14) * TAU + 0.11;
      const x = Math.sin(a), z = Math.cos(a);
      if (z < -0.8 || x > 0.8) continue;
      lines.push([[x * 9, 10.5, z * 9], [x * 33.5, 8.5, z * 33.5]]); spokes.push(lines[lines.length - 1]);
    }
    for (let i = 0; i < lamps.length - 1; i++) {
      const A = lamps[i].group.position, B = lamps[i + 1].group.position;
      if (A.distanceTo(B) < 14) lines.push([[A.x, 3.3, A.z], [B.x, 3.3, B.z]]);
    }
    bunting = makeBunting(lines, { sag: 0.9, spacing: 0.62, flagSize: 0.5 });
    root.add(bunting.group);
  }

  // ---------------- market stalls, props
  const stalls = [];
  if (market) {
    for (const st of STALLS) { const S = SET.buildStall(kit, fairy, st, st.seed); root.add(S.group); stalls.push(S); }
    const rr = makeRng(hash('dress'));
    STALLS.forEach((st, i) => {
      const side = (k, dist) => { const a = st.a + k * 0.085; return [Math.sin(a) * dist, Math.cos(a) * dist]; };
      let [x, z] = side(1, 27.6); SET.barrel(kit, x, z, rr() * 3); [x, z] = side(1.35, 27.2); SET.barrel(kit, x, z, rr() * 3, 0.85);
      [x, z] = side(-1, 27.5); SET.crate(kit, x, z, rr()); SET.crate(kit, x, z, rr() + 0.4, 0.45, 0.6);
      [x, z] = side(-1.3, 27.0); SET.sack(kit, x, z, rr() * 3);
      obstacles.push({ x: Math.sin(st.a + 0.1) * 27.4, z: Math.cos(st.a + 0.1) * 27.4, r: 1.2 }, { x: Math.sin(st.a - 0.1) * 27.4, z: Math.cos(st.a - 0.1) * 27.4, r: 1.2 });
    });
    // benches facing the tree
    for (const a of [-1.15, 1.25, -2.0, 2.3]) { const x = Math.sin(a) * 24.2, z = Math.cos(a) * 24.2; SET.bench(kit, x, z, a); obstacles.push({ x, z, r: 1.2 }); }
    // low fence with fairy lights beside the east stall
    const fa = 0.9 + 0.16, fb = 0.9 + 0.34;
    SET.fence(kit, fairy, [Math.sin(fa) * 25.2, 0, Math.cos(fa) * 25.2], [Math.sin(fb) * 25.2, 0, Math.cos(fb) * 25.2], { posts: 5 });
    obstacles.push({ x: Math.sin(0.9 + 0.25) * 25.2, z: Math.cos(0.9 + 0.25) * 25.2, r: 2.6 });
    SET.well(root, kit, WELL.x, WELL.z);
  }

  // ---------------- fairy lights
  let fairyH = null;
  if (fairy) {
    for (let i = 0; i < frontHouses.length - 1; i++) {
      const A = frontHouses[i].userData.corners[1], B = frontHouses[i + 1].userData.corners[0];
      if (A.distanceTo(B) < 9) fairy.catenary(A.toArray(), B.toArray(), 0.5, 0.32);
    }
    // lamp posts -> nearest house front (zig-zag canopy of lights)
    for (const lp of lampPos) {
      let best = null, bd = 1e9;
      for (const h of frontHouses) { const d = h.userData.frontMid.distanceTo(new THREE.Vector3(lp.x, 0, lp.z)); if (d < bd) { bd = d; best = h; } }
      if (best && bd < 16) fairy.catenary([lp.x, 3.25, lp.z], best.userData.frontMid.toArray(), 0.9, 0.34);
    }
    for (const sp of spokes) fairy.catenary(sp[0], sp[1], 0.9 * Math.hypot(sp[1][0] - sp[0][0], sp[1][2] - sp[0][2]) / 10 * 0.9, 0.42);
    // dais rim rings
    const R = SQUARE.daisRadius, dt = SQUARE.daisTop;
    const ring = (rad, y, n) => { const pts = []; for (let i = 0; i <= n; i++) { const a = (i / n) * TAU; pts.push([Math.cos(a) * rad, y + 0.04 * Math.sin(i * 1.7), Math.sin(a) * rad]); } return pts; };
    fairy.line(ring(R + 0.03, dt - 0.02, 160), 0.24);
    fairy.line(ring(R + 1.33, dt * 0.5 - 0.02, 190), 0.26);
    // spiral up the lower trunk (raycast onto the bark so bulbs sit on it)
    const rc = new THREE.Raycaster(); const sp = [];
    tree.trunk.updateMatrixWorld(true);
    for (let i = 0; i <= 220; i++) {
      const u = i / 220, y = 1.2 + u * 6.2, ang = u * TAU * 3.2 + 0.4;
      const dir = new THREE.Vector3(-Math.cos(ang), 0, -Math.sin(ang));
      rc.set(new THREE.Vector3(Math.cos(ang) * 8, y, Math.sin(ang) * 8), dir);
      const hit = rc.intersectObject(tree.trunk, false)[0];
      if (hit) sp.push(hit.point.clone().addScaledVector(dir, -0.06).toArray());
    }
    fairy.line(sp, 0.22);
    fairyH = fairy.build(root, { bulbSize: 0.045, glowSize: 0.2 });
  }

  // ---------------- temple & keep dressing (buttresses, corbels, snow ledges)
  if (detail) {
    const TZ = SQUARE.templeZ;
    if (temple) {
      for (const x of [-6.6, 6.6]) for (let k = 0; k < 3; k++) kit.add('stoneBlock', null, [x, 2.2 + k * 3.4, TZ + 1.5 + 0.8 - k * 0.25], [0, 0, 0], [1.1 - k * 0.15, 3.4, 1.6 - k * 0.5], '#8a8492');
      for (const x of [-6.6, 6.6]) for (let k = 0; k < 3; k++) kit.add('snow', null, [x, 3.95 + k * 3.4, TZ + 1.5 + 0.8 - k * 0.25], [0, 0, 0], [1.1 - k * 0.15, 0.2, 1.6 - k * 0.5]);
      kit.add('snow', null, [0, 17.1, TZ], [0, 0, 0], [22.2, 0.28, 3.2]);
      for (let i = 0; i < 4; i++) kit.add('snow', null, [0, 0.3 + i * 0.28, TZ + 1.5 + 4.2 - i * 1.0], [0, 0, 0], [10 - i * 0.8 - 0.3, 0.06, 0.35]);
      for (const x of [-11 - 2, 11 + 2]) kit.add('snow', null, [x, 26.1, TZ + 0.5], [0, 0, 0], [6.2, 0.3, 6.2]);
      // moulded arch rings around the door
      for (let k = 1; k <= 3; k++) { const t = new THREE.Mesh(new THREE.TorusGeometry(2.45 + k * 0.32, 0.13, 6, 24, Math.PI), SM.stone({ color: '#9a94a0' })); t.position.set(0, 4, TZ + 1.5 + 0.12 + k * 0.02); root.add(t); }
    }
    if (keep) {
      keep.group.updateMatrixWorld(true); const K = keep.group.matrixWorld;
      for (let i = 0; i < 12; i++) { const x = -14 + 1 + i * (28 - 2) / 11; kit.add('stoneBlock', K, [x, 16 - 0.25, 3.1], [0, 0, 0], [0.5, 0.5, 0.4], '#857f8c'); kit.add('snow', K, [x, 17.25, 0], [0, 0, 0], [1.3, 0.18, 6.1]); }
      for (let i = 0; i < 5; i++) kit.add('stoneBlock', K, [-3 + i * 1.5, SQUARE.balconyY - 0.75, 3 + 0.4], [0.5, 0, 0], [0.4, 0.8, 0.5], '#8a8490');
      kit.add('snow', K, [0, SQUARE.balconyY + 1.17, 3 + 2.85], [0, 0, 0], [7.1, 0.12, 0.34]);
      for (const sx of [-1, 1]) kit.add('snow', K, [sx * 15, 24.2, 1], [0, 0, 0], [7.5, 0.3, 7.5]);
    }
  }
  if (snowOn) SET.snowPillows(kit, tree.paths, { parent: root });
  if (snowOn) for (let i = 0; i < 40; i++) { const a = (i / 40) * TAU, R = SQUARE.daisRadius - 0.2; kit.add('snow', null, [Math.cos(a) * R, SQUARE.daisTop + 0.1, Math.sin(a) * R], [0, -a + Math.PI / 2, 0], [0.86, 0.09, 0.36]); }
  const kitMeshes = kit.build(root);
  if (detail) applyEnvSafe(scene, { intensity: o.envIntensity ?? 0.3, renderer: ctx.renderer });

  // fireflies & ambient magic
  const fx = [];
  if (o.fireflies) {
    const ff = makeParticles({ kind: 'firefly', count: 160, seed: 5, center: [0, 6, 0], box: [36, 12, 36], colors: [0xfff0a0, 0xc8ff9a, 0xffd070], size: 0.13, amp: 1.2, intensity: 2.4 });
    const ff2 = makeParticles({ kind: 'firefly', count: 90, seed: 6, center: [0, 13, 0], box: [26, 10, 26], colors: [0x9ffff0, 0xfff0a0], size: 0.16, amp: 1.6, intensity: 2.4 });
    const motes = makeParticles({ kind: 'rise', count: 120, seed: 8, center: [0, 0.6, 0], box: [16, 14, 16], colors: [0x9ffff0, 0xffe6a0], size: 0.09, speed: 0.6, amp: 0.4, intensity: 3 });
    fx.push(ff, ff2, motes); root.add(ff.points, ff2.points, motes.points);
  }
  // ---------------- weather: falling snow, chimney smoke, low mist (all stateless)
  const weather = {};
  if (snowOn && o.snowfall !== false) {
    weather.snowNear = makeParticles({ kind: 'snow', count: 5000, seed: 31, center: [0, 11, 6], box: [64, 22, 64], colors: [0xffffff, 0xdfe8ff], size: 0.045, sizeVar: 0.5, speed: 1.1, amp: 1.2, intensity: 1.15, core: 0.75 });
    weather.snowFar = makeParticles({ kind: 'snow', count: 2500, seed: 32, center: [0, 22, 0], box: [150, 44, 150], colors: [0xdfe8ff], size: 0.12, speed: 1.4, amp: 2, intensity: 0.6, core: 0.5 });
    root.add(weather.snowNear.points, weather.snowFar.points); fx.push(weather.snowNear, weather.snowFar);
  }
  if (detail && chimneys.length) {
    const pos = []; chimneys.forEach((c) => { for (let k = 0; k < 14; k++) pos.push([c.x, c.y, c.z]); });
    weather.smoke = makeParticles({ kind: 'rise', positions: pos, colors: [0x8a90a8, 0x6a7088], size: 1.1, sizeVar: 0.4, speed: 0.7, amp: 0.8, intensity: 0.16, core: 0, box: [1, 6, 1] });
    root.add(weather.smoke.points); fx.push(weather.smoke);
  }
  if (detail) {
    const mist = new THREE.Group();
    const rm = makeRng(hash('mist'));
    for (let i = 0; i < 26; i++) { const a = rm() * TAU, rad = 30 + rm() * 22; const sp = glowSprite(0x6a78b8, 14 + rm() * 10, 0.05); sp.position.set(Math.sin(a) * rad, 1.2 + rm(), Math.cos(a) * rad); mist.add(sp); }
    root.add(mist); weather.mist = mist;
  }

  // ---------------- lights
  const hemi = new THREE.HemisphereLight(0x5c5ab0, 0x4a3022, 0.65); root.add(hemi);
  const moon = new THREE.DirectionalLight(0xa8b8ff, o.moonIntensity);
  moon.castShadow = true;
  moon.shadow.mapSize.set(2048, 2048);
  moon.shadow.bias = -0.0006; moon.shadow.normalBias = 0.04;
  moon.shadow.radius = 3;
  root.add(moon, moon.target);
  const setShadowFocus = (center = [0, 0, 0], radius = 34) => {
    const c = new THREE.Vector3(...center);
    moon.target.position.copy(c);
    moon.position.copy(c).addScaledVector(SQUARE.moonDir, 80);
    const cam = moon.shadow.camera;
    cam.left = -radius; cam.right = radius; cam.top = radius; cam.bottom = -radius; cam.near = 1; cam.far = 200;
    cam.updateProjectionMatrix();
    moon.target.updateMatrixWorld();
  };
  setShadowFocus(o.shadowCenter, o.shadowRadius);
  // NB: physical units (candela, decay 2). Shots may override intensities after sq.update(t).
  // Tree light is mostly warm gold (treeGold, high under the canopy) with a weaker teal accent (treeTeal).
  const L = { teal: 220, gold: 300, warm: 300, temple: 200 };
  const treeTeal = new THREE.PointLight(0x5fe8cf, L.teal, 60, 2); treeTeal.position.set(0, 17, -4); root.add(treeTeal);
  const treeGold = new THREE.PointLight(0xffc27a, L.gold, 70, 2); treeGold.position.set(0, 12, 7); root.add(treeGold);
  const warmL = new THREE.PointLight(0xffa050, L.warm, 36, 2); warmL.position.set(-15, 5, 15); root.add(warmL);
  const warmR = new THREE.PointLight(0xffa050, L.warm, 36, 2); warmR.position.set(17, 5, 13); root.add(warmR);
  // soft warm fill from the south (camera side in most shots) so crowd costumes and backs read; no shadows
  const fill = new THREE.DirectionalLight(0xffc89a, 0.42); fill.position.set(4, 9, 30); root.add(fill);
  const templeL = new THREE.PointLight(0xd070ff, L.temple, 26, 2); templeL.position.set(0, 9, SQUARE.templeZ + 8); root.add(templeL);

  // anchors
  const balcony = keep ? (() => { keep.group.updateMatrixWorld(true); return { position: keep.balconyLocal.clone().applyMatrix4(keep.group.matrixWorld), yaw: -Math.PI / 2 }; })() : null;
  const templeAnchor = { door: new THREE.Vector3(0, 0, SQUARE.templeZ + 1.6), steps: new THREE.Vector3(0, 1.1, SQUARE.templeZ + 3.4), rose: new THREE.Vector3(0, 12.2, SQUARE.templeZ + 1.5) };

  let treeGlow = 1, swing = 1;
  const api = {
    root, scene, tree, dais, temple, keep, houses, lamps, bunting, fx, sky,
    kit: kitMeshes, stalls, obstacles, cobbles, groundSnow, fairy: fairyH, weather, coverage: cov, hazes,
    lights: { hemi, moon, treeTeal, treeGold, warmL, warmR, templeL, fill },
    daisTop: SQUARE.daisTop, daisRadius: SQUARE.daisRadius, trunkRadius: SQUARE.trunkRadius,
    balcony, temple: templeAnchor, templeGroup: temple?.group,
    setShadowFocus,
    /** 0..1 (or >1) glow of the Great Tree leaves, halos and tree lights. */
    setTreeGlow(v) { treeGlow = v; },
    /** lantern swing amount (1 = gentle breeze; 4+ = trembling ground) */
    setLanternSwing(v) { swing = v; },
    /** Positions for a row of N standing spots on the dais, arc around the trunk. a0/a1 radians, 0 = +Z (front). */
    daisSpots(n, { radius = 4.9, a0 = -0.75, a1 = 0.75 } = {}) {
      const out = [];
      for (let i = 0; i < n; i++) {
        const a = n === 1 ? (a0 + a1) / 2 : lerp(a0, a1, i / (n - 1));
        out.push({ x: Math.sin(a) * radius, y: SQUARE.daisTop, z: Math.cos(a) * radius, yaw: a, a });
      }
      return out;
    },
    /**
     * Populate a crowd in arcs around the dais. Returns crowd handle:
     *  { members:[{ch, seed, x, z, yaw}], group, update(t, {mode:'idle'|'cheer'|'laugh'|'point'|'watch'|'gasp', amount, look:[x,y,z]}) }
     * opts: { count=30, rMin=9, rMax=15, a0=-1.2, a1=1.2, seed=1, childFrac=0.35, richFrac=0.3, face:[x,z] (default dais centre),
     *         exclude:[{x,z,r}] keep-out circles }
     */
    populateCrowd(copts = {}) {
      const c = { count: 30, rMin: 9, rMax: 15, a0: -1.2, a1: 1.2, seed: 1, childFrac: 0.35, richFrac: 0.3, face: [0, 0], exclude: [], ...copts };
      const rr = makeRng(hash('crowd' + c.seed));
      const group = new THREE.Group(); root.add(group);
      const members = [];
      let tries = 0;
      while (members.length < c.count && tries < c.count * 40) {
        tries++;
        const a = lerp(c.a0, c.a1, rr()), rad = lerp(c.rMin, c.rMax, Math.sqrt(rr()));
        const x = Math.sin(a) * rad, z = Math.cos(a) * rad;
        if (members.some((m) => Math.hypot(m.x - x, m.z - z) < 1.15)) continue;
        if (c.exclude.some((e) => Math.hypot(e.x - x, e.z - z) < e.r)) continue;
        if (c.avoidProps !== false && obstacles.some((e) => Math.hypot(e.x - x, e.z - z) < e.r)) continue;
        const sd = c.seed * 1000 + members.length;
        const ch = randomTownsperson(sd, { child: rr() < c.childFrac, rich: rr() < c.richFrac });
        const yaw = Math.atan2(c.face[0] - x, c.face[1] - z) + (rr() - 0.5) * 0.3;
        ch.place(x, z, yaw);
        group.add(ch.root);
        members.push({ ch, seed: sd, x, z, yaw, phase: rr() * 10 });
      }
      return {
        group, members,
        update(t, { mode = 'idle', amount = 1, look = null } = {}) {
          for (const m of members) {
            const tt = t + m.phase;
            let p = Poses.idle(tt, { seed: m.seed });
            let ex = 'neutral';
            if (mode === 'cheer') { p = Poses.over(p, Poses.cheer(tt, { seed: m.seed, amp: amount }), amount * (m.seed % 3 === 0 ? 0.6 : 1)); ex = 'happy'; }
            else if (mode === 'laugh') { p = Poses.over(p, Poses.laugh(tt, { seed: m.seed }), amount); ex = 'laugh'; if (m.seed % 4 === 0) { p = Poses.over(p, Poses.point(tt, { hand: 'R', raise: 1.4 }), amount); } }
            else if (mode === 'watch') { p = Poses.add(p, { spineX: 0.08 * amount, headX: 0.05 }); ex = m.seed % 3 ? 'neutral' : 'happy'; }
            else if (mode === 'gasp') { p = Poses.over(p, { armL: [0.9, -0.3, 0, 1.6], armR: [0.9, -0.3, 0, 1.6] }, amount * (m.seed % 2)); ex = 'surprised'; }
            m.ch.setPose(p);
            if (look) m.ch.lookAt(new THREE.Vector3(...look), 0.7);
            m.ch.setExpression(ex, tt);
          }
        },
      };
    },
    update(t) {
      tree.update(t, { glow: treeGlow, swing });
      treeTeal.intensity = L.teal * treeGlow * (0.95 + 0.05 * Math.sin(t * 0.8));
      treeGold.intensity = L.gold * treeGlow;
      dais.userData.runeMat.emissiveIntensity = 0.5 * (0.6 + 0.4 * treeGlow) * (0.85 + 0.15 * Math.sin(t * 1.3));
      fx.forEach((f) => f.update(t));
      lamps.forEach((l) => l.update(t));
      if (bunting) bunting.update(t, 1);
      temple?.torches.forEach((x) => x.update(t));
      keep?.banners.forEach((b) => b.update(t)); keep?.torches.forEach((x) => x.update(t));
      if (fairyH?.glow) fairyH.glow.update(t);
      hazes.forEach((h) => h.update(t));
    },
  };
  api.update(0);
  return api;
}

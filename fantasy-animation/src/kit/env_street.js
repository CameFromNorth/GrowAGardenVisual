// Snowy street leading out of Eldermoor to the town gate (s14).
//
//   const st = buildStreet(ctx, { scene });   // adds geometry, lights, fog, sky
//   per frame: st.update(t)                   // snow, torches/lamps flicker, sky
//
// Layout (metres, Y up): the street runs along Z. Town (warm, lit) is toward +Z, the gate toward -Z.
// Street centre x = 0, width 8 (houses start at |x| ≈ 4.3). Houses from z ≈ +70 down to z ≈ -40.
// Gate wall inner face at z = STREET.gateZ (-46), arch opening 4.6 wide × 6.0 high centred on x = 0.
// Beyond the gate: open snowy hills, pines, mountains, stars; moon low in the north (ahead, -Z).
// Elin's running line: x = STREET.pathX(z). Footprints along it: st.setFootprintsBehind(z) shows prints
// with z > given z (she runs toward -Z).
import * as THREE from 'three';
import { rbox, mat, mesh, canvasTex, normalTexFromHeight, makeRng, hash, TAU, shade, lerp, clamp, noise1 } from './core.js';
import { makeParticles, glowSprite, makeGlowPoints } from './fx.js';
import { makeStreetLamp, makeTorch } from './props.js';
import { makeNightSky, makeMountains, makePines, makeFootprints, stepsAlong } from './x_lake_common.js';
import * as SET from './x_square_set.js';
import { mat as MM, applyEnv, worldUV } from './materials.js';
import { snowfall, chimneySmoke, groundMist, hazeCone } from './weather.js';

export const STREET = {
  gateZ: -46, gateDepth: 3, archW: 4.6, archH: 6.0, halfWidth: 4.3,
  moonDir: new THREE.Vector3(-0.28, 0.33, -0.9).normalize(),
  pathX: (z) => 0.35 * Math.sin(z * 0.13) + 0.2 * Math.sin(z * 0.31 + 1),
};

// ------------------------------------------------------------------ textures
function snowDraw(g, w, h, height) {
  const r = makeRng(height ? 11 : 12);
  g.fillStyle = height ? '#808080' : '#d4dcec'; g.fillRect(0, 0, w, h);
  for (let i = 0; i < 260; i++) {
    const x = r() * w, y = r() * h, rad = 8 + r() * 40;
    const gr = g.createRadialGradient(x, y, 0, x, y, rad);
    const v = height ? (r() < 0.5 ? 255 : 0) : 0;
    const c = height ? `rgba(${v},${v},${v},0.25)` : (r() < 0.5 ? 'rgba(255,255,255,0.35)' : 'rgba(150,165,200,0.22)');
    gr.addColorStop(0, c); gr.addColorStop(1, height ? `rgba(${v},${v},${v},0)` : 'rgba(255,255,255,0)');
    g.fillStyle = gr; g.fillRect(x - rad, y - rad, rad * 2, rad * 2);
  }
  if (!height) for (let i = 0; i < 900; i++) { g.fillStyle = `rgba(255,255,255,${0.3 + r() * 0.6})`; g.fillRect(r() * w, r() * h, 1.2, 1.2); }
}
const snowTex = (rep) => canvasTex('xsnow' + rep, 512, 512, (g, w, h) => snowDraw(g, w, h, false), { repeat: [rep, rep] });
const snowNorm = (rep) => normalTexFromHeight('xsnowN' + rep, 256, 256, (g, w, h) => snowDraw(g, w, h, true), 1.5, [rep, rep]);

function stoneDraw(g, w, h, base, rows, seed, snowTop = false) {
  const r = makeRng(seed);
  g.fillStyle = shade(base, 0.5); g.fillRect(0, 0, w, h);
  const rh = h / rows;
  for (let j = 0; j < rows; j++) {
    let x = (j % 2) * -rh;
    while (x < w) {
      const bw = rh * (1.3 + r() * 1.2);
      g.fillStyle = shade(base, 0.75 + r() * 0.4);
      g.fillRect(x + 2, j * rh + 2, bw - 4, rh - 4);
      g.fillStyle = 'rgba(255,255,255,0.07)'; g.fillRect(x + 2, j * rh + 2, bw - 4, 3);
      if (r() < 0.25) { g.fillStyle = 'rgba(225,235,255,0.55)'; g.fillRect(x + 2, j * rh + 2, bw - 4, 2 + r() * 3); } // snow on ledges
      x += bw;
    }
  }
}
const PLASTER = ['#e9dcc0', '#e4d2ae', '#efe3d2', '#e2cbb5', '#dadbd2', '#ecd8bd'];
const BEAMS = ['#432a1b', '#3a2418', '#53361f'];
/** Timber wall with windows; lit = probability a window glows. */
function timberTex(v, lit) {
  const key = `xtimber:${v}:${lit.toFixed(2)}`;
  const pattern = []; { const r = makeRng(hash(key)); for (let i = 0; i < 12; i++) pattern.push(r() < lit); }
  const draw = (g, w, h, em) => {
    const r = makeRng(hash(key + 'd'));
    const plaster = PLASTER[v % PLASTER.length], beam = BEAMS[v % BEAMS.length];
    if (em) { g.fillStyle = '#000'; g.fillRect(0, 0, w, h); } else {
      g.fillStyle = plaster; g.fillRect(0, 0, w, h);
      for (let i = 0; i < 260; i++) { g.fillStyle = `rgba(110,90,70,${r() * 0.08})`; g.fillRect(r() * w, r() * h, 4 + r() * 10, 4 + r() * 10); }
      g.fillStyle = beam; g.fillRect(0, 0, w, 12); g.fillRect(0, h - 12, w, 12); g.fillRect(0, h / 2 - 5, w, 10);
      for (let i = 0; i <= 4; i++) g.fillRect(i * (w / 4) - 6, 0, 12, h);
      g.lineWidth = 9; g.strokeStyle = beam;
      for (let i = 0; i < 4; i++) if ((i + v) % 2 === 0) { g.beginPath(); g.moveTo(i * w / 4, h / 2); g.lineTo((i + 1) * w / 4, h); g.moveTo((i + 1) * w / 4, h / 2); g.lineTo(i * w / 4, h); g.stroke(); }
    }
    let k = 0;
    for (let row = 0; row < 2; row++) for (let i = 0; i < 3; i++) {
      if ((i + row + v) % 3 === 2 && row === 1) { k++; continue; }
      const ww = 36, wh = 50, cx = (i + 0.5) * (w / 3), cy = row === 0 ? h * 0.25 : h * 0.73;
      const on = pattern[k++];
      if (em) {
        if (on) { const gr = g.createLinearGradient(0, cy - wh / 2, 0, cy + wh / 2); gr.addColorStop(0, '#ff9a3a'); gr.addColorStop(1, '#ffd27a'); g.fillStyle = gr; } else g.fillStyle = '#000';
        g.fillRect(cx - ww / 2, cy - wh / 2, ww, wh);
        g.fillStyle = '#000'; g.fillRect(cx - 2, cy - wh / 2, 4, wh); g.fillRect(cx - ww / 2, cy - 2, ww, 4);
      } else {
        g.fillStyle = beam; g.fillRect(cx - ww / 2 - 6, cy - wh / 2 - 6, ww + 12, wh + 12);
        g.fillStyle = on ? '#ffc060' : '#171c2b'; g.fillRect(cx - ww / 2, cy - wh / 2, ww, wh);
        g.fillStyle = beam; g.fillRect(cx - 2, cy - wh / 2, 4, wh); g.fillRect(cx - ww / 2, cy - 2, ww, 4);
        g.fillStyle = ['#36604a', '#6e3426', '#344a70', '#5f5226'][(v + i) % 4];
        g.fillRect(cx - ww / 2 - 20, cy - wh / 2, 13, wh); g.fillRect(cx + ww / 2 + 7, cy - wh / 2, 13, wh);
        g.fillStyle = '#eef3ff'; g.fillRect(cx - ww / 2 - 8, cy + wh / 2 + 4, ww + 16, 5); // snowy sill
      }
    }
  };
  return {
    map: canvasTex(key, 256, 256, (g, w, h) => draw(g, w, h, false)),
    emissiveMap: canvasTex(key + 'E', 256, 256, (g, w, h) => draw(g, w, h, true)),
  };
}
function groundFloorTex(v, lit) {
  const key = `xgf:${v}:${lit ? 1 : 0}`;
  const draw = (g, w, h, em) => {
    if (em) { g.fillStyle = '#000'; g.fillRect(0, 0, w, h); } else stoneDraw(g, w, h, ['#7d756e', '#74747c', '#857766'][v % 3], 5, 30 + v);
    if (!em) {
      g.fillStyle = '#3a2416'; g.beginPath(); g.moveTo(w * 0.4, h); g.lineTo(w * 0.4, h * 0.32); g.quadraticCurveTo(w * 0.5, h * 0.08, w * 0.6, h * 0.32); g.lineTo(w * 0.6, h); g.fill();
      g.fillStyle = '#c9a04a'; g.fillRect(w * 0.56, h * 0.62, 5, 5);
    }
    if (lit && v % 2 === 0) { g.fillStyle = em ? '#ffa848' : '#ffc060'; g.fillRect(w * 0.08, h * 0.36, w * 0.22, h * 0.36); g.fillStyle = em ? '#000' : '#3a2416'; g.fillRect(w * 0.18, h * 0.36, 4, h * 0.36); }
    if (lit && v % 3 !== 1) { g.fillStyle = em ? '#ffa848' : '#ffc060'; g.fillRect(w * 0.72, h * 0.36, w * 0.2, h * 0.36); g.fillStyle = em ? '#000' : '#3a2416'; g.fillRect(w * 0.81, h * 0.36, 4, h * 0.36); }
  };
  return { map: canvasTex(key, 256, 128, (g, w, h) => draw(g, w, h, false)), emissiveMap: canvasTex(key + 'E', 256, 128, (g, w, h) => draw(g, w, h, true)) };
}
const ROOFS = ['#4c3434', '#363f4f', '#5c3526', '#40404a', '#6a4030'];

// ------------------------------------------------------------------ builders
const snowM = () => MM.snow({ repeat: [1, 1] });
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

function buildSnowHouse(v, r, lit, emI) {
  const g = new THREE.Group();
  const w = 5.5 + r() * 2.5, d = 6 + r() * 2;
  const h1 = 3.1 + r() * 0.5, floors = 1 + (r() < 0.55 ? 1 : 0), fh = 2.9;
  const gf = groundFloorTex(v % 6, lit > 0.3);
  const gm = new THREE.MeshStandardMaterial({ map: gf.map, emissiveMap: gf.emissiveMap, emissive: 0xffffff, emissiveIntensity: 1.5 * emI, roughness: 0.9 });
  const base = mesh(new THREE.BoxGeometry(w, h1, d), gm); base.position.y = h1 / 2; g.add(base);
  let y = h1;
  const tt = timberTex(v % 6, lit);
  const tm = new THREE.MeshStandardMaterial({ map: tt.map, emissiveMap: tt.emissiveMap, emissive: 0xffffff, emissiveIntensity: 1.7 * emI, roughness: 0.92 });
  for (let f = 0; f < floors; f++) {
    const jw = w + 0.5 + f * 0.3, jd = d + 0.5 + f * 0.3;
    const fl = mesh(new THREE.BoxGeometry(jw, fh, jd), tm); fl.position.y = y + fh / 2; g.add(fl);
    const ledge = mesh(rbox(jw + 0.2, 0.22, jd + 0.2, 0.05), mat('#3a2418')); ledge.position.y = y + 0.05; g.add(ledge);
    const ledgeSnow = mesh(rbox(jw + 0.24, 0.08, jd + 0.24, 0.03), snowM()); ledgeSnow.position.y = y + 0.19; g.add(ledgeSnow);
    y += fh;
  }
  // gable roof along Z (ridge parallel to the street), snow on top of both slabs
  const rw = w + 1.3 + floors * 0.3, rd = d + 1.3 + floors * 0.3;
  const rh = rw * (0.5 + r() * 0.25);
  const slope = Math.atan2(rh, rw / 2), slabL = Math.hypot(rh, rw / 2) + 0.3;
  const rmat = mat(ROOFS[v % ROOFS.length], { roughness: 0.85 });
  for (const s of [-1, 1]) {
    const slab = mesh(new THREE.BoxGeometry(slabL, 0.28, rd), rmat);
    slab.position.set(s * rw / 4, y + rh / 2, 0); slab.rotation.z = -s * slope; g.add(slab);
    const sn = mesh(rbox(slabL - 0.1, 0.32, rd - 0.15, 0.12), snowM());
    sn.position.set(s * rw / 4 - s * Math.sin(slope) * 0.22, y + rh / 2 + Math.cos(slope) * 0.25, 0); sn.rotation.z = -s * slope; g.add(sn);
  }
  const shape = new THREE.Shape(); shape.moveTo(-rw / 2 + 0.6, 0); shape.lineTo(rw / 2 - 0.6, 0); shape.lineTo(0, rh - 0.35); shape.closePath();
  const gab = new THREE.ShapeGeometry(shape);
  const gmat = mat(PLASTER[v % PLASTER.length], { roughness: 0.95, side: THREE.DoubleSide });
  for (const s of [-1, 1]) {
    const gm2 = mesh(gab, gmat); gm2.position.set(0, y, s * (rd / 2 - 0.65)); g.add(gm2);
    const win = new THREE.Mesh(new THREE.CircleGeometry(0.42, 12), new THREE.MeshBasicMaterial({ color: new THREE.Color(2.2, 1.3, 0.5).multiplyScalar(lit > 0.3 ? emI : 0.05) }));
    win.position.set(0, y + rh * 0.35, s * (rd / 2 - 0.6)); if (s < 0) win.rotation.y = Math.PI; g.add(win);
  }
  // icicles along both eaves (street-facing side is ±X depending on placement; do both)
  const iceM = mat('#cfe3ff', { roughness: 0.2, emissive: '#2a4070', emissiveIntensity: 0.5 });
  for (const s of [-1, 1]) for (let i = 0; i < 7; i++) {
    if (r() < 0.35) continue;
    const L = 0.25 + r() * 0.55;
    const ic = mesh(new THREE.ConeGeometry(0.05, L, 4), iceM, { cast: false });
    ic.rotation.x = Math.PI; ic.position.set(s * (rw / 2 - 0.05), y - L / 2 + 0.05, -rd / 2 + 0.6 + (i / 6) * (rd - 1.2)); g.add(ic);
  }
  if (r() < 0.8) {
    const ch = mesh(rbox(0.85, rh + 1.2, 0.85, 0.05), mat(shade('#6e625a', 0.8 + r() * 0.3))); ch.position.set((r() - 0.5) * rw * 0.4, y + (rh + 1.2) / 2 - 0.2, (r() - 0.5) * rd * 0.4); g.add(ch);
    const cs = mesh(rbox(0.95, 0.18, 0.95, 0.07), snowM()); cs.position.set(ch.position.x, y + rh + 1.0, ch.position.z); g.add(cs);
  }
  // snow bank along the street side of the wall (both sides; one is hidden against neighbours)
  for (const s of [-1, 1]) {
    const bank = mesh(rbox(0.9, 0.5, d * 0.95, 0.24), snowM(), { cast: false });
    bank.position.set(s * (w / 2 + 0.25), 0.12, 0); bank.scale.y = 0.8 + r() * 0.5; g.add(bank);
  }
  g.userData = { w, d, height: y + rh };
  g.traverse((o) => { if (o.isMesh && o.castShadow !== false) { o.castShadow = true; o.receiveShadow = true; } });
  return g;
}

function buildGate(r) {
  const g = new THREE.Group();
  const W = 70, H = 9.5, D = STREET.gateDepth, aw = STREET.archW, ah = STREET.archH;
  const stoneM = MM.stone({ color: '#a29dab', repeat: [1, 1] });
  const shape = new THREE.Shape();
  shape.moveTo(-W / 2, 0); shape.lineTo(W / 2, 0); shape.lineTo(W / 2, H); shape.lineTo(-W / 2, H); shape.closePath();
  const hole = new THREE.Path();
  hole.moveTo(-aw / 2, 0); hole.lineTo(-aw / 2, ah - aw / 2); hole.absarc(0, ah - aw / 2, aw / 2, Math.PI, 0, true); hole.lineTo(aw / 2, 0); hole.closePath();
  shape.holes.push(hole);
  const geo = worldUV(new THREE.ExtrudeGeometry(shape, { depth: D, bevelEnabled: false, curveSegments: 16 }), 1.6);
  const wall = mesh(geo, stoneM); wall.position.z = -D; g.add(wall); // inner face at z=0 (local)
  // snow on the wall top + crenellations
  const top = mesh(rbox(W, 0.3, D + 0.3, 0.12), snowM()); top.position.set(0, H + 0.1, -D / 2); g.add(top);
  for (let x = -W / 2 + 0.8; x < W / 2; x += 1.9) {
    const c = mesh(rbox(1.1, 1.0, D * 0.9, 0.05), stoneM); c.position.set(x, H + 0.6, -D / 2); g.add(c);
    const cs = mesh(rbox(1.15, 0.14, D * 0.92, 0.05), snowM()); cs.position.set(x, H + 1.15, -D / 2); g.add(cs);
  }
  // towers flanking the arch
  for (const s of [-1, 1]) {
    const tw = mesh(worldUV(new THREE.BoxGeometry(5, 15, 5.5), 1.6), stoneM); tw.position.set(s * (aw / 2 + 3.4), 7.5, -D / 2); g.add(tw);
    const rf = mesh(new THREE.ConeGeometry(4.2, 4.5, 4), mat('#3a3f52', { roughness: 0.8 })); rf.rotation.y = Math.PI / 4; rf.position.set(s * (aw / 2 + 3.4), 15 + 2.25, -D / 2); g.add(rf);
    const rs = mesh(new THREE.ConeGeometry(2.3, 2.3, 4), snowM()); rs.rotation.y = Math.PI / 4; rs.position.set(s * (aw / 2 + 3.4), 15 + 3.55, -D / 2); g.add(rs);
    // slit window, faintly lit
    const sl = new THREE.Mesh(new THREE.PlaneGeometry(0.35, 1.3), new THREE.MeshBasicMaterial({ color: new THREE.Color(1.6, 0.9, 0.35) }));
    sl.position.set(s * (aw / 2 + 3.4), 10.5, 0.27); g.add(sl);
  }
  // arch voussoir trim
  const trimM = mat('#59565e', { roughness: 0.9 });
  for (let i = 0; i <= 10; i++) {
    const a = Math.PI * (i / 10);
    const b = mesh(rbox(0.5, 0.75, 0.3, 0.05), trimM); b.position.set(Math.cos(a) * (aw / 2 + 0.3), ah - aw / 2 + Math.sin(a) * (aw / 2 + 0.3), 0.12); b.rotation.z = a - Math.PI / 2; g.add(b);
  }
  // the gate doors, swung open against the tunnel walls: planks + iron bands + studs
  const ironM = MM.iron({});
  for (const s of [-1, 1]) {
    const door = new THREE.Group(); door.position.set(s * (aw / 2 - 0.12), 0, -0.25); door.rotation.y = s * -Math.PI / 2 * 0.92;
    const dh = ah - 0.9;
    const pl = mesh(worldUV(new THREE.BoxGeometry(aw / 2, dh, 0.16), 1.0), MM.planks({ color: '#6a4a32', repeat: [1, 1] })); pl.position.set(-s * aw / 4, dh / 2, 0); door.add(pl);
    for (const y of [0.6, dh * 0.5, dh - 0.6]) { const b = mesh(new THREE.BoxGeometry(aw / 2 + 0.04, 0.16, 0.2), ironM); b.position.set(-s * aw / 4, y, 0); door.add(b); }
    g.add(door);
  }
  // snow on the gate's ledges and the arch keystone
  const ledge = mesh(rbox(aw + 1.6, 0.14, 0.5, 0.06), snowM()); ledge.position.set(0, ah + 0.55, 0.32); g.add(ledge);
  // raised portcullis teeth in the arch top
  for (let i = -3; i <= 3; i++) { const bar = mesh(rbox(0.09, 1.4, 0.09, 0.02), ironM); bar.position.set(i * 0.6, ah - 0.75 - Math.abs(i) * 0.04, -D * 0.5); g.add(bar); }
  const hb = mesh(rbox(aw, 0.09, 0.09, 0.02), ironM); hb.position.set(0, ah - 1.2, -D * 0.5); g.add(hb);
  // torches on the inner face either side of the arch
  const torches = [];
  for (const s of [-1, 1]) {
    const T = makeTorch({ light: false, seed: s + 3 });
    T.group.position.set(s * (aw / 2 + 0.85), 3.0, 0.35); T.group.scale.setScalar(1.3); g.add(T.group);
    const br = mesh(rbox(0.12, 0.5, 0.4, 0.02), ironM); br.position.set(s * (aw / 2 + 0.85), 3.0, 0.15); g.add(br);
    torches.push(T);
  }
  g.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
  return { group: g, torches };
}

/**
 * buildStreet(ctx, { scene, shadowCenter, shadowRadius, snow=true, snowCount }) -> handles
 * handles: { root, lights{hemi, moon, lamps[], torchL, torchR}, gateZ, torchPos[], lampPos[], sky,
 *   setShadowFocus(center, radius), setFootprintsBehind(z), setWarmth(k 0..1 — scales window/lamp glow), update(t) }
 */
export function buildStreet(ctx, opts = {}) {
  const o = { shadowCenter: [0, 0, 0], shadowRadius: 18, snow: true, snowCount: 2600, ...opts };
  const scene = o.scene;
  const r = makeRng(hash('street'));
  const root = new THREE.Group(); root.name = 'street'; scene.add(root);
  scene.fog = new THREE.FogExp2(0x161c34, 0.011);
  scene.background = new THREE.Color(0x060914);

  const sky = makeNightSky({ moonDir: STREET.moonDir, aurora: 0.35, milky: 0.8, stars: 2600, moonSize: 46, seed: 2 });
  root.add(sky.group);

  // ground: open snow everywhere; in the street, wet cobbles showing through a trodden snow sheet
  const groundM = MM.snow({ repeat: [300, 300] });
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(600, 600, 1, 1), groundM); ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true; root.add(ground);
  const SW = 2 * STREET.halfWidth + 1.2, SZ0 = STREET.gateZ - 3, SZ1 = 78, SL = SZ1 - SZ0;
  const cobG = worldUV(new THREE.PlaneGeometry(SW, SL).rotateX(-Math.PI / 2), 1.2);
  const cob = new THREE.Mesh(cobG, MM.cobble({ wet: true, repeat: [1, 1] })); cob.position.set(0, 0.012, (SZ0 + SZ1) / 2); cob.receiveShadow = true; root.add(cob);
  // snow coverage mask: deep along the walls, a trodden lane down the middle, two faint cart ruts
  const cov = (x, z) => {
    const ax = Math.abs(x - STREET.pathX(z) * 0.3);
    let c = 0.42 + 0.58 * smooth(0.7, 2.3, ax) + 0.12 * noise1(x * 1.7 + z * 0.9, 4);
    c *= 1 - 0.6 * Math.exp(-Math.pow((Math.abs(x) - 1.45) / 0.2, 2)); // cart ruts
    c = Math.max(c, smooth(STREET.halfWidth - 1.3, STREET.halfWidth - 0.2, Math.abs(x)));
    c = Math.max(c, smooth(SZ0 + 6, SZ0 + 1, z)); // fresh snow at the gate mouth
    return clamp(c * (0.88 + 0.12 * noise1(z * 0.7, 9)));
  };
  // coverage baked into vertex alpha of a finely subdivided sheet (world-space, no UV ambiguity)
  const sg = new THREE.PlaneGeometry(SW, SL, 48, 640); sg.rotateX(-Math.PI / 2); sg.translate(0, 0, (SZ0 + SZ1) / 2);
  const sp = sg.attributes.position, scol = new Float32Array(sp.count * 4);
  for (let i = 0; i < sp.count; i++) scol.set([1, 1, 1, cov(sp.getX(i), sp.getZ(i))], i * 4);
  sg.setAttribute('color', new THREE.BufferAttribute(scol, 4));
  const snowSheetM = MM.snow({ repeat: [SW, SL] }).clone();
  snowSheetM.vertexColors = true; snowSheetM.transparent = true; snowSheetM.depthWrite = false;
  const snowSheet = new THREE.Mesh(sg, snowSheetM);
  snowSheet.position.set(0, 0.022, 0); snowSheet.receiveShadow = true; snowSheet.renderOrder = 1; root.add(snowSheet);

  // houses along both sides: modelled timber-frame houses (square kit), fronts facing the street
  const kit = SET.makeSquareKit();
  const fairy = new SET.FairyLights(17);
  const houses = [], chimneys = [];
  for (const side of [-1, 1]) {
    let z = 74 + (side > 0 ? 3 : 0), v = side > 0 ? 5 : 0;
    while (z > STREET.gateZ + 9) {
      const place = { x: side * (STREET.halfWidth + 0.35 + 3.9), z: z - 4.4, yaw: side < 0 ? Math.PI / 2 : -Math.PI / 2 };
      const h = SET.buildHouseDetailed(v++, r, kit, null, place);
      root.add(h); houses.push(h);
      if (h.userData.chimneyTop) chimneys.push(h.userData.chimneyTop);
      z -= (h.userData.w || 8) + 0.45;
    }
  }
  // fairy-light strings across the street: dense at the town end, thinning toward the gate, none near it
  const strings = [70, 66, 62, 58, 54, 49, 44, 38, 31, 22, 11];
  strings.forEach((z, i) => {
    const y0 = 5.0 + (i % 2) * 0.5;
    fairy.catenary([-STREET.halfWidth - 0.2, y0, z], [STREET.halfWidth + 0.2, y0 + 0.4, z + (i % 2 ? -1.6 : 1.6)], 0.55 + (i % 3) * 0.12, 0.32);
  });
  // a garland zig-zagging along the first eaves
  for (const sx of [-1, 1]) fairy.line(Array.from({ length: 30 }, (_, k) => [sx * (STREET.halfWidth + 0.15), 3.35 - (k % 2) * 0.25, 72 - k * 1.2]), 0.3);
  const fairyH = fairy.build(root, { bulbSize: 0.05, glowSize: 0.24 });

  // gate
  const gate = buildGate(r); gate.group.position.z = STREET.gateZ; root.add(gate.group);
  const torchPos = [-1, 1].map((s) => new THREE.Vector3(s * (STREET.archW / 2 + 0.85), 3.0 + 1.1, STREET.gateZ + 0.6));

  // street lamps thinning toward the gate (posts; lights added below)
  const lampZ = [[62, -1], [50, 1], [38, -1], [26, 1], [14, -1], [2, 1], [-12, -1], [-30, 1]];
  const lamps = [], lampPos = [];
  lampZ.forEach(([z, s], i) => {
    const L = makeStreetLamp({ light: false });
    L.group.position.set(s * (STREET.halfWidth - 0.55), 0, z); L.group.rotation.y = s > 0 ? Math.PI : 0;
    root.add(L.group); lamps.push(L);
    lampPos.push(new THREE.Vector3(s * (STREET.halfWidth - 0.55 - 0.65), 2.75, z));
    const cap = mesh(rbox(0.36, 0.08, 0.36, 0.04), snowM()); cap.position.set(s * (STREET.halfWidth - 0.55 - 0.65), 3.0, z); root.add(cap);
  });

  // beyond the gate: hills, pines, mountains
  const hillM = new THREE.MeshStandardMaterial({ color: 0x95a2c0, roughness: 0.95, emissive: '#080c1c', emissiveIntensity: 0.6 });
  for (let i = 0; i < 14; i++) {
    const hill = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 10), hillM);
    const x = (r() - 0.5) * 260, z = STREET.gateZ - 50 - r() * 160;
    hill.scale.set(30 + r() * 50, 6 + r() * 14, 25 + r() * 35); hill.position.set(x, -2, z); hill.receiveShadow = true; root.add(hill);
  }
  const pineItems = [];
  for (let i = 0; i < 260; i++) {
    const x = (r() - 0.5) * 300, z = STREET.gateZ - 22 - Math.pow(r(), 0.8) * 200;
    if (Math.abs(x) < 6 + (STREET.gateZ - z) * 0.05) continue; // keep the road open
    pineItems.push([x, z, 0.9 + r() * 1.3, r() * TAU, 0]);
  }
  // a few near the gate outside, framing the road
  pineItems.push([-7.5, STREET.gateZ - 14, 1.5, 0.3], [8.5, STREET.gateZ - 17, 1.7, 1.1], [-12, STREET.gateZ - 24, 1.9, 2.0], [13, STREET.gateZ - 28, 1.6, 0.4]);
  root.add(makePines(pineItems, { castShadow: false }));
  root.add(makeMountains({ center: [0, STREET.gateZ], count: 26, rMin: 330, rMax: 520, hMin: 60, hMax: 200, seed: 21, arc: [-1.4, 1.4] }));
  // road beyond the gate (darker trodden snow)
  const road = new THREE.Mesh(new THREE.PlaneGeometry(3, 120), new THREE.MeshStandardMaterial({ color: 0x8c98b4, roughness: 1, transparent: true, opacity: 0.35, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1 }));
  road.rotation.x = -Math.PI / 2; road.position.set(0, 0.006, STREET.gateZ - 60); root.add(road);

  // footprints along Elin's path (made running toward -Z)
  const steps = stepsAlong((u) => ({ x: STREET.pathX(u), z: u }), 75, STREET.gateZ - 70, { stride: 0.95, gauge: 0.12, samples: 2400 });
  const prints = makeFootprints(steps, { color: '#4e5c80', size: 0.12, opacity: 0.8, y: 0.03 });
  root.add(prints.mesh);

  // weather: falling snow with bokeh near-flakes (box follows the camera), chimney smoke, mist beyond the gate
  const fx = [];
  const snow = o.snow ? snowfall(ctx, { density: 1.1, wind: [0.35, 0.05], nearFlakes: 18, volume: [16, 11, 24] }) : null;
  if (snow) root.add(snow.object);
  const smokes = chimneys.filter((c) => c.z > -5).slice(0, 8).map((c, i) => { const sm = chimneySmoke(ctx, { origin: [c.x, c.y, c.z], height: 6, seed: i + 3, opacity: 0.3 }); root.add(sm.object); return sm; });
  const mist = groundMist(ctx, { center: [0, 0, STREET.gateZ - 26], size: [70, 46], height: 1.2, count: 22, opacity: 0.2, color: '#8a98c8' });
  root.add(mist.object);
  const kitMeshes = kit.build(root);
  applyEnv(scene, { intensity: 0.3, renderer: ctx.renderer });

  // ---------------- lights
  const hemi = new THREE.HemisphereLight(0x5a6eb0, 0x3a3440, 0.6); root.add(hemi);
  const moon = new THREE.DirectionalLight(0xb4c4ff, 1.5);
  moon.castShadow = true; moon.shadow.mapSize.set(2048, 2048); moon.shadow.bias = -0.0005; moon.shadow.normalBias = 0.04; moon.shadow.radius = 3;
  root.add(moon, moon.target);
  const setShadowFocus = (center = [0, 0, 0], radius = 18) => {
    const c = new THREE.Vector3(...center);
    moon.target.position.copy(c); moon.position.copy(c).addScaledVector(STREET.moonDir, 90);
    const cam = moon.shadow.camera; cam.left = -radius; cam.right = radius; cam.top = radius; cam.bottom = -radius; cam.near = 1; cam.far = 220; cam.updateProjectionMatrix();
    moon.target.updateMatrixWorld();
  };
  setShadowFocus(o.shadowCenter, o.shadowRadius);
  // lamp pools (only the 4 nearest the action carry real lights)
  const lampLights = [];
  const lightIdx = [3, 4, 5, 6, 7];
  for (const i of lightIdx) {
    const pl = new THREE.PointLight(0xffa850, 38, 16, 2); pl.position.copy(lampPos[i]); root.add(pl); lampLights.push(pl);
  }
  const hazes = lampPos.slice(2).map((p) => { const hz = hazeCone(ctx, { length: 3.0, radius: 1.3, opacity: 0.32 }); hz.object.position.copy(p).add(new THREE.Vector3(0, 0.05, 0)); root.add(hz.object); return hz; });
  const torchHaze = torchPos.map((p) => { const hz = hazeCone(ctx, { length: 3.6, radius: 1.6, opacity: 0.3, color: 0xff9a40 }); hz.object.position.copy(p).add(new THREE.Vector3(0, 0.3, 0.3)); root.add(hz.object); return hz; });
  const torchLights = torchPos.map((p) => { const pl = new THREE.PointLight(0xff8a30, 60, 18, 2); pl.position.copy(p).add(new THREE.Vector3(0, 0, 0.4)); root.add(pl); return pl; });
  // distant warm haze over the town rooftops (behind, +Z)
  const haze = glowSprite(0xff9a50, 90, 0.18); haze.position.set(0, 10, 110); root.add(haze);
  const windowsFar = makeGlowPoints(Array.from({ length: 40 }, (_, i) => [(r() - 0.5) * 30, 2 + r() * 8, 80 + r() * 40]), { colors: [0xffb050, 0xffd080], size: 0.6, intensity: 2.2, flicker: 1 });
  root.add(windowsFar.points);

  let warmth = 1;
  const api = {
    root, scene, sky, houses, gate, lamps, prints, fx,
    lights: { hemi, moon, lamps: lampLights, torchL: torchLights[0], torchR: torchLights[1] },
    gateZ: STREET.gateZ, torchPos, lampPos, pathX: STREET.pathX,
    setShadowFocus,
    /** show footprints made before Elin reached z (she runs toward -Z) */
    setFootprintsBehind(z) { let n = 0; while (n < steps.length && steps[n].z > z) n++; prints.setCount(n); },
    setWarmth(k) { warmth = k; },
    /** call AFTER aimAt each frame: snow box follows the camera */
    updateWeather(t, camera) { if (snow) snow.update(t, camera); },
    snow, mist, fairy: fairyH, kit: kitMeshes,
    update(t) {
      sky.update(t);
      fx.forEach((f) => f.update(t));
      smokes.forEach((x) => x.update(t)); mist.update(t, null); hazes.forEach((x) => { x.update(t); x.set(warmth); }); torchHaze.forEach((x) => x.update(t));
      lamps.forEach((l) => l.update(t));
      gate.torches.forEach((x) => x.update(t));
      lampLights.forEach((pl, i) => { pl.intensity = 38 * warmth * (0.94 + 0.06 * Math.sin(t * 9.1 + i * 2) * Math.sin(t * 5.3 + i)); });
      torchLights.forEach((pl, i) => { pl.intensity = 60 * (0.82 + 0.18 * Math.sin(t * 17 + i * 3) * Math.sin(t * 7.3 + i)); });
    },
  };
  api.setFootprintsBehind(1e9);
  api.update(0);
  return api;
}

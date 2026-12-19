// Eldermoor square — detailed set dressing (modelled houses, cobbles, stalls, props, fairy lights, snow).
// Used by env_square.js. Everything repeated is instanced through `Kit`.
import * as THREE from 'three';
import { rbox, cachedGeo, makeRng, hash, hash01, TAU, clamp, lerp, smoothstep, canvasTex, glowTex, shade } from './core.js';
import { M } from './x_square_mats.js';
import { makeGlowPoints, makeParticles } from './fx.js';

const _o = new THREE.Object3D(), _m = new THREE.Matrix4(), _q = new THREE.Quaternion(), _v = new THREE.Vector3(), _c = new THREE.Color();
const UP = new THREE.Vector3(0, 1, 0);

// ------------------------------------------------------------------ geometry primitives
/** Bar: rounded-square profile (bevel 15 %) extruded along Y, 1×1×1 centred. Scale x/z = thickness, y = length. */
export const barGeo = () => cachedGeo('sq:bar', () => {
  const s = new THREE.Shape(); const h = 0.5, r = 0.14;
  s.moveTo(-h + r, -h); s.lineTo(h - r, -h); s.quadraticCurveTo(h, -h, h, -h + r); s.lineTo(h, h - r); s.quadraticCurveTo(h, h, h - r, h);
  s.lineTo(-h + r, h); s.quadraticCurveTo(-h, h, -h, h - r); s.lineTo(-h, -h + r); s.quadraticCurveTo(-h, -h, -h + r, -h);
  const g = new THREE.ExtrudeGeometry(s, { depth: 1, bevelEnabled: false, curveSegments: 2 });
  g.translate(0, 0, -0.5); g.rotateX(-Math.PI / 2); // extrusion axis -> Y
  g.computeVertexNormals(); return g;
});
/** Pillow stone variants: irregular rounded 10-gon outline, domed top (indexed, smooth), base below ground. */
const stoneGeo = (v = 0) => cachedGeo('sq:stone4:' + v, () => {
  const N = 10, rr = makeRng(hash('stoneShape' + v));
  const rad = Array.from({ length: N }, () => 0.86 + rr() * 0.28);
  const pos = [ (rr() - 0.5) * 0.1, 1, (rr() - 0.5) * 0.1 ];
  for (const [k, y] of [[0.9, 0.78], [1.0, 0.2]]) for (let i = 0; i < N; i++) { const a = (i / N) * TAU; pos.push(Math.cos(a) * 0.5 * rad[i] * k, y, Math.sin(a) * 0.5 * rad[i] * k); }
  const idx = [];
  for (let i = 0; i < N; i++) { const j = (i + 1) % N, h0 = 1 + i, h1 = 1 + j, l0 = 1 + N + i, l1 = 1 + N + j; idx.push(0, h1, h0, l0, h0, h1, l0, h1, l1); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setIndex(idx);
  const uv = []; for (let i = 0; i < pos.length / 3; i++) uv.push(pos[i * 3] + 0.5, pos[i * 3 + 2] + 0.5);
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.computeVertexNormals(); return g;
});
const boxGeo = () => cachedGeo('sq:box', () => new THREE.BoxGeometry(1, 1, 1));
const lumpGeo = () => cachedGeo('sq:lump', () => rbox(1, 1, 1, 0.45, 2)); // soft snow lump / sack
const softGeo = () => cachedGeo('sq:soft', () => rbox(1, 1, 1, 0.12, 1));  // crates, boxes, stones
const cylGeo = () => cachedGeo('sq:cyl', () => new THREE.CylinderGeometry(0.5, 0.5, 1, 12));
const barrelGeo = () => cachedGeo('sq:barrel', () => { const pts = []; for (let i = 0; i <= 8; i++) { const y = i / 8 - 0.5; pts.push(new THREE.Vector2(0.42 + 0.08 * Math.cos(y * Math.PI), y)); } return new THREE.LatheGeometry(pts, 14); });
const coneGeo = () => cachedGeo('sq:icicle', () => { const g = new THREE.ConeGeometry(0.5, 1, 5); g.rotateX(Math.PI); g.translate(0, -0.5, 0); return g; });
const bulbGeo = () => cachedGeo('sq:bulb', () => new THREE.IcosahedronGeometry(0.5, 0));
const planeGeo = () => cachedGeo('sq:plane', () => new THREE.PlaneGeometry(1, 1));
const torusGeo = () => cachedGeo('sq:torus', () => new THREE.TorusGeometry(0.5, 0.06, 4, 16));

// ------------------------------------------------------------------ instancing kit
/**
 * Kit collects instances of named parts (geometry + material) in world space and builds one
 * InstancedMesh per part. kit.add(name, parentMatrix|null, pos, rotEuler|Quaternion, scale, color?)
 */
export class Kit {
  constructor() { this.parts = new Map(); }
  def(name, geo, material, { cast = false, receive = true } = {}) { if (!this.parts.has(name)) this.parts.set(name, { geo, material, cast, receive, m: [], c: [] }); return this; }
  add(name, parent, pos, rot, scl, color) {
    const p = this.parts.get(name); if (!p) throw new Error('kit part ' + name);
    _o.position.set(pos[0], pos[1], pos[2]);
    if (rot && rot.isQuaternion) _o.quaternion.copy(rot); else _o.rotation.set(rot ? rot[0] : 0, rot ? rot[1] : 0, rot ? rot[2] : 0, rot && rot[3] ? rot[3] : 'XYZ');
    if (typeof scl === 'number') _o.scale.setScalar(scl); else _o.scale.set(scl[0], scl[1], scl[2]);
    _o.updateMatrix();
    const mm = parent ? new THREE.Matrix4().multiplyMatrices(parent, _o.matrix) : _o.matrix.clone();
    p.m.push(mm); p.c.push(color == null ? null : new THREE.Color(color));
    return mm;
  }
  /** bar between two local points (pa, pb) with thickness tx (along local x of bar) and tz. */
  bar(name, parent, pa, pb, tx, tz = tx, color, roll = 0) {
    const a = new THREE.Vector3(...pa), b = new THREE.Vector3(...pb);
    const len = a.distanceTo(b); const dir = b.clone().sub(a).normalize();
    const q = new THREE.Quaternion().setFromUnitVectors(UP, dir);
    if (roll) q.multiply(new THREE.Quaternion().setFromAxisAngle(UP, roll));
    const mid = a.add(b).multiplyScalar(0.5);
    return this.add(name, parent, [mid.x, mid.y, mid.z], q, [tx, len, tz], color);
  }
  count(name) { return this.parts.get(name)?.m.length || 0; }
  build(parent) {
    const out = {};
    for (const [name, p] of this.parts) {
      if (!p.m.length) continue;
      const im = new THREE.InstancedMesh(p.geo, p.material, p.m.length);
      p.m.forEach((mm, i) => im.setMatrixAt(i, mm));
      if (p.c.some((c) => c)) p.c.forEach((c, i) => im.setColorAt(i, c || _c.set(0xffffff)));
      im.castShadow = p.cast; im.receiveShadow = p.receive;
      im.computeBoundingSphere();
      im.name = 'kit:' + name; parent.add(im); out[name] = im;
    }
    return out;
  }
}

// ------------------------------------------------------------------ palette
export const PAL = {
  beam: ['#4a3122', '#3e2a1e', '#553826'], plaster: ['#efe3c8', '#ead8b4', '#f3e9dc', '#e9d3bd', '#e4e1d3'],
  stone: ['#8f8a97', '#857f8c', '#9a94a0'], roof: ['#4f5a74', '#465068', '#5a6278', '#4a4f66'],
  shutter: ['#3e6650', '#7a3a2e', '#3e5478', '#6a5a2e', '#2f5a5a'], door: ['#5a3a24', '#4a2e1c', '#6a4228'],
  snow: '#eef3ff',
};

// ------------------------------------------------------------------ interior-hint glass textures
function glassTex(v) {
  return canvasTex('sq:glass:' + v, 64, 96, (g, w, h) => {
    const gr = g.createLinearGradient(0, 0, 0, h);
    gr.addColorStop(0, '#ffb24a'); gr.addColorStop(0.6, '#ffd890'); gr.addColorStop(1, '#ffb860');
    g.fillStyle = gr; g.fillRect(0, 0, w, h);
    g.fillStyle = 'rgba(70,25,10,0.75)';
    if (v === 0) { g.beginPath(); g.moveTo(0, 0); g.lineTo(w * 0.32, 0); g.quadraticCurveTo(w * 0.12, h * 0.5, w * 0.22, h); g.lineTo(0, h); g.fill(); g.beginPath(); g.moveTo(w, 0); g.lineTo(w * 0.7, 0); g.quadraticCurveTo(w * 0.86, h * 0.5, w * 0.8, h); g.lineTo(w, h); g.fill(); }
    if (v === 1) { g.fillRect(0, h * 0.62, w, 4); g.fillRect(w * 0.2, h * 0.5, 8, h * 0.12); g.beginPath(); g.ellipse(w * 0.62, h * 0.56, 7, 6, 0, 0, TAU); g.fill(); g.fillRect(w * 0.5, 0, w * 0.5, h * 0.18); }
    if (v === 2) { g.fillStyle = 'rgba(160,40,30,0.55)'; g.fillRect(0, 0, w, h * 0.2); g.fillStyle = 'rgba(60,20,10,0.7)'; g.beginPath(); g.arc(w * 0.35, h * 0.75, 9, 0, TAU); g.fill(); g.fillRect(w * 0.3, h * 0.78, 6, h * 0.22); }
    g.fillStyle = 'rgba(255,255,255,0.25)'; g.fillRect(4, 4, 6, h * 0.4);
  });
}

// ------------------------------------------------------------------ kit setup (all parts)
export function makeSquareKit() {
  const k = new Kit();
  const bar = barGeo();
  k.def('beam', bar, M.timber({ color: 0xffffff, repeat: [1, 2] }));
  k.def('frame', bar, M.timber({ color: 0xd8c8b8, repeat: [1, 1] }));
  k.def('iron', bar, M.iron({}));
  k.def('stoneBar', bar, M.stone({ repeat: [1, 1] }));
  k.def('plank', boxGeo(), M.planks({ repeat: [1, 1] }));
  k.def('plankSoft', softGeo(), M.planks({ repeat: [1, 1] }), { cast: true });
  k.def('glassDark', planeGeo(), M.glass({}));
  for (let v = 0; v < 3; v++) k.def('glassLit' + v, planeGeo(), new THREE.MeshBasicMaterial({ map: glassTex(v), color: new THREE.Color(1.7, 1.55, 1.4) }));
  k.def('snow', lumpGeo(), M.snow({ repeat: [1, 1] }), { receive: true });
  k.def('snowFlat', softGeo(), M.snow({ repeat: [1, 1] }));
  k.def('icicle', coneGeo(), M.ice({}));
  k.def('shingle', softGeo(), M.roof({ repeat: [0.25, 0.25] }));
  k.def('stoneBlock', softGeo(), M.stone({ repeat: [0.5, 0.5] }));
  k.def('crate', softGeo(), M.planks({ repeat: [1, 1] }), { cast: true });
  k.def('barrel', barrelGeo(), M.planks({ repeat: [3, 1] }), { cast: true });
  k.def('hoop', torusGeo(), M.iron({}));
  k.def('cyl', cylGeo(), new THREE.MeshStandardMaterial({ roughness: 0.35, metalness: 0 }));
  k.def('cloth', lumpGeo(), M.cloth({}));
  k.def('gift', softGeo(), new THREE.MeshStandardMaterial({ roughness: 0.6 }));
  k.def('green', softGeo(), new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.9 }));
  k.def('ornament', bulbGeo(), new THREE.MeshStandardMaterial({ roughness: 0.25, metalness: 0.6 }));
  k.def('bulb', bulbGeo(), new THREE.MeshBasicMaterial({ color: 0xffffff }));
  return k;
}

// ------------------------------------------------------------------ catenary + fairy lights
export function catenary(a, b, sag, n) {
  const out = [];
  for (let i = 0; i <= n; i++) { const u = i / n; out.push([lerp(a[0], b[0], u), lerp(a[1], b[1], u) - 4 * sag * u * (1 - u), lerp(a[2], b[2], u)]); }
  return out;
}
/** Accumulates fairy-light bulbs + wires. strings: add(points[], {spacing}) along a polyline. */
export class FairyLights {
  constructor(seed = 7) { this.b = []; this.w = []; this.r = makeRng(hash('fairy' + seed)); }
  bulbColor() {
    const x = this.r();
    if (x < 0.07) return [3.2, 0.5, 0.35]; if (x < 0.12) return [0.5, 2.6, 0.7]; if (x < 0.17) return [0.6, 1.0, 3.2];
    return [3.4, 2.3, 1.15];
  }
  line(pts, spacing = 0.35, { wire = true, sizeMul = 1 } = {}) {
    let acc = 0;
    for (let i = 1; i < pts.length; i++) {
      const a = pts[i - 1], b = pts[i];
      if (wire) this.w.push(a, b);
      const L = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
      let d = spacing - acc;
      while (d <= L) { const u = d / L; this.b.push({ p: [lerp(a[0], b[0], u), lerp(a[1], b[1], u) - 0.03, lerp(a[2], b[2], u)], c: this.bulbColor(), s: sizeMul }); d += spacing; }
      acc = L - (d - spacing);
    }
  }
  catenary(a, b, sag, spacing = 0.35, opts) { const L = Math.hypot(b[0] - a[0], b[2] - a[2]); this.line(catenary(a, b, sag, Math.max(4, Math.round(L / 0.6))), spacing, opts); }
  build(parent, { bulbSize = 0.055, glowSize = 0.32, glow = true } = {}) {
    const n = this.b.length;
    const im = new THREE.InstancedMesh(bulbGeo(), new THREE.MeshBasicMaterial({ color: 0xffffff, toneMapped: true }), n);
    this.b.forEach((bb, i) => { _o.position.set(...bb.p); _o.rotation.set(0, 0, 0); _o.scale.setScalar(bulbSize * bb.s); _o.updateMatrix(); im.setMatrixAt(i, _o.matrix); im.setColorAt(i, _c.setRGB(...bb.c)); });
    im.name = 'fairyBulbs'; parent.add(im);
    let glowPts = null;
    if (glow) {
      glowPts = makeGlowPoints(this.b.map((bb) => bb.p), { perColor: undefined, colors: [0xffc070, 0xffd090], size: glowSize, intensity: 0.9, flicker: 0.6, seed: 3, core: 0.15, opacity: 0.85 });
      parent.add(glowPts.points);
    }
    const wp = new Float32Array(this.w.length * 3); this.w.forEach((p, i) => wp.set(p, i * 3));
    const wg = new THREE.BufferGeometry(); wg.setAttribute('position', new THREE.BufferAttribute(wp, 3));
    const wires = new THREE.LineSegments(wg, new THREE.LineBasicMaterial({ color: 0x14100c })); wires.frustumCulled = false; parent.add(wires);
    return { bulbs: im, glow: glowPts, wires, count: n, positions: this.b.map((bb) => bb.p) };
  }
}

// ------------------------------------------------------------------ snow coverage (pure function)
function vnoise(x, z, s = 0) {
  const xi = Math.floor(x), zi = Math.floor(z), xf = x - xi, zf = z - zi;
  const h = (a, b) => hash01(a, b, s);
  const u = xf * xf * (3 - 2 * xf), v = zf * zf * (3 - 2 * zf);
  return lerp(lerp(h(xi, zi), h(xi + 1, zi), u), lerp(h(xi, zi + 1), h(xi + 1, zi + 1), u), v);
}
/**
 * Ground snow coverage 0..1 at world x,z. bare: [{x,z,r}] melt circles (lamps, stalls, fountain).
 */
export function makeCoverage(bare = []) {
  return (x, z) => {
    const r = Math.hypot(x, z);
    let c = 0.78 + 0.22 * vnoise(x * 0.18, z * 0.18, 1);
    c *= smoothstep(8.4, 11.8, r);                                 // melted wet ring around the warm dais
    if (r > 9 && r < 22) c *= 0.45 + 0.4 * vnoise(x * 0.45, z * 0.45, 2); // trodden where the crowd stands
    for (const b of bare) { const d = Math.hypot(x - b.x, z - b.z); c *= smoothstep(b.r * 0.45, b.r, d); }
    c = Math.max(c, smoothstep(28.5, 33, r) * (0.85 + 0.15 * vnoise(x * 0.3, z * 0.3, 3)));  // deep against the walls
    return clamp(c);
  };
}

// ------------------------------------------------------------------ cobbles
/** Concentric rings of individual instanced stones between rIn and rOut. cov(x,z) dusts them with snow. */
export function buildCobbles(parent, { rIn = 7.7, rOut = 26, cov = () => 0, exclude = [], seed = 3, variants = 4 } = {}) {
  const r = makeRng(hash('cobbles' + seed));
  const lists = Array.from({ length: variants }, () => []);
  let rad = rIn;
  while (rad < rOut) {
    const ringW = 0.27 + r() * 0.09;
    const rc = rad + ringW / 2;
    let a = r() * TAU; const a0 = a;
    while (a < a0 + TAU - 0.2 / rc) {
      const len = 0.24 + r() * 0.2;
      const am = a + (len / 2) / rc;
      const x = Math.sin(am) * rc, z = Math.cos(am) * rc;
      if (!exclude.some((e) => Math.hypot(x - e.x, z - e.z) < e.r)) lists[Math.floor(r() * variants)].push([x, z, am, len, ringW - 0.025 - r() * 0.03]);
      a += (len + 0.022 + r() * 0.012) / rc;
    }
    rad += ringW;
  }
  const mat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.3, metalness: 0.0, normalMap: M.snow({ repeat: [1, 1] }).normalMap || null, normalScale: new THREE.Vector2(0.5, 0.5) });
  const base = [new THREE.Color('#7f7a87'), new THREE.Color('#716c79'), new THREE.Color('#8a807a'), new THREE.Color('#66636d'), new THREE.Color('#8e888e'), new THREE.Color('#5e5a62')];
  const snowC = new THREE.Color('#dfe6f5');
  const meshes = []; let count = 0;
  lists.forEach((list, v) => {
    if (!list.length) return;
    const im = new THREE.InstancedMesh(stoneGeo(v), mat, list.length);
    list.forEach(([x, z, a, len, wid], i) => {
      const h = 0.07 + r() * 0.012;
      _o.position.set(x, -0.04 + (r() - 0.5) * 0.01, z);
      _o.rotation.set((r() - 0.5) * 0.16, a + (r() - 0.5) * 0.2, (r() - 0.5) * 0.16, 'YXZ');
      _o.scale.set(len, h, wid); _o.updateMatrix(); im.setMatrixAt(i, _o.matrix);
      _c.copy(base[Math.floor(r() * base.length)]).multiplyScalar(0.8 + r() * 0.35);
      const s = cov(x, z); _c.lerp(snowC, clamp(s * 0.14 * r()));          // snow sits in the gaps, barely on the tops
      if (s < 0.15) _c.multiplyScalar(0.82);                                // bare patches look wet/darker
      im.setColorAt(i, _c);
    });
    im.receiveShadow = true; im.castShadow = false; im.name = 'cobbles' + v; parent.add(im); meshes.push(im); count += list.length;
  });
  const grout = new THREE.Mesh(new THREE.RingGeometry(rIn - 0.1, rOut + 0.2, 96, 1), new THREE.MeshStandardMaterial({ color: 0x17151a, roughness: 0.22 }));
  grout.rotation.x = -Math.PI / 2; grout.position.y = 0.003; grout.receiveShadow = true; parent.add(grout);
  return { mesh: meshes[0], meshes, count };
}

// ------------------------------------------------------------------ ground snow sheet
export function buildGroundSnow(parent, cov, { size = 80, res = 768, y = 0.004, footprints = [] } = {}) {
  const tex = canvasTex('sq:snowmask:' + res + ':' + footprints.length, res, res, (g, w, h) => {
    const img = g.createImageData(w, h);
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
      const x = (i / w - 0.5) * size, z = (j / h - 0.5) * size;
      const c = cov(x, z) * 255; const k = (j * w + i) * 4;
      img.data[k] = img.data[k + 1] = img.data[k + 2] = c; img.data[k + 3] = 255;
    }
    g.putImageData(img, 0, 0);
    // footprint trails (darker = less snow)
    g.fillStyle = 'rgba(0,0,0,0.55)';
    for (const tr of footprints) {
      for (let s = 0; s < tr.length - 1; s++) {
        const [ax, az] = tr[s], [bx, bz] = tr[s + 1];
        const L = Math.hypot(bx - ax, bz - az), n = Math.floor(L / 0.34);
        const ang = Math.atan2(bz - az, bx - ax);
        for (let q = 0; q < n; q++) {
          const u = q / n, side = q % 2 ? 1 : -1;
          const x = lerp(ax, bx, u) + Math.cos(ang + Math.PI / 2) * 0.1 * side, z = lerp(az, bz, u) + Math.sin(ang + Math.PI / 2) * 0.1 * side;
          g.save(); g.translate((x / size + 0.5) * w, (z / size + 0.5) * h); g.rotate(ang); g.beginPath(); g.ellipse(0, 0, 0.14 / size * w, 0.06 / size * h, 0, 0, TAU); g.fill(); g.restore();
        }
      }
    }
  }, { srgb: false });
  const m = M.snow({ repeat: [24, 24] }).clone();
  m.alphaMap = tex; m.transparent = true; m.depthWrite = false; m.roughness = 0.5;
  const pl = new THREE.Mesh(new THREE.PlaneGeometry(size, size), m);
  pl.rotation.x = -Math.PI / 2; pl.position.y = y; pl.receiveShadow = true; pl.renderOrder = 1; pl.name = 'groundSnow';
  parent.add(pl);
  return pl;
}

// ------------------------------------------------------------------ detailed house
/**
 * Modelled timber-frame house. place: { x, z, yaw } (local +Z faces the square). Unique meshes go in the
 * returned group; repeated parts into kit (world space). Returns { group, info:{w,d,height,eave,front, chimneyTop, corners} }.
 */
export function buildHouseDetailed(v, r, kit, fairy, place, { lod = 0 } = {}) {
  const g = new THREE.Group();
  g.position.set(place.x, 0, place.z); g.rotation.y = place.yaw; g.updateMatrix();
  const W = g.matrix; // world matrix of house
  const w = 6.2 + r() * 2.4, d = 6 + r() * 1.5;
  const h1 = 3.1 + r() * 0.4, floors = 1 + (r() < 0.65 ? 1 : 0), fh = 2.75;
  const stoneGround = r() < 0.5;
  const beamC = PAL.beam[v % 3], plasterC = PAL.plaster[v % PAL.plaster.length], roofC = PAL.roof[v % PAL.roof.length], shutC = PAL.shutter[v % PAL.shutter.length];
  const eaveFront = v % 2 === 0; // ridge parallel to the square (slope faces the camera) vs gable front
  const add = (geo, mm, pos, cast = true) => { const me = new THREE.Mesh(geo, mm); me.position.set(...pos); me.castShadow = cast; me.receiveShadow = true; g.add(me); return me; };

  // stone plinth + ground floor
  add(new THREE.BoxGeometry(w + 0.16, 0.55, d + 0.16), M.stone({ repeat: [Math.round(w / 2), 1], color: PAL.stone[v % 3] }), [0, 0.275, 0]);
  add(new THREE.BoxGeometry(w, h1 - 0.5, d), stoneGround ? M.stone({ repeat: [Math.round(w / 2), 1.5], color: PAL.stone[(v + 1) % 3] }) : M.plaster({ repeat: [2, 1], color: plasterC }), [0, 0.5 + (h1 - 0.5) / 2, 0]);
  // upper floors (jettied toward the square)
  let y = h1; const floorsInfo = [{ y0: 0, y1: h1, W: w, D: d, zc: 0 }];
  for (let f = 0; f < floors; f++) {
    const Wf = w + 0.3 * (f + 1), Df = d + 0.4 * (f + 1), zc = 0.2 * (f + 1);
    add(new THREE.BoxGeometry(Wf, fh, Df), M.plaster({ repeat: [2, 1], color: plasterC }), [0, y + fh / 2, zc]);
    floorsInfo.push({ y0: y, y1: y + fh, W: Wf, D: Df, zc });
    // joist ends under the jetty (front)
    if (lod === 0) for (let x = -Wf / 2 + 0.3; x < Wf / 2 - 0.2; x += 0.55) kit.add('beam', W, [x, y - 0.06, zc + Df / 2 - 0.15], [Math.PI / 2, 0, 0], [0.16, 0.55, 0.16], beamC);
    y += fh;
  }
  const eaveY = y;
  // timber framing on upper floors (front + sides)
  for (let f = 1; f < floorsInfo.length; f++) {
    const F = floorsInfo[f], zf = F.zc + F.D / 2 + 0.05;
    const tb = 0.17;
    kit.bar('beam', W, [-F.W / 2, F.y0 + 0.09, zf], [F.W / 2, F.y0 + 0.09, zf], tb, 0.12, beamC);
    kit.bar('beam', W, [-F.W / 2, F.y1 - 0.09, zf], [F.W / 2, F.y1 - 0.09, zf], tb, 0.12, beamC);
    const nW = F.W > 7.2 ? 3 : 2;
    const posts = [-F.W / 2 + 0.09, F.W / 2 - 0.09];
    for (let i = 1; i < nW * 2; i += 2) posts.push(-F.W / 2 + (i * F.W) / (nW * 2) - 0.75, -F.W / 2 + (i * F.W) / (nW * 2) + 0.75);
    for (const x of posts) kit.bar('beam', W, [x, F.y0 + 0.1, zf], [x, F.y1 - 0.1, zf], tb, 0.12, beamC);
    // braces in the outer panels
    if (lod === 0) for (const s of [-1, 1]) {
      const x0 = s * (F.W / 2 - 0.1), x1 = s * (F.W / 2 - 0.1) - s * Math.min(0.9, F.W * 0.12);
      kit.bar('beam', W, [x0, F.y0 + 0.2, zf + 0.005], [x1, F.y1 - 0.2, zf + 0.005], 0.13, 0.1, beamC);
    }
    // windows
    for (let i = 0; i < nW; i++) {
      const cx = -F.W / 2 + ((i * 2 + 1) * F.W) / (nW * 2);
      window_(kit, fairy, W, [cx, F.y0 + fh * 0.52, zf - 0.02], 0.95, 1.2, { lit: r() < 0.78, v: Math.floor(r() * 3), shutter: shutC, beam: beamC, lod, r });
    }
    // side faces: corner posts + one window
    for (const s of [-1, 1]) {
      const xs = s * (F.W / 2 + 0.05);
      const sideM = new THREE.Matrix4().multiplyMatrices(W, new THREE.Matrix4().makeRotationY(s * Math.PI / 2));
      // in side space, +Z outward = local x*s; face coordinate u runs along -s*z
      kit.bar('beam', W, [xs, F.y0 + 0.09, F.zc - F.D / 2], [xs, F.y0 + 0.09, F.zc + F.D / 2], 0.12, tb, beamC);
      kit.bar('beam', W, [xs, F.y1 - 0.09, F.zc - F.D / 2], [xs, F.y1 - 0.09, F.zc + F.D / 2], 0.12, tb, beamC);
      kit.bar('beam', W, [xs, F.y0, F.zc + F.D / 2 - 0.08], [xs, F.y1, F.zc + F.D / 2 - 0.08], 0.12, tb, beamC);
      if (lod === 0) window_(kit, fairy, sideM, [-s * F.zc * 0, F.y0 + fh * 0.52, F.W / 2 + 0.03], 0.8, 1.05, { lit: r() < 0.6, v: Math.floor(r() * 3), shutter: shutC, beam: beamC, lod, r, noShutters: true });
    }
  }
  // ground floor: door + window / shop window
  const zg = d / 2 + 0.02;
  const doorX = (r() < 0.5 ? -1 : 1) * w * 0.22;
  door_(kit, W, [doorX, 0, zg], PAL.door[v % 3], beamC, stoneGround);
  const gx = -doorX * 1.25;
  if (v % 3 === 0) window_(kit, fairy, W, [gx, 1.7, zg], 1.6, 1.3, { lit: true, v: 2, shutter: shutC, beam: beamC, lod, r, noShutters: true, mullions: 3 });
  else window_(kit, fairy, W, [gx, 1.75, zg], 0.9, 1.1, { lit: r() < 0.7, v: Math.floor(r() * 3), shutter: shutC, beam: beamC, lod, r });

  // ---------------- roof
  const ov = 0.55;
  const RW = (eaveFront ? (w + 0.3 * floors) : (d + 0.4 * floors)) + ov * 2; // span across the slopes
  const RL = (eaveFront ? (d + 0.4 * floors) : (w + 0.3 * floors)) + ov * 2; // length along the ridge
  const rise = RW * (0.42 + r() * 0.14);
  const slope = Math.atan2(rise, RW / 2), slabL = Math.hypot(rise, RW / 2) + 0.15;
  const roofM = M.roof({ repeat: [Math.max(1, Math.round(RL / 2)), Math.max(1, Math.round(slabL / 2))], color: roofC });
  const zc = floorsInfo[floorsInfo.length - 1].zc;
  const roofG = new THREE.Group(); roofG.position.set(0, eaveY, zc); if (eaveFront) roofG.rotation.y = Math.PI / 2; g.add(roofG);
  // in roofG space: ridge along Z, slopes face ±X. For eaveFront the +X slope faces the square (+Z of house).
  roofG.updateMatrix(); const RGm = new THREE.Matrix4().multiplyMatrices(W, roofG.matrix);
  for (const s of [-1, 1]) {
    const slab = new THREE.Mesh(new THREE.BoxGeometry(slabL, 0.2, RL), roofM);
    slab.position.set(s * RW / 4, rise / 2, 0); slab.rotation.z = -s * slope; slab.castShadow = true; slab.receiveShadow = true; roofG.add(slab);
    // snow blanket on the slope (rounded, leaves the lowest shingle rows visible) + soft lip over the eave
    const sn = new THREE.Mesh(rbox(slabL * 0.86, 0.26, RL - 0.12, 0.12, 2), M.snow({ repeat: [2, 2] }));
    sn.position.set(s * (RW / 4 - Math.cos(slope) * slabL * 0.06) , rise / 2 + 0.2 + Math.sin(slope) * slabL * 0.06, 0); sn.rotation.z = -s * slope; sn.castShadow = false; sn.receiveShadow = true; roofG.add(sn);
    // lowest rows of shingles (modelled) along the eave
    const ex = s * (RW / 2 - 0.05), ey = 0.02;
    const dirDown = new THREE.Vector3(s * Math.cos(slope), -Math.sin(slope), 0);
    if (lod === 0) for (let row = 0; row < 3; row++) for (let zz = -RL / 2 + 0.17; zz < RL / 2 - 0.1; zz += 0.34) {
      const up = 0.28 * row + 0.15;
      const px = ex - dirDown.x * up, py = ey - dirDown.y * up + 0.11;
      kit.add('shingle', RGm, [px, py, zz + (row % 2) * 0.17], [0, 0, -s * slope], [0.42, 0.045, 0.32], shade(roofC, 0.8 + 0.4 * r()));
    }
    // eave snow lip + icicles
    const lipX = s * (RW / 2 - slabL * 0.07 * Math.cos(slope)), lipY = 0.25 + slabL * 0.07 * Math.sin(slope) * 0;
    kit.add('snow', RGm, [lipX - s * 0.1, lipY + 0.12, 0], [0, 0, 0], [0.42, 0.3, RL - 0.2]);
    if (lod === 0 || s === 1) for (let zz = -RL / 2 + 0.2; zz < RL / 2 - 0.2; zz += 0.18 + r() * 0.25) {
      const L = 0.12 + r() * (r() < 0.2 ? 0.55 : 0.25);
      kit.add('icicle', RGm, [s * (RW / 2 - 0.02), 0.02, zz], [0, 0, 0], [0.06 + r() * 0.03, L, 0.06]);
    }
    // fascia board along the eave
    kit.bar('beam', RGm, [s * (RW / 2 - 0.02), -0.06, -RL / 2], [s * (RW / 2 - 0.02), -0.06, RL / 2], 0.1, 0.22, beamC);
    // fairy lights along the visible eave
    if (eaveFront && s === 1 && fairy && lod === 0) {
      const a = new THREE.Vector3(RW / 2 + 0.05, -0.12, -RL / 2 + 0.3).applyMatrix4(RGm), b = new THREE.Vector3(RW / 2 + 0.05, -0.12, RL / 2 - 0.3).applyMatrix4(RGm);
      // scalloped drape
      const pts = []; const n = 6;
      for (let i = 0; i < n; i++) { const A = a.clone().lerp(b, i / n), B = a.clone().lerp(b, (i + 1) / n); pts.push(...catenary(A.toArray(), B.toArray(), 0.22, 6).slice(i ? 1 : 0)); }
      fairy.line(pts, 0.3);
    }
  }
  // ridge cap + ridge snow
  kit.add('snow', RGm, [0, rise + 0.22, 0], [0, 0, 0], [0.6, 0.32, RL - 0.1]);
  // gables (both ends) with timber cross + bargeboards
  const sh = new THREE.Shape(); sh.moveTo(-RW / 2 + ov, 0); sh.lineTo(RW / 2 - ov, 0); sh.lineTo(0, rise - 0.15); sh.closePath();
  const gabGeo = new THREE.ShapeGeometry(sh);
  for (const s of [-1, 1]) {
    const gm = new THREE.Mesh(gabGeo, M.plaster({ color: plasterC, repeat: [1, 1] })); gm.position.set(0, 0, s * (RL / 2 - ov + 0.02)); if (s < 0) gm.rotation.y = Math.PI; gm.castShadow = true; roofG.add(gm);
    const zz = s * (RL / 2 - ov + 0.07);
    kit.bar('beam', RGm, [0, 0.05, zz], [0, rise - 0.3, zz], 0.16, 0.1, beamC);
    kit.bar('beam', RGm, [-RW / 2 + ov + 0.3, 0.12, zz], [RW / 2 - ov - 0.3, 0.12, zz], 0.14, 0.1, beamC);
    for (const t of [-1, 1]) kit.bar('beam', RGm, [t * (RW / 2 - ov - 0.4), 0.2, zz], [0, rise * 0.6, zz], 0.12, 0.1, beamC);
    // bargeboards along the gable edges at the overhang
    const zb = s * (RL / 2 - 0.02);
    for (const t of [-1, 1]) kit.bar('beam', RGm, [t * (RW / 2), 0.1, zb], [0, rise + 0.15, zb], 0.12, 0.16, beamC);
    // round attic window
    const wM = new THREE.Matrix4().multiplyMatrices(RGm, new THREE.Matrix4().makeRotationY(s < 0 ? Math.PI : 0));
    window_(kit, null, wM, [0, rise * 0.38, RL / 2 - ov + 0.06], 0.55, 0.6, { lit: r() < 0.6, v: 1, beam: beamC, lod: 1, r, noShutters: true });
  }
  // dormer on the front slope (eave-front houses)
  if (eaveFront && lod === 0 && r() < 0.6) {
    const dz = (r() - 0.5) * RL * 0.3;
    const dx = RW / 2 * 0.45, dy = rise * 0.55 - 0.1;
    const dg = new THREE.Group(); dg.position.set(dx, dy, dz); roofG.add(dg);
    const dw = 1.4;
    const box = new THREE.Mesh(new THREE.BoxGeometry(1.2, 1.3, dw), M.plaster({ color: plasterC })); box.position.set(0.1, 0.55, 0); box.castShadow = true; dg.add(box);
    const dsh = new THREE.Shape(); dsh.moveTo(-dw / 2 - 0.15, 0); dsh.lineTo(dw / 2 + 0.15, 0); dsh.lineTo(0, 0.7); dsh.closePath();
    const dr = new THREE.Mesh(new THREE.ExtrudeGeometry(dsh, { depth: 1.6, bevelEnabled: false }), roofM); dr.rotation.y = Math.PI / 2; dr.position.set(-0.75, 1.2, 0); dg.add(dr);
    dg.updateMatrix(); const DGm = new THREE.Matrix4().multiplyMatrices(RGm, dg.matrix);
    kit.add('snow', DGm, [0.05, 1.82, 0], [0, 0, 0], [1.7, 0.3, 0.55]);
    window_(kit, null, new THREE.Matrix4().multiplyMatrices(DGm, new THREE.Matrix4().makeRotationY(Math.PI / 2)), [0, 0.55, 0.72], 0.6, 0.75, { lit: true, v: 0, beam: beamC, lod: 1, r, noShutters: true });
  }
  // chimney
  let chimneyTop = null;
  if (r() < 0.85) {
    const cx = (r() - 0.5) * RW * 0.4, cz = (r() - 0.5) * RL * 0.5;
    const chH = rise + 1.6;
    const ch = new THREE.Mesh(new THREE.BoxGeometry(0.8, chH, 0.8), M.stone({ repeat: [1, 2], color: PAL.stone[(v + 2) % 3] })); ch.position.set(cx, chH / 2 - 0.2, cz); ch.castShadow = true; roofG.add(ch);
    kit.add('stoneBlock', RGm, [cx, chH - 0.12, cz], [0, 0, 0], [1.0, 0.16, 1.0], PAL.stone[0]);
    kit.add('snow', RGm, [cx, chH + 0.02, cz], [0, 0, 0], [1.0, 0.2, 1.0]);
    chimneyTop = new THREE.Vector3(cx, chH + 0.2, cz).applyMatrix4(RGm);
  }
  // snow drift against the front wall + corners
  kit.add('snow', W, [0, 0.02, d / 2 + 0.45], [0, 0, 0], [w * 0.95, 0.42, 0.9]);
  for (const s of [-1, 1]) kit.add('snow', W, [s * (w / 2 + 0.2), 0.05, d / 2 + 0.2], [0, 0.4 * s, 0], [1.1, 0.55, 1.2]);

  // world-space anchors for fairy-light strings between houses
  const fl = floorsInfo[floorsInfo.length - 1];
  const corners = [new THREE.Vector3(-fl.W / 2, eaveY - 0.35, fl.zc + fl.D / 2 + 0.1).applyMatrix4(W), new THREE.Vector3(fl.W / 2, eaveY - 0.35, fl.zc + fl.D / 2 + 0.1).applyMatrix4(W)];
  const frontMid = new THREE.Vector3(0, eaveY - 0.6, fl.zc + fl.D / 2 + 0.1).applyMatrix4(W);
  g.userData = { w, d, height: eaveY + rise, eave: eaveY, chimneyTop, corners, frontMid };
  return g;
}

function window_(kit, fairy, parent, [cx, cy, cz], ww, wh, { lit = true, v = 0, shutter = '#3e6650', beam = '#4a3122', lod = 0, r, noShutters = false, mullions = 1 } = {}) {
  const z = cz;
  kit.add(lit ? 'glassLit' + v : 'glassDark', parent, [cx, cy, z + 0.01], [0, 0, 0], [ww, wh, 1]);
  const ft = 0.1, fd = 0.14;
  kit.bar('frame', parent, [cx - ww / 2 - ft / 2, cy - wh / 2 - ft, z + 0.05], [cx - ww / 2 - ft / 2, cy + wh / 2 + ft, z + 0.05], ft, fd, beam);
  kit.bar('frame', parent, [cx + ww / 2 + ft / 2, cy - wh / 2 - ft, z + 0.05], [cx + ww / 2 + ft / 2, cy + wh / 2 + ft, z + 0.05], ft, fd, beam);
  kit.bar('frame', parent, [cx - ww / 2 - ft, cy + wh / 2 + ft / 2, z + 0.05], [cx + ww / 2 + ft, cy + wh / 2 + ft / 2, z + 0.05], ft * 1.4, fd, beam);
  // mullions
  for (let i = 1; i <= mullions; i++) { const x = cx - ww / 2 + (i * ww) / (mullions + 1); kit.bar('frame', parent, [x, cy - wh / 2, z + 0.04], [x, cy + wh / 2, z + 0.04], 0.045, 0.06, beam); }
  kit.bar('frame', parent, [cx - ww / 2, cy + wh * 0.12, z + 0.04], [cx + ww / 2, cy + wh * 0.12, z + 0.04], 0.045, 0.06, beam);
  // sill + snow on it
  kit.bar('frame', parent, [cx - ww / 2 - 0.2, cy - wh / 2 - ft / 2, z + 0.1], [cx + ww / 2 + 0.2, cy - wh / 2 - ft / 2, z + 0.1], 0.09, 0.24, beam);
  kit.add('snow', parent, [cx, cy - wh / 2 - 0.0, z + 0.12], [0, 0, 0], [ww + 0.32, 0.1, 0.24]);
  if (!noShutters && lod === 0) for (const s of [-1, 1]) {
    const sx = cx + s * (ww / 2 + ft + ww * 0.25);
    kit.add('plank', parent, [sx, cy, z + 0.06 + 0.05], [0, s * 0.18, 0], [ww * 0.48, wh + 0.1, 0.05], shade(shutter, 1.6));
    kit.add('snow', parent, [sx, cy + wh / 2 + 0.09, z + 0.11], [0, 0, 0], [ww * 0.5, 0.07, 0.1]);
  }
}

function door_(kit, parent, [cx, cy, cz], doorC, beamC, stone) {
  const dw = 1.15, dh = 2.15;
  // planks
  for (let i = 0; i < 5; i++) kit.add('plank', parent, [cx - dw / 2 + dw / 10 + (i * dw) / 5, cy + 0.55 + dh / 2, cz + 0.05], [0, 0, 0], [dw / 5 - 0.01, dh, 0.09], shade(doorC, 0.85 + (i % 2) * 0.2));
  // iron straps + ring
  for (const y of [0.85, 2.15]) kit.bar('iron', parent, [cx - dw / 2 + 0.05, cy + y, cz + 0.11], [cx + dw * 0.3, cy + y, cz + 0.11], 0.07, 0.025);
  kit.add('hoop', parent, [cx + dw * 0.33, cy + 1.6, cz + 0.13], [0, 0, 0], [0.16, 0.16, 0.16]);
  // frame + lintel
  const fc = stone ? 'stoneBar' : 'beam';
  kit.bar(fc, parent, [cx - dw / 2 - 0.1, cy + 0.5, cz + 0.08], [cx - dw / 2 - 0.1, cy + 0.55 + dh + 0.15, cz + 0.08], 0.2, 0.2, stone ? null : beamC);
  kit.bar(fc, parent, [cx + dw / 2 + 0.1, cy + 0.5, cz + 0.08], [cx + dw / 2 + 0.1, cy + 0.55 + dh + 0.15, cz + 0.08], 0.2, 0.2, stone ? null : beamC);
  kit.bar(fc, parent, [cx - dw / 2 - 0.25, cy + 0.55 + dh + 0.12, cz + 0.1], [cx + dw / 2 + 0.25, cy + 0.55 + dh + 0.12, cz + 0.1], 0.24, 0.24, stone ? null : beamC);
  kit.add('snow', parent, [cx, cy + 0.55 + dh + 0.28, cz + 0.12], [0, 0, 0], [dw + 0.5, 0.12, 0.26]);
  // step
  kit.add('stoneBlock', parent, [cx, 0.2, cz + 0.35], [0, 0, 0], [dw + 0.6, 0.4, 0.7], '#8a8490');
}

// ------------------------------------------------------------------ market stall
/** Wooden market stall (3.4 wide) at place {x,z,yaw} facing local +Z. Returns { group, front (world Vector3) }. */
export function buildStall(kit, fairy, place, seed = 1) {
  const r = makeRng(hash('stall' + seed));
  const g = new THREE.Group(); g.position.set(place.x, 0, place.z); g.rotation.y = place.yaw; g.updateMatrix();
  const W = g.matrix;
  const SW = 3.4, SD = 1.9, H = 2.55;
  const wood = M.planks({ color: 0xc89a70, repeat: [2, 1] }), woodV = M.planks({ color: 0xb88a60, repeat: [3, 1] });
  const add = (geo, mm, pos, rot = [0, 0, 0], cast = true) => { const me = new THREE.Mesh(geo, mm); me.position.set(...pos); me.rotation.set(...rot); me.castShadow = cast; me.receiveShadow = true; g.add(me); return me; };
  add(new THREE.BoxGeometry(SW, 0.14, SD), wood, [0, 0.07, 0]);
  add(new THREE.BoxGeometry(SW, H, 0.08), woodV, [0, H / 2, -SD / 2 + 0.04]);
  for (const s of [-1, 1]) add(new THREE.BoxGeometry(0.08, H, SD), woodV, [s * (SW / 2 - 0.04), H / 2, 0]);
  add(new THREE.BoxGeometry(SW - 0.1, 1.0, 0.08), woodV, [0, 0.55, SD / 2 - 0.1]);              // counter front
  add(new THREE.BoxGeometry(SW + 0.2, 0.07, 0.55), M.planks({ color: 0xe0b88c, repeat: [3, 1] }), [0, 1.08, SD / 2 - 0.12]); // counter top
  for (const y of [1.55, 2.0]) add(new THREE.BoxGeometry(SW - 0.2, 0.05, 0.3), wood, [0, y, -SD / 2 + 0.22], [0, 0, 0], false); // shelves
  for (const s of [-1, 1]) kit.bar('beam', W, [s * (SW / 2 - 0.05), 0, SD / 2 - 0.05], [s * (SW / 2 - 0.05), H + 0.25, SD / 2 - 0.05], 0.14, 0.14, '#5a3c26');
  // roof sloping back, overhanging the front; snow blanket + lip + icicles
  const roofM = M.planks({ color: 0x7a5a40, repeat: [4, 1] });
  add(new THREE.BoxGeometry(SW + 0.5, 0.1, SD + 0.9), roofM, [0, H + 0.3, 0.25], [-0.16, 0, 0]);
  const sn = add(rbox(SW + 0.4, 0.22, SD + 0.75, 0.1, 2), M.snow({ repeat: [2, 1] }), [0, H + 0.45, 0.22], [-0.16, 0, 0], false);
  kit.add('snow', W, [0, H + 0.46, SD / 2 + 0.68], [0, 0, 0], [SW + 0.45, 0.24, 0.3]);
  for (let x = -SW / 2; x < SW / 2; x += 0.16 + r() * 0.2) kit.add('icicle', W, [x, H + 0.4, SD / 2 + 0.7], [0, 0, 0], [0.05, 0.1 + r() * 0.25, 0.05]);
  // fascia + garland with ornaments
  kit.bar('beam', W, [-SW / 2 - 0.2, H + 0.28, SD / 2 + 0.68], [SW / 2 + 0.2, H + 0.28, SD / 2 + 0.68], 0.22, 0.06, '#5a3c26');
  for (let x = -SW / 2 - 0.1; x < SW / 2 + 0.1; x += 0.11) {
    kit.add('green', W, [x, H + 0.2 + (r() - 0.5) * 0.05, SD / 2 + 0.73], [r() * 3, r() * 3, r() * 3], [0.16, 0.12, 0.12], r() < 0.5 ? '#1e4a2a' : '#2a5a32');
    if (r() < 0.22) kit.add('ornament', W, [x, H + 0.08, SD / 2 + 0.78], [0, 0, 0], 0.08, r() < 0.6 ? '#c0202a' : '#d8a840');
  }
  for (const s of [-1, 1]) for (let y = 0.2; y < H; y += 0.12) kit.add('green', W, [s * (SW / 2 + 0.02), y, SD / 2 - 0.02], [r() * 3, r() * 3, r() * 3], [0.12, 0.14, 0.12], '#24502c');
  // fairy lights: scalloped along the eave and the counter
  if (fairy) {
    const A = new THREE.Vector3(-SW / 2, H + 0.12, SD / 2 + 0.75).applyMatrix4(W), B = new THREE.Vector3(SW / 2, H + 0.12, SD / 2 + 0.75).applyMatrix4(W);
    const pts = []; const n = 5;
    for (let i = 0; i < n; i++) { const a = A.clone().lerp(B, i / n), b = A.clone().lerp(B, (i + 1) / n); pts.push(...catenary(a.toArray(), b.toArray(), 0.12, 6).slice(i ? 1 : 0)); }
    fairy.line(pts, 0.16);
    const C = new THREE.Vector3(-SW / 2, 1.04, SD / 2 + 0.17).applyMatrix4(W), D = new THREE.Vector3(SW / 2, 1.04, SD / 2 + 0.17).applyMatrix4(W);
    const p2 = []; for (let i = 0; i < 6; i++) { const a = C.clone().lerp(D, i / 6), b = C.clone().lerp(D, (i + 1) / 6); p2.push(...catenary(a.toArray(), b.toArray(), 0.1, 6).slice(i ? 1 : 0)); }
    fairy.line(p2, 0.14);
    // inner string under the roof (lights the wares)
    const E = new THREE.Vector3(-SW / 2 + 0.2, H - 0.05, 0.1).applyMatrix4(W), F = new THREE.Vector3(SW / 2 - 0.2, H - 0.05, 0.1).applyMatrix4(W);
    fairy.catenary(E.toArray(), F.toArray(), 0.25, 0.2);
  }
  // wares on the counter
  const cy = 1.115, cz = SD / 2 - 0.12;
  const giftC = ['#c0202a', '#1e6a38', '#d8b048', '#a01822'];
  // two big gift stacks
  kit.add('gift', W, [-1.1, cy + 0.2, cz - 0.05], [0, 0.1, 0], [0.55, 0.4, 0.38], giftC[seed % 4]);
  kit.add('gift', W, [-1.05, cy + 0.52, cz - 0.05], [0, -0.15, 0], [0.42, 0.26, 0.3], giftC[(seed + 1) % 4]);
  kit.add('gift', W, [1.15, cy + 0.27, cz - 0.08], [0, 0.2, 0], [0.38, 0.54, 0.3], giftC[(seed + 2) % 4]);
  for (const [x, y, z, sx, sy, sz] of [[-1.1, cy + 0.2, cz + 0.145, 0.07, 0.41, 0.012], [-1.1, cy + 0.2, cz - 0.05, 0.56, 0.06, 0.39], [1.15, cy + 0.27, cz + 0.07, 0.07, 0.55, 0.012]]) kit.add('gift', W, [x, y, z], [0, 0, 0], [sx, sy, sz], '#f0d070');
  // jars with cloth caps, mugs
  for (let i = 0; i < 4; i++) { const x = -0.45 + i * 0.17; kit.add('cyl', W, [x, cy + 0.08, cz], [0, 0, 0], [0.12, 0.15, 0.12], '#5a2010'); kit.add('cyl', W, [x, cy + 0.17, cz], [0, 0, 0], [0.15, 0.04, 0.15], i % 2 ? '#e8e0d0' : '#c02a30'); }
  for (let i = 0; i < 4; i++) kit.add('cyl', W, [0.35 + i * 0.15, cy + 0.065, cz + 0.04], [0, 0, 0], [0.1, 0.13, 0.1], ['#c0202a', '#f0ece0', '#1e6a38', '#c0202a'][i]);
  // shelves stocked
  for (const sy of [1.6, 2.05]) for (let x = -SW / 2 + 0.3; x < SW / 2 - 0.25; x += 0.17 + r() * 0.05) {
    const kind = r();
    if (kind < 0.45) kit.add('cyl', W, [x, sy + 0.07, -SD / 2 + 0.22], [0, 0, 0], [0.1, 0.13, 0.1], ['#c0202a', '#f0ece0', '#1e6a38', '#d8a840', '#3a5aa0'][Math.floor(r() * 5)]);
    else if (kind < 0.75) kit.add('gift', W, [x, sy + 0.08, -SD / 2 + 0.22], [0, r() - 0.5, 0], [0.14, 0.14, 0.14], giftC[Math.floor(r() * 4)]);
    else kit.add('cloth', W, [x, sy + 0.06, -SD / 2 + 0.22], [0, 0, 0], [0.2, 0.11, 0.13], '#b0783e'); // loaves
  }
  // hanging hearts under the eave
  for (let x = -SW / 2 + 0.4; x < SW / 2 - 0.3; x += 0.45) { kit.add('gift', W, [x, H - 0.3, SD / 2 + 0.3], [0, 0, Math.PI / 4], [0.14, 0.14, 0.02], '#b8282a'); }
  // a warm glow inside (no real light)
  const glowM = new THREE.Mesh(planeGeo(), new THREE.MeshBasicMaterial({ color: new THREE.Color(0.55, 0.32, 0.14), transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, map: glowTex() }));
  glowM.position.set(0, 1.8, -SD / 2 + 0.1); glowM.scale.set(3.6, 2.4, 1); g.add(glowM);
  const front = new THREE.Vector3(0, 0, SD / 2 + 1.6).applyMatrix4(W);
  return { group: g, front };
}

// ------------------------------------------------------------------ props: barrel, crate, sack, bench, fence, well
export function barrel(kit, x, z, yaw = 0, s = 1) {
  kit.add('barrel', null, [x, 0.48 * s, z], [0, yaw, 0], [0.9 * s, 0.96 * s, 0.9 * s], '#a07a54');
  for (const y of [0.18, 0.78]) kit.add('hoop', null, [x, y * s, z], [Math.PI / 2, 0, 0], [0.92 * s, 0.92 * s, 0.6 * s]);
  kit.add('snow', null, [x, 0.98 * s, z], [0, yaw, 0], [0.78 * s, 0.12, 0.78 * s]);
}
export function crate(kit, x, z, yaw = 0, s = 0.6, y = 0, snow = true) {
  kit.add('crate', null, [x, y + s / 2, z], [0, yaw, 0], [s, s, s], '#9a7450');
  if (snow) kit.add('snow', null, [x, y + s + 0.03, z], [0, yaw, 0], [s * 0.95, 0.1, s * 0.95]);
}
export function sack(kit, x, z, yaw = 0) { kit.add('cloth', null, [x, 0.26, z], [0.1, yaw, 0.05], [0.5, 0.55, 0.42], '#b89a70'); kit.add('snow', null, [x, 0.52, z], [0, yaw, 0], [0.34, 0.08, 0.3]); }
export function bench(kit, x, z, yaw = 0) {
  const P = new THREE.Matrix4().compose(new THREE.Vector3(x, 0, z), new THREE.Quaternion().setFromAxisAngle(UP, yaw), new THREE.Vector3(1, 1, 1));
  kit.add('plank', P, [0, 0.45, 0], [0, 0, 0], [1.8, 0.07, 0.42], '#7a5a3a');
  for (const s of [-1, 1]) kit.add('plank', P, [s * 0.7, 0.22, 0], [0, 0, 0], [0.08, 0.44, 0.36], '#5a3c26');
  kit.add('snow', P, [0, 0.52, 0], [0, 0, 0], [1.72, 0.1, 0.38]);
}
export function fence(kit, fairy, a, b, { posts = 5 } = {}) {
  const A = new THREE.Vector3(...a), B = new THREE.Vector3(...b);
  for (let i = 0; i < posts; i++) {
    const p = A.clone().lerp(B, i / (posts - 1));
    kit.bar('beam', null, [p.x, 0, p.z], [p.x, 1.05, p.z], 0.13, 0.13, '#e9e4dc');
    kit.add('snow', null, [p.x, 1.1, p.z], [0, 0, 0], [0.18, 0.1, 0.18]);
  }
  for (const y of [0.45, 0.88]) {
    kit.bar('beam', null, [A.x, y, A.z], [B.x, y, B.z], 0.1, 0.07, '#e9e4dc');
    const mid = A.clone().lerp(B, 0.5), len = A.distanceTo(B);
    kit.add('snow', null, [mid.x, y + 0.07, mid.z], [0, Math.atan2(B.x - A.x, B.z - A.z), 0], [0.12, 0.07, len]);
  }
  if (fairy) { const pts = []; for (let i = 0; i < posts - 1; i++) { const p = A.clone().lerp(B, i / (posts - 1)), q = A.clone().lerp(B, (i + 1) / (posts - 1)); pts.push(...catenary([p.x, 0.98, p.z], [q.x, 0.98, q.z], 0.18, 6).slice(i ? 1 : 0)); } fairy.line(pts, 0.2); }
}
export function well(group, kit, x, z) {
  const g = new THREE.Group(); g.position.set(x, 0, z); group.add(g);
  const st = M.stone({ repeat: [4, 1], color: '#8f8a97' });
  const ring = new THREE.Mesh(new THREE.CylinderGeometry(1.3, 1.4, 0.8, 20, 1, true), st); ring.position.y = 0.4; ring.castShadow = true; ring.receiveShadow = true; g.add(ring);
  const ice = new THREE.Mesh(new THREE.CircleGeometry(1.25, 24), new THREE.MeshStandardMaterial({ color: 0x9fb8d8, roughness: 0.08, metalness: 0.1 })); ice.rotation.x = -Math.PI / 2; ice.position.y = 0.55; g.add(ice);
  const rim = new THREE.Mesh(new THREE.TorusGeometry(1.33, 0.14, 6, 24), st); rim.rotation.x = Math.PI / 2; rim.position.y = 0.82; rim.castShadow = true; g.add(rim);
  const sr = new THREE.Mesh(new THREE.TorusGeometry(1.33, 0.13, 6, 28), M.snow({})); sr.rotation.x = Math.PI / 2; sr.scale.z = 0.7; sr.position.y = 0.93; g.add(sr);
  for (const s of [-1, 1]) kit.bar('beam', null, [x + s * 1.2, 0.8, z], [x + s * 1.2, 2.6, z], 0.16, 0.16, '#5a3c26');
  kit.bar('beam', null, [x - 1.35, 2.5, z], [x + 1.35, 2.5, z], 0.14, 0.14, '#5a3c26');
  const roof = new THREE.Mesh(new THREE.ConeGeometry(1.7, 0.9, 4), M.roof({ color: '#4f5a74' })); roof.rotation.y = Math.PI / 4; roof.position.y = 3.0; roof.castShadow = true; g.add(roof);
  const rs = new THREE.Mesh(new THREE.ConeGeometry(1.6, 0.75, 4), M.snow({})); rs.rotation.y = Math.PI / 4; rs.position.y = 3.12; g.add(rs);
  kit.add('cyl', null, [x, 1.6, z], [0, 0, 0], [0.32, 0.36, 0.32], '#6a4a30');
  return g;
}

// ------------------------------------------------------------------ soft snow pillows on boughs / roots
/** Rounded settled snow on the upward-facing tops of curved branch/root centre-lines (tree.paths). */
export function snowPillows(kit, paths, { parent = null, rootClear = 7.2 } = {}) {
  if (!kit.parts.has('snowSoft')) {
    const m = M.snow({ repeat: [1, 1] }).clone(); m.color = new THREE.Color('#bcc6dc'); m.roughness = 0.8;
    kit.def('snowSoft', lumpGeo(), m);
  }
  const X = new THREE.Vector3(), Y = new THREE.Vector3(), Z = new THREE.Vector3(), mm = new THREE.Matrix4();
  const stripM = (() => { const m = M.snow({ repeat: [1, 1] }).clone(); m.color = new THREE.Color('#8e98b2'); m.roughness = 0.85; return m; })();
  for (const P of paths) {
    const curve = new THREE.CatmullRomCurve3(P.pts);
    if (P.root) { // one smooth continuous strip on the root top, only well away from the trunk/dais close-up area
      if (!parent) continue;
      const S = 48, pts = [], rad = [];
      for (let i = 0; i <= S; i++) {
        const u = i / S, p = curve.getPointAt(u);
        if (Math.hypot(p.x, p.z) < rootClear || p.y < 0.08) continue;
        const rr = lerp(P.r0, P.r1, Math.pow(u, 0.8));
        pts.push(p.clone().add(new THREE.Vector3(0, rr * 0.78, 0))); rad.push(rr);
      }
      if (pts.length < 4) continue;
      const c2 = new THREE.CatmullRomCurve3(pts), n = pts.length - 1, radial = 8;
      const geo = new THREE.TubeGeometry(c2, n, 1, radial, false), pa = geo.attributes.position, v = new THREE.Vector3();
      for (let i = 0; i <= n; i++) {
        const c = c2.getPointAt(i / n), k = Math.min(1, Math.sin(Math.PI * i / n) * 2.5); // soft tapered ends
        for (let j = 0; j <= radial; j++) {
          const idx = i * (radial + 1) + j; v.fromBufferAttribute(pa, idx).sub(c);
          v.x *= rad[i] * 0.5 * k; v.z *= rad[i] * 0.5 * k; v.y *= rad[i] * 0.16 * k; // flat, narrow
          v.add(c); pa.setXYZ(idx, v.x, v.y, v.z);
        }
      }
      geo.computeVertexNormals();
      const me = new THREE.Mesh(geo, stripM); me.receiveShadow = true; parent.add(me);
      continue;
    }
    const L = curve.getLength(), n = Math.max(4, Math.floor(L / 0.28));
    for (let i = 1; i < n; i++) {
      const u = i / n;
      const p = curve.getPointAt(u), tg = curve.getTangentAt(u);
      if (Math.abs(tg.y) > 0.62) continue;                    // too steep: snow slides off
      const rr = lerp(P.r0, P.r1, Math.pow(u, 0.8));
      const ends = Math.min(1, Math.sin(Math.PI * u) * 2.2);  // tapered soft ends
      X.copy(tg).normalize(); Y.set(0, 1, 0).addScaledVector(X, -X.y).normalize(); Z.crossVectors(X, Y);
      const len = 0.7, wid = rr * 1.45 * ends, hgt = Math.max(0.06, rr * 0.26 * ends);
      mm.makeBasis(X, Y, Z).scale(new THREE.Vector3(len, hgt, Math.max(0.12, wid))).setPosition(p.x, p.y + rr * 0.8, p.z);
      kit.parts.get('snowSoft').m.push(mm.clone()); kit.parts.get('snowSoft').c.push(null);
    }
  }
}

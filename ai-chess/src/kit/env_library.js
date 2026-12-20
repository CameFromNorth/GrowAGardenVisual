// Library set: dark timber room in block-game style (16-px pixel textures per 0.96 m block, NearestFilter),
// tall bookshelf units full of instanced pixel books, log pillars, gold-framed chess paintings, wall lanterns +
// ceiling amber lamp blocks with warm glow, a wooden table with two high-backed chairs, haze and dust.
//
//   const lib = buildLibrary(ctx, { scene, mood: 'warm' });      per frame: lib.update(t) (after optional lib.setMood)
//   moods: warm (0–8 s amber), green (ChatGPT), purple (Gemini), gold (Claude), blue (cold/Grok), neutral
//   lib.setMood(name | {from, to, k})   colours/intensities of fill lights, hemi, fog, books tint (no recompiles)
//   lib.post(mood?) -> recommended ctx.post overrides for the mood (grade/bloom)
// Coordinates (metres, Y up): room x,z ∈ [-3.84, 3.84], floor y=0, ceiling y=4.32. Table centre (0, TABLE.top, 0).
// Seats: TABLE.seats.W at x=+0.95 facing -X (white side), TABLE.seats.B at x=-0.95 facing +X. Board centre on the table.
import * as THREE from 'three';
import { makeRng, hash01, noise1, clamp, lerp } from './core.js';
import { noiseRect, rgb, toCss, shadeC } from './pixel.js';
import { SIT_DROP } from './blockchar.js';
import { hazeCone, dustMotes } from './weather.js';

export const BLOCK = 0.96;
export const ROOM = { half: 3.84, height: 4.32 };
export const TABLE = {
  top: 0.92, size: [1.9, 2.1], // x, z (wide enough that seated forearms rest between body and board)
  seatTop: 0.52,
  seats: {
    W: { x: 1.15, z: 0, yaw: -Math.PI / 2 }, // white player: sits at +X, faces -X
    B: { x: -1.15, z: 0, yaw: Math.PI / 2 },
  },
  boardCenter: new THREE.Vector3(0, 0.92, 0),
};
/** seat a character: TABLE seat 'W' | 'B' (optional dx/dz nudges) */
export function seatChar(ch, seat = 'W', { dx = 0, dz = 0 } = {}) {
  const s = TABLE.seats[seat];
  return ch.place(s.x + dx, s.z + dz, s.yaw, TABLE.seatTop - SIT_DROP * (ch.spec.scale || 1));
}

// ------------------------------------------------------------------ pixel textures (our own, 16×16 per block)
function pixTex(key, w, h, draw, { repeat } = {}) {
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  const g = c.getContext('2d'); draw(g, w, h);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace; t.magFilter = THREE.NearestFilter; t.minFilter = THREE.NearestMipmapLinearFilter;
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 8;
  if (repeat) t.repeat.set(...repeat);
  return t;
}
/** planks: 4 boards per block, seams, end joints, grain streaks */
function planksTex(base = '#4a2e1f', seed = 1, vertical = false) {
  return pixTex('planks' + base + seed + vertical, 16, 16, (g) => {
    const rng = makeRng(seed);
    for (let b = 0; b < 4; b++) {
      const k = 0.9 + rng() * 0.2;
      noiseRect(g, 0, b * 4, 16, 4, shadeC(base, k), { amt: 0.07, seed: seed * 10 + b });
      g.fillStyle = shadeC(base, 0.55); g.fillRect(0, b * 4 + 3, 16, 1);                 // seam
      const j = Math.floor(rng() * 12) + 2; g.fillRect(j, b * 4, 1, 3);                  // end joint
      g.fillStyle = shadeC(base, 1.18); g.fillRect(Math.floor(rng() * 10), b * 4 + 1, 3 + Math.floor(rng() * 3), 1); // grain highlight
      g.fillStyle = shadeC(base, 0.8); g.fillRect(Math.floor(rng() * 12), b * 4 + 2, 2 + Math.floor(rng() * 3), 1);
    }
    if (vertical) { const d = g.getImageData(0, 0, 16, 16); const o = g.createImageData(16, 16); for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) for (let k = 0; k < 4; k++) o.data[(y * 16 + x) * 4 + k] = d.data[(x * 16 + y) * 4 + k]; g.putImageData(o, 0, 0); }
  });
}
function logTex(bark = '#33221a', seed = 3) {
  return pixTex('log' + bark, 16, 16, (g) => {
    noiseRect(g, 0, 0, 16, 16, bark, { amt: 0.1, seed });
    const rng = makeRng(seed);
    for (let i = 0; i < 6; i++) { g.fillStyle = shadeC(bark, 0.62); g.fillRect(Math.floor(rng() * 16), 0, 1, 16); }
    for (let i = 0; i < 5; i++) { g.fillStyle = shadeC(bark, 1.25); g.fillRect(Math.floor(rng() * 16), Math.floor(rng() * 12), 1, 4); }
  });
}
function lampTex() { // amber lamp block (own design): dark amber base with bright warm speckles
  const col = document.createElement('canvas');
  const mk = (emissive) => pixTex('lamp' + emissive, 16, 16, (g) => {
    const rng = makeRng(77);
    g.fillStyle = emissive ? '#000' : '#5a3410'; g.fillRect(0, 0, 16, 16);
    if (!emissive) noiseRect(g, 0, 0, 16, 16, '#6a4012', { amt: 0.2, seed: 9 });
    for (let i = 0; i < 34; i++) {
      const x = Math.floor(rng() * 15), y = Math.floor(rng() * 15), s = rng() < 0.4 ? 2 : 1;
      const c = ['#ffd27a', '#ffb347', '#ffe9a8', '#f59a2a'][Math.floor(rng() * 4)];
      g.fillStyle = c; g.fillRect(x, y, s, s);
    }
  });
  return { map: mk(false), emissiveMap: mk(true) };
}
function bookTex() { // grayscale spine detail, multiplied by instance colour: top/bottom bands + title block
  return pixTex('book', 4, 16, (g) => {
    noiseRect(g, 0, 0, 4, 16, '#d8d8d8', { amt: 0.06, seed: 4 });
    g.fillStyle = '#7a7a7a'; g.fillRect(0, 2, 4, 1); g.fillRect(0, 13, 4, 1);
    g.fillStyle = '#f4f0d8'; g.fillRect(1, 5, 2, 3);
    g.fillStyle = '#9a9a9a'; g.fillRect(0, 0, 4, 1); g.fillRect(0, 15, 4, 1);
  });
}
function paintingTex(seed = 1) { // dark chess-pattern painting (own): 6×8 checker with faint gold diagonal
  return pixTex('painting' + seed, 24, 32, (g) => {
    for (let y = 0; y < 8; y++) for (let x = 0; x < 6; x++) noiseRect(g, x * 4, y * 4, 4, 4, (x + y) % 2 ? '#14181a' : '#2b3332', { amt: 0.1, seed: seed + x * 9 + y });
    g.fillStyle = 'rgba(210,170,90,0.25)'; for (let i = 0; i < 24; i++) g.fillRect(i, 31 - Math.floor(i * 1.3), 1, 1);
  });
}
/** box-project UVs in block units (1 UV = 1 block) for a box mesh placed at position p, so textures line up in world */
function blockUV(geo, scale = 1 / BLOCK) {
  geo.computeBoundingBox();
  const pos = geo.attributes.position, nor = geo.attributes.normal, uv = geo.attributes.uv;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    const nx = Math.abs(nor.getX(i)), ny = Math.abs(nor.getY(i));
    if (ny > 0.5) uv.setXY(i, x * scale, z * scale);
    else if (nx > 0.5) uv.setXY(i, z * scale, y * scale);
    else uv.setXY(i, x * scale, y * scale);
  }
  uv.needsUpdate = true; return geo;
}

// ------------------------------------------------------------------ moods
export const MOODS = {
  // tuned against the reference: brighter, readable shelves; warm = muted brown (not saturated orange)
  // warm: dark neutral-brown wood with cool shadows; warmth only in the small lantern points (coordinator review 2)
  warm: { hemiSky: '#dcdce4', hemiGround: '#2c2a2e', hemi: 2.0, fill: '#b4aab0', fillI: 6, rim: '#ffe2c4', rimI: 2.6, fog: '#0b0a0b', fogD: 0.04, books: 1.15, bookTint: '#e8e8f0', lamp: 0.8, spot: '#fff3e6', spotI: 13, lantern: '#ffb35c', bg: '#080708', wood: '#b4b6c2' },
  green: { hemiSky: '#e6efe8', hemiGround: '#1a1c16', hemi: 1.1, fill: '#4dffa0', fillI: 12, rim: '#7dffc0', rimI: 3.2, fog: '#04100b', fogD: 0.04, books: 1.3, bookTint: '#a8ffc4', lamp: 0.35, spot: '#f4fff4', spotI: 18, lantern: '#c8ffd8', bg: '#030b06', wood: '#a8b8ac', lampTint: '#6dff9c', glow: '#d8ffe0', glowK: 1.4 },
  purple: { hemiSky: '#d2c9ff', hemiGround: '#120c22', hemi: 0.95, fill: '#7a6cff', fillI: 10, rim: '#b8a4ff', rimI: 4.5, fog: '#0a0716', fogD: 0.045, books: 1.25, bookTint: '#c4b6ff', lamp: 0.8, spot: '#eee4ff', spotI: 17, lantern: '#ffc070', bg: '#07050e' },
  gold: { hemiSky: '#ffe2b8', hemiGround: '#2a1a0e', hemi: 1.1, fill: '#ffb848', fillI: 6, rim: '#ffd890', rimI: 3.6, fog: '#140c05', fogD: 0.045, books: 1.3, bookTint: '#ffe8c0', lamp: 1.1, spot: '#ffe8c4', spotI: 15, lantern: '#ffc25c', bg: '#0e0803' },
  // blue (DeepSeek): cool blue-white, bright, shelves lit blue; no warm lamp points
  blue: { hemiSky: '#e2ebff', hemiGround: '#1c2640', hemi: 2.9, fill: '#7aa4ff', fillI: 20, rim: '#cfe0ff', rimI: 4.5, fog: '#0a1226', fogD: 0.035, books: 1.6, bookTint: '#5f8cff', lamp: 0.15, spot: '#eef4ff', spotI: 19, lantern: '#bcd4ff', bg: '#070c18', wood: '#a4b4e0', lampTint: '#9cc0ff', glow: '#cfe0ff', glowK: 1.6 },
  neutral: { hemiSky: '#ffe2c0', hemiGround: '#20160f', hemi: 1.0, fill: '#ffcf9a', fillI: 5, rim: '#ffffff', rimI: 3.5, fog: '#100c09', fogD: 0.04, books: 1.1, bookTint: '#ffffff', lamp: 1, spot: '#fff0dc', spotI: 16, lantern: '#ffb35c', bg: '#0a0806' },
};
const BLOOM = { bloomStrength: 0.42, bloomRadius: 0.35, bloomThreshold: 1.05 }; // screens / lanterns only, no mid-tone wash
export const MOOD_POST = {
  warm: { ...BLOOM, exposure: 1.36, vignette: 0.3, saturation: 0.8, contrast: 1.06, shadowTint: [-0.012, -0.004, 0.02], highlightTint: [0.015, 0.008, -0.008], grain: 0.02 },
  green: { ...BLOOM, exposure: 1.38, vignette: 0.32, saturation: 1.08, contrast: 1.08, shadowTint: [-0.01, 0.015, 0.005], highlightTint: [0.0, 0.02, 0.0], grain: 0.02 },
  purple: { ...BLOOM, exposure: 1.32, vignette: 0.32, saturation: 1.08, contrast: 1.06, shadowTint: [0.015, -0.005, 0.04], highlightTint: [0.02, 0.0, 0.03], grain: 0.02 },
  gold: { ...BLOOM, exposure: 1.3, vignette: 0.32, saturation: 1.05, contrast: 1.06, shadowTint: [0.015, 0.0, -0.015], highlightTint: [0.03, 0.02, -0.02], grain: 0.02 },
  blue: { ...BLOOM, exposure: 1.7, vignette: 0.22, saturation: 0.95, contrast: 1.04, shadowTint: [-0.01, 0.005, 0.045], highlightTint: [0.0, 0.01, 0.03], grain: 0.02 },
  neutral: { ...BLOOM, exposure: 1.25, vignette: 0.3 },
};
const MOOD_DEF = { wood: '#ffffff', glow: '#ffc670', glowK: 2.6, lampTint: '#ffffff' };
function moodVals(m) {
  if (typeof m === 'string') return { ...MOOD_DEF, ...(MOODS[m] || MOODS.warm) };
  const a = { ...MOOD_DEF, ...MOODS[m.from] }, b = { ...MOOD_DEF, ...MOODS[m.to] }, k = clamp(m.k);
  const o = {};
  for (const key in a) {
    if (typeof a[key] === 'number') o[key] = lerp(a[key], b[key], k);
    else { const A = rgb(a[key]), B = rgb(b[key]); o[key] = toCss(A.map((v, i) => v + (B[i] - v) * k)); }
  }
  return o;
}

// ------------------------------------------------------------------ build
/**
 * buildLibrary(ctx, { scene, mood='warm', shadows=true, books=true, dust=true, haze=true, lanternLights=4,
 *                     shadowCenter=[0,0.9,0], shadowRadius=2.2, chairs=true, table=true })
 */
export function buildLibrary(ctx, o = {}) {
  const scene = o.scene;
  const H = ROOM.half, CH = ROOM.height;
  const root = new THREE.Group(); root.name = 'library'; scene.add(root);
  const mesh = (geo, mat, { cast = false, receive = true } = {}) => { const m = new THREE.Mesh(geo, mat); m.castShadow = cast; m.receiveShadow = receive; root.add(m); return m; };

  // materials
  const M = {
    floor: new THREE.MeshStandardMaterial({ map: planksTex('#3f271b', 2), roughness: 0.62 }),
    wall: new THREE.MeshStandardMaterial({ map: planksTex('#35211a', 5), roughness: 0.85 }),
    ceil: new THREE.MeshStandardMaterial({ map: planksTex('#2a1a12', 8), roughness: 0.9 }),
    log: new THREE.MeshStandardMaterial({ map: logTex('#33221a', 3), roughness: 0.9 }),
    shelf: new THREE.MeshStandardMaterial({ map: planksTex('#4b2f1f', 11), roughness: 0.75 }),
    back: new THREE.MeshStandardMaterial({ color: '#120b08', roughness: 1 }),
    table: new THREE.MeshStandardMaterial({ map: planksTex('#7a4a2c', 21), roughness: 0.5 }),
    leather: new THREE.MeshStandardMaterial({ color: '#24130e', roughness: 0.55 }),
    gold: new THREE.MeshStandardMaterial({ color: '#e0b24e', roughness: 0.3, metalness: 1, emissive: new THREE.Color('#c08a20'), emissiveIntensity: 0.25 }),
    iron: new THREE.MeshStandardMaterial({ color: '#2a2a2e', roughness: 0.5, metalness: 0.7 }),
  };
  for (const k of ['floor', 'wall', 'ceil', 'log', 'shelf', 'table']) M[k].userData.wood = true; // mood-tinted (MOODS.wood)
  const lt = lampTex();
  M.lamp = new THREE.MeshStandardMaterial({ map: lt.map, emissiveMap: lt.emissiveMap, emissive: new THREE.Color('#ffffff'), emissiveIntensity: 2.2, roughness: 0.8 });
  M.lanternGlow = new THREE.MeshBasicMaterial({ color: new THREE.Color('#ffc670').multiplyScalar(2.6) });
  const repeatTex = (mat, rx, ry) => { const m = mat.clone(); m.map = mat.map.clone(); m.map.repeat.set(rx, ry); m.map.needsUpdate = true; return m; };

  // floor, ceiling, walls
  const S = 2 * H;
  const floor = mesh(new THREE.PlaneGeometry(S, S), repeatTex(M.floor, S / BLOCK, S / BLOCK)); floor.rotation.x = -Math.PI / 2;
  const ceil = mesh(new THREE.PlaneGeometry(S, S), repeatTex(M.ceil, S / BLOCK, S / BLOCK)); ceil.rotation.x = Math.PI / 2; ceil.position.y = CH;
  const wallMat = repeatTex(M.wall, S / BLOCK, CH / BLOCK);
  for (let i = 0; i < 4; i++) {
    const w = mesh(new THREE.PlaneGeometry(S, CH), wallMat);
    const a = i * Math.PI / 2; w.position.set(Math.sin(a) * -H, CH / 2, Math.cos(a) * -H); w.rotation.y = a;
  }
  // ceiling beams
  const beamGeo = blockUV(new THREE.BoxGeometry(S, 0.36, 0.36));
  for (const z of [-H + 0.18, -1.3, 1.3, H - 0.18]) { const b = mesh(beamGeo, M.log); b.position.set(0, CH - 0.18, z); }
  const beamGeo2 = blockUV(new THREE.BoxGeometry(0.36, 0.36, S));
  for (const x of [-H + 0.18, H - 0.18]) { const b = mesh(beamGeo2, M.log); b.position.set(x, CH - 0.18, 0); }

  // ---------------------------------------------------------- walls: pillars, bookshelf units, paintings
  const rng = makeRng(o.seed ?? 4);
  const bookPalette = ['#7c1f1f', '#9b2c24', '#1f3f7a', '#274f9c', '#1f5c34', '#2f7a43', '#5c2a6e', '#7a5a1f', '#a8792a', '#2b6f74', '#4a2b1a', '#6e1e3c', '#304060', '#8a3d16', '#d0a640', '#26394a'];
  const books = []; // {pos, size, rotY, color}
  const unitGeoCache = new Map();
  const shelfUnit = (cx, cz, yaw, width, height, depth = 0.42) => {
    const grp = new THREE.Group(); grp.position.set(cx, 0, cz); grp.rotation.y = yaw; root.add(grp);
    const add = (geo, mat, x, y, z, cast = false) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); m.castShadow = cast; m.receiveShadow = true; grp.add(m); return m; };
    const back = new THREE.PlaneGeometry(width, height); add(back, M.back, 0, height / 2, -depth / 2 + 0.01);
    const t = 0.07; // board thickness
    const post = blockUV(new THREE.BoxGeometry(t, height, depth));
    add(post, M.shelf, -width / 2 + t / 2, height / 2, 0); add(post, M.shelf, width / 2 - t / 2, height / 2, 0);
    const rows = Math.round(height / (BLOCK / 2));
    const rowH = height / rows;
    const plank = blockUV(new THREE.BoxGeometry(width, t, depth));
    for (let r = 0; r <= rows; r++) add(plank, M.shelf, 0, Math.min(height - t / 2, Math.max(t / 2, r * rowH)), 0);
    // books
    grp.updateMatrixWorld(true);
    for (let r = 0; r < rows; r++) {
      let x = -width / 2 + t + 0.01;
      const y0 = r * rowH + t / 2;
      while (x < width / 2 - t - 0.06) {
        const bw = 0.045 + rng() * 0.05, bh = (rowH - t) * (0.62 + rng() * 0.3), bd = depth * (0.62 + rng() * 0.25);
        if (rng() < 0.06) { x += bw * 1.5; continue; } // gap
        const lean = rng() < 0.05 ? 0.25 : 0;
        const p = new THREE.Vector3(x + bw / 2, y0 + bh / 2, -depth / 2 + bd / 2 + 0.02).applyMatrix4(grp.matrixWorld);
        books.push({ p, s: [bw, bh, bd], yaw, lean, c: bookPalette[Math.floor(rng() * bookPalette.length)] });
        x += bw + 0.003;
      }
    }
    return grp;
  };
  const paint = (cx, cz, yaw, w, h, y) => {
    const grp = new THREE.Group(); grp.position.set(cx, y, cz); grp.rotation.y = yaw; root.add(grp);
    const pm = new THREE.MeshStandardMaterial({ map: paintingTex(Math.floor(rng() * 100)), roughness: 0.6 });
    const pl = new THREE.Mesh(new THREE.PlaneGeometry(w, h), pm); pl.position.z = 0.03; pl.receiveShadow = true; grp.add(pl);
    const fw = 0.07;
    for (const [bw, bh, x, yy] of [[w + 2 * fw, fw, 0, h / 2 + fw / 2], [w + 2 * fw, fw, 0, -h / 2 - fw / 2], [fw, h, -w / 2 - fw / 2, 0], [fw, h, w / 2 + fw / 2, 0]]) {
      const f = new THREE.Mesh(new THREE.BoxGeometry(bw, bh, 0.06), M.gold); f.position.set(x, yy, 0.04); grp.add(f);
    }
  };
  const pillarGeo = blockUV(new THREE.BoxGeometry(0.42, CH, 0.42));
  const lanternSpots = [];
  // ±X walls (behind the seats): 4 sections — shelves | painting | shelves | shelves, a lantern pillar right behind each seat.
  // ±Z walls: 3 shelf sections.
  const pw = 0.42;
  for (let wI = 0; wI < 4; wI++) {
    const a = wI * Math.PI / 2; // wall normal points inward = (sin a, 0, cos a) * +1 ... wall at -normal*H
    const nx = Math.sin(a), nz = Math.cos(a);           // inward normal
    const tx = Math.cos(a), tz = -Math.sin(a);           // along-wall tangent
    const wallIsX = wI % 2 === 1;                        // a=90°/270° -> wall at x = ∓H
    const n = wallIsX ? 4 : 3, secW = (S - (n + 1) * pw) / n;
    for (let k = 0; k <= n; k++) {
      const u = -S / 2 + pw / 2 + k * (secW + pw);
      const p = mesh(pillarGeo, M.log); p.position.set(-nx * (H - pw / 2) + tx * u, CH / 2, -nz * (H - pw / 2) + tz * u);
      if (wallIsX && k >= 1 && k <= 3) lanternSpots.push({ x: -nx * (H - pw - 0.12) + tx * u, z: -nz * (H - pw - 0.12) + tz * u, y: 1.95, wall: wI });
    }
    for (let k = 0; k < n; k++) {
      const u = -S / 2 + pw + secW / 2 + k * (secW + pw);
      const cx = -nx * (H - 0.21) + tx * u, cz = -nz * (H - 0.21) + tz * u;
      if (wallIsX && k === (wI === 3 ? 1 : 2)) {
        shelfUnit(cx, cz, a, secW, 0.96, 0.42); // low cabinet under the painting
        paint(-nx * (H - 0.02) + tx * u, -nz * (H - 0.02) + tz * u, a, secW * 0.72, 1.45, 2.05);
      } else shelfUnit(cx, cz, a, secW, CH - 0.4, 0.42);
    }
  }
  // instanced books
  let bookMesh = null;
  if (o.books !== false && books.length) {
    const bt = bookTex();
    const bm = new THREE.MeshStandardMaterial({ map: bt, roughness: 0.8 });
    const geo = new THREE.BoxGeometry(1, 1, 1);
    // spine (front, +z) gets the texture; others use a corner of it — fine at this scale
    bookMesh = new THREE.InstancedMesh(geo, bm, books.length);
    const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), e = new THREE.Euler(), sc = new THREE.Vector3(), col = new THREE.Color();
    books.forEach((b, i) => {
      e.set(0, b.yaw, b.lean, 'YXZ'); q.setFromEuler(e); sc.set(...b.s);
      m4.compose(b.p, q, sc); bookMesh.setMatrixAt(i, m4);
      bookMesh.setColorAt(i, col.set(b.c));
    });
    bookMesh.receiveShadow = true; bookMesh.castShadow = false;
    root.add(bookMesh);
  }

  // ---------------------------------------------------------- table + chairs
  const T = TABLE;
  if (o.table !== false) {
    const top = mesh(blockUV(new THREE.BoxGeometry(T.size[0], 0.08, T.size[1])), M.table, { cast: true }); top.position.set(0, T.top - 0.04, 0);
    const apron = mesh(blockUV(new THREE.BoxGeometry(T.size[0] - 0.16, 0.12, T.size[1] - 0.16)), M.table, { cast: true }); apron.position.set(0, T.top - 0.14, 0);
    const legG = blockUV(new THREE.BoxGeometry(0.12, T.top - 0.08, 0.12));
    for (const sx of [-1, 1]) for (const sz of [-1, 1]) { const l = mesh(legG, M.table, { cast: true }); l.position.set(sx * (T.size[0] / 2 - 0.1), (T.top - 0.08) / 2, sz * (T.size[1] / 2 - 0.1)); }
  }
  const chairs = {};
  if (o.chairs !== false) {
    for (const key of ['W', 'B']) {
      const s = T.seats[key]; const sx = Math.sign(s.x);
      const grp = new THREE.Group(); root.add(grp);
      const seat = new THREE.Mesh(blockUV(new THREE.BoxGeometry(0.66, 0.1, 0.62)), M.table); seat.position.set(s.x - sx * 0.02, T.seatTop - 0.05, s.z); seat.castShadow = seat.receiveShadow = true; grp.add(seat);
      const legG = blockUV(new THREE.BoxGeometry(0.08, T.seatTop - 0.1, 0.08));
      for (const a of [-1, 1]) for (const b of [-1, 1]) { const l = new THREE.Mesh(legG, M.table); l.position.set(s.x - sx * 0.02 + a * 0.27, (T.seatTop - 0.1) / 2, s.z + b * 0.25); l.castShadow = true; grp.add(l); }
      // high back: leather panel with gold trim
      const bx = s.x + sx * 0.36, bh = 1.55;
      const back = new THREE.Mesh(new THREE.BoxGeometry(0.1, bh, 0.74), M.leather); back.position.set(bx, T.seatTop + bh / 2 - 0.05, s.z); back.castShadow = back.receiveShadow = true; grp.add(back);
      for (const [w, h, d, y, z] of [[0.12, 0.06, 0.8, T.seatTop + bh - 0.05, 0], [0.12, bh, 0.05, T.seatTop + bh / 2 - 0.05, 0.39], [0.12, bh, 0.05, T.seatTop + bh / 2 - 0.05, -0.39]]) {
        const g = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), M.gold); g.position.set(bx, y, s.z + z); grp.add(g);
      }
      chairs[key] = grp;
    }
  }

  // ---------------------------------------------------------- lamps & lanterns
  const lampGeo = blockUV(new THREE.BoxGeometry(BLOCK * 0.75, BLOCK * 0.75, BLOCK * 0.75));
  const lampSpots = [[-H + 0.7, CH - 0.55, -H + 0.7], [H - 0.7, CH - 0.55, -H + 0.7], [-H + 0.7, CH - 0.55, H - 0.7], [H - 0.7, CH - 0.55, H - 0.7]];
  for (const [x, y, z] of lampSpots) { const l = mesh(lampGeo, M.lamp); l.position.set(x, y, z); }
  // lantern model (own): iron cap/base + glowing core, optional chain
  const makeLantern = (x, y, z, { chain = 0 } = {}) => {
    const g = new THREE.Group(); g.position.set(x, y, z); root.add(g);
    const core = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.2, 0.16), M.lanternGlow); g.add(core);
    for (const yy of [0.12, -0.12]) { const c = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.05, 0.22), M.iron); c.position.y = yy; c.castShadow = true; g.add(c); }
    for (const [a, b] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) { const p = new THREE.Mesh(new THREE.BoxGeometry(0.025, 0.2, 0.025), M.iron); p.position.set(a * 0.085, 0, b * 0.085); g.add(p); }
    const top = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.05, 0.1), M.iron); top.position.y = 0.165; g.add(top);
    if (chain) { const ch = new THREE.Mesh(new THREE.BoxGeometry(0.02, chain, 0.02), M.iron); ch.position.y = 0.19 + chain / 2; g.add(ch); }
    return g;
  };
  const lanterns = lanternSpots.map((s) => ({ ...s, obj: makeLantern(s.x, s.y, s.z) }));
  lanterns.sort((a, b) => Math.abs(a.z) - Math.abs(b.z)); // the two behind the seats first (they get real lights)
  // hanging lanterns over the table corners (visible in wides)
  const hang = [[-1.5, 2.45, -1.4], [1.5, 2.45, 1.4]].map(([x, y, z]) => ({ x, y, z, obj: makeLantern(x, y, z, { chain: CH - 0.36 - y - 0.2 }) }));

  // ---------------------------------------------------------- lights
  const L = {};
  L.hemi = new THREE.HemisphereLight('#ffb070', '#2a140a', 0.5); scene.add(L.hemi);
  L.spot = new THREE.SpotLight('#ffd7a0', 18, 9, 0.62, 0.6, 1.6);
  L.spot.position.set(0.35, 3.9, 0.6); L.spot.target.position.set(0, T.top, 0); scene.add(L.spot, L.spot.target);
  if (o.shadows !== false) {
    L.spot.castShadow = true; L.spot.shadow.mapSize.set(2048, 2048); L.spot.shadow.bias = -0.0004; L.spot.shadow.normalBias = 0.02;
    L.spot.shadow.camera.near = 1.5; L.spot.shadow.camera.far = 6;
  }
  // mood fill lights near the walls behind the seats (colour the shelves / rims)
  // wall washes: short-range mood lights in front of the shelves behind each seat (colour the background, not the actors)
  L.fillA = new THREE.PointLight('#ff9a48', 5, 3.4, 1.4); L.fillA.position.set(-H + 1.0, 2.3, 0); scene.add(L.fillA);
  L.fillB = new THREE.PointLight('#ff9a48', 5, 3.4, 1.4); L.fillB.position.set(H - 1.0, 2.3, 0); scene.add(L.fillB);
  // rims: short-range mood lights behind/above each seat — they outline the seated actor from behind without
  // lighting the opponent's face (range < seat distance)
  L.rim = new THREE.PointLight('#ffc890', 3, 2.0, 1.2); L.rim.position.set(T.seats.B.x - 0.95, 2.35, 0.35); scene.add(L.rim);
  L.rim2 = new THREE.PointLight('#ffc890', 3, 2.0, 1.2); L.rim2.position.set(T.seats.W.x + 0.95, 2.35, -0.35); scene.add(L.rim2);
  // lantern lights (warm, small radius) — first `lanternLights` lanterns
  const nLL = o.lanternLights ?? 2;
  L.lanterns = [...lanterns, ...hang].slice(0, nLL).map((s) => { const p = new THREE.PointLight('#ffb35c', 1.6, 3.2, 1.8); p.position.set(s.x + (s.wall === 1 ? 0.18 : s.wall === 3 ? -0.18 : 0), s.y, s.z); scene.add(p); return p; });

  // ---------------------------------------------------------- air
  const fx = [];
  if (o.haze !== false) {
    const hz = hazeCone(ctx, { length: 3.4, radius: 1.25, topRadius: 0.2, color: 0xffd8a0, opacity: 0.18, halo: 0.01, dir: [-0.06, -1, -0.12] });
    hz.object.position.set(0.35, 3.9, 0.6); root.add(hz.object); fx.push(hz); L.haze = hz;
  }
  if (o.dust !== false) {
    const d = dustMotes(ctx, { center: [0, 1.7, 0], box: [4.5, 2.6, 4.5], count: 160, size: 0.012, intensity: 1.1, opacity: 0.55, color: 0xffe2b0 });
    root.add(d.object); fx.push(d); L.dust = d;
  }
  scene.fog = new THREE.FogExp2('#120906', 0.07);
  scene.background = new THREE.Color('#0c0604');

  // ---------------------------------------------------------- env map for glossy materials (warm room)
  const pmrem = new THREE.PMREMGenerator(ctx.renderer);
  const envScene = new THREE.Scene(); envScene.background = new THREE.Color('#0b0705');
  const pan = (c, i, w, h, x, y, z) => { const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(c).multiplyScalar(i), side: THREE.DoubleSide })); m.position.set(x, y, z); m.lookAt(0, 0, 0); envScene.add(m); };
  pan('#ffcf8a', 6, 2, 2, 0, 6, 0.5); pan('#ff9d4a', 2.5, 1, 1, -4, 2, -4); pan('#ff9d4a', 2.5, 1, 1, 4, 2, 3); pan('#ffe0b0', 1.5, 6, 1, 0, 1.5, -6); pan('#3a2216', 0.6, 10, 3, 0, -2, 0);
  const envRT = pmrem.fromScene(envScene, 0.02);
  scene.environment = envRT.texture; scene.environmentIntensity = o.envIntensity ?? 0.5;

  // ---------------------------------------------------------- mood
  let cur = o.mood || 'warm';
  const glowCol = new THREE.Color('#ffc670'); let glowK = 2.6;
  const books0 = bookMesh ? Array.from(bookMesh.instanceColor.array) : null;
  let lastBookTint = null;
  const tmpC = new THREE.Color();
  let woodMats = null;
  function applyMood(m) {
    const v = moodVals(m);
    if (!woodMats) { const set = new Set(); root.traverse((o) => { const ms = o.material ? (Array.isArray(o.material) ? o.material : [o.material]) : []; for (const mm of ms) if (mm.userData?.wood) set.add(mm); }); woodMats = [...set]; }
    for (const mm of woodMats) mm.color.set(v.wood || '#ffffff');
    glowCol.set(v.glow || '#ffc670'); glowK = v.glowK ?? 2.6;
    L.hemi.color.set(v.hemiSky); L.hemi.groundColor.set(v.hemiGround); L.hemi.intensity = v.hemi;
    L.fillA.color.set(v.fill); L.fillB.color.set(v.fill); L.fillA.intensity = L.fillB.intensity = v.fillI;
    L.rim.color.set(v.rim); L.rim.intensity = v.rimI; L.rim2.color.set(v.rim); L.rim2.intensity = v.rimI;
    L.spot.color.set(v.spot); L.spot.intensity = v.spotI;
    for (const p of L.lanterns) p.color.set(v.lantern);
    scene.fog.color.set(v.fog); scene.fog.density = v.fogD; scene.background.set(v.bg);
    M.lamp.emissiveIntensity = 2.2 * v.lamp; M.lamp.emissive.set(v.lampTint || '#ffffff');
    // books: tint toward mood colour (instance colours rewritten only when the tint changes)
    const key = v.bookTint + v.books.toFixed(3);
    if (bookMesh && key !== lastBookTint) {
      tmpC.set(v.bookTint);
      const arr = bookMesh.instanceColor.array;
      for (let i = 0; i < arr.length; i += 3) { arr[i] = books0[i] * tmpC.r * v.books; arr[i + 1] = books0[i + 1] * tmpC.g * v.books; arr[i + 2] = books0[i + 2] * tmpC.b * v.books; }
      bookMesh.instanceColor.needsUpdate = true; lastBookTint = key;
    }
  }
  applyMood(cur);

  return {
    root, lights: L, materials: M, chairs, lanterns, hang, books: bookMesh, fx, TABLE, ROOM,
    setMood(m) { cur = m; applyMood(m); return this; },
    post(m) { const name = typeof (m ?? cur) === 'string' ? (m ?? cur) : (m ?? cur).to; return { ...(MOOD_POST[name] || MOOD_POST.warm) }; },
    /** focus the spot's shadow on a point (tight = sharper) */
    setShadowFocus(center, radius = 2) { L.spot.target.position.set(...center); L.spot.angle = Math.atan(radius / Math.max(0.5, L.spot.position.y - center[1])); },
    update(t) {
      // lantern flicker (deterministic)
      L.lanterns.forEach((p, i) => { p.intensity = 1.6 * (0.9 + 0.1 * noise1(t * 6, i + 1)); });
      M.lanternGlow.color.copy(glowCol).multiplyScalar(glowK * (0.94 + 0.06 * noise1(t * 5, 9)));
      for (const f of fx) f.update(t);
    },
  };
}

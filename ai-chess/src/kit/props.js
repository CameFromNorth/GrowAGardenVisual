// Props: extruded pixel-sprite items (block-game "held item" look) and helpers to hold them.
//   makePixelItem(rows, palette, {px, depth, glow}) -> Group (origin at `origin` [col,row] pixel, sprite in the XY plane, +Y up)
//   makeKeys()     — The Man's house keys (reference 0.4 s / 3.5–5 s): our own pixel key ring, two silver keys, red tag.
//   makeSyringe()  — spare generic item sprite (kept; not used by the story).
//   holdItem(ch, item, side, {rot:[x,y,z], offset:[x,y,z]})  parent the item to the hand anchor (call once; it follows the arm)
//   hangItem(item, yaw, swing, worldOffset)  per frame, after posing: keep a held item hanging straight down (world-up sprite) from its origin
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { hash01 } from './core.js';

export function makePixelItem(rows, palette, { px = 0.025, depth = 1, origin = [0, 0], glow = {}, rough = 0.5, metal = {} } = {}) {
  const geos = {};
  rows.forEach((row, y) => [...row].forEach((c, x) => {
    if (c === '.' || c === ' ') return;
    const g = new THREE.BoxGeometry(px, px, px * depth);
    g.translate((x - origin[0]) * px, -(y - origin[1]) * px, 0);
    // per-voxel brightness jitter via vertex colours
    const k = 0.92 + hash01(x, y, c) * 0.16;
    const col = new Float32Array(g.attributes.position.count * 3).fill(k);
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    (geos[c] = geos[c] || []).push(g);
  }));
  const grp = new THREE.Group();
  for (const c in geos) {
    const col = palette[c] || '#ff00ff';
    const m = new THREE.MeshStandardMaterial({ color: col, vertexColors: true, roughness: rough, metalness: metal[c] ?? 0 });
    if (glow[c]) { m.emissive = new THREE.Color(col); m.emissiveIntensity = glow[c]; }
    const mesh = new THREE.Mesh(mergeGeometries(geos[c]), m); mesh.castShadow = true; mesh.receiveShadow = true; grp.add(mesh);
  }
  return grp;
}

export const SYRINGE_ROWS = [
  '.KKKKKKK.',
  '....K....',
  '....K....',
  'GGGGGGGGG',
  '.LWWWWWL.',
  '.KWWWWWL.',
  '.LWWWWWL.',
  '.KWWWWWL.',
  '.LWWWWWL.',
  '.KRRRRRL.',
  '.LRRDRRL.',
  '.KRRRRRL.',
  '..LRRRL..',
  '...LGL...',
  '....S....',
  '....S....',
  '....S....',
];
export function makeSyringe({ px = 0.026 } = {}) {
  return makePixelItem(SYRINGE_ROWS, { K: '#55575c', G: '#9a9ca3', L: '#c9ccd2', W: '#f1f2f4', R: '#e0141c', D: '#ff4a3a', S: '#b8bcc4' },
    { px, depth: 1, origin: [4, 3], glow: { R: 0.35, D: 0.6 }, metal: { S: 0.6, K: 0.3 } });
}

// house keys: ring at top (origin = ring centre, hang from a pinch), two keys fanning down, red fob tag
export const KEYS_ROWS = [
  '.....GGGG.......',
  '....G....G......',
  '....G....G......',
  '.....GGGG.......',
  '...SSSS.SSSS....',
  '..SSLLSSSLLSS...',
  '..SL..LSL..LS...',
  '..SSLLSSSLLSSRR.',
  '...SSSS.SSSSRRRR',
  '....SS...SS.RDRR',
  '....SS...SS.RRRR',
  '....SSL..SSL.RR.',
  '....SS...SS.....',
  '....SSL..SS.....',
  '....SS...SSL....',
  '....SSL..SS.....',
  '....SS...SSL....',
  '....LS...SS.....',
];
export function makeKeys({ px = 0.02 } = {}) {
  return makePixelItem(KEYS_ROWS, { G: '#a4a8ae', S: '#eef0f3', L: '#9da2aa', R: '#d8141b', D: '#ff5a4a' },
    { px, depth: 1, origin: [7, 2], glow: { R: 0.25, D: 0.5 }, metal: { G: 0.35, S: 0.3, L: 0.3 }, rough: 0.4 });
}

/** parent an item to a character's hand anchor (−Y runs down the arm). rot/offset in the hand frame. */
export function holdItem(ch, item, side = 'R', { rot = [0, 0, 0], offset = [0, 0, 0] } = {}) {
  const h = ch.hand(side);
  h.add(item); item.position.set(...offset); item.rotation.set(...rot); item.userData.holdOffset = offset.slice();
  return item;
}

const _q = new THREE.Quaternion(), _q2 = new THREE.Quaternion(), _e = new THREE.Euler();
/** per frame (after setPose): orient a held item so its sprite hangs upright in world space, sprite plane facing world yaw;
 *  swing (rad) tilts it like a pendulum. */
export function hangItem(item, yaw = 0, swing = 0, worldOffset) {
  item.parent.updateWorldMatrix(true, false);
  if (worldOffset) { // shift the hang point in WORLD metres (e.g. below / in front of the fist so the item is not hidden)
    const o = item.userData.holdOffset || [0, 0, 0];
    const w = item.parent.localToWorld(new THREE.Vector3(...o)).add(new THREE.Vector3(...worldOffset));
    item.position.copy(item.parent.worldToLocal(w));
  }
  item.parent.getWorldQuaternion(_q).invert();
  _q2.setFromEuler(_e.set(0, yaw, swing, 'YXZ'));
  item.quaternion.copy(_q).multiply(_q2);
  return item;
}

// ------------------------------------------------------------------ detached arm (insert shots)
/**
 * makeArmProp({skin, sleeve, cuff, scale}) — a free-standing block arm (suit sleeve, white cuff, skin fist) for insert
 * shots where the rig's arm can't reach the framing (s01/s02/s06 keys inserts). Its own pixel textures (noise blocks).
 * arm.aim(fistWorld, dirWorld, roll)  — fist centre at fistWorld, arm running back along -dir (dir = shoulder→fist).
 * arm.fistBottom(out)                 — world point under the fist (hang the keys from here).
 */
import { noiseTex } from './blockchar.js';
export function makeArmProp({ skin = '#d6a891', sleeve = '#17181d', cuff = '#e4e6e8', scale = 1, len = 0.62 } = {}) {
  const W = 0.24 * scale, F = 0.24 * scale, C = 0.05 * scale, L = len * scale;
  const mat = (hex, amt = 0.07, seed = 5) => new THREE.MeshStandardMaterial({ map: noiseTex(hex, 8, amt, seed), roughness: 0.85 });
  const root = new THREE.Group();
  const box = (h, m, y) => { const b = new THREE.Mesh(new THREE.BoxGeometry(W, h, W), m); b.position.y = y; b.castShadow = b.receiveShadow = true; root.add(b); return b; };
  // fist centre at the origin; arm runs up +Y (local) away from the fist
  box(F, mat(skin, 0.09, 11), 0);
  box(C, mat(cuff, 0.04, 12), F / 2 + C / 2);
  box(L, mat(sleeve, 0.06, 13), F / 2 + C + L / 2);
  const _d = new THREE.Vector3(), _q = new THREE.Quaternion(), _r = new THREE.Quaternion();
  return {
    root,
    aim(fist, dir, roll = 0) {
      _d.copy(dir).normalize();
      _q.setFromUnitVectors(new THREE.Vector3(0, -1, 0), _d);
      _r.setFromAxisAngle(_d, roll);
      root.quaternion.copy(_r.multiply(_q)); root.position.copy(fist); root.updateMatrixWorld();
      return this;
    },
    fistBottom(out = new THREE.Vector3()) { return root.localToWorld(out.set(0, -F / 2, 0)); },
    fistWorld(out = new THREE.Vector3()) { return root.getWorldPosition(out); },
    F,
  };
}
/** hang a pixel item (origin = its hanging ring) from a world point: upright, facing yaw, swinging. Item in the scene root. */
export function hangAt(item, point, yaw = 0, swing = 0, roll2 = 0) {
  item.position.copy(point); item.rotation.set(roll2, yaw, swing, 'YXZ');
  return item;
}

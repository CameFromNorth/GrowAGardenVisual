// Block-game style character rig ("voxel humanoids"): cuboid head/torso/arms/legs, pixel skins painted in code on
// a canvas atlas (NearestFilter, per-face UVs), optional outer shell layer (jacket/hat), extra cuboids (cap brim,
// hood...), monitor/CRT heads with an emissive pixel screen, and an inverted-hull outline glow (rim) per character.
// Limbs bend only at shoulder/hip (as in the reference). Units: metres; 1 skin pixel = PX m (0.06 → 1.92 m tall).
// Character faces +Z at yaw 0; character's LEFT = +X.
import * as THREE from 'three';
import { fxUniforms } from './fx.js';
import { hash01, clamp, lerp } from './core.js';
import { noiseRect, paintScreen, screenDef, shadeC } from './pixel.js';
import { fullPose } from './poses.js';

export const PX = 0.06;
const P = (n) => n * PX;
/** height of the hip pivot above the feet (standing) */
export const HIP_Y = P(12);
/** For seated poses (legs horizontal): root y = seatTop - SIT_DROP puts the thighs on the seat. */
export const SIT_DROP = P(10);

// ------------------------------------------------------------------ atlas layout (skin pixels, 64×64)
// [u, v, w, h, d]  — unwrap: top/bottom above, then right | front | left | back
const LAYOUT = {
  head: [0, 0, 8, 8, 8], headO: [32, 0, 8, 8, 8],
  body: [0, 16, 8, 12, 4], bodyO: [24, 16, 8, 12, 4], armR: [48, 16, 4, 12, 4],
  armL: [0, 32, 4, 12, 4], legR: [16, 32, 4, 12, 4], legL: [32, 32, 4, 12, 4], armRO: [48, 32, 4, 12, 4],
  armLO: [0, 48, 4, 12, 4], legRO: [16, 48, 4, 12, 4], legLO: [32, 48, 4, 12, 4],
};
const ATLAS = 64;
export function faceRects(part) {
  const [u, v, w, h, d] = LAYOUT[part];
  return {
    top: { x: u + d, y: v, w, h: d }, bottom: { x: u + d + w, y: v, w, h: d },
    right: { x: u, y: v + d, w: d, h }, front: { x: u + d, y: v + d, w, h },
    left: { x: u + d + w, y: v + d, w: d, h }, back: { x: u + 2 * d + w, y: v + d, w, h },
  };
}
// BoxGeometry face order: px, nx, py, ny, pz, nz  ->  left(+X = own left), right, top, bottom, front, back
const FACE_ORDER = ['left', 'right', 'top', 'bottom', 'front', 'back'];
function mapBoxUV(geo, rects, tw = ATLAS, th = ATLAS) {
  const uv = geo.attributes.uv;
  const e = 0.002;
  for (let f = 0; f < 6; f++) {
    const r = rects[FACE_ORDER[f]];
    for (let k = 0; k < 4; k++) {
      const i = f * 4 + k;
      const u = uv.getX(i), v = uv.getY(i);
      uv.setXY(i, (r.x + e + u * (r.w - 2 * e)) / tw, 1 - (r.y + e + (1 - v) * (r.h - 2 * e)) / th);
    }
  }
  uv.needsUpdate = true;
  return geo;
}

// ------------------------------------------------------------------ outline (inverted hull, constant screen width)
const OUTLINE_VS = /* glsl */`
  uniform float uPixelScale; uniform float uWidth; uniform float uRS;
  #include <common>
  #include <skinning_pars_vertex>
  void main(){
    vec4 mv0 = modelViewMatrix * vec4(position, 1.0);
    float s = length(modelMatrix[0].xyz);
    float persp = projectionMatrix[2][3] < -0.5 ? 1.0 : 0.0;
    float wpp = (persp > 0.5 ? max(0.0001, -mv0.z) : 1.0) / uPixelScale; // world metres per render pixel at this depth
    vec3 p = position + sign(position) * (uWidth * uRS * wpp / s);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
  }`;
const OUTLINE_FS = /* glsl */`uniform vec3 uColor; void main(){ gl_FragColor = vec4(uColor, 1.0); }`;
export function makeOutlineMaterial({ color = '#5dffb0', strength = 3, width = 1.6 } = {}) {
  const m = new THREE.ShaderMaterial({
    uniforms: {
      uPixelScale: fxUniforms.uPixelScale, uRS: fxUniforms.uRenderScale,
      uWidth: { value: width }, uColor: { value: new THREE.Color(color).multiplyScalar(strength) },
    },
    vertexShader: OUTLINE_VS, fragmentShader: OUTLINE_FS, side: THREE.BackSide, fog: false,
  });
  m.userData.base = new THREE.Color(color);
  return m;
}

// ------------------------------------------------------------------ painter API
/**
 * Skin painter handed to spec.paint(sk): draws in skin-pixel coordinates (fractions allowed: R texels/pixel).
 *   sk.g / sk.ge          colour / emissive 2D contexts (emissive: paint only what should glow)
 *   sk.F(part, face)      rect {x,y,w,h}  (faces: front back left right top bottom; parts: see LAYOUT, 'O' = outer)
 *   sk.fill(part, faces|'all', hex, {amt, seed, step})       noisy fill of faces
 *   sk.rect(part, face, x, y, w, h, hex, opts)                noisy rect in face-local coords (0,0 = top-left as seen from outside)
 *   sk.px(part, face, x, y, hex, w=1, h=1)                    flat pixels in face-local coords
 *   sk.glow(part, face, x, y, w, h, hex)                      emissive pixels (also painted into colour)
 *   sk.ring(part, faces, ...)  helpers below
 */
function makePainter(R, seed) {
  const c = document.createElement('canvas'); c.width = c.height = ATLAS * R;
  const ce = document.createElement('canvas'); ce.width = ce.height = ATLAS * R;
  const g = c.getContext('2d'), ge = ce.getContext('2d');
  g.setTransform(R, 0, 0, R, 0, 0); ge.setTransform(R, 0, 0, R, 0, 0);
  g.imageSmoothingEnabled = false;
  let emissiveUsed = false;
  const sk = {
    R, g, ge, canvas: c, ecanvas: ce,
    F: (part, face) => faceRects(part)[face],
    fill(part, faces, hex, o = {}) {
      const fs = faces === 'all' ? FACE_ORDER : [].concat(faces);
      for (const f of fs) { const r = faceRects(part)[f]; noiseRect(g, r.x, r.y, r.w, r.h, hex, { seed: hash01(seed, part, f) * 1e6, step: 1, ...o }); }
    },
    rect(part, face, x, y, w, h, hex, o = {}) {
      const fs = face === 'all' ? FACE_ORDER : [].concat(face);
      for (const f of fs) { const r = faceRects(part)[f]; noiseRect(g, r.x + x, r.y + y, w, h, hex, { seed: hash01(seed, part, f, x, y) * 1e6, amt: 0.05, ...o }); }
    },
    px(part, face, x, y, hex, w = 1, h = 1) { const r = faceRects(part)[face]; g.fillStyle = hex; g.fillRect(r.x + x, r.y + y, w, h); },
    glow(part, face, x, y, w, h, hex) {
      const r = faceRects(part)[face]; g.fillStyle = hex; g.fillRect(r.x + x, r.y + y, w, h);
      ge.fillStyle = hex; ge.fillRect(r.x + x, r.y + y, w, h); emissiveUsed = true;
    },
    /** fill a horizontal band (rows y..y+h) all around the sides of a part */
    band(part, y, h, hex, o = {}) { for (const f of ['front', 'back', 'left', 'right']) sk.rect(part, f, 0, y, faceRects(part)[f].w, h, hex, o); },
    get emissiveUsed() { return emissiveUsed; },
  };
  return sk;
}

function texFromCanvas(c) {
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.magFilter = THREE.NearestFilter; t.minFilter = THREE.NearestMipmapLinearFilter;
  t.generateMipmaps = true; t.anisotropy = 4; t.needsUpdate = true;
  return t;
}
const _noiseTexCache = new Map();
/** small noisy pixel texture for casings/extras (solid colour with block-game jitter) */
export function noiseTex(hex, n = 8, amt = 0.06, seed = 3) {
  const key = `${hex}|${n}|${amt}|${seed}`;
  if (_noiseTexCache.has(key)) return _noiseTexCache.get(key);
  const c = document.createElement('canvas'); c.width = c.height = n;
  noiseRect(c.getContext('2d'), 0, 0, n, n, hex, { amt, seed });
  const t = texFromCanvas(c); _noiseTexCache.set(key, t); return t;
}

// ------------------------------------------------------------------ screens
const _screenTex = new Map();
function screenTexture(nameOrCanvas) {
  if (nameOrCanvas && nameOrCanvas.isTexture) return nameOrCanvas;
  if (typeof nameOrCanvas !== 'string') { const t = texFromCanvas(nameOrCanvas); t.minFilter = THREE.NearestFilter; t.generateMipmaps = false; return t; }
  if (_screenTex.has(nameOrCanvas)) return _screenTex.get(nameOrCanvas);
  const t = texFromCanvas(paintScreen(nameOrCanvas)); t.minFilter = THREE.LinearMipmapLinearFilter;
  _screenTex.set(nameOrCanvas, t); return t;
}

// ------------------------------------------------------------------ character
/**
 * makeBlockChar(spec) — spec fields (all optional except paint):
 *   name, seed, scale (1 = 1.92 m), slim (3-px arms),
 *   paint(sk)                         paints the skin atlas (see makePainter); presets in cast.js
 *   outer: { head, body, arms, legs } true = add the 2nd (outer) shell for that part (alpha-tested, +0.5 px)
 *   head: { type:'skin' } | { type:'monitor', size:[w,h,d] px, casing:'#hex', bezel px, recess px, screen:'gpt',
 *           glow (screen HDR multiplier), crt:{size:[w,h,d], color} (back bulge), screenLight:{color,intensity,distance} }
 *   extras: [{ part:'head'|'body'|'armL'|..., size:[w,h,d] px, at:[x,y,z] px from the part's centre, color, tex, rot:[x,y,z] }]
 *   rim: { color, strength (HDR ×), width (px @1080p) } | false    inverted-hull outline glow
 *   rough (0.85), glow (emissive intensity of painted glow pixels, 2.5)
 * Returns the character API (see bottom).
 */
export function makeBlockChar(spec) {
  const S = { seed: 1, scale: 1, rough: 0.85, glow: 2.5, outer: {}, extras: [], head: { type: 'skin' }, ...spec };
  const R = S.texRes || 4; // texels per skin pixel (allows half/quarter-pixel detail in the paint)
  const sk = makePainter(R, S.seed);
  S.paint(sk);
  const map = texFromCanvas(sk.canvas);
  const matOpts = { map, roughness: S.rough, metalness: 0 };
  if (sk.emissiveUsed) { matOpts.emissiveMap = texFromCanvas(sk.ecanvas); matOpts.emissive = new THREE.Color(1, 1, 1); matOpts.emissiveIntensity = S.glow; }
  const skinMat = new THREE.MeshStandardMaterial(matOpts);
  const outerMat = new THREE.MeshStandardMaterial({ ...matOpts, alphaTest: 0.5, side: THREE.DoubleSide });
  const rimMat = S.rim ? makeOutlineMaterial(S.rim) : null;
  const outlined = [];

  const root = new THREE.Group(); root.name = S.name || 'blockchar';
  const scaler = new THREE.Group(); scaler.scale.setScalar(S.scale); root.add(scaler);
  const hips = new THREE.Group(); hips.position.y = HIP_Y; scaler.add(hips);
  const spine = new THREE.Group(); hips.add(spine);
  const neck = new THREE.Group(); neck.position.y = P(12); spine.add(neck);
  const head = new THREE.Group(); neck.add(head);

  const addBox = (parent, part, w, h, d, cx, cy, cz, material = skinMat, inflate = 0) => {
    const geo = mapBoxUV(new THREE.BoxGeometry(P(w + inflate * 2), P(h + inflate * 2), P(d + inflate * 2)), faceRects(part));
    const m = new THREE.Mesh(geo, material);
    m.position.set(P(cx), P(cy), P(cz)); m.castShadow = true; m.receiveShadow = true;
    parent.add(m);
    if (rimMat) outlined.push(m);
    return m;
  };
  const aw = S.slim ? 3 : 4;
  // torso
  const torso = addBox(spine, 'body', 8, 12, 4, 0, 6, 0);
  if (S.outer.body) addBox(spine, 'bodyO', 8, 12, 4, 0, 6, 0, outerMat, 0.25);
  // arms (pivot 2 px below the shoulder top)
  const arms = {}, hands = {};
  for (const side of ['L', 'R']) {
    const sx = side === 'L' ? 1 : -1;
    const piv = new THREE.Group(); piv.position.set(sx * P(4 + aw / 2), P(10), 0); spine.add(piv);
    piv.rotation.order = 'XZY';
    addBox(piv, 'arm' + side, aw, 12, 4, 0, -4, 0);
    if (S.outer.arms) addBox(piv, 'arm' + side + 'O', aw, 12, 4, 0, -4, 0, outerMat, 0.25);
    const hand = new THREE.Group(); hand.position.set(0, P(-10), 0); piv.add(hand);
    arms[side] = piv; hands[side] = hand;
  }
  // legs
  const legs = {};
  for (const side of ['L', 'R']) {
    const sx = side === 'L' ? 1 : -1;
    const piv = new THREE.Group(); piv.position.set(sx * P(2), 0, 0); hips.add(piv);
    piv.rotation.order = 'XZY';
    addBox(piv, 'leg' + side, 4, 12, 4, 0, -6, 0);
    if (S.outer.legs) addBox(piv, 'leg' + side + 'O', 4, 12, 4, 0, -6, 0, outerMat, 0.25);
    legs[side] = piv;
  }
  // head
  let screenMat = null, screenMesh = null, screenLight = null, headSize = [8, 8, 8], screenCenter = new THREE.Vector3();
  const H = S.head;
  if (H.type === 'monitor') {
    const [w, h, d] = H.size || [8, 8, 8]; headSize = [w, h, d];
    const bez = H.bezel ?? 1, rec = H.recess ?? 0.6;
    const casing = new THREE.MeshStandardMaterial({ map: noiseTex(H.casing || '#2a2e30', 8, 0.07, S.seed), roughness: H.casingRough ?? 0.6, metalness: 0 });
    const inner = new THREE.MeshStandardMaterial({ map: noiseTex(shadeC(H.casing || '#2a2e30', 0.55), 4, 0.05, S.seed + 1), roughness: 0.8 });
    const hb = (w2, h2, d2, x, y, z, m = casing) => {
      const mm = new THREE.Mesh(new THREE.BoxGeometry(P(w2), P(h2), P(d2)), m);
      mm.position.set(P(x), P(y), P(z)); mm.castShadow = mm.receiveShadow = true; head.add(mm); if (rimMat) outlined.push(mm); return mm;
    };
    const yc = h / 2 + (H.lift ?? 0);
    hb(w, h, d - rec, 0, yc, -rec / 2);                          // body of the casing
    hb(w, bez, rec, 0, yc + h / 2 - bez / 2, d / 2 - rec / 2);   // bezel top
    hb(w, bez, rec, 0, yc - h / 2 + bez / 2, d / 2 - rec / 2);   // bezel bottom
    hb(bez, h - 2 * bez, rec, -w / 2 + bez / 2, yc, d / 2 - rec / 2);
    hb(bez, h - 2 * bez, rec, w / 2 - bez / 2, yc, d / 2 - rec / 2);
    if (H.crt) { const [cw, ch, cd] = H.crt.size; hb(cw, ch, cd, 0, yc - (H.crt.drop || 0), -(d - rec) / 2 - rec / 2 - cd / 2 + 0.01, new THREE.MeshStandardMaterial({ map: noiseTex(H.crt.color || H.casing, 8, 0.06, 5), roughness: 0.6 })); }
    if (H.neck) hb(H.neck[0], H.neck[1], H.neck[2], 0, -H.neck[1] / 2 + 0.01 + (H.lift ?? 0), 0, inner);
    screenMat = new THREE.MeshBasicMaterial({ map: screenTexture(H.screen || 'off'), color: new THREE.Color(1, 1, 1).multiplyScalar(H.glow ?? 2.2), toneMapped: true });
    screenMesh = new THREE.Mesh(new THREE.PlaneGeometry(P(w - 2 * bez), P(h - 2 * bez)), screenMat);
    screenMesh.position.set(0, P(yc), P(d / 2 - rec + 0.02));
    head.add(screenMesh);
    screenCenter.copy(screenMesh.position);
    if (H.screenLight) {
      const sl = H.screenLight;
      screenLight = new THREE.PointLight(sl.color || '#6fffb5', sl.intensity ?? 0.6, sl.distance ?? 1.6, 2);
      screenLight.position.set(0, P(yc), P(d / 2 + 2.5)); head.add(screenLight);
    }
  } else {
    addBox(head, 'head', 8, 8, 8, 0, 4, 0);
    if (S.outer.head) addBox(head, 'headO', 8, 8, 8, 0, 4, 0, outerMat, 0.5);
  }
  const parts = { root, scaler, hips, spine, neck, head, torso, arms, legs, hands };
  // extras
  for (const ex of S.extras) {
    const parent = ex.part === 'head' ? head : ex.part === 'body' ? spine : ex.part?.startsWith('arm') ? arms[ex.part.slice(3)] : ex.part?.startsWith('leg') ? legs[ex.part.slice(3)] : spine;
    const base = ex.part === 'head' ? [0, 4, 0] : ex.part === 'body' ? [0, 6, 0] : ex.part?.startsWith('arm') ? [0, -4, 0] : [0, -6, 0];
    const m = new THREE.Mesh(new THREE.BoxGeometry(P(ex.size[0]), P(ex.size[1]), P(ex.size[2])),
      ex.material || new THREE.MeshStandardMaterial({ map: ex.tex || noiseTex(ex.color || '#333', 8, ex.amt ?? 0.06, S.seed + 7), roughness: ex.rough ?? 0.8, ...(ex.emissive ? { emissive: new THREE.Color(ex.emissive), emissiveIntensity: ex.emissiveIntensity ?? 1 } : {}) }));
    m.position.set(P(base[0] + ex.at[0]), P(base[1] + ex.at[1]), P(base[2] + ex.at[2]));
    if (ex.rot) m.rotation.set(...ex.rot);
    m.castShadow = m.receiveShadow = true; parent.add(m);
    if (rimMat && ex.rim !== false) outlined.push(m);
  }
  // outline hulls share the geometry
  const hulls = [];
  if (rimMat) for (const m of outlined) { const o = new THREE.Mesh(m.geometry, rimMat); o.castShadow = false; o.receiveShadow = false; m.add(o); hulls.push(o); }

  // ------------------------------------------------------------ API
  const tmpV = new THREE.Vector3(), tmpQ = new THREE.Quaternion(), tmpM = new THREE.Matrix4();
  let lastPose = fullPose({});
  const api = {
    spec: S, root, parts, hips, spine, head, neck, arms, legs, hands, skinMat, rimMat, screenMat, screenMesh, screenLight,
    height: P(32) * S.scale,
    /** place(x, z, yaw, y=0): feet at (x, y, z). For seated poses pass y = seatTop - SIT_DROP*scale (or use sitAt). */
    place(x, z, yaw = 0, y = 0) { root.position.set(x, y, z); root.rotation.set(0, yaw, 0); root.updateMatrixWorld(true); return api; },
    sitAt(x, z, yaw, seatTop) { return api.place(x, z, yaw, seatTop - SIT_DROP * S.scale); },
    yawTo(x, z) { return Math.atan2(x - root.position.x, z - root.position.z); },
    setPose(pose) {
      const p = fullPose(pose); lastPose = p;
      hips.position.set(p.bodyX, HIP_Y + p.bodyY, p.bodyZ);
      hips.rotation.set(p.bodyRX, p.bodyRY, p.bodyRZ, 'YXZ');
      spine.rotation.set(p.spineX, p.spineY, p.spineZ, 'YXZ');
      head.rotation.set(p.headX, p.headY, p.headZ, 'YXZ');
      for (const s of ['L', 'R']) {
        const a = p['arm' + s], sx = s === 'L' ? 1 : -1;
        arms[s].rotation.set(-a[0], sx * (a[2] || 0), sx * a[1], 'XZY');
        const l = p['leg' + s];
        legs[s].rotation.set(-l[0], 0, sx * l[1], 'XZY');
      }
      root.updateMatrixWorld(true);
      return api;
    },
    pose: () => lastPose,
    /** turn the head toward a world point (after setPose). w = blend 0..1. maxYaw/maxPitch in rad. */
    lookAt(world, w = 1, { maxYaw = 1.2, maxPitch = 0.8 } = {}) {
      neck.updateWorldMatrix(true, false);
      tmpM.copy(neck.matrixWorld).invert();
      const loc = tmpV.copy(world).applyMatrix4(tmpM);
      loc.y -= P(headSize[1] / 2);
      const yaw = clamp(Math.atan2(loc.x, loc.z), -maxYaw, maxYaw);
      const pitch = clamp(Math.atan2(-loc.y, Math.hypot(loc.x, loc.z)), -maxPitch, maxPitch);
      head.rotation.set(lerp(head.rotation.x, pitch, w), lerp(head.rotation.y, yaw, w), head.rotation.z, 'YXZ');
      head.updateMatrixWorld(true);
      return api;
    },
    /** aim an arm (straight) so the hand points at a world point. w blends from the current pose; reach scales arm length feel. */
    aimArm(side, world, w = 1, { twist = 0 } = {}) {
      const piv = arms[side];
      piv.parent.updateWorldMatrix(true, false);
      tmpM.copy(piv.parent.matrixWorld).invert();
      const d = tmpV.copy(world).applyMatrix4(tmpM).sub(piv.position).normalize();
      // arm local down (0,-1,0) rotated by XZY(x,0,z): dir = (sin z, -cos z cos x, -cos z sin x)
      const z = Math.asin(clamp(d.x, -1, 1));
      const x = Math.atan2(-d.z, -d.y);
      const sx = side === 'L' ? 1 : -1;
      piv.rotation.set(lerp(piv.rotation.x, x, w), lerp(piv.rotation.y, sx * twist, w), lerp(piv.rotation.z, z, w), 'XZY');
      piv.updateMatrixWorld(true);
      return api;
    },
    /** distance from shoulder pivot to the hand anchor (m, world) */
    armLength: () => P(10) * S.scale,
    shoulderWorld(side, out = new THREE.Vector3()) { arms[side].updateWorldMatrix(true, false); return arms[side].getWorldPosition(out); },
    hand(side = 'R') { return hands[side]; },
    handWorld(side = 'R', out = new THREE.Vector3()) { hands[side].updateWorldMatrix(true, false); return hands[side].getWorldPosition(out); },
    /** world point on TOP of the fist when the arm is held forward (prop "standing on the fist", like the reference) */
    fistTopWorld(side = 'R', out = new THREE.Vector3()) {
      const hnd = hands[side]; hnd.updateWorldMatrix(true, false);
      out.set(0, P(1.5), 0).applyMatrix4(hnd.matrixWorld); // a bit up the arm from the end
      // shift to the arm's world-up side (top face of the forearm)
      const up = tmpV.set(0, 0, 0); hnd.getWorldQuaternion(tmpQ);
      const ax = [new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 0, 1), new THREE.Vector3(-1, 0, 0), new THREE.Vector3(0, 0, -1)].map((v) => v.applyQuaternion(tmpQ));
      let best = ax[0]; for (const v of ax) if (v.y > best.y) best = v;
      up.copy(best).multiplyScalar(P(2) * S.scale);
      return out.add(up);
    },
    headWorld(out = new THREE.Vector3()) { head.updateWorldMatrix(true, false); return out.set(0, P(headSize[1] / 2), 0).applyMatrix4(head.matrixWorld); },
    faceWorld(out = new THREE.Vector3()) { head.updateWorldMatrix(true, false); return out.set(0, P(headSize[1] / 2), P(headSize[2] / 2)).applyMatrix4(head.matrixWorld); },
    chestWorld(out = new THREE.Vector3()) { spine.updateWorldMatrix(true, false); return out.set(0, P(8), P(2)).applyMatrix4(spine.matrixWorld); },
    /** change the monitor screen: registered name (pixel.js) | canvas | texture */
    setScreen(nameOrCanvas, glow) {
      if (!screenMat) return api;
      const tex = screenTexture(nameOrCanvas);
      if (screenMat.map !== tex) { screenMat.map = tex; screenMat.needsUpdate = false; }
      if (glow != null) screenMat.color.setScalar(glow);
      return api;
    },
    setScreenGlow(v) { if (screenMat) screenMat.color.setScalar(v); if (screenLight) screenLight.intensity = (S.head.screenLight?.intensity ?? 0.6) * v / (S.head.glow ?? 2.2); return api; },
    /** rim outline: strength (HDR ×, 0 hides), optional colour */
    setRim(strength, color) {
      if (!rimMat) return api;
      if (color) rimMat.userData.base.set(color);
      rimMat.uniforms.uColor.value.copy(rimMat.userData.base).multiplyScalar(Math.max(0, strength));
      for (const h of hulls) h.visible = strength > 0.001;
      return api;
    },
    setRimWidth(px) { if (rimMat) rimMat.uniforms.uWidth.value = px; return api; },
    setVisible(v) { root.visible = v; return api; },
  };
  return api;
}

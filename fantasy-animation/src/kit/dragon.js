// The Chained One: a colossal ancient dragon (head + neck + coils), mostly lost in darkness.
//
//   const dr = makeDragon(ctx, { body: true, chains: true });
//   scene.add(dr.group); dr.group.position.set(...); dr.group.rotation.y = ...;
//   per frame: dr.update(t, { eyeOpen, pupil, look, headLower, headYaw, runeGlow, mistT, ... })
//
// Local frame (dragon.group): head rests with its jaw line on y = 0, snout pointing +Z, back of the
// skull at z ≈ 0, snout tip at z ≈ 40 (scale 1). Eyes on both sides of the head (gaze ≈ ±X), eye
// centre ≈ (±6.9, 5.4, 13), eyeball radius 4.2 m (visible opening ≈ 7 m tall when fully open).
// The neck leaves the back of the skull toward −Z and curves to +X; coils loop round to −X.
import * as THREE from 'three';
import { mat, makeRng, hash, hash01, TAU, clamp, lerp, smoothstep, noise1, glowTex, V3 } from './core.js';
import { glowSprite, fxUniforms } from './fx.js';
import { envTexture } from './materials.js';
import {
  loftGeometry, taperTube, scaleTex, scaleEmis, scaleNorm, chainTransforms, buildChainMeshes,
  chainMaterials, linkDims, linkGeometry, sagCurve,
} from './x_cavern_util.js';

// ---------------------------------------------------------------- head profile (z: 0 back .. 40 tip)
const K = (keys, z) => { // piecewise smooth interpolation through [z, v] keys
  if (z <= keys[0][0]) return keys[0][1];
  for (let i = 1; i < keys.length; i++) if (z <= keys[i][0]) {
    const [z0, a] = keys[i - 1], [z1, b] = keys[i]; const u = (z - z0) / (z1 - z0); return lerp(a, b, u * u * (3 - 2 * u));
  }
  return keys[keys.length - 1][1];
};
const HW = [[0, 6.6], [5, 8.8], [11, 9.2], [16, 8.6], [22, 7.0], [30, 5.4], [36, 4.4], [39.2, 2.8], [40, 1.2]];
const HT = [[0, 8.5], [5, 13.4], [10, 14.6], [15, 13.0], [20, 9.8], [27, 7.6], [33, 6.6], [36, 7.4], [38.5, 5.4], [40, 2.2]];
const HB = [[0, -0.6], [34, -1.0], [38, -1.8], [40, -3.2]];
export const HEAD = {
  w: (z) => K(HW, z), top: (z) => K(HT, z), bot: (z) => K(HB, z),
  eye: new THREE.Vector3(7.9, 6.6, 13), eyeR: 4.2,
  nostril: new THREE.Vector3(2.4, 6.6, 36.6),
};

function headSections() {
  const secs = [];
  const zs = [];
  for (let z = 0; z <= 40.001; z += 1.25) zs.push(z);
  for (const z of zs) {
    const w = HEAD.w(z), yt = HEAD.top(z), yb = HEAD.bot(z), H = yt - yb;
    const brow = smoothstep(6, 10, z) * (1 - smoothstep(16, 20, z));
    const cheek = smoothstep(2, 8, z) * (1 - smoothstep(14, 22, z));
    const nos = smoothstep(33, 36, z) * (1 - smoothstep(37.5, 39.5, z));
    // right side points from top centre to bottom centre
    const R = [
      [0, yt + 0.4 * (1 - smoothstep(20, 34, z))],            // dorsal crest
      [0.42 * w, yt - 0.06 * H + nos * 0.5],
      [0.82 * w + brow * 2.6, yt - 0.26 * H + brow * 1.2],     // brow ridge (overhangs the eye)
      [0.99 * w, yb + 0.5 * H],
      [0.98 * w + cheek * 1.4, yb + 0.16 * H],                 // cheek
      [0.74 * w, yb],
      [0, yb - 0.05],
    ];
    const sec = [];
    for (let i = 0; i < R.length; i++) sec.push(new THREE.Vector3(R[i][0], R[i][1], z));
    for (let i = R.length - 2; i >= 1; i--) sec.push(new THREE.Vector3(-R[i][0], R[i][1], z));
    secs.push(sec);
  }
  return secs;
}
const JW = [[4, 5.8], [12, 6.6], [20, 5.6], [28, 4.6], [34, 3.4], [36.5, 2.0]];
const JB = [[4, -4.8], [10, -6.6], [18, -6.0], [28, -4.6], [34, -3.6], [36.5, -2.6]];
function jawSections() {
  const secs = [];
  for (let z = 4; z <= 36.501; z += 1.625) {
    const w = K(JW, z), yb = K(JB, z), top = -0.4;
    const R = [[0, top], [0.9 * w, top], [w, (top + yb) * 0.45], [0.62 * w, yb], [0, yb - 0.4]];
    const sec = [];
    for (let i = 0; i < R.length; i++) sec.push(new THREE.Vector3(R[i][0], R[i][1], z));
    for (let i = R.length - 2; i >= 1; i--) sec.push(new THREE.Vector3(-R[i][0], R[i][1], z));
    secs.push(sec);
  }
  return secs;
}

// ---------------------------------------------------------------- eye shader
const EYE_VERT = /* glsl */`
varying vec3 vP; varying vec3 vN; varying vec3 vV;
void main(){
  vP = position;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  vN = normalize(normalMatrix * normal); vV = normalize(-mv.xyz);
  gl_Position = projectionMatrix * mv;
}`;
const EYE_FRAG = /* glsl */`
uniform float uPupil; uniform float uGlow; uniform float uTime; uniform vec3 uKey; uniform float uSpec;
varying vec3 vP; varying vec3 vN; varying vec3 vV;
float hh(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float vnp(vec2 p, float P){ vec2 i = floor(p), f = fract(p); f = f*f*(3.0-2.0*f);
  float x0 = mod(i.x, P), x1 = mod(i.x + 1.0, P);
  return mix(mix(hh(vec2(x0, i.y)), hh(vec2(x1, i.y)), f.x), mix(hh(vec2(x0, i.y + 1.0)), hh(vec2(x1, i.y + 1.0)), f.x), f.y); }
void main(){
  vec3 p = normalize(vP);
  vec2 q = p.xy; float r = length(q);
  float a = atan(q.y, q.x);
  float front = smoothstep(-0.1, 0.25, p.z);
  // --- slit pupil (vertical, pointed ends). uPupil 0 = razor slit, 1 = wide
  float ph = mix(0.70, 0.80, uPupil);
  float pw = mix(0.028, 0.30, uPupil * uPupil);
  float yy = clamp(q.y / ph, -1.0, 1.0);
  float halfW = pw * pow(max(0.0, 1.0 - yy * yy), 0.75);
  float dx = abs(q.x) - halfW;                         // <0 inside pupil
  float aa = fwidth(dx) * 1.2 + 0.002;
  float inPupil = (1.0 - smoothstep(-aa, aa, dx)) * step(abs(q.y), ph);
  // --- iris colour: radial gradient + fibres
  float A = a / 6.2831853 + 0.5;
  float fib = vnp(vec2(A * 90.0, r * 3.0), 90.0) * 0.55 + vnp(vec2(A * 190.0, r * 7.0), 190.0) * 0.3 + vnp(vec2(A * 37.0, r * 1.5), 37.0) * 0.35;
  float streak = pow(vnp(vec2(A * 140.0, r * 2.0 + 3.0), 140.0), 3.0);
  vec3 inner = vec3(1.0, 0.64, 0.14), mid = vec3(0.9, 0.36, 0.03), outer = vec3(0.38, 0.08, 0.005);
  vec3 iris = mix(inner, mid, smoothstep(0.08, 0.42, r));
  iris = mix(iris, outer, smoothstep(0.45, 0.86, r));
  iris *= 0.35 + 0.95 * fib;
  iris += vec3(1.0, 0.62, 0.18) * streak * 0.7 * (1.0 - smoothstep(0.5, 0.9, r));
  // dark crypts + collarette zig-zag ring
  float crypt = smoothstep(0.62, 0.8, vnp(vec2(A * 24.0, r * 5.0), 24.0));
  iris *= 1.0 - crypt * 0.55 * smoothstep(0.3, 0.5, r);
  float coll = 0.34 + 0.035 * sin(a * 23.0) + 0.02 * sin(a * 9.0);
  iris += vec3(1.0, 0.6, 0.15) * 0.4 * exp(-pow((r - coll) / 0.025, 2.0));
  // bright halo just outside the pupil, dark ruff right at its edge
  float halo = exp(-max(dx, 0.0) / 0.07);
  iris += vec3(1.0, 0.66, 0.2) * halo * 0.35 * step(0.0, dx);
  iris *= mix(0.25, 1.0, smoothstep(0.0, 0.03, dx));
  // limbal ring + dark sclera
  float limb = smoothstep(0.80, 0.93, r);
  iris = mix(iris, vec3(0.10, 0.03, 0.005), limb);
  vec3 col = iris * uGlow;
  // pupil: deep, faint red glow at the bottom
  vec3 pup = vec3(0.03, 0.006, 0.0) + vec3(0.18, 0.03, 0.0) * smoothstep(0.0, -0.6, q.y) * uGlow;
  col = mix(col, pup, inPupil);
  col *= front;
  // --- wet cornea: sharp key highlight + soft secondary + faint cool fresnel
  vec3 N = normalize(vN), V = normalize(vV);
  vec3 R = reflect(-V, N);
  float s1 = pow(max(dot(R, normalize(uKey)), 0.0), 900.0);
  float s2 = pow(max(dot(R, normalize(uKey + vec3(-0.5, -0.6, 0.2))), 0.0), 120.0);
  float fres = pow(1.0 - max(dot(N, V), 0.0), 3.0);
  col += vec3(1.0, 0.97, 0.9) * s1 * 4.0 * uSpec + vec3(1.0, 0.9, 0.7) * s2 * 0.12 * uSpec;
  col += vec3(0.25, 0.4, 0.7) * fres * 0.25;
  gl_FragColor = vec4(col, 1.0);
}`;

function makeEyeMaterial() {
  return new THREE.ShaderMaterial({
    vertexShader: EYE_VERT, fragmentShader: EYE_FRAG,
    uniforms: { uPupil: { value: 1 }, uGlow: { value: 1 }, uTime: { value: 0 }, uKey: { value: new THREE.Vector3(0.45, 0.6, 0.65) }, uSpec: { value: 1 } },
  });
}

// ---------------------------------------------------------------- mist (exhale) particles
const MIST_VERT = /* glsl */`
uniform float uT; uniform float uPixelScale; uniform float uSize;
attribute vec4 aSeed; varying float vA;
void main(){
  float delay = aSeed.x * 0.7;
  float age = uT - delay;
  float life = 2.4 + aSeed.y * 1.2;
  vec3 p = position;
  float k = clamp(age / life, 0.0, 1.0);
  vec3 dir = normalize(vec3((aSeed.z - 0.5) * 0.9, -0.15 + (aSeed.w - 0.5) * 0.5, 1.0));
  float dist = 14.0 * (1.0 - pow(1.0 - k, 2.2));
  p += dir * dist; p.y += k * k * 3.0;
  p.x += sin(age * 1.7 + aSeed.x * 20.0) * k * 1.2;
  vA = (age > 0.0 && age < life) ? sin(k * 3.14159) * (1.0 - k * 0.4) : 0.0;
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  gl_Position = projectionMatrix * mv;
  gl_PointSize = clamp(uSize * (0.6 + k * 2.6) * uPixelScale / max(0.01, -mv.z), 0.0, 512.0);
}`;
const MIST_FRAG = /* glsl */`
uniform vec3 uColor; uniform float uStrength; varying float vA;
void main(){
  vec2 c = gl_PointCoord - 0.5; float d = length(c) * 2.0;
  float a = exp(-d * d * 3.5) * vA * uStrength;
  if (a < 0.002) discard;
  gl_FragColor = vec4(uColor * a, a);
}`;
function makeMist({ count = 70, seed = 5, size = 2.2, color = [1.0, 0.72, 0.35] } = {}) {
  const r = makeRng(hash('mist' + seed));
  const pos = new Float32Array(count * 3), sd = new Float32Array(count * 4);
  for (let i = 0; i < count; i++) { pos.set([(r() - 0.5) * 0.8, (r() - 0.5) * 0.6, 0], i * 3); sd.set([r(), r(), r(), r()], i * 4); }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('aSeed', new THREE.BufferAttribute(sd, 4));
  const m = new THREE.ShaderMaterial({
    vertexShader: MIST_VERT, fragmentShader: MIST_FRAG, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    uniforms: { uT: { value: -10 }, uPixelScale: fxUniforms.uPixelScale, uSize: { value: size }, uColor: { value: new THREE.Vector3(...color) }, uStrength: { value: 1 } },
  });
  const pts = new THREE.Points(g, m); pts.frustumCulled = false; pts.renderOrder = 12;
  return { points: pts, set(t, s) { m.uniforms.uT.value = t; m.uniforms.uStrength.value = s; } };
}

// ---------------------------------------------------------------- dragon
/**
 * makeDragon(ctx, { body=true, chains=true, eyeLight=true, lightPower=1, tethers })
 * tethers: optional [[localLoopPointIndex, anchorWorld:Vector3]...] are set via dr.setTetherAnchors().
 */
export function makeDragon(ctx, opts = {}) {
  const o = { body: true, chains: true, eyeLight: true, lightPower: 1, seed: 7, ...opts };
  const group = new THREE.Group(); group.name = 'dragon';
  let api_plateM = null;
  const r = makeRng(hash('dragon' + o.seed));

  // materials
  const sMap = scaleTex(), sEm = scaleEmis(), sN = scaleNorm();
  const skinFor = (rep) => {
    const clone = (tx) => { const c = tx.clone(); c.needsUpdate = true; c.wrapS = c.wrapT = THREE.RepeatWrapping; c.repeat.set(rep[0], rep[1]); return c; };
    return new THREE.MeshStandardMaterial({
      color: 0xffffff, map: clone(sMap), normalMap: clone(sN), normalScale: new THREE.Vector2(0.7, 0.7),
      emissive: 0xffa040, emissiveMap: clone(sEm), emissiveIntensity: 0.12,
      roughness: 0.34, metalness: 0.3, flatShading: true, side: THREE.DoubleSide,
      envMap: envTexture(), envMapIntensity: 0.9,
    });
  };
  const headM = skinFor([1.8, 2.6]);
  const jawM = skinFor([1.6, 1.6]);
  const neckM = skinFor([4, 3]);
  const coilM = skinFor([5, 3]);
  const skinMats = [headM, jawM, neckM, coilM];
  const hornM = new THREE.MeshStandardMaterial({ color: 0x8c8068, roughness: 0.55, metalness: 0.1, flatShading: true });
  const toothM = new THREE.MeshStandardMaterial({ color: 0xcfc2a0, roughness: 0.4, flatShading: true });
  const darkM = new THREE.MeshStandardMaterial({ color: 0x050405, roughness: 0.9 });

  // ---------------- head
  const head = new THREE.Group(); head.name = 'dragonHead';
  const PIV = new THREE.Vector3(0, 5, 2);           // pivot (back of skull) for lowering / yaw
  head.position.copy(PIV); group.add(head);
  const hg = new THREE.Group(); hg.position.copy(PIV).multiplyScalar(-1); hg.scale.set(1, 1, 0.8); head.add(hg);
  const skull = new THREE.Mesh(loftGeometry(headSections(), { uRepeat: 1, vRepeat: 1 }), headM); hg.add(skull);
  const jaw = new THREE.Mesh(loftGeometry(jawSections()), jawM); hg.add(jaw);
  // overlapping horn-like scale plates over the cheeks, brow and around the eyes (real relief for close-ups)
  {
    const plateG = new THREE.CylinderGeometry(1, 1, 1, 6, 1); plateG.rotateX(Math.PI / 2); // hex plate, axis +Z
    const plateM = new THREE.MeshStandardMaterial({ color: 0x1a1922, roughness: 0.28, metalness: 0.35, flatShading: true, emissive: 0xffa040, emissiveIntensity: 0.0, envMap: envTexture(), envMapIntensity: 1.1 });
    // walk each head cross-section's side outline and drop staggered plates along it (both sides)
    const secs = headSections(), picks = [];
    secs.forEach((sec, si) => {
      if (si % 1 !== 0) return;
      const z = sec[0].z; if (z < 3 || z > 25) return;
      const poly = sec.slice(1, 7); // right side, top -> bottom
      const stag = (si % 2) * 0.6;
      for (let j = 0; j < poly.length - 1; j++) {
        const a = poly[j], b = poly[j + 1], L = a.distanceTo(b);
        const nx = -(b.y - a.y) / L, ny = (b.x - a.x) / L; // outward normal (right side)
        for (let d = stag; d < L; d += 1.25) {
          const u = d / L, x = lerp(a.x, b.x, u), y = lerp(a.y, b.y, u);
          if (y < -0.4 || y > HEAD.eye.y + 2.5) continue;
          const de = Math.hypot(x - HEAD.eye.x, y - HEAD.eye.y, z - HEAD.eye.z);
          if (de < HEAD.eyeR * 1.35) continue;
          picks.push([x, y, z, nx, ny, 0], [-x, y, z, -nx, ny, 0]);
        }
      }
    });
    const pm = new THREE.InstancedMesh(plateG, plateM, picks.length);
    const Mx = new THREE.Matrix4(), Q = new THREE.Quaternion(), Q2 = new THREE.Quaternion(), N = V3(), P = V3();
    let k = 0;
    for (const [x, y, z, nx, ny, nz] of picks) {
      N.set(nx, ny + 0.1, nz - 0.12).normalize();           // tilt back/up so each plate overlaps the next like shingles
      const Y = V3(0, 1, 0).addScaledVector(N, -N.y).normalize(), X = V3().crossVectors(Y, N);
      Q.setFromRotationMatrix(new THREE.Matrix4().makeBasis(X, Y, N)); Q2.setFromAxisAngle(N, (r() - 0.5) * 0.25); Q.premultiply(Q2);
      const sz = 0.72 + r() * 0.3;
      P.set(x + nx * 0.06, y + ny * 0.06, z);
      Mx.compose(P, Q, V3(sz * 1.75, sz * 1.45, 0.12)); pm.setMatrixAt(k++, Mx);
    }
    pm.count = k; hg.add(pm);
    api_plateM = plateM;
  }

  // horns (tapered tubes)
  const horn = (pts, r0, seg = 22) => {
    const c = new THREE.CatmullRomCurve3(pts.map((p) => V3(...p)));
    return new THREE.Mesh(taperTube(c, (s) => r0 * Math.pow(1 - s, 0.85) + 0.08, { steps: seg, radial: 7 }), hornM);
  };
  for (const sx of [1, -1]) {
    hg.add(horn([[sx * 4.6, 12.0, 6], [sx * 6.8, 16.0, -2], [sx * 9.0, 18.6, -11], [sx * 10.4, 22.0, -20], [sx * 9.6, 27.0, -27]], 3.0, 26));
    hg.add(horn([[sx * 7.6, 4.6, 4], [sx * 10, 4.2, -3], [sx * 12.0, 5.6, -9], [sx * 12.6, 8.2, -13]], 1.3, 14));
    hg.add(horn([[sx * 8.5, 1.2, 6], [sx * 10.4, -0.5, 0], [sx * 11.4, 0.4, -5]], 0.9, 10));
    // bony brow ridge shelf over the eye
    hg.add(new THREE.Mesh(taperTube(new THREE.CatmullRomCurve3([V3(sx * 6.5, 12.6, 5), V3(sx * 10.2, 11.6, 10), V3(sx * 11.0, 10.6, 14), V3(sx * 10.0, 9.4, 19), V3(sx * 7.6, 8.6, 23)]),
      (s) => 1.5 * Math.sin(Math.PI * Math.min(1, s * 1.1 + 0.05)) + 0.2, { steps: 18, radial: 7, squash: () => [1.4, 0.8] }), headM));
    // cheek frill: fan of blades behind the jaw
    for (let k = 0; k < 5; k++) {
      const a = -0.5 + k * 0.32;
      const fin = new THREE.Mesh(new THREE.ConeGeometry(0.9, 6.5 - Math.abs(k - 2) * 0.9, 4), hornM);
      fin.scale.set(1, 1, 0.3);
      fin.position.set(sx * 9.4, 2.5 + Math.sin(a) * 3.0, 3.5 - Math.cos(a) * 1.0);
      fin.rotation.set(-Math.PI / 2 - 0.25 + a * 0.6, 0, -sx * 0.55); fin.rotateX(0);
      hg.add(fin);
    }
    // lower jaw fangs pointing up (outside)
    for (let k = 0; k < 6; k++) {
      const z = 18 + k * 3.1;
      const L = k === 4 ? 3.2 : 1.3;
      const tooth = new THREE.Mesh(new THREE.ConeGeometry(k === 4 ? 0.5 : 0.3, L, 5), toothM);
      tooth.position.set(sx * K(JW, z) * 0.86, -0.4 + L / 2 - 0.2, z); tooth.rotation.z = -sx * 0.06; hg.add(tooth);
    }
    // nostril ridge
    const nr = new THREE.Mesh(new THREE.SphereGeometry(1, 10, 8), headM); nr.scale.set(1.3, 0.9, 2.2);
    nr.position.set(sx * HEAD.nostril.x * 1.05, HEAD.nostril.y + 0.2, HEAD.nostril.z - 0.6); hg.add(nr);
    // brow spikes over the eye
    for (let k = 0; k < 4; k++) {
      const z = 9 + k * 2.4;
      const sp = new THREE.Mesh(new THREE.ConeGeometry(0.55 - k * 0.07, 2.8 - k * 0.35, 5), hornM);
      sp.position.set(sx * (HEAD.w(z) * 0.82 + 2.6), HEAD.top(z) - 2.2, z);
      sp.rotation.set(-1.0, 0, -sx * 0.5); hg.add(sp);
    }
    // teeth along the upper lip
    for (let k = 0; k < 11; k++) {
      const z = 15 + k * 2.15 + (r() - 0.5) * 0.5;
      const big = k === 8 || k === 9;
      const L = big ? 4.4 : 1.6 + r() * 1.0;
      const tooth = new THREE.Mesh(new THREE.ConeGeometry(big ? 0.55 : 0.32, L, 5), toothM);
      tooth.position.set(sx * HEAD.w(z) * 0.8, HEAD.bot(z) - L / 2 + 0.3, z);
      tooth.rotation.set(Math.PI + 0.1, 0, sx * 0.08); hg.add(tooth);
    }
    // nostril (dark recess + rim)
    const nos = new THREE.Mesh(new THREE.SphereGeometry(1, 12, 8), darkM);
    nos.scale.set(0.95, 0.55, 1.4); nos.position.set(sx * HEAD.nostril.x * 1.1, HEAD.nostril.y + 0.85, HEAD.nostril.z + 0.4); nos.rotation.z = sx * 0.4; hg.add(nos);
  }
  // dorsal ridge spikes on the skull
  for (let k = 0; k < 5; k++) {
    const z = 2 + k * 3.2;
    const sp = new THREE.Mesh(new THREE.ConeGeometry(0.9 - k * 0.1, 3.6 - k * 0.4, 5), hornM);
    sp.position.set(0, HEAD.top(z) + 1.2, z); sp.rotation.x = -0.9; hg.add(sp);
  }

  // ---------------- eyes (both sides)
  const eyeMat = makeEyeMaterial();
  const lidM = skinFor([1.5, 1]);
  lidM.side = THREE.DoubleSide;
  const rimM = new THREE.MeshStandardMaterial({ color: 0x120c0a, roughness: 0.3, metalness: 0.1 });
  const eyes = [];
  for (const sx of [1, -1]) {
    const eg = new THREE.Group();
    eg.position.set(sx * HEAD.eye.x, HEAD.eye.y, HEAD.eye.z);
    // gaze: outward (±X), a little forward and down
    eg.rotation.set(0, sx * (Math.PI / 2 - 0.32), 0);
    eg.rotateX(0.08);
    eg.scale.set(1, 1, 0.6);
    hg.add(eg);
    const R = HEAD.eyeR;
    const ball = new THREE.Mesh(new THREE.SphereGeometry(R, 64, 48), eyeMat); eg.add(ball);
    // lids: hemispherical shells with the pole on the eye's X axis -> rotate about X to open
    const mkLid = (upper) => {
      const lg = new THREE.Group();
      const geo = new THREE.SphereGeometry(R * (upper ? 1.035 : 1.025), 40, 20, upper ? -Math.PI / 2 : Math.PI / 2, Math.PI);
      geo.rotateZ(-Math.PI / 2);
      lg.add(new THREE.Mesh(geo, lidM));
      // thick rounded lid edge
      const rimGeo = new THREE.TorusGeometry(R * (upper ? 1.035 : 1.025), R * 0.07, 8, 40, Math.PI);
      rimGeo.rotateX(Math.PI / 2);
      const rim = new THREE.Mesh(rimGeo, lidM); lg.add(rim);
      const wet = new THREE.Mesh(new THREE.TorusGeometry(R * (upper ? 1.0 : 0.99), R * 0.025, 5, 40, Math.PI).rotateX(Math.PI / 2), rimM); lg.add(wet);
      eg.add(lg); return lg;
    };
    const up = mkLid(true), lo = mkLid(false);
    // fleshy socket ring framing the eye (hides the eyeball silhouette)
    const sock = new THREE.Mesh(new THREE.TorusGeometry(R * 0.92, R * 0.32, 12, 48), lidM);
    sock.position.z = R * 0.3; sock.scale.set(1.1, 0.98, 1); eg.add(sock);
    const shadowRing = new THREE.Mesh(new THREE.TorusGeometry(R * 0.86, R * 0.07, 6, 48), darkM); shadowRing.position.z = R * 0.62; eg.add(shadowRing);
    // glowing slit (seen when barely open)
    const slit = glowSprite(0xffb040, 1, 0); slit.material = slit.material.clone();
    slit.position.set(0, 0, R * 1.12); eg.add(slit);
    eyes.push({ eg, ball, up, lo, slit, sx });
  }
  let eyeLight = null;
  if (o.eyeLight) {
    // spot from the eye forward: floods what the eye looks at, not the dragon's own face
    eyeLight = new THREE.SpotLight(0xffa83a, 0, 0, 1.05, 0.85, 2);
    hg.add(eyeLight, eyeLight.target);
    hg.updateMatrixWorld(true);
    const eq = eyes[0].eg.quaternion, ep = eyes[0].eg.position;
    const gz = V3(0, 0, 1).applyQuaternion(eq);
    eyeLight.position.copy(ep).addScaledVector(gz, HEAD.eyeR * 0.9);
    eyeLight.target.position.copy(ep).addScaledVector(gz, 60);
  }
  // halo sprite in front of the main eye (bloom helper, large soft)
  const eyeHalo = glowSprite(0xff9a30, 26, 0); eyeHalo.material = eyeHalo.material.clone();
  eyes[0].eg.add(eyeHalo); eyeHalo.position.set(0, 0, HEAD.eyeR + 1.5);

  // ---------------- mist from nostrils
  const mists = [1, -1].map((sx, k) => {
    const m = makeMist({ seed: 5 + k, count: 40, size: 1.8, color: [0.26, 0.15, 0.05] });
    m.points.position.set(sx * HEAD.nostril.x, HEAD.nostril.y, HEAD.nostril.z + 1.5);
    m.points.rotation.set(0.25, sx * 0.25, 0);
    hg.add(m.points); return m;
  });

  // ---------------- neck + body coils
  const body = new THREE.Group(); group.add(body);
  let neckCurve = null;
  if (o.body) {
    neckCurve = new THREE.CatmullRomCurve3([V3(0, 4.5, 6), V3(0, 6, -6), V3(3, 9, -22), V3(12, 12.5, -40), V3(26, 12, -58), V3(42, 9, -74), V3(60, 6, -86)]);
    const neck = new THREE.Mesh(taperTube(neckCurve, (s) => lerp(8.2, 15, smoothstep(0, 0.8, s)), {
      steps: 48, radial: 16, uRepeat: 7, vRepeat: 4, capStart: false,
      squash: () => [1.05, 0.92], bump: (s, a) => 1 + 0.04 * Math.sin(a * 3 + s * 20),
    }), neckM);
    body.add(neck);
    // dorsal spikes along the neck top
    const P = V3(), T = V3();
    for (let k = 0; k < 16; k++) {
      const s = 0.06 + k * 0.055;
      neckCurve.getPointAt(s, P); neckCurve.getTangentAt(s, T);
      const rr = lerp(8.2, 15, smoothstep(0, 0.8, s)) * 0.92;
      const sp = new THREE.Mesh(new THREE.ConeGeometry(1.3 + s * 1.4, 5 + s * 4 + (k % 2) * 1.5, 5), hornM);
      sp.position.copy(P).add(V3(0, rr + 1.5, 0));
      sp.quaternion.setFromUnitVectors(V3(0, 1, 0), V3(0, 1, 0).addScaledVector(T, -0.9).normalize());
      body.add(sp);
    }
    // huge coil looping behind and round to the left, ending as a tail on the floor
    const coil = new THREE.CatmullRomCurve3([V3(60, 6, -86), V3(40, 10, -112), V3(5, 12, -118), V3(-30, 11, -100), V3(-50, 9, -70), V3(-52, 7, -38), V3(-42, 5, -12), V3(-26, 3.2, 2), V3(-14, 2.4, 8)]);
    const coilM2 = new THREE.Mesh(taperTube(coil, (s) => lerp(15, 2.2, Math.pow(s, 1.1)), { steps: 64, radial: 14, uRepeat: 12, vRepeat: 4, capStart: false, squash: () => [1.1, 0.8] }), coilM);
    body.add(coilM2);
    for (let k = 0; k < 18; k++) {
      const s = 0.04 + k * 0.052;
      const Pp = coil.getPointAt(s), Tt = coil.getTangentAt(s);
      const rr = lerp(15, 2.2, Math.pow(s, 1.1)) * 0.8;
      const sp = new THREE.Mesh(new THREE.ConeGeometry(0.4 + rr * 0.14, 1.6 + rr * 0.45, 5), hornM);
      sp.position.copy(Pp).add(V3(0, rr + 0.6, 0));
      sp.quaternion.setFromUnitVectors(V3(0, 1, 0), V3(0, 1, 0).addScaledVector(Tt, -0.8).normalize());
      body.add(sp);
    }
    // shoulder mass
    const sh = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14), coilM); sh.scale.set(26, 18, 22); sh.position.set(52, 6, -84); body.add(sh);
  }

  // ---------------- chains (loops round snout + neck, tethers to the floor)
  const cm = chainMaterials();
  const chainGroup = new THREE.Group(); group.add(chainGroup);
  const snoutLoops = [];
  const tetherDefs = [];
  if (o.chains) {
    // loops around the muzzle (head local, move with the head)
    const loopAt = (z, pad, sc, seed) => {
      const w = HEAD.w(z) + pad, top = HEAD.top(z) + pad * 0.8, bot = K(JB, z) - pad * 0.8;
      const cy = (top + bot) / 2, ry = (top - bot) / 2;
      const pts = [];
      for (let i = 0; i < 24; i++) { const a = (i / 24) * TAU; pts.push(V3(Math.cos(a) * w, cy + Math.sin(a) * ry, z + Math.sin(a * 2) * 0.3)); }
      const c = new THREE.CatmullRomCurve3(pts, true);
      const tr = chainTransforms(c, { scale: sc, seed, up: V3(0, 0, 1) });
      const meshes = buildChainMeshes([tr], cm, { scale: sc, runeEvery: 2 });
      hg.add(meshes.group); snoutLoops.push({ z, w, cy, ry });
      return { w, cy, ry, z };
    };
    const L1 = loopAt(26.5, 1.3, 0.42, 11);
    loopAt(31.5, 1.1, 0.36, 12);
    // neck loops (static, body)
    if (neckCurve) {
      for (const [s, sc, seed] of [[0.1, 0.7, 21], [0.24, 0.8, 22]]) {
        const P = neckCurve.getPointAt(s), T = neckCurve.getTangentAt(s).normalize();
        const rr = lerp(8.2, 15, smoothstep(0, 0.8, s)) + 1.6 * sc;
        const N = V3(0, 1, 0).addScaledVector(T, -T.y).normalize(), B = V3().crossVectors(T, N);
        const pts = [];
        for (let i = 0; i < 24; i++) { const a = (i / 24) * TAU; pts.push(P.clone().addScaledVector(N, Math.sin(a) * rr * 0.95).addScaledVector(B, Math.cos(a) * rr * 1.08)); }
        const tr = chainTransforms(new THREE.CatmullRomCurve3(pts, true), { scale: sc, seed, up: T });
        chainGroup.add(buildChainMeshes([tr], cm, { scale: sc, runeEvery: 3 }).group);
      }
    }
    // dynamic tethers from the muzzle loop to floor anchors (rebuilt per frame; few links)
    const tetherScale = 0.55;
    for (const sx of [1, -1]) {
      const local = V3(sx * (L1.w + 0.3), L1.cy - L1.ry * 0.35, L1.z);
      tetherDefs.push({ local, anchor: V3(sx * 34, -1, 40), scale: tetherScale, seed: 30 + sx });
    }
    const geo = linkGeometry(tetherScale);
    for (const td of tetherDefs) {
      td.maxN = 40;
      td.iron = new THREE.InstancedMesh(geo, cm.iron, td.maxN); td.rune = new THREE.InstancedMesh(geo, cm.rune, td.maxN);
      for (const im of [td.iron, td.rune]) { im.frustumCulled = false; im.count = 0; chainGroup.add(im); }
    }
  }

  // ---------------- update
  const _v = V3(), _w = V3(), _m = new THREE.Matrix4(), _inv = new THREE.Matrix4(), _one = V3(1, 1, 1);
  const state = {};
  const api = {
    group, head, body, eyes, eyeLight, eyeMat, mats: { skin: skinMats, chain: cm, horn: hornM }, neckCurve, tetherDefs,
    /** World position of the (+X side) eye centre. */
    eyeWorld(t = V3()) { group.updateMatrixWorld(true); return eyes[0].eg.getWorldPosition(t); },
    /** World unit vector of the main eye's gaze (rest, before saccades). */
    eyeDirWorld(t = V3()) { group.updateMatrixWorld(true); const q = new THREE.Quaternion(); eyes[0].eg.getWorldQuaternion(q); return t.set(0, 0, 1).applyQuaternion(q).normalize(); },
    /** World position of the gaze-front of the main eye (on the cornea). */
    eyeFrontWorld(t = V3()) { group.updateMatrixWorld(true); return eyes[0].eg.localToWorld(t.set(0, 0, HEAD.eyeR)); },
    snoutWorld(t = V3()) { group.updateMatrixWorld(true); return hg.localToWorld(t.set(0, 3.2, 40.5)); },
    nostrilWorld(t = V3(), side = 1) { group.updateMatrixWorld(true); return hg.localToWorld(t.set(side * HEAD.nostril.x, HEAD.nostril.y, HEAD.nostril.z + 1)); },
    headLocalToWorld(v) { group.updateMatrixWorld(true); return hg.localToWorld(v.clone()); },
    /** Set floor anchors (world) for the two muzzle tethers. */
    setTetherAnchors(list) { list.forEach((a, i) => { if (tetherDefs[i]) tetherDefs[i].anchor.copy(a); }); },
    /**
     * state: eyeOpen 0..1, pupil 0..1 (1 wide, 0 slit), look: world Vector3 | null, headLower 0..1,
     * headYaw (rad), headPitch (rad), runeGlow 0..1, scaleGlow (gold edge emissive), breath (amp, default 1),
     * blink 0..1 (extra closing), mistT (s since exhale start), mist (strength), eyeLight (mult), glow (iris mult)
     */
    update(t, s = {}) {
      const S = { env: 1, headLift: 0, eyeOpen: 1, pupil: 0.6, look: null, headLower: 0, headYaw: 0, headPitch: 0, runeGlow: 0.1, scaleGlow: 0.12, breath: 1, blink: 0, mistT: -10, mist: 1, eyeLight: 1, glow: 1, saccade: 1, ...s };
      // breathing (slow, huge)
      const br = Math.sin(t * 0.9) * S.breath;
      head.position.set(PIV.x, PIV.y + br * 0.12 - 1.6 * S.headLower + S.headLift, PIV.z + 4.0 * S.headLower);
      head.rotation.set(0.12 * S.headLower + S.headPitch + br * 0.004, S.headYaw, 0);
      body.scale.set(1, 1 + br * 0.004, 1);
      // eyelids
      const open = clamp(S.eyeOpen * (1 - S.blink), 0, 1);
      const R = HEAD.eyeR;
      for (const e of eyes) {
        e.up.rotation.x = -(0.035 + 0.78 * open);
        e.lo.rotation.x = 0.035 + 0.5 * open;
        // gaze tracking with micro-saccades
        let yaw = 0, pitch = 0;
        if (S.look) {
          e.eg.updateMatrixWorld(true);
          _inv.copy(e.eg.matrixWorld).invert();
          _v.copy(S.look).applyMatrix4(_inv);
          yaw = clamp(Math.atan2(_v.x, _v.z), -0.4, 0.4); pitch = clamp(-Math.atan2(_v.y, Math.hypot(_v.x, _v.z)), -0.3, 0.3);
        }
        const sk = Math.floor(t * 1.6);
        const sacX = (hash01(sk, 'sx') - 0.5) * 0.05 * S.saccade, sacY = (hash01(sk, 'sy') - 0.5) * 0.035 * S.saccade;
        e.ball.rotation.set(pitch + sacY, yaw + sacX, 0, 'YXZ');
        const sl = smoothstep(0.0, 0.04, open) * (1 - smoothstep(0.08, 0.35, open));
        e.slit.material.opacity = sl * 0.9 * S.glow;
        e.slit.scale.set(R * 3.4, R * 0.35 + open * R * 2, 1);
      }
      eyeMat.uniforms.uPupil.value = S.pupil;
      eyeMat.uniforms.uGlow.value = S.glow * (0.92 + 0.08 * Math.sin(t * 2.3));
      eyeMat.uniforms.uTime.value = t;
            const lightK = smoothstep(0.0, 0.6, open) * S.eyeLight * S.glow;
      if (eyeLight) eyeLight.intensity = 2600 * o.lightPower * lightK;
      eyeHalo.material.opacity = 0.05 * lightK;
      for (const m of skinMats) m.emissiveIntensity = S.scaleGlow;
      if (api_plateM) api_plateM.emissiveIntensity = S.scaleGlow * 0.15;
      for (const m of skinMats) m.envMapIntensity = 0.9 * S.env; lidM.envMapIntensity = 0.9 * S.env;
      if (api_plateM) api_plateM.envMapIntensity = 1.1 * S.env;
      lidM.emissiveIntensity = S.scaleGlow;
      cm.rune.emissiveIntensity = 0.12 + 2.6 * S.runeGlow * (0.8 + 0.2 * Math.sin(t * 3.1));
      // mist
      mists.forEach((m, k) => m.set(S.mistT - k * 0.05, S.mist));
      // tethers
      if (tetherDefs.length) {
        group.updateMatrixWorld(true);
        _inv.copy(group.matrixWorld).invert();
        for (const td of tetherDefs) {
          const a = hg.localToWorld(td.local.clone()).applyMatrix4(_inv);      // group-local
          const b = td.anchor.clone().applyMatrix4(_inv);
          const sag = a.distanceTo(b) * 0.12;
          const trs = chainTransforms(sagCurve(a, b, sag, 10), { scale: td.scale, seed: td.seed });
          let ni = 0, nr = 0;
          for (const tr of trs.slice(0, td.maxN)) {
            _m.compose(tr.pos, tr.quat, _one);
            if (tr.i % 3 === 1) td.rune.setMatrixAt(nr++, _m); else td.iron.setMatrixAt(ni++, _m);
          }
          td.iron.count = ni; td.rune.count = nr;
          td.iron.instanceMatrix.needsUpdate = true; td.rune.instanceMatrix.needsUpdate = true;
        }
      }
      Object.assign(state, S);
    },
  };
  api.update(0, {});
  return api;
}

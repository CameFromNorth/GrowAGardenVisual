// Vast frozen lake under stars + aurora (s15–s17).
//
//   const lk = buildLake(ctx, { scene });   // geometry, lights, fog, sky
//   per frame: lk.update(t)                 // sky/aurora, fog drift, ice glow/cracks uniforms
//
// Layout (metres, Y up): Elin's kneeling spot K = (0, 0, 0) on the ice (y = 0). The south shore (the way
// she came) is toward +Z at z ≈ LAKE.shoreZ (+30); the lake stretches north (-Z) ~230 m to the far shore,
// ringed by black pines and jagged mountains. Moon high in the NNW (LAKE.moonDir), aurora across the
// northern sky. Town lights tiny on the far south-east horizon (LAKE.townPos).
// Ice effects (all pure, set per frame): setGlow(v) (under-ice light pulse at K), setCracks(p 0..1)
// (branching glowing fractures racing out from K), setHole(r) (ice cut-out at K for the shatter).
import * as THREE from 'three';
import { mat, canvasTex, normalTexFromHeight, makeRng, hash, TAU, lerp, clamp, noise1 } from './core.js';
import { makeParticles, glowSprite, makeGlowPoints } from './fx.js';
import { glowTex } from './core.js';
import { SKY_GLSL, makeNightSky, makeMountains, makePines, makeFootprints, stepsAlong } from './x_lake_common.js';
import { mat as MM, applyEnv } from './materials.js';
import { snowfall, groundMist } from './weather.js';

const LC = { cx: 0, cz: -150 };
/** irregular shoreline radius around the lake centre; a = atan2(dx, dz) */
export function shoreR(a) { return 172 + 16 * Math.sin(a * 3 + 0.7) + 9 * Math.sin(a * 5 + 2.1) + 4 * Math.sin(a * 11 + 0.3); }
const shoreZ = LC.cz + shoreR(0);
export const LAKE = {
  K: new THREE.Vector3(0, 0, 0), center: new THREE.Vector3(LC.cx, 0, LC.cz), shoreZ,
  moonDir: new THREE.Vector3(-0.2, 0.52, -0.83).normalize(),
  townPos: new THREE.Vector3(250, 0, 420),
};
/** hole outline (radius multiplier) for the shatter, shared by shader and shard builder */
export const holeShape = (a) => 1 + 0.16 * Math.sin(a * 5 + 1.3) + 0.09 * Math.sin(a * 11 + 0.4) + 0.05 * Math.sin(a * 17 + 2.1);

/** Terrain height of the shore/snowfield at world x,z (0 on the ice). */
export function terrainHeight(x, z) {
  const dx = x - LC.cx, dz = z - LC.cz;
  const a = Math.atan2(dx, dz), d = Math.hypot(dx, dz) - shoreR(a);
  if (d <= 0) return -0.06;
  const bank = 0.7 * (1 - Math.exp(-d / 2.2));
  const drifts = 0.35 * Math.max(0, Math.sin(a * 40 + d * 0.5)) * Math.exp(-d / 12);
  const far = Math.min(14, Math.pow(d / 70, 1.3) * 5) + Math.max(0, noise1(a * 6, 3)) * Math.min(1, d / 150) * 12;
  const roll = noise1(a * 18 + d * 0.03, 5) * Math.min(1, d / 40) * 3;
  return bank + drifts + far + roll;
}

// ------------------------------------------------------------------ textures
function frostDraw(g, w, h) {
  const r = makeRng(404);
  g.fillStyle = '#000'; g.fillRect(0, 0, w, h);
  // mottled cloudy patches
  for (let i = 0; i < 90; i++) {
    const x = r() * w, y = r() * h, rad = 20 + r() * 90;
    const gr = g.createRadialGradient(x, y, 0, x, y, rad);
    gr.addColorStop(0, `rgba(255,255,255,${0.06 + r() * 0.1})`); gr.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = gr;
    for (const ox of [-w, 0, w]) for (const oy of [-h, 0, h]) g.fillRect(x - rad + ox, y - rad + oy, rad * 2, rad * 2);
  }
  // fine veins (random walks, wrapped)
  g.lineCap = 'round';
  for (let i = 0; i < 70; i++) {
    let x = r() * w, y = r() * h, a = r() * TAU;
    const n = 20 + Math.floor(r() * 50), wd = 0.6 + r() * 1.4, al = 0.25 + r() * 0.45;
    g.strokeStyle = `rgba(255,255,255,${al})`; g.lineWidth = wd;
    for (let k = 0; k < n; k++) {
      const nx = x + Math.cos(a) * (5 + r() * 9), ny = y + Math.sin(a) * (5 + r() * 9);
      for (const ox of [-w, 0, w]) for (const oy of [-h, 0, h]) { g.beginPath(); g.moveTo(x + ox, y + oy); g.lineTo(nx + ox, ny + oy); g.stroke(); }
      x = nx; y = ny; a += (r() - 0.5) * 0.9;
      if (r() < 0.12) { // feathery side twig
        const ba = a + (r() < 0.5 ? 1 : -1) * (0.6 + r() * 0.6), bl = 6 + r() * 14;
        g.beginPath(); g.moveTo(x, y); g.lineTo(x + Math.cos(ba) * bl, y + Math.sin(ba) * bl); g.stroke();
      }
    }
  }
  // frost flowers (star bursts)
  for (let i = 0; i < 26; i++) {
    const x = r() * w, y = r() * h, n = 5 + Math.floor(r() * 5), L = 6 + r() * 16;
    g.strokeStyle = `rgba(255,255,255,${0.35 + r() * 0.4})`; g.lineWidth = 0.8;
    for (let k = 0; k < n; k++) { const a = (k / n) * TAU + r() * 0.4; g.beginPath(); g.moveTo(x, y); g.lineTo(x + Math.cos(a) * L, y + Math.sin(a) * L); g.stroke(); }
  }
  // trapped bubbles
  for (let i = 0; i < 160; i++) { g.fillStyle = `rgba(255,255,255,${0.2 + r() * 0.4})`; g.beginPath(); g.arc(r() * w, r() * h, 0.8 + r() * 2.5, 0, TAU); g.fill(); }
}
const frostTex = () => canvasTex('xfrost', 1024, 1024, frostDraw, { srgb: false, repeat: [1, 1] });

/**
 * Glowing crack network around the centre: R = crack coverage, G = R * arrival (0..1 normalised path length
 * from the centre), so a blurred (mip) sample still yields a valid arrival = G/R for the soft halo.
 */
function crackTex(seed = 7) {
  return canvasTex('xcracks' + seed, 2048, 2048, (g, S) => {
    g.fillStyle = '#000'; g.fillRect(0, 0, S, S);
    const r = makeRng(hash('cracks' + seed));
    const segs = [];
    const C = S / 2;
    const grow = (x, y, ang, len, w, arr0, depth) => {
      let L = 0;
      while (L < len) {
        const step = 5 + r() * 11;
        ang += (r() - 0.5) * 0.55;
        const nx = x + Math.cos(ang) * step, ny = y + Math.sin(ang) * step;
        segs.push([x, y, nx, ny, arr0 + L + step, w * (1 - 0.55 * L / len)]);
        if (depth < 3 && r() < 0.06) grow(nx, ny, ang + (r() < 0.5 ? 1 : -1) * (0.45 + r() * 0.7), (len - L) * (0.35 + r() * 0.45), w * 0.7, arr0 + L + step, depth + 1);
        x = nx; y = ny; L += step;
        if (x < 4 || y < 4 || x > S - 4 || y > S - 4) break;
      }
    };
    const N = 9;
    for (let i = 0; i < N; i++) grow(C, C, (i / N) * TAU + (r() - 0.5) * 0.35, S * (0.36 + r() * 0.14), 2.6, 0, 0);
    // tiny starburst of short cracks right under her
    for (let i = 0; i < 9; i++) grow(C, C, r() * TAU, 30 + r() * 50, 1.6, 0, 2);
    // circumferential cracks linking radials (ice fractures in rings)
    for (const R0 of [70, 150, 260, 420, 600]) {
      let a = r() * TAU; const end = a + TAU * (0.5 + r() * 0.4);
      let x = C + Math.cos(a) * R0, y = C + Math.sin(a) * R0;
      while (a < end) {
        a += 0.04 + r() * 0.06;
        if (r() < 0.12) { a += 0.25 + r() * 0.4; x = C + Math.cos(a) * R0; y = C + Math.sin(a) * R0; continue; }
        const rr = R0 * (1 + (r() - 0.5) * 0.08);
        const nx = C + Math.cos(a) * rr, ny = C + Math.sin(a) * rr;
        segs.push([x, y, nx, ny, R0 * 1.18 + 12, 1.2]);
        x = nx; y = ny;
      }
    }
    let maxA = 0; for (const s of segs) maxA = Math.max(maxA, s[4]);
    g.lineCap = 'round'; g.lineJoin = 'round';
    for (const [x0, y0, x1, y1, a, w] of segs) {
      const k = Math.min(1, a / maxA);
      g.strokeStyle = `rgb(255,${Math.round(255 * k)},0)`; g.lineWidth = Math.max(0.9, w);
      g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
    }
  }, { srgb: false });
}

// ------------------------------------------------------------------ ice material
/**
 * makeIceMaterial(skyUniforms, shared?) -> { material, uniforms }. If `shared` (uniforms of another ice
 * material) is passed, all uniforms except uHoleR are shared (used for shards).
 */
export function makeIceMaterial(skyU, shared = null) {
  const own = shared ? { ...shared, uHoleR: { value: 0 } } : {
    uFrost: { value: frostTex() }, uCrackTex: { value: crackTex(7) },
    uCrackC: { value: new THREE.Vector2(0, 0) }, uCrackSize: { value: 64 }, uCrack: { value: 0 }, uCrackI: { value: 1.0 },
    uGlow: { value: 0 }, uGlowC: { value: new THREE.Vector2(0, 0) }, uGlowR: { value: 2.6 }, uGlowDepth: { value: 0.7 },
    uHoleR: { value: 0 }, uHoleC: { value: new THREE.Vector2(0, 0) }, uRefl: { value: 1.0 }, uFrostAmt: { value: 1.0 },
    uTimeI: { value: 0 },
  };
  const iceTex = MM.textures('ice', { repeat: [700, 700] });
  const m = new THREE.MeshStandardMaterial({ color: 0x0c1c3a, roughness: 0.14, metalness: 0.0, normalMap: iceTex.normalMap, normalScale: new THREE.Vector2(0.25, 0.25), roughnessMap: iceTex.roughnessMap });
  m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, skyU, own);
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vXW;')
      .replace('#include <project_vertex>', '#include <project_vertex>\nvXW = (modelMatrix * vec4(transformed, 1.0)).xyz;');
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', `#include <common>
varying vec3 vXW;
uniform sampler2D uFrost, uCrackTex; uniform vec2 uCrackC, uGlowC, uHoleC; uniform float uCrackSize, uCrack, uCrackI, uGlow, uGlowR, uGlowDepth, uHoleR, uRefl, uFrostAmt, uTimeI;
${SKY_GLSL}
float xFrostF; vec3 xIceEmis;
float xHole(float a){ return 1.0 + 0.16*sin(a*5.0+1.3) + 0.09*sin(a*11.0+0.4) + 0.05*sin(a*17.0+2.1); }
`)
      .replace('#include <clipping_planes_fragment>', `#include <clipping_planes_fragment>
if (uHoleR > 0.0) { vec2 q = vXW.xz - uHoleC; float ha = atan(q.x, q.y); if (length(q) < uHoleR * xHole(ha)) discard; }
`)
      .replace('#include <map_fragment>', `#include <map_fragment>
{
  vec2 p = vXW.xz;
  float f1 = texture2D(uFrost, p / 7.0).r, f2 = texture2D(uFrost, p / 23.0 + vec2(0.37, 0.71)).r;
  float f3 = texture2D(uFrost, p / 61.0 + vec2(0.11, 0.53)).r;
  xFrostF = clamp(f1 * 0.55 + f2 * 0.55 + f3 * 0.5, 0.0, 1.0) * uFrostAmt;
  diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.55, 0.65, 0.82), xFrostF * 0.55);
  vec3 Vw = normalize(cameraPosition - vXW);
  // fake sky reflection (aurora, moon glow, stars-free gradient), slightly roughened by the frost
  vec3 nrm = normalize(vec3((f1 - 0.5) * 0.05, 1.0, (f2 - 0.5) * 0.05));
  vec3 R = reflect(-Vw, nrm);
  R.y = abs(R.y);
  float fres = 0.04 + 0.96 * pow(1.0 - clamp(Vw.y, 0.0, 1.0), 5.0);
  float mR = max(0.0, dot(R, uMoonDir));
  vec3 refl = xSky(R) * 1.25 + vec3(0.7, 0.75, 0.9) * pow(mR, 300.0) * 3.0;
  xIceEmis = refl * fres * uRefl * (1.0 - xFrostF * 0.6) * mix(0.5, 1.0, smoothstep(0.0, 0.25, R.y));
  // under-ice glow seen through the ice with parallax (it sits below the surface)
  if (uGlow > 0.0) {
    vec2 pd = vXW.xz - Vw.xz / max(Vw.y, 0.4) * uGlowDepth;
    float d = length(pd - uGlowC);
    float cn = xvn(pd * 1.1 + vec2(uTimeI * 0.4, -uTimeI * 0.3)) * xvn(pd * 2.3 - vec2(uTimeI * 0.2, uTimeI * 0.5));
    float caus = 0.2 + 1.6 * smoothstep(0.08, 0.55, cn);
    float gm = exp(-d * d / (uGlowR * uGlowR * 0.3)), bm = exp(-d * d / (uGlowR * uGlowR * 2.4));
    vec3 gcol = vec3(1.0, 0.5, 0.1) * gm * 0.95 + vec3(0.06, 0.3, 1.0) * bm * (1.0 - gm) * 0.4
              + vec3(0.05, 0.2, 0.55) * exp(-d / (uGlowR * 3.0)) * 0.1;
    xIceEmis += gcol * uGlow * caus * (0.8 + xFrostF * 0.25);
  }
  // glowing fracture network
  if (uCrack > 0.0) {
    vec2 cuv = (vXW.xz - uCrackC) / uCrackSize + 0.5;
    if (cuv.x > 0.0 && cuv.y > 0.0 && cuv.x < 1.0 && cuv.y < 1.0) {
      vec4 cs = texture2D(uCrackTex, cuv);
      vec4 chs = texture2D(uCrackTex, cuv, 2.0);
      float arr = cs.g / max(cs.r, 0.004), arrH = chs.g / max(chs.r, 0.002);
      float on = smoothstep(arr, arr + 0.012, uCrack);
      float onH = smoothstep(arrH, arrH + 0.05, uCrack);
      float tip = exp(-max(uCrack - arr, 0.0) * 18.0) * on;
      float core = cs.r * on;
      float coreS = smoothstep(0.35, 0.9, cs.r) * on; // crisp centre of the line
      vec3 cc = mix(vec3(0.75, 0.88, 1.0), vec3(1.0, 0.95, 0.85), tip) * coreS * (0.55 + 1.6 * tip) + vec3(1.0, 0.6, 0.18) * core * 0.35;
      vec3 hc = vec3(1.0, 0.6, 0.18) * chs.r * onH * 0.32;
      float graze = mix(0.25, 1.0, smoothstep(0.06, 0.45, Vw.y));
      float hub = 0.35 + 0.65 * smoothstep(0.6, 3.0, length(vXW.xz - uCrackC));
      xIceEmis += (cc + hc * graze) * graze * hub * uCrackI * smoothstep(0.0, 0.03, uCrack);
      diffuseColor.rgb *= 1.0 - core * 0.6;
    }
  }
}
`)
      .replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\ntotalEmissiveRadiance += xIceEmis;');
  };
  m.customProgramCacheKey = () => 'xice-v1';
  return { material: m, uniforms: own };
}

// ------------------------------------------------------------------ terrain
function buildShore(r) {
  const A = 220, D = [-1.0, 0.2, 0.6, 1.2, 2.0, 3.2, 5, 7.5, 11, 16, 23, 32, 45, 62, 85, 115, 155, 210, 290, 400, 560];
  const pos = [], idx = [], uv = [];
  for (let i = 0; i <= A; i++) {
    const a = (i / A) * TAU;
    const R = shoreR(a);
    for (let j = 0; j < D.length; j++) {
      const rr = R + D[j];
      const x = LC.cx + Math.sin(a) * rr, z = LC.cz + Math.cos(a) * rr;
      const y = D[j] < 0 ? -0.15 : terrainHeight(x, z);
      pos.push(x, y, z); uv.push(x / 1.6, z / 1.6);
    }
  }
  const nJ = D.length;
  for (let i = 0; i < A; i++) for (let j = 0; j < nJ - 1; j++) {
    const a = i * nJ + j, b = (i + 1) * nJ + j, c = a + 1, d = b + 1;
    idx.push(a, c, b, b, c, d);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geo.setIndex(idx); geo.computeVertexNormals();
  const m = MM.snow({ repeat: [1, 1] });
  const mesh = new THREE.Mesh(geo, m); mesh.receiveShadow = true;
  return mesh;
}

/**
 * buildLake(ctx, { scene, shadowCenter=[0,0,0], shadowRadius=12, aurora=1, fog=true, dust=true }) -> handles:
 *  { root, sky, ice{material,uniforms}, shore, lights{hemi, moon, aurora, glow}, K, setShadowFocus(c, r),
 *    setGlow(v), setCracks(p), setHole(r), walkSteps, setWalkPrints(n), update(t) }
 */
export function buildLake(ctx, opts = {}) {
  const o = { shadowCenter: [0, 0, 0], shadowRadius: 12, aurora: 1.15, fog: true, dust: true, ...opts };
  const scene = o.scene;
  const r = makeRng(hash('lake'));
  const root = new THREE.Group(); root.name = 'lake'; scene.add(root);
  scene.fog = new THREE.FogExp2(0x0e1634, 0.0011);
  scene.background = new THREE.Color(0x05081a);

  applyEnv(scene, { intensity: 0.25, renderer: ctx.renderer });
  const sky = makeNightSky({ moonDir: LAKE.moonDir, aurora: o.aurora, milky: 1.1, stars: 3600, moonSize: 52, seed: 3 });
  root.add(sky.group);

  // ice sheet
  const ice = makeIceMaterial(sky.uniforms);
  const iceMesh = new THREE.Mesh(new THREE.PlaneGeometry(1800, 1800, 1, 1), ice.material);
  iceMesh.rotation.x = -Math.PI / 2; iceMesh.receiveShadow = true; root.add(iceMesh);

  // shore / snowfield
  const shore = buildShore(r); root.add(shore);
  // snow drift lumps along the shoreline (soft rounded blobs)
  const driftM = MM.snow({ repeat: [1, 1] });
  const driftGeo = new THREE.SphereGeometry(1, 14, 8);
  const drifts = new THREE.InstancedMesh(driftGeo, driftM, 160);
  { const d = new THREE.Object3D(); for (let i = 0; i < 160; i++) {
    const a = (i / 160) * TAU + r() * 0.02, R = shoreR(a) + 0.4 + r() * 3;
    const x = LC.cx + Math.sin(a) * R, z = LC.cz + Math.cos(a) * R;
    d.position.set(x, terrainHeight(x, z) - 0.25, z); d.rotation.set(0, a + r(), 0); d.scale.set(1.2 + r() * 2.5, 0.35 + r() * 0.5, 0.8 + r() * 1.4); d.updateMatrix(); drifts.setMatrixAt(i, d.matrix);
  } }
  drifts.receiveShadow = true; drifts.castShadow = false; root.add(drifts);

  // pines: dense ring on the shore, thinning outward; keep a gap where Elin walks onto the ice
  const items = [];
  for (let i = 0; i < 900; i++) {
    const a = r() * TAU, d = 4 + Math.pow(r(), 1.6) * 170;
    const R = shoreR(a) + d, x = LC.cx + Math.sin(a) * R, z = LC.cz + Math.cos(a) * R;
    if (x > -9 && x < 34 && z > 0 && z < LAKE.shoreZ + 40) continue; // her entry path + the wide's view
    const s = (1.2 + r() * 1.8) * (d < 20 ? 1.15 : 1);
    items.push([x, z, s, r() * TAU, terrainHeight(x, z) - 0.2]);
  }
  // a few big framing pines near the south shore for the wide
  for (const [x, dz, s] of [[-13, 6, 3.4], [-17.5, 3, 2.8], [-22, 12, 3.2], [-10, 16, 2.4], [40, 10, 3.4]]) {
    const z = LAKE.shoreZ + dz; items.push([x, z, s, x * 0.3, terrainHeight(x, z) - 0.2]);
  }
  root.add(makePines(items));
  root.add(makeMountains({ center: [LC.cx, LC.cz], count: 34, rMin: 520, rMax: 760, hMin: 110, hMax: 300, seed: 33 }));

  // town lights far away (SE, behind the south shore)
  const tp = LAKE.townPos, townPts = [];
  for (let i = 0; i < 70; i++) { const x = tp.x + (r() - 0.5) * 70, z = tp.z + (r() - 0.5) * 40; townPts.push([x, terrainHeight(x, z) + 1 + r() * 9, z]); }
  const town = makeGlowPoints(townPts, { colors: [0xffb050, 0xffd27a, 0xff9a40], size: 2.4, intensity: 2.6, flicker: 1.5, seed: 4 });
  root.add(town.points);
  const townHaze = glowSprite(0xff9a50, 160, 0.22); townHaze.position.set(tp.x, terrainHeight(tp.x, tp.z) + 10, tp.z); root.add(townHaze);

  // visible air: thin ground mist drifting over the ice + sparse snowfall (bokeh near the lens)
  const fogs = [];
  const mist = o.fog ? groundMist(ctx, { center: [0, 0, -30], size: [120, 140], height: 0.9, count: 26, opacity: 0.16, color: '#9aaad8', drift: [0.2, 0.04] }) : null;
  if (mist) root.add(mist.object);
  const snow = snowfall(ctx, { density: 0.35, wind: [0.2, 0.03], nearFlakes: 5, opacity: 0.8, seed: 4 });
  root.add(snow.object);
  // shore rocks with snow settled on top
  {
    const rockG = new THREE.DodecahedronGeometry(1, 0);
    const rocks = new THREE.InstancedMesh(rockG, MM.stone({ color: '#5a5868', repeat: [1, 1] }), 60);
    const caps = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 10, 6, 0, TAU, 0, Math.PI / 2), MM.snow({ repeat: [1, 1] }), 60);
    const d = new THREE.Object3D();
    for (let i = 0; i < 60; i++) {
      const a = r() * TAU, R = shoreR(a) + 0.5 + r() * 9, x = LC.cx + Math.sin(a) * R, z = LC.cz + Math.cos(a) * R;
      const sc = 0.5 + r() * 1.4, y = terrainHeight(x, z);
      d.position.set(x, y + sc * 0.25, z); d.rotation.set(r(), r() * TAU, r()); d.scale.set(sc * 1.2, sc * 0.75, sc); d.updateMatrix(); rocks.setMatrixAt(i, d.matrix);
      d.position.set(x, y + sc * 0.55, z); d.rotation.set(0, r() * TAU, 0); d.scale.set(sc * 0.95, sc * 0.28, sc * 0.8); d.updateMatrix(); caps.setMatrixAt(i, d.matrix);
    }
    rocks.castShadow = true; rocks.receiveShadow = true; caps.receiveShadow = true; root.add(rocks, caps);
  }
  // diamond dust glittering in the moonlight
  const fx = [];
  if (o.dust) {
    const dust = makeParticles({ kind: 'sparkle', count: 500, seed: 9, center: [0, 2.5, -6], box: [40, 5, 50], colors: [0xffffff, 0xcfe0ff], size: 0.05, intensity: 2.2, core: 0.8, amp: 1 });
    fx.push(dust); root.add(dust.points);
  }
  // her footprints from the shore out to K (she walks toward -Z)
  const walkPath = (u) => ({ x: 0.6 * Math.sin(u * 0.09 + 0.5) - 0.6 * Math.sin(0.5) + 0.0, z: u });
  const walkSteps = stepsAlong(walkPath, LAKE.shoreZ + 22, 0.3, { stride: 0.62, gauge: 0.11, samples: 1600 });
  const prints = makeFootprints(walkSteps, { color: '#8a9bc4', size: 0.1, opacity: 0.55, y: 0.004 });
  root.add(prints.mesh);
  // on the snow bank the prints must sit on the terrain
  { const d = new THREE.Object3D(); walkSteps.forEach((s, i) => { d.position.set(s.x, Math.max(0.004, terrainHeight(s.x, s.z) + 0.02), s.z); d.rotation.set(0, s.yaw, 0); d.scale.set(0.075, 1, 0.145); d.updateMatrix(); prints.mesh.setMatrixAt(i, d.matrix); }); }

  // ---------------- lights
  const hemi = new THREE.HemisphereLight(0x5070b0, 0x141c34, 0.7); root.add(hemi);
  const moon = new THREE.DirectionalLight(0xc4d2ff, 1.9);
  moon.castShadow = true; moon.shadow.mapSize.set(2048, 2048); moon.shadow.bias = -0.0004; moon.shadow.normalBias = 0.03; moon.shadow.radius = 2;
  root.add(moon, moon.target);
  const setShadowFocus = (center = [0, 0, 0], radius = 12) => {
    const c = new THREE.Vector3(...center);
    moon.target.position.copy(c); moon.position.copy(c).addScaledVector(LAKE.moonDir, 100);
    const cam = moon.shadow.camera; cam.left = -radius; cam.right = radius; cam.top = radius; cam.bottom = -radius; cam.near = 1; cam.far = 260; cam.updateProjectionMatrix();
    moon.target.updateMatrixWorld();
  };
  setShadowFocus(o.shadowCenter, o.shadowRadius);
  const auroraL = new THREE.DirectionalLight(0x40ffb0, 0.18); auroraL.position.set(0.2, 0.5, -1).multiplyScalar(50); root.add(auroraL);
  // under-ice glow light (lights Elin from below in s16/s17); intensity driven by setGlow
  const glowL = new THREE.PointLight(0xffb050, 0, 9, 2); glowL.position.set(0, -0.25, -0.7); root.add(glowL);
  const glowL2 = new THREE.PointLight(0x4a8cff, 0, 16, 2); glowL2.position.set(0, -0.25, 0.9); root.add(glowL2);

  let glowV = 0, crackP = 0;
  const api = {
    root, scene, sky, ice, iceMesh, shore, town, prints, walkSteps, fx,
    lights: { hemi, moon, aurora: auroraL, glow: glowL, glowBlue: glowL2 },
    K: LAKE.K.clone(), shoreZ: LAKE.shoreZ,
    setShadowFocus,
    /** under-ice glow strength (0 = none, 1 = strong, >1 flare); also drives the glow point lights */
    setGlow(v) { glowV = v; },
    /** crack propagation 0..1 */
    setCracks(p) { crackP = p; },
    /** cut a hole of radius r (×holeShape) at K; 0 = no hole */
    setHole(rr) { ice.uniforms.uHoleR.value = rr; },
    /** show the first n footprints of the walk from the shore */
    setWalkPrints(n) { prints.setCount(n); },
    /** reveal prints made before she reached z (walking toward -Z) */
    setWalkPrintsBehind(z) { let n = 0; while (n < walkSteps.length && walkSteps[n].z > z) n++; prints.setCount(n); },
    walkPath, snow, mist,
    /** call AFTER aimAt each frame (snow box + mist follow the camera); air 0..1 fades both */
    updateWeather(t, camera, air = 1) { snow.update(t, camera); snow.opacity = air; if (mist) { mist.update(t, camera); mist.object.visible = air > 0.01; } },
    update(t) {
      sky.update(t);
      fx.forEach((f) => f.update(t));
      ice.uniforms.uTimeI.value = t;
      ice.uniforms.uGlow.value = glowV;
      ice.uniforms.uCrack.value = crackP;
      glowL.intensity = 2.2 * glowV; glowL2.intensity = 2.0 * glowV;

    },
  };
  api.setWalkPrints(walkSteps.length);
  api.update(0);
  return api;
}

// The cavern far below the frozen lake. Reused by s18–s22.
//
//   const cav = buildCavern(ctx, { scene, heroChain: true, dragonZone: true });
//   per frame: cav.update(t, { camera, wave: { t0, speed, origin }, runeGlow, shaft, crystal })
//
// Layout (metres, Y up): Elin's landing spot at the origin (snow, ice shards, rubble) under a faint
// shaft of cold light from far above (y ≈ 160). The "front" of the cavern (where the Chained One lies)
// is −Z. Floor is flat-ish near the origin and in the dragon zone (x≈0, z≈−40, r≈35), rolling elsewhere.
// Pillars 50–160 m tall fade into fog; stalactites hang from the darkness; blue crystal clusters of all
// sizes glow everywhere (emissive + bloom, 3 soft point lights). The hero chain (scale 1.3 links,
// ~11 m long) runs along the floor right past the landing spot (closest link ≈ (4.4, 0, 0)), then rises
// toward −Z into darkness. Other colossal chains sag from wall anchors and converge on `hub`.
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { makeRng, hash, hash01, TAU, clamp, lerp, smoothstep, V3, glowTex, noise1 } from './core.js';
import { makeParticles, makeGodRay, glowSprite } from './fx.js';
import { mat as M, applyEnv, envTexture } from './materials.js';
import { snowfall, groundMist, dustMotes } from './weather.js';
import {
  noise2, fbm2, rockTex, rockNorm, chainTransforms, buildChainMeshes, chainMaterials, sagCurve, linkDims,
} from './x_cavern_util.js';

export const CAVERN = {
  fog: 0x1d3566, bg: 0x10224a,
  shaftTop: new THREE.Vector3(3, 160, 5),
  hub: new THREE.Vector3(12, 34, -125),
};

// ---------------------------------------------------------------- crystal material (per-instance glow)
function crystalMaterial() {
  const m = new THREE.MeshStandardMaterial({ color: 0x0b1c34, emissive: 0x3ab4ff, emissiveIntensity: 1.7, roughness: 0.06, metalness: 0.15, flatShading: true });
  const env = envTexture(); if (env) { m.envMap = env; m.envMapIntensity = 1.4; }
  m.onBeforeCompile = (sh) => {
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\nattribute float aGlow; attribute vec3 aTint; varying float vGlow; varying vec3 vTint; varying float vLY;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvGlow = aGlow; vTint = aTint; vLY = position.y;');
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', '#include <common>\nvarying float vGlow; varying vec3 vTint; varying float vLY;')
      .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
        float facet = 0.55 + 0.45 * abs(dot(normal, normalize(vec3(0.4, 0.3, 0.85))));
        float grad = 0.35 + 0.85 * smoothstep(-0.1, 1.35, vLY);
        totalEmissiveRadiance *= vTint * vGlow * facet * grad;`);
  };
  m.customProgramCacheKey = () => 'cavernCrystal1';
  return m;
}
function crystalGeometry() {
  const body = new THREE.CylinderGeometry(0.4, 0.5, 1, 6, 1, true); body.translate(0, 0.5, 0);
  const tip = new THREE.ConeGeometry(0.4, 0.5, 6, 1, true); tip.translate(0, 1.25, 0);
  const g = mergeGeometries([body.toNonIndexed(), tip.toNonIndexed()]);
  g.computeVertexNormals();
  return g;
}

// ---------------------------------------------------------------- build
export function buildCavern(ctx, opts = {}) {
  const o = {
    scene: null, heroChain: true, chains: true, crystals: true, pillars: true, stalactites: true, debris: true, shaft: true,
    dust: true, shadow: true, hub: CAVERN.hub, extraPillars: [], shaftRay: 0.22, crystalExclude: [], dragonZone: true, crystalLights: 3, density: 1, fog: 0.0105, ...opts,
  };
  const scene = o.scene;
  const root = new THREE.Group(); root.name = 'cavern'; scene.add(root);
  scene.fog = new THREE.FogExp2(CAVERN.fog, o.fog);
  applyEnv(scene, { intensity: 0.28, warm: 0.6, sky: 1.1 });
  scene.background = new THREE.Color(CAVERN.bg);
  const r = makeRng(hash('cavern'));

  // ---------------- ground
  const flats = [{ x: 0, z: 0, r: 9 }];
  if (o.dragonZone) flats.push({ x: 0, z: -45, r: 42 });
  const groundY = (x, z) => {
    let f = 1;
    for (const F of flats) f = Math.min(f, smoothstep(F.r * 0.6, F.r * 1.5, Math.hypot(x - F.x, z - F.z)));
    const big = fbm2(x / 70, z / 70, 3) * 9;
    const mid = fbm2(x / 14, z / 14, 5, 2) * 1.6;
    const small = noise2(x / 3.2, z / 3.2, 9) * 0.12;
    return (big + mid) * f + small + (1 - f) * fbm2(x / 30, z / 30, 6, 2) * 0.6 - 0.1;
  };
  const SEG = 170, SIZE = 720;
  const gGeo = new THREE.PlaneGeometry(SIZE, SIZE, SEG, SEG); gGeo.rotateX(-Math.PI / 2);
  const gp = gGeo.attributes.position;
  for (let i = 0; i < gp.count; i++) gp.setY(i, groundY(gp.getX(i), gp.getZ(i)));
  gGeo.computeVertexNormals();
  const floorM = new THREE.MeshStandardMaterial({ color: 0x8a97b4, map: rockTex([110, 110], 'f'), normalMap: rockNorm([110, 110], 'f'), normalScale: new THREE.Vector2(1.3, 1.3), roughness: 0.6, metalness: 0.05, envMap: envTexture(), envMapIntensity: 0.7 });
  const floor = new THREE.Mesh(gGeo, floorM); floor.receiveShadow = true; root.add(floor);
  // finer floor patch around the landing spot (more relief, catches the shaft light)
  const pGeo = new THREE.PlaneGeometry(40, 40, 80, 80); pGeo.rotateX(-Math.PI / 2);
  const pp = pGeo.attributes.position;
  for (let i = 0; i < pp.count; i++) {
    const x = pp.getX(i), z = pp.getZ(i), d = Math.hypot(x, z);
    const edge = smoothstep(20, 14, Math.max(Math.abs(x), Math.abs(z)));
    pp.setY(i, groundY(x, z) + (noise2(x / 1.3, z / 1.3, 12) * 0.12 + Math.max(0, noise2(x / 2.5, z / 2.5, 13)) * 0.25) * edge * smoothstep(1.0, 3, d) + 0.03 * edge - 0.05 * (1 - edge));
  }
  pGeo.computeVertexNormals();
  const patch = new THREE.Mesh(pGeo, new THREE.MeshStandardMaterial({ color: 0x9aa6c4, map: rockTex([10, 10], 'p'), normalMap: rockNorm([10, 10], 'p'), roughness: 0.42, flatShading: true, envMap: envTexture(), envMapIntensity: 0.9 }));
  patch.receiveShadow = true; root.add(patch);

  const rockM = new THREE.MeshStandardMaterial({ color: 0x7b86a2, map: rockTex([3, 6], 'r'), normalMap: rockNorm([3, 6], 'r'), normalScale: new THREE.Vector2(1.4, 1.4), roughness: 0.72, flatShading: true, envMap: envTexture(), envMapIntensity: 0.4 });
  const rockM2 = new THREE.MeshStandardMaterial({ color: 0x6a7590, map: rockTex([1, 2], 's'), roughness: 0.9, flatShading: true });

  // ---------------- pillars
  const pillars = [];
  const keepOut = (x, z, rad) => {
    if (o.dragonZone && Math.hypot(x, z + 45) < 55 + rad) return true;
    if (Math.hypot(x, z) < 22 + rad) return true;
    if (o.heroChain && Math.abs(x - 6) < 14 + rad && z < 30 && z > -170) return true;
    return false;
  };
  if (o.pillars) {
    const P = [[-46, -22, 8], [52, -8, 10], [-30, 42, 7], [36, 52, 9], [-78, -92, 13], [86, -100, 14], [-34, -170, 11], [60, -175, 15],
      ...o.extraPillars.map((p) => [...p, true]), [-100, 6, 12], [104, 34, 12], [-60, 96, 10], [64, 104, 11], [4, 95, 9], [-130, -150, 16], [140, -60, 15], [-140, 70, 14], [20, -240, 18], [-90, -230, 16], [120, -210, 17]];
    for (const [x, z, rad, forced] of P) {
      if (!forced && keepOut(x, z, rad * 0.5) && !(o.dragonZone === false)) { /* skip pillars that would block hero zones */ if (Math.hypot(x, z) < 30) continue; }
      const H = 170;
      const prof = [];
      const seed = hash01(x, z);
      for (let i = 0; i <= 28; i++) {
        const y = (i / 28) * H - 6;
        const k = y / H;
        let rr = rad * (1 + 1.1 * Math.pow(Math.max(0, 1 - y / 22), 2) + 0.9 * Math.pow(Math.max(0, k - 0.55) / 0.45, 2) - 0.25 * Math.sin(k * Math.PI));
        rr *= 1 + noise1(i * 0.7, seed * 100) * 0.12;
        prof.push(new THREE.Vector2(Math.max(0.5, rr), y));
      }
      const geo = new THREE.LatheGeometry(prof, 14);
      const pos = geo.attributes.position;
      for (let i = 0; i < pos.count; i++) {
        const px = pos.getX(i), py = pos.getY(i), pz = pos.getZ(i);
        const a = Math.atan2(pz, px);
        const ledge = (hash01(Math.floor(py / 3.2), Math.floor(seed * 99)) - 0.5) * 0.09; // strata terraces
        const n = 1 + 0.16 * noise2(a * 2.2 + seed * 9, py / 9, 21) + 0.08 * noise2(a * 5, py / 3, 22) + ledge;
        pos.setXYZ(i, px * n, py, pz * n);
      }
      geo.computeVertexNormals();
      const m = new THREE.Mesh(geo, rockM); m.position.set(x, groundY(x, z), z); m.rotation.y = seed * TAU;
      root.add(m); pillars.push({ x, z, rad, mesh: m });
    }
  }

  // ---------------- stalactites / stalagmites (instanced cones)
  if (o.stalactites) {
    const cone = new THREE.ConeGeometry(1, 1, 6, 3); // apex +Y
    const pos = cone.attributes.position;
    for (let i = 0; i < pos.count; i++) { const y = pos.getY(i); const w = 1 + 0.12 * Math.sin(i * 3.7); pos.setX(i, pos.getX(i) * w); pos.setZ(i, pos.getZ(i) * w); }
    cone.computeVertexNormals();
    const nT = Math.round(110 * o.density), nM = Math.round(80 * o.density);
    const tites = new THREE.InstancedMesh(cone, rockM2, nT * 3), mites = new THREE.InstancedMesh(cone, rockM, nM);
    const M = new THREE.Matrix4(), Q = new THREE.Quaternion(), S = V3(), Pp = V3();
    let k = 0;
    for (let i = 0; i < nT; i++) {           // clusters: one big drip + 1–2 smaller satellites
      const x = (r() - 0.5) * 420, z = (r() - 0.65) * 420;
      const top = 120 + r() * 50;
      const nn = 1 + Math.floor(r() * 3);
      for (let j = 0; j < nn; j++) {
        const L = (14 + r() * 50) * (j ? 0.35 + r() * 0.4 : 1), rad = (2 + r() * 6) * (j ? 0.5 : 1) + L * 0.06;
        const ox = j ? (r() - 0.5) * 14 : 0, oz = j ? (r() - 0.5) * 14 : 0;
        Q.setFromAxisAngle(V3(1, 0, 0), Math.PI); Pp.set(x + ox, top - L / 2, z + oz); S.set(rad, L, rad);
        M.compose(Pp, Q, S); tites.setMatrixAt(k++, M);
      }
    }
    tites.count = k;
    k = 0;
    for (let i = 0; k < nM && i < nM * 6; i++) {
      const x = (r() - 0.5) * 340, z = (r() - 0.65) * 340;
      const L = 3 + Math.pow(r(), 2) * 26, rad = 0.9 + L * 0.16 + r();
      if (keepOut(x, z, rad + 3)) continue;
      if (o.crystalExclude.some((e) => Math.hypot(x - e.x, z - e.z) < e.r + rad)) continue;
      Q.setFromEuler(new THREE.Euler((r() - 0.5) * 0.2, r() * TAU, (r() - 0.5) * 0.2));
      Pp.set(x, groundY(x, z) + L / 2 - 0.8, z); S.set(rad, L, rad);
      M.compose(Pp, Q, S); mites.setMatrixAt(k++, M);
    }
    mites.count = k;
    root.add(tites, mites);
  }

  // ---------------- floor relief: broken slabs, boulders and scattered rubble (instanced)
  {
    const slabG = new THREE.DodecahedronGeometry(1, 0), rubG = new THREE.IcosahedronGeometry(1, 0);
    const nS = Math.round(140 * o.density), nR = Math.round(420 * o.density);
    const slabs = new THREE.InstancedMesh(slabG, rockM, nS), rubs = new THREE.InstancedMesh(rubG, rockM, nR);
    const Mx = new THREE.Matrix4(), Q = new THREE.Quaternion(), S = V3(), Pp = V3(), E = new THREE.Euler();
    const clear = (x, z, rad) => Math.hypot(x, z) < 3.2 + rad || o.crystalExclude.some((e) => Math.hypot(x - e.x, z - e.z) < e.r + rad)
      || (o.heroChain && Math.abs(x - 6) < 3 + rad && z < 24 && z > -16) || (o.dragonZone && Math.hypot(x, z + 45) < 36 + rad);
    let k = 0;
    for (let i = 0; k < nS && i < nS * 5; i++) {
      const a = r() * TAU, d = 5 + Math.pow(r(), 0.7) * 90, x = Math.cos(a) * d, z = Math.sin(a) * d - 15;
      const w = 0.8 + r() * 2.6 + d * 0.02; if (clear(x, z, w)) continue;
      E.set((r() - 0.5) * 0.25, r() * TAU, (r() - 0.5) * 0.25); Q.setFromEuler(E);
      S.set(w * (1 + r()), w * (0.18 + r() * 0.3), w * (0.8 + r() * 0.6)); Pp.set(x, groundY(x, z) + S.y * 0.25, z);
      Mx.compose(Pp, Q, S); slabs.setMatrixAt(k++, Mx);
    }
    slabs.count = k; k = 0;
    for (let i = 0; k < nR && i < nR * 4; i++) {
      const a = r() * TAU, d = 2.5 + Math.pow(r(), 0.8) * 60, x = Math.cos(a) * d, z = Math.sin(a) * d - 8;
      const w = 0.06 + Math.pow(r(), 2.5) * 0.9; if (clear(x, z, w)) continue;
      E.set(r() * 3, r() * 3, r() * 3); Q.setFromEuler(E); S.set(w, w * (0.5 + r() * 0.4), w * (0.7 + r() * 0.5));
      Pp.set(x, groundY(x, z) + S.y * 0.3, z); Mx.compose(Pp, Q, S); rubs.setMatrixAt(k++, Mx);
    }
    rubs.count = k;
    slabs.receiveShadow = rubs.receiveShadow = true;
    root.add(slabs, rubs);
  }

  // ---------------- crystals
  const crystalData = []; // {pos, glow base, dist}
  let crystalMesh = null, aGlow = null;
  const lights = { crystal: [] };
  const clusterCenters = [];
  if (o.crystals) {
    const clusters = [];
    // near the landing spot (small–medium, readable), mid ring, far giants at pillar bases
    const near = [[-5.5, -2.5, 1.0], [6.5, 4.5, 0.8], [-3, 7, 0.7], [-9, -9, 1.4], [10, -6, 1.1], [-13, 3, 1.6], [3.5, -13, 1.2], [-6, 13, 1.0], [14, 10, 1.5]];
    for (const [x, z, s] of near) clusters.push({ x, z, s, n: 7 + Math.round(s * 4) });
    for (let i = 0; i < Math.round(26 * o.density); i++) {
      const a = r() * TAU, d = 20 + r() * 70;
      const x = Math.cos(a) * d, z = Math.sin(a) * d - 10;
      if (o.dragonZone && Math.hypot(x, z + 45) < 40) continue;
      clusters.push({ x, z, s: 1.5 + r() * 3.5, n: 6 + Math.floor(r() * 7) });
    }
    for (const p of pillars) {
      const a = r() * TAU;
      clusters.push({ x: p.x + Math.cos(a) * p.rad * 1.7, z: p.z + Math.sin(a) * p.rad * 1.7, s: 3 + r() * 4, n: 6 + Math.floor(r() * 5) });
    }
    // giant crystals far out
    for (const [x, z, s] of [[-70, -40, 9], [75, -50, 10], [-48, -120, 11], [38, -140, 9], [-95, 40, 8]]) clusters.push({ x, z, s, n: 9 });
    const M = new THREE.Matrix4(), Q = new THREE.Quaternion(), S = V3(), Pp = V3(), E = new THREE.Euler();
    const mats = [];
    for (const c of clusters) {
      if (o.crystalExclude.some((e) => Math.hypot(c.x - e.x, c.z - e.z) < e.r)) continue;
      const cy = groundY(c.x, c.z);
      clusterCenters.push({ pos: V3(c.x, cy + c.s * 0.8, c.z), s: c.s });
      for (let j = 0; j < c.n; j++) {
        const main = j === 0;
        const h = c.s * (main ? 2.4 : 0.7 + r() * 1.5);
        const w = h * (0.16 + r() * 0.1);
        const a = r() * TAU, d = main ? 0 : c.s * (0.15 + r() * 0.6);
        const x = c.x + Math.cos(a) * d, z = c.z + Math.sin(a) * d;
        const tilt = main ? r() * 0.2 : 0.3 + r() * 0.6;
        E.set(Math.sin(a) * tilt, r() * TAU, -Math.cos(a) * tilt, 'YXZ');
        Q.setFromEuler(E); Pp.set(x, groundY(x, z) - h * 0.12, z); S.set(w, h, w);
        M.compose(Pp, Q, S); mats.push(M.clone());
        const tint = r() < 0.18 ? [0.55, 0.6, 1.25] : r() < 0.3 ? [0.6, 1.25, 1.1] : [0.85, 1.0, 1.15];
        crystalData.push({ pos: V3(x, groundY(x, z) + h * 0.4, z), base: 0.75 + r() * 0.5, tint, ph: r() * TAU });
      }
    }
    const geo = crystalGeometry();
    aGlow = new THREE.InstancedBufferAttribute(new Float32Array(mats.length).fill(1), 1);
    const aTint = new THREE.InstancedBufferAttribute(new Float32Array(mats.length * 3), 3);
    crystalData.forEach((c, i) => aTint.setXYZ(i, ...c.tint));
    geo.setAttribute('aGlow', aGlow); geo.setAttribute('aTint', aTint);
    crystalMesh = new THREE.InstancedMesh(geo, crystalMaterial(), mats.length);
    mats.forEach((m, i) => crystalMesh.setMatrixAt(i, m));
    crystalMesh.frustumCulled = false;
    root.add(crystalMesh);
    // rock sockets the clusters grow out of
    { const sg = new THREE.DodecahedronGeometry(1, 0); const socks = new THREE.InstancedMesh(sg, rockM, clusterCenters.length);
      const Mx = new THREE.Matrix4(), Q = new THREE.Quaternion();
      clusterCenters.forEach((c, i) => { const y = groundY(c.pos.x, c.pos.z); Q.setFromEuler(new THREE.Euler(r() * 0.4, r() * TAU, r() * 0.4));
        Mx.compose(V3(c.pos.x, y + c.s * 0.05, c.pos.z), Q, V3(c.s * 0.75, c.s * 0.32, c.s * 0.7)); socks.setMatrixAt(i, Mx); });
      socks.receiveShadow = true; root.add(socks); }
    // soft glow sprites at clusters (bloom helpers)
    for (const c of clusterCenters) {
      const sp = glowSprite(0x3aa8ff, c.s * 5, 0.35); sp.position.copy(c.pos); root.add(sp); c.sprite = sp;
    }
    // a few real lights at prominent clusters
    const lp = [[-5.5, 1.6, -2.5, 60, 9], [-13, 3, 3, 90, 14], [10, 2.5, -6, 70, 12], [-70, 14, -40, 1400, 70]];
    for (let i = 0; i < Math.min(o.crystalLights, lp.length); i++) {
      const [x, y, z, I, dist] = lp[i];
      const L = new THREE.PointLight(0x4ab8ff, I, dist * 2.2, 2); L.position.set(x, groundY(x, z) + y, z);
      L.userData.base = I; root.add(L); lights.crystal.push(L);
    }
  }

  // ---------------- lights
  const hemi = new THREE.HemisphereLight(0x4a6cb0, 0x0b0d16, 0.85); root.add(hemi);
  const rim = new THREE.DirectionalLight(0x7aa4ff, 1.1); rim.position.set(-40, 90, -140); root.add(rim, rim.target);
  const front = new THREE.DirectionalLight(0x6f8cc8, 0.6); front.position.set(30, 60, 120); root.add(front, front.target);
  lights.hemi = hemi; lights.rim = rim; lights.front = front;
  let shaftLight = null, shaftRay = null;
  if (o.shaft) {
    shaftLight = new THREE.SpotLight(0xb8d4ff, 0, 0, 0.11, 0.7, 1.2);
    shaftLight.position.copy(CAVERN.shaftTop); shaftLight.target.position.set(0, 0, 0);
    if (o.shadow) { shaftLight.castShadow = true; shaftLight.shadow.mapSize.set(1024, 1024); shaftLight.shadow.bias = -0.0004; shaftLight.shadow.camera.near = 100; shaftLight.shadow.camera.far = 180; }
    root.add(shaftLight, shaftLight.target);
    shaftRay = makeGodRay({ from: [CAVERN.shaftTop.x, 150, CAVERN.shaftTop.z], to: [0, -1, 0], r0: 5, r1: 10, color: 0x9cc4ff, intensity: 0.22 });
    root.add(shaftRay.mesh);
  }
  lights.shaft = shaftLight;

  // ---------------- landing debris: snow, ice shards, rubble
  if (o.debris) {
    const snowCone = o.snowCone !== false;
    const snowM = M.snow({ color: '#8492b2', repeat: [2, 2], emissiveIntensity: 0.04 });
    const iceM = M.ice({ color: '#3a5a7c' });
    // the settled cone of snow under the shaft, where she fell (low, so she still sits on it)
    { const prof = []; for (let i = 0; i <= 16; i++) { const rr = (i / 16) * 3.6; prof.push(new THREE.Vector2(rr, 0.32 * Math.pow(Math.max(0, 1 - rr / 3.6), 1.6) + 0.02)); }
      const cg = new THREE.LatheGeometry(prof.reverse(), 28); const cp = cg.attributes.position;
      for (let i = 0; i < cp.count; i++) { const x = cp.getX(i), z = cp.getZ(i); cp.setY(i, cp.getY(i) * (1 + 0.35 * noise2(x * 1.2, z * 1.2, 31)) + groundY(x, z)); }
      cg.computeVertexNormals(); const cone = new THREE.Mesh(cg, snowM); cone.receiveShadow = true; cone.position.set(0.2, 0, -0.1); cone.visible = snowCone; root.add(cone); }
    const sg = new THREE.IcosahedronGeometry(1, 1);
    for (let i = 0; i < 9; i++) {
      const a = r() * TAU, d = 0.6 + r() * 2.6;
      const m = new THREE.Mesh(sg, snowM); const s = 0.35 + r() * 0.6;
      m.scale.set(s * 1.4, s * 0.16, s); m.position.set(Math.cos(a) * d, groundY(Math.cos(a) * d, Math.sin(a) * d), Math.sin(a) * d); m.rotation.y = r() * TAU;
      m.receiveShadow = true; root.add(m);
    }
    const shard = new THREE.OctahedronGeometry(1, 0);
    for (let i = 0; i < 16; i++) {
      const a = r() * TAU, d = 1.2 + r() * 4.5;
      const x = Math.cos(a) * d, z = Math.sin(a) * d;
      if (x > 0.3 && z > -1 && z < 4) continue; // keep the close-up camera side clear
      const m = new THREE.Mesh(shard, iceM); const s = 0.15 + r() * 0.45;
      m.scale.set(s * 0.6, s * (1.6 + r() * 1.5), s * 0.4); m.position.set(x, groundY(x, z) + s * 0.4, z);
      m.rotation.set((r() - 0.5) * 1.6, r() * TAU, (r() - 0.5) * 1.6); m.castShadow = true; root.add(m);
    }
    const rub = new THREE.DodecahedronGeometry(1, 0);
    for (let i = 0; i < 22; i++) {
      const a = r() * TAU, d = 1.5 + r() * 7;
      const x = Math.cos(a) * d, z = Math.sin(a) * d;
      const m = new THREE.Mesh(rub, d < 4.5 && r() < 0.6 ? snowM : rockM); const s = 0.12 + Math.pow(r(), 2) * 0.7;
      m.scale.set(s, s * 0.7, s * 0.9); m.position.set(x, groundY(x, z) + s * 0.3, z); m.rotation.set(r() * 3, r() * 3, r() * 3);
      m.castShadow = true; m.receiveShadow = true; root.add(m);
    }
  }

  // ---------------- chains
  const chainMats = chainMaterials();
  const chainGroup = new THREE.Group(); root.add(chainGroup);
  let hero = null;
  const anchorM = new THREE.MeshStandardMaterial({ color: 0x5a5250, map: chainMats.iron.map, roughness: 0.7, metalness: 0.6 });
  const makeAnchor = (pos, dir, sc) => {
    // giant ring bolted to a plate on a rock block; ring axis ~ dir
    const g = new THREE.Group(); g.position.copy(pos);
    const block = new THREE.Mesh(new THREE.DodecahedronGeometry(9 * sc, 0), rockM); block.scale.set(1.1, 0.8, 1); g.add(block);
    const plate = new THREE.Mesh(new THREE.CylinderGeometry(5 * sc, 5.4 * sc, 1.2 * sc, 8), anchorM);
    plate.rotation.x = Math.PI / 2; plate.position.z = 7.6 * sc; g.add(plate);
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * TAU + 0.2;
      const b = new THREE.Mesh(new THREE.CylinderGeometry(0.55 * sc, 0.55 * sc, 1.0 * sc, 6), anchorM);
      b.rotation.x = Math.PI / 2; b.position.set(Math.cos(a) * 4.1 * sc, Math.sin(a) * 4.1 * sc, 8.4 * sc); g.add(b);
    }
    const ring = new THREE.Mesh(new THREE.TorusGeometry(3.6 * sc, 0.9 * sc, 10, 28), anchorM);
    ring.position.z = 10.4 * sc; ring.rotation.y = Math.PI / 2; g.add(ring);
    g.lookAt(pos.clone().add(dir));
    chainGroup.add(g);
    return g.localToWorld(V3(0, 0, 10.4 * sc + 3.6 * sc));
  };
  if (o.heroChain) {
    const sc = 1.3;
    const aPos = V3(20, groundY(20, 24) + 2, 26);
    const start = makeAnchor(aPos, V3(-0.5, 0, -1).normalize(), 0.9);
    const lift = (x, z, h) => V3(x, groundY(x, z) + h, z);
    const pts = [start, lift(14.5, 15, 2.3), lift(9, 7.5, 2.4), lift(5.2, 1.0, 2.5), lift(3.6, -6, 2.6), lift(3.4, -14, 3.6), V3(4, 9, -32), V3(6, 20, -58), V3(9, 34, -95), o.hub.clone()];
    const curve = new THREE.CatmullRomCurve3(pts, false, 'centripetal');
    const tr = chainTransforms(curve, { scale: sc, seed: 3 });
    chainGroup.add(buildChainMeshes([tr], chainMats, { scale: sc, runeEvery: 3, cast: true }).group);
    // the link closest to the landing spot (for the touch)
    let best = null;
    for (const t of tr) { if (t.i % 2) continue; const d = Math.hypot(t.pos.x - 1, t.pos.z - 0.5); if (!best || d < best.d) best = { d, t }; }
    hero = { curve, transforms: tr, scale: sc, dims: linkDims(sc), touchLink: best.t };
  }
  if (o.chains) {
    const ends = [
      [V3(-120, 70, -30), 2.0, 60], [V3(130, 80, -60), 2.2, 70], [V3(-90, 30, 60), 1.8, 40], [V3(110, 25, 70), 1.9, 45],
      [V3(-70, 95, -230), 2.4, 50], [V3(90, 100, -240), 2.4, 55], [V3(-150, 40, -120), 2.0, 40],
    ];
    const lists = {};
    for (const [a, sc, sag] of ends) {
      const dir = o.hub.clone().sub(a).normalize();
      const start = makeAnchor(a, dir, sc * 0.9);
      const tr = chainTransforms(sagCurve(start, o.hub, sag, 14), { scale: sc, seed: hash01(a.x, a.z) * 1000 });
      (lists[sc] = lists[sc] || []).push(tr);
    }
    for (const sc of Object.keys(lists)) chainGroup.add(buildChainMeshes(lists[sc], chainMats, { scale: +sc, runeEvery: 4 }).group);
  }

  // ---------------- dust motes
  let dust = null, dust2 = null;
  if (o.dust) {
    dust = makeParticles({ kind: 'dust', count: Math.round(520 * o.density), seed: 41, center: [0, 7, -6], box: [46, 16, 50], colors: [0xa8ccff, 0xcfe0ff, 0x7fb0ff], size: 0.07, sizeVar: 0.6, amp: 1.6, intensity: 2.2, opacity: 0.85 });
    dust2 = makeParticles({ kind: 'dust', count: 160, seed: 42, center: [0.5, 5, 0.5], box: [8, 14, 8], colors: [0xdde8ff], size: 0.05, amp: 0.8, intensity: 3.0, opacity: 0.9 });
    root.add(dust.points, dust2.points);
  }

  // ---------------- air: flakes still drifting down the shaft, ground mist between the pillars, bokeh motes
  let flakes = null, mist = null, motes = null;
  if (o.shaft && o.flakes !== false) { flakes = snowfall(ctx, { center: [0.6, 7, 0.6], volume: [4.5, 16, 4.5], density: 0.05, nearFlakes: 0, speed: 0.35, wind: [0.05, 0.02], size: 0.03, opacity: 0.8 }); root.add(flakes.object); }
  if (o.mist !== false) { mist = groundMist(ctx, { center: [0, groundY(0, -25), -25], size: [150, 150], height: 2.2, count: 14, color: '#6684c4', opacity: 0.14, drift: [0.3, 0.1] }); root.add(mist.object); }
  motes = dustMotes(ctx, { center: [0, 3, -2], box: [18, 8, 18], count: 150, color: 0xbcd4ff, size: 0.03, intensity: 1.6, opacity: 0.8 }); root.add(motes.points || motes.object);
  // ---------------- update
  const api = {
    root, groundY, lights, hero, chainMats, pillars, clusterCenters, crystalData, dust,
    shaftRay,
    /** Camera-dependent air (flakes, mist) — call AFTER the camera is placed each frame. */
    updateAir(t, camera) { camera.updateMatrixWorld(); if (flakes) flakes.update(t, camera); if (mist) mist.update(t, camera); },
    /**
     * state: wave {t0, speed, origin:Vector3, from(0..1 min glow)} -> crystals ignite outward from origin;
     * crystal (global glow mult), runeGlow 0..1, shaft 0..1, dust (opacity mult), gold 0..1 (warms dust)
     */
    update(t, s = {}) {
      const S = { crystal: 1, runeGlow: 0.05, shaft: 1, dust: 1, wave: null, ambient: 1, ...s };
      if (flakes) flakes.opacity = S.shaft;
      if (motes) motes.update(t);
      lights.hemi.intensity = 1.15 * S.ambient; lights.rim.intensity = 1.5 * S.ambient; lights.front.intensity = 0.8 * S.ambient;
      if (crystalMesh) {
        const w = S.wave;
        for (let i = 0; i < crystalData.length; i++) {
          const c = crystalData[i];
          let g = c.base * (0.85 + 0.15 * Math.sin(t * 1.3 + c.ph));
          if (w) {
            const d = c.pos.distanceTo(w.origin);
            const k = smoothstep(0, 0.6, t - (w.t0 + d / w.speed));
            const flash = Math.exp(-Math.max(0, t - (w.t0 + d / w.speed)) * 3) * (k > 0 ? 1 : 0) * 0.8;
            g *= lerp(w.from ?? 0.06, 1, k) + flash;
          }
          aGlow.setX(i, g * S.crystal);
        }
        aGlow.needsUpdate = true;
        for (const c of clusterCenters) {
          let k = 1;
          if (S.wave) k = smoothstep(0, 0.8, t - (S.wave.t0 + c.pos.distanceTo(S.wave.origin) / S.wave.speed)) * (1 - (S.wave.from ?? 0.06)) + (S.wave.from ?? 0.06);
          c.sprite.material.opacity = 0.45 * k * S.crystal;
        }
        for (const L of lights.crystal) {
          let k = 1;
          if (S.wave) k = lerp(S.wave.from ?? 0.06, 1, smoothstep(0, 0.6, t - (S.wave.t0 + L.position.distanceTo(S.wave.origin) / S.wave.speed)));
          L.intensity = L.userData.base * k * S.crystal;
        }
      }
      if (shaftLight) shaftLight.intensity = 1100 * S.shaft;
      if (shaftRay) { shaftRay.set(o.shaftRay * S.shaft); shaftRay.update(t); }
      chainMats.rune.emissiveIntensity = 0.03 + 2.4 * S.runeGlow * (0.8 + 0.2 * Math.sin(t * 3.1 + 1));
      if (dust) { dust.update(t); dust.opacity = 0.85 * S.dust; dust2.update(t); dust2.opacity = 0.9 * S.dust * S.shaft; }
    },
  };
  api.update(0, {});
  return api;
}

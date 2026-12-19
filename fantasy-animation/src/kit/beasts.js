// Spirit beasts v2. Each factory returns { group, update(t, state), height, anchors }.
// Origin at the feet (ground contact), facing +Z, sizes in metres. Everything is a pure function of (t, state).
//
// Common state (all optional): glow 0..1+ (default 1), bow 0..1, look:[yaw,pitch] (rad, head-relative),
//   appear 0..1 (materialize; default 1 = fully formed), walk 0..1 (gait amount), phase (gait cycles; default t*speed)
// Fox:  sit 0..1, wag 0..1 (tail excitement), ears 0..1 (0 = pricked, 1 = flattened back), speed (cycles/s, default 2.2)
// Hawk: fly 0..1 (body horizontal, wings spread), spread 0..1 (override wing opening), flap 0..1 (flap amplitude),
//   flapRate (Hz, default 2.6), dive 0..1 (wings swept back, nose down), talons 0..1 (legs reach forward to land),
//   pitch (rad, extra body pitch, + = nose down), lightning 0..1+ (arc activity, default 1), tailFan 0..1
// Bear: assemble 0..1 (blocks rise from the ground and lock in; default 1), headDown 0..1, breathe 0..1 (default 1)
import * as THREE from 'three';
import { rbox, mesh, makeRng, hash, hash01, TAU, noise1, clamp, lerp, smoothstep, ease, canvasTex, normalTexFromHeight } from './core.js';
import { makeParticles, makeLightning, glowSprite } from './fx.js';
import { mat as M, envTexture } from './materials.js';

// ------------------------------------------------------------------ shared helpers
const stdMat = (color, emissive = '#000000', ei = 0, opts = {}) =>
  new THREE.MeshStandardMaterial({ color, emissive, emissiveIntensity: ei, roughness: 0.6, ...opts });
const hdr = (hex, k) => new THREE.Color(hex).multiplyScalar(k);
const basicHDR = (hex, k) => new THREE.MeshBasicMaterial({ color: hdr(hex, k) });

/** Cone shard pointing +Y with its base at the origin (4 sides = faceted flame/feather tip). */
function shardGeo() {
  const k = '__shardGeo';
  if (!shardGeo[k]) {
    const g = new THREE.ConeGeometry(1, 1, 4, 2); g.translate(0, 0.5, 0); g.rotateY(Math.PI / 4);
    // flame gradient baked as vertex colours: deep orange root -> gold -> pale white-hot tip (used by vertexColors mats)
    const pos = g.attributes.position, col = new Float32Array(pos.count * 3), c = new THREE.Color(), A = new THREE.Color(1, 0.3, 0.04), Bc = new THREE.Color(1, 0.72, 0.22), C = new THREE.Color(1, 0.97, 0.78);
    for (let i = 0; i < pos.count; i++) { const y = pos.getY(i); if (y < 0.5) c.copy(A).lerp(Bc, y / 0.5); else c.copy(Bc).lerp(C, (y - 0.5) / 0.5); col.set([c.r, c.g, c.b], i * 3); }
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    shardGeo[k] = g;
  }
  return shardGeo[k];
}

/**
 * Planar two-bone IK in the parent's YZ plane. (ty,tz) = target relative to the hip, in the hip's parent frame.
 * Returns [hipRotX, kneeRotX]. jointBack: middle joint lies behind (-Z) the hip→foot line.
 */
function ik2(ty, tz, L1, L2, jointBack = true) {
  const D = clamp(Math.hypot(ty, tz), 0.02, L1 + L2 - 1e-4);
  const phi = Math.atan2(tz, -ty);
  const A = Math.acos(clamp((L1 * L1 + D * D - L2 * L2) / (2 * L1 * D), -1, 1));
  const K = Math.PI - Math.acos(clamp((L1 * L1 + L2 * L2 - D * D) / (2 * L1 * L2), -1, 1));
  return jointBack ? [-(phi - A), -K] : [-(phi + A), K];
}
/** rig-space point -> local frame of a group translated by P and rotated about X by th */
function toPitchLocal(qy, qz, Py, Pz, th) {
  const vy = qy - Py, vz = qz - Pz, c = Math.cos(th), s = Math.sin(th);
  return [vy * c + vz * s, -vy * s + vz * c];
}
function fromPitchLocal(ly, lz, Py, Pz, th) {
  const c = Math.cos(th), s = Math.sin(th);
  return [Py + ly * c - lz * s, Pz + ly * s + lz * c];
}

function rockNormal() {
  return normalTexFromHeight('beastRockN', 128, 128, (g, w, h) => {
    const r = makeRng(77);
    g.fillStyle = '#808080'; g.fillRect(0, 0, w, h);
    for (let i = 0; i < 140; i++) {
      const x = r() * w, y = r() * h, rad = 3 + r() * 14, v = Math.floor(90 + r() * 90);
      const gr = g.createRadialGradient(x, y, 0, x, y, rad);
      gr.addColorStop(0, `rgba(${v},${v},${v},0.8)`); gr.addColorStop(1, `rgba(${v},${v},${v},0)`);
      g.fillStyle = gr; g.fillRect(x - rad, y - rad, rad * 2, rad * 2);
    }
    g.strokeStyle = 'rgba(30,30,30,0.9)'; g.lineWidth = 1.5;
    for (let i = 0; i < 10; i++) { g.beginPath(); let x = r() * w, y = r() * h; g.moveTo(x, y); for (let k = 0; k < 4; k++) { x += (r() - 0.5) * 30; y += (r() - 0.5) * 30; g.lineTo(x, y); } g.stroke(); }
  }, 3);
}
function rockColorTex(base) {
  return canvasTex('beastRockC' + base, 128, 128, (g, w, h) => {
    const r = makeRng(hash(base));
    g.fillStyle = base; g.fillRect(0, 0, w, h);
    for (let i = 0; i < 90; i++) {
      const v = r() < 0.5 ? 'rgba(0,0,0,' : 'rgba(255,255,255,';
      g.fillStyle = v + (0.03 + r() * 0.07) + ')';
      const s = 4 + r() * 22; g.fillRect(r() * w, r() * h, s, s * (0.4 + r()));
    }
  });
}

// =================================================================== FIRE FOX
export function makeFireFox({ scale = 1, light = true, seed = 11 } = {}) {
  const group = new THREE.Group();
  const rig = new THREE.Group(); group.add(rig);
  const R = makeRng(hash('fox' + seed));
  // palette: deep ember -> orange -> gold -> white-hot
  // ember blocks: hot glowing core fading to darker charred edges on every face (map + emissiveMap)
  const ember = (key, core, mid, edge, char, cracks) => canvasTex('foxEmber:' + key, 128, 128, (g, w, h) => {
    g.fillStyle = char; g.fillRect(0, 0, w, h);
    const gr = g.createRadialGradient(w / 2, h / 2, 2, w / 2, h / 2, w * 0.72);
    gr.addColorStop(0, core); gr.addColorStop(0.38, mid); gr.addColorStop(0.72, edge); gr.addColorStop(1, char);
    g.fillStyle = gr; g.fillRect(0, 0, w, h);
    const r = makeRng(hash(key));
    for (let i = 0; i < 14; i++) { const x = r() * w, y = r() * h, z = 6 + r() * 14; const gg = g.createRadialGradient(x, y, 0, x, y, z); gg.addColorStop(0, `rgba(30,6,0,${0.12 + r() * 0.18})`); gg.addColorStop(1, 'rgba(30,6,0,0)'); g.fillStyle = gg; g.fillRect(x - z, y - z, z * 2, z * 2); }
    g.strokeStyle = cracks; g.lineWidth = 1.6;
    for (let i = 0; i < 6; i++) { g.beginPath(); let x = r() * w, y = r() * h; g.moveTo(x, y); for (let k = 0; k < 4; k++) { x += (r() - 0.5) * 34; y += (r() - 0.5) * 34; g.lineTo(x, y); } g.stroke(); }
  });
  const emberMat = (tex, ei) => new THREE.MeshStandardMaterial({ color: '#ffffff', map: tex, emissive: '#ffffff', emissiveMap: tex, emissiveIntensity: ei, roughness: 0.55 });
  const fur = emberMat(ember('fur', '#ffc55a', '#ff7418', '#c8300a', '#3a0d04', 'rgba(255,170,60,0.8)'), 0.55);
  const furDeep = emberMat(ember('deep', '#ff8a2a', '#d8420c', '#7a1a06', '#220703', 'rgba(255,120,30,0.7)'), 0.5);
  const sock = emberMat(ember('sock', '#a8320a', '#5a1405', '#2a0a04', '#120402', 'rgba(255,90,20,0.75)'), 0.55);
  const cream = emberMat(ember('cream', '#fff2c8', '#ffd890', '#ff9a40', '#7a2a0a', 'rgba(255,240,200,0.6)'), 0.42);
  const gold = stdMat('#ffc040', '#ff9a10', 0.9);
  const noseM = stdMat('#1a0805', '#000000', 0, { roughness: 0.3 });
  const eyeM = basicHDR('#fff0b0', 2.2);
  const flameMats = [['#ff9a70', 1.05], ['#ffbc8a', 1.12], ['#ffdcae', 1.18], ['#fff4e2', 1.22]].map(([c, k]) => new THREE.MeshBasicMaterial({ color: hdr(c, k), vertexColors: true }));
  const flameBase = flameMats.map((m) => m.color.clone());
  const allFur = [[fur, 0.55], [furDeep, 0.5], [sock, 0.55], [cream, 0.42], [gold, 0.9]];
  const shards = [];
  const addShard = (parent, m, len, rad, pos, rot, f = 9) => {
    const s = new THREE.Mesh(shardGeo(), m); s.position.set(...pos); s.rotation.set(...rot); parent.add(s);
    shards.push({ s, len, rad, ph: R() * TAU, f: f * (0.8 + R() * 0.5) }); s.castShadow = false; return s;
  };

  // --- torso (pivot at the rear hips)
  const LEG1 = 0.21, LEG2 = 0.2, PAW = 0.035;
  const P0 = { y: 0.43, z: -0.22 };
  const torso = new THREE.Group(); torso.position.set(0, P0.y, P0.z); rig.add(torso);
  const B = (w, h, d, m, x, y, z, rx = 0, parent = torso, r = 0.06) => { const b = mesh(rbox(w, h, d, r), m); b.position.set(x, y, z); b.rotation.x = rx; parent.add(b); return b; };
  B(0.3, 0.3, 0.32, fur, 0, 0.08, 0.36);            // chest
  B(0.25, 0.24, 0.3, fur, 0, 0.07, 0.12, 0.04);     // waist
  B(0.29, 0.27, 0.24, furDeep, 0, 0.08, -0.04);     // rump
  B(0.15, 0.17, 0.08, cream, 0, 0.01, 0.52, -0.25);  // bib
  B(0.18, 0.07, 0.28, cream, 0, -0.07, 0.24);       // belly
  B(0.18, 0.05, 0.4, furDeep, 0, 0.225, 0.18);      // dark saddle stripe
  for (let i = 0; i < 3; i++) addShard(torso, flameMats[1 + (i % 2)], 0.08 + R() * 0.04, 0.03, [0, 0.23, 0.02 - i * 0.07], [-1.1 - R() * 0.3, 0, (R() - 0.5) * 0.3], 10);
  // --- legs (IK)
  const legs = [];
  for (const [x, z, front] of [[0.1, 0.42, true], [-0.1, 0.42, true], [0.105, 0.0, false], [-0.105, 0.0, false]]) {
    const hip = new THREE.Group(); hip.position.set(x, -0.01, z); torso.add(hip);
    B(front ? 0.09 : 0.12, LEG1 + 0.05, front ? 0.1 : 0.17, front ? fur : furDeep, 0, -LEG1 / 2 + 0.02, front ? 0 : 0.02, 0, hip, 0.035);
    const knee = new THREE.Group(); knee.position.y = -LEG1; hip.add(knee);
    B(0.065, LEG2 + 0.02, 0.07, sock, 0, -LEG2 / 2, 0, 0, knee, 0.025);
    const ankle = new THREE.Group(); ankle.position.y = -LEG2; knee.add(ankle);
    B(0.09, PAW + 0.01, 0.12, sock, 0, -PAW / 2, 0.025, 0, ankle, 0.02);
    legs.push({ hip, knee, ankle, x, z, front, rz: P0.z + z });
  }
  // --- neck + head
  const neck = new THREE.Group(); neck.position.set(0, 0.16, 0.48); torso.add(neck);
  B(0.18, 0.3, 0.17, fur, 0, 0.11, 0.0, -0.4, neck);
  B(0.12, 0.18, 0.05, cream, 0, 0.05, 0.085, -0.45, neck);
  const head = new THREE.Group(); head.position.set(0, 0.23, 0.08); head.scale.setScalar(1.25); neck.add(head);
  B(0.28, 0.22, 0.25, fur, 0, 0.04, 0.0, 0, head, 0.07);                  // skull
  B(0.14, 0.09, 0.16, fur, 0, 0.0, 0.17, 0.1, head, 0.035);               // snout base
  B(0.09, 0.07, 0.14, fur, 0, -0.012, 0.29, 0.12, head, 0.025);           // snout tip
  B(0.1, 0.045, 0.24, cream, 0, -0.058, 0.22, 0, head, 0.02);             // white muzzle/jaw
  B(0.05, 0.04, 0.04, noseM, 0, 0.0, 0.37, 0, head, 0.014);               // nose
  B(0.2, 0.05, 0.1, furDeep, 0, 0.14, 0.06, -0.1, head, 0.02);           // brow
  const ears = [];
  for (const s of [-1, 1]) {
    const cheek = B(0.07, 0.08, 0.1, cream, s * 0.135, -0.02, 0.02, 0, head, 0.025); cheek.rotation.set(0, s * 0.45, s * 0.35);
    const eye = new THREE.Mesh(rbox(0.055, 0.024, 0.02, 0.008), eyeM); eye.position.set(s * 0.08, 0.065, 0.128); eye.rotation.set(0, s * 0.25, s * 0.38); head.add(eye);
    const lid = new THREE.Mesh(rbox(0.085, 0.022, 0.03, 0.008), furDeep); lid.position.set(s * 0.085, 0.093, 0.124); lid.rotation.set(0, s * 0.25, s * 0.38); head.add(lid);
    const ear = new THREE.Group(); ear.position.set(s * 0.095, 0.13, -0.04); head.add(ear);
    const eo = new THREE.Mesh(shardGeo(), fur); eo.scale.set(0.085, 0.27, 0.05); ear.add(eo);
    const ei = new THREE.Mesh(shardGeo(), sock); ei.scale.set(0.055, 0.2, 0.03); ei.position.z = 0.025; ear.add(ei);
    addShard(ear, flameMats[2], 0.1, 0.03, [0, 0.2, 0], [0, 0, 0], 12);
    ears.push({ g: ear, s });
  }
  addShard(head, flameMats[2], 0.1, 0.03, [0, 0.16, 0.02], [-0.4, 0, 0], 11);
  // --- flame tail
  const tailRoot = new THREE.Group(); tailRoot.position.set(0, 0.13, -0.12); torso.add(tailRoot);
  const tailSegs = [];
  const TW = [0.1, 0.15, 0.2, 0.23, 0.22, 0.17, 0.1];
  let par = tailRoot;
  for (let i = 0; i < TW.length; i++) {
    const g = new THREE.Group(); g.position.z = i === 0 ? 0 : -0.12; par.add(g); par = g;
    const m = i < 2 ? fur : i < 4 ? gold : cream;
    B(TW[i], TW[i] * 0.9, 0.17, m, 0, 0, -0.06, 0, g, Math.min(0.06, TW[i] * 0.3));
    const nS = i < 2 ? 2 : 4;
    for (let k = 0; k < nS; k++) {
      const a = (k / nS) * TAU + R() * 0.6;
      const fm = flameMats[Math.min(3, Math.floor(i / 2) + (k % 2))];
      addShard(g, fm, 0.14 + i * 0.03 + R() * 0.06, 0.04 + TW[i] * 0.2, [Math.cos(a) * TW[i] * 0.4, Math.sin(a) * TW[i] * 0.4, -0.05],
        [-Math.PI / 2 + Math.sin(a) * 0.7, 0, -Math.cos(a) * 0.7], 8);
    }
    tailSegs.push(g);
  }
  for (let k = 0; k < 5; k++) addShard(par, flameMats[2 + (k % 2)], 0.2 + R() * 0.12, 0.06, [(R() - 0.5) * 0.06, (R() - 0.5) * 0.06, -0.1], [-Math.PI / 2 + (R() - 0.3) * 0.9, 0, (R() - 0.5) * 0.9], 7);

  const halo = glowSprite(0xff7a20, 1.9, 0.28); halo.position.set(0, 0.55, -0.1); rig.add(halo);
  const tailGlow = glowSprite(0xffb040, 1.0, 0.3); tailRoot.add(tailGlow); tailGlow.position.set(0, 0.25, -0.55);
  const embers = makeParticles({ kind: 'ember', count: 90, seed, center: [0, 0.3, -0.4], box: [0.8, 1.7, 1.1], colors: [0xffb040, 0xff6a10, 0xffe080], size: 0.045, speed: 0.9, amp: 0.7, intensity: 4 });
  // snow hissing into steam around the paws, and a melted wet patch of ground under the fox (group-level, unscaled by appear)
  const steam = makeParticles({ kind: 'rise', count: 22, seed: seed + 5, center: [0, 0.02, 0.0], box: [0.55, 0.55, 0.8], colors: [0xdfe6f0, 0xc8d0dc], size: 0.13, speed: 0.35, amp: 0.12, intensity: 0.42, opacity: 0.35, core: 0.03 });
  const wetTex = canvasTex('foxWetPatch', 128, 128, (g, w, h) => { const gr = g.createRadialGradient(w / 2, h / 2, 4, w / 2, h / 2, w / 2); gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(0.6, 'rgba(255,255,255,0.75)'); gr.addColorStop(1, 'rgba(255,255,255,0)'); g.fillStyle = gr; g.fillRect(0, 0, w, h); }, { srgb: false });
  const wetM = new THREE.MeshStandardMaterial({ color: '#0e0c0e', roughness: 0.1, metalness: 0.0, transparent: true, opacity: 0.55, alphaMap: wetTex, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2 });
  const envT = envTexture(); if (envT) { wetM.envMap = envT; wetM.envMapIntensity = 0.8; }
  const wet = new THREE.Mesh(new THREE.CircleGeometry(0.48, 24), wetM); wet.rotation.x = -Math.PI / 2; wet.position.set(0, 0.012, -0.12); wet.scale.set(1, 1.5, 1); wet.receiveShadow = true;
  rig.add(embers.points);
  group.add(steam.points, wet);
  // --- materialize swirl (outside the rig so it isn't scaled)
  const swirl = new THREE.Group(); group.add(swirl);
  const swirlShards = [];
  const swirlMats = ['#ff5a10', '#ff9a20', '#ffd060'].map((c) => new THREE.MeshBasicMaterial({ color: hdr(c, 1.25), transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }));
  for (let i = 0; i < 60; i++) {
    const s = new THREE.Mesh(shardGeo(), swirlMats[i % 3]); s.castShadow = false; s.renderOrder = 12; swirl.add(s);
    swirlShards.push({ s, a0: i * 2.39996, r0: 0.22 + R() * 0.38, h0: R(), len: 0.18 + R() * 0.22, ph: R() * TAU });
  }
  const swirlGlow = glowSprite(0xffa030, 2.2, 0); swirl.add(swirlGlow); swirlGlow.position.y = 0.6;
  let pl = null;
  if (light) { pl = new THREE.PointLight(0xff8a30, 0, 6, 1); pl.position.set(0, 0.95, -0.2); group.add(pl); } // decay 1: no near-field blowout
  rig.traverse((o) => { if (o.isMesh && !shards.some((x) => x.s === o)) o.castShadow = true; });
  group.scale.setScalar(scale);

  return {
    group, height: 1.05 * scale, anchors: { head }, rig,
    update(t, st = {}) {
      const glow = st.glow ?? 1, bow = clamp(st.bow ?? 0), walk = st.walk ?? 0, sit = clamp(st.sit ?? 0) * (1 - bow);
      const appear = clamp(st.appear ?? 1), wag = st.wag ?? 0.3, earsBack = clamp((st.ears ?? 0) + bow * 0.7);
      const ph = (st.phase ?? t * (st.speed ?? 2.2)) * TAU;
      // ---- materialize
      const form = ease.outBack(smoothstep(0.42, 0.82, appear), 2.2);
      const sc = Math.max(1e-4, form);
      rig.scale.setScalar(sc);
      const flash = smoothstep(0.35, 0.6, appear) * (1 - smoothstep(0.62, 0.9, appear)); // white-hot while forming
      swirl.visible = appear < 1;
      for (const w of swirlShards) {
        const k = clamp(appear / 0.8);
        const ang = w.a0 + k * TAU * 2.2 + t * 2;
        const rad = w.r0 * (1 - ease.inCubic(k)) + 0.05;
        const y = 0.2 + w.h0 * 0.9 * (1 - k) + 0.35 * k;
        w.s.position.set(Math.cos(ang) * rad, y, Math.sin(ang) * rad);
        w.s.rotation.set(0.35, -ang, 1.35);
        const vis = smoothstep(0, 0.12, appear) * (1 - smoothstep(0.62, 0.85, appear));
        w.s.scale.set(0.028 * vis, w.len * 1.4 * vis * (0.8 + 0.3 * Math.sin(t * 13 + w.ph)), 0.028 * vis);
      }
      swirlGlow.material.opacity = 0.45 * smoothstep(0.05, 0.4, appear) * (1 - smoothstep(0.6, 0.95, appear));
      // ---- body pose
      const bob = Math.abs(Math.sin(ph)) * 0.025 * walk;
      const breath = Math.sin(t * 2.4 + seed) * 0.006;
      const pitch = lerp(0, -0.66, ease.inOutSine(sit)) + 0.42 * bow + Math.sin(ph * 2) * 0.03 * walk;
      const Py = P0.y + breath + bob + lerp(0, -0.17, sit) + 0.02 * bow, Pz = P0.z - 0.05 * sit;
      torso.position.set(0, Py, Pz); torso.rotation.set(pitch, 0, Math.sin(ph) * 0.03 * walk);
      for (const L of legs) {
        const cyc = ph + (L.front === (L.x > 0) ? 0 : Math.PI);
        const sw = Math.sin(cyc), lift = Math.max(0, Math.cos(cyc));
        let fz = L.rz + sw * 0.13 * walk, fy = PAW + lift * 0.09 * walk;
        if (L.front) fz += 0.17 * bow + 0.04 * sit; else fz += 0.14 * sit;
        const [ly, lz] = toPitchLocal(fy, fz, Py, Pz, pitch);
        const [a, k] = ik2(ly - L.hip.position.y, lz - L.hip.position.z, LEG1, LEG2, true);
        L.hip.rotation.x = a; L.knee.rotation.x = k; L.ankle.rotation.x = -(pitch + a + k);
      }
      // ---- head
      const lk = st.look || [noise1(t * 0.45, seed) * 0.35, noise1(t * 0.3, seed + 4) * 0.12];
      neck.rotation.set(-pitch * 0.55 + bow * 0.55 + lk[1] * 0.4, lk[0] * 0.45, 0);
      head.rotation.set(bow * 0.35 + lk[1] * 0.6 - sit * 0.15 + Math.sin(t * 1.7 + seed) * 0.02, lk[0] * 0.55, Math.sin(t * 0.8 + seed) * 0.04 * (1 - bow));
      for (const e of ears) e.g.rotation.set(-0.15 - earsBack * 0.9, 0, -e.s * (0.22 + earsBack * 0.35 + Math.max(0, Math.sin(t * 5 + e.s)) * 0.03));
      // ---- tail
      const wagA = (0.15 + wag * 0.55) * (1 - bow * 0.7);
      tailRoot.rotation.set(lerp(0.75, -0.1, Math.max(sit, bow * 0.6)) - pitch * 0.5, Math.sin(t * (2.2 + wag * 4)) * wagA * 0.6 + sit * 0.5, 0);
      tailSegs.forEach((s, i) => {
        s.rotation.x = -0.09 + Math.sin(t * 3.4 - i * 0.7 + seed) * 0.07 + sit * 0.05 - bow * 0.04;
        s.rotation.y = Math.sin(t * (2.2 + wag * 4) - i * 0.55) * wagA * 0.25 + sit * 0.12;
      });
      // ---- flames
      const f = glow * (0.9 + 0.1 * Math.sin(t * 11 + seed) * Math.sin(t * 7.3));
      for (const x of shards) {
        const l = x.len * (0.78 + 0.22 * Math.sin(t * x.f + x.ph) + 0.12 * Math.sin(t * x.f * 2.37 + x.ph * 1.7)) * (0.6 + 0.4 * Math.min(1, glow));
        x.s.scale.set(x.rad, l, x.rad);
      }
      const boost = 1 + flash * 1.6;
      flameMats.forEach((m, i) => m.color.copy(flameBase[i]).multiplyScalar(f * boost));
      allFur.forEach(([m, e]) => { m.emissiveIntensity = e * f * (1 + flash * 2.5); });
      eyeM.color.setRGB(2.3, 2.0, 1.2).multiplyScalar(Math.max(0.3, glow));
      halo.material.opacity = 0.2 * glow * sc;
      tailGlow.material.opacity = 0.16 * glow * sc;
      embers.update(t); embers.opacity = glow * smoothstep(0.5, 0.9, appear);
      const grounded = (st.wet ?? 1) * smoothstep(0.85, 1, appear);
      steam.update(t); steam.opacity = 0.35 * grounded * (0.7 + 0.3 * walk);
      wet.visible = grounded > 0.01; wetM.opacity = 0.55 * grounded; wet.scale.set(Math.max(1e-4, grounded), Math.max(1e-4, 1.5 * grounded), 1);
      if (pl) pl.intensity = 1.6 * scale * f * (smoothstep(0.02, 0.4, appear) + flash * 2.5);
    },
  };
}

// =================================================================== STORM HAWK
export function makeStormHawk({ scale = 1, light = true, seed = 21 } = {}) {
  const group = new THREE.Group();
  const rig = new THREE.Group(); group.add(rig);
  const R = makeRng(hash('hawk' + seed));
  const cloudD = stdMat('#3a4560', '#1a2448', 0.45, { roughness: 0.95 });
  const cloud = stdMat('#58668a', '#2a3c70', 0.55, { roughness: 0.95 });
  const cloudL = stdMat('#a4b2cc', '#3a5080', 0.4, { roughness: 0.95 });
  const under = stdMat('#2e3650', '#141c3a', 0.4, { roughness: 0.95 });              // darker storm underside
  // feather plates: slight satin sheen (low roughness + a little metal + night env reflections)
  const envT = envTexture();
  const featherMat = (c, e) => { const m = stdMat(c, e, 0.45, { roughness: 0.36, metalness: 0.18 }); if (envT) { m.envMap = envT; m.envMapIntensity = 0.9; } return m; };
  const featherD = featherMat('#3a4562', '#18224a'), featherM = featherMat('#56648a', '#263a6c');
  const dark = stdMat('#232a3c', '#0a1024', 0.3, { roughness: 0.9 });
  const beakM = stdMat('#e2e8f2', '#000000', 0, { roughness: 0.35, metalness: 0.2 });
  const beakTip = stdMat('#2a3040', '#000000', 0, { roughness: 0.3 });
  const yellow = stdMat('#e8b840', '#4a3000', 0.3, { roughness: 0.5 });
  const edgeM = basicHDR('#bfe4ff', 1.2);
  const eyeM = basicHDR('#e0f4ff', 1.9);
  const edgeBase = edgeM.color.clone();
  const B = (w, h, d, m, x, y, z, parent, r = 0.05) => { const b = mesh(rbox(w, h, d, Math.min(r, w * 0.45, h * 0.45, d * 0.45)), m); b.position.set(x, y, z); parent.add(b); return b; };

  // torso: local +Z = head direction. Pivot just above the feet.
  const PIV = 0.24;
  const torso = new THREE.Group(); torso.position.y = PIV; rig.add(torso);
  B(0.34, 0.34, 0.36, cloud, 0, 0.0, 0.12, torso, 0.13);          // chest
  B(0.36, 0.2, 0.46, cloudD, 0, 0.1, -0.02, torso, 0.09);          // mantle
  B(0.27, 0.2, 0.36, under, 0, -0.11, 0.06, torso, 0.09);          // dark storm underside
  B(0.24, 0.2, 0.24, cloud, 0, 0.0, -0.24, torso, 0.09);           // rump
  for (let i = 0; i < 7; i++) { // extra cloud puffs on the back/flanks to break the box silhouette
    const s = 0.1 + R() * 0.1; const a = R() * Math.PI;
    B(s, s, s, i % 2 ? cloud : cloudD, Math.cos(a) * 0.17, Math.sin(a) * 0.12 + 0.04, -0.28 + R() * 0.4, torso, s * 0.45);
  }
  // belly streaks (hawk barring)
  // head
  const neck = new THREE.Group(); neck.position.set(0, 0.1, 0.32); torso.add(neck);
  B(0.22, 0.2, 0.16, cloud, 0, -0.02, -0.04, neck, 0.07);
  const head = new THREE.Group(); head.position.set(0, 0.05, 0.04); neck.add(head);
  B(0.24, 0.22, 0.26, cloudD, 0, 0.05, 0.03, head, 0.08);           // skull
  B(0.2, 0.1, 0.08, cloudL, 0, -0.03, 0.12, head, 0.03);            // pale throat/cheek
  for (const s of [-1, 1]) {
    const brow = B(0.08, 0.035, 0.12, cloudD, s * 0.08, 0.135, 0.12, head, 0.012); brow.rotation.set(0.1, s * 0.2, s * -0.3);
    const eye = new THREE.Mesh(rbox(0.05, 0.032, 0.02, 0.01), eyeM); eye.position.set(s * 0.112, 0.095, 0.1); eye.rotation.set(0, s * 0.75, s * -0.15); head.add(eye);
    const stripe = B(0.02, 0.08, 0.06, dark, s * 0.122, 0.04, 0.08, head, 0.008); stripe.rotation.y = s * 0.6; // malar stripe
  }
  for (let i = 0; i < 3; i++) { const c = B(0.06, 0.03, 0.12, cloudD, (i - 1) * 0.06, 0.1, -0.13, head, 0.012); c.rotation.set(-0.25, (i - 1) * 0.35, 0); }
  const beak = new THREE.Group(); beak.position.set(0, 0.06, 0.16); head.add(beak);
  B(0.1, 0.045, 0.06, yellow, 0, 0.025, 0.0, beak, 0.015);          // cere
  B(0.085, 0.075, 0.1, beakM, 0, 0.0, 0.06, beak, 0.025);           // upper mandible
  const hook = B(0.055, 0.065, 0.05, beakM, 0, -0.03, 0.11, beak, 0.018); hook.rotation.x = 0.8; // hooked tip
  const hookTip = B(0.032, 0.035, 0.03, beakTip, 0, -0.062, 0.122, beak, 0.01); hookTip.rotation.x = 1.0;
  B(0.065, 0.025, 0.07, beakM, 0, -0.045, 0.05, beak, 0.01);        // lower mandible

  // wings — Euler 'YZX': roll (X, about the wing's long axis) → flap (Z) → sweep (Y)
  const wings = [];
  const bolts = [];
  const tips = [];
  for (const s of [-1, 1]) {
    const sh = new THREE.Group(); sh.position.set(s * 0.16, 0.08, 0.14); sh.rotation.order = 'YZX'; torso.add(sh);
    B(0.46, 0.07, 0.28, cloudD, s * 0.23, 0, -0.06, sh, 0.03);     // coverts
    B(0.46, 0.04, 0.05, cloudL, s * 0.23, 0.01, 0.075, sh, 0.015); // leading edge
    const secs = [];
    for (let i = 0; i < 5; i++) {
      const g = new THREE.Group(); g.position.set(s * (0.05 + i * 0.095), -0.012, -0.16); sh.add(g);
      B(0.085, 0.022, 0.3, i % 2 ? featherM : featherD, 0, 0, -0.13, g, 0.01);
      const tip = new THREE.Mesh(rbox(0.085, 0.024, 0.04, 0.008), edgeM); tip.position.set(0, 0, -0.27); g.add(tip); tips.push(tip);
      secs.push(g);
    }
    const hand = new THREE.Group(); hand.position.x = s * 0.46; hand.rotation.order = 'YZX'; sh.add(hand);
    B(0.3, 0.05, 0.22, cloudD, s * 0.14, 0, -0.05, hand, 0.02);
    B(0.3, 0.035, 0.04, cloudL, s * 0.14, 0.01, 0.065, hand, 0.012);
    const prims = [];
    for (let i = 0; i < 6; i++) {
      const g = new THREE.Group(); g.position.set(s * (0.06 + i * 0.045), -0.01 + i * 0.003, 0.02 - i * 0.035); hand.add(g);
      const len = 0.48 - Math.abs(i - 1.5) * 0.04;
      B(len, 0.02, 0.075, i % 2 ? featherM : featherD, s * len / 2, 0, 0, g, 0.01);
      const tip = new THREE.Mesh(rbox(0.09, 0.024, 0.078, 0.008), edgeM); tip.position.set(s * (len - 0.04), 0, 0); g.add(tip); tips.push(tip);
      prims.push(g);
    }
    // lightning crawling along the wing (alternating bolt variants read as crawling)
    const variants = [];
    for (let v = 0; v < 3; v++) {
      const a = makeLightning([s * 0.04, 0.04, 0.02], [s * 0.44, 0.03, -0.12 - v * 0.05], { seed: seed * 10 + v + (s > 0 ? 0 : 5), segments: 7, jag: 0.22, width: 0.012, branches: 2, intensity: 5 });
      sh.add(a.group);
      const b = makeLightning([s * 0.02, 0.03, 0.0], [s * 0.62, 0.02, -0.18 + v * 0.06], { seed: seed * 10 + 20 + v + (s > 0 ? 0 : 5), segments: 8, jag: 0.2, width: 0.011, branches: 2, intensity: 5 });
      hand.add(b.group);
      variants.push(a, b);
    }
    bolts.push(variants);
    wings.push({ s, sh, hand, prims, secs });
  }
  // tail fan
  const tail = new THREE.Group(); tail.position.set(0, 0.02, -0.32); torso.add(tail);
  const tailF = [];
  for (let i = 0; i < 7; i++) {
    const g = new THREE.Group(); tail.add(g);
    B(0.075, 0.02, 0.36, i % 2 ? featherM : featherD, 0, 0, -0.18, g, 0.01);
    B(0.077, 0.022, 0.035, dark, 0, 0.001, -0.25, g, 0.006); // tail band
    const tip = new THREE.Mesh(rbox(0.075, 0.024, 0.04, 0.008), edgeM); tip.position.set(0, 0, -0.35); g.add(tip);
    tailF.push({ g, k: i - 3 });
  }
  // legs (rig level, pivot at hip) — feathered trousers, yellow tarsi, talons
  const legs = [];
  for (const s of [-1, 1]) {
    const hip = new THREE.Group(); hip.position.set(s * 0.085, 0.2, 0.0); rig.add(hip);
    B(0.13, 0.15, 0.14, cloudL, 0, -0.04, 0, hip, 0.05);
    B(0.045, 0.1, 0.045, yellow, 0, -0.13, 0.01, hip, 0.015);
    const foot = new THREE.Group(); foot.position.set(0, -0.185, 0.01); hip.add(foot);
    const toes = [];
    for (const [ya, len] of [[-0.35, 0.09], [0, 0.1], [0.35, 0.09], [Math.PI, 0.07]]) {
      const tg = new THREE.Group(); tg.rotation.y = ya; foot.add(tg);
      B(0.028, 0.026, len, yellow, 0, -0.005, len / 2, tg, 0.01);
      const claw = new THREE.Group(); claw.position.set(0, 0, len); tg.add(claw);
      B(0.02, 0.05, 0.022, beakTip, 0, -0.022, 0.006, claw, 0.008);
      toes.push(claw);
    }
    legs.push({ hip, foot, toes });
  }
  const mist = makeParticles({ kind: 'dust', count: 50, seed, center: [0, 0.45, -0.1], box: [1.3, 0.8, 1.2], colors: [0x8fb0ff, 0xc0d8ff], size: 0.24, amp: 0.15, intensity: 0.7, opacity: 0.45, core: 0.1 });
  // soft volumetric cloud puffs (alpha-blended sprites: lighter on top, darker underneath) wrapped round the body
  const puffTex = canvasTex('hawkPuff', 64, 64, (g, w, h) => { const gr = g.createRadialGradient(w / 2, h / 2, 2, w / 2, h / 2, w / 2); gr.addColorStop(0, 'rgba(255,255,255,0.9)'); gr.addColorStop(0.5, 'rgba(255,255,255,0.45)'); gr.addColorStop(1, 'rgba(255,255,255,0)'); g.fillStyle = gr; g.fillRect(0, 0, w, h); });
  const puffs = [];
  for (let i = 0; i < 12; i++) {
    const top = i < 7, a = R() * Math.PI * (top ? 1 : -1);
    const m = new THREE.SpriteMaterial({ map: puffTex, color: top ? '#5e6a8c' : '#232a42', transparent: true, opacity: top ? 0.38 : 0.5, depthWrite: false });
    const sp = new THREE.Sprite(m); const sz = 0.3 + R() * 0.25; sp.scale.setScalar(sz);
    sp.position.set(Math.cos(a) * 0.2, Math.sin(a) * 0.14 + (top ? 0.04 : -0.06), -0.3 + R() * 0.55); torso.add(sp);
    puffs.push({ sp, m, base: m.opacity, sz, ph: R() * TAU });
  }
  // tiny snowflakes swirling in its wake
  const wake = makeParticles({ kind: 'firefly', count: 40, seed: seed + 3, center: [0, 0.45, -0.75], box: [0.9, 0.6, 1.0], colors: [0xffffff, 0xe4eeff], size: 0.028, amp: 0.35, intensity: 1.3, core: 0.6 });
  rig.add(wake.points);
  rig.add(mist.points);
  const sparks = makeParticles({ kind: 'sparkle', count: 36, seed: seed + 1, center: [0, 0.5, 0], box: [1.6, 0.8, 0.9], colors: [0xd8ecff, 0x9fd0ff], size: 0.06, intensity: 6 });
  rig.add(sparks.points);
  const halo = glowSprite(0x8fb8ff, 1.5, 0.22); halo.position.set(0, 0.5, 0); rig.add(halo);
  let pl = null;
  if (light) { pl = new THREE.PointLight(0xa8d0ff, 0, 5, 1); pl.position.set(0, 0.6, -0.4); group.add(pl); }
  rig.traverse((o) => { if (o.isMesh && o.material !== edgeM) o.castShadow = true; });
  group.scale.setScalar(scale);

  const glowMats = [[cloudD, 0.45], [cloud, 0.45], [cloudL, 0.4]];
  return {
    group, height: 0.9 * scale, anchors: { head }, rig,
    update(t, st = {}) {
      const glow = st.glow ?? 1, fly = clamp(st.fly ?? 0), bow = clamp(st.bow ?? 0), dive = clamp(st.dive ?? 0);
      const flap = st.flap ?? 0, appear = clamp(st.appear ?? 1), talons = clamp(st.talons ?? 0);
      const spread = clamp(st.spread ?? Math.max(fly, flap)) * (1 - dive * 0.55);
      const fr = (st.flapRate ?? 2.6) * TAU;
      const fp = t * fr + seed;
      const fl = Math.sin(fp) * flap;               // -1..1 stroke
      // ---- appear: rig grows from a knot of storm cloud
      const form = ease.outBack(smoothstep(0.25, 0.85, appear), 1.6);
      rig.scale.setScalar(Math.max(1e-4, form));
      // ---- body
      const perchPitch = -0.85 + bow * 0.55;
      const pitch = lerp(perchPitch, 0, fly) + dive * 0.9 + (st.pitch ?? 0) - fl * 0.06 * fly;
      torso.rotation.set(pitch, 0, 0);
      torso.position.y = PIV + Math.sin(t * 2.1 + seed) * 0.006 - fl * 0.025 * fly;
      const lk = st.look || [noise1(t * 0.7, seed) * 0.7, noise1(t * 0.5, seed + 2) * 0.12];
      // head held level against body pitch (hawks stabilise their heads)
      neck.rotation.set(-pitch * 0.75 + bow * 0.55, lk[0] * 0.35, 0);
      head.rotation.set(lk[1] + bow * 0.55 - dive * 0.2 + Math.sin(t * 1.3 + seed) * 0.03, lk[0] * 0.65, noise1(t * 0.9, seed + 7) * 0.08);
      // ---- wings
      const fold = 1 - spread;
      tips.forEach((m) => m.scale.setScalar(0.25 + 0.75 * smoothstep(0.1, 0.6, spread)));
      for (const w of wings) {
        const s = w.s;
        const droop = bow * 0.35;
        // sweep back when folded/diving; roll wing vertical when folded; flap raises/lowers
        const perchRaise = spread * (1 - fly) * (1 - bow);
        w.sh.rotation.y = s * (fold * 1.55 + dive * 0.9 - perchRaise * 0.5);
        w.sh.rotation.x = -fold * 1.3 - dive * 0.25;
        w.sh.rotation.z = s * (fl * 0.85 + perchRaise * 0.75 - droop - fold * 0.25 + fly * 0.06);
        w.hand.rotation.y = s * (-fold * 2.75 + dive * 0.35);
        w.hand.rotation.z = s * (Math.sin(fp - 0.7) * flap * 0.55 - droop * 0.4);
        w.hand.rotation.x = 0;
        w.prims.forEach((g, i) => { g.rotation.y = s * lerp(-0.1 + i * 0.2, 2.75 + i * 0.03, fold) + s * dive * (i * 0.05); g.rotation.z = s * Math.sin(fp - 1.2 - i * 0.15) * flap * 0.12; });
        w.secs.forEach((g, i) => { g.rotation.y = -s * lerp(0, 1.35, fold); });
      }
      // ---- tail
      const fan = clamp(st.tailFan ?? Math.max(fly * 0.7, bow * 0.6, talons));
      tail.rotation.set(-0.08 - fly * 0.05 + bow * -0.3 + Math.sin(t * 2 + seed) * 0.04 + fl * 0.05, noise1(t * 0.8, seed + 9) * 0.06, 0);
      tailF.forEach((f) => { f.g.rotation.y = f.k * lerp(0.03, 0.17, fan); f.g.position.y = Math.abs(f.k) * 0.004; });
      // ---- legs: tucked in flight, reaching when landing, gripping when perched
      const tuck = fly * (1 - talons);
      legs.forEach((L) => {
        L.hip.rotation.x = -tuck * 1.3 + talons * 0.9 - pitch * (1 - fly) * 0 ;
        L.hip.position.y = 0.2 + tuck * 0.06;
        L.foot.rotation.x = -talons * 0.6;
        const open = talons * (0.6 + 0.4 * Math.sin(t * 9));
        L.toes.forEach((c, i) => { c.rotation.x = lerp(0.9, -0.3, open); });
      });
      // ---- glow / lightning
      const lt = (st.lightning ?? 1) * glow;
      const step = Math.floor(t * 9); let strike = 0;
      bolts.forEach((vars, wi) => vars.forEach((b, vi) => {
        const which = (step + wi * 2 + (vi >> 1)) % 3 === (vi >> 1) ? 1 : 0;
        const pulse = Math.max(0, Math.sin(t * 4.1 + wi * 1.7 + vi * 0.9)) ;
        const on = lt * which * (pulse > 0.25 ? 1 : 0); strike += on;
        b.update(t + vi, on);
      }));
      const shimmer = 0.85 + 0.15 * Math.sin(t * 5.3 + seed) + 0.25 * Math.max(0, Math.sin(t * 4.1) - 0.6);
      edgeM.color.copy(edgeBase).multiplyScalar(glow * shimmer);
      eyeM.color.setRGB(1.7, 1.95, 2.2).multiplyScalar(Math.max(0.3, glow));
      glowMats.forEach(([m, e]) => { m.emissiveIntensity = e * glow; });
      mist.update(t); sparks.update(t); mist.opacity = 0.45 * glow; sparks.opacity = glow * Math.min(1, lt);
      halo.material.opacity = 0.22 * glow * form;
      for (const p of puffs) { p.sp.scale.setScalar(p.sz * (0.92 + 0.12 * Math.sin(t * 1.7 + p.ph))); p.m.opacity = p.base * Math.min(1, glow) * form; }
      wake.update(t); wake.opacity = Math.max(0.35, fly) * form;
      // each lightning arc throws a brief cold-blue flash onto whatever is near (faces, arm)
      if (pl) pl.intensity = (1.2 * glow * shimmer + 2.2 * Math.min(2, strike)) * scale * smoothstep(0.1, 0.6, appear);
    },
  };
}

// =================================================================== STONE BEAR
export function makeStoneBear({ scale = 1, light = true, seed = 31 } = {}) {
  const group = new THREE.Group();
  const rig = new THREE.Group(); group.add(rig);
  const R = makeRng(hash('bear' + seed));
  const nrm = rockNormal();
  // real rock: procedural stone PBR (albedo + normal + roughness), a few tonal/seed variants
  const rockMat = (c, sd = 0) => M.stone({ color: c, seed: sd, repeat: [0.45, 0.45], bump: 1.6 });
  const rock = rockMat('#7d7c80', 1), rockD = rockMat('#606168', 2), rockL = rockMat('#9a958b', 3);
  const moss = M.bark({ color: '#5d8a36', seed: 4, repeat: [2, 2], bump: 1.6 });
  const mossD = M.bark({ color: '#46702c', seed: 5, repeat: [2, 2], bump: 1.6 });
  const snowM = M.snow({ seed: 2, repeat: [0.8, 0.8] });
  const grooveM = new THREE.MeshStandardMaterial({ color: '#0d1716', roughness: 0.9 });
  const noseM = new THREE.MeshStandardMaterial({ color: '#25252a', roughness: 0.4 });
  const runeM = basicHDR('#3ff5e0', 1.6);
  const eyeM = basicHDR('#7ffff2', 2.6);
  const runeBase = runeM.color.clone();
  const blocks = [];
  // pivots (rig space, rest)
  const BP = { y: 1.42, z: -1.0 };                       // body pivot (rear hips)
  const body = new THREE.Group(); body.position.set(0, BP.y, BP.z); rig.add(body);
  /** block in rig-space coords (parentOrigin = rig-space origin of parent at rest) */
  function blk(w, h, d, x, y, z, m, parent, origin, opt = {}) {
    const b = mesh(rbox(w, h, d, Math.min(0.08, w * 0.2, h * 0.2, d * 0.2)), m);
    const lx = x - origin[0], ly = y - origin[1], lz = z - origin[2];
    const rx = opt.rx ?? (R() - 0.5) * 0.08, ry = opt.ry ?? (R() - 0.5) * 0.1, rz = opt.rz ?? (R() - 0.5) * 0.08;
    b.position.set(lx, ly, lz); b.rotation.set(rx, ry, rz); parent.add(b);
    const ang = R() * TAU, rad = 1.6 + R() * 2.2;
    blocks.push({ b, rest: [lx, ly, lz, rx, ry, rz], origin, worldY: y, h,
      start: [Math.sin(ang) * rad - origin[0], -h * 0.6 - origin[1], Math.cos(ang) * rad * 0.8 + 0.4 - origin[2]],
      spin: [(R() - 0.5) * 6, (R() - 0.5) * 6, (R() - 0.5) * 6], order: 0 });
    if (opt.runes) addRunes(b, w, h, d, opt.runes, opt.face || 'side');
    if (opt.moss) addMoss(b, w, h, d, opt.moss);
    if (opt.moss || opt.snow) addSnow(b, w, h, d);
    return b;
  }
  function addRunes(b, w, h, d, n, face) {
    // zig-zag glowing crack on the chosen faces
    const faces = face === 'side' ? [[1, 0], [-1, 0]] : face === 'front' ? [[0, 1]] : face === 'all' ? [[1, 0], [-1, 0], [0, 1]] : [[0, 1]];
    for (const [fx, fz] of faces) {
      for (let c = 0; c < n; c++) {
        let u = (R() - 0.5) * 0.6, v = (R() - 0.5) * 0.5 + 0.15;
        const W = fx ? d : w; // width along the face
        for (let k = 0; k < 3 + Math.floor(R() * 2); k++) {
          const du = (R() - 0.5) * 0.35, dv = -(0.12 + R() * 0.2);
          const u2 = clamp(u + du, -0.42, 0.42), v2 = clamp(v + dv, -0.42, 0.42);
          const a = [u * W, v * h], bb = [u2 * W, v2 * h];
          const len = Math.hypot(bb[0] - a[0], bb[1] - a[1]); if (len < 0.03) continue;
          // recessed groove: dark chipped lip flush with the face, glowing seam sunk inside it
          const mx = (a[0] + bb[0]) / 2, my = (a[1] + bb[1]) / 2;
          const ang = Math.atan2(bb[0] - a[0], bb[1] - a[1]);
          for (const [wd, dp, m] of [[0.075, 0.004, grooveM], [0.024, 0.006, runeM]]) {
            const seg = new THREE.Mesh(rbox(wd, len + (m === runeM ? 0.0 : 0.05), 0.012, 0.004), m);
            if (fx) { seg.position.set(fx * (w / 2 + dp - 0.004), my, mx); seg.rotation.set(0, Math.PI / 2, 0); seg.rotateZ(-ang * fx); }
            else { seg.position.set(mx, my, fz * (d / 2 + dp - 0.004)); seg.rotation.set(0, 0, -ang); }
            seg.castShadow = false; b.add(seg);
          }
          u = u2; v = v2;
        }
      }
    }
  }
  function addMoss(b, w, h, d, n) {
    // raised, lumpy moss cushions (clusters of soft rounded lumps), a few strands hanging over the edge
    for (let i = 0; i < n; i++) {
      const cx = (R() - 0.5) * w * 0.6, cz = (R() - 0.5) * d * 0.6, rad = Math.min(w, d) * (0.16 + R() * 0.14);
      const nl = 3 + Math.floor(R() * 3);
      for (let k = 0; k < nl; k++) {
        const lw = rad * (0.7 + R() * 0.7), lh = 0.05 + R() * 0.07;
        const m = mesh(rbox(lw, lh, lw * (0.8 + R() * 0.4), Math.min(lw, lh) * 0.45, 2), R() < 0.6 ? moss : mossD);
        m.position.set(clamp(cx + (R() - 0.5) * rad * 1.4, -w / 2 + lw / 2, w / 2 - lw / 2), h / 2 + lh * 0.35, clamp(cz + (R() - 0.5) * rad * 1.4, -d / 2 + lw / 2, d / 2 - lw / 2));
        m.rotation.y = R() * 3; b.add(m);
      }
      if (R() < 0.5) { const hang = mesh(rbox(rad * 0.8, 0.16 + R() * 0.18, 0.04, 0.015), mossD); hang.position.set(cx, h / 2 - 0.09, (R() < 0.5 ? 1 : -1) * (d / 2 + 0.015)); b.add(hang); }
    }
  }
  // settled snow: soft caps on upward faces (scale in once the bear has assembled)
  const snowCaps = [];
  function addSnow(b, w, h, d) {
    const n = 2 + Math.floor(R() * 2);
    for (let k = 0; k < n; k++) {
      const sw = Math.min(0.55, w * (0.22 + R() * 0.25)), sd = Math.min(0.5, d * (0.22 + R() * 0.25)), sh = 0.03 + R() * 0.03;
      const m = mesh(rbox(sw, sh, sd, sh * 0.48, 2), snowM);
      m.position.set((R() - 0.5) * (w - sw) * 0.9, h / 2 + sh * 0.3, (R() - 0.5) * (d - sd) * 0.9);
      m.rotation.y = (R() - 0.5) * 0.4; m.castShadow = false; b.add(m);
      snowCaps.push({ m, sy: 1, d: R() * 0.5 });
    }
  }
  const bO = [0, BP.y, BP.z];
  // --- torso blocks (rig coords)
  blk(1.62, 1.25, 1.2, 0, 1.68, 0.5, rock, body, bO, { runes: 2, face: 'side' });          // shoulders/chest
  blk(1.36, 0.6, 1.05, 0, 2.45, 0.3, rockD, body, bO, { moss: 3, rx: 0.1 });             // hump (highest point)
  blk(1.46, 1.08, 1.0, 0, 1.64, -0.42, rockD, body, bO, { moss: 2 });                     // waist
  blk(1.4, 0.98, 0.85, 0, 1.62, -1.2, rock, body, bO, { moss: 2, runes: 1, face: 'side' }); // rump
  blk(0.32, 0.26, 0.22, 0, 1.96, -1.67, rockD, body, bO);                                  // tail
  blk(1.22, 0.85, 0.3, 0, 1.55, 1.16, rockL, body, bO, { runes: 2, face: 'front', rx: 0.05 }); // chest plate
  blk(0.9, 0.24, 0.7, 0.05, 2.28, -0.5, rock, body, bO, { moss: 2 });
  for (const s of [-1, 1]) {
    blk(0.32, 0.95, 0.95, s * 0.86, 1.76, 0.52, rockL, body, bO, { snow: true });                          // shoulder plates
    blk(0.26, 0.72, 0.8, s * 0.78, 1.58, -1.1, rock, body, bO);
    blk(0.24, 0.5, 0.7, s * 0.76, 1.32, -0.38, rockL, body, bO);
  }
  // shoulder rune rings
  for (const s of [-1, 1]) { const ring = new THREE.Mesh(new THREE.TorusGeometry(0.22, 0.022, 4, 20), runeM); ring.position.set(s * 1.025, 1.8 - BP.y, 0.52 - BP.z); ring.rotation.y = Math.PI / 2; body.add(ring); blocks.push({ b: ring, rest: [ring.position.x, ring.position.y, ring.position.z, 0, Math.PI / 2, 0], origin: bO, worldY: 2.9, h: 0.4, start: [s * 2.5, -1 - BP.y, 0.5 - BP.z], spin: [0, 3, 0], isRune: true }); }
  // --- legs (IK)
  const L1 = 0.62, L2 = 0.5, PAWH = 0.2;
  const legs = [];
  for (const [x, z, front] of [[0.56, 0.62, true], [-0.56, 0.62, true], [0.56, -1.12, false], [-0.56, -1.12, false]]) {
    const hy = 1.27;
    const hip = new THREE.Group(); hip.position.set(x, hy - BP.y, z - BP.z); body.add(hip);
    const hO = [x, hy, z];
    blk(0.62, 0.82, front ? 0.66 : 0.78, x, hy - 0.28, z, front ? rock : rockD, hip, hO, { rx: 0, rz: 0, runes: front ? 1 : 0, face: 'front' });
    const knee = new THREE.Group(); knee.position.y = -L1; hip.add(knee);
    const kO = [x, hy - L1, z];
    blk(0.54, 0.6, 0.56, x, hy - L1 - 0.24, z, rockD, knee, kO, { rx: 0, rz: 0 });
    const ankle = new THREE.Group(); ankle.position.y = -L2; knee.add(ankle);
    const aO = [x, hy - L1 - L2, z];
    blk(0.64, PAWH, 0.78, x, PAWH / 2, z + 0.1, rock, ankle, [x, PAWH, z], { rx: 0, rz: 0 });
    for (let c = -1; c <= 1; c++) blk(0.13, 0.12, 0.14, x + c * 0.2, 0.07, z + 0.52, rockL, ankle, [x, PAWH, z], { rx: 0, ry: 0, rz: 0 });
    ankle.position.y = -L2; // paw blocks placed relative to ankle origin (y=PAWH above ground)
    legs.push({ hip, knee, ankle, x, z, front, hy });
  }
  // --- neck & head
  const NO = [0, 2.0, 1.12];
  const neck = new THREE.Group(); neck.position.set(NO[0], NO[1] - BP.y - 0.24, NO[2] - BP.z + 0.06); body.add(neck); // head carried low, below the hump
  blk(0.92, 0.82, 0.62, 0, 1.94, 1.28, rock, neck, NO);
  const HO = [0, 1.98, 1.55];
  const head = new THREE.Group(); head.position.set(0, HO[1] - NO[1], HO[2] - NO[2]); neck.add(head);
  blk(1.06, 0.8, 0.76, 0, 2.02, 1.8, rock, head, HO, { rx: 0, rz: 0 });                     // skull
  blk(1.0, 0.18, 0.2, 0, 2.3, 2.12, rockD, head, HO, { rx: 0.05, ry: 0, rz: 0 });              // brow
  blk(0.6, 0.44, 0.78, 0, 1.86, 2.5, rockL, head, HO, { rx: 0.04, ry: 0, rz: 0 });           // long muzzle
  blk(0.46, 0.16, 0.62, 0, 1.6, 2.42, rockD, head, HO, { rx: 0, ry: 0, rz: 0 });               // jaw
  for (const s of [-1, 1]) {
    blk(0.22, 0.44, 0.56, s * 0.56, 1.94, 1.86, rockD, head, HO, { ry: 0, rz: s * 0.05 });       // cheeks
    const ear = mesh(rbox(0.4, 0.38, 0.2, 0.15, 3), rockD); ear.position.set(s * 0.44, 2.52 - HO[1], 1.58 - HO[2]); ear.rotation.z = s * -0.25; head.add(ear);
    const inner = mesh(rbox(0.18, 0.16, 0.06, 0.06, 2), noseM); inner.position.set(0, -0.02, 0.08); ear.add(inner);
    blocks.push({ b: ear, rest: [ear.position.x, ear.position.y, ear.position.z, 0, 0, s * -0.25], origin: HO, worldY: 2.6, h: 0.3, start: [s * 2.2 - HO[0], -0.4 - HO[1], 0.8 - HO[2]], spin: [2, 3, 1] });
  }
  const headExtras = new THREE.Group(); head.add(headExtras); // eyes, nose, forehead rune: appear last
  const nose = mesh(rbox(0.3, 0.18, 0.14, 0.05), noseM); nose.position.set(0, 1.99 - HO[1], 2.9 - HO[2]); headExtras.add(nose);
  for (const s of [-1, 1]) {
    const e = new THREE.Mesh(rbox(0.14, 0.07, 0.04, 0.015), eyeM); e.position.set(s * 0.26, 2.15 - HO[1], 2.19 - HO[2]); e.rotation.z = s * 0.12; headExtras.add(e);
    const eg = glowSprite(0x60fff0, 0.45, 0.35); eg.position.copy(e.position).add(new THREE.Vector3(0, 0, 0.05)); headExtras.add(eg);
  }
  const forehead = new THREE.Mesh(new THREE.OctahedronGeometry(0.1), runeM); forehead.position.set(0, 2.33 - HO[1], 2.26 - HO[2]); forehead.scale.set(0.6, 0.9, 0.3); headExtras.add(forehead);
  // assembly order: low blocks first, head last
  const ys = blocks.map((b) => b.worldY + (b.origin === HO ? 1.0 : 0));
  const yMin = Math.min(...ys), yMax = Math.max(...ys);
  blocks.forEach((b, i) => { b.order = 0.55 * (ys[i] - yMin) / (yMax - yMin) + hash01(i, seed) * 0.08; });

  // debris: cobbles lifting off the ground and streaming into the body
  const debris = [];
  const cobbleM = rockMat('#77757a');
  for (let i = 0; i < 34; i++) {
    const m = mesh(rbox(0.26 + R() * 0.16, 0.1, 0.22 + R() * 0.14, 0.04), cobbleM); rig.add(m);
    const a = R() * TAU, r = 1.2 + R() * 2.6;
    debris.push({ m, x: Math.sin(a) * r, z: Math.cos(a) * r * 0.9, d: R() * 0.35, ty: 0.8 + R() * 1.6, tx: (R() - 0.5) * 1.2, tz: (R() - 0.5) * 2.4, sp: (R() - 0.5) * 8 });
  }
  // rubble shaken loose while it moves (stateless: each pebble loops on its own period, shown only while moving)
  const rubble = [];
  for (let i = 0; i < 16; i++) {
    const m = mesh(rbox(0.06 + R() * 0.07, 0.05 + R() * 0.05, 0.06 + R() * 0.07, 0.015), i % 3 ? rockD : rock); m.castShadow = false; rig.add(m);
    rubble.push({ m, x: (R() - 0.5) * 1.6, y: 1.2 + R() * 1.1, z: -1.2 + R() * 3.4, P: 0.7 + R() * 0.6, ph: R() * 3, th: R(), sp: (R() - 0.5) * 10, dx: (R() - 0.5) * 0.8 });
  }
  const halo = glowSprite(0x40ffe0, 4.2, 0.16); halo.position.set(0, 1.7, 0.4); rig.add(halo);
  const motes = makeParticles({ kind: 'rise', count: 60, seed, center: [0, 0.2, 0], box: [2.2, 3.2, 3.0], colors: [0x60fff0, 0xa0fff8], size: 0.06, speed: 0.4, amp: 0.2, intensity: 4 });
  rig.add(motes.points);
  let pl = null;
  if (light) { pl = new THREE.PointLight(0x40ffe0, 0, 8, 1); pl.position.set(0, 2.6, 3.2); group.add(pl); }
  rig.traverse((o) => { if (o.isMesh && o.material !== runeM && o.material !== eyeM) { o.castShadow = true; o.receiveShadow = true; } });
  group.scale.setScalar(scale);

  return {
    group, height: 2.6 * scale, anchors: { head }, rig,
    update(t, st = {}) {
      const glow = st.glow ?? 1, bow = clamp(st.bow ?? 0), walk = st.walk ?? 0, asm = clamp(st.assemble ?? st.appear ?? 1);
      const hd = clamp(Math.max(st.headDown ?? 0, bow * 0.6));
      const breathe = (st.breathe ?? 1) * smoothstep(0.9, 1, asm);
      const ph = (st.phase ?? t * (st.speed ?? 0.9)) * TAU;
      const br = Math.sin(t * 1.5 + seed);
      // ---- body pose: bow lowers the front (pitch nose-down about the rear hips)
      const pitch = bow * 0.3 + hd * 0.05 + br * 0.006 * breathe;
      const Py = BP.y + br * 0.012 * breathe + bow * 0.02, Pz = BP.z;
      body.position.set(0, Py, Pz); body.rotation.set(pitch, 0, Math.sin(ph) * 0.02 * walk);
      body.scale.set(1 + br * 0.008 * breathe, 1, 1 + br * 0.006 * breathe);
      for (const L of legs) {
        const cyc = ph + (L.front === (L.x > 0) ? 0 : Math.PI);
        const fz = L.z + Math.sin(cyc) * 0.3 * walk + (L.front ? 0.28 * bow : 0), fy = PAWH + Math.max(0, Math.cos(cyc)) * 0.18 * walk;
        const [ly, lz] = toPitchLocal(fy, fz, Py, Pz, pitch);
        const [a, k] = ik2(ly - L.hip.position.y, lz - L.hip.position.z, L1, L2, !L.front);
        L.hip.rotation.x = a; L.knee.rotation.x = k; L.ankle.rotation.x = -(pitch + a + k);
      }
      const lk = st.look || [noise1(t * 0.25, seed) * 0.18, 0];
      neck.rotation.set(hd * 0.55 + bow * 0.35 - pitch * 0.3 + br * 0.015 * breathe, lk[0] * 0.5, 0);
      head.rotation.set(hd * 0.35 + bow * 0.25 + lk[1], lk[0] * 0.5, noise1(t * 0.3, seed + 3) * 0.03 + (st.tilt ?? 0));
      // ---- assembly
      const done = asm >= 1;
      for (const b of blocks) {
        const p = done ? 1 : clamp((asm - b.order) / 0.36);
        const r = b.rest;
        if (p >= 1) { b.b.position.set(r[0], r[1], r[2]); b.b.rotation.set(r[3], r[4], r[5]); b.b.scale.setScalar(1); continue; }
        const e = ease.inOutCubic(p), lock = ease.outBack(smoothstep(0.75, 1, p), 2.5);
        const arc = Math.sin(Math.PI * Math.min(1, p * 1.1)) * 0.9;
        b.b.position.set(lerp(b.start[0], r[0], e), lerp(b.start[1], r[1], e) + arc, lerp(b.start[2], r[2], e));
        const sp = (1 - e);
        b.b.rotation.set(r[3] + b.spin[0] * sp, r[4] + b.spin[1] * sp, r[5] + b.spin[2] * sp);
        b.b.scale.setScalar(Math.max(1e-4, lerp(0.55, 1, e) * (p >= 0.75 ? lerp(1.1, 1, lock) : 1) * smoothstep(0, 0.05, p)));
      }
      const snowK = (st.snow ?? 1) * smoothstep(0.97, 1, asm) * smoothstep(0, 0.9, st.sinceAssembled ?? 99);
      for (const c of snowCaps) { const k = smoothstep(c.d * 0.5, 0.5 + c.d * 0.5, snowK); c.m.scale.set(Math.max(1e-4, 0.6 + 0.4 * k), Math.max(1e-4, k), Math.max(1e-4, 0.6 + 0.4 * k)); c.m.visible = k > 0.01; }
      const moving = st.rubble ?? clamp(walk * 1.2 + 4 * bow * (1 - bow) + 3 * hd * (1 - hd) + (asm > 0.97 && asm < 1 ? 1 : 0));
      for (const r of rubble) {
        const u = ((t + r.ph) % r.P) / r.P, life = u * r.P;
        const vis = done && moving > r.th * 0.8 + 0.1 && u < 0.85;
        r.m.visible = vis;
        if (!vis) continue;
        const y = Math.max(0.03, r.y - 4.9 * life * life);
        r.m.position.set(r.x + r.dx * life, y, r.z);
        r.m.rotation.set(r.sp * life, r.sp * 0.6 * life, 0);
        r.m.scale.setScalar(y <= 0.031 ? Math.max(1e-4, 1 - (u - 0.6) * 4) : 1);
      }
      const hx = smoothstep(0.9, 1, asm);
      headExtras.scale.setScalar(Math.max(1e-4, ease.outBack(hx, 2)));
      for (const d of debris) {
        const p = clamp((asm - d.d) / 0.45);
        const vis = asm < 1 && p > 0 && p < 1;
        d.m.visible = vis;
        if (!vis) continue;
        const e = ease.inOutSine(p);
        const swirlA = e * 3 + d.sp;
        d.m.position.set(lerp(d.x, d.tx, e) + Math.sin(swirlA) * 0.4 * Math.sin(Math.PI * e), 0.05 + Math.sin(Math.PI * e * 0.9) * d.ty + e * 1.4, lerp(d.z, d.tz, e));
        d.m.rotation.set(d.sp * e, d.sp * 0.7 * e, d.sp * 0.4 * e);
        d.m.scale.setScalar(Math.max(1e-4, 1 - smoothstep(0.7, 1, p)));
      }
      // ---- glow: runes ignite as the bear completes, flash on completion
      const ign = smoothstep(0.75, 1, asm);
      const flash = smoothstep(0.92, 1, asm) * Math.exp(-Math.max(0, (st.sinceAssembled ?? 99)) * 3);
      const pulse = glow * (0.82 + 0.18 * Math.sin(t * 2.2 + seed)) * (0.15 + 0.85 * ign) + flash * 2;
      runeM.color.copy(runeBase).multiplyScalar(pulse);
      eyeM.color.setRGB(1.0, 2.7, 2.5).multiplyScalar(Math.max(0.2, pulse));
      halo.material.opacity = 0.16 * glow * ign;
      motes.update(t); motes.opacity = glow * ign;
      if (pl) pl.intensity = 2.2 * scale * pulse * (0.3 + 0.7 * ign);
    },
  };
}

// Spirit beasts (first versions). Each factory returns { group, update(t, state), height, anchors }.
// Origin at the feet (ground contact), facing +Z, sizes in metres.
// state (all optional): { glow 0..1 (default 1), bow 0..1 (head lowered/bowing), walk 0..1 (leg cycle amount),
//   flap 0..1 (hawk wing flap amount), fly 0..1 (hawk: wings spread in flight), headDown 0..1 (bear), look:[yaw,pitch] }
import * as THREE from 'three';
import { rbox, mat, mesh, makeRng, hash, TAU, noise1, clamp, lerp } from './core.js';
import { makeParticles, makeLightning, glowSprite } from './fx.js';

function emissiveMat(color, emissive, ei = 1.5, opts = {}) {
  return new THREE.MeshStandardMaterial({ color, emissive, emissiveIntensity: ei, roughness: 0.5, ...opts });
}

// ------------------------------------------------------------------ FIRE FOX
export function makeFireFox({ scale = 1, light = true, seed = 11 } = {}) {
  const group = new THREE.Group();
  const rig = new THREE.Group(); group.add(rig);
  const fur = emissiveMat('#ff7a1a', '#ff4a00', 0.45);
  const furHot = emissiveMat('#ffb030', '#ff9a10', 1.1);
  const furDark = emissiveMat('#8a2a08', '#7a1800', 0.35);
  const white = emissiveMat('#fff0d0', '#ffc070', 0.55);
  const body = mesh(rbox(0.42, 0.38, 0.85, 0.1), fur); body.position.set(0, 0.5, 0); rig.add(body);
  const chest = mesh(rbox(0.3, 0.28, 0.2, 0.08), white); chest.position.set(0, 0.48, 0.38); rig.add(chest);
  // head
  const neck = new THREE.Group(); neck.position.set(0, 0.66, 0.38); rig.add(neck);
  const head = mesh(rbox(0.4, 0.34, 0.36, 0.1), fur); head.position.set(0, 0.12, 0.12); neck.add(head);
  const snout = mesh(rbox(0.2, 0.15, 0.24, 0.05), white); snout.position.set(0, 0.04, 0.38); neck.add(snout);
  const nose = mesh(rbox(0.07, 0.06, 0.05, 0.02), mat('#2a1008')); nose.position.set(0, 0.1, 0.5); neck.add(nose);
  for (const s of [-1, 1]) {
    const ear = mesh(new THREE.ConeGeometry(0.1, 0.24, 4), furHot); ear.position.set(s * 0.12, 0.38, 0.06); ear.rotation.set(-0.1, Math.PI / 4, s * -0.2); neck.add(ear);
    const eye = new THREE.Mesh(rbox(0.08, 0.06, 0.02, 0.01), new THREE.MeshBasicMaterial({ color: new THREE.Color(6, 5, 2.4) })); eye.position.set(s * 0.1, 0.17, 0.3); eye.rotation.z = s * -0.25; neck.add(eye);
  }
  // legs
  const legs = [];
  for (const [x, z] of [[0.13, 0.28], [-0.13, 0.28], [0.13, -0.28], [-0.13, -0.28]]) {
    const hip = new THREE.Group(); hip.position.set(x, 0.42, z); rig.add(hip);
    const l = mesh(rbox(0.12, 0.42, 0.12, 0.04), furDark); l.position.y = -0.21; hip.add(l);
    const paw = mesh(rbox(0.14, 0.06, 0.16, 0.025), furHot); paw.position.set(0, -0.41, 0.02); hip.add(paw);
    legs.push(hip);
  }
  // flame tail: chain of segments
  const tail = new THREE.Group(); tail.position.set(0, 0.6, -0.42); rig.add(tail);
  const segs = [];
  let parent = tail;
  const tailMats = [fur, fur, furHot, furHot, white];
  for (let i = 0; i < 5; i++) {
    const g = new THREE.Group(); g.position.set(0, 0, i === 0 ? 0 : -0.17); parent.add(g);
    const w = 0.26 - i * 0.03;
    const m = mesh(rbox(w, w, 0.22, 0.06), tailMats[i]); m.position.z = -0.08; g.add(m);
    segs.push(g); parent = g;
  }
  const halo = glowSprite(0xff8a30, 2.2, 0.35); halo.position.set(0, 0.6, 0); rig.add(halo);
  const embers = makeParticles({ kind: 'ember', count: 70, seed, center: [0, 0.4, -0.3], box: [0.7, 1.6, 0.9], colors: [0xffb040, 0xff6a10, 0xffe080], size: 0.05, speed: 0.9, amp: 0.6, intensity: 4 });
  rig.add(embers.points);
  let pl = null;
  if (light) { pl = new THREE.PointLight(0xff8a30, 3, 5, 1.7); pl.position.set(0, 0.9, 0); rig.add(pl); }
  rig.traverse((o) => { if (o.isMesh) o.castShadow = true; });
  group.scale.setScalar(scale);
  return {
    group, height: 1.0 * scale, anchors: { head: neck },
    update(t, st = {}) {
      const glow = st.glow ?? 1, bow = st.bow ?? 0, walk = st.walk ?? 0;
      const b = Math.sin(t * 3 + seed);
      body.position.y = 0.5 + b * 0.01;
      neck.rotation.x = 0.1 * b * 0.2 + bow * 0.9 + (st.look ? st.look[1] : 0);
      neck.rotation.y = (st.look ? st.look[0] : noise1(t * 0.5, seed) * 0.25);
      rig.rotation.x = bow * 0.18; rig.position.y = -bow * 0.08;
      legs.forEach((l, i) => { l.rotation.x = Math.sin(t * 9 + (i === 0 || i === 3 ? 0 : Math.PI)) * 0.6 * walk + (i < 2 ? -bow * 0.5 : 0); });
      segs.forEach((s, i) => { s.rotation.x = 0.35 + Math.sin(t * 4 - i * 0.7) * 0.12; s.rotation.y = Math.sin(t * 2.6 - i * 0.6 + seed) * 0.28; });
      const f = glow * (0.85 + 0.15 * Math.sin(t * 11 + seed));
      fur.emissiveIntensity = 0.45 * f; furHot.emissiveIntensity = 1.1 * f; furDark.emissiveIntensity = 0.35 * f; white.emissiveIntensity = 0.55 * f;
      halo.material.opacity = 0.35 * glow;
      embers.update(t); embers.opacity = glow;
      if (pl) pl.intensity = 3 * f;
    },
  };
}

// ------------------------------------------------------------------ STORM HAWK
export function makeStormHawk({ scale = 1, light = true, seed = 21 } = {}) {
  const group = new THREE.Group();
  const rig = new THREE.Group(); group.add(rig);
  const cloud = emissiveMat('#4a5878', '#1c2a50', 0.6, { roughness: 0.9 });
  const cloudL = emissiveMat('#7d8cae', '#2e4070', 0.6, { roughness: 0.9 });
  const eyeM = new THREE.MeshBasicMaterial({ color: new THREE.Color(5, 6, 8) });
  const beakM = mat('#c8ccd8', { metalness: 0.4, roughness: 0.4 });
  const body = mesh(rbox(0.36, 0.38, 0.7, 0.12), cloud); body.position.set(0, 0.45, 0); body.rotation.x = -0.35; rig.add(body);
  const belly = mesh(rbox(0.28, 0.26, 0.4, 0.1), cloudL); belly.position.set(0, 0.38, 0.12); belly.rotation.x = -0.35; rig.add(belly);
  const neck = new THREE.Group(); neck.position.set(0, 0.68, 0.22); rig.add(neck);
  const head = mesh(rbox(0.3, 0.28, 0.32, 0.09), cloud); head.position.set(0, 0.1, 0.06); neck.add(head);
  const beak = mesh(new THREE.ConeGeometry(0.07, 0.2, 4), beakM); beak.rotation.set(Math.PI / 2 + 0.4, 0, 0); beak.position.set(0, 0.04, 0.28); neck.add(beak);
  for (const s of [-1, 1]) { const e = new THREE.Mesh(rbox(0.08, 0.05, 0.03, 0.01), eyeM); e.position.set(s * 0.13, 0.14, 0.17); e.rotation.y = s * 0.5; e.rotation.z = s * -0.2; neck.add(e); }
  // brow crest
  const crest = mesh(rbox(0.2, 0.06, 0.2, 0.02), cloudL); crest.position.set(0, 0.26, 0.0); crest.rotation.x = -0.4; neck.add(crest);
  // wings: shoulder -> mid -> tip
  const wings = [];
  const bolts = [];
  for (const s of [-1, 1]) {
    const sh = new THREE.Group(); sh.position.set(s * 0.17, 0.55, 0.05); rig.add(sh);
    const w1 = mesh(rbox(0.55, 0.07, 0.42, 0.03), cloud); w1.position.x = s * 0.27; sh.add(w1);
    const mid = new THREE.Group(); mid.position.x = s * 0.55; sh.add(mid);
    const w2 = mesh(rbox(0.5, 0.06, 0.36, 0.03), cloudL); w2.position.x = s * 0.25; mid.add(w2);
    const tip = new THREE.Group(); tip.position.x = s * 0.5; mid.add(tip);
    for (let k = 0; k < 4; k++) { const f = mesh(rbox(0.34, 0.04, 0.08, 0.015), cloud); f.position.set(s * 0.15, 0, 0.12 - k * 0.09); f.rotation.y = s * (k * 0.18 - 0.1); tip.add(f); }
    const bolt = makeLightning([0, 0, 0], [s * 1.1, 0.02, -0.05], { seed: seed + (s > 0 ? 1 : 2), segments: 8, jag: 0.12, width: 0.018, branches: 2, intensity: 7 });
    bolt.group.position.set(0, 0.05, 0); sh.add(bolt.group); bolts.push(bolt);
    wings.push({ sh, mid, tip, s });
  }
  // tail fan
  const tail = new THREE.Group(); tail.position.set(0, 0.36, -0.38); rig.add(tail);
  for (let k = -2; k <= 2; k++) { const f = mesh(rbox(0.09, 0.04, 0.42, 0.015), k % 2 ? cloud : cloudL); f.position.set(k * 0.06, 0, -0.18); f.rotation.y = k * 0.12; tail.add(f); }
  // legs/talons
  for (const s of [-1, 1]) { const l = mesh(rbox(0.06, 0.22, 0.06, 0.02), beakM); l.position.set(s * 0.09, 0.13, 0.05); rig.add(l); const tl = mesh(rbox(0.12, 0.04, 0.14, 0.01), beakM); tl.position.set(s * 0.09, 0.02, 0.08); rig.add(tl); }
  const mist = makeParticles({ kind: 'dust', count: 40, seed, center: [0, 0.5, 0], box: [1.4, 0.8, 1.2], colors: [0x8fb0ff, 0xc0d8ff], size: 0.22, amp: 0.15, intensity: 0.8, opacity: 0.5, core: 0.1 });
  rig.add(mist.points);
  const sparks = makeParticles({ kind: 'sparkle', count: 30, seed: seed + 1, center: [0, 0.55, 0], box: [2.2, 0.5, 0.8], colors: [0xd8ecff, 0x9fd0ff], size: 0.07, intensity: 6 });
  rig.add(sparks.points);
  const halo = glowSprite(0x8fb8ff, 1.8, 0.35); halo.position.set(0, 0.55, 0); rig.add(halo);
  let pl = null;
  if (light) { pl = new THREE.PointLight(0x9fc0ff, 2, 5, 1.7); pl.position.set(0, 0.9, 0.2); rig.add(pl); }
  rig.traverse((o) => { if (o.isMesh) o.castShadow = true; });
  group.scale.setScalar(scale);
  return {
    group, height: 0.9 * scale, anchors: { head: neck },
    update(t, st = {}) {
      const glow = st.glow ?? 1, flap = st.flap ?? 0, fly = st.fly ?? 0, bow = st.bow ?? 0;
      const fl = Math.sin(t * 9 + seed) * flap;
      for (const w of wings) {
        const fold = 1 - Math.max(fly, flap); // folded on perch
        w.sh.rotation.z = w.s * (-0.2 * fly + fl * 0.8) + w.s * fold * -0.1;
        w.sh.rotation.y = w.s * fold * 1.25;
        w.sh.rotation.x = fold * 0.3;
        w.mid.rotation.y = w.s * fold * 0.25;
        w.mid.rotation.z = w.s * fl * 0.5;
        w.tip.rotation.z = w.s * fl * 0.4;
      }
      neck.rotation.x = bow * 0.9 + Math.sin(t * 1.3 + seed) * 0.05;
      neck.rotation.y = st.look ? st.look[0] : noise1(t * 0.6, seed) * 0.5;
      rig.rotation.x = bow * 0.25;
      tail.rotation.x = Math.sin(t * 2 + seed) * 0.08 - fly * 0.2;
      bolts.forEach((b, i) => b.update(t + i * 0.37, glow * (Math.sin(t * 3.1 + i * 2) > 0.55 ? 1 : 0)));
      cloud.emissiveIntensity = 0.6 * glow; cloudL.emissiveIntensity = 0.6 * glow;
      mist.update(t); sparks.update(t); mist.opacity = 0.5 * glow; sparks.opacity = glow;
      halo.material.opacity = 0.35 * glow;
      if (pl) pl.intensity = 2 * glow * (0.85 + 0.6 * Math.max(0, Math.sin(t * 3.1) - 0.55));
    },
  };
}

// ------------------------------------------------------------------ STONE BEAR
export function makeStoneBear({ scale = 1, light = true, seed = 31 } = {}) {
  const group = new THREE.Group();
  const rig = new THREE.Group(); group.add(rig);
  const r = makeRng(hash('bear' + seed));
  const rock = mat('#7d7f85', { roughness: 0.95 });
  const rockD = mat('#5e6066', { roughness: 0.95 });
  const moss = mat('#5f8a3a', { roughness: 1 });
  const rune = new THREE.MeshStandardMaterial({ color: '#40fff0', emissive: '#20e8d8', emissiveIntensity: 2.4 });
  const eyeM = new THREE.MeshBasicMaterial({ color: new THREE.Color(1.6, 7, 6.4) });
  const blk = (w, h, d, x, y, z, m = rock, parent = rig) => { const b = mesh(rbox(w, h, d, 0.05), m); b.position.set(x, y, z); b.rotation.set((r() - 0.5) * 0.08, (r() - 0.5) * 0.1, (r() - 0.5) * 0.08); parent.add(b); return b; };
  // body: big blocks
  blk(1.5, 1.2, 2.1, 0, 1.45, 0);
  blk(1.3, 0.5, 1.0, 0, 2.1, 0.45, rockD); // shoulder hump
  blk(1.2, 0.3, 1.4, 0, 2.15, -0.25, moss);
  blk(0.5, 0.2, 0.5, 0.4, 2.35, 0.4, moss);
  blk(1.25, 0.9, 0.6, 0, 1.3, -1.0, rockD); // rump
  // runes on flanks
  for (const s of [-1, 1]) {
    for (let i = 0; i < 4; i++) {
      const rr = new THREE.Mesh(rbox(0.04, 0.05 + r() * 0.35, 0.05 + r() * 0.3, 0.01), rune);
      rr.position.set(s * 0.77, 1.2 + r() * 0.6, -0.7 + i * 0.45); rig.add(rr);
    }
    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.2, 0.03, 4, 12), rune); ring.position.set(s * 0.77, 1.5, 0.2); ring.rotation.y = Math.PI / 2; rig.add(ring);
  }
  // legs
  const legs = [];
  for (const [x, z] of [[0.5, 0.7], [-0.5, 0.7], [0.5, -0.75], [-0.5, -0.75]]) {
    const hip = new THREE.Group(); hip.position.set(x, 1.15, z); rig.add(hip);
    blk(0.52, 0.7, 0.56, 0, -0.3, 0, rock, hip);
    blk(0.48, 0.45, 0.5, 0, -0.85, 0.02, rockD, hip);
    blk(0.56, 0.16, 0.66, 0, -1.08, 0.08, rock, hip);
    legs.push(hip);
  }
  // head
  const neck = new THREE.Group(); neck.position.set(0, 1.9, 1.05); rig.add(neck);
  blk(1.0, 0.85, 0.8, 0, 0.0, 0.35, rock, neck);
  blk(0.55, 0.42, 0.45, 0, -0.14, 0.88, rockD, neck); // muzzle
  const nose = mesh(rbox(0.22, 0.14, 0.1, 0.03), mat('#2a2a2e')); nose.position.set(0, -0.02, 1.12); neck.add(nose);
  for (const s of [-1, 1]) {
    blk(0.28, 0.26, 0.18, s * 0.38, 0.5, 0.25, rockD, neck); // ears
    const e = new THREE.Mesh(rbox(0.14, 0.08, 0.04, 0.01), eyeM); e.position.set(s * 0.24, 0.12, 0.76); neck.add(e);
    const brow = new THREE.Mesh(rbox(0.05, 0.05, 0.03, 0.01), rune); brow.position.set(s * 0.24, 0.24, 0.76); neck.add(brow);
  }
  const forehead = new THREE.Mesh(new THREE.OctahedronGeometry(0.09), rune); forehead.position.set(0, 0.3, 0.77); neck.add(forehead);
  blk(0.4, 0.12, 0.3, 0.1, 0.45, 0.3, moss, neck);
  const halo = glowSprite(0x40ffe0, 4, 0.25); halo.position.set(0, 1.6, 0); rig.add(halo);
  const motes = makeParticles({ kind: 'rise', count: 50, seed, center: [0, 0.2, 0], box: [2.0, 3.2, 2.6], colors: [0x60fff0, 0xa0fff8], size: 0.06, speed: 0.4, amp: 0.2, intensity: 4 });
  rig.add(motes.points);
  let pl = null;
  if (light) { pl = new THREE.PointLight(0x40ffe0, 3, 7, 1.7); pl.position.set(0, 2.2, 1.6); rig.add(pl); }
  rig.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
  group.scale.setScalar(scale);
  return {
    group, height: 2.6 * scale, anchors: { head: neck },
    update(t, st = {}) {
      const glow = st.glow ?? 1, bow = st.bow ?? 0, hd = Math.max(st.headDown ?? 0, bow), walk = st.walk ?? 0;
      const b = Math.sin(t * 1.4 + seed);
      rig.position.y = b * 0.015 - bow * 0.25;
      rig.rotation.x = bow * 0.12;
      neck.rotation.x = hd * 0.75 + b * 0.02;
      neck.rotation.y = st.look ? st.look[0] : noise1(t * 0.3, seed) * 0.15;
      legs.forEach((l, i) => { l.rotation.x = Math.sin(t * 4 + (i === 0 || i === 3 ? 0 : Math.PI)) * 0.35 * walk + (i < 2 ? bow * 0.35 : 0); });
      const pulse = glow * (0.8 + 0.2 * Math.sin(t * 2.2 + seed));
      rune.emissiveIntensity = 2.4 * pulse;
      eyeM.color.setRGB(1.6 * pulse, 7 * pulse, 6.4 * pulse);
      halo.material.opacity = 0.25 * glow;
      motes.update(t); motes.opacity = glow;
      if (pl) pl.intensity = 3 * pulse;
    },
  };
}

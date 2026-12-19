// s05 — "The duke's daughter drew down a hawk made of storm."
// A: low over-the-shoulder — she lifts her lantern to the sky; storm clouds spiral open over the square, lightning.
// B: low heroic 3/4 on her — lightning flash on her face, the storm hawk dives out of the sky, flares its wings
//    and lands on her raised forearm on "storm"; wings half spread, she smirks.
import * as THREE from 'three';
import { buildSquare } from '../kit/env_square.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { makeLantern, keepUpright, pendulum } from '../kit/props.js';
import { makeStormHawk } from '../kit/beasts.js';
import { ease, lerp, clamp, aimAt, V3, smoothstep, subCut, makeRng, TAU, noise1 } from '../kit/core.js';
import { handheld, makeLightning, makeParticles, glowSprite } from '../kit/fx.js';

const GIRL = { a: 0.28, r: 5.05 };
const CUT = 1.2, T_DIVE = 1.3, T_FLARE = 2.0, T_LAND = 2.34;
const FLASHES = [0.95, 1.55, 2.36];

function stormVortex(center, seed = 5) {
  const g = new THREE.Group(); g.position.copy(center);
  const r = makeRng(seed);
  const puffs = [];
  const mats = [
    new THREE.MeshStandardMaterial({ color: '#2a3350', emissive: '#1a2a5a', emissiveIntensity: 0.7, roughness: 1 }),
    new THREE.MeshStandardMaterial({ color: '#4a5a86', emissive: '#3a5aa0', emissiveIntensity: 0.7, roughness: 1 }),
  ];
  const geo = new THREE.IcosahedronGeometry(1, 1);
  for (let i = 0; i < 120; i++) {
    const arm = i % 3, k = r();
    const rad = 2.2 + k * 15;
    const ang = arm * (TAU / 3) + Math.log(rad) * 2.3 + (r() - 0.5) * 0.5;
    const m = new THREE.Mesh(geo, mats[k < 0.3 ? 1 : (i % 3 === 0 ? 1 : 0)]);
    const s = 0.9 + k * 2.6 + r() * 0.8;
    m.scale.set(s * 1.3, s * 0.55, s);
    puffs.push({ m, rad, ang, y: (r() - 0.5) * 1.2 - k * 1.5, s });
    g.add(m);
  }
  const eye = glowSprite(0x9fc8ff, 12, 0.0); g.add(eye); eye.position.y = 0.5;
  const bolts = [0, 1, 2, 3].map((i) => {
    const a = i * 1.7 + 0.4;
    const b = makeLightning([0, 0, 0], [Math.cos(a) * 6, -9 - i * 2, Math.sin(a) * 6], { seed: seed * 10 + i, segments: 12, jag: 0.22, branches: 4, width: 0.12, intensity: 6 });
    g.add(b.group); return b;
  });
  return {
    group: g,
    update(t, open, flash) {
      for (const p of puffs) {
        const a = p.ang + t * (0.25 + 1.8 / p.rad) * (0.4 + open);
        const rr = p.rad * (0.6 + 0.4 * open);
        p.m.position.set(Math.cos(a) * rr, p.y, Math.sin(a) * rr);
        p.m.rotation.y = -a;
      }
      mats.forEach((m, i) => { m.emissiveIntensity = (0.55 + 0.25 * Math.sin(t * 9 + i)) * (0.5 + open) + flash * 3; });
      eye.material.opacity = 0.55 * open + flash * 0.5;
      bolts.forEach((b, i) => b.update(t * 1.3 + i, flash > 0.15 && (Math.floor(t * 20) + i) % 3 !== 0 ? flash : 0));
    },
  };
}

export default {
  id: 's05',
  build(ctx) {
    const scene = new THREE.Scene();
    const sq = buildSquare(ctx, { scene, shadowCenter: [1, 0, 5], shadowRadius: 12 });
    const dT = sq.daisTop;
    const camera = new THREE.PerspectiveCamera(48, ctx.aspect, 0.1, 2000);
    sq.lights.warmL.visible = false;

    const gx = Math.sin(GIRL.a) * GIRL.r, gz = Math.cos(GIRL.a) * GIRL.r;
    const girl = makeCharacter('dukeDaughter').place(gx, gz, GIRL.a, dT); scene.add(girl.root);
    const lan = makeLantern({ light: true, seed: 6, size: 1.3, power: 3, range: 5, color: 0xffc070 }); girl.hand('R').add(lan.group);
    const perch = new THREE.Object3D(); perch.position.set(0, 0.03, 0); girl.hand('L').add(perch);
    const hawk = makeStormHawk({ scale: 0.92, seed: 21 }); scene.add(hawk.group);
    // storm vortex in the southern sky, over the square
    const vortex = stormVortex(V3(4, 17, 24)); scene.add(vortex.group);
    const flashL = new THREE.PointLight(0xb8d8ff, 0, 30, 1); flashL.position.set(gx + 2, 6, gz + 6); scene.add(flashL);
    const mist = makeParticles({ kind: 'dust', count: 40, seed: 52, center: [gx + 1, 3.2, gz + 1.5], box: [5, 3, 4], colors: [0x8fb0ff, 0xb8d0ff], size: 0.3, amp: 0.4, intensity: 0.5, opacity: 0.2, core: 0.05 });
    scene.add(mist.points);
    const crowd = sq.populateCrowd({ count: 26, rMin: 9, rMax: 15, a0: -1.6, a1: 1.6, seed: 51, childFrac: 0.35, exclude: [{ x: gx + 1, z: gz + 4.5, r: 3 }] });

    const perchW = V3(), tmp = V3();
    // cut-B camera basis (fixed) so the dive enters from the upper right of frame
    const camA = GIRL.a + 0.26; // matches cut B camera
    const camF = V3(-Math.sin(camA), 0, -Math.cos(camA)), camR = V3(-camF.z, 0, camF.x);
    // hawk path: dive from the storm, swoop, flare and land on the perch (pure function of t)
    const path = (t) => {
      const P = perchW;
      const S = P.clone().addScaledVector(camR, 0.5).add(V3(0, 3.2, 0)).addScaledVector(camF, 0.4);
      const C = P.clone().addScaledVector(camR, 1.1).add(V3(0, 0.0, 0)).addScaledVector(camF, -0.7);
      const k = ease.inOutSine(clamp((t - T_DIVE) / (T_LAND - T_DIVE)));
      const u = 1 - k;
      return S.clone().multiplyScalar(u * u).add(C.clone().multiplyScalar(2 * u * k)).add(P.clone().multiplyScalar(k * k));
    };

    return {
      scene, camera,
      post: { exposure: 1.0, bloomStrength: 0.62, vignette: 0.48 },
      update(t, dur, ctx) {
        sq.update(t);
        // flashes
        let flash = 0;
        for (const f of FLASHES) if (t >= f) flash = Math.max(flash, Math.exp(-(t - f) * 7) * (0.7 + 0.3 * Math.sin((t - f) * 60)));
        const open = smoothstep(0.1, 1.2, t);
        vortex.update(t, open, flash);
        flashL.intensity = 40 * flash + 3 * open;
        ctx.post.exposure = 1.0 + flash * 0.25;
        sq.setTreeGlow(1 - flash * 0.3);
        mist.update(t);
        // ---- girl
        const lift = smoothstep(0.05, 0.6, t) * (1 - smoothstep(T_DIVE - 0.15, T_DIVE + 0.35, t));
        let p = Poses.over(Poses.idle(t, { seed: 2 }), Poses.holdLantern(t, { height: 'chest', seed: 2 }));
        p = Poses.over(p, Poses.holdLantern(t, { height: 'high', seed: 2 }), lift);
        const arm = smoothstep(T_DIVE - 0.2, T_DIVE + 0.35, t);
        const impact = t > T_LAND ? Math.exp(-(t - T_LAND) * 6) * Math.sin((t - T_LAND) * 22) : 0;
        p = Poses.over(p, { armL: [1.45 - impact * 0.22, 0.95, 0.15, 0.85 + impact * 0.2] }, arm);
        p.spineX = (p.spineX || 0) - 0.08 * arm; p.headX = lerp(p.headX || 0, -0.18, arm);
        girl.setPose(p);
        girl.root.updateMatrixWorld(true);
        perch.getWorldPosition(perchW);
        // ---- hawk
        const landed = t >= T_LAND;
        if (!landed) {
          const pos = path(t); const nxt = path(t + 0.02);
          hawk.group.position.copy(t < T_DIVE ? path(T_DIVE) : pos);
          const v = nxt.sub(pos);
          const yaw = Math.atan2(v.x, v.z), slope = Math.atan2(-v.y, Math.hypot(v.x, v.z));
          const flare = smoothstep(T_FLARE - 0.1, T_LAND - 0.05, t);
          hawk.group.rotation.set(0, lerp(yaw, girl.root.rotation.y - 0.25, flare), 0);
          hawk.update(t, { fly: 1, dive: (1 - flare) * smoothstep(T_DIVE, T_DIVE + 0.2, t), spread: lerp(0.35, 1, flare), flap: flare * 0.9, flapRate: 3.2,
            pitch: (1 - flare) * clamp(slope, -0.6, 1.0) - flare * 0.7, talons: flare, glow: 1.2, lightning: 1.5, appear: smoothstep(T_DIVE - 0.05, T_DIVE + 0.25, t) });
        } else {
          const tl = t - T_LAND;
          hawk.group.position.copy(perchW).add(V3(0, -impact * 0.04, 0));
          hawk.group.rotation.set(0, girl.root.rotation.y - 0.25 - tl * 0.12, 0);
          const settle = smoothstep(0, 0.7, tl);
          hawk.update(t, { fly: 0, spread: lerp(1, 0.55, settle), flap: Math.exp(-tl * 4) * 0.8, flapRate: 3.0, talons: 0, glow: 1.15, lightning: 1.3,
            look: [lerp(0.3, -0.75, smoothstep(0.25, 0.6, tl)), 0.05], tailFan: 0.6 });
        }
        // girl looks at the sky, then at her hawk
        hawk.anchors.head.getWorldPosition(tmp);
        if (t < T_DIVE) girl.lookAt(V3(gx + 2, 14, gz + 12), 0.8);
        else girl.lookAt(tmp, 0.9);
        const ex = flash > 0.35 ? 'surprised' : t < T_DIVE ? 'determined' : landed ? 'smirk' : 'awe';
        girl.setExpression(ex, t, { look: t < T_DIVE ? [0.3, -1] : [0.6, -0.6] });
        keepUpright(lan.group, pendulum(t, 0.05, 0.8), pendulum(t, 0.05, 0.7, 2));
        lan.setGlow(0.9 + flash * 0.4, t);
        crowd.update(t, { mode: landed ? 'gasp' : 'watch', amount: 1, look: [gx, 6, gz + 4] });
        // ---- camera
        const c = subCut(t, dur, [0, CUT, dur], true);
        const head = girl.headWorld(V3());
        if (c.index === 0) {
          // low over-the-shoulder, looking up past her to the storm
          const k = ease.inOutSine(c.p);
          const back = V3(-Math.sin(GIRL.a), 0, -Math.cos(GIRL.a));
          const side = V3(Math.cos(GIRL.a), 0, -Math.sin(GIRL.a));
          const pos = V3(gx, 0, gz).addScaledVector(back, lerp(2.6, 2.3, k)).addScaledVector(side, -1.1).add(V3(0, lerp(1.0, 0.95, k), 0)).add(handheld(t, 0.02));
          const tgt = head.clone().lerp(V3(gx + 3, 12, gz + 16), 0.45);
          camera.fov = 56;
          aimAt(camera, pos, tgt, { sx: 0.6, sy: 0.42, roll: lerp(0.07, 0.04, k) });
        } else {
          // low heroic 3/4 from the front-left, slow push
          const k = ease.inOutSine(c.p);
          const ang = GIRL.a + lerp(0.3, 0.22, k);
          const R = lerp(3.5, 3.05, k);
          const pos = V3(Math.sin(ang) * (GIRL.r + R), lerp(0.7, 0.8, k), Math.cos(ang) * (GIRL.r + R)).add(handheld(t, 0.025, 4));
          const tgt = head.clone().lerp(perchW, 0.5).add(V3(0, 0.25, 0));
          camera.fov = 50;
          aimAt(camera, pos, tgt, { sx: 0.5, sy: 0.33, roll: -0.03 });
        }
      },
    };
  },
};

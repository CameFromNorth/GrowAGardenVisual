// s05 — "The duke's daughter drew down a hawk made of storm."
// She stands in the open square facing the tree; the cameras look up past her to the SOUTHERN sky, where the storm
// spirals open. A: low front-3/4 hero shot — she lifts her lantern to the sky, wind in her hair and gown, lightning
// lights her face. B: wider low 3/4 — the storm hawk dives in from the top of frame, flares with wings spread wide
// against the sky and lands on her raised forearm on "storm", then mantles; she smirks.
import * as THREE from 'three';
import { buildSquare } from '../kit/env_square.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { makeLantern, keepUpright, pendulum } from '../kit/props.js';
import { makeStormHawk } from '../kit/beasts.js';
import { ease, lerp, clamp, aimAt, V3, smoothstep, subCut, makeRng, TAU, noise1 } from '../kit/core.js';
import { handheld, makeLightning, makeParticles, glowSprite, makeGlowPoints } from '../kit/fx.js';
import { breath } from '../kit/weather.js';

const GIRL = { x: 3.0, z: 13.5, yaw: Math.PI - 0.25 };   // facing north-ish (toward the tree)
const CUT = 1.3, T_DIVE = 1.35, T_FLARE = 1.95, T_LAND = 2.34;
const FLASHES = [0.75, 1.5, 2.36];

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
    const rad = 1.6 + k * 11;
    const ang = arm * (TAU / 3) + Math.log(rad) * 2.3 + (r() - 0.5) * 0.5;
    const m = new THREE.Mesh(geo, mats[k < 0.3 ? 1 : (i % 3 === 0 ? 1 : 0)]);
    const s = 0.9 + k * 2.6 + r() * 0.8;
    m.scale.set(s * 1.3, s * 0.55, s);
    puffs.push({ m, rad, ang, y: (r() - 0.5) * 1.2 - k * 1.5, s });
    g.add(m);
  }
  const eye = glowSprite(0x9fc8ff, 10, 0.0); g.add(eye); eye.position.y = 0.5;
  // glowing spiral arms (lit cloud edges) so the rotation reads
  const arms = new THREE.Group(); g.add(arms);
  const pts = [];
  for (let a = 0; a < 3; a++) for (let i = 0; i < 60; i++) {
    const rr = 1.2 + i * 0.2, th = a * (TAU / 3) + Math.log(rr) * 2.3 + 0.35;
    pts.push([Math.cos(th) * rr, -0.4 - i * 0.01, Math.sin(th) * rr]);
  }
  const glowArms = makeGlowPoints(pts, { colors: [0xa8ccff, 0xd8e8ff], size: 1.1, intensity: 1.2, flicker: 1, seed: 9, core: 0.15, opacity: 0.0 });
  arms.add(glowArms.points);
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
      mats.forEach((m, i) => { m.emissiveIntensity = (0.9 + 0.3 * Math.sin(t * 9 + i)) * (0.5 + open) + flash * 3; });
      eye.material.opacity = 0.8 * open + flash * 0.5;
      arms.rotation.y = -t * (0.35 + 0.5 * open); glowArms.update(t); glowArms.opacity = 0.25 + 0.45 * open + flash * 0.8;
      bolts.forEach((b, i) => b.update(t * 1.3 + i, flash > 0.15 && (Math.floor(t * 20) + i) % 3 !== 0 ? flash : 0));
    },
  };
}

export default {
  id: 's05',
  build(ctx) {
    const scene = new THREE.Scene();
    const sq = buildSquare(ctx, { scene, shadowCenter: [GIRL.x, 0, GIRL.z], shadowRadius: 10 });
    const camera = new THREE.PerspectiveCamera(48, ctx.aspect, 0.1, 2000);
    sq.lights.warmL.visible = false;
    const girl = makeCharacter('dukeDaughter').place(GIRL.x, GIRL.z, GIRL.yaw, 0); scene.add(girl.root);
    const br = breath(ctx, { rate: 0.38, seed: 5 }); scene.add(br.object);
    const lan = makeLantern({ light: true, seed: 6, size: 1.3, power: 3, range: 5, color: 0xffc070 }); girl.hand('R').add(lan.group);
    const perch = new THREE.Object3D(); perch.position.set(0, 0.03, 0); girl.hand('L').add(perch);
    // wind: sway the long back/side hair pieces (shot-local; base rotations captured at build)
    const headTop = girl.headG.children.find((c) => c.isGroup);
    const locks = [];
    headTop?.traverse((o) => { if (o.isMesh && (o.position.z < -0.08 || Math.abs(o.position.x) > 0.3)) locks.push({ o, rx: o.rotation.x, rz: o.rotation.z, ph: locks.length * 0.7 }); });
    const hawk = makeStormHawk({ scale: 1.1, seed: 21 }); scene.add(hawk.group);
    const vortex = stormVortex(V3(GIRL.x + 0.5, 11.5, GIRL.z + 14)); vortex.group.rotation.x = 0.5;
    const hawkFill = new THREE.PointLight(0xc8dcff, 0, 8, 1); scene.add(hawkFill); scene.add(vortex.group);
    const flashL = new THREE.PointLight(0xb8d8ff, 0, 30, 1); flashL.position.set(GIRL.x + 1.5, 7, GIRL.z + 6); scene.add(flashL);
    const mist = makeParticles({ kind: 'dust', count: 40, seed: 52, center: [GIRL.x, 3.0, GIRL.z + 1.5], box: [5, 3, 4], colors: [0x8fb0ff, 0xb8d0ff], size: 0.3, amp: 0.6, intensity: 0.5, opacity: 0.2, core: 0.05 });
    scene.add(mist.points);
    const crowd = sq.populateCrowd({ count: 24, rMin: 8.5, rMax: 15, a0: -1.6, a1: 1.6, seed: 51, childFrac: 0.35, exclude: [{ x: GIRL.x, z: GIRL.z, r: 3.5 }, { x: GIRL.x, z: GIRL.z - 4, r: 4 }] });
    // camera basis: cameras sit NORTH of her (in front of her face), looking up and south at the storm
    const F = V3(Math.sin(GIRL.yaw), 0, Math.cos(GIRL.yaw));        // her facing
    const Rt = V3(-F.z, 0, F.x);                                      // screen-right as seen from her front
    const perchW = V3(), tmp = V3();
    const path = (t) => {                                             // dive from the storm into frame-top, swoop, land
      const P = perchW;
      const S = P.clone().addScaledVector(Rt, -1.4).add(V3(0, 4.2, 0)).addScaledVector(F, -2.5);
      const C = P.clone().addScaledVector(Rt, -1.3).add(V3(0, 0.5, 0)).addScaledVector(F, 0.6);
      const k = ease.inOutSine(clamp((t - T_DIVE) / (T_LAND - T_DIVE)));
      const u = 1 - k;
      return S.clone().multiplyScalar(u * u).add(C.clone().multiplyScalar(2 * u * k)).add(P.clone().multiplyScalar(k * k));
    };

    return {
      scene, camera,
      post: { exposure: 1.0, bloomStrength: 0.62, vignette: 0.45 },
      update(t, dur, ctx) {
        sq.update(t);
        let flash = 0;
        for (const f of FLASHES) if (t >= f) flash = Math.max(flash, Math.exp(-(t - f) * 6) * (0.7 + 0.3 * Math.sin((t - f) * 60)));
        const open = smoothstep(0.0, 1.0, t);
        vortex.update(t, open, flash);
        flashL.intensity = 22 * flash + 3 * open;
        ctx.post.exposure = 1.0 + flash * 0.12;
        sq.setTreeGlow(1 - flash * 0.3);
        mist.update(t);
        const wind = 0.6 + 0.4 * open;
        locks.forEach((l) => { l.o.rotation.x = l.rx - 0.12 * wind - Math.sin(t * 7 + l.ph) * 0.07 * wind; l.o.rotation.z = l.rz + Math.sin(t * 5.3 + l.ph) * 0.06 * wind; });
        // ---- girl: lantern raised to the sky, then the falconer's forearm
        const lift = smoothstep(0.05, 0.55, t) * (1 - smoothstep(T_DIVE - 0.1, T_DIVE + 0.35, t));
        let p = Poses.over(Poses.idle(t, { seed: 2 }), Poses.holdLantern(t, { height: 'chest', seed: 2 }));
        p = Poses.over(p, Poses.holdLantern(t, { height: 'high', seed: 2 }), lift);
        const arm = smoothstep(T_DIVE - 0.2, T_DIVE + 0.3, t);
        const impact = t > T_LAND ? Math.exp(-(t - T_LAND) * 6) * Math.sin((t - T_LAND) * 22) : 0;
        p = Poses.over(p, { armL: [1.75 - impact * 0.22, 0.75, 0.0, 0.55 + impact * 0.2] }, arm);
        p.spineX = (p.spineX || 0) - 0.1 * Math.max(lift, arm); p.headX = lerp(p.headX || 0, -0.25, Math.max(lift, arm * 0.6));
        p.skirt = Math.sin(t * 6.5) * 0.06 * wind + 0.05 * wind;
        girl.setPose(p);
        girl.root.updateMatrixWorld(true);
        perch.getWorldPosition(perchW);
        // ---- hawk
        const landed = t >= T_LAND;
        const faceCam = GIRL.yaw - Math.PI + 0.55;   // 3/4 toward the lens
        if (!landed) {
          const pos = path(t), nxt = path(t + 0.02);
          hawk.group.position.copy(t < T_DIVE ? path(T_DIVE) : pos);
          const v = nxt.sub(pos);
          const yaw = Math.atan2(v.x, v.z), slope = Math.atan2(-v.y, Math.hypot(v.x, v.z));
          const flare = smoothstep(T_FLARE - 0.1, T_LAND - 0.05, t);
          hawk.group.rotation.set(0, lerp(yaw, faceCam, flare), 0);
          hawk.update(t, { fly: 1, dive: (1 - flare) * 0.8, spread: lerp(0.45, 1, flare), flap: flare * 0.7, flapRate: 2.6,
            pitch: (1 - flare) * clamp(slope, -0.6, 1.0) - flare * 0.55, talons: flare, glow: 1.0, lightning: 1.6, appear: smoothstep(T_DIVE - 0.05, T_DIVE + 0.2, t) });
        } else {
          const tl = t - T_LAND;
          hawk.group.position.copy(perchW).add(V3(0, -impact * 0.04, 0));
          hawk.group.rotation.set(0, faceCam - tl * 0.1, 0);
          const settle = smoothstep(0.25, 0.85, tl);
          hawk.update(t, { fly: 0, spread: lerp(1, 0.5, settle), flap: Math.exp(-tl * 3) * 0.6, flapRate: 2.6, talons: 0, glow: 1.0, lightning: lerp(1.6, 1.1, settle),
            look: [lerp(0.2, -0.6, smoothstep(0.4, 0.8, tl)), 0.05], tailFan: 0.7 });
        }
        hawk.anchors.head.getWorldPosition(tmp);
        hawkFill.position.copy(hawk.group.position).addScaledVector(F, 2.2).add(V3(0, 0.6, 0));
        hawkFill.intensity = t > T_DIVE ? 2.2 : 0;
        if (t < T_DIVE + 0.2) girl.lookAt(V3(GIRL.x, 0, GIRL.z).addScaledVector(F, 2.5).add(V3(0, 14, 0)), 0.9);
        else girl.lookAt(landed ? tmp : V3(GIRL.x, 0, GIRL.z).addScaledVector(F, 2.5).add(V3(0, 14, 0)), landed ? 0.5 : 0.8);
        const ex = flash > 0.45 ? 'awe' : t < T_DIVE ? 'determined' : landed ? 'smirk' : 'awe';
        girl.setExpression(ex, t, { look: t < T_DIVE ? [0, -1] : [0.5, -0.8] });
        br.update(t, girl);
        keepUpright(lan.group, pendulum(t, 0.07, 0.9), pendulum(t, 0.06, 0.8, 2));
        lan.setGlow(0.9 + flash * 0.4, t);
        crowd.update(t, { mode: landed ? 'gasp' : 'watch', amount: 1, look: [GIRL.x, 6, GIRL.z + 4] });
        // ---- camera (in front of her = north of her, low, looking up south into the storm)
        const c = subCut(t, dur, [0, CUT, dur], true);
        const head = girl.headWorld(V3());
        const G = V3(GIRL.x, 0, GIRL.z);
        if (c.index === 0) {
          const k = ease.inOutSine(c.p);
          const pos = G.clone().addScaledVector(F, lerp(3.2, 2.85, k)).addScaledVector(Rt, lerp(1.0, 0.85, k)).add(V3(0, lerp(0.3, 0.35, k), 0)).add(handheld(t, 0.02));
          camera.fov = 56;
          aimAt(camera, pos, head, { sx: 0.55, sy: 0.46, roll: lerp(-0.05, -0.03, k) });
        } else {
          const k = ease.inOutSine(c.p);
          const pos = G.clone().addScaledVector(F, lerp(4.7, 4.3, k)).addScaledVector(Rt, lerp(1.6, 1.4, k)).add(V3(0, lerp(0.6, 0.65, k), 0)).add(handheld(t, 0.025, 4));
          camera.fov = 54;
          const tgt = head.clone().lerp(perchW, 0.6).add(V3(0, 0.6, 0));
          aimAt(camera, pos, tgt, { sx: 0.5, sy: 0.42, roll: -0.03 });
        }
      },
    };
  },
};

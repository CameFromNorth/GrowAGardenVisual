// s04 — "The baker's son called, and a fox of living fire answered."
// A: medium on the baker's son lifting his lantern; it flares and a comet of flame swirls out of it.
// B: wider 3/4 — the flame lands as the fire fox ("fox"), which trots a circle around him; he beams, crowd cheers.
import * as THREE from 'three';
import { buildSquare } from '../kit/env_square.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { makeLantern, keepUpright, pendulum } from '../kit/props.js';
import { makeFireFox } from '../kit/beasts.js';
import { ease, lerp, invLerp, clamp, aimAt, V3, smoothstep, subCut, TAU } from '../kit/core.js';
import { handheld, makeRing, makeParticles } from '../kit/fx.js';

const KID = { x: 0.0, z: 4.95 };
const LAND = { x: -0.85, z: 5.9 };
const T_FLARE = 0.95, T_LAND = 2.07, T_RUN = 2.3, CUT = 1.62;
const R_CIRC = 1.0, W_CIRC = 3.3; // m, rad/s

export default {
  id: 's04',
  build(ctx) {
    const scene = new THREE.Scene();
    const sq = buildSquare(ctx, { scene, shadowCenter: [0, 0, 6], shadowRadius: 12, fireflies: false });
    // own firefly fields kept behind the boy so none drifts across faces near the lens
    const flies = [
      makeParticles({ kind: 'firefly', count: 200, seed: 15, center: [0, 6, -7], box: [36, 12, 22], colors: [0xfff0a0, 0xc8ff9a, 0xffd070], size: 0.16, amp: 1.2, intensity: 4 }),
      makeParticles({ kind: 'firefly', count: 120, seed: 16, center: [0, 13, 0], box: [26, 10, 26], colors: [0x9ffff0, 0xfff0a0], size: 0.2, amp: 1.6, intensity: 4 }),
      makeParticles({ kind: 'rise', count: 80, seed: 17, center: [0, 0.6, -2], box: [14, 14, 8], colors: [0x9ffff0, 0xffe6a0], size: 0.09, speed: 0.6, amp: 0.4, intensity: 3 }),
    ];
    flies.forEach((f) => scene.add(f.points));
    const dT = sq.daisTop;
    const camera = new THREE.PerspectiveCamera(46, ctx.aspect, 0.1, 2000);
    sq.lights.warmR.visible = false;

    const kid = makeCharacter('bakerSon').place(KID.x, KID.z, 0.12, dT); scene.add(kid.root);
    const lan = makeLantern({ light: true, seed: 5, size: 1.3, power: 3, range: 5 }); kid.hand('R').add(lan.group);
    // neighbours on the dais (other chosen children, lanterns lit), out of focus at the edges
    const others = [['dukeDaughter', -2.1, 4.5, -0.35], ['smallBoy', 2.9, 4.1, 0.55], ['richKid2', -3.9, 3.4, -0.75]].map(([n, x, z, yaw], i) => {
      const c = makeCharacter(n).place(x, z, yaw, dT); scene.add(c.root);
      const l = makeLantern({ light: false, seed: 10 + i, size: 1.3 }); c.hand('R').add(l.group);
      return { c, l, i };
    });
    const fox = makeFireFox({ scale: 0.85, seed: 11 }); scene.add(fox.group);
    const ring = makeRing(0xff9a40, { radius: 1.6, intensity: 2.2 }); ring.mesh.position.set(LAND.x, dT + 0.03, LAND.z); scene.add(ring.mesh);
    const burst = makeParticles({ kind: 'ember', count: 70, seed: 44, center: [LAND.x, dT, LAND.z], box: [1.4, 1.6, 1.4], colors: [0xffc060, 0xff7a20, 0xffe6a0], size: 0.06, speed: 1.4, amp: 0.8, intensity: 4 });
    scene.add(burst.points);
    const crowd = sq.populateCrowd({ count: 34, rMin: 8.6, rMax: 15, a0: -1.75, a1: 1.55, seed: 41, childFrac: 0.35, exclude: [{ x: -2.5, z: 11, r: 3.2 }, { x: -5.5, z: 8, r: 2.5 }] });

    // fox position along the comet arc from the lantern to the landing spot, then circling the boy
    const lanternAt = V3();
    const foxState = (t) => {
      const appear = clamp((t - T_FLARE) / (T_LAND - T_FLARE) * 0.95 + 0.05 * smoothstep(T_LAND, T_LAND + 0.3, t));
      if (t < T_RUN) {
        const k = ease.inOutSine(clamp((t - T_FLARE) / (T_LAND - T_FLARE)));
        const from = lanternAt, to = V3(LAND.x, dT, LAND.z);
        const p = from.clone().lerp(to, k); p.y += Math.sin(k * Math.PI) * 0.9 - (1 - k) * 0.4;
        const land = Math.exp(-Math.max(0, t - T_LAND) * 10) * (t > T_LAND ? 1 : 0);
        return { pos: p, yaw: Math.atan2(KID.x - LAND.x, KID.z - LAND.z) + 1.2 * (1 - k), appear, walk: 0, phase: 0, land, look: [-0.5, -0.1] };
      }
      const a0 = Math.atan2(LAND.x - KID.x, LAND.z - KID.z);
      const tt = t - T_RUN, RUN = 1.45, SWEEP = -(TAU - 1.05);
      const k = clamp(tt / RUN);
      const a = a0 + SWEEP * ease.inOutSine(k);
      const rad = lerp(Math.hypot(LAND.x - KID.x, LAND.z - KID.z), R_CIRC, smoothstep(0, 0.4, tt));
      const pos = V3(KID.x + Math.sin(a) * rad, dT, KID.z + Math.cos(a) * rad);
      const sit = smoothstep(RUN - 0.05, RUN + 0.3, tt);
      const yawRun = a - Math.PI / 2, yawSit = Math.atan2(KID.x - pos.x, KID.z - pos.z);
      const dist = Math.abs(SWEEP) * rad * (1 - Math.cos(Math.PI * k)) / 2;
      return { pos, yaw: lerp(yawRun, yawSit + 0.5, sit), appear: 1, walk: smoothstep(0, 0.25, tt) * (1 - smoothstep(RUN - 0.25, RUN, tt)), phase: dist / 0.95, land: 0, sit, look: sit > 0.5 ? [-0.4, -0.45] : [0.2, -0.05] };
    };

    return {
      scene, camera,
      post: { exposure: 1.02, bloomStrength: 0.62, vignette: 0.45 },
      update(t, dur, ctx) {
        sq.update(t); flies.forEach((f) => f.update(t));
        // ---- kid
        const lift = smoothstep(0.15, 0.85, t) * (1 - smoothstep(T_LAND + 0.1, T_LAND + 0.7, t));
        let p = Poses.over(Poses.idle(t, { seed: 1 }), Poses.holdLantern(t, { height: 'chest', seed: 1 }));
        p = Poses.over(p, Poses.holdLantern(t, { height: 'high', seed: 1 }), lift * 0.8);
        const joy = smoothstep(T_LAND + 0.1, T_LAND + 0.5, t);
        if (joy > 0) { p = Poses.add(p, { bodyY: Math.abs(Math.sin(t * 9)) * 0.035 * joy, spineX: -0.08 * joy }); p = Poses.over(p, { armL: [0.9 + Math.sin(t * 9) * 0.3, 0.5, 0, 1.2] }, joy); }
        kid.setPose(p);
        kid.root.updateMatrixWorld(true);
        lan.group.getWorldPosition(lanternAt); lanternAt.y -= 0.4;
        const F = foxState(t);
        fox.group.position.copy(F.pos); fox.group.rotation.y = F.yaw;
        fox.group.scale.set(0.85 * (1 + F.land * 0.18), 0.85 * (1 - F.land * 0.22), 0.85 * (1 + F.land * 0.18));
        fox.update(t, { appear: F.appear, walk: F.walk, phase: F.phase, sit: F.sit || 0, wag: 0.4 + joy * 0.6, look: F.look });
        const foxHead = fox.anchors.head.getWorldPosition(V3());
        if (t < T_FLARE) kid.lookAt(lanternAt.clone().add(V3(0, 0.2, 0)), 0.5 * lift);
        else kid.lookAt(foxHead, 0.85);
        const ex = t < 0.5 ? 'determined' : t < T_LAND ? 'awe' : (t < 3.0 ? 'laugh' : 'happy');
        kid.setExpression(ex, t, { look: t < T_LAND ? [0, -0.6] : [0, 0.4] });
        keepUpright(lan.group, pendulum(t, 0.05, 0.8), pendulum(t, 0.04, 0.7, 2));
        const flare = t > T_FLARE ? Math.exp(-(t - T_FLARE) * 3) * 2.2 : 0;
        lan.setGlow(0.9 + flare, t);
        // ---- others
        others.forEach(({ c, l, i }) => {
          let q = Poses.over(Poses.idle(t, { seed: 5 + i }), Poses.holdLantern(t, { height: 'chest', seed: i }));
          if (t > T_LAND + 0.3 && i !== 2) q = Poses.over(q, Poses.cheer(t, { seed: i, amp: 0.6 }), smoothstep(T_LAND + 0.3, T_LAND + 0.8, t) * 0.6);
          c.setPose(q);
          c.lookAt(t < T_FLARE ? kid.headWorld(V3()) : foxHead, 0.7);
          c.setExpression(t > T_LAND ? 'surprised' : 'neutral', t + i);
          keepUpright(l.group); l.setGlow(0.85, t + i);
        });
        ring.update(clamp((t - T_LAND) / 0.7));
        burst.update(t - T_LAND); burst.opacity = smoothstep(T_LAND - 0.05, T_LAND, t) * (1 - smoothstep(T_LAND + 0.6, T_LAND + 1.4, t));
        const cheer = smoothstep(T_LAND + 0.15, T_LAND + 0.6, t);
        crowd.update(t, { mode: cheer > 0.01 ? 'cheer' : 'watch', amount: Math.max(0.3, cheer), look: [KID.x, 1.8, KID.z + 1] });
        // ---- camera
        const c = subCut(t, dur, [0, CUT, dur], true);
        const head = kid.headWorld(V3());
        if (c.index === 0) {
          const k = ease.inOutSine(c.p);
          const pos = V3(lerp(-0.2, -0.45, k), lerp(1.5, 1.65, k), lerp(9.6, 8.7, k)).add(handheld(t, 0.025));
          aimAt(camera, pos, head, { sx: 0.6, sy: lerp(0.42, 0.4, k) });
        } else {
          const k = ease.inOutSine(c.p);
          const ang = lerp(0.38, 0.2, k);
          const R = lerp(4.5, 4.0, k);
          const pos = V3(KID.x + Math.sin(ang) * R, lerp(1.75, 1.6, k), KID.z + Math.cos(ang) * R).add(handheld(t, 0.03, 3));
          aimAt(camera, pos, V3(KID.x, dT + 0.7, KID.z), { sx: 0.5, sy: 0.56 });
        }
        // tint the boy with fox light when it lands (warm flare)
        ctx.post.bloomStrength = 0.62 + flare * 0.12;
      },
    };
  },
};

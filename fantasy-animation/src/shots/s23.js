// s23 — "Far above, every spirit beast in Eldermoor bowed its head."
// A: wide — the square trembles (shake, lanterns swinging), the beasts startle, owners look around.
// B: closer on the duke's daughter, her hawk and the stone bear — all heads snap round to the WEST.
// C: wide payoff — fox, hawk and bear bow low toward the west on "bowed"; their owners stare, frightened.
import * as THREE from 'three';
import { buildSquare } from '../kit/env_square.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { makeLantern, keepUpright, pendulum } from '../kit/props.js';
import { makeFireFox, makeStormHawk, makeStoneBear } from '../kit/beasts.js';
import { ease, lerp, clamp, aimAt, V3, smoothstep, subCut, noise1 } from '../kit/core.js';
import { handheld, shake, makeParticles } from '../kit/fx.js';

const WEST = -Math.PI / 2;
const T_TURN = 1.9, T_BOW = 3.15, CUTS = [0, 1.55, 3.0, 99];
// Layout is authored in the payoff camera's frame (from the WSW): [depth along view, lateral (+ = screen right)].
// They all turn to face WEST and bow — i.e. almost straight toward the payoff lens.
const CAM_C = { x: -7.2, z: 15.6 }, FWD = { x: 0.97, z: -0.24 };
const at = (d, u) => { const l = Math.hypot(FWD.x, FWD.z), fx = FWD.x / l, fz = FWD.z / l; return [CAM_C.x + fx * d - fz * u, CAM_C.z + fz * d + fx * u]; };
const POS = { fox: at(6.2, -0.1), baker: at(6.9, -1.35), duke: at(9.2, 0.95), boy: at(11.6, 1.9), bear: at(14.4, -0.45) };

export default {
  id: 's23',
  build(ctx) {
    const scene = new THREE.Scene();
    const sq = buildSquare(ctx, { scene, shadowCenter: [1, 0, 13], shadowRadius: 11 });
    const camera = new THREE.PerspectiveCamera(48, ctx.aspect, 0.1, 2000);
    sq.lights.warmR.visible = false;

    const baker = makeCharacter('bakerSon').place(...POS.baker, -1.25); scene.add(baker.root);
    const duke = makeCharacter('dukeDaughter').place(...POS.duke, -1.45); scene.add(duke.root);
    const boy = makeCharacter('smallBoy').place(...POS.boy, -1.3); scene.add(boy.root);
    const lans = [[baker, 'R'], [duke, 'R'], [boy, 'R']].map(([c, h], i) => { const l = makeLantern({ light: false, seed: 30 + i, size: i === 2 ? 1.5 : 1.3 }); c.hand(h).add(l.group); return l; });
    const fox = makeFireFox({ scale: 0.85, seed: 12 }); fox.group.position.set(POS.fox[0], 0, POS.fox[1]); scene.add(fox.group);
    const hawk = makeStormHawk({ scale: 0.85, seed: 22 }); scene.add(hawk.group);
    const perch = new THREE.Object3D(); perch.position.set(0, 0.03, 0); duke.hand('L').add(perch);
    const bear = makeStoneBear({ scale: 0.92, seed: 33 }); bear.group.position.set(POS.bear[0], 0, POS.bear[1]); scene.add(bear.group);
    const dust = makeParticles({ kind: 'dust', count: 120, seed: 71, center: [1, 0.4, 13], box: [12, 0.8, 8], colors: [0x9a9488, 0x7a7670], size: 0.3, amp: 0.3, intensity: 0.45, opacity: 0, core: 0.05 });
    scene.add(dust.points);
    const crowd = sq.populateCrowd({ count: 28, rMin: 9, rMax: 17, a0: -1.5, a1: 1.4, seed: 23, childFrac: 0.3, exclude: [{ x: 1.5, z: 13.5, r: 7.5 }, { x: -7, z: 16, r: 4.5 }] });

    // beast yaw: from their own idle facing to WEST (eased), with a startle twitch
    const turnK = (t, d = 0) => ease.inOutCubic(clamp((t - T_TURN - d) / 0.55));
    const pw = V3(), tmp = V3();

    return {
      scene, camera,
      post: { exposure: 1.0, bloomStrength: 0.6, vignette: 0.5 },
      update(t, dur, ctx) {
        sq.update(t);
        // ground tremor: rumble from the start, peaks as they turn, deep thud on the bow
        const rumble = smoothstep(0.0, 0.5, t) * (0.6 + 0.4 * Math.abs(noise1(t * 3, 5)));
        const thud = t > T_BOW ? Math.exp(-(t - T_BOW) * 3) : 0;
        const quake = rumble * (1 - 0.5 * smoothstep(T_BOW + 0.4, dur, t)) + thud;
        sq.setLanternSwing(2 + quake * 4);
        dust.update(t); dust.opacity = 0.35 * quake;
        const bowK = ease.inOutCubic(clamp((t - T_BOW) / 0.55));
        const startle = smoothstep(0.2, 0.8, t) * (1 - turnK(t));
        // ---- fox
        const fy = lerp(0.5 + noise1(t * 2, 3) * 0.25 * startle, WEST, turnK(t, 0.05));
        fox.group.rotation.y = fy;
        const surge = 1 + 0.5 * Math.exp(-Math.max(0, t - T_BOW - 0.3) * 2.5) * smoothstep(T_BOW, T_BOW + 0.3, t);
        fox.update(t, { glow: surge, walk: 0, bow: bowK, ears: startle * 0.8, wag: 0.05, look: [noise1(t * 4, 9) * 0.5 * startle, 0.05 + bowK * 0.2], sit: 0 });
        // ---- duke + hawk
        let dp = Poses.over(Poses.idle(t, { seed: 2 }), { armL: [1.35, 0.85, 0.1, 0.95] });
        dp = Poses.over(dp, Poses.holdLantern(t, { hand: 'R', height: 'low', seed: 2 }));
        dp = Poses.add(dp, Poses.tremble(t, { amp: 0.4 * quake }));
        duke.setPose(dp); duke.root.updateMatrixWorld(true);
        perch.getWorldPosition(pw);
        hawk.group.position.copy(pw);
        hawk.group.rotation.y = lerp(0.5, WEST, turnK(t, 0.1));
        hawk.update(t, { glow: surge, spread: lerp(0.12 + startle * 0.2, 0.45, bowK), flap: startle * 0.25 * (1 - bowK), flapRate: 4, bow: bowK, look: [noise1(t * 3, 4) * 0.8 * startle, 0], tailFan: 0.4 + bowK * 0.4, lightning: 1 + startle });
        // ---- bear
        bear.group.rotation.y = lerp(-0.55, WEST, turnK(t, 0.0));
        bear.update(t, { glow: surge, bow: bowK, headDown: startle * 0.15, look: [noise1(t * 1.5, 6) * 0.3 * startle, -0.1 * startle - 0.4 * bowK] });
        // ---- owners: scared, then staring at their bowing beasts
        const stare = smoothstep(T_TURN, T_TURN + 0.6, t);
        const people = [[baker, fox.anchors.head, 1], [duke, hawk.anchors.head, 2], [boy, bear.anchors.head, 4]];
        people.forEach(([c, target, sd], i) => {
          if (c !== duke) {
            let p = Poses.over(Poses.idle(t, { seed: sd }), Poses.holdLantern(t, { height: 'low', seed: sd }));
            p = Poses.over(p, Poses.clutch(t, { amount: 0.6 }), smoothstep(0.3, 0.9, t) * (i === 2 ? 1 : 0.5));
            p = Poses.add(p, Poses.tremble(t, { amp: 0.5 * quake }));
            if (bowK > 0) p = Poses.add(p, { spineX: -0.1 * bowK, bodyZ: -0.05 * bowK });
            c.setPose(p);
          }
          target.getWorldPosition(tmp);
          if (t < T_TURN) c.lookAt(V3(c.root.position.x + noise1(t * 1.5, sd) * 4, 1.5, c.root.position.z + 3), 0.6);
          else c.lookAt(tmp, 0.85);
          const ex = t < 0.35 ? 'surprised' : t < T_TURN ? 'scared' : bowK > 0.3 ? (i === 1 ? 'surprised' : 'scared') : 'surprised';
          c.setExpression(ex, t + sd, { look: [0, 0] });
        });
        lans.forEach((l, i) => { keepUpright(l.group, pendulum(t, 0.06 + quake * 0.14, 1.3, i), pendulum(t, 0.05 + quake * 0.12, 1.1, i + 3)); l.setGlow(0.9, t + i); });
        crowd.update(t, { mode: 'gasp', amount: smoothstep(0.2, 0.8, t), look: [1, 1.5, 13] });
        // ---- camera
        const c = subCut(t, dur, CUTS.map((x) => Math.min(x, dur)), true);
        const sh = shake(t, 0.05 * quake, 11, 7);
        const S = V3(sh.x, sh.y, sh.z);
        if (c.index === 0) {
          const k = ease.inOutSine(c.p);
          // wide from the south-west: the line recedes diagonally, the tree towering behind
          const pos = V3(lerp(-6.8, -6.4, k), lerp(4.6, 4.3, k), lerp(19.6, 19.0, k)).add(handheld(t, 0.03)).add(S);
          camera.fov = 50;
          const mid = at(9.5, 0); aimAt(camera, pos, V3(mid[0], 1.1, mid[1]), { sx: 0.5, sy: 0.5, roll: sh.roll });
        } else if (c.index === 1) {
          const k = ease.inOutSine(c.p);
          // punch-in from the west on the fox and the baker's son: the fox's head snaps round toward the lens
          const cp = at(lerp(3.1, 3.4, k), lerp(0.05, -0.05, k));
          const pos = V3(cp[0], lerp(1.2, 1.25, k), cp[1]).add(handheld(t, 0.025, 3)).add(S);
          const tgt = fox.anchors.head.getWorldPosition(V3()).lerp(baker.headWorld(V3()), 0.45);
          camera.fov = 48;
          aimAt(camera, pos, tgt, { sx: 0.5, sy: 0.45, roll: sh.roll });
        } else {
          const k = ease.inOutSine(c.p);
          // from the WEST, low: all three bow straight toward the lens
          const back = lerp(0.9, 0, k);
          const pos = V3(CAM_C.x - back * 0.97, lerp(2.3, 2.1, k), CAM_C.z + back * 0.24).add(handheld(t, 0.025, 5)).add(S);
          camera.fov = 46;
          const look = at(10, 0);
          aimAt(camera, pos, V3(look[0], 1.05, look[1]), { sx: 0.5, sy: 0.5, roll: sh.roll });
        }
      },
    };
  },
};

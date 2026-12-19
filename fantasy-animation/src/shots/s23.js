// s23 — "Far above, every spirit beast in Eldermoor bowed its head."
// A: wide, elevated — the square trembles (shake, lanterns swinging); the beasts startle, owners stagger.
// B: quick low punch-in — the fox's and the hawk's heads snap round toward the lens.
// C: clean low frontal tableau, slow push-in, the Great Tree glowing above: fox left, hawk right (on the ground),
//    the stone bear towering centre-back, owners behind/between. On "bowed" all three bow in unison and HOLD;
//    the owners look at their beasts, then at each other, frightened.
import * as THREE from 'three';
import { buildSquare } from '../kit/env_square.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { makeLantern, keepUpright, pendulum } from '../kit/props.js';
import { makeFireFox, makeStormHawk, makeStoneBear } from '../kit/beasts.js';
import { ease, lerp, clamp, aimAt, V3, smoothstep, subCut, noise1 } from '../kit/core.js';
import { handheld, shake, makeParticles } from '../kit/fx.js';
import { breath } from '../kit/weather.js';

const T_SNAP = 1.85, T_BOW = 3.0, CUTS = [0, 1.7, 2.65, 99];
const POS = {
  fox: [-0.68, 14.1], hawk: [0.72, 14.0], bear: [0.0, 10.3],
  baker: [-1.4, 12.4], boy: [0.75, 11.4], duke: [1.55, 12.3],
};
const FACE = 0; // everything ends facing +Z (the payoff lens)

export default {
  id: 's23',
  build(ctx) {
    const scene = new THREE.Scene();
    const sq = buildSquare(ctx, { scene, shadowCenter: [0, 0, 12], shadowRadius: 9 });
    const camera = new THREE.PerspectiveCamera(48, ctx.aspect, 0.1, 2000);
    sq.lights.warmR.visible = false;

    const baker = makeCharacter('bakerSon').place(...POS.baker, 0.35); scene.add(baker.root);
    const boy = makeCharacter('smallBoy').place(...POS.boy, 0.1); scene.add(boy.root);
    const duke = makeCharacter('dukeDaughter').place(...POS.duke, -0.35); scene.add(duke.root);
    const lans = [baker, boy, duke].map((c, i) => { const l = makeLantern({ light: false, seed: 30 + i, size: i === 1 ? 1.5 : 1.3 }); c.hand('R').add(l.group); return l; });
    const fox = makeFireFox({ scale: 0.95, seed: 12 }); fox.group.position.set(POS.fox[0], 0, POS.fox[1]); scene.add(fox.group);
    const hawk = makeStormHawk({ scale: 1.2, seed: 22 }); hawk.group.position.set(POS.hawk[0], 0, POS.hawk[1]); scene.add(hawk.group);
    const bear = makeStoneBear({ scale: 1.0, seed: 33 }); bear.group.position.set(POS.bear[0], 0, POS.bear[1]); scene.add(bear.group);
    const dust = makeParticles({ kind: 'dust', count: 120, seed: 71, center: [0, 0.4, 12.5], box: [9, 0.8, 7], colors: [0x9a9488, 0x7a7670], size: 0.3, amp: 0.3, intensity: 0.45, opacity: 0, core: 0.05 });
    scene.add(dust.points);
    const crowd = sq.populateCrowd({ count: 26, rMin: 9, rMax: 17, a0: -1.7, a1: 1.7, seed: 23, childFrac: 0.3, exclude: [{ x: 0, z: 12.5, r: 5 }, { x: 0, z: 19, r: 5 }] });
    const snapK = (t, d = 0) => ease.outBack(clamp((t - T_SNAP - d) / 0.28), 1.4);
    const tmp = V3();
    const brs = [0, 1, 2].map((i) => { const b = breath(ctx, { rate: 0.5, seed: 20 + i, size: i === 1 ? 0.07 : 0.09 }); scene.add(b.object); return b; });

    return {
      scene, camera,
      post: { exposure: 1.02, bloomStrength: 0.6, vignette: 0.48 },
      update(t, dur, ctx) {
        sq.update(t);
        const rumble = smoothstep(0.0, 0.4, t) * (0.6 + 0.4 * Math.abs(noise1(t * 3, 5)));
        const thud = t > T_BOW ? Math.exp(-(t - T_BOW) * 3) : 0;
        const quake = rumble * (1 - 0.65 * smoothstep(T_BOW + 0.3, T_BOW + 1.0, t)) + thud;
        sq.setLanternSwing(2 + quake * 4);
        dust.update(t); dust.opacity = 0.35 * quake;
        const bowK = ease.inOutCubic(clamp((t - T_BOW) / 0.4));
        const startle = smoothstep(0.15, 0.6, t) * (1 - snapK(t));
        const surge = 1 + 0.5 * Math.exp(-Math.max(0, t - T_BOW - 0.3) * 2.5) * smoothstep(T_BOW, T_BOW + 0.3, t);
        // ---- beasts: restless/turned away, then snap to face the lens, then bow in unison and hold
        fox.group.rotation.y = lerp(0.95 + noise1(t * 2, 3) * 0.3 * startle, FACE + 0.12, snapK(t, 0));
        fox.update(t, { glow: surge, bow: bowK, ears: startle * 0.8 + bowK * 0.2, wag: 0.05, look: [noise1(t * 4, 9) * 0.5 * startle, 0.05 + bowK * 0.15] });
        hawk.group.rotation.y = lerp(-1.1, FACE - 0.1, snapK(t, 0.06));
        hawk.update(t, { glow: surge, spread: lerp(0.15 + startle * 0.45, 0.85, bowK), flap: startle * 0.3 * (1 - bowK), flapRate: 4, bow: bowK, look: [noise1(t * 3, 4) * 0.8 * startle, 0], tailFan: 0.4 + bowK * 0.5, lightning: 1 + startle + bowK * 0.5 });
        bear.group.rotation.y = lerp(-0.7, FACE, ease.inOutCubic(clamp((t - T_SNAP + 0.15) / 0.6)));
        bear.update(t, { glow: surge, bow: bowK, headDown: startle * 0.15, look: [noise1(t * 1.5, 6) * 0.3 * startle, -0.6 * bowK] });
        // ---- owners: stagger in the tremor; stare at their beast as it bows; then glance at each other
        const glance = smoothstep(T_BOW + 0.75, T_BOW + 1.0, t);
        const people = [[baker, fox, 1, boy], [boy, bear, 4, baker], [duke, hawk, 2, boy]];
        people.forEach(([c, beast, sd, other], i) => {
          let p = Poses.over(Poses.idle(t, { seed: sd }), Poses.holdLantern(t, { height: 'low', seed: sd }));
          p = Poses.over(p, Poses.clutch(t, { amount: 0.6 }), smoothstep(0.3, 0.9, t) * (i === 1 ? 1 : 0.4));
          p = Poses.add(p, Poses.tremble(t, { amp: 0.5 * quake }));
          if (bowK > 0) p = Poses.add(p, { spineX: -0.08 * bowK, bodyZ: -0.04 * bowK });
          c.setPose(p);
          beast.anchors.head.getWorldPosition(tmp);
          if (t < T_SNAP) c.lookAt(V3(c.root.position.x + noise1(t * 1.5, sd) * 4, 1.5, c.root.position.z + 3), 0.6);
          else if (glance < 0.5) c.lookAt(tmp, 0.9);
          else c.lookAt(other.headWorld(V3()), 0.85);
          const ex = t < 0.3 ? 'surprised' : t < T_SNAP ? 'scared' : bowK > 0.2 ? (glance > 0.5 ? 'scared' : 'surprised') : 'scared';
          c.setExpression(ex, t + sd, { look: [0, 0] });
          brs[i].update(t, c);
        });
        lans.forEach((l, i) => { keepUpright(l.group, pendulum(t, 0.06 + quake * 0.14, 1.3, i), pendulum(t, 0.05 + quake * 0.12, 1.1, i + 3)); l.setGlow(0.9, t + i); });
        crowd.update(t, { mode: 'gasp', amount: smoothstep(0.2, 0.8, t), look: [0, 1.5, 12.5] });
        // ---- camera
        const c = subCut(t, dur, CUTS.map((x) => Math.min(x, dur)), true);
        const sh = shake(t, 0.05 * quake, 11, 7);
        const S = V3(sh.x, sh.y, sh.z);
        if (c.index === 0) {
          const k = ease.inOutSine(c.p);
          const pos = V3(lerp(-4.5, -4.0, k), lerp(4.2, 4.0, k), lerp(21.5, 21.0, k)).add(handheld(t, 0.03)).add(S);
          camera.fov = 50;
          aimAt(camera, pos, V3(0, 1.6, 12.3), { sx: 0.5, sy: 0.55, roll: sh.roll });
        } else if (c.index === 1) {
          const k = ease.inOutSine(c.p);
          const pos = V3(lerp(0.15, 0.05, k), lerp(0.75, 0.8, k), lerp(19.4, 19.0, k)).add(handheld(t, 0.025, 3)).add(S);
          camera.fov = 40;
          aimAt(camera, pos, V3(0.0, 0.8, 14.0), { sx: 0.5, sy: 0.55, roll: sh.roll });
        } else {
          const k = ease.inOutSine(c.p);
          const pos = V3(lerp(0.15, 0.1, k), lerp(1.0, 0.95, k), lerp(17.9, 17.2, k)).add(handheld(t, 0.02, 5)).add(S);
          camera.fov = 56;
          aimAt(camera, pos, V3(0, 1.7, 12.4), { sx: 0.5, sy: 0.44, roll: sh.roll });
          // keep all three beasts crisp: focus between the front pair and the bear, slightly deeper field
          ctx.post.dof.focus = camera.position.distanceTo(V3(0, 1.0, 13.0)); ctx.post.dof.aperture = 0.7;
        }
      },
    };
  },
};

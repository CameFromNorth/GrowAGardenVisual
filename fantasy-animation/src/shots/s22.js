// s22 — "It had been chained down here for a thousand years."
// A: wide low reveal — the colossal head and coiled neck bound by chains whose runes flare gold on
//    "chained"; Elin tiny before it, her lantern blazing; the head begins to lower.
// B: closer side profile — Elin slowly reaches out; the snout descends until her hand nearly touches
//    it; a soft exhale of glowing mist ("years") stirs her cloak. Awe, warm gold over cold blue.
import * as THREE from 'three';
import { buildCavern } from '../kit/env_cavern.js';
import { makeDragon } from '../kit/dragon.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { makeLantern, keepUpright, pendulum } from '../kit/props.js';
import { ease, lerp, invLerp, clamp, aimAt, V3, smoothstep, subCut, keyframes } from '../kit/core.js';
import { handheld, makeParticles } from '../kit/fx.js';

const CUT = 1.9;
const YAW = 0.55; // dragon group yaw: snout points toward Elin from the front-left

export default {
  id: 's22',
  build(ctx) {
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(50, ctx.aspect, 0.1, 3000);
    const dr = makeDragon(ctx, { lightPower: 0.8 });
    // place: with the head fully lowered, the snout tip ends ~1.9 m in front of Elin's hand
    dr.group.rotation.y = YAW; dr.update(0, { headLower: 1 });
    const tip = dr.snoutWorld(V3());
    const want = V3(-0.3, 0, -1.9);
    dr.group.position.set(want.x - tip.x, 6.3, want.z - tip.z);
    dr.group.updateMatrixWorld(true);
    const hub = dr.group.localToWorld(dr.neckCurve.getPointAt(0.38).clone());
    const cav = buildCavern(ctx, { scene, debris: false, heroChain: false, dragonZone: true, hub, shaftRay: 0.15, crystalLights: 3, crystalExclude: [{ x: 0, z: 2, r: 7 }, { x: -50, z: 24, r: 9 }, { x: -38, z: 14, r: 9 }, { x: -26, z: 5, r: 8 }, { x: 10, z: -6, r: 3.5 }, { x: 3.5, z: -13, r: 3.5 }, { x: -5.5, z: -2.5, r: 3 }, { x: -9, z: -9, r: 3.5 }, { x: -13, z: 3, r: 4.5 }, { x: -6, z: 13, r: 3 }, { x: -3, z: 7, r: 2.5 }, { x: 6.5, z: 4.5, r: 3 }, { x: 14, z: 10, r: 5 }] });
    scene.add(dr.group);
    dr.setTetherAnchors([dr.group.localToWorld(V3(40, -8, 30)), dr.group.localToWorld(V3(-40, -8, 34))]);
    const elin = makeCharacter('elin'); elin.place(0, 0, Math.PI, cav.groundY(0, 0)); scene.add(elin.root);
    elin.root.traverse((m) => { if (m.isMesh) m.castShadow = true; });
    const lan = makeLantern({ light: true, size: 1.35, seed: 4, range: 6, power: 1.8 }); elin.hand('L').add(lan.group);
    const gold = makeParticles({ kind: 'dust', count: 300, seed: 78, center: [-4, 6, -10], box: [30, 14, 26], colors: [0xffc060, 0xffa030, 0xffe0a0], size: 0.08, amp: 1.3, intensity: 3, opacity: 0.8 });
    scene.add(gold.points);
    // warm light from the eye side onto the snout & Elin (its own glow), cool rim from behind
    const warm = new THREE.PointLight(0xffa848, 0, 40, 1.4); scene.add(warm);
    const sideKey = new THREE.PointLight(0xffb060, 0, 80, 1.2); sideKey.position.set(-34, 18, 4); scene.add(sideKey);
    const cool = new THREE.PointLight(0x6a9cff, 30, 30, 1.4); cool.position.set(6, 6, 8); scene.add(cool);
    return {
      scene, camera,
      post: { exposure: 1.05, bloomStrength: 0.8, bloomRadius: 0.6, bloomThreshold: 0.88, vignette: 0.5, saturation: 1.15 },
      update(t, dur, ctx) {
        const c = subCut(t, dur, [0, CUT, dur], true);
        const lower = ease.inOutSine(invLerp(0.2, 3.3, t));
        const runes = smoothstep(0.75, 1.15, t) * (0.75 + 0.25 * Math.sin(t * 5));
        const headW = elin.headWorld(V3());
        const raise = (1 - smoothstep(0.0, 2.6, t)) * 0.42;
        dr.update(t, { eyeOpen: 1, pupil: lerp(0.12, 0.3, lower), look: headW, headLower: lower, headPitch: -raise, runeGlow: runes, scaleGlow: c.index === 0 ? 0.3 : 0.17, mistT: t - 2.3, mist: 1, saccade: 0.5, glow: 0.95 });
        cav.update(t, { ambient: c.index === 0 ? 0.85 : 0.5, crystal: 0.6, shaft: 0.25, dust: 0.35, runeGlow: runes * 0.8 });
        gold.update(t);
        const eyeP = dr.eyeWorld(V3());
        warm.position.set(3, 4.5, 1); warm.intensity = 22;
        sideKey.intensity = c.index === 0 ? 900 : 0;
        // Elin: reaches out slowly with her right hand (lantern in her left); exhale stirs the cloak
        const reach = ease.inOutSine(invLerp(1.0, 3.2, t));
        const gust = smoothstep(2.55, 2.9, t) * (1 - smoothstep(3.2, 3.7, t) * 0.5);
        let p = Poses.over(Poses.idle(t, { seed: 8, amp: 0.4 }), Poses.holdLantern(t, { hand: 'L', height: 'low' }));
        p = Poses.over(p, { armR: [lerp(0.1, 1.5, reach), lerp(0.05, -0.02, reach), 0, lerp(0.2, 0.08, reach)], spineX: 0.06 * reach, headX: lerp(-0.4, -0.1, lower), cape: 0.1 + gust * 0.55 + Math.sin(t * 9) * 0.04 * gust });
        elin.setPose(p);
        elin.lookAt(dr.snoutWorld(V3()).lerp(eyeP, 0.35), 0.8);
        elin.setExpression(t < 2.4 ? 'awe' : 'happy', t, { look: [0, -0.6] });
        keepUpright(lan.group, pendulum(t, 0.04, 0.8), pendulum(t, 0.03, 0.7, 1)); lan.setGlow(1.05, t);
        if (c.index === 0) {
          const k = ease.inOutSine(c.p);
          const pos = V3(lerp(-76, -70, k), lerp(12, 11, k), lerp(46, 42, k)).add(handheld(t, 0.08));
          camera.fov = 58; camera.updateProjectionMatrix();
          aimAt(camera, pos, V3(-12, 7, -13), { sy: 0.56, sx: 0.5 });
        } else {
          const k = ease.inOutSine(c.p);
          const mid = headW.clone().add(V3(-0.2, -0.3, -1.4));
          const pos = V3(lerp(10.5, 9.0, k), lerp(0.75, 0.95, k), lerp(4.0, 2.6, k)).add(handheld(t, 0.02));
          camera.fov = 44; camera.updateProjectionMatrix();
          aimAt(camera, pos, mid, { sy: 0.4, sx: 0.48, roll: -0.02 });
        }
      },
    };
  },
};

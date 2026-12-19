// s21 — "Her beast had never ignored her."
// A: close-up of Elin's face lit gold by the eye: fear melts into wonder, then a soft smile.
// B: tilt down to the lantern in her hands — it blazes gold on its own (sparkle burst), then tilt back
//    up: her face lit warmly from below, smiling, lantern glowing at the bottom of frame.
import * as THREE from 'three';
import { buildCavern } from '../kit/env_cavern.js';
import { makeDragon } from '../kit/dragon.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { makeLantern, keepUpright, pendulum } from '../kit/props.js';
import { ease, lerp, invLerp, clamp, aimAt, V3, smoothstep, subCut, keyframes } from '../kit/core.js';
import { handheld, makeParticles, glowSprite } from '../kit/fx.js';
import { S20_EYE, placeDragonEye } from './s20.js';

const CUT = 1.6;      // "ignored" at 1.3, "her" at 1.83
const BLAZE = 1.82;

export default {
  id: 's21',
  build(ctx) {
    const scene = new THREE.Scene();
    const cav = buildCavern(ctx, { scene, debris: false, flakes: false, heroChain: false, dragonZone: true, crystalExclude: [{ x: 0, z: -4, r: 5 }], shaftRay: 0.15, crystalLights: 3 });
    const camera = new THREE.PerspectiveCamera(40, ctx.aspect, 0.05, 3000);
    const dr = makeDragon(ctx, {}); scene.add(dr.group);
    const eye = placeDragonEye(dr, S20_EYE, 0.02, cav.groundY(S20_EYE.x, S20_EYE.z));
    dr.setTetherAnchors([dr.group.localToWorld(V3(36, -6, 44)), dr.group.localToWorld(V3(-36, -6, 40))]);
    const elin = makeCharacter('elin'); elin.place(0, 0, Math.PI, cav.groundY(0, 0)); scene.add(elin.root);
    const lan = makeLantern({ light: true, size: 1.35, seed: 4, range: 5, power: 2.6, color: 0xffb040 });
    elin.hand('R').add(lan.group);
    const burst = makeParticles({ kind: 'sparkle', count: 70, seed: 9, center: [0, 0, 0], box: [0.9, 0.9, 0.9], colors: [0xffe6a0, 0xffc050], size: 0.05, intensity: 5, amp: 1 });
    const rise = makeParticles({ kind: 'rise', count: 50, seed: 10, center: [0, 0, 0], box: [0.6, 1.6, 0.6], colors: [0xffd080, 0xffb040], size: 0.035, speed: 0.7, amp: 0.25, intensity: 4 });
    const flare = glowSprite(0xffc060, 1.5, 0); flare.material = flare.material.clone();
    scene.add(burst.points, rise.points, flare);
    // the eye's gold on her face (key, from the eye direction) + cool back rim from the cavern
    const key = new THREE.SpotLight(0xffae4a, 0, 30, 0.35, 0.8, 1.5); key.position.set(0.6, 6, -12); key.target = elin.head; scene.add(key);
    const rim = new THREE.PointLight(0x6aa0ff, 6, 8, 1.5); rim.position.set(-1.2, 2.6, 2.2); scene.add(rim);
    return {
      scene, camera,
      post: { dof: { aperture: 1.6 }, exposure: 1.05, bloomStrength: 0.85, bloomRadius: 0.6, bloomThreshold: 0.88, vignette: 0.55, saturation: 1.15 },
      update(t, dur, ctx) { this._update(t, dur, ctx); cav.updateAir(t, camera); },
      _update(t, dur, ctx) {
        const c = subCut(t, dur, [0, CUT, dur], true);
        dr.update(t, { eyeOpen: 1, pupil: 0.1, look: elin.headWorld(V3()), scaleGlow: 0.17, runeGlow: 0.15, saccade: 0.5 });
        ctx.post.exposure = 0.95;
        cav.update(t, { ambient: 0.45, crystal: 0.5, shaft: 0.3, dust: 0.3, runeGlow: 0.1 });
        key.intensity = 0;
        // pose: lantern held in both hands in front of her
        const lift = smoothstep(BLAZE - 0.1, BLAZE + 0.6, t);
        let p = Poses.over(Poses.idle(t, { seed: 3, amp: 0.5 }), Poses.holdLantern(t, { height: 'both' }));
        p.headX = lerp(-0.28, 0.05, smoothstep(1.4, 1.9, t)) * (1 - lift) + lift * -0.1;
        p.armL = [p.armL[0] + lift * 0.25, p.armL[1], p.armL[2], p.armL[3]]; p.armR = [p.armR[0] + lift * 0.25, p.armR[1], p.armR[2], p.armR[3]];
        p = Poses.add(p, Poses.tremble(t, { amp: 0.6 }), 1 - smoothstep(0.3, 1.2, t));
        elin.setPose(p);
        const expr = t < 0.45 ? 'scared' : t < 1.15 ? 'awe' : t < BLAZE + 0.05 ? 'happy' : (t < BLAZE + 0.5 ? 'surprised' : 'happy');
        const lookY = t < 1.5 ? -0.85 : t < BLAZE + 0.5 ? 0.9 : 0.2;
        elin.setExpression(expr, t, { look: [0, lookY], blink: t > 0.5 });
        keepUpright(lan.group, pendulum(t, 0.03, 0.8), pendulum(t, 0.02, 0.7, 1));
        const blaze = smoothstep(BLAZE, BLAZE + 0.35, t);
        const pop = Math.exp(-Math.max(0, t - BLAZE) * 4) * (t > BLAZE ? 1 : 0);
        lan.setGlow(blaze * 0.55 + pop * 0.45, t);
        lan.group.updateMatrixWorld(true);
        const lp = lan.glass.getWorldPosition(V3());
        burst.points.position.copy(lp); rise.points.position.copy(lp).add(V3(0, -0.3, 0));
        burst.update(t); burst.opacity = pop * 1.5 + blaze * 0.15; rise.update(t); rise.opacity = blaze;
        flare.position.copy(lp); flare.scale.setScalar(0.6 + pop * 1.8); flare.material.opacity = pop * 0.5 + blaze * 0.1;
        const face = elin.faceWorld(V3());
        if (c.index === 0) {
          const k = ease.inOutSine(c.p);
          const pos = face.clone().add(V3(lerp(0.4, 0.22, k), lerp(0.0, 0.05, k), lerp(-3.0, -2.5, k))).add(handheld(t, 0.012));
          camera.fov = 38; camera.updateProjectionMatrix();
          aimAt(camera, pos, face, { sy: 0.4, sx: 0.5, roll: 0.02 });
        } else {
          const k = ease.inOutCubic(invLerp(BLAZE + 0.25, dur, t));
          const pos = V3(0.35, lerp(1.25, 1.35, k), -2.25).add(handheld(t, 0.015));
          const aim = lp.clone().lerp(face, k);
          camera.fov = lerp(40, 46, k); camera.updateProjectionMatrix();
          aimAt(camera, pos, aim, { sy: lerp(0.46, 0.36, k), sx: 0.5, roll: -0.02 });
        }
      },
    };
  },
};

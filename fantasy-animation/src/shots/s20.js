// s20 — "And then, a golden eye opened, wider than a house."   THE money shot.
// A (0–3.15): Elin from behind, tiny, standing in the faint shaft facing pure blackness. A thin
//    horizontal slit of gold light appears (music hit, ~0.7 s), breathes… then on "golden eye opened"
//    the lids part on an enormous eye: gold floods her silhouette and the cavern, dust motes blaze.
//    Slight push-in + shake on the opening.
// B (3.15–end): over her shoulder, closer: the eye fills the frame and the slit pupil contracts as it
//    focuses on her ("wider than a house").
import * as THREE from 'three';
import { buildCavern } from '../kit/env_cavern.js';
import { makeDragon } from '../kit/dragon.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { makeLantern, keepUpright, pendulum } from '../kit/props.js';
import { ease, lerp, invLerp, clamp, aimAt, V3, smoothstep, subCut, keyframes } from '../kit/core.js';
import { handheld, shake, makeParticles } from '../kit/fx.js';

const CUT = 3.15;
export const S20_EYE = new THREE.Vector3(0, 11.2, -26);

/** Place the dragon so its main eye sits at `eyePos` and gazes along `gazeYaw` (world yaw, 0 = +Z). */
export function placeDragonEye(dr, eyePos, gazeYaw = 0, groundY = 0) {
  dr.group.position.set(0, 0, 0); dr.group.rotation.set(0, 0, 0); dr.update(0, { headLower: 0 });
  const d = dr.eyeDirWorld();
  const yaw0 = Math.atan2(d.x, d.z);
  dr.group.rotation.y = gazeYaw - yaw0;
  dr.group.updateMatrixWorld(true);
  const e = dr.eyeWorld();
  dr.group.position.set(eyePos.x - e.x, groundY + 6.3, eyePos.z - e.z);
  return dr.eyeWorld();
}

export default {
  id: 's20',
  build(ctx) {
    const scene = new THREE.Scene();
    const cav = buildCavern(ctx, { scene, heroChain: false, dragonZone: true, shaftRay: 0.3, crystalLights: 3, crystalExclude: [{ x: 0, z: 11, r: 10 }] });
    const camera = new THREE.PerspectiveCamera(26, ctx.aspect, 0.1, 3000);
    const dr = makeDragon(ctx, {}); scene.add(dr.group);
    const eye = placeDragonEye(dr, S20_EYE, 0.02, cav.groundY(S20_EYE.x, S20_EYE.z));
    dr.setTetherAnchors([dr.group.localToWorld(V3(36, -6, 44)), dr.group.localToWorld(V3(-36, -6, 40))]);
    const elin = makeCharacter('elin'); elin.place(0, 0, Math.PI, cav.groundY(0, 0)); scene.add(elin.root);
    elin.root.traverse((m) => { if (m.isMesh) m.castShadow = true; });
    // seen only from behind here: hide the painted face so the eye light can't glint through the hair gaps
    elin.root.traverse((m) => { if (m.isMesh && m.material === elin.faceM) m.visible = false; });
    // plug the small gap between torso and head (the eye light leaked through it as a glint)
    const plug = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.12, 0.5), new THREE.MeshStandardMaterial({ color: 0x1a1410, roughness: 1 })); plug.position.y = 0.03; elin.neck.add(plug);
    const lan = makeLantern({ light: false, size: 1.35, seed: 4 }); elin.hand('R').add(lan.group);
    // gold dust motes between her and the eye (blaze when it opens)
    const gold = makeParticles({ kind: 'dust', count: 420, seed: 77, center: [0, 6, -10], box: [26, 16, 30], colors: [0xffc060, 0xffa030, 0xffe0a0], size: 0.09, sizeVar: 0.7, amp: 1.4, intensity: 3.2, opacity: 0 });
    scene.add(gold.points);
    // warm bounce on the floor around Elin once the eye is open
    const bounce = new THREE.PointLight(0xffa040, 0, 16, 1.5); bounce.position.set(0, 0.8, -5); scene.add(bounce);
    return {
      scene, camera,
      post: { exposure: 1.05, bloomStrength: 0.9, bloomRadius: 0.6, bloomThreshold: 0.88, vignette: 0.55, saturation: 1.15 },
      update(t, dur, ctx) { this._update(t, dur, ctx); cav.updateAir(t, camera); },
      _update(t, dur, ctx) {
        const c = subCut(t, dur, [0, CUT, dur], true);
        // ---- eye performance (pure functions of t)
        const slit = keyframes([[0, 0], [0.55, 0], [1.25, 0.07, 'outCubic'], [1.6, 0.06], [1.95, 0.08]], t);
        const openK = ease.outCubic(invLerp(1.95, 2.95, t));
        const eyeOpen = lerp(slit, 1, openK) * (1 - 0.0);
        const pupil = keyframes([[0, 0.9], [3.3, 0.85], [3.95, 0.07, 'outCubic'], [5, 0.1]], t);
        const lit = smoothstep(1.95, 2.9, t);
        dr.update(t, {
          eyeOpen, pupil, look: elin.headWorld(V3()), glow: lerp(0.85, 1.0, lit) * (c.index ? 0.78 : 1), eyeLight: 1, saccade: t > 3.3 ? 0.6 : 1.2,
          scaleGlow: lerp(0.0, 0.17, lit), env: lerp(0.0, 1, smoothstep(1.9, 2.8, t)), runeGlow: lerp(0.0, 0.12, smoothstep(2.6, 4.6, t)), breath: 1,
        });
        cav.update(t, { ambient: lerp(0.025, 0.45, lit), crystal: lerp(0.18, 0.55, lit), shaft: lerp(0.8, 0.35, lit), dust: lerp(0.5, 0.2, lit), runeGlow: lerp(0, 0.1, lit) });
        gold.update(t); gold.opacity = 0.95 * lit;
        bounce.intensity = 30 * lit;
        ctx.post.exposure = lerp(1.15, 1.0, lit);
        ctx.post.bloomStrength = lerp(0.7, 0.95, lit);
        // ---- Elin: stands frozen, small flinch when it opens
        const flinch = smoothstep(2.0, 2.35, t) * (1 - smoothstep(2.6, 3.4, t) * 0.6);
        let p = Poses.over(Poses.idle(t, { seed: 6, amp: 0.4 }), Poses.holdLantern(t, { height: 'low' }));
        p = Poses.add(p, Poses.tremble(t, { amp: 0.8 }), 0.5 + flinch * 0.5);
        p = Poses.over(p, { spineX: -0.06 * flinch, headX: -0.32 - 0.1 * flinch, armL: [0.25 + flinch * 0.35, 0.18, -0.4 * flinch, 0.3 + flinch * 0.9], bodyZ: -0.12 * flinch, cape: 0.08 + flinch * 0.12 });
        elin.setPose(p);
        elin.lookAt(eye, 0.6);
        elin.setExpression(t < 2.0 ? 'scared' : 'surprised', t, { look: [0, -1] });
        keepUpright(lan.group, pendulum(t, 0.05, 0.8), pendulum(t, 0.04, 0.7, 1)); lan.setGlow(0, t);
        // ---- camera
        if (c.index === 0) {
          const push = ease.inOutSine(c.p);
          const sh = shake(t, 0.09 * smoothstep(1.95, 2.15, t) * (1 - smoothstep(2.5, 3.1, t)), 9, 3);
          const pos = V3(0.25 + sh.x, 0.95 + sh.y, lerp(17.5, 15.5, push)).add(handheld(t, 0.03));
          camera.fov = lerp(27, 25, push);
          camera.updateProjectionMatrix();
          aimAt(camera, pos, eye, { sy: 0.31, sx: 0.5, roll: sh.roll });
          // rack focus: her silhouette while it is dark, then onto the eye as it opens
          const dE = camera.position.distanceTo(elin.headWorld(V3())), dEye = camera.position.distanceTo(eye);
          ctx.post.dof = { ...(ctx.post.dof || {}), aperture: 1.5, focus: lerp(dE, dEye, ease.inOutCubic(invLerp(2.0, 2.85, t))) };
        } else {
          const k = ease.outCubic(c.p);
          const pos = V3(lerp(1.15, 1.0, k), lerp(1.45, 1.55, k), lerp(3.6, 3.0, k)).add(handheld(t, 0.025));
          camera.fov = lerp(28, 25, k);
          camera.updateProjectionMatrix();
          aimAt(camera, pos, eye, { sy: 0.36, sx: 0.5, roll: -0.015 });
        }
      },
    };
  },
};

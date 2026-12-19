// s13 — "The high priest called her empty. Unchosen."
// A (0 – 2.12 s): extreme low angle up at the high priest on the temple steps, looming in front of the
//   glowing stained glass; he speaks (mouth moving), then levels his staff down at the camera (her).
// B (2.12 s – end, on "Unchosen"): reverse — close-up on Elin in cold light: hurt → eyes welling; a tear
//   rolls down her cheek; she turns her face away and begins to turn her body (sets up her run in s14).
import * as THREE from 'three';
import { buildSquare } from '../kit/env_square.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { makeStaff, keepUpright, pendulum } from '../kit/props.js';
import { ease, lerp, invLerp, aimAt, V3, smoothstep, subCut, noise1 } from '../kit/core.js';
import { handheld, makeParticles } from '../kit/fx.js';
import { addBreath, buildCeremonyCast, breathe, shiver, ELIN_SPOT, makeTear, registerExpressions } from '../kit/x_ceremony_common.js';
import { EXPRESSIONS } from '../kit/faces.js';

const CUT = 2.12;
const _q1 = new THREE.Quaternion(), _q2 = new THREE.Quaternion(), _q3 = new THREE.Quaternion();
const PRIEST = { x: 0, z: -33.15, y: 1.12 }; // top temple step

export default {
  id: 's13',
  build(ctx) {
    registerExpressions();
    EXPRESSIONS.priestSpeak = { open: 0.55, lower: 0.12, browY: -8, browTilt: -0.5, pupil: 0.8, mouth: 'scaredOpen' };
    EXPRESSIONS.priestSpeak2 = { open: 0.55, lower: 0.12, browY: -8, browTilt: -0.5, pupil: 0.8, mouth: 'o' };
    const scene = new THREE.Scene();
    const sq = buildSquare(ctx, { scene, shadowCenter: [0, 0, -14], shadowRadius: 24 });
    const camera = new THREE.PerspectiveCamera(58, ctx.aspect, 0.05, 2000);
    const cast = buildCeremonyCast(ctx, sq, scene, { owners: true, beasts: true, rich: false, crowd: { count: 30 } });
    const { elin, lantern, crowd } = cast;
    sq.lights.warmR.visible = false;
    const dT = sq.daisTop;
    // dim the glowing temple doorway behind him so his white robes read as a looming shape
    sq.templeGroup.traverse((o) => { if (o.isMesh && o.material && o.material.isMeshBasicMaterial && o.material.color.r > 2 && o.material.color.b < 0.7) o.material = new THREE.MeshBasicMaterial({ color: new THREE.Color(0.035, 0.02, 0.014) }); });
    // --- the high priest on the temple steps, staff in his right hand
    const priest = makeCharacter('highPriest').place(PRIEST.x, PRIEST.z, 0, PRIEST.y); scene.add(priest.root);
    const staff = makeStaff(); priest.hand('R').add(staff);
    // under-light (cold, from her direction) + warm rim from the temple door behind him
    const under = new THREE.PointLight(0xc8d4ff, 7, 7, 1.6); under.position.set(0.8, 0.9, PRIEST.z + 3.6); scene.add(under);
    const rimP = new THREE.PointLight(0xffb070, 4, 5, 1.6); rimP.position.set(-0.6, 3.6, PRIEST.z - 1.0); scene.add(rimP);
    // incense haze motes in front of the glass
    const haze = makeParticles({ kind: 'dust', count: 90, seed: 77, center: [0, 5.5, PRIEST.z + 0.5], box: [8, 8, 3], colors: [0xffd9a0, 0xd8b0ff, 0x9fd8ff], size: 0.06, amp: 0.4, intensity: 2.2, opacity: 0.8 });
    scene.add(haze.points);
    // --- Elin's close-up rig: cold key + tear
    const cold = new THREE.PointLight(0x8aa8ff, 9, 5, 1.6); cold.position.set(ELIN_SPOT.x + 0.9, dT + 2.3, ELIN_SPOT.z + 1.6); scene.add(cold);
    const tear = makeTear(elin, { side: -1 });
    const br = addBreath(ctx, scene, [elin, priest], { rate: 0.42 });
    return {
      scene, camera,
      post: { exposure: 1.0, bloomStrength: 0.7, vignette: 0.6 },
      update(t, dur, ctx) {
        sq.update(t);
        sq.lights.templeL.intensity = 45;
        const c = subCut(t, dur, [0, CUT, dur], true);
        haze.update(t);
        const kA = ease.inOutSine(Math.min(1, t / CUT));
        const camA = V3(lerp(0.5, 0.35, kA), lerp(0.36, 0.42, kA), PRIEST.z + lerp(3.6, 3.0, kA)).add(handheld(t, 0.012));
        // ---- priest: speaks, then points the staff down at her
        const aim = ease.inOutCubic(invLerp(0.55, 1.35, t));
        let pp = Poses.idle(t, { seed: 31, amp: 0.4 });
        pp.armR = [lerp(0.35, 0.95, aim), lerp(0.1, -0.2, aim), 0, lerp(0.9, 0.15, aim)];
        pp.armL = [0.25, -0.05, -0.4, 0.9];
        pp.spineX = lerp(0.02, 0.16, aim); pp.headX = lerp(0.12, 0.3, aim) + noise1(t * 4, 3) * 0.02;
        priest.setPose(pp);
        // staff: upright at rest -> gem levelled down at the camera (her)
        priest.root.updateMatrixWorld(true);
        const grip = priest.hand('R').getWorldPosition(V3());
        const toCam = camA.clone().add(V3(0.25, 0.35, 0)).sub(grip).normalize();
        _q1.setFromUnitVectors(V3(0, 1, 0), V3(0, 1, 0));
        _q2.setFromUnitVectors(V3(0, 1, 0), toCam);
        _q1.slerp(_q2, aim);
        priest.hand('R').getWorldQuaternion(_q3).invert();
        staff.quaternion.copy(_q3.multiply(_q1));
        const speaking = t > 0.2 && t < 1.95;
        const syl = noise1(t * 8, 11) + 0.3 * Math.sin(t * 19);
        priest.setExpression(speaking ? (syl > 0.15 ? 'priestSpeak' : syl > -0.2 ? 'priestSpeak2' : 'stern') : 'cold', t, { look: [0, 1] });
        staff.userData.gem.emissiveIntensity = 2.2 + aim * 1.5;

        // ---- Elin
        const tb = t - CUT;
        const turn = smoothstep(3.35, 4.05, t);
        let p = Poses.over(Poses.idle(t, { seed: 3, amp: 0.4 }), Poses.slump(t, { amount: 0.7 }), 1);
        p.armR = [0.12, 0.06, 0, 0.3];
        p = Poses.add(p, breathe(t, 2.6, 0.6)); // shaky, sobbing breath
        p = Poses.add(p, shiver(t, { amp: 0.35 }));
        p.headX = lerp(0.22, 0.05, smoothstep(CUT, CUT + 0.4, t)) + turn * 0.2 + Math.sin(t * 9.5) * 0.006 * smoothstep(2.6, 3.0, t); // little sob hitch
        p.headY = turn * 0.5;
        p.spineY = turn * 0.25;
        elin.setPose(p);
        elin.place(ELIN_SPOT.x, ELIN_SPOT.z, turn * 0.3, dT);
        let ex = 'hurt', look = [0, 0.4];
        if (t > 2.55) { ex = 'welling'; look = [0, 0]; }
        if (t > 3.45) { ex = 'tearful'; look = [1, 0.5]; }
        elin.setExpression(ex, t, { look, blink: t < 2.4 || t > 3.9 });
        tear.update(smoothstep(2.75, 4.35, t));
        keepUpright(lantern.group, pendulum(t, 0.02, 0.8), pendulum(t, 0.02, 0.7, 1));
        lantern.setGlow(0, t);
        cast.updateOwners(t, { smirk: 1, lookAtElin: 1 });
        crowd.update(t, { mode: 'idle', look: [0, 1.8, ELIN_SPOT.z] });

        br.update(t);
        if (c.index === 0) {
          // worm's-eye, slow creep in; the glass fills the top of frame
          const k = kA, cpos = camA;
          camera.fov = 64;
          const head = priest.headWorld(V3());
          aimAt(camera, cpos, head, { sx: 0.5, sy: 0.42, roll: lerp(0.06, 0.03, k) });
          ctx.post.bloomStrength = 0.45; ctx.post.exposure = 0.9;
        } else {
          // her close-up; slow push; follows her turn a little
          const k = ease.inOutSine(c.p);
          const eh = elin.headWorld(V3());
          const cpos = V3(ELIN_SPOT.x + lerp(0.2, 0.05, k) + turn * 1.0, eh.y + lerp(-0.12, -0.08, k), ELIN_SPOT.z + lerp(2.5, 2.1, k) + turn * 0.3).add(handheld(t, 0.006));
          camera.fov = 40;
          aimAt(camera, cpos, eh, { sx: 0.5 - turn * 0.04, sy: 0.34 });
          ctx.post.saturation = 0.85; ctx.post.shadowTint = [0.0, 0.01, 0.09]; ctx.post.highlightTint = [-0.01, 0.0, 0.04];
          ctx.post.vignette = 0.72;
          ctx.post.dof = { ...(ctx.post.dof || {}), aperture: 1.9, range: 0.1 };
        }
      },
    };
  },
};

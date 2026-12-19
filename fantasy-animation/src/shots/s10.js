// s10 — "She lifted her lantern, and whispered the words."
// A (0 – 1.62 s): low angle from behind her shoulder on the dais: Elin lifts the dark lantern high with
//   both hands; beyond her the whole crowd leans in.
// B (1.62 s – end, on "and"): low close-up from the front: eyes shut, lips whispering; on "whispered"
//   a small hopeful glow kindles inside the lantern above her (0 → ~0.5 with flicker) and warms her
//   face; fireflies drift in toward it; slow push-in.
import * as THREE from 'three';
import { buildSquare } from '../kit/env_square.js';
import { Poses, randomTownsperson, gripProp } from '../kit/character.js';
import { keepUpright, pendulum } from '../kit/props.js';
import { ease, lerp, invLerp, aimAt, V3, smoothstep, subCut, noise1 } from '../kit/core.js';
import { handheld, makeParticles } from '../kit/fx.js';
import { addBreath, buildCeremonyCast, driveCrowd, breathe, shiver, ELIN_SPOT, ALOFT_ARMS, placeLantern } from '../kit/x_ceremony_common.js';

const CUT = 1.62;
export function lanternKindle(t) { // glow of Elin's lantern in s10 (local time)
  const k = smoothstep(1.85, 2.9, t) * 0.5;
  const fl = 0.75 + 0.25 * Math.sin(t * 17.3) * Math.sin(t * 5.1 + 1) + 0.12 * noise1(t * 11, 3);
  return k * fl;
}

export default {
  id: 's10',
  build(ctx) {
    const scene = new THREE.Scene();
    const sq = buildSquare(ctx, { scene, shadowCenter: [0, 0, 7], shadowRadius: 12 });
    const camera = new THREE.PerspectiveCamera(44, ctx.aspect, 0.05, 2000);
    const cast = buildCeremonyCast(ctx, sq, scene, { owners: true, beasts: true, rich: true, elinLantern: { light: true, range: 4.5, power: 7.0 }, crowd: { count: 42, extraExclude: [{ x: 0.0, z: 12.4, r: 1.2 }] } });
    const { elin, lantern, crowd } = cast;
    sq.lights.warmR.visible = false;
    const dT = sq.daisTop;
    // two children in the front row, backs to camera, leaning in (foreground framing for cut A)
    const fg = [randomTownsperson(9101, { child: true }), randomTownsperson(9102, { child: true })];
    fg[0].place(-0.62, 11.05, Math.PI + 0.1, 0); fg[1].place(0.68, 11.25, Math.PI - 0.15, 0);
    fg.forEach((c) => scene.add(c.root));
    scene.attach(lantern.group); // lantern lives in world space (hangs, then rests on her palms)
    // cool face fill so her face reads before the lantern kindles
    const fill = new THREE.PointLight(0xb8c8ff, 6, 6, 1.6); fill.position.set(0.8, dT + 2.2, ELIN_SPOT.z + 2.0); scene.add(fill);
    // fireflies drawn toward the lantern (amp shrinks = they gather)
    const ff = makeParticles({ kind: 'firefly', count: 26, seed: 101, center: [ELIN_SPOT.x, dT + 2.3, ELIN_SPOT.z], box: [2.4, 1.6, 2.0], colors: [0xfff0a0, 0xffd070, 0xc8ff9a], size: 0.07, amp: 1.0, intensity: 4, opacity: 0 });
    scene.add(ff.points);
    const br = addBreath(ctx, scene, [elin, ...fg], { rate: 0.38 });
    return {
      scene, camera,
      post: { exposure: 1.0, bloomStrength: 0.6, vignette: 0.55 },
      update(t, dur, ctx) {
        sq.update(t);
        const c = subCut(t, dur, [0, CUT, dur], true);
        // ---- Elin: lift (0.35–1.25 s), then hold high, eyes shut, whispering
        const up = ease.inOutCubic(invLerp(0.35, 1.25, t));
        let p = Poses.over(Poses.idle(t, { seed: 3, amp: 0.5 }), Poses.holdLantern(t, { height: 'both' }));
        p = Poses.over(p, Poses.holdLantern(t, { height: 'bothHigh' }), up);
        p.grip = 1;
        p = Poses.add(p, breathe(t, 1.5, 0.4));
        p = Poses.add(p, shiver(t, { amp: 0.35 }));
        p.headX = lerp(0.25, -0.18, up) + Math.sin(t * 2.2) * 0.015;
        elin.setPose(p);
        const whisperOn = t > 1.75 && t < 2.75;
        const syl = noise1(t * 9, 4) + 0.35 * Math.sin(t * 23);
        if (up < 0.6) elin.setExpression('nervous', t, { look: [0, -0.5] });
        else elin.setExpression(whisperOn && syl > 0.05 ? 'whisper' : 'whisperShut', t, { blink: false });
        lantern.group.scale.setScalar(0.8);
        gripProp(elin, lantern.group, { hands: 'both', mode: 'aloft', lift: lerp(0.06, 0.56, smoothstep(0.5, 1.2, t)) });
        lantern.group.rotateX(pendulum(t, 0.04, 0.8)); lantern.group.rotateZ(pendulum(t, 0.03, 0.7, 1));
        const glow = lanternKindle(t);
        lantern.setGlow(glow, t);
        ff.update(t); ff.opacity = smoothstep(1.9, 2.8, t); ff.material.uniforms.uAmp.value = lerp(1.1, 0.55, smoothstep(1.9, 3.2, t));

        const eh = elin.headWorld(V3());
        cast.updateOwners(t, { smirk: 0.0, lookAtElin: 0.7 });
        cast.rich.forEach((r, i) => { r.setPose(Poses.add(Poses.idle(t, { seed: 20 + i }), { spineX: 0.12 })); r.lookAt(eh, 0.8); r.setExpression(i === 1 ? 'smirk' : 'neutral', t + i); });
        fg.forEach((c, i) => { c.setPose(Poses.add(Poses.idle(t, { seed: 40 + i }), { spineX: 0.25 * smoothstep(0.2, 1.4, t), headX: -0.1 })); c.lookAt(eh, 0.8); c.setExpression('awe', t); });
        driveCrowd(crowd, t, { lean: smoothstep(0.3, 1.6, t) * (1 + 0.3 * smoothstep(1.8, 3, t)), look: eh, expr: 'neutral' });

        br.update(t);
        if (c.index === 0) {
          // from behind the front row of the crowd (heads leaning in, foreground), low, looking up at her
          const k = ease.inOutSine(c.p);
          const cpos = V3(ELIN_SPOT.x + lerp(0.12, 0.0, k), lerp(1.3, 1.22, k), ELIN_SPOT.z + lerp(7.3, 6.8, k)).add(handheld(t, 0.015));
          const tgt = V3(ELIN_SPOT.x, dT + lerp(1.25, 1.6, k), ELIN_SPOT.z);
          camera.fov = 40;
          aimAt(camera, cpos, tgt, { sx: 0.5, sy: 0.42 });
          // rack: start on the leaning front-row kids, pull focus to Elin as she lifts
          const dE = camera.userData.focus || cpos.distanceTo(tgt);
          ctx.post.dof = { ...(ctx.post.dof || {}), focus: lerp(1.9, dE, ease.inOutCubic(invLerp(0.25, 0.95, t))), aperture: 1.3 };
        } else {
          // front, low angle, push-in; lantern above her head in frame
          const k = ease.inOutSine(c.p);
          const cpos = V3(ELIN_SPOT.x + lerp(0.95, 0.75, k), dT + lerp(0.8, 0.9, k), ELIN_SPOT.z + lerp(3.9, 3.35, k)).add(handheld(t, 0.01));
          camera.fov = 54;
          aimAt(camera, cpos, eh, { sx: 0.5, sy: 0.47 });
          ctx.post.dof = { ...(ctx.post.dof || {}), aperture: 1.5 };
        }
      },
    };
  },
};

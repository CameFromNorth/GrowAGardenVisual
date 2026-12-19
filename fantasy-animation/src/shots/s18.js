// s18 — "She woke in a cavern older than the kingdom itself."
// A: (fade up from black) low close-up: Elin face-down on the rock under the cold shaft of light,
//    pushes herself up and lifts her head. B: she kneels, looking around in awe; the camera pulls back
//    and up while the blue crystals ignite in a wave outward from her, revealing the colossal cavern.
import * as THREE from 'three';
import { buildCavern } from '../kit/env_cavern.js';
import { breath } from '../kit/weather.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { makeLantern, keepUpright, pendulum } from '../kit/props.js';
import { ease, lerp, invLerp, clamp, aimAt, V3, smoothstep, subCut, keyframes } from '../kit/core.js';
import { handheld } from '../kit/fx.js';

const CUT = 1.62; // "cavern" lands at 1.53

export default {
  id: 's18',
  build(ctx) {
    const scene = new THREE.Scene();
    const cav = buildCavern(ctx, { scene, dragonZone: true, extraPillars: [[-24, -34, 7], [27, -52, 9], [-12, -85, 8]], shaftRay: 0.8, crystalExclude: [{ x: -5, z: 42, r: 13 }, { x: -3, z: 26, r: 7 }, { x: -2, z: 14, r: 4 }] });
    const camera = new THREE.PerspectiveCamera(46, ctx.aspect, 0.1, 3000);
    const elin = makeCharacter('elin'); scene.add(elin.root);
    elin.root.traverse((m) => { if (m.isMesh) { m.castShadow = true; m.receiveShadow = true; } });
    const lan = makeLantern({ light: false, size: 1.35, seed: 4 });
    const lanGround = makeLantern({ light: false, size: 1.35, seed: 4 });
    lanGround.group.position.set(-0.75, 0.02 + 0.6, 0.9); lanGround.group.rotation.set(0, 0.5, 1.45); scene.add(lanGround.group);
    elin.hand('R').add(lan.group);
    // soft cool fill for her face (the shaft is a top light)
    const fill = new THREE.PointLight(0x9fc0ff, 6, 8, 1.6); scene.add(fill);
    const rimL = new THREE.PointLight(0x8ab8ff, 0, 14, 1.4); rimL.position.set(-1.2, 3, -3.5); scene.add(rimL);
    const br = breath(ctx, { rate: 0.32, opacity: 0.38 }); scene.add(br.object);
    return {
      scene, camera,
      post: { exposure: 1.12, bloomStrength: 0.8, bloomRadius: 0.55, bloomThreshold: 0.85, vignette: 0.5, saturation: 1.1 },
      update(t, dur, ctx) { this._update(t, dur, ctx); cav.updateAir(t, camera); br.update(t, elin); },
      _update(t, dur, ctx) {
        const c = subCut(t, dur, [0, CUT, dur], true);
        ctx.post.fade = 1 - smoothstep(0.0, 0.85, t);
        if (c.index === 0) {
          // ---- A: face-down -> push up, head lifts
          const up = ease.inOutCubic(invLerp(0.8, 1.5, t));
          const tr = Poses.tremble(t, { amp: 0.7 });
          let p = Poses.kneel(t, { amount: 1 });
          // slumped forward on her knees, hands on the rock -> straightens up, head lifts
          p = Poses.over(p, { armL: [lerp(1.0, 0.7, up), 0.22, -0.15, lerp(0.15, 0.6, up)], armR: [lerp(1.0, 0.65, up), 0.22, -0.15, lerp(0.15, 0.6, up)],
            spineX: lerp(0.38, 0.1, up), headX: lerp(0.3, -0.45, ease.inOutSine(invLerp(0.95, 1.55, t))), headY: lerp(0.2, -0.1, up), cape: 0.1 });
          p = Poses.add(p, tr, 0.4 + up * 0.6);
          p.legL = [0.0, 0.05, 1.57]; p.legR = [0.0, 0.04, 1.57];
          elin.setPose(p);
          elin.root.position.set(0, 0.0, -0.3);
          elin.root.rotation.set(lerp(0.18, 0.03, up), 0.35, 0);
          elin.setExpression(t < 1.0 ? 'closed' : up < 0.7 ? 'scared' : 'awe', t, { look: [0.1, -0.7] });
          lan.group.visible = false; lanGround.group.visible = true; lanGround.setGlow(0, t);
          fill.position.set(0.4, 1.3, 2.3); fill.intensity = 5;
          const head = elin.headWorld(V3());
          const kp = ease.inOutSine(t / CUT);
          const pos = V3(lerp(1.5, 0.95, kp), lerp(0.45, 0.8, kp), lerp(3.2, 2.5, kp)).add(handheld(t, 0.015));
          aimAt(camera, pos, head, { sy: 0.4, sx: 0.5, roll: -0.04 });
          ctx.post.dof = { ...(ctx.post.dof || {}), aperture: 1.8 };
          camera.fov = 44;
          cav.update(t, { wave: { t0: 99, speed: 30, origin: V3(0, 1, 0), from: 0.05 }, shaft: 1, runeGlow: 0 });
        } else {
          // ---- B: kneeling, looking around in awe; crane back & up
          const tt = c.t, k = ease.inOutSine(clamp(tt / c.dur));
          let p = Poses.kneel(t, { amount: 1 });
          p = Poses.over(p, Poses.idle(t, { seed: 2, amp: 0.5 }));
          p.kneel = 1; p.legL = [0.0, 0.04, 1.57]; p.legR = [0.0, 0.04, 1.57];
          p = Poses.over(p, { armL: [0.55, 0.25, -0.3, 0.7], armR: Poses.holdLantern(t, { height: 'low' }).armR, spineX: -0.06, headX: lerp(-0.35, -0.5, k), headY: keyframes([[0, 0.55], [0.9, -0.5], [1.9, 0.25]], tt) });
          elin.setPose(p);
          elin.root.position.set(0, 0.0, -0.3); elin.root.rotation.set(0, 0.25, 0);
          elin.setExpression('awe', t, { look: [0, -0.6] });
          lan.group.visible = true; lanGround.group.visible = false;
          keepUpright(lan.group, pendulum(t, 0.05, 0.8), pendulum(t, 0.04, 0.7, 1)); lan.setGlow(0, t);
          fill.position.set(1.2, 2.0, 3.2); fill.intensity = 4 * (1 - k);
          const kk = ease.outCubic(clamp(tt / c.dur));
          const pos = V3(lerp(2.2, -5, kk), lerp(1.7, 9, kk), lerp(4.8, 46, kk)).add(handheld(t, 0.05));
          const subj = V3(0, lerp(1.2, 1.0, kk), -0.3);
          camera.fov = lerp(44, 60, kk); rimL.intensity = 40 * kk;
          aimAt(camera, pos, subj, { sy: lerp(0.4, 0.8, kk), sx: 0.5, roll: lerp(0.02, 0, kk) });
          cav.update(t, { wave: { t0: CUT + 0.05, speed: 26, origin: V3(0, 1, 0), from: 0.05 }, shaft: 1, runeGlow: 0 });
        }
        camera.updateProjectionMatrix();
      },
    };
  },
};

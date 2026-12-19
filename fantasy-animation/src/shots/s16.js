// s16 — "This time, something beneath the ice answered."
// A: close on Elin, eyes closed over the lantern; on "something" a faint gold light stirs under the ice.
// B (cut on "beneath"): low, near the ice — a deep golden-blue glow pulses up beneath her; she opens her
//    eyes (awe → scared); on "ice" glowing cracks start racing outward from under her knees.
// C (cut on "answered"): top-down — the branching crack network spreads across the lake around her tiny
//    figure while the glow throbs; slow rise + rotation, camera shake building.
import * as THREE from 'three';
import { buildLake } from '../kit/env_lake.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { kneelOverLantern } from '../kit/x_lake_elin.js';
import { makeLantern } from '../kit/props.js';
import { ease, lerp, invLerp, aimAt, V3, subCut, smoothstep, noise1, clamp } from '../kit/core.js';
import { handheld, shake, makeParticles } from '../kit/fx.js';

// shared timing (seconds into the shot)
const T_STIR = 0.85, T_BENEATH = 1.42, T_CRACK = 1.95;
/** under-ice glow curve: faint stir, a big swell on "beneath", then a heartbeat-like throb */
export function glowCurve(t) {
  const stir = 0.18 * smoothstep(T_STIR, T_BENEATH, t);
  const swell = smoothstep(T_BENEATH - 0.05, T_BENEATH + 0.35, t);
  const beat = (x) => Math.exp(-Math.pow(((x % 0.62) - 0.08) / 0.09, 2));
  const throb = swell * (0.75 + 0.45 * beat(Math.max(0, t - T_BENEATH)) + 0.15 * Math.sin(t * 3.1));
  return stir * (1 - swell) + throb * (1 + 0.4 * smoothstep(2.2, 3.6, t));
}
export const crackCurve = (t) => 0.92 * ease.outCubic(invLerp(T_CRACK, 3.9, t)) + 0.08 * smoothstep(T_CRACK, T_CRACK + 0.3, t);

export default {
  id: 's16',
  build(ctx) {
    const scene = new THREE.Scene();
    const lk = buildLake(ctx, { scene, shadowCenter: [0, 0, 0], shadowRadius: 5 });
    const camera = new THREE.PerspectiveCamera(42, ctx.aspect, 0.1, 3000);
    const elin = makeCharacter('elin'); elin.place(0, 0, Math.PI); scene.add(elin.root);
    const lan = makeLantern({ light: false, size: 1.3, seed: 3 });
    lan.group.position.set(0, 0.44 * 1.3 + 0.02, -0.52); lan.group.rotation.y = 0.5; scene.add(lan.group);
    const key = new THREE.PointLight(0xc8d6ff, 4, 7, 1.6); scene.add(key);
    // sparkles rising out of the cracks / glow
    const motes = makeParticles({ kind: 'rise', count: 160, seed: 21, center: [0, 0.05, -0.3], box: [5, 2.6, 5], colors: [0xffd27a, 0x9fd0ff], size: 0.045, speed: 0.5, amp: 0.25, intensity: 3.2 });
    scene.add(motes.points);
    const cutB = 1.38, cutC = 2.3;
    return {
      scene, camera,
      post: { exposure: 1.05, bloomStrength: 0.85, bloomThreshold: 0.8, vignette: 0.45, saturation: 1.15 },
      update(t, dur, ctx) {
        const g = glowCurve(t), cp = crackCurve(t);
        lk.setGlow(t >= 2.3 ? g * 0.8 : g); lk.setCracks(cp);
        lk.update(t);
        motes.update(t); motes.opacity = smoothstep(T_BENEATH, T_BENEATH + 0.6, t);
        // Elin: kneeling; eyes open on the glow, recoil a little, hands lift off the lantern
        const open = smoothstep(T_BENEATH + 0.12, T_BENEATH + 0.3, t);
        const recoil = smoothstep(T_BENEATH + 0.1, T_BENEATH + 0.7, t);
        let p = kneelOverLantern(t, 1 - recoil * 0.9, 2);
        p.spineX -= recoil * 0.12; p.headX -= recoil * 0.05;
        p.armL = [lerp(0.9, 0.55, recoil), lerp(-0.05, 0.25, recoil), lerp(-0.55, -0.2, recoil), lerp(0.55, 1.3, recoil)];
        p.armR = p.armL.slice();
        if (t > T_CRACK) p = Poses.add(p, Poses.tremble(t, { amp: 1.2 * smoothstep(T_CRACK, 3, t) }));
        elin.setPose(p);
        const ex = open < 0.5 ? 'x_closedSad' : (t < T_CRACK + 0.25 ? 'awe' : 'scared');
        elin.setExpression(ex, t, { look: [0, open < 0.5 ? 0 : 0.6], blink: open > 0.5 });
        lan.setGlow(0, t);

        const head = elin.headWorld(V3());
        const c = subCut(t, dur, [0, cutB, cutC, dur], true);
        if (c.index === 0) {
          // A: profile-ish close-up from her left, slow arc; lantern & ice in the lower frame
          const k = ease.inOutSine(c.p);
          const ang = lerp(1.05, 0.9, k) + Math.PI; // left-front of her (she faces -Z)
          const pos = V3(Math.sin(ang) * 4.3, 0.62 + 0.04 * k, Math.cos(ang) * 4.3 - 0.25).add(handheld(t, 0.012));
          camera.fov = 38; camera.updateProjectionMatrix();
          aimAt(camera, pos, head, { sx: 0.54, sy: 0.33, roll: 0.02 });
          key.position.copy(head).add(V3(-0.8, 0.8, -1.2)); key.intensity = 3.5;
          lk.setShadowFocus([0, 0, 0], 4);
        } else if (c.index === 1) {
          // B: low, near the ice in front of her; she is lit from below; cracks start toward the camera
          const k = ease.outQuad(c.p);
          const pos = V3(lerp(-1.1, -0.8, k), lerp(0.75, 0.85, k), lerp(-3.9, -3.4, k)).add(handheld(t, 0.012));
          const sh = shake(t, 0.012 * smoothstep(T_CRACK, T_CRACK + 0.3, t), 14, 3);
          pos.x += sh.x; pos.y += sh.y;
          camera.fov = 50; camera.updateProjectionMatrix();
          aimAt(camera, pos, head, { sx: 0.5, sy: 0.3, roll: -0.03 + sh.roll });
          key.position.copy(head).add(V3(-0.6, 0.6, -1.2)); key.intensity = 1.8;
          ctx.post.exposure = 0.92; ctx.post.bloomStrength = 0.6;
          lk.setShadowFocus([0, 0, 0], 4);
        } else {
          // C: top-down, rising and slowly rotating; shake builds
          const k = c.p;
          const h = lerp(16, 26, ease.inOutSine(k));
          const rot = lerp(0.3, 0.75, k);
          const pos = V3(Math.sin(rot) * h * 0.16, h, Math.cos(rot) * h * 0.16);
          const amp = lerp(0.05, 0.35, k * k);
          const sh = shake(t, amp, 11, 9);
          pos.x += sh.x; pos.z += sh.y;
          camera.fov = 50; camera.updateProjectionMatrix();
          aimAt(camera, pos, V3(0, 0.6, 0), { sx: 0.5, sy: 0.42, roll: sh.roll * 2 });
          key.position.copy(head).add(V3(0.3, 1.6, 0.3)); key.intensity = 3;
          lk.setShadowFocus([0, 0, 0], 8);
          ctx.post.exposure = 0.95; ctx.post.bloomStrength = 0.55; ctx.post.bloomThreshold = 1.0;
        }
        lk.updateWeather(t, camera, c.index === 2 ? 0.45 : 1);
        if (c.index === 2) ctx.post.dof = false; // top-down: keep everything sharp
      },
    };
  },
};

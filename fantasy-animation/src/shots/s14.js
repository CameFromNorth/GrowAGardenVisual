// s14 — "So she ran, until the lights of the city were gone."
// A: low tracking shot ahead of Elin as she runs toward/past camera down the lit, snowy street (tearful).
// B (cut on "lights"): behind her as she runs out through the town gate into the dark hills; the warm
//    lamps fall behind, the frame cools and darkens by "gone".
import * as THREE from 'three';
import { buildStreet, STREET } from '../kit/env_street.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { makeLantern, keepUpright } from '../kit/props.js';
import { ease, lerp, invLerp, aimAt, focusOn, V3, subCut, smoothstep, noise1, clamp } from '../kit/core.js';
import { breath } from '../kit/weather.js';
import { handheld } from '../kit/fx.js';

export default {
  id: 's14',
  build(ctx) {
    const scene = new THREE.Scene();
    const st = buildStreet(ctx, { scene, shadowCenter: [0, 0, 8], shadowRadius: 14 });
    const camera = new THREE.PerspectiveCamera(42, ctx.aspect, 0.1, 2000);
    const elin = makeCharacter('elin'); scene.add(elin.root);
    const lan = makeLantern({ light: false, size: 1.3, seed: 3 });
    elin.hand('R').add(lan.group);
    // soft cool key that travels with her face in the close part (moon is behind the camera in A)
    const faceFill = new THREE.PointLight(0xbfd0ff, 5, 6, 1.6); scene.add(faceFill);
    // warm rim from the town behind her (A)
    const rim = new THREE.PointLight(0xffa860, 14, 7, 1.6); scene.add(rim);
    const br = breath(ctx, { rate: 0.55, opacity: 0.45 }); scene.add(br.object);
    const cutB = 1.62; // just after "lights" starts (1.72)
    const SPEED_A = 4.4, SPEED_B = 5.0;
    const elinZ = (t) => (t < cutB ? 12.6 - SPEED_A * t : -37.6 - SPEED_B * (t - cutB));
    return {
      scene, camera,
      post: { exposure: 1.02, bloomStrength: 0.7, vignette: 0.45 },
      update(t, dur, ctx) {
        st.update(t);
        const z = elinZ(t);
        const x = STREET.pathX(z);
        const zd = elinZ(t + 0.05) - z, xd = STREET.pathX(z + zd) - x;
        elin.place(x, z, Math.atan2(xd, zd));
        const runT = t * 1.0;
        let p = Poses.run(runT, { speed: 2.55, amp: 1 });
        // lantern arm: hold it out a bit (less pumping), cloak flutter
        p.armR = [0.35 + Math.sin(runT * 2.55 * 6.283) * 0.35, 0.18, 0, 0.9];
        p.cape = 0.12 + noise1(t * 3, 4) * 0.05; p.capeCurl = 0.7; p.capeFlutter = 1.0; p.spineX = 0.16; p.capePhase = t * 13;
        p.headX = t < cutB ? -0.05 : -0.15;
        elin.setPose(p);
        elin.setExpression('tearful', t + 2, { look: [0.1, 0.1] });
        const sw = Math.sin(runT * 2.55 * 6.283 + 0.9);
        keepUpright(lan.group, sw * 0.45, Math.cos(runT * 2.55 * 6.283) * 0.18);
        lan.setGlow(0, t);
        st.setFootprintsBehind(z + 0.6);

        const head = elin.headWorld(V3());
        const c = subCut(t, dur, [0, cutB, dur], true);
        if (c.index === 0) {
          // A: camera ahead, low, backing slowly; she closes in. Town lights behind her.
          const k = c.t;
          const camZ = 2.6 - 0.55 * k;
          const pos = V3(0.95 - 0.25 * k, 0.95 + 0.08 * k, camZ).add(handheld(t, 0.05));
          // slight bounce with her footfalls as she nears (impact feel)
          pos.y += Math.abs(Math.sin(runT * 2.55 * 3.1416)) * 0.015 * smoothstep(0.6, 1.6, k);
          camera.fov = 42; camera.updateProjectionMatrix();
          aimAt(camera, pos, head, { sx: 0.5, sy: lerp(0.42, 0.38, k), roll: -0.03 + noise1(t * 0.8, 2) * 0.015 });
          faceFill.position.copy(head).add(V3(0.8, 0.5, -1.6)); faceFill.intensity = 5;
          rim.position.copy(head).add(V3(-0.9, 0.6, 1.3)); rim.intensity = 14;
          st.setShadowFocus([0, 0, z - 2], 14);
          ctx.post.exposure = 1.02;
        } else {
          // B: behind her, camera decelerates and rises as she runs out through the gate into the dark
          const k = c.t, kk = c.p;
          const camZ = -30.8 - 2.4 * ease.outQuad(kk);
          const pos = V3(-1.35 + 0.5 * kk, 1.05 + 0.9 * ease.inOutSine(kk), camZ).add(handheld(t, 0.035));
          camera.fov = lerp(44, 41, kk); camera.updateProjectionMatrix();
          // aim: blend from her head toward the arch centre, so the gate frames her as she runs out
          const arch = V3(0, 3.0, STREET.gateZ);
          const target = head.clone().lerp(arch, lerp(0.35, 0.7, smoothstep(0.2, 1, kk)));
          aimAt(camera, pos, target, { sx: 0.5, sy: 0.4, roll: 0.015 + noise1(t * 0.7, 5) * 0.012 });
          faceFill.position.copy(head).add(V3(0, 1.0, 1.5)); faceFill.intensity = 2.5 * (1 - smoothstep(0.4, 1, kk));
          rim.position.copy(head).add(V3(0.6, 0.8, 1.8)); rim.intensity = 10 * (1 - smoothstep(0.2, 0.8, kk));
          st.setShadowFocus([0, 0, STREET.gateZ + 2], 16);
          // "leaving the light": cool and darken toward the end
          const cool = smoothstep(0.35, 1.0, kk);
          st.setWarmth(lerp(1, 0.55, cool));
          ctx.post.exposure = lerp(1.0, 0.72, cool);
          ctx.post.saturation = lerp(1.12, 0.86, cool);
          ctx.post.shadowTint = [0.0, 0.01, lerp(0.06, 0.1, cool)];
          ctx.post.highlightTint = [lerp(0.04, -0.02, cool), 0.0, lerp(-0.02, 0.05, cool)];
          ctx.post.vignette = lerp(0.45, 0.62, cool);
          st.scene.fog.density = lerp(0.011, 0.02, cool);
        }
        if (c.index === 0) { st.setWarmth(1); st.scene.fog.density = 0.011; }
        if (c.index === 1) focusOn(camera, head);
        st.updateWeather(t, camera);
        br.update(t, elin);
      },
    };
  },
};

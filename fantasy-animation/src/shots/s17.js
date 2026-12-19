// s17 — "The lake split open, and swallowed her without a sound."
// A: on "split" the glowing ice shatters around Elin: gold flash from below, shards tilt and fly in slow
//    motion, ice chips burst; she drops into the hole. Heavy shake.
// B (cut on "swallowed"): below the ice, looking up — she falls toward camera, cloak streaming up, lantern
//    tumbling beside her, shards silhouetted against the bright jagged hole receding above.
// C (cut on "without"): alongside her in the dark shaft; she falls away from camera into blackness; the
//    light dies to near-black over the silent tail (so the cut to the cavern works).
import * as THREE from 'three';
import { buildLake } from '../kit/env_lake.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { kneelOverLantern } from '../kit/x_lake_elin.js';
import { makeShatter, tau, fallY } from '../kit/x_lake_shatter.js';
import { makeLantern } from '../kit/props.js';
import { ease, lerp, invLerp, aimAt, V3, subCut, smoothstep, noise1, clamp } from '../kit/core.js';
import { handheld, shake } from '../kit/fx.js';

const T_SPLIT = 0.6;

function fallPose(t, k = 1) {
  return {
    bodyRX: 0.5 * k + Math.sin(t * 0.9) * 0.05, bodyRZ: Math.sin(t * 0.7) * 0.12,
    spineX: 0.05, headX: -0.15,
    armL: [2.4 + Math.sin(t * 3.1) * 0.35, 0.6 + Math.sin(t * 2.3) * 0.25, Math.sin(t * 1.7) * 0.3, 0.3 + 0.3 * Math.sin(t * 2.7)],
    armR: [2.2 + Math.sin(t * 3.4 + 1) * 0.35, 0.75 + Math.sin(t * 2.0 + 2) * 0.25, Math.sin(t * 1.9 + 1) * 0.3, 0.4 + 0.3 * Math.sin(t * 3.1 + 1)],
    legL: [0.35 + Math.sin(t * 2.6) * 0.3, 0.15 + Math.sin(t * 1.3) * 0.1, 0.6 + 0.3 * Math.sin(t * 2.2)], legR: [-0.2 + Math.sin(t * 2.9 + 1) * 0.3, 0.15, 0.35 + 0.3 * Math.sin(t * 2.5 + 2)],
    cape: 0.5, capeUp: k, capeFlutter: 1.0, capePhase: t * 16, capeCurl: 1.0,
  };
}

export default {
  id: 's17',
  build(ctx) {
    const scene = new THREE.Scene();
    const lk = buildLake(ctx, { scene, shadowCenter: [0, 0, 0], shadowRadius: 6 });
    const sh = makeShatter(lk, { R: 3.4 }); scene.add(sh.group);
    const camera = new THREE.PerspectiveCamera(46, ctx.aspect, 0.05, 3000);
    const elin = makeCharacter('elin'); scene.add(elin.root);
    const lan = makeLantern({ light: false, size: 1.3, seed: 3 }); scene.add(lan.group);
    const key = new THREE.PointLight(0xc8d6ff, 3, 7, 1.6); scene.add(key);
    const cutB = 1.55, cutC = 2.95;
    lk.setCracks(1);
    return {
      scene, camera,
      post: { exposure: 1.05, bloomStrength: 0.8, bloomThreshold: 0.85, vignette: 0.5, saturation: 1.12 },
      update(t, dur, ctx) {
        const s = t - T_SPLIT, T = tau(s);
        // ice: full cracks, glow throbbing then gone as it breaks
        const pre = smoothstep(0, T_SPLIT, t);
        lk.setGlow(s < 0 ? 0.55 + 0.25 * pre + 0.1 * Math.sin(t * 20) : 1.1 * Math.exp(-s * 3));
        lk.setCracks(1);
        lk.update(t);
        const c = subCut(t, dur, [0, cutB, cutC, dur], true);
        // light in the shaft: fades out over C (to near-black for the tail)
        const light = c.index < 2 ? 1 : 1 - smoothstep(0.3, 1.4, c.t);
        sh.update(s, t, { light });

        // Elin: kneeling → falling
        const yE = fallY(s);
        const drift = Math.min(T, 3) * 0.12;
        elin.place(drift, drift * 0.4, Math.PI + T * 0.25, yE);
        const kf = smoothstep(0.05, 0.4, s);
        let p = Poses.mix(Poses.add(kneelOverLantern(t, 0.2, 2), { spineX: -0.1, headX: -0.1 }), fallPose(t, smoothstep(0.35, 1.3, s)), kf);
        if (s < 0.1) p = Poses.add(p, Poses.tremble(t, { amp: 2 }));
        elin.setPose(p);
        elin.setExpression(c.index === 2 && c.t > 0.5 ? 'x_closedSad' : 'scared', t, { look: [0, -0.6], blink: false });
        // lantern: rests on the ice, then tumbles down beside her
        const lu = Math.max(0, T - 0.05);
        const lb = V3(-lu * 0.45, 0.44 * 1.3 + 0.02 + 1.2 * lu - 0.5 * 9.8 * lu * lu, -0.52 + lu * 0.2);
        const near = V3(drift - 0.85 + 0.15 * Math.sin(t * 1.3), yE + 0.7 + 0.25 * Math.sin(t * 1.7), drift * 0.4 - 0.55);
        lan.group.position.copy(lb.lerp(near, smoothstep(0.5, 1.3, s)));
        lan.group.rotation.set(lu * 3.1, 0.5 + lu * 1.2, lu * 2.0);
        lan.setGlow(0, t);

        const head = elin.headWorld(V3());
        if (c.index === 0) {
          // A: low front-right three-quarter, ice at her feet; violent shake on the split
          const k = ease.inOutSine(c.p);
          const pos = V3(lerp(4.0, 4.4, k), lerp(2.4, 2.7, k), lerp(-3.4, -3.7, k));
          const amp = (s < 0 ? 0.03 + 0.04 * pre : 0.16 * Math.exp(-s * 1.5) + 0.03);
          const sk = shake(t, amp, 13, 4); pos.x += sk.x; pos.y += sk.y; pos.z += sk.z;
          camera.fov = 48; camera.updateProjectionMatrix();
          // keep framing on where she was so she visibly drops out of frame
          const tgt = V3(0, 0.95 + Math.max(yE, -1.2) * 0.35, 0);
          aimAt(camera, pos, tgt, { sx: 0.5, sy: 0.42, roll: sk.roll * 2 });
          key.position.copy(head).add(V3(1.0, 1.0, -1.4)); key.intensity = 2.5;
          lk.setShadowFocus([0, 0, 0], 6);
          ctx.post.bloomStrength = 0.6;
        } else if (c.index === 1) {
          // B: below and to the side, looking up past her to the hole
          const k = c.p;
          const pos = V3(lerp(1.5, 1.2, k), yE - lerp(4.2, 3.4, k), lerp(-1.9, -1.6, k)).add(handheld(t, 0.05));
          camera.fov = 62; camera.updateProjectionMatrix();
          aimAt(camera, pos, head, { sx: 0.5, sy: 0.42, roll: 0.05 + noise1(t, 3) * 0.03 });
          key.position.copy(head).add(V3(1.0, -0.6, -1.4)); key.intensity = 3.5;
        } else {
          // C: alongside her, she falls away below; light fades
          const k = c.p;
          const pos = V3(drift + 2.6, yE + 0.6 + 3.6 * ease.inQuad(k), drift * 0.4 - 3.4).add(handheld(t, 0.04));
          camera.fov = 64; camera.updateProjectionMatrix();
          aimAt(camera, pos, head, { sx: 0.45, sy: lerp(0.4, 0.5, k), roll: -0.06 });
          key.position.copy(head).add(V3(1.2, 1.4, -1.2)); key.intensity = 4 * light;
          ctx.post.fade = smoothstep(0.45, 1.0, k) * 0.94;
          ctx.post.exposure = lerp(1.05, 0.7, k);
        }
        lk.updateWeather(t, camera, c.index === 0 ? 1 : 0);
      },
    };
  },
};

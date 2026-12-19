// s15 — "On the frozen lake, she whispered the call one last time."
// A: huge wide from the south shore — tiny Elin walks out onto the glossy ice under the aurora and stars,
//    leaving a trail of footprints; slow crane up/forward.
// B (cut on "whispered"): medium-close, she kneels at K and bows over the unlit lantern, eyes closed,
//    lips moving, breath fogging in the cold; slow push-in.
import * as THREE from 'three';
import { buildLake, LAKE, terrainHeight } from '../kit/env_lake.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { kneelOverLantern, makeBreath } from '../kit/x_lake_elin.js';
import { makeLantern, keepUpright, pendulum } from '../kit/props.js';
import { ease, lerp, invLerp, aimAt, V3, subCut, smoothstep, noise1, clamp, glowTex, canvasTex } from '../kit/core.js';
import { handheld } from '../kit/fx.js';

export default {
  id: 's15',
  build(ctx) {
    const scene = new THREE.Scene();
    const lk = buildLake(ctx, { scene, shadowCenter: [0, 0, 0], shadowRadius: 10 });
    const camera = new THREE.PerspectiveCamera(55, ctx.aspect, 0.1, 3000);
    const elin = makeCharacter('elin'); scene.add(elin.root);
    const lan = makeLantern({ light: false, size: 1.3, seed: 3 });
    elin.hand('R').add(lan.group);
    const lanGround = makeLantern({ light: false, size: 1.3, seed: 3 });
    lanGround.group.position.set(0, 0.44 * 1.3 + 0.02, -0.52); lanGround.group.rotation.y = 0.5; scene.add(lanGround.group);
    // readable rim on the tiny figure + face key for the close-up
    const rim = new THREE.PointLight(0x9fe8ff, 0, 8, 1.6); scene.add(rim);
    const key = new THREE.PointLight(0xc8d6ff, 0, 7, 1.6); scene.add(key);
    const breath = makeBreath(scene, 3);
    // her long moon-shadow on the ice (the real shadow is lost on the dark glossy ice): soft dark decal
    const shTex = canvasTex('xs15shadow', 64, 256, (g, w, h) => { const gr = g.createLinearGradient(0, 0, 0, h); gr.addColorStop(0, 'rgba(0,0,0,0.85)'); gr.addColorStop(1, 'rgba(0,0,0,0)'); g.fillStyle = gr; g.beginPath(); g.ellipse(w / 2, h / 2, w / 2 - 2, h / 2 - 2, 0, 0, Math.PI * 2); g.fill(); }, { srgb: false });
    const shadowM = new THREE.MeshBasicMaterial({ map: shTex, transparent: true, depthWrite: false, color: 0x000000, opacity: 0.75, polygonOffset: true, polygonOffsetFactor: -3 });
    const shadow = new THREE.Mesh(new THREE.PlaneGeometry(0.55, 3.2), shadowM); shadow.rotation.x = -Math.PI / 2; shadow.renderOrder = 2; scene.add(shadow);
    const cutB = 2.12;
    return {
      scene, camera,
      post: { exposure: 1.08, bloomStrength: 0.75, bloomThreshold: 0.85, vignette: 0.42, saturation: 1.15 },
      update(t, dur, ctx) {
        lk.update(t);
        const c = subCut(t, dur, [0, cutB, dur], true);
        if (c.index === 0) {
          // ---- A: wide, she walks out from the shore
          const z = lk.shoreZ - 5.0 - 1.15 * t;
          const P = lk.walkPath(z);
          elin.place(P.x, P.z, Math.PI + 0.06);
          let p = Poses.over(Poses.walk(t, { speed: 1.45, amp: 0.8 }), Poses.holdLantern(t, { height: 'low' }));
          p.headX = 0.25; p.spineX = 0.12;
          elin.setPose(p); elin.setExpression('sad', t);
          keepUpright(lan.group, pendulum(t, 0.18, 1.45), pendulum(t, 0.05, 0.7, 1));
          lan.group.visible = true; lanGround.group.visible = false; lan.setGlow(0, t);
          lk.setWalkPrintsBehind(z + 0.4);
          const k = ease.inOutSine(c.p);
          const pos = V3(lerp(4.5, 3.2, k), lerp(7.6, 9.2, k), lk.shoreZ + lerp(25, 22.5, k)).add(handheld(t, 0.05));
          camera.fov = 56; camera.updateProjectionMatrix();
          aimAt(camera, pos, elin.headWorld(V3()), { sx: lerp(0.47, 0.5, k), sy: lerp(0.8, 0.78, k), roll: 0.0 });
          rim.position.copy(elin.headWorld(V3())).add(V3(0.2, 1.9, -0.9)); rim.intensity = 34;
          shadow.visible = true; shadow.position.set(P.x + 0.35, 0.006, P.z + 1.65); shadow.rotation.z = -0.22;
          key.intensity = 0;
          lk.setShadowFocus([P.x, 0, P.z], 14);
          breath(V3(0, -100, 0), V3(0, 0, 1), t, { on: 0 });
        } else {
          // ---- B: kneeling at K, whispering over the lantern
          const tb = c.t;
          elin.place(0, 0, Math.PI); // facing -Z (north), toward the lantern
          const bowAmt = smoothstep(0, 1.6, tb) * 0.45 + 0.2;
          elin.setPose(kneelOverLantern(t, bowAmt, 2));
          // lips moving: alternate mouth shapes on the narration syllables
          const syl = Math.floor(tb * 7.5);
          const talking = tb > 0.05 && tb < 2.05;
          const ex = talking ? (syl % 3 === 0 ? 'x_whisperO' : syl % 3 === 1 ? 'x_whisperS' : 'x_closedSad') : 'x_closedSad';
          elin.setExpression(ex, t, { blink: false });
          lan.group.visible = false; lanGround.group.visible = true; lanGround.setGlow(0, t); shadow.visible = false;
          lk.setWalkPrints(lk.walkSteps.length);
          // camera: front 3/4, low, slow push-in; background = shore, pines, far town lights
          const k = ease.inOutSine(c.p);
          const ang = lerp(-0.62, -0.48, k);
          const dist = lerp(3.5, 3.05, k);
          const head = elin.headWorld(V3());
          const pos = V3(Math.sin(ang) * dist, lerp(0.42, 0.38, k), -0.3 - Math.cos(ang) * dist).add(handheld(t, 0.018));
          camera.fov = 40; camera.updateProjectionMatrix();
          aimAt(camera, pos, head, { sx: 0.5, sy: 0.36, roll: -0.02 });
          key.position.copy(head).add(V3(-0.9, 0.9, -1.4)); key.intensity = 4.5;
          rim.position.copy(head).add(V3(0.7, 0.7, 1.2)); rim.intensity = 5;
          lk.setShadowFocus([0, 0, 0], 4);
          // breath puffs from the mouth, forward (toward -Z) and slightly down toward the lantern
          const face = elin.faceWorld(V3());
          breath(face.add(V3(0, -0.12, 0)), V3(0, -0.35, -1).normalize(), tb + 0.3, { on: 1, period: 0.85, size: 0.22 });
        }
        lk.updateWeather(t, camera);
      },
    };
  },
};

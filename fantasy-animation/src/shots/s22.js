// s22 — "It had been chained down here for a thousand years."
// A: wide low reveal — the colossal head and coiled neck bound by chains whose runes flare gold on
//    "chained"; Elin tiny before it, her lantern blazing; the head begins to lower.
// B: closer side profile — Elin slowly reaches out; the snout descends until her hand nearly touches
//    it; a soft exhale of glowing mist ("years") stirs her cloak. Awe, warm gold over cold blue.
import * as THREE from 'three';
import { buildCavern } from '../kit/env_cavern.js';
import { breath } from '../kit/weather.js';
import { makeDragon } from '../kit/dragon.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { makeLantern, keepUpright, pendulum } from '../kit/props.js';
import { ease, lerp, invLerp, clamp, aimAt, V3, smoothstep, subCut, keyframes } from '../kit/core.js';
import { handheld, makeParticles } from '../kit/fx.js';
import { taperTube, chainTransforms, buildChainMeshes, sagCurve } from '../kit/x_cavern_util.js';

const CUT = 1.98;
const YAW = 0.95; // dragon group yaw: snout points toward Elin from the front-left
const HY = 0.62;
const KB = { x: 4.4, y: 1.25, z: -2.9, fov: 56, sy: 0.45, sx: 0.34, warm: 15 };
const KA = { x: 4.5, y: 2.0, z: 15, fov: 64, sy: 0.8, sx: 0.76, key: 1600, rim: 300 }; // in the wide, the head turns toward camera (3/4 front)

export default {
  id: 's22',
  build(ctx) {
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(50, ctx.aspect, 0.1, 3000);
    const dr = makeDragon(ctx, { lightPower: 0.8 });
    // place: with the head fully lowered, the snout tip ends ~1.9 m in front of Elin's hand
    dr.group.rotation.y = YAW; dr.update(0, { headLower: 1 });
    // the front of the snout (nostril level) ends just beyond Elin's reaching hand
    const FY = Math.PI - 0.45, fdir = V3(Math.sin(FY), 0, Math.cos(FY));
    const want = fdir.clone().multiplyScalar(1.55).add(V3(0, 1.75, 0));
    let tip = dr.headLocalToWorld(V3(0, 1.2, 40.2));
    dr.group.position.set(want.x - tip.x, 6.3, want.z - tip.z);
    dr.group.updateMatrixWorld(true);
    tip = dr.headLocalToWorld(V3(0, 1.2, 40.2));
    dr.group.position.y += clamp(want.y - tip.y, -3, 3);
    dr.group.updateMatrixWorld(true);
    const hub = dr.group.localToWorld(dr.neckCurve.getPointAt(0.38).clone());
    const cav = buildCavern(ctx, { scene, debris: false, heroChain: false, dragonZone: true, hub, shaftRay: 0.15, crystalLights: 3, crystalExclude: [{ x: 0, z: 2, r: 7 }, { x: -50, z: 24, r: 9 }, { x: -38, z: 14, r: 9 }, { x: -26, z: 5, r: 8 }, { x: 10, z: -6, r: 3.5 }, { x: 3.5, z: -13, r: 3.5 }, { x: -5.5, z: -2.5, r: 3 }, { x: -9, z: -9, r: 3.5 }, { x: -13, z: 3, r: 4.5 }, { x: -6, z: 13, r: 3 }, { x: -3, z: 7, r: 2.5 }, { x: 6.5, z: 4.5, r: 3 }, { x: 14, z: 10, r: 5 }] });
    scene.add(dr.group);
    dr.setTetherAnchors([dr.group.localToWorld(V3(40, -8, 30)), dr.group.localToWorld(V3(-40, -8, 34))]);
    // ---- cut A: the head is lifted on a thick neck that recedes into the fog to a shoulder mass
    const LIFT = 11;
    dr.update(0, { headLift: LIFT, headYaw: HY, headPitch: 0.08, headLower: 0.07 });
    const P0 = dr.head.getWorldPosition(V3());
    const back = dr.head.localToWorld(V3(0, 0, -1)).sub(P0).setY(0).normalize();
    const nc = new THREE.CatmullRomCurve3([P0.clone().addScaledVector(back, 1).add(V3(0, -1, 0)), P0.clone().addScaledVector(back, 14).add(V3(0, -1.5, 0)),
      P0.clone().addScaledVector(back, 32).add(V3(0, -7, 0)), P0.clone().addScaledVector(back, 55).add(V3(0, -12, 4)), P0.clone().addScaledVector(back, 80).add(V3(0, -14, 10))]);
    const liftNeck = new THREE.Group(); scene.add(liftNeck);
    liftNeck.add(new THREE.Mesh(taperTube(nc, (u) => lerp(8.5, 16, smoothstep(0, 0.85, u)), { steps: 40, radial: 16, uRepeat: 5, vRepeat: 3, capStart: false }), dr.mats.skin[2]));
    for (let k = 0; k < 13; k++) {
      const u = 0.05 + k * 0.07, Pn = nc.getPointAt(u), Tn = nc.getTangentAt(u);
      const rr = lerp(8.5, 16, smoothstep(0, 0.85, u));
      const sp = new THREE.Mesh(new THREE.ConeGeometry(1.4 + u * 1.6, 6 + u * 5 + (k % 2) * 2, 5), dr.mats.horn);
      sp.position.copy(Pn).add(V3(0, rr + 1.5, 0)); sp.quaternion.setFromUnitVectors(V3(0, 1, 0), V3(0, 1, 0).addScaledVector(Tn, -0.8).normalize());
      liftNeck.add(sp);
    }
    const shoulder = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14), dr.mats.skin[3]); shoulder.scale.set(30, 20, 26);
    shoulder.position.copy(nc.getPointAt(1)).add(V3(0, 2, 0)); liftNeck.add(shoulder);
    // chains from the lifted neck down to anchors in the floor/walls
    { const cm = dr.mats.chain; const lists = [];
      for (const [u, side] of [[0.2, 1], [0.2, -1], [0.45, 1]]) {
        const a0 = nc.getPointAt(u), Tn = nc.getTangentAt(u), sdir = V3(-Tn.z, 0, Tn.x).normalize().multiplyScalar(side);
        const b0 = a0.clone().addScaledVector(sdir, 40).setY(-2);
        lists.push(chainTransforms(sagCurve(a0.clone().addScaledVector(sdir, 9), b0, 8, 12), { scale: 0.9, seed: 50 + u * 10 + side }));
      }
      liftNeck.add(buildChainMeshes(lists, cm, { scale: 0.9, runeEvery: 3 }).group);
    }
    const rimGold = new THREE.PointLight(0xffb050, 0, 120, 1.0); rimGold.position.copy(nc.getPointAt(0.35)).add(V3(0, 30, 0)).addScaledVector(back, 10); scene.add(rimGold);
    // gold key from the eye that faces the camera (casts Elin's long shadow toward us)
    const eyeKey = new THREE.SpotLight(0xffb048, 0, 0, 0.5, 0.7, 1.6); eyeKey.castShadow = true; eyeKey.shadow.mapSize.set(1024, 1024); eyeKey.shadow.bias = -0.0005;
    scene.add(eyeKey, eyeKey.target);
    const elin = makeCharacter('elin'); elin.place(0, 0, FY, cav.groundY(0, 0)); scene.add(elin.root);
    elin.root.traverse((m) => { if (m.isMesh) m.castShadow = true; });
    const lan = makeLantern({ light: true, size: 1.35, seed: 4, range: 6, power: 1.8 }); elin.hand('R').add(lan.group);
    const gold = makeParticles({ kind: 'dust', count: 300, seed: 78, center: [-4, 6, -10], box: [30, 14, 26], colors: [0xffc060, 0xffa030, 0xffe0a0], size: 0.08, amp: 1.3, intensity: 3, opacity: 0.8 });
    scene.add(gold.points);
    // warm light from the eye side onto the snout & Elin (its own glow), cool rim from behind
    const warm = new THREE.PointLight(0xffa848, 0, 40, 1.4); scene.add(warm);
    const sideKey = new THREE.PointLight(0xffb060, 0, 80, 1.2); sideKey.position.set(-34, 18, 4); scene.add(sideKey);
    const cool = new THREE.PointLight(0x6a9cff, 30, 30, 1.4); cool.position.set(6, 6, 8); scene.add(cool);
    const br = breath(ctx, { rate: 0.32, opacity: 0.38 }); scene.add(br.object);
    return {
      scene, camera,
      post: { exposure: 1.05, bloomStrength: 0.8, bloomRadius: 0.6, bloomThreshold: 0.88, vignette: 0.5, saturation: 1.15 },
      update(t, dur, ctx) { this._update(t, dur, ctx); cav.updateAir(t, camera); br.update(t, elin); },
      _update(t, dur, ctx) {
        const c = subCut(t, dur, [0, CUT, dur], true);
        // head: towering (raised) in A, lowering through B; near-touch reached at ~3.1 s and held
        const lower = c.index === 0 ? 0.15 * ease.inOutSine(c.p) : lerp(0.3, 1, ease.inOutSine(invLerp(CUT, 3.1, t)));
        const raise = c.index === 0 ? lerp(-0.12, -0.05, ease.inOutSine(c.p)) : lerp(0.18, 0, ease.inOutSine(invLerp(CUT, 3.1, t)));
        const runes = smoothstep(0.75, 1.15, t) * (0.75 + 0.25 * Math.sin(t * 5));
        const headW = elin.headWorld(V3());
        dr.update(t, { eyeOpen: 1, pupil: lerp(0.12, 0.3, lower), look: headW, headLower: lower, headPitch: -raise, headLift: c.index === 0 ? LIFT + 0.6 - 1.2 * ease.inOutSine(c.p) : 0, headYaw: c.index === 0 ? HY : 0, runeGlow: runes, scaleGlow: c.index === 0 ? 0.34 : 0.32, mistT: t - 2.45, mist: 1, saccade: 0.5, glow: 0.95 });
        cav.update(t, { ambient: c.index === 0 ? 0.5 : 0.35, crystal: 0.9, shaft: 0.25, dust: 0.5, runeGlow: runes * 0.8 });
        gold.update(t);
        const eyeP = dr.eyeWorld(V3());
        // Elin: reaches out slowly with her right hand (lantern in her left); exhale stirs the cloak
        const reach = ease.inOutSine(invLerp(1.2, 3.0, t));
        const gust = smoothstep(2.6, 2.95, t) * (1 - smoothstep(3.3, 3.73, t) * 0.4);
        elin.root.rotation.y = c.index === 0 ? FY : 2.42;
        let p = Poses.over(Poses.idle(t, { seed: 8, amp: 0.4 }), Poses.holdLantern(t, { hand: 'R', height: c.index === 0 ? 'chest' : 'low' }));
        p = Poses.over(p, { armL: [lerp(0.1, 1.85, reach), lerp(0.05, -0.1, reach), 0, lerp(0.2, 0.08, reach)], spineX: 0.04 * reach, cape: 0.1 + gust * 0.6, capeCurl: gust * 0.3, capeFlutter: gust * 0.22, capePhase: t * 12 });
        elin.setPose(p);
        elin.lookAt(c.index === 0 ? dr.snoutWorld(V3()).lerp(eyeP, 0.5) : dr.snoutWorld(V3()), c.index === 0 ? 0.9 : 0.45);
        elin.setExpression(t < 2.5 ? 'awe' : 'happy', t, { look: [0, -0.7] });
        keepUpright(lan.group, pendulum(t, 0.04, 0.8), pendulum(t, 0.03, 0.7, 1)); lan.setGlow(c.index === 0 ? 1.3 : 1.0, t);
        if (c.index === 0) {
          sideKey.intensity = 0; warm.intensity = 260; warm.position.set(-3, 7, -5);
          liftNeck.visible = true; dr.body.visible = false; rimGold.intensity = KA.rim;
          const k = ease.inOutSine(c.p);
          const pos = V3(lerp(KA.x, KA.x - 0.3, k), lerp(KA.y, KA.y + 0.2, k), lerp(KA.z, KA.z - 1.2, k)).add(handheld(t, 0.035));
          camera.fov = KA.fov; camera.updateProjectionMatrix();
          aimAt(camera, pos, headW, { sy: KA.sy, sx: KA.sx });
          ctx.post.dof = false;
          // gold key from whichever eye faces the camera
          const e0 = dr.eyes[0].eg.getWorldPosition(V3()), e1 = dr.eyes[1].eg.getWorldPosition(V3());
          const ev = e0.distanceTo(pos) < e1.distanceTo(pos) ? e0 : e1;
          eyeKey.position.copy(ev).lerp(headW, 0.12); eyeKey.target.position.copy(headW).setY(0); eyeKey.intensity = KA.key;
        } else {
          liftNeck.visible = false; dr.body.visible = true; rimGold.intensity = 0; eyeKey.intensity = 0;
          sideKey.intensity = 0; warm.intensity = KB.warm; warm.position.set(1.6, 2.4, -1.4);
          const k = ease.inOutSine(c.p);
          const pos = V3(lerp(KB.x, KB.x - 0.2, k), lerp(KB.y, KB.y + 0.1, k), lerp(KB.z, KB.z + 0.4, k)).add(handheld(t, 0.012));
          camera.fov = KB.fov; camera.updateProjectionMatrix();
          aimAt(camera, pos, headW, { sy: KB.sy, sx: KB.sx, roll: 0.02 });
          ctx.post.dof = { ...(ctx.post.dof || {}), aperture: 1.5, near: true };
        }
      },
    };
  },
};

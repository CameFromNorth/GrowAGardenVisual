// s19 — "Chains thicker than towers ran off into the dark."
// A: Elin, in profile, lays her hand on the rounded end of one colossal standing link (side-lit rust,
//    cool rim) — a link several times her height.
// B: the camera flies along the chain as it rises into the dark: a line of huge rim-lit links receding,
//    crystals along the way, other chains converging from the sides on one point — ending on a dim
//    ridge of gold-edged scales slowly breathing.
import * as THREE from 'three';
import { buildCavern } from '../kit/env_cavern.js';
import { breath } from '../kit/weather.js';
import { scaleTex, scaleNorm, scaleEmis, taperTube } from '../kit/x_cavern_util.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { makeLantern, keepUpright, pendulum } from '../kit/props.js';
import { ease, lerp, invLerp, clamp, aimAt, V3, smoothstep, subCut } from '../kit/core.js';
import { handheld } from '../kit/fx.js';

const CUT = 1.55;
const reachPose = (r) => ({ armL: [lerp(0.1, 0.55, r), lerp(0.05, 1.45, r), 0, lerp(0.2, 0.12, r)], spineX: 0.03 * r, spineZ: -0.06 * r, headX: lerp(0.0, -0.3, r), headY: 0.35 * r }); // "ran" at 1.59
const HUB = new THREE.Vector3(14, 16, -128);

export default {
  id: 's19',
  build(ctx) {
    const scene = new THREE.Scene();
    const cav = buildCavern(ctx, { scene, hub: HUB, dragonZone: false, extraPillars: [[-26, -40, 7], [36, -70, 9]], shaftRay: 0.5 });
    const camera = new THREE.PerspectiveCamera(48, ctx.aspect, 0.1, 3000);
    // the colossal shape the chains converge on: a ridge of gold-edged scales with spines
    const rep = (tx, a, b) => { const c = tx.clone(); c.needsUpdate = true; c.wrapS = c.wrapT = THREE.RepeatWrapping; c.repeat.set(a, b); return c; };
    const massM = new THREE.MeshStandardMaterial({ map: rep(scaleTex(), 8, 3), normalMap: rep(scaleNorm(), 8, 3), emissive: 0xffa848, emissiveMap: rep(scaleEmis(), 8, 3), emissiveIntensity: 0.0, roughness: 0.5, metalness: 0.35, flatShading: true });
    const ridgeCurve = new THREE.CatmullRomCurve3([V3(-80, -6, -190), V3(-36, 8, -182), V3(14, 12, -176), V3(64, 6, -190), V3(100, -4, -215)]);
    const ridge = new THREE.Group(); scene.add(ridge);
    ridge.add(new THREE.Mesh(taperTube(ridgeCurve, (s) => 13 + 5 * Math.sin(s * Math.PI), { steps: 40, radial: 14, squash: () => [1, 0.85] }), massM));
    const spineM = new THREE.MeshStandardMaterial({ color: 0x8c8068, roughness: 0.55, flatShading: true, emissive: 0xffa040, emissiveIntensity: 0 });
    for (let k = 0; k < 14; k++) {
      const s = 0.08 + k * 0.064, P = ridgeCurve.getPointAt(s), rr = (13 + 5 * Math.sin(s * Math.PI)) * 0.85;
      const sp = new THREE.Mesh(new THREE.ConeGeometry(1.6, 7 + (k % 2) * 2.5, 5), spineM); sp.position.copy(P).add(V3(0, rr + 2.5, 0)); sp.rotation.z = -0.25; ridge.add(sp);
    }
    // Elin at the anchor-side end of the touch link, in profile, hand on the link
    const tl = cav.hero.touchLink, L = tl.pos.clone(), dims = cav.hero.dims;
    const T = V3(1, 0, 0).applyQuaternion(tl.quat); T.y = 0; T.normalize();
    const endDir = T.z > 0 ? T.clone() : T.clone().negate();             // toward +Z (the anchor side)
    const ex = L.x - dims.rb - 0.75, ez = L.z + 1.4;
    const elin = makeCharacter('elin'); scene.add(elin.root);
    elin.place(ex, ez, -0.55, cav.groundY(ex, ez));
    elin.root.traverse((m) => { if (m.isMesh) m.castShadow = true; });
    const lan = makeLantern({ light: false, size: 1.35, seed: 4 }); elin.hand('R').add(lan.group);
    // slide her so that, at full reach, her left hand rests on the link's surface
    elin.setPose(Poses.over(Poses.idle(1.5, { seed: 5, amp: 0.5 }), reachPose(1)));
    { const hw = elin.hand('L').getWorldPosition(V3()); elin.root.position.x += (L.x - dims.rb - 0.08) - hw.x; }
    const side = V3(endDir.z, 0, -endDir.x); if (side.x > 0) side.negate();   // perpendicular, toward -X
    // lights: cool key from the camera side & above, rim from behind the link, face fill
    const key = new THREE.PointLight(0xa8c4ff, 160, 40, 1.3); key.position.copy(L).addScaledVector(side, 7).add(V3(0, 10, 0)).addScaledVector(endDir, -6); scene.add(key);
    const rim = new THREE.PointLight(0x7ab0ff, 220, 40, 1.3); rim.position.copy(L).addScaledVector(side, -7).add(V3(0, 7, 0)); scene.add(rim);
    const fill = new THREE.PointLight(0xc8d8ff, 3, 8, 1.6); fill.position.set(ex, 2.2, ez).addScaledVector(side, 2.2).addScaledVector(endDir, -0.6); scene.add(fill);
    const travel = new THREE.PointLight(0x9fbcff, 0, 80, 1.1); scene.add(travel);
    const curve = cav.hero.curve;
    let u0 = 0, best = 1e9;
    for (let i = 0; i <= 200; i++) { const d = curve.getPointAt(i / 200).distanceTo(L); if (d < best) { best = d; u0 = i / 200; } }
    const br = breath(ctx, { rate: 0.32, opacity: 0.38 }); scene.add(br.object);
    return {
      scene, camera,
      post: { exposure: 1.15, bloomStrength: 0.75, bloomRadius: 0.55, bloomThreshold: 0.85, vignette: 0.45 },
      update(t, dur, ctx) { this._update(t, dur, ctx); cav.updateAir(t, camera); br.update(t, elin); },
      _update(t, dur, ctx) {
        const c = subCut(t, dur, [0, CUT, dur], true);
        cav.update(t, { runeGlow: 0.02, ambient: 1.15, crystal: c.index === 0 ? 0.6 : 1.2 });
        const br = Math.sin(t * 1.4);
        ridge.position.y = br * 0.8; ridge.scale.y = 1 + br * 0.015;
        massM.emissiveIntensity = 1.1 * smoothstep(1.9, 3.0, t);
        const reach = ease.inOutCubic(invLerp(0.05, 0.8, t));
        let p = Poses.over(Poses.idle(t, { seed: 5, amp: 0.5 }), Poses.holdLantern(t, { hand: 'R', height: 'low' }));
        p = Poses.over(p, reachPose(reach));
        elin.setPose(p);
        elin.setExpression(reach > 0.55 ? 'awe' : 'scared', t, { look: [0, -0.9] });
        keepUpright(lan.group, pendulum(t, 0.04, 0.8), pendulum(t, 0.03, 0.7, 1)); lan.setGlow(0, t);
        if (c.index === 0) {
          const k = ease.inOutSine(c.p);
          const head = elin.headWorld(V3());
          const pos = head.clone().add(V3(lerp(-3.0, -2.6, k), 0, lerp(4.6, 4.0, k))); pos.y = lerp(0.25, 0.4, k);
          pos.add(handheld(t, 0.02));
          camera.fov = 64; camera.updateProjectionMatrix();
          travel.intensity = 0;
          aimAt(camera, pos, head, { sy: 0.79, sx: 0.4, roll: 0.02 });
        } else {
          const k = ease.inOutCubic(c.p);
          const u = lerp(u0 - 0.02, 0.62, k);
          const P = curve.getPointAt(Math.min(0.99, u));
          const ahead = curve.getPointAt(Math.min(1, u + 0.2)).lerp(HUB, smoothstep(0.3, 1, k));
          const pos = P.clone().add(V3(-12, 7 + 8 * k, 8)).add(handheld(t, 0.08));
          camera.fov = lerp(54, 46, k); camera.updateProjectionMatrix();
          travel.position.copy(pos).add(V3(5, 4, -10)); travel.intensity = 600;
          aimAt(camera, pos, ahead, { sy: lerp(0.5, 0.45, k), sx: 0.55, roll: lerp(-0.05, 0.03, k) });
          ctx.post.dof = { ...(ctx.post.dof || {}), aperture: 1.6, focus: camera.position.distanceTo(P) };
        }
      },
    };
  },
};

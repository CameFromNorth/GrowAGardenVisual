// s07 — "Then came Elin, the girl who swept the temple floors."
// A (0 – 2.12 s): Elin steps out of the crowd toward the dais, clutching her dark lantern, small and
//   nervous; camera backs away in front of her; the rich kids in the front row glance sideways and smirk.
// B (2.12 s – end, on "swept"): insert — Elin sweeping the temple steps at dusk (warm low sun, dust).
import * as THREE from 'three';
import { buildSquare } from '../kit/env_square.js';
import { Poses } from '../kit/character.js';
import { makeBroom, keepUpright, pendulum } from '../kit/props.js';
import { ease, lerp, invLerp, aimAt, V3, smoothstep, subCut, clamp } from '../kit/core.js';
import { handheld, makeParticles } from '../kit/fx.js';
import { buildCeremonyCast, shiver, breathe, SPOTS } from '../kit/x_ceremony_common.js';

const CUT = 2.12;
// temple steps (world): step i top at y = 0.28 (i+1), centre z = -30.3 - i
const STEP = { y: 0.56, z: -31.3 };

export default {
  id: 's07',
  build(ctx) {
    const scene = new THREE.Scene();
    const sq = buildSquare(ctx, { scene, shadowCenter: [0, 0, 8], shadowRadius: 14 });
    const camera = new THREE.PerspectiveCamera(46, ctx.aspect, 0.1, 2000);
    const cast = buildCeremonyCast(ctx, sq, scene, { owners: true, beasts: true, crowd: { count: 38 } });
    const { elin, lantern, rich, crowd } = cast;
    sq.lights.warmR.visible = false;
    // soft key on Elin's face while she walks toward the tree (from the dais side)
    const key = new THREE.PointLight(0xffd2a0, 9, 8, 1.6); scene.add(key);

    // ---- insert set: broom + dust; dusk lighting is applied per frame on the square's own lights
    const broom = makeBroom(); scene.add(broom); broom.visible = false;
    const _hp = V3(), _dir = V3(), _up = V3(0, 1, 0);
    const dust = makeParticles({ kind: 'dust', count: 70, seed: 17, center: [3.2, STEP.y + 0.35, STEP.z + 0.5], box: [2.4, 0.7, 1.2], colors: [0xffd9a0, 0xffc890], size: 0.035, amp: 0.35, intensity: 1.6, opacity: 0.0 });
    scene.add(dust.points);
    const sunPos = V3();
    
    const dusk = { bg: new THREE.Color(0x8a5a5a), fog: new THREE.Color(0x7a5560) };
    const moonCol = sq.lights.moon.color.clone(), hemiSky = sq.lights.hemi.color.clone(), hemiGround = sq.lights.hemi.groundColor.clone();
    const base = { moon: sq.lights.moon.intensity, hemi: sq.lights.hemi.intensity, warmL: sq.lights.warmL.intensity, templeL: sq.lights.templeL.intensity, fog: scene.fog.density, bg: scene.background.clone(), fogC: scene.fog.color.clone() };

    return {
      scene, camera,
      post: { exposure: 1.0, bloomStrength: 0.55, vignette: 0.5 },
      update(t, dur, ctx) {
        sq.update(t);
        const c = subCut(t, dur, [0, CUT, dur], true);
        const insert = c.index === 1;
        broom.visible = insert; // geometry only (no light) – cheap to toggle
        cast.lantern.group.visible = !insert;
        L(insert);
        if (!insert) shotA(t); else shotB(c.t, c.dur);
      },
    };

    function L(insert) {
      const l = sq.lights;
      if (insert) {
        scene.background = dusk.bg; scene.fog.color.copy(dusk.fog); scene.fog.density = 0.012;
        l.moon.color.set(0xffb070); l.moon.intensity = 1.7;
        sunPos.set(0, 0, STEP.z).add(V3(-0.78, 0.3, 0.55).multiplyScalar(60));
        l.moon.position.copy(sunPos); l.moon.target.position.set(0, 0, STEP.z); l.moon.target.updateMatrixWorld();
        const sc = l.moon.shadow.camera; sc.left = -9; sc.right = 9; sc.top = 9; sc.bottom = -9; sc.updateProjectionMatrix();
        l.hemi.color.set(0xffc7a8); l.hemi.groundColor.set(0x5a3a3a); l.hemi.intensity = 0.55;
        l.treeTeal.intensity = 0; l.treeGold.intensity = 0; l.warmL.intensity = 0; l.templeL.intensity = 60;
        key.intensity = 0;
        sq.fx.forEach((f) => { f.opacity = 0; });
        dust.opacity = 1;
      } else {
        scene.background = base.bg; scene.fog.color.copy(base.fogC); scene.fog.density = base.fog;
        l.moon.color.copy(moonCol); l.moon.intensity = base.moon;
        l.warmL.intensity = base.warmL; l.templeL.intensity = base.templeL; key.intensity = 9;
        sq.setShadowFocus([0, 0, 8], 14);
        l.hemi.color.copy(hemiSky); l.hemi.groundColor.copy(hemiGround); l.hemi.intensity = base.hemi;
        sq.fx.forEach((f) => { f.opacity = 1; });
        dust.opacity = 0;
      }
    }

    function shotA(t) {
      const dT = sq.daisTop;
      // --- Elin: nervous walk out of the crowd toward the dais
      const k = ease.inOutSine(invLerp(0.0, CUT + 0.4, t));
      const z = lerp(12.3, 9.5, k), x = lerp(-0.1, 0.05, k);
      elin.place(x, z, Math.PI + Math.sin(t * 1.3) * 0.05, 0);
      let p = Poses.walk(t, { speed: 1.25, amp: 0.55 });
      p = Poses.over(p, Poses.clutch(t, { amount: 1 }));
      p = Poses.add(p, shiver(t, { amp: 0.45 }));
      p = Poses.add(p, breathe(t, 1.6, 0.5));
      p.headX = 0.18 - smoothstep(0.9, 1.4, t) * 0.26 + Math.sin(t * 1.7) * 0.02; // eyes down, then up at the dais
      p.spineX = (p.spineX || 0) + 0.06;
      elin.setPose(p);
      const lookUp = smoothstep(0.9, 1.4, t);
      elin.setExpression('nervous', t, { look: [lookUp > 0.5 ? 0.5 : 0, lookUp > 0.5 ? -0.5 : 0.5] });
      keepUpright(lantern.group, pendulum(t, 0.06, 1.25), pendulum(t, 0.04, 0.9, 1));
      lantern.setGlow(0, t);

      // --- rich kids: watch the dais, then glance sideways at her and smirk as she passes
      const eh = elin.headWorld(V3());
      rich.forEach((r, i) => {
        const g = smoothstep(0.35 + i * 0.18, 0.75 + i * 0.18, t);
        let rp = Poses.idle(t, { seed: 20 + i });
        if (i === 1) rp = Poses.over(rp, { armL: [0.5, -0.1, -0.9, 1.6], armR: [0.5, -0.1, -0.9, 1.6] }); // arms folded
        if (i === 0) rp = Poses.over(rp, { armR: [0.55, -0.12, -0.8, 1.5] }); // hand over mouth-ish (snicker)
        rp.spineY = (rp.spineY || 0) + g * (r.root.position.x < x ? 0.25 : -0.25);
        r.setPose(rp);
        r.lookAt(V3(0, 1.6, 4.5), 0.6 * (1 - g));
        r.lookAt(eh, g * 0.95);
        const ex = g > 0.5 ? (i === 1 ? 'sneer' : 'smirk') : 'neutral';
        const look = g > 0.5 ? [r.root.position.x < x ? 1 : -1, 0] : [0, 0];
        r.setExpression(ex, t + i * 0.9, { look });
      });
      cast.updateOwners(t, { smirk: 0.3 });
      crowd.update(t, { mode: 'watch', look: [eh.x, eh.y, eh.z] });

      // --- camera: walks backward in front of her, low-ish, slight angle; face ~40 %
      key.position.set(x + 0.8, 2.6, z - 2.2);
      const cpos = V3(lerp(0.4, 0.15, k), 2.05, lerp(5.9, 5.3, k)).add(handheld(t, 0.03));
      aimAt(camera, cpos, eh.clone().add(V3(0, -0.2, 0)), { sx: 0.5, sy: 0.4 });
      camera.fov = 36; camera.updateProjectionMatrix();
    }

    function shotB(t, d) {
      // Elin sweeping on the second temple step, sideways to camera, warm dusk light
      elin.place(3.0, STEP.z, -0.55, STEP.y);
      const s = Math.sin(t * 1.75 * Math.PI * 2);
      const p = Poses.idle(t, { seed: 3, amp: 0.4 });
      p.spineX = 0.28; p.spineY = s * 0.16; p.headX = 0.3; p.headY = -s * 0.05;
      p.armR = [0.45 + s * 0.15, 0.25, 0, 0.3];
      p.armL = [0.95 + s * 0.12, -0.25, -0.9, 0.9];
      p.legL = [0.12, 0.08, 0.05]; p.legR = [-0.12, 0.06, 0.12];
      p.bodyY = -0.02;
      elin.setPose(p);
      elin.setExpression(t < 1.0 ? 'neutral' : 'sad', t + 3, { look: [0, 0.8] });
      // broom along the forearm, bristles brushing the step
      elin.root.updateMatrixWorld(true);
      elin.hand('R').getWorldPosition(_hp);
      const yaw = elin.root.rotation.y;
      const fwd = 0.42 + s * 0.3, right = 0.5;
      const tgt = V3(_hp.x + Math.sin(yaw) * fwd - Math.cos(yaw) * right, STEP.y + 0.02, _hp.z + Math.cos(yaw) * fwd + Math.sin(yaw) * right);
      _dir.copy(tgt).sub(_hp).normalize();
      const len = Math.max(0.6, tgt.distanceTo(_hp) / 1.41);
      broom.position.copy(_hp);
      broom.quaternion.setFromUnitVectors(_up.set(0, -1, 0), _dir);
      broom.scale.set(1, len, 1);
      dust.update(t);
      cast.updateOwners(t, {});
      crowd.update(t, { mode: 'idle' });
      rich.forEach((r, i) => { r.setPose(Poses.idle(t, { seed: 20 + i })); r.setExpression('neutral', t); });
      // camera: low 3/4 front, slow drift right; temple door glowing behind
      const k = ease.inOutSine(clamp(t / d));
      const cpos = V3(lerp(-0.2, 0.3, k), 1.35, STEP.z + lerp(4.3, 3.9, k)).add(handheld(t, 0.025));
      const subj = elin.headWorld(V3()).add(V3(0, -0.35, 0));
      aimAt(camera, cpos, subj, { sx: 0.6, sy: 0.4 });
      camera.fov = 44; camera.updateProjectionMatrix();
      // warm, slightly faded "memory insert" grade
      ctx.post.highlightTint = [0.06, 0.03, -0.03];
      ctx.post.shadowTint = [0.04, 0.0, 0.02];
      ctx.post.saturation = 1.0; ctx.post.lift = 0.03; ctx.post.vignette = 0.6; ctx.post.exposure = 0.85;
    }
  },
};

// s07 — "Then came Elin, the girl who swept the temple floors."
// A (0 – 2.12 s): Elin steps out of the crowd toward the dais, clutching her dark lantern, small and
//   nervous; camera backs away in front of her; the rich kids in the front row glance sideways and smirk.
// B (2.12 s – end, on "swept"): insert — Elin sweeping the temple steps at dawn (cool grey-pink low sun, long shadows, dust).
import * as THREE from 'three';
import { buildSquare } from '../kit/env_square.js';
import { Poses, gripProp } from '../kit/character.js';
import { makeBroom, keepUpright, pendulum } from '../kit/props.js';
import { ease, lerp, invLerp, aimAt, V3, smoothstep, subCut, clamp } from '../kit/core.js';
import { handheld, makeParticles } from '../kit/fx.js';
import { buildCeremonyCast, shiver, breathe, SPOTS, addBreath } from '../kit/x_ceremony_common.js';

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

    // ---- insert set: broom + dust; dawn lighting is applied per frame on the square's own lights
    const broom = makeBroom(); scene.add(broom); broom.visible = false;
    const _hp = V3(), _dir = V3(), _up = V3(0, 1, 0);
    const dust = makeParticles({ kind: 'dust', count: 70, seed: 17, center: [3.2, STEP.y + 0.35, STEP.z + 0.5], box: [2.4, 0.7, 1.2], colors: [0xffd9a0, 0xffc890], size: 0.035, amp: 0.35, intensity: 1.6, opacity: 0.0 });
    scene.add(dust.points);
    const sunPos = V3();
    
    const dawn = { bg: new THREE.Color(0xc9a9bd), fog: new THREE.Color(0xb39fb5) };
    // night-only glows on the temple (torch flames + halos, warm doorway) are hidden / cooled in the dawn insert
    const nightGlows = [], door = [];
    sq.templeGroup.traverse((o) => {
      if (o.isSprite) nightGlows.push(o);
      else if (o.isMesh && o.material && o.material.isMeshBasicMaterial && o.material.color.r > 2) (o.geometry.type === 'ShapeGeometry' ? door : nightGlows).push(o);
    });
    const doorNight = door.map((o) => o.material), doorDawn = new THREE.MeshBasicMaterial({ color: new THREE.Color(0.55, 0.5, 0.62) });
    // fairy-light bulbs + lamp haze are night decorations: off in the dawn insert
    const dayHide = [sq.fairy?.bulbs, sq.fairy?.glow, ...(sq.hazes || []).map((h) => h.mesh || h.object || h)].filter((o) => o && o.isObject3D);
    const fill0 = sq.lights.fill ? sq.lights.fill.intensity : 0;
    const moonCol = sq.lights.moon.color.clone(), hemiSky = sq.lights.hemi.color.clone(), hemiGround = sq.lights.hemi.groundColor.clone();
    const base = { moon: sq.lights.moon.intensity, hemi: sq.lights.hemi.intensity, warmL: sq.lights.warmL.intensity, templeL: sq.lights.templeL.intensity, fog: scene.fog.density, bg: scene.background.clone(), fogC: scene.fog.color.clone() };

    const br = addBreath(ctx, scene, [elin, rich[0], rich[1]], { rate: 0.4 });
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
        // cool grey-pink dawn: low sun from the east raking across the steps (long shadows), no night glows
        scene.background = dawn.bg; scene.fog.color.copy(dawn.fog); scene.fog.density = 0.011;
        l.moon.color.set(0xffc4c4); l.moon.intensity = 3.6;
        sunPos.set(1.5, 0, STEP.z).add(V3(0.66, 0.42, 0.62).multiplyScalar(60));
        l.moon.position.copy(sunPos); l.moon.target.position.set(1.5, 0, STEP.z); l.moon.target.updateMatrixWorld();
        const sc = l.moon.shadow.camera; sc.left = -9; sc.right = 9; sc.top = 9; sc.bottom = -9; sc.updateProjectionMatrix();
        l.hemi.color.set(0xc4b8dc); l.hemi.groundColor.set(0x6a5860); l.hemi.intensity = 1.35;
        l.treeTeal.intensity = 0; l.treeGold.intensity = 0; l.warmL.intensity = 0; l.templeL.intensity = 0;
        if (l.fill) l.fill.intensity = 0;
        key.intensity = 0;
        sq.fx.forEach((f) => { f.opacity = 0; });
        if (sq.weather?.snowNear) { sq.weather.snowNear.opacity = 0.55; sq.weather.smoke.opacity = 0.6; } // light dawn snowfall
        dayHide.forEach((o) => { o.visible = false; });
        nightGlows.forEach((o) => { o.visible = false; });
        door.forEach((o) => { o.material = doorDawn; });
        dust.opacity = 1;
      } else {
        scene.background = base.bg; scene.fog.color.copy(base.fogC); scene.fog.density = base.fog;
        l.moon.color.copy(moonCol); l.moon.intensity = base.moon;
        l.warmL.intensity = base.warmL; l.templeL.intensity = base.templeL; key.intensity = 9;
        sq.setShadowFocus([0, 0, 8], 14);
        l.hemi.color.copy(hemiSky); l.hemi.groundColor.copy(hemiGround); l.hemi.intensity = base.hemi;
        sq.fx.forEach((f) => { f.opacity = 1; });
        dayHide.forEach((o) => { o.visible = true; });
        nightGlows.forEach((o) => { o.visible = true; });
        door.forEach((o, i) => { o.material = doorNight[i]; });
        if (l.fill) l.fill.intensity = fill0;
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
      br.update(t);

      // --- camera: walks backward in front of her, low-ish, slight angle; face ~40 %
      key.position.set(x + 0.8, 2.6, z - 2.2);
      const cpos = V3(lerp(0.4, 0.15, k), 2.05, lerp(5.9, 5.3, k)).add(handheld(t, 0.03));
      aimAt(camera, cpos, eh.clone().add(V3(0, -0.2, 0)), { sx: 0.5, sy: 0.4 });
      camera.fov = 36; camera.updateProjectionMatrix();
    }

    function shotB(t, d) {
      // Elin sweeping on the second temple step, sideways to camera, cool dawn light
      elin.place(3.0, STEP.z, -0.55, STEP.y);
      const s = Math.sin(t * 1.75 * Math.PI * 2);
      const p = Poses.idle(t, { seed: 3, amp: 0.4 });
      p.spineX = 0.22; p.spineY = s * 0.18; p.headX = 0.3; p.headY = -s * 0.05;
      p.armL = [1.15 + s * 0.1, -0.15, -1.2, 1.3]; p.armR = [0.25 + s * 0.15, 0.12, -0.3, 0.35]; p.grip = 1;
      p.legL = [0.12, 0.08, 0.05]; p.legR = [-0.12, 0.06, 0.12];
      p.bodyY = -0.02;
      elin.setPose(p);
      elin.setExpression(t < 1.0 ? 'neutral' : 'sad', t + 3, { look: [0, 0.8] });
      // broom shaft through both fists; slide it so the bristles brush the step
      broom.scale.set(1, 1, 1);
      gripProp(elin, broom, { hands: 'both', mode: 'shaft' });
      _dir.set(0, 1, 0).applyQuaternion(broom.quaternion);
      if (_dir.y > 0.2) {
        const bottomY = broom.position.y - 1.41 * _dir.y;
        gripProp(elin, broom, { hands: 'both', mode: 'shaft', slide: -(bottomY - (STEP.y + 0.02)) / _dir.y });
      }
      dust.update(t);
      br.update(t, false);
      cast.updateOwners(t, {});
      crowd.update(t, { mode: 'idle' });
      rich.forEach((r, i) => { r.setPose(Poses.idle(t, { seed: 20 + i })); r.setExpression('neutral', t); });
      // camera: low 3/4 front, slow drift right; temple door glowing behind
      const k = ease.inOutSine(clamp(t / d));
      const cpos = V3(lerp(-0.2, 0.3, k), 1.35, STEP.z + lerp(4.3, 3.9, k)).add(handheld(t, 0.025));
      const subj = elin.headWorld(V3()).add(V3(0, -0.35, 0));
      aimAt(camera, cpos, subj, { sx: 0.6, sy: 0.4 });
      camera.fov = 44; camera.updateProjectionMatrix();
      // cool grey-pink dawn grade
      ctx.post.highlightTint = [0.04, 0.015, 0.035];
      ctx.post.shadowTint = [0.0, 0.01, 0.06];
      ctx.post.saturation = 0.82; ctx.post.lift = 0.04; ctx.post.vignette = 0.5; ctx.post.exposure = 1.05; ctx.post.bloomStrength = 0.35;
    }
  },
};

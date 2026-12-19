// Test rig: weather.js — snowfall (+ near-lens bokeh flakes), breath, lamp haze cone, ground mist, chimney smoke,
// dust. Night street corner, character at 3 m, lit windows behind. --tl 0 / 0.5 / 1 = different times; --tl 2 = wide.
import * as THREE from 'three';
import { makeCharacter, Poses } from '../kit/character.js';
import { mat, applyEnv, worldUV } from '../kit/materials.js';
import { snowfall, breath, hazeCone, groundMist, chimneySmoke, dustMotes } from '../kit/weather.js';
import { aimAt, V3, glowMat } from '../kit/core.js';

export default {
  id: 'test_weather',
  build(ctx) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#0a1026'); scene.fog = new THREE.FogExp2('#0d1430', 0.03);
    applyEnv(scene, { intensity: 0.3 });
    const camera = new THREE.PerspectiveCamera(44, ctx.aspect, 0.05, 400);
    scene.add(new THREE.HemisphereLight(0x5a70b0, 0x201814, 0.7));
    const moon = new THREE.DirectionalLight(0x9ab0ff, 1.0); moon.position.set(-6, 10, -4); scene.add(moon);
    const ground = new THREE.Mesh(worldUV(new THREE.BoxGeometry(80, 0.1, 80), 1.0), mat.snow()); ground.position.y = -0.05; scene.add(ground);
    const elin = makeCharacter('elin'); elin.place(0, 0, 0.3); scene.add(elin.root);
    // houses
    for (let i = 0; i < 5; i++) {
      const x = -9 + i * 4.5, z = -7 - (i % 2) * 3;
      const h = new THREE.Mesh(worldUV(new THREE.BoxGeometry(4, 5, 4), 1), mat.plaster()); h.position.set(x, 2.5, z); scene.add(h);
      const roof = new THREE.Mesh(worldUV(new THREE.BoxGeometry(4.4, 0.3, 4.4), 1), mat.snow()); roof.position.set(x, 5.1, z); scene.add(roof);
      for (const wx of [-0.9, 0.9]) { const w = new THREE.Mesh(new THREE.PlaneGeometry(0.8, 1.0), mat.glassWarm({ intensity: 2.0 })); w.position.set(x + wx, 2.0, z + 2.01); scene.add(w); }
      const ch = new THREE.Mesh(worldUV(new THREE.BoxGeometry(0.5, 1.2, 0.5), 1), mat.stone()); ch.position.set(x + 1.2, 5.6, z - 0.8); scene.add(ch);
      const sm = chimneySmoke(ctx, { origin: [x + 1.2, 6.3, z - 0.8], seed: i, height: 4.5 }); scene.add(sm.object); (scene.userData.smoke ||= []).push(sm);
    }
    // street lamp
    const post = new THREE.Mesh(worldUV(new THREE.CylinderGeometry(0.06, 0.08, 3.2, 10), 1), mat.iron()); post.position.set(1.8, 1.6, -1.2); scene.add(post);
    const bulb = new THREE.Mesh(new THREE.SphereGeometry(0.09, 12, 8), glowMat('#ffc070', 5)); bulb.position.set(1.8, 3.25, -1.2); scene.add(bulb);
    const lamp = new THREE.PointLight(0xffb060, 10, 10, 1.4); lamp.position.copy(bulb.position); scene.add(lamp);
    const cone = hazeCone(ctx, { length: 3.3, radius: 1.5 }); cone.object.position.copy(bulb.position); scene.add(cone.object);
    const snow = snowfall(ctx, { density: 1, nearFlakes: 30 }); scene.add(snow.object);
    const br = breath(ctx, { rate: 0.35 }); scene.add(br.object);
    const mist = groundMist(ctx, { center: [0, 0, -4], size: [26, 20], opacity: 0.2 }); scene.add(mist.object);
    const dust = dustMotes(ctx, { center: [1.8, 2.2, -1.2], box: [2, 2, 2], count: 40 }); scene.add(dust.object);
    return { scene, camera, update(t, dur, ctx) {
      const tt = t * 1.7 + 2;
      elin.setPose(Poses.idle(tt)); elin.setExpression('cold', tt);
      if (t < 1.5) aimAt(camera, V3(0.6, 1.6, 3.6), elin.headWorld(V3()), { sy: 0.42 });
      else aimAt(camera, V3(1.5, 2.4, 9.5), V3(0, 1.6, -2), { sy: 0.45 });
      snow.update(tt, camera); br.update(tt, elin); mist.update(tt, camera); cone.update(tt); dust.update(tt);
      for (const s of scene.userData.smoke) s.update(tt);
    } };
  },
};

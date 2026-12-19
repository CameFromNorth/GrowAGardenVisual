// Test rig: depth of field. Near fence + fairy lights (0.8–1.5 m), character in focus (~3.2 m), lit houses and
// light strings far behind (8–40 m), falling snow. --tl 0 autofocus (aimAt) | 1 rack focus to fence | 2 dof:false
import * as THREE from 'three';
import { makeCharacter, Poses } from '../kit/character.js';
import { mat, applyEnv, worldUV } from '../kit/materials.js';
import { aimAt, V3, glowMat } from '../kit/core.js';
import { makeParticles } from '../kit/fx.js';

export default {
  id: 'test_dof',
  build(ctx) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#0a1024'); scene.fog = new THREE.FogExp2('#0a1024', 0.02);
    applyEnv(scene, { intensity: 0.3 });
    const camera = new THREE.PerspectiveCamera(42, ctx.aspect, 0.05, 400);
    scene.add(new THREE.HemisphereLight(0x5a70b0, 0x201814, 0.8));
    const moon = new THREE.DirectionalLight(0x9ab0ff, 1.2); moon.position.set(-6, 10, -4); scene.add(moon);
    const warm = new THREE.PointLight(0xffb060, 14, 9, 1.5); warm.position.set(1.2, 2.6, 2.0); scene.add(warm);
    const ground = new THREE.Mesh(worldUV(new THREE.BoxGeometry(80, 0.1, 80), 1.2), mat.cobble({ wet: true })); ground.position.y = -0.05; scene.add(ground);
    const elin = makeCharacter('elin'); elin.place(0, 0, 0); scene.add(elin.root);
    // near fence
    const fm = mat.wood({ color: '#d8d2c8' });
    for (const x of [-0.9, 0.5]) { const p = new THREE.Mesh(worldUV(new THREE.BoxGeometry(0.14, 1.3, 0.14), 1), fm); p.position.set(x, 0.65, 2.4); scene.add(p); }
    const rail = new THREE.Mesh(worldUV(new THREE.BoxGeometry(2.4, 0.1, 0.08), 1), fm); rail.position.set(-0.2, 1.0, 2.4); scene.add(rail);
    // houses far
    for (let i = 0; i < 7; i++) {
      const x = -14 + i * 4.6, z = -10 - (i % 3) * 7;
      const hgeo = worldUV(new THREE.BoxGeometry(3.6, 5, 3.6), 1);
      const hm = new THREE.Mesh(hgeo, mat.plaster()); hm.position.set(x, 2.5, z); scene.add(hm);
      const tm = new THREE.Mesh(worldUV(new THREE.BoxGeometry(3.6, 0.2, 3.6), 1), mat.timber()); tm.position.set(x, 3.0, z + 0.01); scene.add(tm);
      for (const wx of [-0.8, 0.8]) { const w = new THREE.Mesh(new THREE.PlaneGeometry(0.7, 0.9), mat.glassWarm({ intensity: 2.2 })); w.position.set(x + wx, 1.9, z + 1.81); scene.add(w); }
    }
    // fairy lights: near string (in front), mid string behind Elin, far strings
    const bulb = glowMat('#ffc070', 6);
    const bg = new THREE.SphereGeometry(0.025, 8, 6);
    const string = (a, b, n, sag) => { for (let i = 0; i < n; i++) { const k = i / (n - 1); const p = a.clone().lerp(b, k); p.y -= Math.sin(k * Math.PI) * sag; const m = new THREE.Mesh(bg, bulb); m.position.copy(p); scene.add(m); } };
    string(V3(-1.2, 1.4, 2.0), V3(1.0, 1.25, 1.6), 9, 0.15);
    string(V3(-3, 3.2, -2.5), V3(3, 3.0, -2.5), 22, 0.5);
    string(V3(-10, 4.2, -9), V3(10, 4.6, -12), 40, 1.0);
    const snow = makeParticles({ kind: 'snow', count: 900, seed: 3, center: [0, 0, -2], box: [12, 7, 14], colors: [0xffffff], size: 0.035, speed: 0.6, intensity: 1.4, opacity: 0.9 });
    scene.add(snow.points);
    return { scene, camera, update(t, dur, ctx) {
      const mode = Math.round(t);
      elin.setPose(Poses.idle(t)); elin.setExpression('happy', t);
      snow.update(t + 3);
      aimAt(camera, V3(0.5, 1.75, 4.1), elin.headWorld(V3()), { sy: 0.4 });
      if (mode === 1) ctx.post.dof.focus = 1.7;
      if (mode === 2) ctx.post.dof = false;
    } };
  },
};

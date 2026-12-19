// Test rig for the Chained One. Views by --tl: 0 eye front open/wide, 1 slit, 2 three-quarter head,
// 3 half-open + contracted pupil, 4 wide side with body, 5 front low (snout + chains), 6 lowered head.
import * as THREE from 'three';
import { makeDragon } from '../kit/dragon.js';
import { aimAt, V3 } from '../kit/core.js';

export default {
  id: 'test_dragon',
  build(ctx) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0a0e1a);
    scene.add(new THREE.HemisphereLight(0x8aa0d0, 0x302418, 2.6));
    const key = new THREE.DirectionalLight(0xbcd0ff, 3.0); key.position.set(30, 50, 60); scene.add(key);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), new THREE.MeshStandardMaterial({ color: 0x1a1d24 }));
    floor.rotation.x = -Math.PI / 2; floor.position.y = -6.5; scene.add(floor);
    const dr = makeDragon(ctx, {});
    dr.group.position.y = -6.5 + 6.6; scene.add(dr.group);
    const cam = new THREE.PerspectiveCamera(45, ctx.aspect, 0.5, 2000);
    return { scene, camera: cam, post: { bloomStrength: 0.5 },
      update(t) {
        const v = Math.floor(t + 1e-3);
        const st = [
          { eyeOpen: 1, pupil: 1 }, { eyeOpen: 0.05, pupil: 1 }, { eyeOpen: 1, pupil: 0.5, runeGlow: 1 }, { eyeOpen: 0.5, pupil: 0.05 },
          { eyeOpen: 1, pupil: 0.3, runeGlow: 0.6 }, { eyeOpen: 1, pupil: 0.3, runeGlow: 1, mistT: 1.2 }, { eyeOpen: 1, headLower: 1, pupil: 0.3, mistT: 1.0 },
        ][v] || {};
        dr.update(t, { ...st, look: cam.position.clone() });
        const eye = dr.eyeWorld();
        if (v === 0 || v === 1 || v === 3) aimAt(cam, eye.clone().addScaledVector(dr.eyeDirWorld(), 24), eye, { sy: 0.4 });
        else if (v === 2) aimAt(cam, V3(40, 12, 60), V3(0, 4, 18), { sy: 0.45 });
        else if (v === 4) aimAt(cam, V3(95, 10, 22), V3(0, 6, 18), { sy: 0.5 });
        else if (v === 5) aimAt(cam, V3(12, 4, 95), V3(0, 7, 25), { sy: 0.45 });
        else aimAt(cam, V3(45, 5, 60), V3(0, 2, 25), { sy: 0.5 });
      } };
  },
};

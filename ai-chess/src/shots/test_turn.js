// Turnaround sheet for one cast member: `npm run still -- --test test_turn --v chatgpt --out ...`
// 2×2: front, 3/4, side, back (+ the pose given by --tl: 0 stand, 1 sit, 2 hold-up, 3 point)
import * as THREE from 'three';
import { makeCast } from '../kit/cast.js';
import { Poses } from '../kit/poses.js';

export default {
  id: 'test_turn',
  build(ctx) {
    const who = ctx.shot.variant || 'chatgpt';
    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#2a2622');
    const W = 3.4, Hh = W / ctx.aspect;
    const cam = new THREE.OrthographicCamera(-W / 2, W / 2, Hh / 2, -Hh / 2, 0.1, 50);
    cam.position.set(0, 0, 20); cam.lookAt(0, 0, 0);
    const chars = [];
    const spots = [[-0.8, 0.35, 0], [0.8, 0.35, -0.75], [-0.8, -2.25, -Math.PI / 2], [0.8, -2.25, Math.PI]];
    for (const [x, y, yaw] of spots) {
      const ch = makeCast(who);
      ch.place(x, 0, yaw, y); scene.add(ch.root); chars.push(ch);
    }
    scene.add(new THREE.HemisphereLight('#fff1e0', '#40342a', 2.2));
    const key = new THREE.DirectionalLight('#ffe8c8', 4.0); key.position.set(3, 5, 8); scene.add(key);
    const rim = new THREE.DirectionalLight('#9fc7ff', 1.2); rim.position.set(-4, 3, -6); scene.add(rim);
    return {
      scene, camera: cam, post: { dof: false, bloomStrength: 0.7, vignette: 0.05, grain: 0.01 },
      update(t) {
        const mode = Math.round(t);
        for (const ch of chars) {
          const p = mode === 1 ? Poses.sit(0) : mode === 2 ? Poses.holdUp(0, { seated: false }) : mode === 3 ? Poses.point(0, { seated: false }) : Poses.stand(0);
          ch.setPose(p);
        }
      },
    };
  },
};

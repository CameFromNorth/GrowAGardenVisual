// Test rig: square set close-ups. tl page: 0 stall, 1 house facade, 2 well + bench + fence, 3 tree base close
import * as THREE from 'three';
import { buildSquare } from '../kit/env_square.js';
import { aimAt, V3 } from '../kit/core.js';
export default {
  id: 'test_square',
  build(ctx) {
    const page = Math.round(ctx.t + 1000);
    const scene = new THREE.Scene();
    const sq = buildSquare(ctx, { scene, shadowCenter: [0, 0, 0], shadowRadius: 34 });
    const camera = new THREE.PerspectiveCamera(42, ctx.aspect, 0.1, 2000);
    const P = [
      () => { const a = -0.75; aimAt(camera, V3(Math.sin(a + 0.08) * 22.8, 1.7, Math.cos(a + 0.08) * 22.8), V3(Math.sin(a) * 27.6, 1.5, Math.cos(a) * 27.6), { sy: 0.5 }); },
      () => { const a = 0.3; aimAt(camera, V3(Math.sin(a) * 24, 2.2, Math.cos(a) * 24), V3(Math.sin(a) * 36, 5.5, Math.cos(a) * 36), { sy: 0.45 }); },
      () => { const a = 1.2; aimAt(camera, V3(Math.sin(a) * 12, 2.0, Math.cos(a) * 12), V3(Math.sin(1.32) * 17.5, 1.0, Math.cos(1.32) * 17.5), { sy: 0.5 }); },
      () => { aimAt(camera, V3(2.5, 1.4, 9.5), V3(0, 2.5, 3), { sy: 0.5 }); },
    ];
    return { scene, camera, update(t) { sq.update(t); P[page](); } };
  },
};

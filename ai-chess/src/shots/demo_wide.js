// DEMO shot (engine example, stub timeline 0–3 s): wide table, two suited players, white plays e2-e4,
// The Man (black) dangles the house keys. Slow push-in. Pattern to copy for real shots.
import * as THREE from 'three';
import { buildTableStage } from '../kit/stage.js';
import { Poses, over, mix } from '../kit/poses.js';
import { aimAt, zoomPunch } from '../kit/camera.js';
import { makeKeys, holdItem, hangItem } from '../kit/props.js';
import { clamp, ease, lerp } from '../kit/core.js';

const V3 = (x, y, z) => new THREE.Vector3(x, y, z);
const MOVES = [{ from: 'e2', to: 'e4', t0: 0.7, t1: 1.5, style: 'arc' }];

export default {
  id: 'demo_wide',
  // box: 'early',            // optional: picture box for this shot (else the rule in src/boxes.js decides)
  build(ctx) {
    const st = buildTableStage(ctx, { mood: 'warm', W: 'dad', B: 'man', look: 'wide' });
    const keys = makeKeys();
    holdItem(st.B, keys, 'L', { offset: [0, -0.05, 0.03] });
    return {
      scene: st.scene, camera: st.camera, post: st.post,
      update(t /* local seconds */, dur) {
        st.update(t);
        st.chess.applyMoves(MOVES, t);
        const { W, B, chess } = st;
        // white: reach for e2 (0.4–1.6 s), hand follows the moving piece while carrying it
        const p = clamp((t - 0.4) / 1.2);
        W.setPose(Poses.reach(t, { hand: 'R', p }));
        if (p > 0 && p < 1) {
          const target = chess.squareWorld(t < 0.7 ? 'e2' : 'e4', new THREE.Vector3(), 0.12);
          W.aimArm('R', target, Math.sin(p * Math.PI));
        }
        W.lookAt(chess.squareWorld('e4', new THREE.Vector3()), 0.8);
        // black (The Man): lifts the keys after 1.6 s; they hang and swing from the fist
        const h = ease.inOutCubic(clamp((t - 1.6) / 0.5));
        B.setPose(mix(Poses.sit(t, { seed: 2 }), Poses.holdUp(t, { hand: 'L' }), h));
        B.lookAt(W.headWorld(), 0.6 * h);
        hangItem(keys, Math.PI / 2, 0.12 * Math.sin(t * 3.2), [0.1, -0.06, 0]);
        // camera: high wide, slow push-in + a small zoom punch when the piece lands
        const k = t / dur;
        const cam = st.camera;
        cam.fov = 50 * lerp(1.0, 0.9, k) * zoomPunch(t, 1.5, { amount: 0.05 });
        aimAt(cam, V3(0.1, lerp(2.95, 2.75, k), lerp(3.15, 2.9, k)), V3(0, 0.8, 0.35), { sy: 0.5 });
      },
    };
  },
};

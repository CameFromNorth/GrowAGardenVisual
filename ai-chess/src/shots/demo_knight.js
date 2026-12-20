// DEMO shot (stub 6.5–9 s, picture box 'late'): ChatGPT picks up its knight and holds it beside its head.
// Shows reach -> holdInHand handoff, highlight, slow push-in.
import * as THREE from 'three';
import { buildTableStage } from '../kit/stage.js';
import { Poses, mix } from '../kit/poses.js';
import { aimAt, focusOn } from '../kit/camera.js';
import { clamp, ease, lerp } from '../kit/core.js';

export default {
  id: 'demo_knight',
  box: 'late',
  build(ctx) {
    const st = buildTableStage(ctx, { mood: 'green', W: 'chatgpt', B: null, look: 'close' });
    return {
      scene: st.scene, camera: st.camera, post: st.post,
      update(t, dur) {
        st.update(t);
        const { W, chess, camera: cam } = st;
        const knight = chess.at('g1');
        const reach = clamp(t / 0.8), lift = ease.inOutCubic(clamp((t - 0.8) / 0.7));
        if (t < 0.8) {
          W.setPose(Poses.reach(t, { hand: 'L', p: reach * 0.5 }));
          W.aimArm('L', chess.squareWorld('g1', new THREE.Vector3(), 0.1), Math.sin(reach * Math.PI / 2));
        } else {
          W.setPose(mix(Poses.reach(t, { hand: 'L', p: 0.5 }), Poses.holdUp(t, { hand: 'L' }), lift));
          chess.holdInHand(knight, W, 'L', { mode: 'fist', yaw: Math.PI / 2 });
        }
        chess.highlight('g1', '#3dff96', t < 0.8 ? 1.2 : 0);
        W.lookAt(t < 1.2 ? chess.squareWorld('g1', new THREE.Vector3()) : knight.getWorldPosition(new THREE.Vector3()), 0.7);
        const k = t / dur;
        cam.fov = lerp(30, 26, k);
        aimAt(cam, new THREE.Vector3(-1.6, 1.6, 0.05), W.headWorld().add(new THREE.Vector3(-0.1, -0.2, 0.2)), { sy: 0.42, sx: 0.48 });
        focusOn(cam, W.faceWorld());
      },
    };
  },
};

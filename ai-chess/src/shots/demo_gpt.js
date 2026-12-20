// DEMO shot (stub 3–5.5 s): ChatGPT close-up across the board; screen flips to the alert face at 1.2 s with a
// zoom punch + shake. Shows setScreen, frontOf, focusOn, shake.
import * as THREE from 'three';
import { buildTableStage } from '../kit/stage.js';
import { Poses } from '../kit/poses.js';
import { aimAt, focusOn, frontOf, shake, applyShake, zoomPunch } from '../kit/camera.js';
import { lerp, clamp } from '../kit/core.js';

export default {
  id: 'demo_gpt',
  build(ctx) {
    const st = buildTableStage(ctx, { mood: 'green', W: 'chatgpt', B: null, look: 'close' });
    return {
      scene: st.scene, camera: st.camera, post: st.post,
      update(t, dur) {
        st.update(t);
        const W = st.W, cam = st.camera, hit = 1.2;
        W.setScreen(t < hit ? 'gpt' : 'gpt_alert');
        W.setPose(t < hit ? Poses.leanIn(t, { amount: 0.2 }) : Poses.startle(t, { p: clamp((t - hit) / 0.35) }));
        const k = t / dur;
        cam.fov = 38 * zoomPunch(t, hit, { amount: 0.14 });
        aimAt(cam, frontOf(W, lerp(2.1, 1.8, k), { side: 0.15, up: 0.2 }), W.headWorld().add(new THREE.Vector3(0, -0.2, 0)), { sy: 0.4 });
        applyShake(cam, shake(t, { t0: hit, amp: 0.02 }));
        focusOn(cam, W.headWorld());
      },
    };
  },
};

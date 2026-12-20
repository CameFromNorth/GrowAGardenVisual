// s19 (26.000–27.567) ChatGPT (Dad's seat, green) lifts the white bishop (from b5) in its left fist up beside its head
// — "there's nowhere free… You" — the mitre and its slit read clearly. Slow push-in with a slight arc, light handheld;
// head accents on the words. Late box (1080×1080).
import { storyStage } from '../kit/story.js';
import { Poses, over } from '../kit/poses.js';
import { aimAt, frontOf, handheld } from '../kit/camera.js';
import { talk } from '../kit/shotkit.js';
import { clamp, ease, lerp } from '../kit/core.js';

export default {
  id: 's19',
  build(ctx) {
    const S = storyStage(ctx, { mood: 'green', W: 'chatgpt', B: null, gpt: null, look: 'close' });
    return {
      scene: S.scene, camera: S.camera, post: S.post,
      update(tl, dur) {
        S.begin(tl);
        const ai = S.W, cam = S.camera, C = S.chess;
        const t = S.abs(tl);
        const a = talk(S.words, t);
        const up = ease.outBack(clamp(tl / 0.45));       // the fist comes up beside the head
        ai.setPose(over(Poses.sit(tl + 4, { seed: 3 }), {
          armL: [lerp(1.2, 1.95, up) + 0.03 * Math.sin(tl * 2.2), lerp(0.1, 0.8, up), 0], armR: [1.15, 0.25, 0],
          headY: 0.12 + 0.05 * a, headZ: -0.06 + 0.06 * a, headX: -0.06 + 0.05 * a, spineX: 0.04, spineY: 0.05,
        }));
        const bishop = C.at('b5');
        if (bishop) { bishop.scale.multiplyScalar(2.2); C.holdInHand(bishop, ai, 'L', { mode: 'fist', yaw: -0.5 }); } // hero-sized in the hand, like the reference
        const u = ease.inOutCubic(clamp(tl / dur));
        cam.fov = 38;
        const head = ai.headWorld();
        const pos = frontOf(ai, lerp(2.15, 1.85, u), { side: lerp(-0.12, 0.05, u), up: -0.05 }).add(handheld(tl + 9, 0.006));
        aimAt(cam, pos, head.clone().add(ai.fistTopWorld('L')).multiplyScalar(0.5).add({ x: 0, y: 0.06, z: 0 }), { sx: lerp(0.54, 0.52, u), sy: 0.44 });
        cam.userData.focus = pos.distanceTo(ai.fistTopWorld('L'));
      },
    };
  },
};

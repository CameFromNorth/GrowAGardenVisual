// Talking-head shot for the four AI answers (s10 DeepSeek, s12 Claude, s14 Gemini, s16 ChatGPT).
// The AI sits in Dad's seat (W) facing the camera across the board (board in the foreground), arms spread on the
// table edge like the reference; no mouth, so speech is sold with head/arm accents on the word onsets.
//   export default talkerShot({ id, who, mood, cam: (u, tl) => ({dist, side, up, sx, sy, roll, fov}), pose: (tl, a, u) => layer })
import { storyStage } from './story.js';
import { Poses, over } from './poses.js';
import { aimAt, frontOf, handheld } from './camera.js';
import { wordPulse } from './shotkit.js';
import { clamp } from './core.js';

export function talkerShot({ id, who, mood, look = 'close', post, cam: camFn, pose: poseFn }) {
  return {
    id,
    build(ctx) {
      const S = storyStage(ctx, { mood, W: who, B: null, gpt: null, look, post });
      return {
        scene: S.scene, camera: S.camera, post: S.post,
        update(tl, dur) {
          S.begin(tl);
          const ai = S.W, cam = S.camera;
          const t = S.abs(tl);
          const wp = wordPulse(S.words, t);
          const a = wp.a, u = clamp(tl / dur);
          const base = over(Poses.sit(tl + 1, { seed: 3 }), {
            armL: [1.3, 0.75, 0], armR: [1.3, 0.75, 0], spineX: 0.02, headX: -0.04,
          });
          ai.setPose(over(base, poseFn(tl, a, u, wp)));
          const c = camFn(u, tl);
          cam.fov = c.fov || 40;
          const head = ai.headWorld();
          const pos = frontOf(ai, c.dist, { side: c.side || 0, up: c.up || 0 }).add(handheld(tl + 7, c.shake ?? 0.006));
          aimAt(cam, pos, head, { sx: c.sx ?? 0.5, sy: c.sy ?? 0.4 });
          if (c.roll) { cam.rotateZ(c.roll); cam.updateMatrixWorld(); }
          cam.userData.focus = pos.distanceTo(ai.faceWorld());
        },
      };
    },
  };
}

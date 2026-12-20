// s04 (1.200–2.133) Wide high angle on the table (Dad right, the Man left), then the camera cranes up and rotates
// (accelerating) to straight overhead. The LAST frame is matched to the 2D board of s05 (read from s05.js via matchBoard2D):
// same size, position, roll and keystone (read from s05.js), White at the bottom — so the cut lands on matched framing.
import { storyStage, V3 } from '../kit/story.js';
import { Poses, over } from '../kit/poses.js';
import { aimAt } from '../kit/camera.js';
import { matchBoard2D, poseFrom, lerpPose, setPose } from '../kit/shotkit.js';
import S05 from './s05.js';
import { BOXES } from '../boxes.js';
import { clamp, ease } from '../kit/core.js';

export default {
  id: 's04',
  box: 'early',
  build(ctx) {
    const S = storyStage(ctx, { mood: 'warm', gpt: null, look: 'wide' });
    const c = S.chess.squareWorld('d4', V3(0, 0, 0)).add(S.chess.squareWorld('e5', V3(0, 0, 0))).multiplyScalar(0.5);
    c.y = S.TABLE.top + 0.012;
    // end = the 2D lead's s05 first frame (read from his module), so the cut lands on matched framing
    const end = poseFrom(ctx.aspect, (cam) => matchBoard2D(cam, S.chess, S05, { box: BOXES.early, fov: 40 }));
    return {
      scene: S.scene, camera: S.camera, post: S.post,
      update(tl, dur) {
        S.begin(tl);
        const { W: dad, B: man, camera: cam } = S;
        dad.setPose(over(Poses.sit(tl + 2, { seed: 4 }), { headX: 0.3, spineX: 0.12 }));
        man.setPose(over(Poses.sit(tl, { seed: 2 }), { armR: [1.45 - 0.5 * clamp(tl / dur), 0.25, 0], spineX: 0.12, headX: 0.15 }));
        S.keys(tl + 1.2);
        // the last rendered frame is at tl = dur - 1/fps; reach the matched pose there
        const u = clamp(tl / (dur - 1 / 30));
        const start = poseFrom(ctx.aspect, (cc) => { cc.fov = 56; aimAt(cc, V3(0.3 + 0.1 * u, 3.35, 3.2), V3(0, 0.75, 0.2), { sy: 0.52 }); });
        const k = ease.inCubic(u) * 0.85 + u * 0.15; // accelerating crane
        setPose(cam, lerpPose(start, end, k));
        cam.userData.focus = cam.position.distanceTo(c);
      },
    };
  },
};

// s16 (17.183–17.800) ChatGPT, green: "Oh, this one's simple" — confident close-up from a low angle, head cocked,
// open hands wide, bobbing on the beats.
import { talkerShot } from '../kit/talker.js';
import { lerp, ease } from '../kit/core.js';
export default talkerShot({
  id: 's16', who: 'chatgpt', mood: 'green',
  cam: (u) => ({ dist: lerp(2.1, 1.95, ease.outCubic(u)), side: lerp(-0.3, -0.18, u), up: -0.16, sx: 0.5, sy: 0.4, roll: 0.04, fov: 42 }),
  pose: (tl, a, u) => ({ headZ: -0.14 + 0.05 * a, headX: -0.08 + 0.1 * a, headY: 0.06, spineX: -0.04,
    armL: [1.35 + 0.12 * a, 0.95, -0.2], armR: [1.35 + 0.12 * a, 0.95, -0.2] }),
});

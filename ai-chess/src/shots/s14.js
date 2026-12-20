// s14 (14.967–15.517) Gemini, purple: "Um… the horsey" — hesitant: head tilts over and stays, arms half-raised,
// small dutch angle while the camera dollies in.
import { talkerShot } from '../kit/talker.js';
import { lerp, ease } from '../kit/core.js';
export default talkerShot({
  id: 's14', who: 'gemini', mood: 'purple',
  cam: (u) => ({ dist: lerp(2.6, 2.25, ease.inOutCubic(u)), side: lerp(0.15, 0.05, u), up: 0.04, sx: 0.5, sy: 0.38, roll: lerp(-0.02, -0.08, u), fov: 40 }),
  pose: (tl, a, u) => ({ headZ: lerp(0.0, 0.28, ease.outCubic(Math.min(1, u * 1.6))), headX: -0.02 + 0.06 * a, headY: -0.08 * u,
    armL: [1.2, 0.7, 0], armR: [1.2 + 0.2 * a, 0.75, 0], spineX: -0.02 }),
});

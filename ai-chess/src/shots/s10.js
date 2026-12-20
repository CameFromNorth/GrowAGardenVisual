// s10 (9.517–10.267) DeepSeek, blue: "His queen is unguarded" — eager, leans in, sweeps its right arm toward the
// board (screen left); the camera pulls back and drifts down to reveal the board, slight roll.
import { talkerShot } from '../kit/talker.js';
import { lerp, ease } from '../kit/core.js';
export default talkerShot({
  id: 's10', who: 'deepseek', mood: 'blue',
  cam: (u) => { const k = ease.inOutCubic(u); return { dist: lerp(2.0, 2.45, k), side: lerp(0.38, 0.22, k), up: lerp(0.02, 0.12, k), sx: lerp(0.55, 0.52, k), sy: lerp(0.38, 0.33, k), roll: lerp(0.03, -0.05, k), fov: 42 }; },
  pose: (tl, a, u) => ({ spineX: 0.14 + 0.06 * a, headX: 0.04 + 0.12 * a, headZ: lerp(0.06, -0.14, ease.inOutCubic(u)), headY: 0.1 - 0.1 * u,
    armR: [1.35 + 0.15 * a, lerp(0.75, 0.95, u), 0], armL: [1.25, 0.6, 0] }),
});

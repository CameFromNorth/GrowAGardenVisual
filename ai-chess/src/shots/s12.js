// s12 (12.267–13.067) Claude, gold: "I'd give my king…" — thoughtful, shrug with arms wide, head tilting side to
// side on the words; gentle handheld with a slow push-in.
import { talkerShot } from '../kit/talker.js';
import { lerp, ease } from '../kit/core.js';
export default talkerShot({
  id: 's12', who: 'claude', mood: 'gold',
  cam: (u) => ({ dist: lerp(2.35, 2.15, ease.outCubic(u)), side: -0.25, up: 0.06, sx: 0.5, sy: 0.38, roll: 0.02, fov: 40, shake: 0.009 }),
  pose: (tl, a, u, wp) => { const sgn = wp.i % 2 ? 1 : -1; return { headZ: sgn * 0.16 * Math.min(1, a * 1.6) + 0.04, headX: 0.06 * a, headY: 0.05 * Math.sin(tl * 3),
    armL: [1.15, 0.85 + 0.12 * a, -0.25], armR: [1.15, 0.85 + 0.12 * a, -0.25], bodyY: 0.01 * a }; },
});

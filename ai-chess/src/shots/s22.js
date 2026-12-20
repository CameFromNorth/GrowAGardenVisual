// s22 (31.367–33.083) the payoff: the white bishop flips on a6, lifts off toward the camera with a cyan aura, glides over
// the king and slams down onto c8 at 32.57 — gold shockwave rings, sparks, the black king bursts into shards, camera shake.
import { boardShot } from '../kit/board2d.js';
import { FEN_MATE, NET } from './s20.js';
export const SLAM = 32.57;
export default boardShot({
  id: 's22', start: 31.367, box: 'late', fen: FEN_MATE,
  cam: [
    { t: 31.367, cx: 1.85, cy: 1.85, size: 4.1, rot: 2, tilt: 0.12, teal: 1 },
    { t: 31.85, cx: 1.8, cy: 1.8, size: 3.9, rot: 0, tilt: 0.12, ease: 'linear', teal: 1 },
    { t: 32.12, cx: 1.9, cy: 0.9, size: 4.6, rot: -7, tilt: 0.14, teal: 1 },
    { t: 32.45, cx: 2.35, cy: 0.25, size: 3.7, rot: -4, tilt: 0.14, teal: 1 },
    { t: SLAM, cx: 2.3, cy: 0.75, size: 3.2, rot: -3, tilt: 0.14, ease: 'in', teal: 1 },
    { t: 33.083, cx: 2.3, cy: 1.15, size: 3.7, rot: 2, tilt: 0.12, ease: 'out', teal: 1 },
  ],
  events: [
    // the two bishop beams dim further before the slam so the impact reads, then pulse once on the hit
    ...NET(31.367, [[31.367, 1], [32.2, 0.35], [SLAM - 0.01, 0.35], [SLAM + 0.06, 1.3], [SLAM + 0.6, 0.7]]),
    { type: 'arrow', from: 'a6', to: 'c8', color: 'yellow', t: 30.0, dur: 0.5, off: 31.62, endInset: 0.3 },
    { type: 'ring', sq: 'a6', color: 'cyan', t: 31.72, off: 31.95 },
    { type: 'lift', sq: 'a6', to: 'c8', flip: [31.45, 31.72], up: [31.86, 32.12], hover: [32.12, 32.44], slam: SLAM, scale: 1.35, height: 1.1 },
    { type: 'shatter', sq: 'c8', t: SLAM },
    { type: 'shock', sq: 'c8', t: SLAM, color: 'gold', shake: 24 },
  ],
});

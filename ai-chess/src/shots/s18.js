// s18 (19.017–26.0) ChatGPT's solution, one long board take. Opens on the white queen c4 (matches the 3D push-in of s17,
// see FIRST_FRAME) → 1.Qxc6+ (19.4–19.6) → 1…bxc6 with orange origin b7 (20.5–21.0) → 2.Ba6# in cyan (21.0–21.5) →
// yellow arrow a6→c8 (21.5–22.1) → zoom onto the king's corner (b8 c8 d8 / b7 c7 d7 fill the frame):
// d7 knight amber (22.4), d8 rook amber (23.6), king c8 cyan box + both bishop diagonals as soft light beams (24.9).
import { boardShot } from '../kit/board2d.js';
import { FEN } from './s05.js';
// First frame (19.017) in the 1080×1080 late box (y 420..1500): view centred on the c4 queen, 3.0 squares across the
// box width (≈360 px per square), board rotated −22° (clockwise-negative = counter-clockwise on screen), mild keystone.
export const FIRST_FRAME = { cx: 2.5, cy: 4.5, size: 3.0, rot: -22, tilt: 0.12 };
export default boardShot({
  id: 's18', start: 19.017, box: 'late', fen: FEN,
  cam: [
    { t: 19.017, ...FIRST_FRAME },
    { t: 19.32, cx: 2.7, cy: 3.7, size: 5.4, rot: -11, tilt: 0.12, ease: 'out' },
    { t: 19.7, cx: 4.0, cy: 4.0, size: 9.3, rot: -3, tilt: 0.1 },
    { t: 20.12, cx: 4.0, cy: 4.0, size: 9.0, rot: -2, tilt: 0.1, ease: 'linear' },
    { t: 20.42, cx: 2.3, cy: 2.1, size: 4.5, rot: 2, tilt: 0.12 },
    { t: 20.95, cx: 2.25, cy: 2.25, size: 4.25, rot: 3, tilt: 0.12, ease: 'linear' },
    { t: 21.2, cx: 2.0, cy: 2.5, size: 5.0, rot: 0, tilt: 0.12 },
    { t: 21.6, cx: 2.1, cy: 2.45, size: 5.2, rot: -1, tilt: 0.12, ease: 'linear' },
    { t: 21.98, cx: 3.2, cy: 3.2, size: 7.8, rot: -3, tilt: 0.1, teal: 0 },
    // corner zoom: the reference switches to its darker teal grade here
    { t: 22.32, cx: 2.3, cy: 1.55, size: 3.6, rot: 2, tilt: 0.12, teal: 1 },
    { t: 26.0, cx: 2.3, cy: 1.55, size: 3.35, rot: 4.5, tilt: 0.12, ease: 'linear', teal: 1 },
  ],
  events: [
    { type: 'hl', sq: 'c4', color: 'cyan', t: 19.2, off: 19.66 },
    { type: 'hl', sq: 'c4', color: 'dimcyan', t: 19.62 },
    { type: 'hl', sq: 'c6', color: 'cyan', t: 19.22, off: 20.55 },
    { type: 'move', from: 'c4', to: 'c6', t: 19.40, dur: 0.2 },
    { type: 'ring', sq: 'c6', color: 'cyan', t: 19.62, off: 20.3 },
    { type: 'hl', sq: 'b7', color: 'orange', t: 20.5, off: 21.0 },
    { type: 'hl', sq: 'b7', color: 'brown', t: 20.95, off: 22.25 },
    { type: 'move', from: 'b7', to: 'c6', t: 20.55, dur: 0.3 },
    { type: 'hl', sq: 'c6', color: 'orange', t: 20.83, off: 21.15 },
    { type: 'hl', sq: 'b5', color: 'cyan', t: 21.0, off: 21.4 },
    { type: 'hl', sq: 'b5', color: 'dimcyan', t: 21.36 },
    { type: 'hl', sq: 'a6', color: 'cyan', t: 21.02 },
    { type: 'move', from: 'b5', to: 'a6', t: 21.15, dur: 0.2 },
    { type: 'arrow', from: 'a6', to: 'c8', color: 'yellow', t: 21.5, dur: 0.6, off: 22.2, endInset: 0.3 },
    { type: 'hl', sq: 'd7', color: 'amber', t: 22.4 },
    { type: 'hl', sq: 'd8', color: 'amber', t: 23.6 },
    // both bishop diagonals: soft beams drawn on from each bishop toward the king (0.3 s), then settling to half strength
    { type: 'diag', from: 'a6', to: 'c8', color: 'cyan', t: 24.9, dur: 0.3 },
    { type: 'diag', from: 'f4', to: 'b8', color: 'cyan', t: 24.9, dur: 0.3 },
    { type: 'hl', sq: 'c8', color: 'kingbox', t: 24.9 },
  ],
});

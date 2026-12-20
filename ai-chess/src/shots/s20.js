// s20 (27.567–30.0) the king's corner again (a–d files, ranks 6–8): the net stays lit (a6 bishop cyan, d7/d8 amber, c8 cyan
// box, f4–b8 diagonal) and the yellow arrow a6→c8 is redrawn slowly (27.6–28.5) with a ring pulse on the bishop.
import { boardShot } from '../kit/board2d.js';
export const FEN_MATE = '2kr4/p2n1ppp/B1p5/6N1/3q1B2/3P4/PP2rPPP/6K1 b - - 1 2';
// diagKeys: optional [[absT, mult], ...] to dim / pulse the two bishop beams (already settled at half strength here)
export const NET = (t0, diagKeys) => [
  { type: 'hl', sq: 'b5', color: 'dimcyan', t: t0 - 5 },
  { type: 'hl', sq: 'a6', color: 'cyan', t: t0 - 5 },
  { type: 'hl', sq: 'd7', color: 'amber', t: t0 - 5 },
  { type: 'hl', sq: 'd8', color: 'amber', t: t0 - 5 },
  { type: 'diag', from: 'f4', to: 'b8', color: 'cyan', t: t0 - 5, alpha: 0.7, keys: diagKeys },
  { type: 'diag', from: 'a6', to: 'c8', color: 'cyan', t: t0 - 5, alpha: 0.55, keys: diagKeys },
  { type: 'hl', sq: 'c8', color: 'kingbox', t: t0 - 5 },
];
export default boardShot({
  id: 's20', start: 27.567, box: 'late', fen: FEN_MATE,
  cam: [
    { t: 27.567, cx: 1.95, cy: 1.95, size: 4.3, rot: -3, tilt: 0.12, teal: 1 },
    { t: 30.0, cx: 2.05, cy: 1.8, size: 3.95, rot: 2.5, tilt: 0.12, ease: 'linear', teal: 1 },
  ],
  events: [
    ...NET(27.567),
    { type: 'ring', sq: 'a6', color: 'cyan', t: 27.85, off: 28.7 },
    { type: 'arrow', from: 'a6', to: 'c8', color: 'yellow', t: 27.6, dur: 0.9, endInset: 0.3 },
  ],
});

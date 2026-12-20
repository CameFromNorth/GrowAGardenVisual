// s05 (2.133–3.533) Black's threat …Re1#: rook e2 square red, red laser arrow e2→e1, ring on e1, yellow arrow e1→g1,
// king g1 square red. Mirrors the reference beat (Rf8 / f-file / f1 / Kh1): full board, then a push into the back rank.
// First frame framing (for the s04 dissolve): see FIRST_FRAME below.
import { boardShot, EARLY_CLIP } from '../kit/board2d.js';
export const FEN = '2kr4/pp1n1ppp/2p5/1B4N1/2Qq1B2/3P4/PP2rPPP/6K1 w - - 0 1';
const S = 2.133;
export default boardShot({
  id: 's05', start: S, box: 'early', fen: FEN,
  clip: () => EARLY_CLIP,
  cam: [
    { t: S, cx: 3.3, cy: 4.05, size: 11.3, rot: -3, tilt: 0.12 },
    { t: S + 0.12, cx: 3.35, cy: 4.1, size: 11.0, rot: -2.6, tilt: 0.12, ease: 'linear' },
    { t: 2.62, cx: 4.7, cy: 5.9, size: 7.4, rot: 0.5, tilt: 0.13 },
    { t: 2.95, cx: 5.55, cy: 6.95, size: 5.4, rot: 4.0, tilt: 0.14 },
    { t: 3.533, cx: 5.6, cy: 7.0, size: 5.1, rot: 5.5, tilt: 0.14, ease: 'linear' },
  ],
  events: [
    { type: 'hl', sq: 'e2', color: 'red', t: 2.30 },
    { type: 'arrow', from: 'e2', to: 'e1', color: 'red', t: 2.40, dur: 0.3, endInset: 0.18, startExt: 3.2 },
    { type: 'hl', sq: 'e1', color: 'red', t: 2.66 },
    { type: 'ring', sq: 'e1', color: 'red', t: 2.70 },
    { type: 'hl', sq: 'g1', color: 'red', t: 2.80 },
    { type: 'arrow', from: 'e1', to: 'g1', color: 'yellow', t: 2.90, dur: 0.2, endInset: 0.42 },
  ],
});

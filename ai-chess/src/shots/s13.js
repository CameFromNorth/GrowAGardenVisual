// s13 (13.067–14.967) Claude's 1.h3 in cyan; red flash at 14.20 ("too slow by a move"): …Qxf2+ crashes in, f2 red, ring on g1.
import { wrongMoveShot } from '../kit/board2d.js';
import { FEN } from './s05.js';
export default wrongMoveShot({
  id: 's13', start: 13.067, end: 14.967, flash: 14.20, fen: FEN, from: 'h2', to: 'h3', originHl: false,
  close: { cx: 7.1, cy: 6.9, size: 2.3, rot: -12 },
  mid: { cx: 5.6, cy: 5.6, size: 5.6, rot: -3, drift: -0.1 },
  times: { target: 13.30, move: 13.62, red: 14.17 },
  // refutation inside the flash, kept secondary (dark red, faint ring)
  after: [
    { type: 'move', from: 'd4', to: 'f2', t: 14.45, dur: 0.24 },
    { type: 'hl', sq: 'f2', color: 'darkred', t: 14.69, alpha: 0.65 },
    { type: 'ring', sq: 'g1', color: 'red', t: 14.75, alpha: 0.45, pulse: false },
  ],
});

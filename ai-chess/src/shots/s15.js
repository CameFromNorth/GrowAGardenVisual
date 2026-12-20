// s15 (15.517–17.183) Gemini's "horsey" 1.Nxf7 in cyan; red flash at 16.55 on f7, then …Re1# anyway (e1 red, ring on g1).
import { wrongMoveShot } from '../kit/board2d.js';
import { FEN } from './s05.js';
export default wrongMoveShot({
  id: 's15', start: 15.517, end: 17.183, flash: 16.55, fen: FEN, from: 'g5', to: 'f7',
  close: { cx: 6.4, cy: 3.4, size: 2.3, rot: -12 },
  mid: { cx: 5.0, cy: 2.7, size: 5.4, rot: -3 },
  times: { target: 16.00, move: 16.12, red: 16.52 },
  moveDur: 0.22,
  // refutation inside the flash, kept secondary (dark red, faint ring)
  after: [
    { type: 'move', from: 'e2', to: 'e1', t: 16.80, dur: 0.2 },
    { type: 'hl', sq: 'e1', color: 'darkred', t: 17.0, alpha: 0.65 },
    { type: 'ring', sq: 'g1', color: 'red', t: 17.02, alpha: 0.45, pulse: false },
  ],
});

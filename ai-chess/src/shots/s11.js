// s11 (10.267–12.267) DeepSeek's grab 1.Qxd4 in cyan; red flash at 11.25 on the queen's square, and inside the flash the
// punishment plays: …Re1# (rook drops to e1, e1 red, ring on the mated king g1). Reference beat: Qxg5 → red flash.
import { wrongMoveShot } from '../kit/board2d.js';
import { FEN } from './s05.js';
export default wrongMoveShot({
  id: 's11', start: 10.267, end: 12.267, flash: 11.25, fen: FEN, from: 'c4', to: 'd4',
  close: { cx: 2.6, cy: 4.55, size: 2.2, rot: -16 },
  mid: { cx: 3.4, cy: 4.3, size: 5.6, rot: -4 },
  times: { target: 10.80, move: 10.95, red: 11.22 },
  // refutation inside the flash, kept secondary (dark red, faint ring)
  after: [
    { type: 'move', from: 'e2', to: 'e1', t: 11.50, dur: 0.22 },
    { type: 'hl', sq: 'e1', color: 'darkred', t: 11.72, alpha: 0.65 },
    { type: 'hl', sq: 'g1', color: 'darkred', t: 11.80, alpha: 0.65 },
    { type: 'ring', sq: 'g1', color: 'red', t: 11.80, alpha: 0.45, pulse: false },
  ],
});

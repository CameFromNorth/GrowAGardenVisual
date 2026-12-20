// Chess set test: board from a FEN under the neutral library light. --v <FEN board field, '/' as-is> (default: a middlegame)
//   --tl 0 three-quarter view of the whole board, 1 low macro across the pieces, 2 top-down (square/coordinate check)
import * as THREE from 'three';
import { buildTableStage } from '../kit/stage.js';
import { aimAt, focusOn, V3 } from '../kit/core.js';

const FEN = 'r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R';
export default {
  id: 'test_chess',
  build(ctx) {
    const st = buildTableStage(ctx, { mood: 'neutral', W: null, B: null, fen: ctx.shot.variant || FEN, look: 'medium' });
    return {
      scene: st.scene, camera: st.camera, post: st.post,
      update(t) {
        st.update(t);
        const cam = st.camera, c = st.TABLE.boardCenter, v = Math.round(t);
        // highlight a1 (orange) and h8 (blue) so orientation can be checked in the still
        st.chess.highlight('a1', '#ff8a30', 1.2); st.chess.highlight('h8', '#3080ff', 1.2);
        if (v === 0) { cam.fov = 40; aimAt(cam, V3(1.25, 1.75, 0.95), c, { sy: 0.5 }); }
        else if (v === 1) { cam.fov = 30; aimAt(cam, V3(0.75, 1.08, 0.45), st.chess.squareWorld('e4', new THREE.Vector3(), 0.05), { sy: 0.5 }); focusOn(cam, st.chess.squareWorld('e5', new THREE.Vector3(), 0.05)); }
        else { cam.fov = 40; cam.up.set(-1, 0, 0); aimAt(cam, V3(c.x, c.y + 2.2, c.z + 0.001), c, { sy: 0.5 }); cam.up.set(0, 1, 0); }
      },
    };
  },
};

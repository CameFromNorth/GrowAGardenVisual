// Set test: library in a mood. --v warm|green|purple|gold|blue  --tl 0 wide from high corner, 1 over-the-table toward -X wall, 2 toward +X
import * as THREE from 'three';
import { buildTableStage } from '../kit/stage.js';
import { Poses } from '../kit/poses.js';
import { aimAt, V3 } from '../kit/core.js';

export default {
  id: 'test_set',
  build(ctx) {
    const mood = ctx.shot.variant || 'warm';
    const st = buildTableStage(ctx, { mood, W: 'playerA', B: 'playerB', look: 'wide' });
    return {
      scene: st.scene, camera: st.camera, post: st.post,
      update(t) {
        st.update(t);
        st.W.setPose(Poses.sit(t, { seed: 1 })); st.B.setPose(Poses.leanIn(t, { seed: 2, amount: 0.5 }));
        const v = Math.round(t);
        const cam = st.camera;
        if (v === 0) { cam.fov = 52; aimAt(cam, V3(0.2, 3.1, 3.0), V3(0, 0.9, 0), { sy: 0.45 }); }
        else if (v === 1) { cam.fov = 40; aimAt(cam, V3(1.9, 2.0, 1.7), st.B.headWorld(), { sy: 0.38 }); }
        else { cam.fov = 40; aimAt(cam, V3(-1.9, 2.0, -1.7), st.W.headWorld(), { sy: 0.38 }); }
      },
    };
  },
};

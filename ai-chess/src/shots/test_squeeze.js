// Box test: renders at the static 'early' box and clips with boxAt (early -> late over 1 s of local time). --tl 0,0.5,1
import { lerpBox } from '../boxes.js';
import { buildTableStage } from '../kit/stage.js';
import { aimAt, V3 } from '../kit/core.js';
export default {
  id: 'test_squeeze', box: 'early',
  boxAt: (tl) => lerpBox('early', 'late', Math.min(1, Math.max(0, tl))),
  build(ctx) {
    const st = buildTableStage(ctx, { mood: 'green', W: 'chatgpt', B: 'claude' });
    return { scene: st.scene, camera: st.camera, post: st.post, update(t) { st.update(t); st.camera.fov = 45; aimAt(st.camera, V3(0, 2.2, 2.4), V3(0, 1.1, 0), { sy: 0.5 }); } };
  },
};

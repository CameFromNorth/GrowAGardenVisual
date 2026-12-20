// s23 (33.083–33.367, frames 993–1000): the white flash on the drop.
// 993–995 pure white · 996–997 burnt-out ghost of ChatGPT at the table, crash-zoom blurred · 998–1000 nearly white
// high view of the board (the light fading back) — then the hard cut to s24.
import * as THREE from 'three';
import { Poses, over } from '../kit/poses.js';
import { aimAt } from '../kit/camera.js';
import { kf, F, flash, zoomBlur } from '../kit/edit_fx.js';
import { gptAtTable } from '../kit/edit_sets.js';
import { TABLE } from '../kit/env_library.js';

export default {
  id: 's23',
  build(ctx) {
    const st = gptAtTable(ctx);
    const tmp = new THREE.Vector3();
    return {
      scene: st.scene, camera: st.camera, post: { ...st.post, dof: false },
      update(tl, dur, ctx) {
        const f = F(ctx);
        st.update(33.1);
        st.W.setPose(over(Poses.sit(2.5, { lean: 0.35 }), { armL: [1.2, 0.05, 0], armR: [1.2, 0.05, 0] }));
        const cam = st.camera;
        if (f < 997.5) { // ghost A: low front view, pushing in
          cam.fov = 50;
          const face = st.W.faceWorld();
          const yaw = st.W.root.rotation.y; const d = kf([[995.5, 2.6], [997.5, 1.9, 'linear']], f);
          aimAt(cam, tmp.set(face.x + Math.sin(yaw) * d, face.y - 0.3, face.z + Math.cos(yaw) * d), face, { sx: 0.5, sy: 0.3 });
          ctx.post.lift = 0.66; ctx.post.saturation = 0.05; ctx.post.contrast = 1.25; ctx.post.vignette = 0;
        } else { // ghost B: high three-quarter view of the board
          cam.fov = 44;
          const c = TABLE.boardCenter;
          aimAt(cam, tmp.set(c.x - 1.5, c.y + 1.7 + 0.15 * (f - 998), c.z + 1.35), c, { sx: 0.62, sy: 0.6, roll: 0.1 });
          ctx.post.lift = kf([[998, 0.86], [1000, 0.9]], f); ctx.post.saturation = 0; ctx.post.contrast = 1.1; ctx.post.vignette = 0;
        }
      },
      overlay(g, tl, dur, ctx) {
        const f = F(ctx), box = ctx.clip;
        if (f < 995.5) { flash(g, box, 1); return; }
        if (f < 997.5) zoomBlur(g, box, { amount: 0.22, cy: 0.42, n: 12 });
        else zoomBlur(g, box, { amount: 0.06, cx: 0.6, cy: 0.6, n: 6 });
      },
    };
  },
};

// s24 (33.367–35.633, frames 1001–1068): low shot of ChatGPT behind the board -> stepped crash zoom into his screen
// -> extreme close of the knot mark, "!!" fades up in its hole (1051–1057) -> dip to dark (1065–1068).
// Reference timing (30 fps frame numbers): slow push 1001–07, fast push 1008–13, drift 1014–27, push 1028–32,
// drift 1032–46 (screen fills the frame, slight roll), crash 1047–51, hold, fade 1065–68.
import * as THREE from 'three';
import { Poses, over } from '../kit/poses.js';
import { aimAt, focusOn } from '../kit/camera.js';
import { noise1 } from '../kit/core.js';
import { kf, F, zoomBlur, dim } from '../kit/edit_fx.js';
import { gptAtTable, gptBangScreen } from '../kit/edit_sets.js';

export default {
  id: 's24',
  build(ctx) {
    const st = gptAtTable(ctx);
    const scr = gptBangScreen(8);
    st.W.setScreen(scr.tex, 1.15);
    const tmp = new THREE.Vector3();
    let blur = 0;
    return {
      scene: st.scene, camera: st.camera, post: { shadowTint: [0.0, 0.006, 0.003], ...st.post, dof: { aperture: 0.5, maxBlur: 10, range: 0.15 } },
      update(tl, dur, ctx) {
        const f = F(ctx);
        st.update(tl + 33.4);
        const W = st.W;
        W.setPose(over(Poses.sit(tl + 3, { lean: 0.35 }), { armL: [1.2, 0.05, 0], armR: [1.2, 0.05, 0], headX: 0.02 }));
        scr.draw(kf([[1051, 0], [1057, 1, 'outQuad']], f));
        const cam = st.camera; cam.fov = kf([[1001, 50], [1013, 38]], f);
        // distance from the screen face along ChatGPT's facing direction, camera height offset, framing
        const d = kf([[1001, 2.45], [1007, 2.3, 'linear'], [1011, 1.6, 'inQuad'], [1013, 1.45, 'outQuad'], [1027, 1.25, 'linear'], [1032, 0.74, 'inOutQuad'],
          [1046, 0.66, 'linear'], [1051, 0.33, 'inQuad'], [1068, 0.29, 'outQuad']], f);
        const up = kf([[1001, 0.3], [1007, 0.26], [1011, 0.02, 'inQuad'], [1013, -0.1], [1032, -0.02], [1051, 0]], f);
        const sx = kf([[1001, 0.5], [1011, 0.45], [1013, 0.26], [1027, 0.27], [1032, 0.47], [1051, 0.5]], f);
        const sy = kf([[1001, 0.2], [1007, 0.2], [1011, 0.22], [1013, 0.32], [1027, 0.33], [1032, 0.46], [1051, 0.5]], f);
        const side = kf([[1001, 0.04], [1013, -0.1], [1027, -0.14], [1032, 0.02], [1051, 0]], f);
        const face = W.faceWorld();
        // the hole of the mark sits at the screen centre
        const yaw = W.root.rotation.y + side;
        const pos = tmp.set(face.x + Math.sin(yaw) * d, face.y + up, face.z + Math.cos(yaw) * d);
        const roll = kf([[1013, 0], [1020, 0.03], [1031, -0.04], [1034, 0.06], [1040, 0.0], [1046, 0.01], [1051, 0]], f)
          + 0.01 * noise1(f * 0.15, 4);
        const hh = (s) => noise1(f * 0.11, s) * 0.006 * (d / 0.6);
        pos.x += hh(1); pos.y += hh(2); pos.z += hh(3);
        aimAt(cam, pos, face, { sx, sy, roll });
        focusOn(cam, face);
        // motion blur on the fast pushes (2D zoom blur in overlay)
        blur = kf([[1007, 0], [1010, 0.08, 'inQuad'], [1013, 0.03], [1015, 0], [1028, 0], [1030, 0.07], [1033, 0], [1047, 0], [1050, 0.14, 'inQuad'], [1052, 0.02], [1053, 0]], f);
        ctx.post.fade = kf([[1064, 0], [1068, 0.6, 'inQuad']], f);
      },
      overlay(g, tl, dur, ctx) {
        zoomBlur(g, ctx.clip, { amount: blur, cx: 0.5, cy: 0.45, n: 10 });
      },
    };
  },
};

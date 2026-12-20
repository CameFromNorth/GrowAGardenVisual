// s34 (43.867–45.100, frames 1316–1352): low angle — giant grey Grok (head top right, looking down-left) holds out a
// white cube; tiny ChatGPT stands on it (left). Blue cloudy backdrop with a faint clock, light spot behind Grok.
// Slow drift; dips dark 1350–52.
import * as THREE from 'three';
import { aimAt, focusOn } from '../kit/camera.js';
import { noise1 } from '../kit/core.js';
import { kf, F } from '../kit/edit_fx.js';
import { buildGrokCube } from '../kit/edit_grok.js';

export default {
  id: 's34',
  build(ctx) {
    const s = buildGrokCube(ctx);
    const tmp = new THREE.Vector3(), tgt = new THREE.Vector3();
    return {
      scene: s.scene, camera: s.camera,
      post: { shadowTint: [0.0, 0.006, 0.003], dof: { aperture: 0.25, maxBlur: 6, range: 0.3 }, bloomStrength: 0.4, bloomThreshold: 1.0, exposure: 1.05, vignette: 0.6, saturation: 1.0, contrast: 1.22, grain: 0.025 },
      update(tl, dur, ctx) {
        const f = F(ctx);
        s.pose(f);
        const c = s.cube.position;
        const u = (f - 1316) / 36;
        const gh = s.grok.headWorld();
        tgt.copy(c).lerp(gh, 0.6);
        aimAt(s.camera, tmp.set(c.x - 0.25 + 0.12 * u, c.y - 0.05 + 0.03 * u + 0.01 * noise1(f * 0.07, 2), c.z + 5.6 - 0.12 * u), tgt, { sx: 0.5, sy: 0.4, roll: 0.03 });
        focusOn(s.camera, s.gpt.headWorld());
        ctx.post.fade = kf([[1349, 0], [1352, 0.65, 'inQuad']], f);
      },
    };
  },
};

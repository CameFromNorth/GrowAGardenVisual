// s33 (42.633–43.867, frames 1279–1315): out of the black, tiny ChatGPT in the dark, three-quarter side view
// (screen to the right), slow drift up; the blue backdrop fades in 1298–1308; 1308–15 the camera pulls back and down
// to reveal the white cube under him and the black arm holding it — the giant is revealed on the cut (s34).
import * as THREE from 'three';
import { aimAt, focusOn } from '../kit/camera.js';
import { noise1 } from '../kit/core.js';
import { kf, F } from '../kit/edit_fx.js';
import { buildGrokCube } from '../kit/edit_grok.js';

export default {
  id: 's33',
  build(ctx) {
    const s = buildGrokCube(ctx);
    const tmp = new THREE.Vector3(), tgt = new THREE.Vector3();
    return {
      scene: s.scene, camera: s.camera,
      post: { shadowTint: [0.0, 0.006, 0.003], dof: { aperture: 0.3, maxBlur: 6, range: 0.3 }, bloomStrength: 0.4, bloomThreshold: 1.0, exposure: 1.3, vignette: 0.5, saturation: 1.05, contrast: 1.1, grain: 0.03 },
      update(tl, dur, ctx) {
        const f = F(ctx);
        s.pose(f);
        s.grok.root.visible = f >= 1311;
        const gh = s.gpt.headWorld(), c = s.cube.position;
        const bd = kf([[1298, 0], [1309, 0.3, 'inOutSine'], [1315, 1]], f);
        s.bdMat.color.setScalar(bd);
        s.key.intensity = 3.4 * kf([[1279, 0.4], [1300, 0.45], [1310, 1]], f);
        s.back.intensity = 3.0 * bd;
        const pull = kf([[1307, 0], [1315, 1, 'inOutCubic']], f);
        // close 3/4 view from his left-front -> pulled back, low
        const close = tmp.set(gh.x - 0.7, gh.y + 0.42 + kf([[1279, -0.04], [1300, 0]], f), gh.z + 1.85);
        const far = new THREE.Vector3(c.x + 0.6, c.y - 0.3, c.z + 4.0);
        close.lerp(far, pull);
        close.x += 0.004 * noise1(f * 0.08, 1); close.y += 0.004 * noise1(f * 0.08, 2);
        tgt.copy(gh).add(new THREE.Vector3(0, -0.02, 0)).lerp(c, pull * 0.6);
        aimAt(s.camera, close, tgt, { sx: kf([[1279, 0.42], [1307, 0.38], [1315, 0.3]], f), sy: kf([[1279, 0.4], [1290, 0.38], [1307, 0.38], [1315, 0.45]], f) });
        focusOn(s.camera, gh);
        ctx.post.exposure = 1.3 * kf([[1279, 0.35], [1284, 0.9, 'outQuad'], [1300, 0.9], [1312, 0.95]], f);
      },
    };
  },
};

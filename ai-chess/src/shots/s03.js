// s03 (0.767–1.200) The house at stake: snowy red-brick block house, front-on at eye level, path in the
// foreground, lit windows, gentle snowfall; slow push-in. Hard cuts both sides.
import * as THREE from 'three';
import { buildHouse } from '../kit/env_house.js';
import { aimAt } from '../kit/camera.js';
import { lerp } from '../kit/core.js';

export default {
  id: 's03',
  build(ctx) {
    const scene = new THREE.Scene();
    const house = buildHouse(ctx, { scene });
    const cam = new THREE.PerspectiveCamera(40, ctx.aspect, 0.1, 200);
    return {
      scene, camera: cam,
      post: { exposure: 1.0, bloomStrength: 0.35, bloomThreshold: 1.1, vignette: 0.22, saturation: 1.05, contrast: 1.04, dof: { aperture: 0.15, maxBlur: 4 }, shadowTint: [0, 0, 0.01], highlightTint: [0.01, 0.01, 0] },
      update(tl, dur) {
        const k = tl / dur;
        cam.fov = 40;
        aimAt(cam, new THREE.Vector3(0.05, 1.3, lerp(13.6, 12.6, k)), new THREE.Vector3(0, 2.8, 0), { sy: 0.44, sx: 0.56 });
        house.update(tl + 0.77, cam);
      },
    };
  },
};

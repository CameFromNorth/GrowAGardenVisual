// s25 (35.633–36.767, frames 1069–1102): the Earth in space. Out of the dip to black (1069–1071), spinning, small
// in the centre; 1091–1100 it rushes toward camera (ease-in), 1101–1102 it goes dark before the flash (s26).
import * as THREE from 'three';
import { kf, F, dirBlur } from '../kit/edit_fx.js';
import { makeEarth, makeStarDome } from '../kit/edit_sets.js';

export function buildEarthShot(ctx) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#000000');
  const earth = makeEarth(0.72, { atmo: 0.55 });
  scene.add(earth.group, makeStarDome(40, { brightness: 0.75 }));
  const sun = new THREE.DirectionalLight('#fff6ea', 3.4); sun.position.set(-5.5, 2.2, 2.2); scene.add(sun);
  scene.add(new THREE.AmbientLight('#203050', 0.05));
  const camera = new THREE.PerspectiveCamera(30, ctx.aspect, 0.1, 100);
  camera.position.set(0, 0, 10); camera.lookAt(0, 0, 0);
  earth.group.rotation.set(0.32, 0, 0.18);
  const post = { dof: false, bloomStrength: 0.5, bloomThreshold: 0.95, vignette: 0.35, exposure: 1.2, saturation: 0.98, contrast: 1.1, grain: 0.02 };
  return { scene, camera, earth, sun, post };
}
/** earth state for global frame f (continuous across s25 -> s26) */
export function earthAt(e, f, ctx) {
  // fractions of the frame height: diameter + centre y (from the top)
  const diam = kf([[1069, 0.27], [1090, 0.285, 'linear'], [1100, 0.5, 'inCubic'], [1103, 0.56, 'outQuad'], [1107, 0.66]], f);
  const cy = kf([[1069, 0.47], [1090, 0.47], [1100, 0.57, 'inCubic'], [1107, 0.6]], f);
  const H = 2 * 10 * Math.tan((30 * Math.PI) / 360); // frame height at the earth's distance
  e.earth.group.scale.setScalar((diam * H) / (2 * 0.72));
  e.earth.group.position.set(0, (0.5 - cy) * H, 0);
  e.earth.spin(0.6 + (f - 1069) * 0.07);
  e.sun.intensity = 3.4 * kf([[1099, 1], [1101, 0.25, 'inQuad'], [1103, 0.15]], f);
  ctx.post.exposure = 1.2 * kf([[1069, 0.12], [1072, 1, 'outQuad']], f);
}

export default {
  id: 's25',
  build(ctx) {
    const e = buildEarthShot(ctx);
    return {
      scene: e.scene, camera: e.camera, post: e.post,
      update(tl, dur, ctx) { earthAt(e, F(ctx), ctx); },
      overlay(g, tl, dur, ctx) {
        const f = F(ctx);
        const sm = kf([[1069, 0.012], [1090, 0.008], [1098, 0.02], [1102, 0.03]], f); // spin smear
        dirBlur(g, ctx.clip, { dx: sm, dy: 0, n: 6 });
      },
    };
  },
};

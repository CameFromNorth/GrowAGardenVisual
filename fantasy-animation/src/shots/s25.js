// s25 — End card backdrop (simple placeholder eye glow; another agent owns the real golden eye).
// The card TEXT is drawn by overlay.js (drawEndCard) because ownCard is not set.
import * as THREE from 'three';
import { glowSprite } from '../kit/fx.js';
import { ease, invLerp, lerp } from '../kit/core.js';

export default {
  id: 's25',
  build(ctx) {
    const scene = new THREE.Scene(); scene.background = new THREE.Color(0x000000);
    const camera = new THREE.PerspectiveCamera(40, ctx.aspect, 0.1, 100); camera.position.set(0, 0, 16);
    const halo = glowSprite(0xff9a20, 4, 0.18); halo.position.set(0, 3.2, 0); scene.add(halo);
    const slit = new THREE.Mesh(new THREE.CircleGeometry(1, 48), new THREE.MeshBasicMaterial({ color: new THREE.Color(1.6, 0.9, 0.15) }));
    slit.position.set(0, 3.2, 0); scene.add(slit);
    const pupil = new THREE.Mesh(new THREE.PlaneGeometry(0.14, 0.8), new THREE.MeshBasicMaterial({ color: 0x000000 }));
    pupil.position.set(0, 3.2, 0.01); pupil.scale.x = 0.7; scene.add(pupil);
    return { scene, camera, post: { bloomStrength: 0.4, bloomThreshold: 0.8, bloomRadius: 0.3, vignette: 0.6, grain: 0.03 },
      update(t, dur) {
        const open = 1 - ease.inOutCubic(invLerp(dur * 0.45, dur, t)) * 0.92;
        slit.scale.set(1.3, 0.42 * open, 1); pupil.scale.y = open;
        halo.material.opacity = 0.18 * open;
        camera.lookAt(0, 0, 0);
      } };
  },
};

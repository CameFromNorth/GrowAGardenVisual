// s29 (38.200–39.267, frames 1146–1177): close-up of ChatGPT with a clear glass monitor head, a big board behind,
// chess pieces close in the foreground (out of focus). Whips in blurred from the right (1146–48), then a slow push
// with a rocking roll and handheld jitter, whips out to the left (1174–77) into the spinning clock.
import * as THREE from 'three';
import { Poses, over } from '../kit/poses.js';
import { aimAt, focusOn } from '../kit/camera.js';
import { noise1 } from '../kit/core.js';
import { makePiece } from '../kit/chess3d.js';
import { kf, F, dirBlur, zoomBlur } from '../kit/edit_fx.js';
import { makeGlassGPT } from '../kit/edit_sets.js';
import { checkerTex } from '../kit/edit_tex.js';
import { applyEnv } from '../kit/materials.js';

export default {
  id: 's29',
  build(ctx) {
    const scene = new THREE.Scene(); scene.background = new THREE.Color('#030404');
    applyEnv(scene, { intensity: 0.5 });
    const ch = makeGlassGPT(); ch.place(0, 0, 0); scene.add(ch.root);
    // big dark board standing behind
    const ct = checkerTex(8, { a: '#2c2e2e', b: '#080909' }).clone(); ct.needsUpdate = true; ct.repeat.set(3, 3);
    const back = new THREE.Mesh(new THREE.PlaneGeometry(4.5, 4.5), new THREE.MeshStandardMaterial({ map: ct, roughness: 0.4 }));
    back.position.set(0, 1.9, -1.6); scene.add(back);
    // foreground pieces (camera side), big and close
    const fg = [['r', true, -0.27, 0.28, 2.6, 1.33], ['b', true, -0.1, 0.18, 2.2, 1.36], ['n', false, -0.38, 0.0, 2.4, 1.4], ['k', true, 0.2, 0.25, 2.7, 1.47], ['q', false, 0.4, 0.0, 2.6, 1.48], ['p', false, 0.02, 0.05, 2.0, 1.3], ['b', false, 0.42, 0.22, 2.4, 1.42], ['p', true, -0.45, 0.3, 2.2, 1.28], ['r', false, 0.55, 0.12, 2.4, 1.45]];
    const pieces = fg.map(([t, w, x, z, s, top]) => { const p = makePiece(t, w, { scale: s }); p.position.set(x, top - p.userData.H, 0.35 + z); scene.add(p); return p; });
    pieces[2].rotation.y = 1.2;
    const key = new THREE.DirectionalLight('#fff1dc', 2.6); key.position.set(-1.5, 3, 3); scene.add(key);
    const rim = new THREE.PointLight('#5dffb0', 1.5, 2.5, 2); rim.position.set(0.3, 2.0, -0.6); scene.add(rim);
    const gold = new THREE.PointLight('#ffcf7a', 4, 3, 2); gold.position.set(0.8, 1.6, 1.6); scene.add(gold);
    scene.add(new THREE.HemisphereLight('#c8d8d0', '#101010', 0.6));
    const camera = new THREE.PerspectiveCamera(34, ctx.aspect, 0.05, 40);
    const tmp = new THREE.Vector3();
    let smear = 0, zb = 0;
    return {
      scene, camera,
      post: { shadowTint: [0.0, 0.006, 0.003], dof: { aperture: 1.6, maxBlur: 18, range: 0.1 }, bloomStrength: 0.4, bloomThreshold: 1.0, exposure: 1.35, vignette: 0.45, saturation: 1.05, contrast: 1.1, grain: 0.03 },
      update(tl, dur, ctx) {
        const f = F(ctx), t = f / 30;
        ch.setPose(over(Poses.stand(t, { seed: 4 }), { headZ: -0.12 + 0.05 * Math.sin(t * 2), headX: -0.05, headY: 0.32 }));
        const head = ch.headWorld();
        const d = kf([[1146, 1.85], [1150, 1.62, 'outCubic'], [1173, 1.45, 'linear'], [1177, 0.95, 'inQuad']], f);
        const xo = kf([[1146, 0.55], [1150, 0.02, 'outCubic'], [1173, -0.02], [1177, -0.5, 'inCubic']], f);
        const roll = kf([[1146, -0.45], [1150, -0.2, 'outCubic'], [1158, 0.08], [1166, -0.06], [1173, 0.12], [1177, 0.3, 'inQuad']], f) + 0.02 * noise1(f * 0.2, 2);
        const j = (s) => noise1(f * 0.35, s) * 0.012;
        aimAt(camera, tmp.set(head.x + xo + j(1), head.y - 0.12 + j(2), head.z + d), head, { sx: 0.5, sy: 0.36, roll });
        focusOn(camera, ch.faceWorld());
        smear = kf([[1146, 0.18], [1149, 0.03, 'outQuad'], [1151, 0], [1173, 0], [1177, -0.22, 'inQuad']], f);
        zb = kf([[1173, 0], [1177, 0.12, 'inQuad']], f);
      },
      overlay(g, tl, dur, ctx) { dirBlur(g, ctx.clip, { dx: smear, n: 10 }); zoomBlur(g, ctx.clip, { amount: zb, rot: zb * 2, n: 8 }); },
    };
  },
};

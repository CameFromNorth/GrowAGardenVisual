// s32 (40.467–42.633, frames 1214–1278): top-down — ChatGPT falls/floats diagonally over a giant clock face (nested
// dials with roman numerals, gold tracks), black chess pieces stand on the dial, ornate hands sweep. The dial turns
// slowly under him; lands out of the glitch with a zoom-settle (1214–16); fades to black 1273–78.
import * as THREE from 'three';
import { makeCast } from '../kit/cast.js';
import { over } from '../kit/poses.js';
import { focusOn } from '../kit/camera.js';
import { noise1 } from '../kit/core.js';
import { makePiece } from '../kit/chess3d.js';
import { kf, F, zoomBlur } from '../kit/edit_fx.js';
import { drawDial, drawHand, drawGear, makeCanvas } from '../kit/edit_tex.js';
import { applyEnv } from '../kit/materials.js';

function dialTexture() {
  const S = 2048, [c, g] = makeCanvas(S, S);
  g.fillStyle = '#2a1c0a'; g.fillRect(0, 0, S, S); for (let q = 0; q < 14; q++) drawGear(g, (q * 0.37 % 1) * S, (q * 0.61 % 1) * S, S * (0.05 + (q % 4) * 0.025), q);
  // nested dials drifting toward the upper left (Droste)
  let cx = S / 2, cy = S / 2, R = S * 0.5;
  for (let i = 0; i < 6; i++) {
    drawDial(g, cx, cy, R, { rot: i * 0.42, bezel: 0.04 });
    g.strokeStyle = '#a88a4a'; g.lineWidth = R * 0.008; for (const q of [0.985, 1.0]) { g.beginPath(); g.arc(cx, cy, R * q * 0.93, 0, Math.PI * 2); g.stroke(); }
    cx -= R * 0.1; cy -= R * 0.07; R *= 0.66;
  }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t;
}
function handMesh(len, w) {
  const [c, g] = makeCanvas(128, 512);
  drawHand(g, 64, 470, 440, 0, 30);
  // key-like ornament
  g.strokeStyle = '#0d0d0f'; g.lineWidth = 8; g.beginPath(); g.arc(64, 150, 26, 0, Math.PI * 2); g.stroke(); g.beginPath(); g.arc(40, 175, 14, 0, Math.PI * 2); g.stroke(); g.beginPath(); g.arc(88, 175, 14, 0, Math.PI * 2); g.stroke();
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  const m = new THREE.Mesh(new THREE.PlaneGeometry(w, len), new THREE.MeshStandardMaterial({ map: t, alphaTest: 0.5, roughness: 0.35, metalness: 0.3, side: THREE.DoubleSide }));
  m.geometry.translate(0, len * 0.42, 0); m.rotation.x = -Math.PI / 2; m.castShadow = true;
  const piv = new THREE.Group(); piv.add(m); return piv;
}

export default {
  id: 's32',
  build(ctx) {
    const scene = new THREE.Scene(); scene.background = new THREE.Color('#000');
    applyEnv(scene, { intensity: 0.45 });
    const world = new THREE.Group(); scene.add(world);
    const dial = new THREE.Mesh(new THREE.CircleGeometry(4.2, 96), new THREE.MeshStandardMaterial({ map: dialTexture(), roughness: 0.55, metalness: 0.05 }));
    dial.rotation.x = -Math.PI / 2; dial.receiveShadow = true; world.add(dial);
    const hourH = handMesh(1.9, 0.5), minH = handMesh(2.8, 0.55);
    hourH.position.y = 0.04; minH.position.y = 0.07; world.add(hourH, minH);
    const pcs = [['b', 0.5, 0.9, 6.2], ['p', -0.9, -1.2, 5.5], ['n', 1.3, -1.6, 6.5, 2.2], ['p', 0.2, 2.0, 5.2], ['k', -2.0, -0.3, 6.5], ['r', -1.6, 1.7, 6.0], ['q', 2.3, 0.4, 6.4], ['b', -0.2, -2.4, 6.0]];
    const floaters = pcs.map(([t, x, z, s, ry], i) => { const p = makePiece(t, false, { scale: s }); p.position.set(x, 0, z); p.rotation.y = ry || 0; p.userData.i = i; world.add(p); return p; });
    const ch = makeCast('chatgpt'); scene.add(ch.root);
    const sun = new THREE.DirectionalLight('#fff6e8', 3.2); sun.position.set(-2.5, 8, 2); sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048); Object.assign(sun.shadow.camera, { left: -5, right: 5, top: 5, bottom: -5, near: 1, far: 20 }); sun.shadow.bias = -0.0005;
    scene.add(sun, new THREE.HemisphereLight('#fffaf0', '#303030', 0.8));
    const rim = new THREE.DirectionalLight('#7dffc0', 1.2); rim.position.set(3, 2, -3); scene.add(rim);
    const camera = new THREE.PerspectiveCamera(36, ctx.aspect, 0.1, 50);
    let zb = 0;
    return {
      scene, camera,
      post: { shadowTint: [0.0, 0.006, 0.003], dof: { aperture: 0.25, maxBlur: 6, range: 0.3 }, bloomStrength: 0.35, bloomThreshold: 1.05, exposure: 1.15, vignette: 0.35, saturation: 1.0, contrast: 1.1, grain: 0.025 },
      update(tl, dur, ctx) {
        const f = F(ctx), t = f / 30;
        world.rotation.y = 0.35 + (f - 1214) * 0.0045; // the dial turns under him
        floaters.forEach((p, i) => { // half the pieces stand on the dial, half drift up toward the camera, tumbling
          if (i % 2 === 0) return;
          p.position.y = 0.8 + 0.5 * (i % 3) + 0.05 * Math.sin(t * 1.5 + i);
          p.rotation.set(1.1 + 0.15 * Math.sin(t + i), i, 0.3 * Math.sin(t * 0.8 + i * 2));
        });
        hourH.rotation.y = -0.8 - (f - 1214) * 0.012; minH.rotation.y = 2.1 - (f - 1214) * 0.04;
        // ChatGPT lying face-up above the dial, diagonal, drifting
        ch.setPose(over({}, { armR: [2.5 + 0.12 * Math.sin(t * 2.6), 0.55, 0], armL: [0.35 + 0.1 * Math.sin(t * 2.2 + 1), 0.35, 0], legL: [0.28, 0.12], legR: [-0.12, 0.1], headX: -0.15, headY: 0.35, spineY: 0.1 }));
        const yaw = 0.95 + 0.03 * Math.sin(t * 1.3);
        ch.root.position.set(0, 0, 0);
        ch.root.quaternion.setFromEuler(new THREE.Euler(-Math.PI / 2 + 0.22, 0, -yaw, 'XYZ'));
        ch.root.updateMatrixWorld(true);
        const c0 = ch.chestWorld();
        ch.root.position.set(-c0.x + 0.12 + 0.03 * noise1(t * 0.6, 2), 1.3 - c0.y + 0.05 * Math.sin(t * 1.7), -c0.z + 0.05 + 0.03 * noise1(t * 0.6, 5));
        ch.root.updateMatrixWorld(true);
        // camera straight down, slight tilt; settle-in zoom
        const h = kf([[1214, 3.7], [1218, 4.6, 'outCubic'], [1278, 4.9, 'linear']], f);
        camera.position.set(0.1, h, 1.2);
        camera.up.set(0, 0, -1); camera.lookAt(0.05, 0, 0.0);
        camera.rotateZ(-0.1); camera.updateMatrixWorld();
        focusOn(camera, ch.chestWorld());
        zb = kf([[1214, 0.18], [1217, 0, 'outQuad']], f);
        ctx.post.fade = kf([[1272, 0], [1278, 0.97, 'inQuad']], f);
      },
      overlay(g, tl, dur, ctx) { zoomBlur(g, ctx.clip, { amount: zb, rot: zb * 1.5, n: 10 }); },
    };
  },
};

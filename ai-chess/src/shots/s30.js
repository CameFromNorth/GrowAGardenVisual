// s30 (39.267–40.200, frames 1178–1205): ChatGPT (bust) in front of a spiral (Droste) clock, playing cards fly past.
// 1178–79 spin-in on the spiral alone (rotational blur) · 1180–82 ChatGPT swings in, cards whip past lower left ·
// 1183–98 hold with a slow push, the clock turning · 1199–1205 the camera rolls clockwise and sinks right, the spiral
// zooms toward its eye (lower left), blur into the glitch.
import * as THREE from 'three';
import { makeCast } from '../kit/cast.js';
import { Poses, over } from '../kit/poses.js';
import { aimAt, focusOn } from '../kit/camera.js';
import { noise1 } from '../kit/core.js';
import { kf, F, zoomBlur, dirBlur } from '../kit/edit_fx.js';
import { drawSpiralClock, cardTex } from '../kit/edit_tex.js';
import { applyEnv } from '../kit/materials.js';

export function buildClockScene(ctx) {
  const scene = new THREE.Scene(); scene.background = new THREE.Color('#000');
  applyEnv(scene, { intensity: 0.5 });
  const ch = makeCast('chatgpt'); ch.place(0, 0, 0.28); scene.add(ch.root);
  const camera = new THREE.PerspectiveCamera(34, ctx.aspect, 0.05, 60);
  scene.add(camera);
  // clock backdrop: a camera-locked plane, redrawn per frame
  const S = 1024, cv = document.createElement('canvas'); cv.width = cv.height = S;
  const cg = cv.getContext('2d');
  const ctex = new THREE.CanvasTexture(cv); ctex.colorSpace = THREE.SRGBColorSpace; ctex.anisotropy = 4;
  const dist = 12, h = 2 * dist * Math.tan((34 * Math.PI) / 360) * 1.35;
  const bg = new THREE.Mesh(new THREE.PlaneGeometry(h, h), new THREE.MeshBasicMaterial({ map: ctex, depthWrite: false, color: new THREE.Color(0.95, 0.95, 0.95) }));
  bg.position.set(0, 0, -dist); bg.renderOrder = -1; camera.add(bg);
  // cards
  const cards = [];
  for (let i = 0; i < 9; i++) {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(0.13, 0.18), new THREE.MeshStandardMaterial({ map: cardTex(i), roughness: 0.5, side: THREE.DoubleSide }));
    scene.add(m); cards.push(m);
  }
  const key = new THREE.DirectionalLight('#fff3e2', 3.0); key.position.set(-2, 3, 4); scene.add(key);
  const rim = new THREE.DirectionalLight('#8affc8', 2.0); rim.position.set(2, 2, -3); scene.add(rim);
  scene.add(new THREE.HemisphereLight('#e8e4d8', '#202020', 0.9));
  const tmp = new THREE.Vector3(), v2 = new THREE.Vector3();
  let blur = { z: 0, rot: 0, dx: 0, dy: 0 };
  function update(f) {
    const t = f / 30;
    ch.setPose(over(Poses.stand(t, { seed: 6 }), { headY: -0.12, headZ: 0.05, headX: 0.06, spineY: 0.0, armL: [0.25, 0.1, 0], armR: [0.25, 0.1, 0] }));
    const head = ch.headWorld();
    // camera
    camera.fov = 34;
    const d = kf([[1178, 3.2], [1182, 2.5, 'outCubic'], [1198, 2.3, 'linear'], [1205, 2.0, 'inQuad']], f);
    const roll = kf([[1178, -0.9], [1182, 0.02, 'outCubic'], [1198, -0.03], [1205, -0.45, 'inQuad']], f) + 0.01 * noise1(f * 0.1, 3);
    const sx = kf([[1178, 0.75], [1182, 0.44, 'outCubic'], [1198, 0.43], [1205, 0.6, 'inQuad']], f);
    const sy = kf([[1178, 0.6], [1182, 0.28, 'outCubic'], [1198, 0.27], [1205, 0.4, 'inQuad']], f);
    aimAt(camera, tmp.set(head.x + 0.12, head.y - 0.3, head.z + d), head, { sx, sy, roll });
    focusOn(camera, head);
    // clock: slow turn, then the zoom into the spiral
    const zoom = kf([[1178, -0.6], [1182, 0, 'outCubic'], [1198, 0.12, 'linear'], [1205, 1.2, 'inCubic']], f);
    const rot = kf([[1178, -1.4], [1182, 0, 'outCubic'], [1205, 0.25]], f);
    drawSpiralClock(cg, S, S, { cx: 0.47, cy: 0.47, R: 0.4, zoom, rot, k: 0.6, ox: -0.22, oy: 0.2, spin: 0.35 });
    ctex.needsUpdate = true;
    // cards fly from lower right of the frame across the lower left, tumbling
    cards.forEach((c, i) => {
      const u = (f - 1178.5 - i * 0.45) / 6; // 0..1 flight
      c.visible = u > 0 && u < 1;
      if (!c.visible) return;
      const a = -0.4 + i * 0.35;
      c.position.set(head.x - 0.15 - 0.9 * u + 0.12 * Math.sin(a * 3), head.y - 0.55 + 0.9 * u + 0.15 * Math.cos(a * 2), head.z + 0.55 + 0.2 * Math.sin(i));
      c.rotation.set(u * 6 + i, u * 4 - i, u * 5 + a);
    });
    blur = {
      z: kf([[1178, 0.25], [1182, 0.02, 'outQuad'], [1184, 0], [1201, 0], [1205, 0.18, 'inQuad']], f),
      rot: kf([[1178, 0.6], [1182, 0.0, 'outQuad'], [1201, 0], [1205, 0.25, 'inQuad']], f),
      dx: kf([[1180, -0.06], [1182, -0.02], [1183, 0], [1203, 0], [1205, 0.06]], f),
    };
  }
  const post = { shadowTint: [0.0, 0.006, 0.003], dof: { aperture: 0.35, maxBlur: 8, range: 0.2 }, bloomStrength: 0.45, bloomThreshold: 1.0, exposure: 1.4, vignette: 0.4, saturation: 1.0, contrast: 1.1, grain: 0.025 };
  return { scene, camera, post, update, blur: () => blur };
}

export default {
  id: 's30',
  build(ctx) {
    const s = buildClockScene(ctx);
    return {
      scene: s.scene, camera: s.camera, post: s.post,
      update(tl, dur, ctx) { s.update(F(ctx)); },
      overlay(g, tl, dur, ctx) {
        const b = s.blur();
        zoomBlur(g, ctx.clip, { amount: b.z, rot: b.rot, cx: 0.4, cy: 0.55, n: 12 });
        dirBlur(g, ctx.clip, { dx: b.dx, n: 8 });
      },
    };
  },
};

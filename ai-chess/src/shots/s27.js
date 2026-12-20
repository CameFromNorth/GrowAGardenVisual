// s27 (36.900–38.000, frames 1107–1139): ChatGPT stands hugging the Earth in front of a wall of the word CHECKMATE.
// 1107–1110 lands out of the flash with a zoom-settle (blurred), then a slow sway; Earth turns slowly.
import * as THREE from 'three';
import { makeCast } from '../kit/cast.js';
import { Poses, over } from '../kit/poses.js';
import { aimAt, focusOn } from '../kit/camera.js';
import { noise1 } from '../kit/core.js';
import { kf, F, zoomBlur } from '../kit/edit_fx.js';
import { makeEarth } from '../kit/edit_sets.js';
import { checkmateWall, ensureFonts } from '../kit/edit_tex.js';
import { applyEnv } from '../kit/materials.js';

export async function buildHugScene(ctx) {
  await ensureFonts();
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#05070d');
  const wall = new THREE.Mesh(new THREE.PlaneGeometry(4.8, 4.8), new THREE.MeshBasicMaterial({ map: checkmateWall({ cols: 4, rows: 19, color: '#3a3e49', bg: '#060709' }), color: new THREE.Color(0.85, 0.85, 0.9) }));
  wall.position.set(0, 1.25, -2.2); scene.add(wall);
  // sparkles in front of the wall
  const n = 70, pos = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) { pos[i * 3] = (Math.sin(i * 12.9898) * 43758.5453 % 1) * 2.0; pos[i * 3 + 1] = 0.2 + Math.abs(Math.sin(i * 78.233) * 9631.1 % 1) * 2.2; pos[i * 3 + 2] = -1.9 + (Math.sin(i * 3.7) * 0.2); }
  const sp = new THREE.BufferGeometry(); sp.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  const spark = new THREE.Points(sp, new THREE.PointsMaterial({ color: new THREE.Color(2.2, 2.2, 2.4), size: 0.012, sizeAttenuation: true }));
  scene.add(spark);
  const ch = makeCast('chatgpt'); ch.place(0, 0, 0.3); scene.add(ch.root);
  const earth = makeEarth(0.34, { atmo: 0.4 }); scene.add(earth.group);
  applyEnv(scene, { intensity: 0.45 });
  scene.add(new THREE.HemisphereLight('#bfd2ff', '#1a2024', 1.4));
  const key = new THREE.DirectionalLight('#fff4e6', 3.4); key.position.set(-2, 3, 4); scene.add(key);
  const rim = new THREE.DirectionalLight('#7dffc0', 2.5); rim.position.set(2.5, 2, -3); scene.add(rim);
  const camera = new THREE.PerspectiveCamera(30, ctx.aspect, 0.05, 50);
  const post = { shadowTint: [0.0, 0.006, 0.003], dof: { aperture: 0.5, maxBlur: 7, range: 0.2 }, bloomStrength: 0.45, bloomThreshold: 1.0, exposure: 1.5, vignette: 0.4, saturation: 1.1, contrast: 1.08, grain: 0.025 };
  const tmp = new THREE.Vector3();
  function pose(f) {
    const t = f / 30;
    ch.root.rotation.y = 0.3 + 0.05 * Math.sin(t * 2.4);
    ch.setPose(over(Poses.stand(t, { seed: 2 }), {
      armR: [1.25, -0.6 + 0.03 * Math.sin(t * 3), 0.7], armL: [0.5, 0.25, 0], headX: 0.06, headY: -0.08 + 0.04 * Math.sin(t * 2.4), spineX: 0.04,
    }));
    // earth sits in the arms: in front of the belly, toward his left (screen right)
    ch.root.updateWorldMatrix(true, true);
    const c = ch.chestWorld(tmp);
    const yaw = ch.root.rotation.y;
    earth.group.position.set(c.x + Math.cos(yaw) * 0.16 + Math.sin(yaw) * 0.34, c.y - 0.04, c.z - Math.sin(yaw) * 0.16 + Math.cos(yaw) * 0.34);
    earth.spin(1.2 + t * 0.45);
    earth.group.rotation.x = 0.35;
  }
  function frame(f) {
    camera.fov = 30 * kf([[1107, 0.8], [1111, 1, 'outCubic']], f);
    const head = ch.headWorld();
    const p = tmp.set(0.15 + 0.03 * noise1(f * 0.05, 3), 1.05 + 0.02 * noise1(f * 0.05, 5), 4.25);
    aimAt(camera, p, head, { sx: 0.4, sy: 0.17, roll: 0.012 * Math.sin(f / 30 * 2.1) });
    focusOn(camera, earth.group.position);
  }
  return { scene, camera, post, ch, earth, pose, frame };
}

export default {
  id: 's27',
  async build(ctx) {
    const s = await buildHugScene(ctx);
    return {
      scene: s.scene, camera: s.camera, post: s.post,
      update(tl, dur, ctx) { const f = F(ctx); s.pose(f); s.frame(f); },
      overlay(g, tl, dur, ctx) {
        const f = F(ctx);
        zoomBlur(g, ctx.clip, { amount: kf([[1107, 0.07], [1110, 0, 'outQuad']], f), cy: 0.45, n: 10 });
      },
    };
  },
};

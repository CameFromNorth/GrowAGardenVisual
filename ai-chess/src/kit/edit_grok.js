// Edit (outro) set for s33–s34: giant Grok holds a white cube on his palm; tiny ChatGPT stands on it.
// Blue cloudy studio backdrop with a faint clock and a bright spot behind Grok's head.
import * as THREE from 'three';
import { makeCast } from './cast.js';
import { Poses, over } from './poses.js';
import { cloudyBackdrop } from './edit_tex.js';
import { applyEnv } from './materials.js';

export function buildGrokCube(ctx) {
  const scene = new THREE.Scene(); scene.background = new THREE.Color('#000');
  applyEnv(scene, { intensity: 0.08, sky: 0 });
  const grok = makeCast('grok', { scale: 1.7 }); grok.place(1.5, -0.7, -1.7); scene.add(grok.root);
  const gpt = makeCast('chatgpt', { scale: 0.42 }); scene.add(gpt.root);
  const cube = new THREE.Mesh(new THREE.BoxGeometry(0.48, 0.48, 0.48), new THREE.MeshStandardMaterial({ color: '#f4f6f8', roughness: 0.55 }));
  cube.castShadow = cube.receiveShadow = true; scene.add(cube);
  const bdMat = new THREE.MeshBasicMaterial({ map: cloudyBackdrop({ spot: [0.62, 0.38], base: '#23426f', hi: '#a6c6ee', dark: '#060b16' }), color: new THREE.Color(1, 1, 1) });
  const backdrop = new THREE.Mesh(new THREE.PlaneGeometry(9, 9), bdMat);
  backdrop.position.set(-0.3, 2.2, -3.6); backdrop.scale.setScalar(1.3); scene.add(backdrop);
  const key = new THREE.DirectionalLight('#fff6ea', 3.4); key.position.set(-2.5, 5, 2.5); key.castShadow = true; key.shadow.mapSize.set(1024, 1024);
  Object.assign(key.shadow.camera, { left: -2, right: 2, top: 2, bottom: -2 }); scene.add(key);
  const back = new THREE.DirectionalLight('#9fc0ff', 2.0); back.position.set(1, 3, -4); scene.add(back);
  scene.add(new THREE.HemisphereLight('#d6d4c8', '#050605', 0.35));
  const face = new THREE.SpotLight('#e8eeff', 14, 6, 0.5, 0.6, 1.5); scene.add(face, face.target);
  const gptRim = new THREE.PointLight('#7dffc0', 0.25, 0.45, 2); scene.add(gptRim);
  function pose(f) {
    const t = f / 30;
    grok.setPose(over(Poses.stand(t, { seed: 3, amp: 0.5 }), { armL: [1.3 + 0.01 * Math.sin(t * 1.3), 0.12, 0], armR: [0.15, 0.05, 0], headX: 0.4, headY: 0.75, spineX: 0.1, spineY: 0.15 }));
    const hand = grok.handWorld('L');
    cube.position.set(hand.x - 0.1, hand.y + 0.05, hand.z);
    cube.rotation.y = grok.root.rotation.y + 0.15;
    gpt.place(cube.position.x - 0.02, cube.position.z + 0.04, 0.55, cube.position.y + 0.24);
    gpt.setPose(over(Poses.stand(t, { seed: 8 }), { armL: [0.12, 0.08, 0], armR: [0.12, 0.08, 0], headX: -0.08, headY: 0.15 }));
    const kh = grok.headWorld(); face.position.set(kh.x - 1.2, kh.y + 0.3, kh.z + 2.2); face.target.position.copy(kh);
    const gh = gpt.headWorld(); gptRim.position.set(gh.x - 0.15, gh.y + 0.05, gh.z - 0.15);
  }
  const camera = new THREE.PerspectiveCamera(24, ctx.aspect, 0.02, 60);
  return { scene, camera, grok, gpt, cube, bdMat, pose, key, back };
}

// Test rig: Elin close-ups with several expressions + all presets lineup. Not part of the film.
import * as THREE from 'three';
import { makeCharacter, Poses } from '../kit/character.js';
import { makeLantern, keepUpright } from '../kit/props.js';

export default {
  id: 'test_faces',
  build(ctx) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x2a3050);
    const cam = new THREE.PerspectiveCamera(30, ctx.aspect, 0.1, 100);
    const exprs = ['neutral', 'happy', 'laugh', 'sad', 'tearful', 'scared', 'awe', 'determined', 'smirk', 'cold', 'closed', 'pale'];
    const chars = exprs.map((e, i) => {
      const row = Math.floor(i / 3);
      const c = makeCharacter('elin'); c.place((i % 3 - 1) * 0.92, row * 1.0, 0);
      c.root.position.y = -row * 0.78; // choir rows: lower rows closer to camera
      scene.add(c.root); c.setExpression(e, 0.5, { blink: false }); return c;
    });
    const key = new THREE.DirectionalLight(0xfff0e0, 2.2); key.position.set(2, 3, 5); scene.add(key);
    scene.add(new THREE.HemisphereLight(0x99aaff, 0x443322, 1.2));
    return { scene, camera: cam, post: { bloomStrength: 0.2, vignette: 0.1 },
      update(t) {
        chars.forEach((c) => c.setPose({}));
        cam.position.set(0, 0.6, 11); cam.lookAt(0, -0.2, 1.5);
      } };
  },
};

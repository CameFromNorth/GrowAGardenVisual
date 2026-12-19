// Test rig for the spirit beasts (not part of the film).
// --dur 10..16 selects the page (fox, hawk, bear grids; 13 fox, 14 hawk perched, 15 hawk spread, 16 bear close-ups); --tl = time.
import * as THREE from 'three';
import { makeFireFox, makeStormHawk, makeStoneBear } from '../kit/beasts.js';
import { makeCharacter, Poses } from '../kit/character.js';

export default {
  id: 'test_beasts',
  build(ctx) {
    const page = Math.round(ctx.shot.end - ctx.shot.start) - 10 + (Math.round(ctx.shot.end - ctx.shot.start) >= 13 ? 10 : 0); // --dur 10..13 selects the page
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x141a30);
    const cam = new THREE.PerspectiveCamera(30, ctx.aspect, 0.1, 200);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(80, 80), new THREE.MeshStandardMaterial({ color: 0x3a3c48, roughness: 0.9 }));
    floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; scene.add(floor);
    const key = new THREE.DirectionalLight(0xb8c4ff, 1.4); key.position.set(-4, 8, 6); key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024); Object.assign(key.shadow.camera, { left: -8, right: 8, top: 8, bottom: -8 }); scene.add(key);
    scene.add(new THREE.HemisphereLight(0x5a6aa8, 0x2a1a14, 0.8));
    const items = [];
    const grid = (k, sx, sz) => [((k % 2) - 0.5) * sx, 0, (Math.floor(k / 2) - 0.5) * -sz];
    let kid = null;
    if (page === 0) {
      const states = [{}, { sit: 1 }, { bow: 1 }, { walk: 1 }];
      states.forEach((s, k) => { const f = makeFireFox({ light: k === 0 }); const p = grid(k, 1.25, 1.6); f.group.position.set(...p); f.group.rotation.y = 0.7; scene.add(f.group); items.push([f, s]); });
      cam.position.set(0, 3.0, 10.5); cam.lookAt(0, 0.4, 0);
    } else if (page === 1) {
      const states = [{}, { spread: 0.55, talons: 0.3 }, { fly: 1, flap: 1 }, { bow: 1, spread: 0.3 }];
      states.forEach((s, k) => { const f = makeStormHawk({ light: k === 0 }); const p = grid(k, 1.45, 1.4); f.group.position.set(p[0], k === 2 ? 0.4 : 0, p[2]); f.group.rotation.y = 0.6; scene.add(f.group); items.push([f, s]); });
      cam.position.set(0, 2.6, 10.5); cam.lookAt(0, 0.5, 0);
    } else if (page === 2) {
      const states = [{}, { headDown: 1 }, { bow: 1 }, { assemble: 0.55 }];
      states.forEach((s, k) => { const f = makeStoneBear({ scale: 0.5, light: k === 0 }); const p = grid(k, 2.0, 2.6); f.group.position.set(...p); f.group.rotation.y = 0.55; scene.add(f.group); items.push([f, s]); });
      kid = makeCharacter('smallBoy').place(-0.35, 2.4, 0.4); scene.add(kid.root);
      cam.position.set(0, 5, 16); cam.lookAt(0, 0.6, 0);
    } else if (page === 13) { // fox close-up
      const f = makeFireFox(); f.group.rotation.y = -0.5; scene.add(f.group); items.push([f, {}]);
      cam.position.set(2.4, 1.0, 3.0); cam.lookAt(0, 0.55, -0.2);
    } else if (page === 14) { // hawk close-up (perched on a post)
      const post = new THREE.Mesh(new THREE.BoxGeometry(0.2, 1.2, 0.2), new THREE.MeshStandardMaterial({ color: 0x553a2a })); post.position.y = 0.6; scene.add(post);
      const h = makeStormHawk(); h.group.position.set(0, 1.2, 0); h.group.rotation.y = 0.2; scene.add(h.group); items.push([h, { spread: 0.55, look: [0.3, 0] }]);
      cam.position.set(1.6, 1.8, 2.4); cam.lookAt(0, 1.55, 0);
    } else if (page === 15) { // hawk spread close-up
      const h = makeStormHawk(); h.group.position.set(0, 1.0, 0); h.group.rotation.y = 0.25; scene.add(h.group); items.push([h, { fly: 1, flap: 0.0, spread: 1 }]);
      cam.position.set(0, 2.6, 4.2); cam.lookAt(0, 1.2, 0);
    } else { // bear close-up with the small boy
      const b = makeStoneBear({ scale: 1.25 }); b.group.rotation.y = 0.45; scene.add(b.group); items.push([b, {}]);
      kid = makeCharacter('smallBoy').place(1.2, 4.0, -2.6); scene.add(kid.root);
      cam.position.set(9, 2.0, 9); cam.lookAt(0, 1.6, 0);
    }
    return {
      scene, camera: cam, post: { bloomStrength: 0.6 },
      update(t) {
        const tt = t;
        items.forEach(([b, s]) => b.update(tt, s));
        if (kid) { kid.setPose(Poses.idle(tt)); kid.setExpression('awe', tt); }
      },
    };
  },
};

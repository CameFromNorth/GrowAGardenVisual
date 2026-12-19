// Test rig: pose library on Elin (front 3/4 view). Not part of the film.
import * as THREE from 'three';
import { makeCharacter, Poses } from '../kit/character.js';
import { makeLantern, keepUpright } from '../kit/props.js';

const POSES = [
  ['idle', (t) => Poses.idle(t)], ['both', (t) => Poses.holdLantern(t, { height: 'both' })], ['chest', (t) => Poses.holdLantern(t, { height: 'chest' })],
  ['high', (t) => Poses.holdLantern(t, { height: 'high' })], ['bothHigh', (t) => Poses.holdLantern(t, { height: 'bothHigh' })], ['raiseBoth', (t) => Poses.raiseArms(t)], ['point', (t) => Poses.point(t)],
  ['laugh', (t) => Poses.laugh(t)], ['cheer', (t) => Poses.cheer(t)], ['bow', (t) => Poses.bow(t)],
  ['kneel', (t) => Poses.kneel(t)], ['clutch', (t) => Poses.clutch(t)], ['walk', (t) => Poses.walk(t)],
  ['run', (t) => Poses.run(t)], ['fall', (t) => Poses.fall(t)], ['slump', (t) => Poses.slump(t)],
];
export default {
  id: 'test_poses',
  build(ctx) {
    const scene = new THREE.Scene(); scene.background = new THREE.Color(0x30365a);
    const cam = new THREE.PerspectiveCamera(30, ctx.aspect, 0.1, 100);
    const page = Math.floor(ctx.t + 1000 + 1e-6); // test: captureShot tl selects the page (6 per page)
    const items = POSES.slice(page * 6, page * 6 + 6).map(([n, f], i) => {
      const c = makeCharacter('elin'); const row = Math.floor(i / 3);
      c.place((i % 3 - 1) * 1.5, row * 1.2, 0.6); c.root.position.y = -row * 1.9; scene.add(c.root);
      const l = makeLantern({ light: false }); c.hand('R').add(l.group);
      return { c, f, l };
    });
    scene.add(new THREE.HemisphereLight(0xccd8ff, 0x554433, 1.6));
    const d = new THREE.DirectionalLight(0xffffff, 2); d.position.set(3, 4, 6); scene.add(d);
    return { scene, camera: cam, post: { bloomStrength: 0.2, vignette: 0 },
      update(t) {
        items.forEach(({ c, f, l }) => { c.setPose(f(t)); c.setExpression('neutral', t); keepUpright(l.group); l.setGlow(1, t); });
        cam.position.set(0.8, 0.6, 9.5); cam.lookAt(0, -0.6, 0.6);
      } };
  },
};

// Test rig: one pose per render, chosen by captureShot local time = index into POSES (see test_poses.js).
import * as THREE from 'three';
import { makeCharacter, Poses } from '../kit/character.js';
import { makeLantern, keepUpright } from '../kit/props.js';
const POSES = [
  ['both', (t) => Poses.holdLantern(t, { height: 'both' })], ['bothHigh', (t) => Poses.holdLantern(t, { height: 'bothHigh' })],
  ['raiseBoth', (t) => Poses.raiseArms(t)], ['high', (t) => Poses.holdLantern(t, { height: 'high' })], ['cheer', (t) => Poses.cheer(t)], ['clutch', (t) => Poses.clutch(t)],
];
export default {
  id: 'test_pose1',
  build(ctx) {
    const idx = Math.round(ctx.t + 1000);
    const scene = new THREE.Scene(); scene.background = new THREE.Color(0x30365a);
    const cam = new THREE.PerspectiveCamera(30, ctx.aspect, 0.1, 100);
    const c = makeCharacter('elin'); scene.add(c.root);
    const l = makeLantern({ light: false, size: 1.3 }); c.hand('R').add(l.group);
    scene.add(new THREE.HemisphereLight(0xccd8ff, 0x554433, 1.6));
    const d = new THREE.DirectionalLight(0xffffff, 2); d.position.set(3, 4, 6); scene.add(d);
    const yaw = (ctx.cache.get('poseYaw') ?? 0.35);
    return { scene, camera: cam, post: { bloomStrength: 0.2, vignette: 0 },
      update(t) {
        c.setPose(Poses.over(Poses.idle(0), POSES[idx][1](0))); c.root.rotation.y = yaw; c.setExpression('neutral', 0); keepUpright(l.group); l.setGlow(1, 0);
        cam.position.set(0, 1.3, 6.5); cam.lookAt(0, 1.0, 0);
      } };
  },
};

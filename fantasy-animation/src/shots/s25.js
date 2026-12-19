// s25 — End card backdrop: pure black, the golden eye of the Chained One in the upper middle, slowly
// closing to a glowing slit behind the card text (drawn by overlay.js drawEndCard: 43–61 % height).
import * as THREE from 'three';
import { makeDragon } from '../kit/dragon.js';
import { ease, invLerp, lerp, aimAt, V3, smoothstep, keyframes } from '../kit/core.js';
import { makeParticles } from '../kit/fx.js';

export default {
  id: 's25',
  build(ctx) {
    const scene = new THREE.Scene(); scene.background = new THREE.Color(0x000000);
    const camera = new THREE.PerspectiveCamera(30, ctx.aspect, 0.1, 500);
    const dr = makeDragon(ctx, { body: false, chains: false, eyeLight: false });
    scene.add(dr.group);
    // pure-black card: no environment reflections on the scales (keep only the eye and faint gold edges)
    dr.group.traverse((o) => { if (o.isMesh && o.material && o.material.envMap) { o.material.envMapIntensity = 0.05; } });
    scene.add(new THREE.HemisphereLight(0x2a3050, 0x000000, 0.25));
    const embers = makeParticles({ kind: 'ember', count: 90, seed: 25, center: [0, -14, 0], box: [40, 34, 20], colors: [0xffb040, 0xff8a20, 0xffd080], size: 0.18, speed: 2.2, amp: 1.2, intensity: 3.5, opacity: 0.8 });
    let eye = null, dir = null;
    return {
      scene, camera,
      post: { exposure: 1.0, bloomStrength: 0.85, bloomRadius: 0.6, bloomThreshold: 0.85, vignette: 0.6, grain: 0.03 },
      update(t, dur) {
        const open = keyframes([[0, 0.85], [0.9, 0.8], [dur - 0.35, 0.05, 'inOutCubic'], [dur, 0.03]], t);
        dr.update(t, { eyeOpen: open, pupil: lerp(0.08, 0.35, smoothstep(1.0, 2.4, t)), glow: 0.9, scaleGlow: 0.1, runeGlow: 0, saccade: 0.4, breath: 0.5 });
        if (!eye) { eye = dr.eyeWorld(V3()); dir = dr.eyeDirWorld(V3()); embers.points.position.copy(eye).addScaledVector(dir, 6); embers.points.quaternion.setFromUnitVectors(V3(0, 0, 1), dir); scene.add(embers.points); }
        embers.update(t);
        const k = ease.inOutSine(invLerp(0, dur, t));
        const pos = eye.clone().addScaledVector(dir, lerp(46, 42, k));
        pos.y += 0.5;
        aimAt(camera, pos, eye, { sy: 0.22, sx: 0.5 });
      },
    };
  },
};

// s21 (30.000–31.367) "That, my friend…": close on ChatGPT's head and the bishop held beside it; the camera tilts and
// cranes down onto the bishop on the fist (macro depth of field at the end), drifting around it.
import * as THREE from 'three';
import { storyStage, V3 } from '../kit/story.js';
import { Poses, over } from '../kit/poses.js';
import { aimAt, frontOf, handheld } from '../kit/camera.js';
import { talk } from '../kit/shotkit.js';
import { clamp, ease, lerp } from '../kit/core.js';

export default {
  id: 's21',
  build(ctx) {
    const S = storyStage(ctx, { mood: 'green', W: 'chatgpt', B: null, gpt: null, look: 'close' });
    return {
      scene: S.scene, camera: S.camera, post: S.post,
      update(tl, dur, c) {
        S.begin(tl);
        const ai = S.W, cam = S.camera, C = S.chess;
        const t = S.abs(tl);
        const a = talk(S.words, t);
        ai.setPose(over(Poses.sit(tl + 7, { seed: 3 }), {
          armL: [1.95 + 0.03 * Math.sin(tl * 2.2), 0.8, 0], armR: [1.15, 0.25, 0],
          headY: 0.14 + 0.05 * a, headZ: -0.06 + 0.05 * a, headX: -0.04 + 0.06 * a, spineX: 0.04, spineY: 0.05,
        }));
        const bishop = C.at('b5');
        if (bishop) { bishop.scale.multiplyScalar(2.2); C.holdInHand(bishop, ai, 'L', { mode: 'fist', yaw: -0.5 }); } // hero-sized in the hand, like the reference
        const fist = ai.fistTopWorld('L');
        const piece = bishop ? new THREE.Box3().setFromObject(bishop).getCenter(V3(0, 0, 0)) : fist.clone();
        const head = ai.headWorld();
        const u = clamp(tl / dur);
        const k = ease.inOutCubic(clamp((u - 0.25) / 0.75));
        cam.fov = lerp(38, 34, k);
        const from = frontOf(ai, 1.85, { side: -0.05, up: -0.02 });
        const to = piece.clone().add(V3(-0.78, 0.36, -0.1)); // in front of and above the bishop, looking down a little
        const pos = from.lerp(to, k).add(handheld(tl + 13, 0.005));
        const tgt = head.clone().add(piece).multiplyScalar(0.5).lerp(piece.clone().add(V3(0, -0.03, 0)), k);
        aimAt(cam, pos, tgt, { sx: 0.5, sy: lerp(0.42, 0.45, k) });
        cam.userData.focus = pos.distanceTo(piece);
        c.post.aperture = lerp(0.45, 1.2, k); c.post.maxBlur = lerp(9, 18, k);
      },
    };
  },
};

// s08 (7.100–8.833) "…there's one way to checkmate in two moves": the audience's first good look at the position.
// High over Dad's left shoulder, the camera swoops down across the board (fast at first, easing out) and settles low
// over White's queen on c4 looking into Black's queenside (Kc8, Rd8, Nd7, Bb5 in between). Macro depth of field.
import * as THREE from 'three';
import { storyStage, V3 } from '../kit/story.js';
import { Poses, over } from '../kit/poses.js';
import { handheld } from '../kit/camera.js';
import { clamp, ease } from '../kit/core.js';

export default {
  id: 's08',
  build(ctx) {
    const S = storyStage(ctx, { mood: 'warm', gpt: 'standing', look: 'close', post: { exposure: 1.5 } });
    const C = S.chess;
    const sq = (s, y = 0) => C.squareWorld(s, new THREE.Vector3(), y);
    const path = new THREE.CatmullRomCurve3([V3(1.85, 3.3, 1.3), V3(1.2, 2.35, 1.0), V3(0.62, 1.6, 0.72), V3(0.3, 1.36, 0.6)]);
    const look = new THREE.CatmullRomCurve3([V3(-0.1, 0.92, 0.05), sq('c6'), sq('c7', 0.04), sq('c8', 0.06)]);
    return {
      scene: S.scene, camera: S.camera, post: S.post,
      update(tl, dur) {
        S.begin(tl);
        const { W: dad, B: man, gpt, camera: cam } = S;
        dad.setPose(over(Poses.sit(tl + 8, { seed: 4 }), { headX: 0.35, headY: 0.4, spineX: 0.1, armL: [1.1, 0.05, 0], armR: [1.12, 0.0, 0] }));
        man.setPose(over(Poses.sit(tl, { seed: 2 }), { headX: 0.1, armR: [1.1, 0.0, 0] }));
        gpt.setPose(over(Poses.stand(tl), { headX: 0.35, headY: 0.3 }));
        const u = clamp(tl / dur);
        const k = 1 - Math.pow(1 - u, 1.7); // fast swoop, long ease into the close
        const pos = path.getPoint(k).add(handheld(tl + 2, 0.004));
        const tgt = look.getPoint(k);
        cam.fov = 44 - 8 * k;
        cam.position.copy(pos); cam.up.set(0, 1, 0); cam.lookAt(tgt);
        cam.rotateZ(0.14 * (1 - k) - 0.04); cam.updateProjectionMatrix(); cam.updateMatrixWorld();
        cam.userData.focus = pos.distanceTo(sq('c7', 0.05));
      },
    };
  },
};

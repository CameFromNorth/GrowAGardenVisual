// s17 (17.800–19.017) ChatGPT (in Dad's seat, the board in the foreground) "…one I throw away…": wide on ChatGPT, then
// the camera rises over the board to top-down and pushes into the white queen on c4, spinning so that White ends at
// the bottom. The LAST frame matches the 2D lead's s18 first frame (read from s18.js via matchBoard2D). The picture
// box squeezes early -> late at 18.02–18.27 (squeezeBox), like the reference.
import * as THREE from 'three';
import { storyStage, V3 } from '../kit/story.js';
import { Poses, over } from '../kit/poses.js';
import { handheld } from '../kit/camera.js';
import { matchBoard2D, poseFrom, lerpPose, setPose, camPose, talk } from '../kit/shotkit.js';
import { BOXES, squeezeBox } from '../boxes.js';
import { clamp, ease, lerp, smoothstep } from '../kit/core.js';
import S18 from './s18.js';

export default {
  id: 's17',
  box: 'early',
  boxAt: (tl, dur, t) => squeezeBox(t),
  build(ctx) {
    const S = storyStage(ctx, { mood: 'green', W: 'chatgpt', B: null, gpt: null, look: 'medium' });
    let P = null;
    const C = poseFrom(ctx.aspect, (cam) => { P = matchBoard2D(cam, S.chess, S18, { box: BOXES.early, fov: 40 }).P; });
    const upC = new THREE.Vector3(0, 1, 0).applyQuaternion(C.quat); upC.y = 0; upC.normalize();
    const aEnd0 = Math.atan2(upC.z, upC.x);
    const aEnd = Math.atan2(Math.sin(aEnd0), Math.cos(aEnd0)); // shortest spin from a = 0 (+X)
    const Dc = C.pos.distanceTo(P);
    const T0 = V3(0.45, 1.3, 0.0);
    const tmp = new THREE.PerspectiveCamera();
    return {
      scene: S.scene, camera: S.camera, post: S.post,
      update(tl, dur, c) {
        S.begin(tl);
        const ai = S.W, cam = S.camera;
        const t = S.abs(tl);
        const a = talk(S.words, t);
        const lean = ease.inOutCubic(clamp((tl - 0.35) / 0.4));
        ai.setPose(over(Poses.sit(tl + 2, { seed: 3 }), {
          armL: [lerp(1.3, 1.25, lean) + 0.1 * a, lerp(0.75, 0.35, lean), 0], armR: [lerp(1.3, 1.25, lean) + 0.1 * a, lerp(0.75, 0.35, lean), 0],
          spineX: lerp(0.02, 0.3, lean), headX: lerp(-0.06, 0.4, lean) + 0.06 * a, headZ: -0.1 * (1 - lean),
        }));
        // camera: spherical rig around a target that slides from ChatGPT onto c4
        const k2 = clamp((tl - 0.45) / (dur - 1 / 30 - 0.45));
        const kr = ease.inOutCubic(clamp(k2 / 0.6));               // rise to (near) top-down
        const kz = ease.inOutCubic(k2);                             // push + spin
        const T = T0.clone().lerp(P, ease.inOutCubic(clamp(k2 / 0.8)));
        const D = Math.exp(lerp(Math.log(lerp(3.05, 2.85, clamp(tl / 0.45))), Math.log(Dc), kz));
        const e = lerp(0.22 + 0.06 * clamp(tl / 0.45), Math.PI / 2 - 0.12, kr);
        const az = lerp(0, aEnd, ease.inOutCubic(clamp((k2 - 0.4) / 0.6))); // spin only once we are (nearly) overhead
        const f = V3(Math.cos(az), 0, Math.sin(az));
        tmp.aspect = cam.aspect; tmp.fov = lerp(44, 40, kz);
        tmp.position.copy(T).addScaledVector(f, -D * Math.cos(e)).add(V3(0, D * Math.sin(e), 0));
        tmp.up.copy(V3(0, Math.cos(e), 0).addScaledVector(f, Math.sin(e)));
        tmp.lookAt(T);
        if (tl < 0.45) { tmp.rotateX(0.12 * (1 - tl / 0.45)); } // wide: keep ChatGPT's head in the upper frame
        tmp.updateMatrixWorld();
        setPose(cam, lerpPose(camPose(tmp), C, smoothstep(0.82, 1, k2)));
        const h = handheld(tl + 5, 0.006 * (1 - k2)); cam.position.add(h); cam.updateMatrixWorld();
        cam.userData.focus = tl < 0.45 ? cam.position.distanceTo(ai.faceWorld()) : cam.position.distanceTo(T);
      },
    };
  },
};

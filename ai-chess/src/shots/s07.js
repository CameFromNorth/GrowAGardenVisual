// s07 (5.083–7.100) "Dad can't even look": Dad close-up turns his head away and lifts a hand (5.1–5.9),
// whip-pan right (5.95–6.10) onto ChatGPT standing beside him, leaning in to camera with an open-hand gesture
// ("it's your turn, there's…"), whip out to the right at 7.08.
import { storyStage, V3 } from '../kit/story.js';
import { Poses, over } from '../kit/poses.js';
import { aimAt, handheld } from '../kit/camera.js';
import { whip, smearPx, poseFrom, lerpPose, setPose, talk } from '../kit/shotkit.js';
import { clamp, ease, lerp } from '../kit/core.js';

export default {
  id: 's07',
  build(ctx) {
    const S = storyStage(ctx, { mood: 'warm', gpt: 'standing', look: 'close' });
    const aspect = S.camera.aspect;
    S.gpt.place(1.55, 1.35, -Math.PI / 2 - 0.62, 0); // cheated toward the camera for this angle
    const T_WHIP = 5.95 - S.shotStart, T_OUT = 7.075 - S.shotStart;
    return {
      scene: S.scene, camera: S.camera, post: S.post,
      update(tl, dur, c) {
        S.begin(tl);
        const { W: dad, B: man, gpt, camera: cam } = S;
        const t = S.abs(tl);
        // Dad: lowers his head and raises his left hand to shield his eyes (5.1–5.9); the hand drops out once we whip away
        const turn = ease.inOutCubic(clamp((tl - 0.05) / 0.75));
        const hand = ease.outCubic(clamp((tl - 0.2) / 0.55)) * (1 - clamp((tl - T_WHIP - 0.05) / 0.15));
        dad.setPose(over(Poses.sit(tl + 6, { seed: 4 }), {
          headX: lerp(0.25, 0.5, turn), headY: lerp(-0.18, 0.28, turn), headZ: lerp(0.04, -0.1, turn), spineX: 0.06 + 0.06 * turn, spineY: 0.08 * turn,
          armL: [lerp(1.0, 2.55, hand), lerp(0.1, -0.45, hand), 0], armR: [0.98, 0.1, 0],
        }));
        man.setPose(over(Poses.sit(tl), { armR: [1.2, 0.0, 0], spineX: 0.12 }));
        // ChatGPT: leans in to camera, open hand toward the board on the words
        const a = talk(S.words, t);
        // ChatGPT swings in from the background to a close lean (6.0–6.5), then talks with head tilts on the words
        const lean = ease.outBack(clamp((tl - T_WHIP + 0.05) / 0.5));
        const gx = lerp(2.25, 1.55, lean), gz = lerp(1.75, 1.35, lean);
        gpt.place(gx, gz, Math.atan2(-0.1 - gx, 0.0 - gz) + 0.15 * (1 - lean), 0); // faces the camera
        const wp = Math.sin((t - 6.1) * 5.2);
        gpt.setPose(over(Poses.stand(tl), {
          spineX: 0.3 * lean, spineY: 0.12 * wp * lean, headX: 0.05 + 0.1 * a, headY: 0.05 - 0.12 * wp * lean, headZ: (-0.14 + 0.2 * Math.max(0, wp)) * lean + 0.06 * a,
          armR: [lerp(0.15, 1.35, lean) + 0.15 * a, lerp(0.08, -0.25, lean), 0], armL: [lerp(0.15, 0.55, lean), 0.15, 0],
        }));
        // camera: A = Dad close-up (from the board, his left 3/4), B = ChatGPT medium, whip A->B then out
        const camPos = V3(-0.62, 1.64, -0.55);
        const face = dad.faceWorld();
        const A = poseFrom(aspect, (k) => { k.fov = 46; aimAt(k, camPos.clone().add(V3(0.08 * clamp(tl / 0.9), 0, 0)), face.clone().add(V3(0, -0.08, 0.12)), { sx: 0.64, sy: 0.44 }); });
        const gh = gpt.headWorld();
        const B = poseFrom(aspect, (k) => { k.fov = 44; aimAt(k, camPos.clone().add(V3(0.25 + 0.12 * clamp((tl - T_WHIP) / 1.1), 0.05, 0.35)), gh.clone().add(V3(0, -0.12, 0)), { sx: 0.5, sy: 0.38 }); });
        const w = whip(tl, T_WHIP, 0.15, 1);
        dad.setVisible(w.k < 0.5); // after the whip Dad sits right in front of the lens (the old skin block)
        setPose(cam, lerpPose(A, B, w.k));
        const ang = A.quat.angleTo(B.quat);
        const wo = whip(tl, T_OUT, 0.12, 0.7);
        cam.rotateY(-wo.off); cam.updateMatrixWorld();
        const h = handheld(tl + 3, 0.006); cam.position.add(h); cam.updateMatrixWorld();
        if (w.k < 0.5) S.lightFace(face, cam.position, 1.6, { up: 0.15, dist: 0.5 });
        cam.userData.focus = w.k < 0.5 ? cam.position.distanceTo(face) : cam.position.distanceTo(gh);
        c.post.smear = [smearPx(w.vel * ang + wo.vel, cam.fov), 0];
      },
    };
  },
};

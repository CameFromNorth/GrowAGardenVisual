// s01 (0.000–0.383) The hook. High angle looking down on worried Dad (right of the sidebar), ChatGPT standing behind
// him, the Man's fist with the house keys already entering at the right edge, the board in the foreground.
// Sharp handheld push-in; whip-pan right only over the last ~2–3 frames (smear), into the s02 keys insert.
// The Man's arm here is a detached arm prop (the rig's arm can't reach this framing from his seat).
import { storyStage, V3 } from '../kit/story.js';
import { Poses, over } from '../kit/poses.js';
import { aimAt, handheld } from '../kit/camera.js';
import { whip, smearPx, screenPoint } from '../kit/shotkit.js';
import { makeArmProp, makeKeys, hangAt } from '../kit/props.js';
import { lerp } from '../kit/core.js';

export default {
  id: 's01',
  build(ctx) {
    const S = storyStage(ctx, { mood: 'warm', gpt: 'standing', keys: false, look: 'close' });
    if (S.lib.chairs.W) S.lib.chairs.W.visible = false; // its tall back would hide ChatGPT from this angle (seat is below frame)
    S.gpt.place(2.3, -0.5, -Math.PI / 2 + 0.25, 0); // behind Dad, over his right shoulder (screen left of his head, like the reference)
    const arm = makeArmProp({ skin: '#d6a891', sleeve: '#17181d', cuff: '#e4e6e8', scale: 0.72 });
    const keys = makeKeys({ px: 0.016 });
    S.scene.add(arm.root, keys);
    return {
      scene: S.scene, camera: S.camera, post: S.post,
      update(tl, dur, c) {
        S.begin(tl);
        const { W: dad, B: man, gpt, camera: cam } = S;
        dad.setPose(over(Poses.sit(tl + 3, { seed: 4 }), { headX: 0.24, headY: -0.22, headZ: 0.06, spineX: 0.1, armL: [1.02, 0.1, 0], armR: [1.02, 0.1, 0] }));
        man.setPose(over(Poses.sit(tl), { armR: [1.0, 0.0, 0], spineX: 0.15 }));
        gpt.setPose(over(Poses.stand(tl), { headX: 0.3, headY: 0.05, armL: [0.2, 0.08, 0], armR: [0.25, 0.08, 0] }));
        const k = tl / dur;
        const face = dad.faceWorld();
        cam.fov = lerp(52, 49, k);
        const pos = V3(lerp(-0.75, -0.66, k), 2.2, lerp(-0.12, -0.13, k));
        aimAt(cam, pos, face.clone().add(V3(0.05, -0.02, 0)), { sx: 0.54, sy: 0.52 });
        const h = handheld(tl + 11, 0.005); cam.position.add(h); cam.updateMatrixWorld();
        // the Man's fist + keys, placed in screen space (right edge, drifting in), before the whip rotates the camera
        const fist = screenPoint(cam, lerp(0.99, 0.93, k), lerp(0.3, 0.33, k), 1.0);
        const shoulder = screenPoint(cam, 1.6, 0.46, 0.95);
        arm.aim(fist, fist.clone().sub(shoulder), 0.25);
        hangAt(keys, arm.fistWorld().add(V3(0, -arm.F * 0.55, 0)), -Math.PI / 2 + 0.25, 0.12 * Math.sin(tl * 9 + 0.6) - 0.05);
        const w = whip(tl, dur - 0.095, 0.16, 0.7); // last ~3 frames: swing right (toward the keys)
        cam.rotateY(-w.off); cam.updateMatrixWorld();
        S.lightFace(face, cam.position, 0.9, { up: 0.15, dist: 0.35 });
        cam.userData.focus = cam.position.distanceTo(face);
        c.post.smear = [smearPx(w.vel, cam.fov), 0];
      },
    };
  },
};

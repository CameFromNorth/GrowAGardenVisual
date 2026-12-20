// s06 (3.533–5.083) The Man grins and holds the house keys up in his right hand, gloating; board in the foreground.
// Medium close-up, slightly low, gentle handheld drift; the keys swing; small head bobs on the narration beats.
import { storyStage, V3 } from '../kit/story.js';
import { Poses, over } from '../kit/poses.js';
import { aimAt, focusOn, frontOf, handheld } from '../kit/camera.js';
import { talk, screenPoint } from '../kit/shotkit.js';
import { makeArmProp, makeKeys, hangAt } from '../kit/props.js';
import { lerp } from '../kit/core.js';

export default {
  id: 's06',
  build(ctx) {
    const S = storyStage(ctx, { mood: 'warm', W: null, gpt: null, keys: false, look: 'close' });
    // the keys fist is a detached arm prop, big in the foreground (left-centre) like the reference; the rig's right
    // arm is hidden and the prop's long sleeve runs back toward his right shoulder
    S.B.arms.R.visible = false;
    const arm = makeArmProp({ skin: '#d6a891', sleeve: '#17181d', cuff: '#e4e6e8', len: 0.9 });
    const keys = makeKeys({ px: 0.024 });
    S.scene.add(arm.root, keys);
    return {
      scene: S.scene, camera: S.camera, post: S.post,
      update(tl, dur) {
        S.begin(tl);
        const { B: man, camera: cam } = S;
        const t = S.abs(tl);
        const a = talk(S.words, t); // gloating bobs on the beats
        const shake = 0.12 * Math.sin(tl * 9) * Math.exp(-((tl - 0.9) ** 2) * 6); // little jingle mid-shot
        man.setPose(over(Poses.sit(tl, { seed: 2 }), {
          headY: 0.14 + 0.05 * Math.sin(tl * 1.3), headX: -0.04 - 0.07 * a, headZ: -0.06 + 0.05 * Math.sin(tl * 2.1),
          spineX: 0.05 - 0.03 * a, armR: [2.05 + 0.06 * Math.sin(tl * 2.4) + shake, 0.22, 0], armL: [1.0, 0.05, 0],
        }));
        const k = tl / dur;
        cam.fov = 36;
        const pos = frontOf(man, lerp(3.05, 2.9, k), { side: 0.3, up: 0.0 }).add(handheld(tl + 5, 0.012));
        aimAt(cam, pos, man.headWorld().add(V3(0, -0.12, 0)), { sy: 0.42, sx: 0.7 });
        const fist = screenPoint(cam, lerp(0.42, 0.44, k) + 0.01 * Math.sin(tl * 2.4), 0.34 - 0.02 * Math.sin(tl * 2.4) - 0.04 * shake, 2.35);
        const sh = man.shoulderWorld('R');
        arm.aim(fist, fist.clone().sub(sh), 0.5);
        hangAt(keys, arm.fistWorld().add(V3(0, -arm.F * 0.55, 0)), Math.PI / 2 - 0.3, 0.12 * Math.sin(tl * 3.4) + shake);
        S.lightFace(man.faceWorld(), cam.position, 1.4, { up: 0.25, dist: 0.6 });
        focusOn(cam, man.faceWorld());
      },
    };
  },
};

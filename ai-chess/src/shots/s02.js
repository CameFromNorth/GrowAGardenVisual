// s02 (0.383–0.767) Hands-and-keys insert: no faces. Two big blocky fists come in from the top over the board —
// the Man's fist holding the house keys large in the centre (keys hanging, swinging), his other fist upper left —
// dark background, the board low behind them. Whip-in from s01 (settles in ~0.1 s), then a slow push.
// The arms are detached arm props (the rig can't reach this framing).
import { storyStage, V3 } from '../kit/story.js';
import { aimAt, handheld } from '../kit/camera.js';
import { whip, smearPx, screenPoint } from '../kit/shotkit.js';
import { makeArmProp, makeKeys, hangAt } from '../kit/props.js';
import { lerp } from '../kit/core.js';

export default {
  id: 's02',
  build(ctx) {
    const S = storyStage(ctx, { mood: 'warm', W: null, B: null, gpt: null, keys: false, look: 'medium', post: { exposure: 1.12 } });
    const armK = makeArmProp({ skin: '#d6a891', sleeve: '#17181d', cuff: '#e4e6e8', scale: 0.72 });
    const armO = makeArmProp({ skin: '#cf9f88', sleeve: '#17181d', cuff: '#e4e6e8', scale: 0.72 });
    const keys = makeKeys({ px: 0.026 });
    S.scene.add(armK.root, armO.root, keys);
    return {
      scene: S.scene, camera: S.camera, post: S.post,
      update(tl, dur, c) {
        S.begin(tl);
        const cam = S.camera;
        const k = tl / dur;
        cam.fov = 44;
        // low, from Dad's side of the table, looking across the board into the dark room
        const pos = V3(lerp(1.8, 1.7, k), 1.72, lerp(-0.12, -0.1, k)).add(handheld(tl + 4, 0.006));
        aimAt(cam, pos, V3(-0.3, 1.25, 0.0), { sx: 0.5, sy: 0.42 });
        // fists placed in screen space (before the whip), drifting a little; arms reach in from the top
        const bob = 0.012 * Math.sin(tl * 7);
        const fK = screenPoint(cam, lerp(0.64, 0.61, k), 0.34 + bob, 1.05);
        armK.aim(fK, fK.clone().sub(screenPoint(cam, 1.2, -0.15, 1.1)), 0.65);
        const fO = screenPoint(cam, lerp(0.38, 0.4, k), 0.13 - bob, 1.3);
        armO.aim(fO, fO.clone().sub(screenPoint(cam, -0.05, -0.3, 1.35)), -0.55);
        hangAt(keys, armK.fistWorld().add(V3(0, -armK.F * 0.55, 0)), -Math.PI / 2 + 0.3 + 0.1 * Math.sin(tl * 3), 0.22 * Math.sin(tl * 6 + 0.8));
        S.lightFace(fK, cam.position, 0.7, { up: 0.1, dist: 0.45 });
        const w = whip(tl, -0.1, 0.2, 0.55); // arriving: the offset runs out over the first ~0.1 s
        cam.rotateY(0.55 - w.off); cam.updateMatrixWorld();
        cam.userData.focus = cam.position.distanceTo(fK);
        c.post.smear = [smearPx(w.vel, cam.fov), 0];
      },
    };
  },
};

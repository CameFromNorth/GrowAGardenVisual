// s01 — HOOK. Elin alone under the Great Tree with a dark lantern, head lowered; the other children
// flank her with their glowing spirit beasts. Slow push-in. (Hook headline drawn by overlay.js.)
import * as THREE from 'three';
import { buildSquare } from '../kit/env_square.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { makeLantern, keepUpright, pendulum } from '../kit/props.js';
import { makeFireFox, makeStormHawk, makeStoneBear } from '../kit/beasts.js';
import { ease, lerp, invLerp, aimAt, V3 } from '../kit/core.js';
import { handheld } from '../kit/fx.js';

export default {
  id: 's01',
  build(ctx) {
    const scene = new THREE.Scene();
    const sq = buildSquare(ctx, { scene, shadowCenter: [0, 0, 6], shadowRadius: 16 });
    const dT = sq.daisTop;
    const camera = new THREE.PerspectiveCamera(32, ctx.aspect, 0.1, 2000);

    // --- Elin (centre front of the dais), dark lantern
    const elin = makeCharacter('elin').place(0, 5.25, 0, dT);
    scene.add(elin.root);
    const lan = makeLantern({ light: false, seed: 3, size: 1.35 });
    elin.hand('R').add(lan.group);

    // --- the chosen children with their beasts, a little behind her
    const baker = makeCharacter('bakerSon').place(-1.95, 4.15, 0.35, dT);
    const duke = makeCharacter('dukeDaughter').place(1.9, 4.1, -0.4, dT);
    const boy = makeCharacter('smallBoy').place(3.4, 6.9, -0.5, 0);
    scene.add(baker.root, duke.root, boy.root);
    const bl = makeLantern({ light: false, seed: 5 }); baker.hand('L').add(bl.group);
    const dl = makeLantern({ light: false, seed: 6 }); duke.hand('L').add(dl.group);

    const fox = makeFireFox({ scale: 0.85 }); fox.group.position.set(-1.25, dT, 5.0); fox.group.rotation.y = 0.9; scene.add(fox.group);
    const hawk = makeStormHawk({ scale: 0.8 }); scene.add(hawk.group);
    const bear = makeStoneBear({ scale: 0.62 }); bear.group.position.set(4.6, 0, 5.2); bear.group.rotation.y = -0.55; scene.add(bear.group);

    // --- crowd ring (sides + far back)
    const crowd = sq.populateCrowd({ count: 26, rMin: 9.5, rMax: 15, a0: -1.45, a1: 1.45, seed: 11, exclude: [{ x: 0, z: 12, r: 4.5 }] });

    // face fill for Elin (soft cool key so the face reads while she is "unlit")
    const fill = new THREE.PointLight(0xaac0ff, 7, 9, 1.5); fill.position.set(0.6, 2.6, 8.4); scene.add(fill);
    const rim = new THREE.PointLight(0xffa860, 6, 6, 1.6); rim.position.set(-1.2, 3.2, 3.6); scene.add(rim);

    const hawkPerch = new THREE.Object3D(); duke.hand('L').add(hawkPerch);
    return {
      scene, camera,
      post: { exposure: 1.0, bloomStrength: 0.55, vignette: 0.5 },
      update(t, dur, ctx) {
        sq.update(t);
        // Elin: lowered head, lantern held low in both hands, slight sway
        const p = Poses.over(Poses.idle(t, { seed: 3, amp: 0.6 }), Poses.holdLantern(t, { height: 'both' }));
        p.headX = 0.42 + Math.sin(t * 0.9) * 0.02; p.spineX = 0.1;
        elin.setPose(p);
        elin.setExpression('sad', t, { look: [0, 0.6] });
        keepUpright(lan.group, pendulum(t, 0.04, 0.7), pendulum(t, 0.03, 0.6, 1));
        lan.setGlow(0, t);

        baker.setPose(Poses.over(Poses.idle(t, { seed: 1 }), Poses.holdLantern(t, { hand: 'L', height: 'low' })));
        baker.lookAt(fox.group.position.clone().add(V3(0, 0.6, 0)), 0.8);
        baker.setExpression('happy', t + 1);
        keepUpright(bl.group); bl.setGlow(0.9, t);

        const dp = Poses.over(Poses.idle(t, { seed: 2 }), { armL: [1.25, 0.25, 0, 1.0] });
        duke.setPose(dp);
        duke.setExpression('smirk', t + 2, { look: [1, -0.5] });
        keepUpright(dl.group); dl.setGlow(0.9, t);
        // hawk perched on her raised forearm
        duke.root.updateMatrixWorld(true);
        const perch = hawkPerch.getWorldPosition(V3());
        hawk.group.position.copy(perch).add(V3(0, 0.08, 0));
        hawk.group.rotation.y = 0.5;
        hawk.update(t, { flap: 0.0, fly: 0.0 });
        duke.lookAt(hawk.group.position.clone().add(V3(0, 0.5, 0)), 0.6);

        boy.setPose(Poses.idle(t, { seed: 4 }));
        boy.lookAt(V3(4.6, 2.2, 6.4), 0.9);
        boy.setExpression('awe', t + 3);

        fox.update(t, { walk: 0 });
        bear.update(t, {});
        crowd.update(t, { mode: 'watch', look: [0, 1.8, 5.2] });

        // camera: slow push-in on Elin, face kept around 38% height
        const k = ease.inOutSine(invLerp(0, dur, t));
        const head = V3(0, dT + 1.75, 5.25);
        const pos = V3(lerp(0.45, 0.2, k), lerp(1.55, 1.75, k), lerp(14.6, 11.4, k)).add(handheld(t, 0.03));
        aimAt(camera, pos, elin.headWorld(V3()), { sx: 0.5, sy: lerp(0.4, 0.37, k) });
      },
    };
  },
};

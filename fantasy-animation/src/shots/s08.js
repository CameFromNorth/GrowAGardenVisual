// s08 — "Her cloak was patched. Her hands were shaking."
// A (0 – 1.68 s): close on the stitched patches of her cloak from behind; camera drifts up her back to
//   her shoulder, the glowing dais and the chosen children waiting beyond.
// B (1.68 s – end, on "Her hands"): low close-up of her blocky hands trembling (~9 Hz) around the dark
//   lantern's handle; the lantern rattles; her worried face looks down at it from the top of frame.
import * as THREE from 'three';
import { buildSquare } from '../kit/env_square.js';
import { Poses, gripProp } from '../kit/character.js';
import { keepUpright } from '../kit/props.js';
import { ease, lerp, invLerp, aimAt, V3, smoothstep, subCut, clamp } from '../kit/core.js';
import { handheld } from '../kit/fx.js';
import { buildCeremonyCast, shiver, rattle, breathe, addBreath } from '../kit/x_ceremony_common.js';

const CUT = 1.68;
const POS = { x: 0.0, z: 10.4 }; // foot of the dais, facing the tree (-Z)

export default {
  id: 's08',
  build(ctx) {
    const scene = new THREE.Scene();
    const sq = buildSquare(ctx, { scene, shadowCenter: [0, 0, 7], shadowRadius: 10 });
    const camera = new THREE.PerspectiveCamera(40, ctx.aspect, 0.05, 2000);
    const cast = buildCeremonyCast(ctx, sq, scene, { owners: true, beasts: true, crowd: { count: 30 } });
    const { elin, lantern, crowd, rich } = cast;
    sq.lights.warmR.visible = false;
    rich.forEach((r) => { r.root.visible = false; });
    // back-light so the cloak texture reads from behind (warm, from the crowd side)
    const back = new THREE.PointLight(0xffc890, 6, 6, 1.6); back.position.set(-0.9, 2.3, 12.6); scene.add(back);
    // soft cool fill on her front (hands/face) from the tree side
    const fill = new THREE.PointLight(0xc8d8ff, 5, 5, 1.6); fill.position.set(0.9, 1.9, 8.6); scene.add(fill);
    const br = addBreath(ctx, scene, [elin], { rate: 0.45 });
    return {
      scene, camera,
      post: { exposure: 1.02, bloomStrength: 0.5, vignette: 0.52 },
      update(t, dur, ctx) {
        sq.update(t);
        const c = subCut(t, dur, [0, CUT, dur], true);
        elin.place(POS.x, POS.z, Math.PI, 0);
        // pose: hands together in front, gripping the lantern handle; trembling
        let p = Poses.over(Poses.idle(t, { seed: 3, amp: 0.5 }), Poses.holdLantern(t, { height: 'both' }));
        p.grip = 1;
        p = Poses.add(p, breathe(t, 2.2, 0.55));
        const shake = c.index === 0 ? 0.5 : 1.25 + 0.25 * Math.sin(t * 3.1);
        p = Poses.add(p, shiver(t, { amp: shake }));
        p.headX = (c.index === 0 ? 0.05 : 0.42) + Math.sin(t * 1.3) * 0.02;
        if (c.index === 0) p.headY = -0.35 * smoothstep(0.5, 1.3, c.t); // glances back over her shoulder
        elin.setPose(p);
        const rr = rattle(t, { amp: c.index === 0 ? 0.4 : 1.1 });
        gripProp(elin, lantern.group, { hands: 'both', mode: 'hang' });
        lantern.group.rotateX(rr[0]); lantern.group.rotateZ(rr[1]);
        lantern.setGlow(0, t);
        // swallow / mouth tremble: alternate nervous mouth shapes in B
        const ex = c.index === 1 && Math.floor(c.t * 4.5) % 3 === 2 ? 'sad' : 'nervous';
        elin.setExpression(ex, t, { look: [0, 1] });

        cast.updateOwners(t, { smirk: 0.2 });
        crowd.update(t, { mode: 'watch', look: [0, 1.5, POS.z] });
        br.update(t);
        rich.forEach((r, i) => { r.setPose(Poses.idle(t, { seed: 20 + i })); r.lookAt(elin.headWorld(V3()), 0.8); r.setExpression('smirk', t + i); });

        if (c.index === 0) {
          // behind her: start low on the mid-back patches, rise toward the shoulder; dais beyond
          const k = ease.inOutSine(c.p);
          const target = V3(POS.x + 0.02, lerp(0.62, 0.95, k), POS.z);
          const cpos = V3(POS.x + lerp(-0.45, -0.75, k), lerp(1.0, 1.35, k), POS.z + lerp(3.4, 3.0, k)).add(handheld(t, 0.012));
          camera.fov = 40;
          aimAt(camera, cpos, target, { sx: 0.52, sy: lerp(0.36, 0.42, k) });
        } else {
          // low, in front: hands + rattling lantern at ~36–50 %, her face looking down at the top
          const k = ease.inOutSine(c.p);
          elin.root.updateMatrixWorld(true);
          const hand = elin.hand('R').getWorldPosition(V3());
          const cpos = V3(POS.x + lerp(1.35, 1.15, k), lerp(1.45, 1.45, k), POS.z - lerp(2.45, 2.2, k)).add(handheld(t, 0.01));
          camera.fov = 40;
          aimAt(camera, cpos, hand.add(V3(0, -0.2, 0)), { sx: 0.5, sy: 0.42 });
        }
      },
    };
  },
};

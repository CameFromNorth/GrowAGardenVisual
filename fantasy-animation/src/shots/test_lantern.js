// Test rig: close-up (~2 m) of children holding lit lanterns in the square (lantern exposure check).
import * as THREE from 'three';
import { buildSquare } from '../kit/env_square.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { makeLantern, keepUpright } from '../kit/props.js';
import { aimAt, V3 } from '../kit/core.js';
export default {
  id: 'test_lantern',
  build(ctx) {
    const scene = new THREE.Scene();
    const sq = buildSquare(ctx, { scene, shadowCenter: [0, 0, 5], shadowRadius: 10 });
    const camera = new THREE.PerspectiveCamera(40, ctx.aspect, 0.1, 2000);
    const kids = [['smallBoy', 0.25, 'chest'], ['bakerSon', -0.3, 'both']].map(([n, a, h], i) => {
      const c = makeCharacter(n); c.place(Math.sin(a) * 5, Math.cos(a) * 5, a, sq.daisTop); scene.add(c.root);
      const l = makeLantern({ light: true, size: 1.3, seed: i }); c.hand('R').add(l.group); return { c, l, h };
    });
    return { scene, camera, update(t) {
      sq.update(t);
      kids.forEach(({ c, l, h }, i) => { c.setPose(Poses.over(Poses.idle(t, { seed: i }), Poses.holdLantern(t, { height: h }))); c.setExpression('happy', t); keepUpright(l.group); l.setGlow(1, t); });
      aimAt(camera, V3(0.9, 2.1, 6.9), kids[0].c.headWorld(V3()), { sy: 0.4, sx: 0.55 });
    } };
  },
};

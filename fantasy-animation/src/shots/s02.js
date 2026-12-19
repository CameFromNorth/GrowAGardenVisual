// s02 — Grand establishing shot: crane down over the rooftops toward the glowing Great Tree and the
// crowded square; mountains, stars, bunting.
import * as THREE from 'three';
import { buildSquare } from '../kit/env_square.js';
import { ease, lerp, invLerp, aimAt, V3, keyframes } from '../kit/core.js';
import { handheld } from '../kit/fx.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { makeLantern, keepUpright } from '../kit/props.js';

export default {
  id: 's02',
  build(ctx) {
    const scene = new THREE.Scene();
    const sq = buildSquare(ctx, { scene, shadowCenter: [0, 0, 8], shadowRadius: 38 });
    const camera = new THREE.PerspectiveCamera(52, ctx.aspect, 0.5, 3000);
    // big crowd filling the square (front half most visible)
    const crowdA = sq.populateCrowd({ count: 44, rMin: 8.5, rMax: 19, a0: -1.6, a1: 1.6, seed: 21, childFrac: 0.3 });
    const crowdB = sq.populateCrowd({ count: 16, rMin: 9, rMax: 16, a0: 1.7, a1: 4.6, seed: 22, childFrac: 0.3 });
    // the waiting children on the dais (small, readable silhouettes with lit lanterns)
    const spots = sq.daisSpots(5, { radius: 4.9, a0: -0.7, a1: 0.7 });
    const kids = ['richKid1', 'dukeDaughter', 'bakerSon', 'smallBoy', 'richKid2'].map((n, i) => {
      const c = makeCharacter(n);
      c.place(spots[i].x, spots[i].z, spots[i].yaw, spots[i].y); scene.add(c.root);
      const l = makeLantern({ light: false, seed: i, size: 1.3 }); c.hand('R').add(l.group);
      return { c, l };
    });
    // keep light count low for this wide shot
    sq.lights.warmR.visible = false;
    return {
      scene, camera,
      post: { exposure: 1.08, bloomStrength: 0.7, vignette: 0.42 },
      update(t, dur) {
        sq.update(t);
        crowdA.update(t, { mode: 'watch', look: [0, 2.5, 0] });
        crowdB.update(t, { mode: 'idle' });
        kids.forEach(({ c, l }, i) => { c.setPose(Poses.over(Poses.idle(t, { seed: i }), Poses.holdLantern(t, { height: 'chest' }))); c.setExpression('neutral', t + i); keepUpright(l.group); l.setGlow(0.9, t + i); });
        const k = ease.inOutCubic(invLerp(0, dur, t));
        // crane: high above the southern rooftops -> down to the edge of the crowd
        // stay above the southern roof ridges (houses at r≈33-44, z≈30-44) until past them, then crane down
        const kd = ease.inOutCubic(invLerp(0.55, 1, t / dur)); // slow crane-down over the last ~2.5 s
        const camY = lerp(lerp(31, 20.5, Math.min(1, k / 0.86)), 8.5, kd);
        const pos = V3(lerp(-5, 2.5, k), camY, lerp(62, 27, k)).add(handheld(t, 0.06));
        const subject = V3(0, lerp(9.5, 7.0, k), 0);
        aimAt(camera, pos, subject, { sy: lerp(0.52, 0.42, k), roll: lerp(-0.03, 0, k) });
      },
    };
  },
};


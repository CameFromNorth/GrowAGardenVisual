// s03 — "They light a lantern beneath the Great Tree, and call out into the dark."
// Line of children on the dais; lanterns flare to life one by one, then are lifted toward the dark.
// Tracking shot along the line at face height, lantern light on faces; crowd watching beyond.
import * as THREE from 'three';
import { buildSquare } from '../kit/env_square.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { makeLantern, keepUpright, pendulum } from '../kit/props.js';
import { ease, lerp, invLerp, clamp, aimAt, V3, smoothstep } from '../kit/core.js';
import { handheld, makeParticles } from '../kit/fx.js';

const LINE = ['richKid2', 'dukeDaughter', 'bakerSon', 'smallBoy', 'richKid1', 'richKid3'];

export default {
  id: 's03',
  build(ctx) {
    const scene = new THREE.Scene();
    const sq = buildSquare(ctx, { scene, shadowCenter: [0, 0, 5], shadowRadius: 14 });
    const camera = new THREE.PerspectiveCamera(44, ctx.aspect, 0.1, 2000);
    sq.lights.warmL.visible = false; sq.lights.warmR.visible = false; // lantern lights carry this shot
    const spots = sq.daisSpots(LINE.length, { radius: 4.95, a0: -0.95, a1: 0.95 });
    const kids = LINE.map((n, i) => {
      const c = makeCharacter(n);
      const s = spots[i];
      c.place(s.x, s.z, s.yaw + (i % 2 ? 0.08 : -0.06), s.y); scene.add(c.root);
      const l = makeLantern({ light: i % 2 === 0 || i === 3, seed: i * 7, size: 1.3, range: 5, power: 3.2 });
      c.hand('R').add(l.group);
      return { c, l, s, i, lightAt: 0.05 + (LINE.length - 1 - i) * 0.3 };
    });
    // crowd beyond the line (far side of the arc + front ring)
    const crowd = sq.populateCrowd({ count: 30, rMin: 10.5, rMax: 17, a0: -2.2, a1: 2.2, seed: 31, childFrac: 0.4 });
    // Elin glimpsed in the crowd, clutching her dark lantern
    const elin = makeCharacter('elin'); elin.place(-7.0, 7.9, Math.atan2(6.1, -8.2) * 0 + 0.55, 0); scene.add(elin.root);
    const el = makeLantern({ light: false, size: 1.35 }); elin.hand('R').add(el.group);
    const sparks = makeParticles({ kind: 'ember', count: 60, seed: 3, center: [0, 2.2, 4.9], box: [9, 2.5, 3], colors: [0xffd27a, 0xffb050], size: 0.05, speed: 0.7, amp: 0.5, intensity: 3 });
    scene.add(sparks.points);
    return {
      scene, camera,
      post: { exposure: 1.0, bloomStrength: 0.7, vignette: 0.45 },
      update(t, dur) {
        sq.update(t);
        crowd.update(t, { mode: 'watch', look: [0, 2.2, 4.5] });
        const raiseT = dur * 0.55;
        kids.forEach(({ c, l, i, lightAt }) => {
          const lit = smoothstep(lightAt, lightAt + 0.35, t);
          const flare = Math.exp(-Math.max(0, t - lightAt) * 4) * 0.8 * (t > lightAt ? 1 : 0);
          const up = smoothstep(raiseT + i * 0.06, raiseT + 0.5 + i * 0.06, t);
          let p = Poses.over(Poses.idle(t, { seed: i }), Poses.holdLantern(t, { height: 'chest', seed: i }));
          p = Poses.over(p, Poses.holdLantern(t, { height: 'high', seed: i }), up);
          c.setPose(p);
          c.setExpression(up > 0.5 ? (i === 3 ? 'awe' : 'determined') : (lit > 0.5 ? 'happy' : 'neutral'), t + i * 0.7, { look: [0, up > 0.5 ? -1 : 0] });
          keepUpright(l.group, pendulum(t, 0.05, 0.8, i), pendulum(t, 0.04, 0.7, i + 2));
          l.setGlow(lit + flare, t + i);
        });
        sparks.update(t);
        elin.setPose(Poses.over(Poses.idle(t, { seed: 9, amp: 0.5 }), Poses.clutch(t)));
        elin.lookAt(V3(0, 2.4, 4.9), 0.7);
        elin.setExpression('sad', t);
        keepUpright(el.group); el.setGlow(0, t);
        // track along the line, right-to-left, at face height, slightly outside the dais
        const k = ease.inOutSine(invLerp(0, dur, t));
        const look = lerp(0.95, -0.75, k);
        const ang = look + 0.22;
        const R = 9.2;
        const pos = V3(Math.sin(ang) * R, 2.15 + Math.sin(k * Math.PI) * 0.12, Math.cos(ang) * R).add(handheld(t, 0.025)); pos.y += 0.2;
        const subject = V3(Math.sin(look) * 4.9, sq.daisTop + 1.55, Math.cos(look) * 4.9);
        aimAt(camera, pos, subject, { sy: 0.42, sx: 0.5 });
      },
    };
  },
};

// s24 — "And the king who forged those chains... turned pale."
// A: over the king's shoulder on the royal balcony — the Great Tree's glow stutters and flickers across the square;
//    his hands tighten on the rail.
// B: slow push-in on his face from the square side: stern -> shaken -> pale on "pale". The warm key dies,
//    flickering teal tree-light takes over, the grade drains of colour.
import * as THREE from 'three';
import { buildSquare } from '../kit/env_square.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { ease, lerp, clamp, aimAt, V3, smoothstep, subCut, noise1 } from '../kit/core.js';
import { handheld } from '../kit/fx.js';

const CUT = 1.7, T_PALE = 3.0;

export default {
  id: 's24',
  build(ctx) {
    const scene = new THREE.Scene();
    const sq = buildSquare(ctx, { scene, shadowCenter: [24, 0, 0], shadowRadius: 16 });
    const camera = new THREE.PerspectiveCamera(42, ctx.aspect, 0.1, 2000);
    const B = sq.balcony.position; // floor centre of the balcony (faces -X, toward the tree)
    const king = makeCharacter('king').place(B.x - 0.45, B.z + 0.1, -Math.PI / 2, B.y); scene.add(king.root);
    // face lights: warm key from the hall door (dies away), cool teal flicker of the tree (takes over)
    const warm = new THREE.PointLight(0xffb070, 0, 6, 1); warm.position.set(B.x - 1.6, B.y + 2.4, B.z - 1.4); scene.add(warm);
    const cool = new THREE.PointLight(0x7ff0e0, 0, 9, 1); cool.position.set(B.x - 3.2, B.y + 2.0, B.z + 0.9); scene.add(cool);
    const flick = (t) => {
      const k = smoothstep(0.7, 1.5, t);
      const stutter = (noise1(t * 13, 8) > 0.25 ? 1 : 0) * 0.35 + Math.max(0, noise1(t * 5, 3)) * 0.4;
      return 1 - k * clamp(0.25 + stutter, 0, 0.8);
    };

    return {
      scene, camera,
      post: { exposure: 1.0, bloomStrength: 0.6, vignette: 0.52 },
      update(t, dur, ctx) {
        const g = flick(t);
        sq.setTreeGlow(g);
        sq.update(t);
        const pale = smoothstep(T_PALE - 0.4, T_PALE + 0.5, t);
        warm.intensity = lerp(2.2, 0.25, pale);
        cool.intensity = (0.6 + 1.6 * g) * lerp(0.6, 1.1, pale);
        // grade drains and cools as he goes pale
        ctx.post.saturation = lerp(1.1, 0.72, pale);
        ctx.post.highlightTint = [lerp(0.04, -0.02, pale), lerp(0.02, 0.02, pale), lerp(-0.02, 0.05, pale)];
        ctx.post.shadowTint = [0.0, 0.0, lerp(0.06, 0.09, pale)];
        // ---- king: hands on the rail, tightening, leaning in, a shiver once pale
        const grip = smoothstep(1.0, 1.6, t);
        const lean = smoothstep(1.2, 2.2, t) * 0.12 + pale * 0.05;
        const ar = [0.95 + grip * 0.08, 0.14 - grip * 0.04, -0.05, 0.38 + grip * 0.12];
        let p = Poses.idle(t, { seed: 6, amp: 0.5 });
        p = Poses.over(p, { armL: ar.slice(), armR: ar.slice() });
        p.spineX = (p.spineX || 0) + lean; p.headX = (p.headX || 0) - 0.08 + pale * 0.06;
        p.bodyY = (p.bodyY || 0) - 0.02 * grip;
        if (t > T_PALE) p = Poses.add(p, Poses.tremble(t, { amp: 0.35 * pale }));
        king.setPose(p);
        king.lookAt(V3(0, 11, 0), 0.55 + 0.2 * grip);
        const ex = t < 1.5 ? 'stern' : t < 2.5 ? 'cold' : t < T_PALE - 0.15 ? 'surprised' : 'pale';
        king.setExpression(ex, t, { look: [0, -0.2] });
        // ---- camera
        const c = subCut(t, dur, [0, CUT, dur], true);
        const head = king.headWorld(V3());
        if (c.index === 0) {
          // over the shoulder, toward the flickering tree across the square
          const k = ease.inOutSine(c.p);
          const pos = V3(B.x + lerp(1.3, 1.1, k), B.y + lerp(2.55, 2.45, k), B.z + lerp(1.45, 1.25, k)).add(handheld(t, 0.02));
          camera.fov = 44;
          aimAt(camera, pos, V3(0, 9.5, -1), { sx: lerp(0.5, 0.47, k), sy: 0.52, roll: 0.02 });
        } else {
          // from the square side: slow push from a medium to a close-up on his face
          const k = ease.inOutSine(c.p);
          const d = lerp(3.6, 1.75, k);
          const pos = V3(head.x - d, head.y + lerp(-0.15, 0.0, k), head.z + d * 0.28).add(handheld(t, 0.012 + 0.01 * pale, 4));
          camera.fov = 40;
          aimAt(camera, pos, head, { sx: 0.5, sy: lerp(0.4, 0.4, k), roll: -0.015 });
        }
      },
    };
  },
};

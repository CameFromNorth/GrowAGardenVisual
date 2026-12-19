// s24 — "And the king who forged those chains... turned pale."
// A: medium from below-front — the king on the royal balcony; the tremor hits, he steps forward, grips the rail with
//    both fists and stares out toward the lake.
// B: slow push-in on his face: the colour drains to grey-white, brows knit up, pupils shrink, a bead of sweat slides
//    down — dread. The Great Tree's flickering teal light plays over him, the grade drains and cools.
import * as THREE from 'three';
import { buildSquare } from '../kit/env_square.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { registerExpression } from '../kit/faces.js';
import { ease, lerp, clamp, aimAt, V3, smoothstep, subCut, noise1 } from '../kit/core.js';
import { handheld, shake } from '../kit/fx.js';
import { breath, snowfall } from '../kit/weather.js';

const CUT = 1.75, T_QUAKE = 0.45, T_STEP = 0.75, T_PALE = 2.75;
// dread: brows knit up & inward, eyes wide with pin pupils, mouth tight-open, drained skin
registerExpression('x_dread', { open: 1.0, lower: 0.08, browY: 12, browTilt: 0.75, pupil: 0.42, mouth: 'scaredOpen', pale: 1 });
registerExpression('x_dread2', { open: 0.95, lower: 0.12, browY: 10, browTilt: 0.7, pupil: 0.4, mouth: 'flat', pale: 1 });

export default {
  id: 's24',
  build(ctx) {
    const scene = new THREE.Scene();
    const sq = buildSquare(ctx, { scene, shadowCenter: [28, 0, 0], shadowRadius: 12 });
    const camera = new THREE.PerspectiveCamera(42, ctx.aspect, 0.1, 2000);
    // the hall door / tower windows behind him are HDR-bright; tame them for these close framings (shot-local clones)
    const B = sq.balcony.position; // balcony floor centre (faces -X toward the tree); rail ≈ 1.25 m further -X
    const king = makeCharacter('king').place(B.x + 0.1, B.z + 0.1, -Math.PI / 2, B.y); scene.add(king.root);
    const flakes = snowfall(ctx, { density: 0.7, nearFlakes: 0, seed: 24 }); // no near-lens flakes: they became big bokeh discs over his face scene.add(flakes.object);
    const br = breath(ctx, { rate: 0.5, seed: 7, size: 0.1 }); scene.add(br.object);
    // crown sits on the hair, not floating above it
    if (king.acc.crown) king.acc.crown.position.y -= 0.1;
    // shot-local skin materials so the face/head can drain toward grey-white
    const headMats = king.head.material.map((m) => m.clone());
    king.head.material = headMats;
    king.faceM = headMats[4]; // setExpression writes the face map onto this material
    const skin0 = headMats[0].color.clone(), face0 = headMats[4].color.clone();
    const ashen = new THREE.Color('#cfd6d8');
    // sweat bead (child of the head, slides from the temple down the cheek)
    const sweat = new THREE.Mesh(new THREE.SphereGeometry(0.028, 10, 8), new THREE.MeshStandardMaterial({ color: '#dff4ff', roughness: 0.05, metalness: 0.2, emissive: '#6a8090', emissiveIntensity: 0.4, transparent: true, opacity: 0.9 }));
    sweat.scale.set(0.8, 1.15, 0.6); king.head.add(sweat);
    // face lights: warm key from the hall (dies away), flickering cool tree light (takes over)
    const warm = new THREE.PointLight(0xffb070, 0, 6, 1); warm.position.set(B.x - 1.4, B.y + 2.6, B.z - 1.6); scene.add(warm);
    const cool = new THREE.PointLight(0x9fe8f0, 0, 9, 1); cool.position.set(B.x - 3.4, B.y + 1.7, B.z + 1.2); scene.add(cool);
    const flick = (t) => {
      const k = smoothstep(T_QUAKE, T_QUAKE + 0.8, t);
      const stutter = (noise1(t * 13, 8) > 0.25 ? 1 : 0) * 0.35 + Math.max(0, noise1(t * 5, 3)) * 0.4;
      return 1 - k * clamp(0.25 + stutter, 0, 0.8);
    };

    return {
      scene, camera,
      post: { exposure: 1.0, bloomStrength: 0.55, vignette: 0.52 },
      update(t, dur, ctx) {
        const g = flick(t);
        sq.setTreeGlow(g);
        const quake = smoothstep(T_QUAKE - 0.05, T_QUAKE + 0.1, t) * (1 - 0.6 * smoothstep(T_QUAKE + 0.6, dur, t));
        sq.setLanternSwing(1 + quake * 3);
        sq.update(t);
        const pale = smoothstep(T_PALE - 0.35, T_PALE + 0.7, t);
        warm.intensity = lerp(0.45, 0.05, pale);
        cool.intensity = (0.5 + 1.2 * g) * lerp(0.7, 1.15, pale);
        ctx.post.saturation = lerp(1.08, 0.68, pale);
        ctx.post.highlightTint = [lerp(0.04, -0.02, pale), 0.02, lerp(-0.02, 0.05, pale)];
        ctx.post.shadowTint = [0.0, 0.0, lerp(0.06, 0.09, pale)];
        // skin drains toward ashen grey-white
        headMats.forEach((m, i) => { if (i === 4) m.color.copy(face0).lerp(new THREE.Color(0.9, 0.95, 1.0), pale); else m.color.copy(skin0).lerp(ashen, pale * 0.85); });
        // ---- king: steps up to the rail, fists clamp on it, leans out; a shiver once he goes pale
        const step = ease.inOutCubic(clamp((t - T_STEP) / 0.6));
        king.root.position.x = B.x + lerp(0.05, -0.8, step);
        const grip = smoothstep(T_STEP + 0.3, T_STEP + 0.75, t);
        const ar = [lerp(0.25, 0.8, grip), lerp(0.1, 0.16, grip), -0.05, lerp(0.2, 0.25, grip)];
        let p = Poses.idle(t, { seed: 6, amp: 0.5 });
        p = Poses.over(p, { armL: ar.slice(), armR: ar.slice(), grip });
        if (step > 0 && step < 1) p = Poses.add(p, Poses.walk(t, { speed: 1.4, amp: 0.5 * Math.sin(step * Math.PI) }));
        const jolt = t > T_QUAKE ? Math.exp(-(t - T_QUAKE) * 5) * Math.sin((t - T_QUAKE) * 30) : 0;
        p.spineX = (p.spineX || 0) + 0.14 * grip + pale * 0.05 + jolt * 0.06; p.bodyRZ = (p.bodyRZ || 0) + jolt * 0.04;
        p.headX = (p.headX || 0) - 0.06 + pale * 0.08;
        if (t > T_PALE) p = Poses.add(p, Poses.tremble(t, { amp: 0.3 * pale }));
        king.setPose(p);
        // looks round at the tremor, then out toward the lake (north-west), then the stare fixes
        const lookPt = t < T_QUAKE + 0.4 ? V3(B.x - 10, B.y + 1, B.z + 10) : V3(-25, 5, -22);
        king.lookAt(lookPt, t < T_QUAKE ? 0.2 : 0.75 - 0.35 * pale);
        const ex = t < T_QUAKE ? 'stern' : t < T_PALE - 0.5 ? 'cold' : t < T_PALE ? 'scared' : (t < T_PALE + 0.9 ? 'x_dread' : 'x_dread2');
        king.setExpression(ex, t, { look: t < T_PALE ? [-0.5, -0.2] : [-0.2, 0] });
        br.update(t, king);
        // sweat bead: appears on "pale", slides from the temple down the cheek
        const sw = clamp((t - (T_PALE + 0.25)) / 1.4);
        sweat.visible = sw > 0;
        sweat.position.set(0.25 - sw * 0.02, 0.2 - ease.inQuad(sw) * 0.28, 0.305);
        sweat.material.opacity = 0.9 * smoothstep(0, 0.1, sw);
        // ---- camera
        const c = subCut(t, dur, [0, CUT, dur], true);
        const sh = shake(t, 0.05 * quake * (c.index === 0 ? 1 : 0.4), 10, 4);
        const head = king.headWorld(V3());
        if (c.index === 0) {
          // below-front medium: rail, banners, crown and mantle readable
          const k = ease.inOutSine(c.p);
          const pos = V3(B.x - lerp(4.4, 4.0, k), B.y + lerp(0.95, 1.0, k), B.z + lerp(1.1, 0.9, k)).add(handheld(t, 0.02)).add(V3(sh.x, sh.y, sh.z));
          camera.fov = 46;
          aimAt(camera, pos, V3(B.x - 0.5, B.y + 1.6, B.z + 0.1), { sx: 0.5, sy: 0.38, roll: sh.roll });
        } else {
          const k = ease.inOutSine(c.p);
          const d = lerp(3.4, 2.25, k);
          const pos = V3(head.x - d, head.y + lerp(-0.25, -0.08, k), head.z - d * 0.4).add(handheld(t, 0.012 + 0.008 * pale, 4)).add(V3(sh.x, sh.y, sh.z));
          camera.fov = 40;
          aimAt(camera, pos, head, { sx: 0.5, sy: 0.43, roll: -0.015 + sh.roll });
          ctx.post.dof.aperture = 2.0; // shallow: the doorway/tapestry falls soft behind him, flakes bokeh in front
        }
        flakes.update(t, camera);
      },
    };
  },
};

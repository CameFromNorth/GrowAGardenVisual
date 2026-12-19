// s06 — "Even the smallest boy in town woke a bear of stone."
// A: the tiny boy clutching his lantern; the ground trembles, cobblestones lift behind him, he glances back.
// B: low wide — the cobbles fly up and lock into a towering stone bear ("bear"), runes ignite,
//    then the giant gently lowers its head to him ("stone") and he giggles. Scale contrast for charm.
import * as THREE from 'three';
import { buildSquare } from '../kit/env_square.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { makeLantern, keepUpright, pendulum } from '../kit/props.js';
import { makeStoneBear } from '../kit/beasts.js';
import { ease, lerp, clamp, aimAt, V3, smoothstep, subCut } from '../kit/core.js';
import { handheld, shake, makeParticles, makeRing } from '../kit/fx.js';
import { breath } from '../kit/weather.js';

const BOY = { x: 3.0, z: 13.0 };
const BEAR = { x: 3.3, z: 9.15, scale: 1.25 };
const T_ASM0 = 0.75, T_ASM1 = 2.28, T_HEAD = 2.55, CUT = 1.2;

export default {
  id: 's06',
  build(ctx) {
    const scene = new THREE.Scene();
    const sq = buildSquare(ctx, { scene, shadowCenter: [3, 0, 11], shadowRadius: 10 });
    const camera = new THREE.PerspectiveCamera(50, ctx.aspect, 0.1, 2000);
    sq.lights.warmR.visible = false;
    const boy = makeCharacter('smallBoy').place(BOY.x, BOY.z, 0, 0); scene.add(boy.root);
    const br = breath(ctx, { rate: 0.45, seed: 6, size: 0.07 }); scene.add(br.object);
    const lan = makeLantern({ light: true, seed: 7, size: 1.5, power: 3, range: 4 }); boy.hand('R').add(lan.group);
    const bear = makeStoneBear({ scale: BEAR.scale, seed: 31 }); bear.group.position.set(BEAR.x, 0, BEAR.z); bear.group.rotation.y = 0.04; scene.add(bear.group);
    const dust = makeParticles({ kind: 'dust', count: 90, seed: 61, center: [BEAR.x, 0.8, BEAR.z + 0.5], box: [6, 1.6, 6], colors: [0x9a9488, 0x7a7670], size: 0.45, amp: 0.5, intensity: 0.45, opacity: 0, core: 0.05 });
    scene.add(dust.points);
    const ring = makeRing(0x60fff0, { radius: 5, intensity: 1.6 }); ring.mesh.position.set(BEAR.x, 0.04, BEAR.z); scene.add(ring.mesh);
    const crowd = sq.populateCrowd({ count: 26, rMin: 10, rMax: 17, a0: -0.9, a1: 1.6, seed: 61, childFrac: 0.4, exclude: [{ x: BOY.x, z: BOY.z, r: 3.2 }, { x: BEAR.x, z: BEAR.z, r: 4.2 }, { x: 7.5, z: 15, r: 3.5 }] });
    const toBear = Math.atan2(BEAR.x - BOY.x, BEAR.z - BOY.z);

    return {
      scene, camera,
      post: { exposure: 1.02, bloomStrength: 0.6, vignette: 0.46 },
      update(t, dur, ctx) {
        sq.update(t);
        const asm = clamp((t - T_ASM0) / (T_ASM1 - T_ASM0));
        const done = t >= T_ASM1;
        const sinceDone = Math.max(0, t - T_ASM1);
        const quake = smoothstep(T_ASM0 - 0.2, T_ASM0 + 0.3, t) * (1 - smoothstep(T_ASM1, T_ASM1 + 0.5, t)) + Math.exp(-sinceDone * 6) * (done ? 1.6 : 0);
        sq.setLanternSwing(1 + quake * 3);
        // ---- bear
        const hd = smoothstep(T_HEAD, T_HEAD + 0.75, t);
        bear.update(t, { assemble: asm, sinceAssembled: done ? sinceDone : 99, headDown: hd * 0.7, look: [lerp(0, 0.18, hd), lerp(0, 0.1, hd)], tilt: hd * 0.14, glow: 1 });
        dust.update(t); dust.opacity = smoothstep(T_ASM0, T_ASM0 + 0.4, t) * (1 - smoothstep(T_ASM1 + 0.2, T_ASM1 + 1.2, t)) * 0.6 + (done ? Math.exp(-sinceDone * 2) * 0.5 : 0);
        ring.update(clamp(sinceDone / 0.9) * (done ? 1 : 0));
        // ---- boy: clutches lantern, glances back, turns to look up, then giggles and reaches up
        boy.root.rotation.y = 0.32;
        let p = Poses.over(Poses.idle(t, { seed: 4 }), Poses.holdLantern(t, { height: 'both' }));
        if (quake > 0.05 && !done) p = Poses.add(p, Poses.tremble(t, { amp: 0.6 * quake }));
        const awe = smoothstep(T_ASM1 - 0.3, T_ASM1 + 0.2, t);
        p.spineX = lerp(p.spineX || 0, -0.18, awe); p.headX = lerp(p.headX || 0, -0.4, awe);
        const reach = smoothstep(T_HEAD + 0.45, T_HEAD + 0.9, t);
        p = Poses.over(p, { armL: [2.1 + Math.sin(t * 7) * 0.06, 0.25, 0, 0.35] }, reach);
        if (reach > 0) p = Poses.add(p, { bodyY: Math.abs(Math.sin(t * 10)) * 0.025 * reach });
        boy.setPose(p);
        const bearHead = bear.anchors.head.getWorldPosition(V3());
        if (t < 0.85) boy.lookAt(V3(BOY.x, 1.0, BOY.z + 4), 0.5);
        else boy.lookAt(bearHead, smoothstep(0.85, 1.1, t) * (t > T_HEAD + 0.4 ? 0.55 : 0.85));
        const ex = t < 0.8 ? 'neutral' : t < T_ASM1 - 0.1 ? 'scared' : t < T_HEAD + 0.5 ? 'awe' : 'laugh';
        boy.setExpression(ex, t, { look: t < 0.85 ? [0, 0] : [0, -1] });
        br.update(t, boy);
        keepUpright(lan.group, pendulum(t, 0.05 + quake * 0.12, 1.1), pendulum(t, 0.04 + quake * 0.1, 0.9, 2));
        lan.setGlow(0.95, t);
        crowd.update(t, { mode: done ? 'gasp' : 'watch', amount: 1, look: [BEAR.x, 2.5, BEAR.z] });
        // ---- camera
        const c = subCut(t, dur, [0, CUT, dur], true);
        const sh = shake(t, 0.035 * quake, 9, 3);
        const head = boy.headWorld(V3());
        if (c.index === 0) {
          const k = ease.inOutSine(c.p);
          const pos = V3(BOY.x + lerp(0.35, 0.25, k), lerp(0.95, 0.9, k), BOY.z + lerp(2.6, 2.2, k)).add(handheld(t, 0.02)).add(V3(sh.x, sh.y, sh.z));
          camera.fov = 50;
          aimAt(camera, pos, head, { sx: 0.5, sy: lerp(0.5, 0.48, k), roll: sh.roll });
        } else {
          const k = ease.inOutSine(c.p);
          // low 3/4 front: tiny boy at the bottom of frame, the bear towering over him from behind
          const pos = V3(BOY.x + lerp(1.5, 1.3, k), lerp(1.0, 1.05, k), BOY.z + lerp(3.4, 3.0, k)).add(handheld(t, 0.025, 5)).add(V3(sh.x, sh.y, sh.z));
          const tgt = V3(BEAR.x - 0.1, lerp(2.6, 2.3, k), BEAR.z + 1.8);
          camera.fov = 62;
          aimAt(camera, pos, tgt, { sx: 0.6, sy: 0.3, roll: sh.roll - 0.02 });
          // rack focus: the boy first, the bear as it locks together, then both as it lowers its head to him
          const dBoy = camera.position.distanceTo(head), dBear = camera.position.distanceTo(bear.anchors.head.getWorldPosition(V3()));
          const rack = smoothstep(T_ASM1 - 0.35, T_ASM1 + 0.1, t) * (1 - smoothstep(T_HEAD + 0.2, T_HEAD + 0.7, t));
          ctx.post.dof.focus = lerp(dBoy, dBear, rack) + (t > T_HEAD ? (dBear - dBoy) * 0.25 * smoothstep(T_HEAD + 0.2, T_HEAD + 0.7, t) : 0);
        }
      },
    };
  },
};

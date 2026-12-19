// s09 — FLASHBACK. "She had practiced this call every night for seven years."
// Tiny candle-lit attic, moon and snow in the round window, straw bed, broom, tally marks on the beam.
// Elin kneels holding the unlit lantern to her chest, eyes closed, lips moving (whispering the call);
// on "night" she opens her eyes and looks hopefully into the lantern … nothing. Small exhale, shoulders
// sink. Slow dolly-in. Warm candle vs. cold moon; soft, vignetted "memory" grade + blurred edges.
import * as THREE from 'three';
import { buildAttic } from '../kit/env_attic.js';
import { makeCharacter, Poses } from '../kit/character.js';
import { makeLantern, keepUpright, pendulum } from '../kit/props.js';
import { ease, lerp, invLerp, aimAt, V3, smoothstep, noise1, clamp } from '../kit/core.js';
import { handheld } from '../kit/fx.js';
import { registerExpressions, breathe, addBreath } from '../kit/x_ceremony_common.js';

const EYES_OPEN = 2.55; // just after "night"

export default {
  id: 's09',
  build(ctx) {
    registerExpressions();
    const scene = new THREE.Scene();
    const at = buildAttic(ctx, { scene });
    const camera = new THREE.PerspectiveCamera(44, ctx.aspect, 0.05, 200);
    const elin = makeCharacter('elin').place(0.05, -0.5, -0.12, 0); scene.add(elin.root);
    const lan = makeLantern({ light: false, seed: 3, size: 1.35 }); elin.hand('R').add(lan.group);
    const br = addBreath(ctx, scene, [elin], { rate: 0.27, opacity: 0.16, size: 0.06 });
    // memory-blur buffer for the overlay
    let buf = null;
    return {
      scene, camera,
      post: { exposure: 1.05, bloomStrength: 0.7, bloomRadius: 0.7, bloomThreshold: 0.9, vignette: 0.78, saturation: 0.95, contrast: 1.02,
        shadowTint: [0.0, 0.015, 0.06], highlightTint: [0.06, 0.03, -0.02], lift: 0.035, grain: 0.045 },
      update(t, dur, ctx) {
        at.update(t);
        // ---- performance
        const open = smoothstep(EYES_OPEN - 0.1, EYES_OPEN + 0.1, t);
        const sink = smoothstep(3.35, 3.95, t);
        let p = Poses.over(Poses.idle(t, { seed: 9, amp: 0.4 }), Poses.kneel(t, { amount: 1 }));
        p.armL = [1.05, -0.08, -1.15, 1.75]; p.armR = [1.05, -0.08, -1.15, 1.75];
        p = Poses.add(p, breathe(t, 1.4, 0.3));
        // whisper bob (tiny nods on stressed syllables), then look down into the lantern
        p.headX = lerp(0.0 + noise1(t * 3.5, 2) * 0.035, 0.26, open) + sink * 0.06;
        p.spineX = (p.spineX || 0) + 0.05 + sink * 0.08;
        p.armL[0] -= sink * 0.12; p.armR[0] -= sink * 0.12;
        elin.setPose(p);
        let ex;
        if (t < EYES_OPEN) {
          // lips moving: syllable-ish pattern, mouth open on positive noise
          const talking = t > 0.15;
          const syl = noise1(t * 9.0, 4) + 0.35 * Math.sin(t * 23);
          ex = talking && syl > 0.05 ? 'whisper' : 'whisperShut';
          elin.setExpression(ex, t, { blink: false });
        } else {
          ex = t < 3.4 ? 'hopeful' : 'sad';
          elin.setExpression(ex, t, { look: [0, 1] });
        }
        keepUpright(lan.group, pendulum(t, 0.025, 0.6), pendulum(t, 0.02, 0.5, 1));
        lan.setGlow(0, t);

        // ---- camera: slow dolly-in, slight arc
        const k = ease.inOutSine(invLerp(0, dur, t));
        const head = elin.headWorld(V3());
        const cpos = V3(lerp(0.7, 0.45, k), lerp(1.12, 1.05, k), lerp(3.6, 2.55, k)).add(handheld(t, 0.012));
        aimAt(camera, cpos, head.clone().add(V3(0, -0.05, 0)), { sx: 0.5, sy: lerp(0.44, 0.4, k) });
        br.update(t);
        ctx.post.dof = { ...(ctx.post.dof || {}), aperture: 1.7, range: 0.12 };
      },
      overlay(g2, t, dur, ctx) {
        // soft "memory" edges: blurred copy masked to the borders + faint glow
        const W = ctx.W, H = ctx.H;
        if (!buf) { buf = document.createElement('canvas'); buf.width = W; buf.height = H; }
        const b = buf.getContext('2d');
        b.globalCompositeOperation = 'source-over'; b.globalAlpha = 1; b.clearRect(0, 0, W, H);
        b.filter = `blur(${Math.round(10 * ctx.scale)}px)`;
        b.drawImage(g2.canvas, 0, 0);
        b.filter = 'none';
        // dreamy glow over everything (screen, low)
        g2.save();
        g2.globalCompositeOperation = 'screen'; g2.globalAlpha = 0.1; g2.drawImage(buf, 0, 0);
        g2.restore();
        // edge mask
        b.globalCompositeOperation = 'destination-in';
        const gr = b.createRadialGradient(W / 2, H * 0.42, W * 0.42, W / 2, H * 0.45, H * 0.66);
        gr.addColorStop(0, 'rgba(0,0,0,0)'); gr.addColorStop(0.55, 'rgba(0,0,0,0.75)'); gr.addColorStop(1, 'rgba(0,0,0,1)');
        b.fillStyle = gr; b.fillRect(0, 0, W, H);
        g2.drawImage(buf, 0, 0);
        // warm/sepia memory wash on the edges
        const vg = g2.createRadialGradient(W / 2, H * 0.42, W * 0.4, W / 2, H * 0.45, H * 0.7);
        vg.addColorStop(0, 'rgba(60,30,10,0)'); vg.addColorStop(1, 'rgba(30,14,6,0.45)');
        g2.fillStyle = vg; g2.fillRect(0, 0, W, H);
      },
    };
  },
};

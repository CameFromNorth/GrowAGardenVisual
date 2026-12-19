// s11 — "It flickered once... and went dark."   (emotional low point)
// One continuous extreme close-up: the lantern resting on her palms at face height, her face beside it.
//   "flickered": one bright hopeful flare (her eyes widen, light floods her face);
//   it sputters; "dark": the flame dies, the warm light drains from her face to cold moon-blue, a thin
//   curl of smoke rises. Silent beat: disbelief → hurt, eyes welling; a single firefly drifts away.
import * as THREE from 'three';
import { buildSquare } from '../kit/env_square.js';
import { Poses } from '../kit/character.js';
import { pendulum, keepUpright } from '../kit/props.js';
import { ease, lerp, invLerp, aimAt, V3, smoothstep, noise1, keyframes, clamp } from '../kit/core.js';
import { handheld, makeParticles, glowSprite } from '../kit/fx.js';
import { addBreath, buildCeremonyCast, driveCrowd, breathe, shiver, ELIN_SPOT, placeLantern } from '../kit/x_ceremony_common.js';

const DARK = 2.62; // flame gone (end of "dark")

/** Lantern glow curve (pure). */
export function s11Glow(t) {
  let g = keyframes([
    [0, 0.42], [0.46, 0.45], [0.6, 1.55, 'outQuad'], [0.95, 0.32, 'outCubic'], [1.3, 0.3], [1.85, 0.24],
    [2.2, 0.16], [2.43, 0.12], [2.55, 0.2, 'outQuad'], [DARK, 0.0, 'inQuad'],
  ], t);
  // sputter jitter (stronger as it dies)
  const jit = 1 + (0.12 + 0.3 * smoothstep(1.0, 2.5, t)) * (noise1(t * 23, 7) * 0.7 + Math.sin(t * 41) * 0.3);
  if (t > 1.0 && t < DARK) g *= clamp(jit, 0.4, 1.4);
  return t >= DARK ? 0 : Math.max(0, g);
}

export default {
  id: 's11',
  build(ctx) {
    const scene = new THREE.Scene();
    const sq = buildSquare(ctx, { scene, shadowCenter: [0, 0, 5.5], shadowRadius: 8 });
    const camera = new THREE.PerspectiveCamera(36, ctx.aspect, 0.03, 2000);
    const cast = buildCeremonyCast(ctx, sq, scene, { owners: true, beasts: true, rich: false, elinLantern: { light: true, range: 3.2, power: 8, glowSize: 1.0 }, crowd: { count: 26 } });
    const { elin, lantern, crowd } = cast;
    sq.lights.warmR.visible = false; sq.lights.warmL.visible = false;
    const dT = sq.daisTop;
    const hemi0 = sq.lights.hemi.intensity;
    // cold moon fill on her face (always on; the lantern's warmth drowns it until the flame dies)
    const cold = new THREE.PointLight(0x6f8fff, 3, 4, 1.6); cold.position.set(ELIN_SPOT.x + 1.1, dT + 2.4, ELIN_SPOT.z + 1.3); scene.add(cold);
    // smoke curl after the flame dies
    const smoke = makeParticles({ kind: 'rise', count: 18, seed: 61, center: [0, 0, 0], box: [0.05, 0.55, 0.05], colors: [0x8a90a0, 0x6a7080], size: 0.05, speed: 0.22, amp: 0.05, intensity: 0.5, opacity: 0, core: 0.1 });
    scene.add(smoke.points);
    // the single firefly that drifts away
    const fly = glowSprite(0xe8ff9a, 0.2, 0); scene.add(fly);
    const flyCore = glowSprite(0xffffff, 0.035, 0); scene.add(flyCore);
    const br = addBreath(ctx, scene, [elin], { rate: 0.36, opacity: 0.38 });
    return {
      scene, camera,
      post: { exposure: 1.0, bloomStrength: 0.6, vignette: 0.6 },
      update(t, dur, ctx) {
        sq.update(t);
        sq.setTreeGlow(lerp(1, 0.75, smoothstep(DARK - 0.2, DARK + 0.6, t)));
        const glow = s11Glow(t);
        const dark = smoothstep(DARK - 0.15, DARK + 0.35, t);
        // warm ambient drains with the flame; cold moon takes over
        sq.lights.treeGold.intensity *= lerp(1, 0.25, dark);
        sq.lights.hemi.intensity = hemi0 * lerp(1, 0.65, dark);
        cold.intensity = lerp(3, 9, dark);
        const hurt = smoothstep(3.35, 3.8, t);
        // ---- pose: lantern on her palms at face height, slightly to her right
        let p = Poses.idle(t, { seed: 3, amp: 0.35 });
        p.armR = [2.25, 0.62, -0.95, 1.5]; p.armL = [0.95, -0.3, -0.9, 1.5];
        p = Poses.add(p, breathe(t, 1.2 + dark * 1.5, 0.35 + dark * 0.2));
        p = Poses.add(p, shiver(t, { amp: 0.25 + dark * 0.4 }));
        p.headX = 0.12 + hurt * 0.12 + Math.sin(t * 1.4) * 0.01;
        p.headY = lerp(-0.32, -0.12, hurt); p.headZ = 0.05 - hurt * 0.05;
        p.spineX = (p.spineX || 0) + 0.06 + hurt * 0.05;
        p.armR[0] -= hurt * 0.25; p.armR[3] -= hurt * 0.2; // the lantern sinks a little
        elin.setPose(p);
        keepUpright(lantern.group, pendulum(t, 0.02, 0.7) + dark * pendulum(t, 0.03, 1.1, 2), pendulum(t, 0.015, 0.6, 1));
        lantern.setGlow(glow, t);
        // ---- face: hope -> flare -> worry -> disbelief -> hurt
        let ex, look = [-1, 0.5];
        if (t < 0.5) ex = 'hopefulO';
        else if (t < 1.05) { ex = 'awe'; look = [-1, 0]; }
        else if (t < 1.9) ex = 'hopeful';
        else if (t < DARK + 0.05) ex = 'nervous';
        else if (t < 3.4) { ex = 'disbelief'; look = [-1, t > 3.0 ? -0.5 : 0.5]; }
        else { ex = 'hurt'; look = [0, 0.5]; }
        elin.setExpression(ex, t, { look, blink: (t > 1.4 && t < DARK - 0.4) || t > 3.95 });

        // background life
        cast.updateOwners(t, { lookAtElin: 0.8 });
        driveCrowd(crowd, t, { lean: 1.2 - 0.4 * dark, look: elin.headWorld(V3()) });

        br.update(t);
        // smoke + firefly
        lantern.group.updateMatrixWorld(true);
        const top = lantern.group.getWorldPosition(V3());
        smoke.points.position.copy(top).add(V3(0, 0.02, 0)); smoke.update(t); smoke.opacity = smoothstep(DARK, DARK + 0.3, t) * (1 - smoothstep(4.0, 4.5, t)) * 0.8;
        const fk = smoothstep(2.85, 4.5, t);
        const glass = top.clone().add(V3(0, -0.3, 0));
        const fp = glass.clone().add(V3(-0.05 - fk * 0.35 + Math.sin(t * 2.3) * 0.05, 0.12 + fk * 1.0 + Math.sin(t * 3.1) * 0.04, -fk * 0.5));
        fly.position.copy(fp); flyCore.position.copy(fp);
        const fo = smoothstep(2.8, 3.1, t) * (1 - smoothstep(4.0, 4.5, t)) * (0.65 + 0.35 * Math.sin(t * 7));
        fly.material.opacity = fo * 0.9; flyCore.material.opacity = fo;

        // ---- camera: ECU, slow push from lantern-dominant to face-dominant
        const k = ease.inOutSine(invLerp(0, dur, t));
        const eh = elin.headWorld(V3());
        const mid = eh.clone().lerp(glass, lerp(0.45, 0.3, k));
        const cpos = V3(eh.x + lerp(0.45, 0.35, k), eh.y + lerp(-0.5, -0.38, k), eh.z + lerp(2.5, 2.0, k)).add(handheld(t, 0.006));
        camera.fov = 36;
        aimAt(camera, cpos, mid, { sx: lerp(0.52, 0.56, k), sy: lerp(0.38, 0.37, k) });
        // shallow focus: on the lantern while it lives, rack to her face as it dies
        const fGlass = cpos.distanceTo(glass), fFace = cpos.distanceTo(eh) - 0.25;
        ctx.post.dof = { ...(ctx.post.dof || {}), aperture: 2.0, range: 0.15, focus: lerp(fGlass, fFace, smoothstep(DARK - 0.15, DARK + 0.45, t)) };

        // ---- grade: warm -> cold, slightly desaturated after the flame dies
        ctx.post.saturation = lerp(1.15, 0.82, dark);
        ctx.post.shadowTint = [lerp(0.02, -0.01, dark), lerp(0.0, 0.01, dark), lerp(0.04, 0.1, dark)];
        ctx.post.highlightTint = [lerp(0.05, -0.02, dark), lerp(0.02, 0.0, dark), lerp(-0.02, 0.05, dark)];
        ctx.post.exposure = lerp(1.0, 0.92, dark) + Math.max(0, glow - 0.6) * 0.08;
        ctx.post.vignette = lerp(0.55, 0.75, dark);
      },
    };
  },
};

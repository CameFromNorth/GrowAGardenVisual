// s12 — "No beast came. And the whole square laughed."
// A (0 – 1.62 s): from the front of the crowd, up at the dais: Elin alone with the dead lantern, still
//   looking up at the empty sky; the three chosen children beside her with their glowing beasts smirk.
//   A few people start to snicker.
// B (1.62 – 2.58 s, "And the whole square"): her POV from the dais — the crowd bursts out laughing,
//   pointing up at her (camera), heads thrown back.
// C (2.58 s – end, "laughed"): Elin small in the middle of the frame through the laughing crowd
//   (dark, blurred foreground silhouettes shaking with laughter); her shoulders drop.
import * as THREE from 'three';
import { buildSquare } from '../kit/env_square.js';
import { Poses, randomTownsperson } from '../kit/character.js';
import { keepUpright, pendulum, makeLantern } from '../kit/props.js';
import { ease, lerp, invLerp, aimAt, V3, smoothstep, subCut, clamp } from '../kit/core.js';
import { handheld } from '../kit/fx.js';
import { buildCeremonyCast, driveCrowd, breathe, shiver, ELIN_SPOT } from '../kit/x_ceremony_common.js';

const CUT1 = 1.62, CUT2 = 2.58;
const CAMC = { x: -0.35, z: 13.6 };

export default {
  id: 's12',
  build(ctx) {
    const scene = new THREE.Scene();
    const sq = buildSquare(ctx, { scene, shadowCenter: [0, 0, 8], shadowRadius: 14 });
    const camera = new THREE.PerspectiveCamera(46, ctx.aspect, 0.05, 2000);
    const cast = buildCeremonyCast(ctx, sq, scene, { owners: true, beasts: true, beastLights: false, rich: true,
      crowd: { count: 48, rMin: 8.4, rMax: 15.5, extraExclude: [{ x: 0.1, z: 8.6, r: 2.4 }, { x: 0.5, z: 13.0, r: 2.2 }, { x: 0.35, z: 11.0, r: 1.3 }, { x: 0.3, z: 12.0, r: 1.0 }, { x: CAMC.x, z: CAMC.z, r: 1.0 }, ...[12.0, 11.2, 10.4, 9.6, 8.8].map((z) => ({ x: CAMC.x * (z - 5.25) / (CAMC.z - 5.25), z, r: 0.55 }))] } });
    // foreground laughers for cut C (only shown there)
    const fg = [randomTownsperson(9201), randomTownsperson(9202, { child: true }), randomTownsperson(9203)];
    fg[0].place(CAMC.x - 0.85, CAMC.z - 1.6, Math.PI + 0.1, 0); fg[1].place(CAMC.x + 0.8, CAMC.z - 1.9, Math.PI - 0.1, 0); fg[2].place(CAMC.x + 1.0, CAMC.z - 3.3, Math.PI - 0.2, 0);
    fg.forEach((f) => scene.add(f.root));
    // the laughing group for cut B: packed right at the foot of the dais, two rows, facing Elin
    const GROUP = [
      // [x, z, child, seed, point]
      [-1.45, 8.85, 0, 9314, 1], [-0.55, 8.95, 0, 9315, 0], [0.35, 8.9, 0, 9316, 0], [1.3, 8.85, 0, 9317, 1],
    ];
    const knot = GROUP.map(([x, z, kid, sd]) => {
      const c = randomTownsperson(sd, { child: !!kid, rich: sd % 3 === 0 });
      c.place(x, z, Math.atan2(ELIN_SPOT.x - x, ELIN_SPOT.z - z), 0); scene.add(c.root); return c;
    });
    // one of them holds a lit lantern (warm light on the faces), plus a warm fill from the dais side
    const grpLan = makeLantern({ light: true, size: 1.3, seed: 8 }); knot[2].hand('L').add(grpLan.group);
    const warmFace = new THREE.PointLight(0xffb070, 0, 9, 1.3); warmFace.position.set(0.4, 2.6, 6.0); scene.add(warmFace);
    const { elin, lantern, crowd, rich } = cast;
    // the rich kids take the front row of the laughing group
    [[-0.95, 8.05], [-0.1, 7.95], [0.8, 8.1]].forEach(([x, z], i) => rich[i].place(x, z, Math.atan2(ELIN_SPOT.x - x, ELIN_SPOT.z - z), 0));
    sq.lights.warmR.visible = false;
    const dT = sq.daisTop;
    const cold = new THREE.PointLight(0x7f9fff, 7, 6, 1.6); cold.position.set(ELIN_SPOT.x + 0.5, dT + 2.6, ELIN_SPOT.z + 2.0); scene.add(cold);
    let buf = null;
    let cutIndex = 0;
    return {
      scene, camera,
      post: { exposure: 1.0, bloomStrength: 0.55, vignette: 0.55, saturation: 0.95, shadowTint: [0.0, 0.01, 0.08] },
      update(t, dur, ctx) {
        sq.update(t);
        sq.setTreeGlow(0.75);
        sq.lights.treeGold.intensity *= 0.4;
        const c = subCut(t, dur, [0, CUT1, CUT2, dur], true);
        cutIndex = c.index;
        // in C the laughers half-turn toward each other / the camera so their faces read at the frame edges
        const camC = V3(0.5, 3.6, 13.0);
        [...knot, ...rich].forEach((ch) => {
          const x = ch.root.position.x, z = ch.root.position.z;
          const yE = Math.atan2(ELIN_SPOT.x - x, ELIN_SPOT.z - z), yC = Math.atan2(camC.x - x, camC.z - z);
          let d = yC - yE; d = Math.atan2(Math.sin(d), Math.cos(d));
          ch.root.rotation.y = yE;
          ch.root.visible = c.index !== 2 || Math.abs(x) > 1.2;
        });
        fg.forEach((f, i) => {
          f.root.visible = false;
          let fp = Poses.over(Poses.idle(t, { seed: 60 + i }), Poses.laugh(t, { seed: 3 + i * 5, amp: 1.1 }));
          fp = Poses.over(fp, Poses.point(t, { hand: i === 0 ? 'L' : 'R', raise: 1.45 + 0.1 * i }));
          f.setPose(fp); f.setExpression('laugh', t);
        });
        
        if (cast.fox) { if (c.index === 1) { cast.fox.group.position.set(-0.95, dT, 6.25); cast.fox.group.rotation.y = 0.45; } else { cast.fox.group.position.set(-1.25, dT, 5.0); cast.fox.group.rotation.y = 0.9; } }
        elin.root.visible = c.index !== 1; // B is her point of view
        // ---- Elin
        const drop = smoothstep(CUT2 - 0.1, dur - 0.2, t);
        let p = Poses.over(Poses.idle(t, { seed: 3, amp: 0.45 }), Poses.holdLantern(t, { hand: 'R', height: 'low' }));
        p = Poses.add(p, breathe(t, 1.8, 0.45));
        p = Poses.over(p, Poses.slump(t, { amount: drop }), drop);
        p.armR = [0.22 - 0.12 * drop, 0.06, 0, 0.35 - 0.2 * drop];
        p.headX = lerp(-0.32, 0.0, smoothstep(0.9, 1.6, t)) + 0.38 * drop;
        p.bodyY = (p.bodyY || 0) - 0.02 * drop;
        p = Poses.add(p, shiver(t, { amp: 0.2 }));
        elin.setPose(p);
        let ex = 'disbelief', look = [0, -1];
        if (t > 1.0) { ex = 'disbelief'; look = [0, 0]; }
        if (t > 1.9) { ex = 'scared'; look = [0.5, 0]; }
        if (t > CUT2 + 0.25) { ex = 'hurt'; look = [0, 0.6]; }
        elin.setExpression(ex, t, { look });
        keepUpright(lantern.group, pendulum(t, 0.03, 0.8), pendulum(t, 0.02, 0.7, 1));
        lantern.setGlow(0, t);

        const eh = elin.headWorld(V3());
        cast.updateOwners(t, { smirk: 1, laugh: smoothstep(1.7, 2.1, t) * 0.8, lookAtElin: 1 });
        rich.forEach((r, i) => {
          let rp = Poses.idle(t, { seed: 20 + i });
          const on = smoothstep(1.3 + i * 0.15, 1.6 + i * 0.15, t);
          rp = Poses.over(rp, Poses.laugh(t, { seed: 5 + i, amp: 1.2 }), on);
          rp.headX = (rp.headX || 0) - 0.1 * on;
          rp = Poses.over(rp, Poses.point(t, { hand: i === 0 ? 'R' : 'L', raise: 1.95, spread: 0.35 }), on);
          r.setPose(rp); r.lookAt(eh, 0.9 * (1 - on * 0.4));
          r.setExpression(on > 0.5 ? 'laugh' : 'smirk', t + i);
        });
        knot.forEach((ch, i) => {
          const tt = t + i * 0.37;
          const on = smoothstep(1.45 + (i % 4) * 0.08, 1.75 + (i % 4) * 0.08, t);
          let kp = Poses.idle(tt, { seed: GROUP[i][3] });
          kp = Poses.over(kp, Poses.laugh(tt, { seed: i * 3 + 1, amp: 1.25 }), on);
          kp.headX = (kp.headX || 0) - 0.12 * on; // heads thrown back
          if (GROUP[i][4]) kp = Poses.over(kp, Poses.point(tt, { hand: i % 2 ? 'R' : 'L', raise: 2.0, spread: 0.35 }), on);
          else if (i === 0 || i === 3) kp = Poses.over(kp, { armL: [0.35, 0.1, 0, 1.9], armR: [0.35, 0.1, 0, 1.9] }, on); // clutching belly
          if (i === 2) kp.armL = [0.5, 0.15, 0, 0.6];
          ch.setPose(kp);
          ch.lookAt(V3(0, 1.9, ELIN_SPOT.z), 0.6);
          ch.setExpression(on > 0.4 ? 'laugh' : 'smirk', tt);
        });
        keepUpright(grpLan.group, pendulum(t, 0.06, 1.6), pendulum(t, 0.05, 1.3, 1)); grpLan.setGlow(1, t);
        warmFace.intensity = c.index === 1 ? 5 : c.index === 2 ? 9 : 0;
        if (c.index === 2) warmFace.position.set(0.3, 3.0, 7.2); else warmFace.position.set(0.4, 2.6, 6.0);
        driveCrowd(crowd, t, { lean: 0.5, look: eh, laugh: 1, laughStart: 1.05, laughSpread: 0.6, point: 0.35, expr: 'neutral' });

        if (c.index === 0) {
          // up at the dais from the front of the crowd, slow push
          const k = ease.inOutSine(c.p);
          const cpos = V3(lerp(-1.75, -1.5, k), lerp(1.4, 1.35, k), lerp(8.0, 7.6, k)).add(handheld(t, 0.012));
          camera.fov = 44;
          aimAt(camera, cpos, elin.headWorld(V3()).add(V3(0, -0.45, 0)), { sx: 0.5, sy: 0.44 });
        } else if (c.index === 1) {
          // her POV: from the dais edge, looking down/out at the laughing crowd
          const k = ease.outCubic(c.p);
          const cpos = V3(ELIN_SPOT.x - 0.3, dT + 1.45 - 0.05 * k, ELIN_SPOT.z - 1.5 + 0.4 * k).add(handheld(t, 0.025));
          camera.fov = 54;
          aimAt(camera, cpos, V3(0.05, 1.8, 8.5), { sx: 0.5, sy: 0.4, roll: 0.02 * Math.sin(t * 3) });
        } else {
          // through the crowd: Elin small, centred; foreground laughers dark & soft
          const k = ease.inOutSine(c.p);
          const cpos = V3(lerp(0.45, 0.35, k), lerp(1.95, 1.9, k), lerp(12.6, 12.1, k)).add(handheld(t, 0.02));
          camera.fov = 50;
          aimAt(camera, cpos, V3(ELIN_SPOT.x, dT + 1.2, ELIN_SPOT.z), { sx: 0.5, sy: 0.45 });
          ctx.post.vignette = 0.62;
        }
      },
      overlay(g2, t, dur, ctx) {
        if (cutIndex !== 2) return;
        // shallow depth of field: blur everything but a central ellipse around Elin
        const W = ctx.W, H = ctx.H;
        if (!buf) { buf = document.createElement('canvas'); buf.width = W; buf.height = H; }
        const b = buf.getContext('2d');
        b.globalCompositeOperation = 'source-over'; b.clearRect(0, 0, W, H);
        b.filter = `blur(${Math.round(6 * ctx.scale)}px) brightness(0.9)`;
        b.drawImage(g2.canvas, 0, 0); b.filter = 'none';
        b.globalCompositeOperation = 'destination-in';
        const cx = W / 2, cy = H * 0.42;
        b.save(); b.translate(cx, cy); b.scale(1, 1.9);
        const gr = b.createRadialGradient(0, 0, W * 0.2, 0, 0, W * 0.5);
        gr.addColorStop(0, 'rgba(0,0,0,0)'); gr.addColorStop(1, 'rgba(0,0,0,1)');
        b.fillStyle = gr; b.fillRect(-W, -H, W * 2, H * 2); b.restore();
        g2.drawImage(buf, 0, 0);
      },
    };
  },
};

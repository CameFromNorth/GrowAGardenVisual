// s35 (45.100–47.467, frames 1353–1423): ChatGPT full body, arms crossed, turned a little to screen left, green rim,
// blue radial glow behind him on black. Slow push in. 1387–92 a wall of dark-blue monitor panels fades in behind
// him (earth, a big knot mark, Grok's head, pieces, a small ChatGPT); from ~1398 the wall tilts and drifts.
// Dips toward black 1419–23.
import * as THREE from 'three';
import { makeCast } from '../kit/cast.js';
import { Poses, over } from '../kit/poses.js';
import { aimAt, focusOn } from '../kit/camera.js';
import { noise1 } from '../kit/core.js';
import { makePiece } from '../kit/chess3d.js';
import { kf, F } from '../kit/edit_fx.js';
import { makeEarth, makeStarDome } from '../kit/edit_sets.js';
import { snapshot, radialGlowTex } from '../kit/edit_snap.js';
import { applyEnv } from '../kit/materials.js';

function rig(scene, { key = '#eef3ff', ki = 3, rim = '#6fa0ff' } = {}) {
  const k = new THREE.DirectionalLight(key, ki); k.position.set(-2, 3, 4); scene.add(k);
  const r = new THREE.DirectionalLight(rim, 2.5); r.position.set(2, 2, -3); scene.add(r);
  scene.add(new THREE.HemisphereLight('#9bb4ff', '#05070c', 0.8));
}
function vignettes(ctx) {
  const out = [];
  const cam = new THREE.PerspectiveCamera(30, 1, 0.02, 100);
  { // earth on stars
    const s = new THREE.Scene(); s.background = new THREE.Color('#000'); s.add(makeStarDome(30, { brightness: 0.8 }));
    const e = makeEarth(1, { atmo: 0.6 }); e.spin(2.1); s.add(e.group);
    const sun = new THREE.DirectionalLight('#fff', 3.2); sun.position.set(-3, 1.5, 3); s.add(sun);
    cam.position.set(0, 0, 4.6); cam.lookAt(0, 0, 0); out.push(snapshot(ctx, s, cam, 384, 384));
  }
  const gptScene = (yaw, dist, h, ly) => {
    const s = new THREE.Scene(); s.background = new THREE.Color('#081227'); applyEnv(s, { intensity: 0.4 }); rig(s);
    const g = makeCast('chatgpt'); g.place(0, 0, yaw); g.setPose(over(Poses.stand(0.3), { headX: -0.1 })); s.add(g.root);
    const hw = g.headWorld(); cam.position.set(hw.x + 0.2, hw.y + h, hw.z + dist); cam.lookAt(hw.x, hw.y + ly, hw.z);
    return snapshot(ctx, s, cam, 384, 384);
  };
  out.push(gptScene(0.15, 0.9, 0.0, 0));        // big knot mark
  out.push(gptScene(-0.5, 4.2, -0.4, -0.75));   // small ChatGPT standing
  { // Grok head
    const s = new THREE.Scene(); s.background = new THREE.Color('#0b1428'); applyEnv(s, { intensity: 0.4 }); rig(s);
    const g = makeCast('grok'); g.place(0, 0, 0.3); g.setPose(over(Poses.stand(0.2), { headX: 0.15 })); s.add(g.root);
    const hw = g.headWorld(); cam.position.set(hw.x - 0.3, hw.y + 0.1, hw.z + 1.4); cam.lookAt(hw);
    out.push(snapshot(ctx, s, cam, 384, 384));
  }
  { // pieces
    const s = new THREE.Scene(); s.background = new THREE.Color('#0a1020'); applyEnv(s, { intensity: 0.5 }); rig(s);
    const specs = [['k', true, -0.35, 0], ['q', false, 0.3, -0.2], ['n', true, 0.05, 0.4]];
    for (const [t, w, x, z] of specs) { const p = makePiece(t, w, { scale: 3 }); p.position.set(x, 0, z); p.rotation.y = x * 2; s.add(p); }
    cam.position.set(0.3, 1.3, 2.2); cam.lookAt(0, 0.45, 0); out.push(snapshot(ctx, s, cam, 384, 384));
  }
  return out; // [earth, knot, gptSmall, grok, pieces]
}

export default {
  id: 's35',
  build(ctx) {
    const scene = new THREE.Scene(); scene.background = new THREE.Color('#000');
    applyEnv(scene, { intensity: 0.3 });
    const tex = vignettes(ctx);
    const gpt = makeCast('chatgpt'); gpt.place(0, 0, -0.5); scene.add(gpt.root);
    // blue radial glow behind
    const glow = new THREE.Mesh(new THREE.PlaneGeometry(4.2, 4.2), new THREE.MeshBasicMaterial({ map: radialGlowTex('#2a56d8'), transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, color: new THREE.Color(0.5, 0.5, 0.5) }));
    glow.position.set(0, 1.55, -1.2); scene.add(glow);
    // monitor wall
    const wall = new THREE.Group(); wall.position.set(0.1, 1.3, -3.4); scene.add(wall);
    const back = new THREE.Mesh(new THREE.PlaneGeometry(14, 14), new THREE.MeshBasicMaterial({ color: '#03060c', transparent: true }));
    back.position.z = -0.02; wall.add(back);
    const order = [1, 0, 3, 4, 2, 1, 3, 0, 4, 2, 4, 1, 0, 3, 2, 3, 2, 4, 1, 0, 0, 4, 2, 3, 1, 2, 3, 1, 0, 4, 1, 0, 4, 2, 3, 4];
    const panels = [];
    const C = 5, R = 5, cell = 1.6, gap = 0.08;
    for (let j = 0; j < R; j++) for (let i = 0; i < C; i++) {
      const m = new THREE.MeshBasicMaterial({ map: tex[order[(j * C + i) % order.length]], transparent: true, color: new THREE.Color('#1f2843') });
      const p = new THREE.Mesh(new THREE.PlaneGeometry(cell - gap, cell - gap), m);
      p.position.set((i - (C - 1) / 2) * cell, ((R - 1) / 2 - j) * cell, 0); wall.add(p); panels.push(p);
      const seam = new THREE.Mesh(new THREE.PlaneGeometry(cell - gap, 0.03), new THREE.MeshBasicMaterial({ color: '#2a3c66', transparent: true }));
      seam.position.set(p.position.x, p.position.y - (cell - gap) / 2 + 0.015, 0.001); wall.add(seam); panels.push(seam);
    }
    const key = new THREE.DirectionalLight('#dfe8ff', 1.6); key.position.set(-2, 3, 4); scene.add(key);
    const rim = new THREE.DirectionalLight('#5fffb0', 1.1); rim.position.set(2.5, 2.5, -2.5); scene.add(rim);
    const rim2 = new THREE.DirectionalLight('#4f7dff', 1.6); rim2.position.set(-2.5, 1.5, -2.5); scene.add(rim2);
    scene.add(new THREE.HemisphereLight('#8aa6ff', '#020306', 0.35));
    const camera = new THREE.PerspectiveCamera(30, ctx.aspect, 0.05, 60);
    const tmp = new THREE.Vector3(), tgt = new THREE.Vector3();
    return {
      scene, camera,
      post: { shadowTint: [0.0, 0.006, 0.003], bloomStrength: 0.55, bloomThreshold: 0.85, exposure: 1.25, vignette: 0.55, saturation: 1.05, contrast: 1.12, grain: 0.03, dof: { aperture: 0.9, maxBlur: 7, range: 0.5 } },
      update(tl, dur, ctx) {
        const f = F(ctx), t = f / 30;
        gpt.setPose(over(Poses.armsCrossed(t, { seated: false, seed: 4 }), { armL: [1.05, -0.95, -0.25], armR: [0.75, -0.9, 0.25], headZ: 0.14 + 0.02 * Math.sin(t * 1.3), headX: 0.02, headY: -0.12, spineZ: 0.05 }));
        const wa = kf([[1386, 0], [1392, 1, 'inOutSine']], f);
        for (const p of panels) p.material.opacity = wa;
        back.material.opacity = wa;
        glow.material.opacity = 1 - 0.45 * wa;
        const tilt = kf([[1396, 0], [1423, 1, 'inOutSine']], f);
        wall.rotation.set(0.05 * tilt, -0.18 * tilt, 0.17 * tilt);
        wall.position.set(0.1 - 0.35 * tilt, 1.3 + 0.25 * tilt, -3.4 + 0.2 * tilt);
        const hw = gpt.headWorld();
        tgt.set(0, hw.y * 0.52, 0);
        const d = kf([[1353, 5.0], [1423, 4.6, 'inOutSine']], f);
        tmp.set(0.15 + 0.02 * noise1(t * 0.6, 1), hw.y * 0.42 + 0.02 * noise1(t * 0.6, 2), d);
        aimAt(camera, tmp, tgt, { sx: 0.5, sy: 0.56, roll: -0.05 });
        focusOn(camera, hw);
        ctx.post.fade = kf([[1418, 0], [1423, 0.6, 'inQuad']], f);
      },
    };
  },
};

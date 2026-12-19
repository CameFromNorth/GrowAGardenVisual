// Shared Elin helpers for the lake shots (s15–s17): kneel-over-lantern pose, breath puffs, extra
// closed-eye whisper expressions (added to faces.EXPRESSIONS; additive, harmless to other shots).
import * as THREE from 'three';
import { Poses } from './character.js';
import { EXPRESSIONS } from './faces.js';
import { glowTex, V3 } from './core.js';

// whisper mouth shapes (eyes closed) — added once, harmless if already present
if (!EXPRESSIONS.x_whisperO) EXPRESSIONS.x_whisperO = { arcs: 'closed', browY: 5, browTilt: 0.35, mouth: 'o' };
if (!EXPRESSIONS.x_whisperS) EXPRESSIONS.x_whisperS = { arcs: 'closed', browY: 5, browTilt: 0.35, mouth: 'wobble' };
if (!EXPRESSIONS.x_closedSad) EXPRESSIONS.x_closedSad = { arcs: 'closed', browY: 5, browTilt: 0.35, mouth: 'soft' };

/** Kneeling-over-the-lantern pose; bowAmt 0..1 */
export function kneelOverLantern(t, bowAmt = 1, seed = 0) {
  let p = Poses.over(Poses.idle(t, { seed, amp: 0.4 }), Poses.kneel(t, { amount: 1 }));
  const b = Math.sin(t * 1.9) * 0.015;
  p.spineX = 0.16 + 0.26 * bowAmt + b;
  p.headX = 0.1 + 0.26 * bowAmt;
  p.headY = 0; p.headZ = 0.04;
  // hands cupped around the lantern in front of the knees
  p.armL = [0.75 + 0.15 * bowAmt, -0.05, -0.55, 0.55];
  p.armR = [0.75 + 0.15 * bowAmt, -0.05, -0.55, 0.55];
  p.cape = 0.05;
  return p;
}

export function makeBreath(scene, n = 4) {
  const ms = [];
  for (let i = 0; i < n; i++) {
    const m = new THREE.SpriteMaterial({ map: glowTex(), color: 0xd8e4ff, transparent: true, opacity: 0, depthWrite: false });
    const s = new THREE.Sprite(m); s.renderOrder = 12; scene.add(s); ms.push(s);
  }
  /** mouth world pos, forward dir (unit, horizontal), time t, period; on 0..1 */
  return (mouth, fwd, t, { period = 0.95, on = 1, size = 0.28 } = {}) => {
    ms.forEach((s, i) => {
      const age = ((t + i * period / ms.length * 0 + i * period) % (period * ms.length)) / period; // 0..n
      const a = age; // in periods
      const vis = a < 1.6 ? 1 : 0;
      const k = a / 1.6;
      s.visible = vis > 0 && on > 0.01;
      s.position.copy(mouth).addScaledVector(fwd, 0.08 + k * 0.42).add(V3(0, k * 0.12 - 0.02, 0));
      s.scale.setScalar(size * (0.35 + k * 1.3));
      s.material.opacity = on * 0.42 * Math.sin(Math.min(1, k * 2.2) * Math.PI * 0.5) * (1 - k);
    });
  };
}


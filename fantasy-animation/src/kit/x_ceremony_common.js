// Shared staging for the failed-summoning sequence (s07–s13): continuity positions, extra facial
// expressions, a 9 Hz hand tremble, a rolling 3D tear, and a cast/crowd builder for the square.
import * as THREE from 'three';
import { EXPRESSIONS } from './faces.js';
import { makeCharacter, Poses } from './character.js';
import { makeLantern } from './props.js';
import { makeFireFox, makeStormHawk, makeStoneBear } from './beasts.js';
import { hash01, noise1, TAU, clamp, smoothstep, V3 } from './core.js';

// ------------------------------------------------------------ continuity
// Elin's spot on the dais (same in s10–s13; s01 hook uses the same spot).
export const ELIN_SPOT = { x: 0, z: 5.25 };
export const SPOTS = {
  baker: { x: -1.95, z: 4.15, yaw: 0.35 },
  duke: { x: 1.9, z: 4.1, yaw: -0.4 },
  boy: { x: 3.4, z: 6.9, yaw: -0.5 },
  fox: { x: -1.25, z: 5.0, yaw: 0.9 },
  bear: { x: 4.6, z: 5.2, yaw: -0.55 },
  // rich kids stand at the front of the crowd, flanking Elin's path to the dais
  rich1: { x: -0.95, z: 10.3 },
  rich2: { x: 1.0, z: 10.6 },
  rich3: { x: 2.3, z: 11.4 },
};

// ------------------------------------------------------------ extra expressions (runtime additions)
let exprDone = false;
export function registerExpressions() {
  if (exprDone) return; exprDone = true;
  Object.assign(EXPRESSIONS, {
    // eyes closed, lips apart (whispering) — alternate with 'closed' for mouth movement
    whisper: { arcs: 'closed', browY: 6, browTilt: 0.28, mouth: 'o' },
    whisperShut: { arcs: 'closed', browY: 6, browTilt: 0.28, mouth: 'soft' },
    hopeful: { open: 0.98, lower: 0.1, browY: 12, browTilt: 0.3, pupil: 1.1, sparkle: 1, mouth: 'soft', blushBoost: 0.15 },
    hopefulO: { open: 1.0, lower: 0.05, browY: 14, browTilt: 0.25, pupil: 1.12, sparkle: 1, mouth: 'o', blushBoost: 0.2 },
    nervous: { open: 0.9, lower: 0.12, browY: 8, browTilt: 0.45, pupil: 0.9, mouth: 'wobble', look: [0, 0.2] },
    disbelief: { open: 1.0, lower: 0.0, browY: 16, browTilt: 0.32, pupil: 0.66, mouth: 'flat' },
    hurt: { open: 0.78, lower: 0.22, browY: 8, browTilt: 0.6, pupil: 1.06, sparkle: 1, mouth: 'wobble', look: [0, 0.25] },
    welling: { open: 0.86, lower: 0.26, browY: 9, browTilt: 0.6, pupil: 1.1, sparkle: 1, mouth: 'wobble', tears: 1 },
    sneer: { open: 0.55, lower: 0.25, browY: -2, browTilt: -0.3, pupil: 0.9, mouth: 'smirk', browAsym: 12 },
  });
}

// ------------------------------------------------------------ poses
/** Fast, small tremble (default 9 Hz) for hands/arms; additive. */
export function shiver(t, { amp = 1, hz = 9, seed = 0 } = {}) {
  const w = TAU * hz;
  const n = (k) => Math.sin(t * w + k * 1.7 + seed) * 0.65 + Math.sin(t * w * 1.37 + k * 2.9 + seed) * 0.35;
  return {
    armL: [n(1) * 0.035 * amp, n(2) * 0.012 * amp, 0, n(3) * 0.05 * amp],
    armR: [n(4) * 0.035 * amp, n(5) * 0.012 * amp, 0, n(6) * 0.05 * amp],
    headX: n(7) * 0.006 * amp, spineZ: n(8) * 0.004 * amp,
  };
}
/** Lantern handle rattle angles [x,z] matching shiver(). */
export function rattle(t, { amp = 1, hz = 9, seed = 0 } = {}) {
  const w = TAU * hz;
  return [
    (Math.sin(t * w + 0.4 + seed) * 0.6 + Math.sin(t * w * 1.61 + seed) * 0.4) * 0.05 * amp,
    (Math.sin(t * w * 1.13 + 2.1 + seed) * 0.6 + Math.sin(t * w * 0.77 + seed) * 0.4) * 0.04 * amp,
  ];
}
/** Breathing overlay (small chest/shoulder rise), amp 1 ≈ calm, 2 ≈ shaky/nervous. */
export function breathe(t, amp = 1, rate = 0.33) {
  const b = Math.sin(t * TAU * rate);
  return { spineX: -b * 0.012 * amp, bodyY: b * 0.006 * amp, headX: b * 0.01 * amp };
}

// ------------------------------------------------------------ rolling tear
/**
 * A glossy tear drop parented to a character's head. update(p, side) : p 0..1 = roll progress
 * (0 = at the lower lid, 1 = off the jaw), side = +1 (char's left) / -1.
 */
export function makeTear(ch, { side = -1 } = {}) {
  const geo = new THREE.SphereGeometry(0.016, 12, 10);
  const m = new THREE.MeshStandardMaterial({ color: 0xcfeeff, emissive: 0x9fd8ff, emissiveIntensity: 0.55, roughness: 0.05, metalness: 0.2, transparent: true, opacity: 0.92 });
  const drop = new THREE.Mesh(geo, m); drop.scale.set(0.8, 1.15, 0.6);
  const trail = new THREE.Mesh(new THREE.BoxGeometry(0.008, 1, 0.004), new THREE.MeshStandardMaterial({ color: 0xcfeeff, emissive: 0x9fd8ff, emissiveIntensity: 0.35, roughness: 0.05, transparent: true, opacity: 0.55 }));
  ch.head.add(drop, trail);
  const HD = 0.6, HH = 0.6;
  const x0 = side * 0.112;
  const y0 = -0.085, y1 = -0.29; // under the eye -> jaw (head-local)
  drop.visible = false; trail.visible = false;
  return {
    drop, trail,
    update(p, opacity = 1) {
      const vis = p > 0 && p < 1 && opacity > 0.01;
      drop.visible = vis; trail.visible = vis;
      const y = y0 + (y1 - y0) * clamp(p * 1.05);
      drop.position.set(x0 - side * 0.01 * p, y, HD / 2 + 0.016);
      const len = Math.max(0.001, y0 - y);
      trail.position.set(x0 - side * 0.005 * p, y0 - len / 2 + 0.01, HD / 2 + 0.004);
      trail.scale.y = len;
      const s = 0.65 + 0.35 * smoothstep(0, 0.15, p);
      drop.scale.set(0.8 * s, 1.15 * s + 0.25 * p, 0.6 * s);
      m.opacity = 0.85 * opacity; trail.material.opacity = 0.3 * opacity;
    },
  };
}

// ------------------------------------------------------------ cast
/**
 * Build the ceremony cast into an existing square scene.
 * opts: { owners=true, beasts=true, beastLights=false, rich=true, elinLantern:{light,...}, crowd:{...}|false }
 * Returns { elin, lantern, baker, duke, boy, fox, hawk, bear, rich:[...], crowd, hawkPerch, updateOwners(t, mood) }
 */
export function buildCeremonyCast(ctx, sq, scene, opts = {}) {
  registerExpressions();
  const o = { owners: true, beasts: true, beastLights: false, rich: true, crowd: {}, elinLantern: {}, ...opts };
  const dT = sq.daisTop;
  const elin = makeCharacter('elin').place(ELIN_SPOT.x, ELIN_SPOT.z, 0, dT); scene.add(elin.root);
  const lantern = makeLantern({ light: false, seed: 3, size: 1.35, ...o.elinLantern });
  elin.hand('R').add(lantern.group);
  lantern.setGlow(0, 0);
  const out = { elin, lantern, rich: [] };
  if (o.owners) {
    out.baker = makeCharacter('bakerSon').place(SPOTS.baker.x, SPOTS.baker.z, SPOTS.baker.yaw, dT);
    out.duke = makeCharacter('dukeDaughter').place(SPOTS.duke.x, SPOTS.duke.z, SPOTS.duke.yaw, dT);
    out.boy = makeCharacter('smallBoy').place(SPOTS.boy.x, SPOTS.boy.z, SPOTS.boy.yaw, 0);
    scene.add(out.baker.root, out.duke.root, out.boy.root);
    out.bakerLan = makeLantern({ light: false, seed: 5 }); out.baker.hand('L').add(out.bakerLan.group);
    out.dukeLan = makeLantern({ light: false, seed: 6 }); out.duke.hand('R').add(out.dukeLan.group);
    out.hawkPerch = new THREE.Object3D(); out.duke.hand('L').add(out.hawkPerch);
  }
  if (o.beasts) {
    out.fox = makeFireFox({ scale: 0.85, light: o.beastLights }); out.fox.group.position.set(SPOTS.fox.x, dT, SPOTS.fox.z); out.fox.group.rotation.y = SPOTS.fox.yaw; scene.add(out.fox.group);
    out.hawk = makeStormHawk({ scale: 0.8, light: o.beastLights }); scene.add(out.hawk.group);
    out.bear = makeStoneBear({ scale: 0.62, light: o.beastLights }); out.bear.group.position.set(SPOTS.bear.x, 0, SPOTS.bear.z); out.bear.group.rotation.y = SPOTS.bear.yaw; scene.add(out.bear.group);
  }
  if (o.rich) {
    const r1 = makeCharacter('richKid1').place(SPOTS.rich1.x, SPOTS.rich1.z, Math.PI + 0.15, 0);
    const r2 = makeCharacter('richKid2').place(SPOTS.rich2.x, SPOTS.rich2.z, Math.PI - 0.2, 0);
    const r3 = makeCharacter('richKid3').place(SPOTS.rich3.x, SPOTS.rich3.z, Math.PI - 0.35, 0);
    scene.add(r1.root, r2.root, r3.root);
    out.rich = [r1, r2, r3];
  }
  if (o.crowd) {
    const ex = [{ x: 0, z: 11.8, r: 1.9 }, { x: 0, z: 9.0, r: 1.6 }, { x: SPOTS.rich1.x, z: SPOTS.rich1.z, r: 1.1 }, { x: SPOTS.rich2.x, z: SPOTS.rich2.z, r: 1.1 }, { x: SPOTS.rich3.x, z: SPOTS.rich3.z, r: 1.1 }, { x: SPOTS.bear.x, z: SPOTS.bear.z, r: 2.2 }, { x: SPOTS.boy.x, z: SPOTS.boy.z, r: 1.2 }];
    out.crowd = sq.populateCrowd({ count: 40, rMin: 8.6, rMax: 16, a0: -1.5, a1: 1.5, seed: 71, childFrac: 0.35, ...o.crowd, exclude: [...ex, ...(o.crowd.extraExclude || [])] });
  }
  /** Pose the owners + beasts. mood: 'proud' | 'smirk' | 'laugh' (0..1 weights via opts) */
  out.updateOwners = (t, { smirk = 0, laugh = 0, lookAtElin = 0 } = {}) => {
    const eh = elin.headWorld(V3());
    if (out.baker) {
      let p = Poses.over(Poses.idle(t, { seed: 1 }), Poses.holdLantern(t, { hand: 'L', height: 'low' }));
      if (laugh > 0) p = Poses.over(p, { ...Poses.laugh(t, { seed: 1, amp: 0.6 }), armL: undefined }, laugh);
      out.baker.setPose(p);
      if (out.fox) out.baker.lookAt(out.fox.group.position.clone().add(V3(0, 0.6, 0)), 0.8 * (1 - lookAtElin));
      if (lookAtElin) out.baker.lookAt(eh, lookAtElin);
      out.baker.setExpression(laugh > 0.5 ? 'laugh' : smirk > 0.5 ? 'smirk' : 'happy', t + 1, { look: lookAtElin > 0.5 ? [1, 0] : [0, 0] });
      out.bakerLan.setGlow(0.9, t);
    }
    if (out.duke) {
      const dp = Poses.over(Poses.over(Poses.idle(t, { seed: 2 }), { armL: [1.25, 0.25, 0, 1.0] }), Poses.holdLantern(t, { hand: 'R', height: 'low' }));
      out.duke.setPose(dp);
      out.duke.lookAt(eh, 0.55 + 0.35 * lookAtElin);
      out.duke.setExpression(smirk > 0.3 || laugh > 0 ? 'sneer' : 'smirk', t + 2, { look: [-1, 0] });
      out.dukeLan.setGlow(0.9, t);
      if (out.hawk) {
        out.duke.root.updateMatrixWorld(true);
        out.hawk.group.position.copy(out.hawkPerch.getWorldPosition(V3())).add(V3(0, 0.08, 0));
        out.hawk.group.rotation.y = 0.5;
        out.hawk.update(t, { flap: 0, fly: 0 });
      }
    }
    if (out.boy) {
      out.boy.setPose(Poses.idle(t, { seed: 4 }));
      out.boy.lookAt(lookAtElin > 0.5 ? eh : V3(4.6, 2.2, 6.4), 0.9);
      out.boy.setExpression(laugh > 0.5 ? 'laugh' : smirk > 0.5 ? 'smirk' : 'awe', t + 3, { look: lookAtElin > 0.5 ? [-1, -0.5] : [0, -0.5] });
    }
    if (out.fox) out.fox.update(t, { walk: 0 });
    if (out.bear) out.bear.update(t, {});
  };
  return out;
}

/** Deterministic per-member variation helper for crowds (0..1). */
export const memberRand = (m, k) => hash01(m.seed, k);
export { noise1 };

/**
 * Custom crowd driver (pure). opts: { lean 0..1 (lean in toward look point), look:Vector3, laugh 0..1,
 *   point 0..1 (fraction of laughers that point), onset: per-member stagger seconds for laugh,
 *   expr: default expression, exprLaugh }
 */
export function driveCrowd(crowd, t, { lean = 0, look = null, laugh = 0, laughStart = 0, laughSpread = 0.8, point = 0.3, expr = 'neutral', gaspAt = null } = {}) {
  for (const m of crowd.members) {
    const tt = t + m.phase;
    const r1 = hash01(m.seed, 'r1'), r2 = hash01(m.seed, 'r2');
    let p = Poses.idle(tt, { seed: m.seed });
    // lean in (spine forward + slight crouch toward the dais)
    p = Poses.add(p, { spineX: 0.2 * lean * (0.6 + 0.4 * r1), headX: -0.05 * lean, bodyY: -0.01 * lean });
    let ex = r2 < 0.3 && lean > 0.3 ? 'awe' : expr;
    // staggered laughter
    const on = smoothstep(laughStart + r1 * laughSpread, laughStart + r1 * laughSpread + 0.25, t) * laugh;
    if (on > 0) {
      const amp = 0.7 + 0.5 * r2;
      p = Poses.over(p, Poses.laugh(tt, { seed: m.seed % 17, amp }), on);
      if (r2 < point) p = Poses.over(p, Poses.point(tt, { hand: r1 < 0.5 ? 'R' : 'L', raise: 1.35 + r1 * 0.3 }), on);
      else if (r2 > 0.85) p = Poses.over(p, { armL: [0.35, 0.1, 0, 1.9], armR: [0.35, 0.1, 0, 1.9] }, on); // hold belly
      if (on > 0.5) ex = r1 < 0.15 ? 'sneer' : 'laugh';
    }
    m.ch.setPose(p);
    if (look) m.ch.lookAt(look, 0.75 * (1 - 0.5 * on));
    m.ch.setExpression(ex, tt);
  }
}

// ------------------------------------------------------------ lantern held aloft on the palms
/** Arm pose for holding the lantern up on both palms above the head (amount 0..1 mixes in). */
export const ALOFT_ARMS = [2.65, -0.45, -0.3, 0.45];
const _a = new THREE.Vector3(), _b = new THREE.Vector3();
/**
 * Position a lantern that lives in WORLD space (scene child): w = 0 hangs from Elin's right grip,
 * w = 1 rests upright on her palms (between both hands). lift = extra height (m). swing = [x,z] rad.
 */
export function placeLantern(lantern, ch, w = 0, { lift = 0.5, swing = [0, 0], side = 'R' } = {}) {
  ch.root.updateMatrixWorld(true);
  ch.hand(side).getWorldPosition(_a);
  ch.hand(side === 'R' ? 'L' : 'R').getWorldPosition(_b);
  _b.add(_a).multiplyScalar(0.5); _b.y += lift;
  lantern.group.position.copy(_a).lerp(_b, w);
  lantern.group.rotation.set(swing[0] * (1 - w * 0.7), 0, swing[1] * (1 - w * 0.7));
  lantern.group.scale.setScalar(ch.root.scale.x);
}

// ------------------------------------------------------------ cold-air breath for close-ups
import { breath as _breath } from './weather.js';
/** Breath puffs for several characters: returns { update(t) }. opts per weather.breath (rate, opacity, size). */
export function addBreath(ctx, scene, chars, opts = {}) {
  const list = chars.filter(Boolean).map((ch, i) => {
    const b = _breath(ctx, { rate: 0.3 + 0.04 * i, opacity: 0.42, size: 0.07, seed: 11 + i * 7, ...opts });
    scene.add(b.object); return { ch, b };
  });
  return { update(t, visible = true) { list.forEach(({ ch, b }) => { b.object.visible = visible && ch.root.visible; b.update(t, ch); }); } };
}

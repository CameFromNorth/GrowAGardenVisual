// Camera + post presets for the library/chess look.
//   LOOK.wide / LOOK.medium / LOOK.close / LOOK.macro  -> post overrides (DOF strength, bloom); merge with lib.post(mood)
//   lens(cam, mm)                     set vertical FOV from a focal length on a 24 mm-high sensor (35 mm ≈ 38° vfov)
//   shake(t, {amp, freq, seed, t0, decay})   -> {x,y,z,roll} offsets (pure). Use for impacts: decays after t0.
//   handheld(t, amp)                  gentle constant drift (re-exported from fx.js)
//   zoomPunch(t, t0, {amount, attack, release}) -> FOV multiplier (<1 = punch in), pure
//   orbit(center, radius, yaw, pitch) -> Vector3 camera position around a point
//   frame(cam, pos, subject, {sx, sy, roll}) = aimAt (autofocus on subject)
import * as THREE from 'three';
import { aimAt, focusOn, clamp, ease, noise1, lerp } from './core.js';
import { handheld } from './fx.js';
export { aimAt, focusOn, handheld };

export const LOOK = {
  // light touch by default (reference keeps backgrounds readable); strong blur only for genuine macro shots
  wide: { dof: { aperture: 0.2, maxBlur: 5 } },
  medium: { dof: { aperture: 0.3, maxBlur: 7 } },
  close: { dof: { aperture: 0.45, maxBlur: 9, range: 0.2 } },
  macro: { dof: { aperture: 1.6, maxBlur: 26, range: 0.08 } },
};
/** merge post presets: look(LOOK.close, lib.post('green'), {bloomStrength: 1}) */
export function look(...parts) {
  const o = {};
  for (const p of parts) for (const k in p) o[k] = k === 'dof' && p[k] && o[k] ? { ...o[k], ...p[k] } : p[k];
  return o;
}
export function lens(cam, mm) { cam.fov = 2 * Math.atan(12 / mm) * 180 / Math.PI; cam.updateProjectionMatrix(); return cam; }

/** impact shake: strongest at t0, decays with `decay` seconds; returns offsets in metres / radians */
export function shake(t, { amp = 0.03, freq = 18, seed = 1, t0 = -1e9, decay = 0.35 } = {}) {
  const u = t - t0; if (u < 0) return { x: 0, y: 0, z: 0, roll: 0 };
  const k = t0 < -1e8 ? 1 : Math.exp(-u / decay);
  const n = (s) => noise1(t * freq, seed + s);
  return { x: n(1) * amp * k, y: n(2) * amp * k, z: n(3) * amp * 0.5 * k, roll: n(4) * amp * 0.6 * k };
}
/** quick zoom punch: fov multiplier dips to (1-amount) in `attack` s then eases back over `release` s */
export function zoomPunch(t, t0, { amount = 0.12, attack = 0.08, release = 0.6, hold = 0 } = {}) {
  const u = t - t0; if (u < 0) return 1;
  if (u < attack) return 1 - amount * ease.outCubic(u / attack);
  if (u < attack + hold) return 1 - amount;
  return 1 - amount * (1 - ease.inOutCubic(clamp((u - attack - hold) / release)));
}
/** hold-in punch (stays zoomed): 1 -> 1-amount */
export function zoomIn(t, t0, { amount = 0.15, dur = 0.25 } = {}) { return 1 - amount * ease.outCubic(clamp((t - t0) / dur)); }
export function orbit(center, radius, yaw, pitch = 0.2, out = new THREE.Vector3()) {
  return out.set(center.x + Math.sin(yaw) * Math.cos(pitch) * radius, center.y + Math.sin(pitch) * radius, center.z + Math.cos(yaw) * Math.cos(pitch) * radius);
}
/** apply a shake result to a camera after aimAt */
export function applyShake(cam, s) { cam.position.x += s.x; cam.position.y += s.y; cam.position.z += s.z; cam.rotateZ(s.roll); cam.updateMatrixWorld(); }
export function frame(cam, pos, subject, o) { return aimAt(cam, pos, subject, o); }

/**
 * Camera position in front of a character's face: dist metres along its facing direction, rotated by `side` rad
 * around the head (+ = toward the character's left), raised by `up` metres. Returns a Vector3.
 */
export function frontOf(ch, dist = 1.6, { side = 0, up = 0, from } = {}) {
  const head = from || ch.headWorld();
  const yaw = ch.root.rotation.y + side;
  return new THREE.Vector3(head.x + Math.sin(yaw) * dist, head.y + up, head.z + Math.cos(yaw) * dist);
}

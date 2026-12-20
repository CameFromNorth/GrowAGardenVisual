// Pose library for block characters. Every function is PURE in its arguments (t, options) — no state between frames.
// A pose is a plain object; missing keys take DEFAULTS. Angles in radians.
//   bodyX/Y/Z (m offset of the hips), bodyRX/RY/RZ (whole body incl. legs),
//   spineX (+ = lean forward), spineY (+ = twist to own left), spineZ (+ = lean to own right... small values),
//   headX (+ = nod down), headY (+ = turn to own left), headZ (tilt),
//   armL / armR = [raise forward, spread outward, twist about the arm], legL / legR = [swing forward, spread]
// Combine: over(base, layer, w) (layer's keys replace base's, blended by w), mix(a, b, w), add(a, b, w) (additive).
import { noise1, clamp, lerp, ease, smoothstep, TAU } from './core.js';

export const DEFAULTS = {
  bodyX: 0, bodyY: 0, bodyZ: 0, bodyRX: 0, bodyRY: 0, bodyRZ: 0,
  spineX: 0, spineY: 0, spineZ: 0, headX: 0, headY: 0, headZ: 0,
  armL: [0, 0.06, 0], armR: [0, 0.06, 0], legL: [0, 0.01], legR: [0, 0.01],
};
const LIMBS = ['armL', 'armR', 'legL', 'legR'];
export function fullPose(p) {
  const o = { ...DEFAULTS, ...p };
  for (const k of LIMBS) o[k] = [...DEFAULTS[k].map((v, i) => (p[k] && p[k][i] != null ? p[k][i] : v))];
  return o;
}
const lerpArr = (a, b, w) => a.map((v, i) => lerp(v, b[i] ?? v, w));
/** layer's keys replace base's (blended by w) */
export function over(base, layer, w = 1) {
  const o = { ...base };
  for (const k in layer) {
    const b = base[k] ?? (Array.isArray(layer[k]) ? DEFAULTS[k] : DEFAULTS[k] ?? 0);
    o[k] = Array.isArray(layer[k]) ? lerpArr(b || layer[k].map(() => 0), layer[k], w) : lerp(b ?? 0, layer[k], w);
  }
  return o;
}
export function mix(a, b, w) { return over(fullPose(a), fullPose(b), w); }
/** additive: base + w·layer (arrays element-wise) */
export function add(base, layer, w = 1) {
  const o = { ...base };
  for (const k in layer) {
    if (Array.isArray(layer[k])) { const b = base[k] || DEFAULTS[k] || layer[k].map(() => 0); o[k] = b.map((v, i) => v + (layer[k][i] || 0) * w); }
    else o[k] = (base[k] ?? 0) + layer[k] * w;
  }
  return o;
}
const breathe = (t, seed = 0, amp = 1) => ({
  spineX: 0.015 * Math.sin(t * 1.7 + seed) * amp,
  headX: (0.02 * Math.sin(t * 1.7 + seed + 0.6) + 0.03 * noise1(t * 0.35, seed + 3)) * amp,
  headY: 0.06 * noise1(t * 0.25, seed + 11) * amp,
  bodyY: 0.004 * Math.sin(t * 1.7 + seed) * amp,
});

/** SIT (seated at the table, hands resting on the table edge). table: arms reach the table top. */
const SIT_LEGS = { legL: [Math.PI / 2, 0.03], legR: [Math.PI / 2, 0.03] };
export const Poses = {
  stand(t = 0, { seed = 0, amp = 1 } = {}) {
    const b = breathe(t, seed, amp);
    return { ...b, armL: [0.02 * Math.sin(t * 1.7 + seed), 0.07, 0], armR: [0.02 * Math.sin(t * 1.7 + seed + 1), 0.07, 0] };
  },
  idle(t = 0, o = {}) { return Poses.stand(t, o); },
  /** seated idle, forearms on the table. lean 0..1 extra forward lean */
  sit(t = 0, { seed = 0, amp = 1, lean = 0, arms = 'table' } = {}) {
    const b = breathe(t, seed, amp);
    const armsP = arms === 'lap' ? { armL: [0.55, 0.05, 0], armR: [0.55, 0.05, 0] }
      : arms === 'down' ? { armL: [0.15, 0.1, 0], armR: [0.15, 0.1, 0] }
        : { armL: [1.05 + 0.02 * Math.sin(t * 1.7 + seed), 0.02, 0], armR: [1.05 + 0.02 * Math.sin(t * 1.7 + seed + 0.8), 0.02, 0] };
    return { ...b, ...SIT_LEGS, ...armsP, spineX: 0.08 + 0.32 * lean + b.spineX, headX: b.headX + 0.15 * lean };
  },
  /** seated, leaning over the board (amount 0..1) and looking down at it */
  leanIn(t = 0, { seed = 0, amount = 1 } = {}) {
    const b = breathe(t, seed, 0.6);
    return { ...b, ...SIT_LEGS, spineX: 0.1 + 0.32 * amount, headX: 0.15 + 0.4 * amount + b.headX,
      armL: [1.1 + 0.25 * amount, -0.06, 0], armR: [1.1 + 0.25 * amount, -0.06, 0] };
  },
  lookBoard(t = 0, o = {}) { return Poses.leanIn(t, { amount: 0.6, ...o }); },
  /** point with one arm (raise = how high: 1.2 ≈ horizontal forward ~ 1.57); use ch.aimArm for exact targets */
  point(t = 0, { hand = 'R', raise = 1.35, spread = -0.15, seated = true } = {}) {
    const base = seated ? Poses.sit(t) : Poses.stand(t);
    return over(base, { ['arm' + hand]: [raise + 0.03 * Math.sin(t * 3), spread, 0], spineY: (hand === 'R' ? 1 : -1) * 0.08 });
  },
  /** reach toward the board and pick a piece: p 0..1 (0 rest, 0.5 at the piece, 1 back holding it up a bit) */
  reach(t = 0, { hand = 'R', p = 0.5, seated = true } = {}) {
    const base = seated ? Poses.sit(t) : Poses.stand(t);
    const k = Math.sin(clamp(p) * Math.PI); // out and back
    return over(base, { ['arm' + hand]: [1.05 + 0.45 * k + 0.25 * clamp((p - 0.5) * 2), -0.12 * k, 0], spineX: 0.1 + 0.22 * k, headX: 0.25 + 0.25 * k });
  },
  /** hold a piece up beside the head (arm forward-up, fist at shoulder/head height), like the reference ~27 s */
  holdUp(t = 0, { hand = 'R', seated = true, height = 0.5 } = {}) {
    const base = seated ? Poses.sit(t) : Poses.stand(t);
    return over(base, { ['arm' + hand]: [1.45 + 0.35 * height + 0.02 * Math.sin(t * 2.1), 0.18, 0], headY: (hand === 'R' ? -1 : 1) * 0.12, headX: -0.05 });
  },
  /** place / slam a piece: p 0..1 — lift (0–0.45), hang (0.45–0.6), fast drop (0.6–0.72), settle. slam=true exaggerates */
  place(t = 0, { hand = 'R', p = 0, slam = false, seated = true } = {}) {
    const base = seated ? Poses.sit(t) : Poses.stand(t);
    const up = slam ? 2.3 : 1.65, down = slam ? 1.0 : 1.2;
    let r;
    if (p < 0.45) r = lerp(1.05, up, ease.inOutCubic(p / 0.45));
    else if (p < 0.6) r = up;
    else if (p < 0.72) r = lerp(up, down, ease.inQuad((p - 0.6) / 0.12));
    else r = lerp(down, 1.1, ease.outCubic((p - 0.72) / 0.28));
    const lean = slam ? 0.15 + 0.2 * smoothstep(0.55, 0.72, p) * (1 - smoothstep(0.8, 1, p)) : 0.15;
    return over(base, { ['arm' + hand]: [r, -0.1, 0], spineX: 0.08 + lean, headX: 0.3 });
  },
  armsCrossed(t = 0, { seated = true, seed = 0 } = {}) {
    const base = seated ? Poses.sit(t, { seed }) : Poses.stand(t, { seed });
    return over(base, { armL: [1.2, -0.62, 0.3], armR: [1.12, -0.6, 0.3], spineX: -0.04, headX: -0.04 });
  },
  shrug(t = 0, { p = 1, seated = true } = {}) {
    const base = seated ? Poses.sit(t) : Poses.stand(t);
    const k = ease.outBack(clamp(p));
    return over(base, { armL: [0.85, 0.65 * k, -0.6 * k], armR: [0.85, 0.65 * k, -0.6 * k], headZ: 0.18 * k, headX: -0.05, bodyY: 0.01 * k });
  },
  /** additive head layers */
  headTilt(t = 0, { amount = 0.22 } = {}) { return { headZ: amount, headX: -0.04 }; },
  nod(t = 0, { rate = 2.2, amp = 0.16, t0 = 0, count = 2 } = {}) {
    const u = t - t0; const on = u > 0 && u < count / rate;
    return { headX: on ? amp * Math.sin(u * rate * TAU) * (u * rate < 0.5 ? 1 : 1) : 0 };
  },
  shakeHead(t = 0, { rate = 2.5, amp = 0.25, t0 = 0, count = 2 } = {}) {
    const u = t - t0; const on = u > 0 && u < count / rate;
    return { headY: on ? amp * Math.sin(u * rate * TAU) : 0 };
  },
  celebrate(t = 0, { seated = false } = {}) {
    const bounce = Math.abs(Math.sin(t * 6));
    const base = seated ? Poses.sit(t) : Poses.stand(t);
    return over(base, { armL: [2.75 + 0.2 * Math.sin(t * 12), 0.35, 0], armR: [2.75 + 0.2 * Math.sin(t * 12 + 1.5), 0.35, 0], bodyY: seated ? 0.03 * bounce : 0.08 * bounce, headX: -0.25, spineX: -0.08 });
  },
  /** thinking: hand to chin */
  think(t = 0, { hand = 'R', seated = true } = {}) {
    const base = seated ? Poses.sit(t) : Poses.stand(t);
    return over(base, { ['arm' + hand]: [2.25, -0.42, 0], headX: 0.05 + 0.03 * Math.sin(t * 0.8), headZ: 0.08 });
  },
  facepalm(t = 0, { hand = 'R', seated = true } = {}) {
    const base = seated ? Poses.sit(t) : Poses.stand(t);
    return over(base, { ['arm' + hand]: [2.5, -0.3, 0], headX: 0.35, spineX: 0.2 });
  },
  walk(t = 0, { speed = 1.6, amp = 1 } = {}) {
    const ph = t * speed * Math.PI; const s = Math.sin(ph) * 0.6 * amp;
    return { legL: [s, 0.01], legR: [-s, 0.01], armL: [-s * 0.8, 0.06, 0], armR: [s * 0.8, 0.06, 0], bodyY: 0.02 * Math.abs(Math.cos(ph)) * amp, headX: 0.02, spineY: 0.04 * Math.sin(ph) };
  },
  run(t = 0, { speed = 3 } = {}) { const w = Poses.walk(t, { speed, amp: 1.5 }); return { ...w, spineX: 0.2 }; },
  /** stand up from a seat: p 0..1 (use with a root y going from seatTop-SIT_DROP to 0) */
  standUp(t = 0, { p = 1 } = {}) { return mix(Poses.sit(t), Poses.stand(t), ease.inOutCubic(clamp(p))); },
  /** floating in the void: limbs drifting slowly, arms out */
  float(t = 0, { seed = 0, amp = 1 } = {}) {
    const n = (k, f = 0.4) => noise1(t * f, seed + k) * amp;
    return { armL: [0.6 + 0.4 * n(1), 0.7 + 0.3 * n(2), 0], armR: [0.4 + 0.4 * n(3), 0.75 + 0.3 * n(4), 0], legL: [0.25 + 0.3 * n(5), 0.15], legR: [-0.15 + 0.3 * n(6), 0.18], headX: -0.1 + 0.15 * n(7), headY: 0.2 * n(8), spineX: 0.1 * n(9), headZ: 0.1 * n(10) };
  },
  /** falling (arms flailing up) */
  fall(t = 0, { seed = 0 } = {}) {
    const f = (k, fr) => Math.sin(t * fr + k);
    return { armL: [2.6 + 0.4 * f(0, 9), 0.5 + 0.2 * f(1, 7), 0], armR: [2.5 + 0.4 * f(2, 8), 0.55 + 0.2 * f(3, 6), 0], legL: [0.4 + 0.35 * f(4, 7), 0.2], legR: [-0.2 + 0.35 * f(5, 8), 0.2], headX: -0.3, spineX: -0.15 };
  },
  /** surprised jolt: p 0..1 (0 = rest, peak at 0.25) */
  startle(t = 0, { p = 0, seated = true } = {}) {
    const k = Math.sin(clamp(p) * Math.PI) * (p < 0.25 ? 1 : 1);
    const base = seated ? Poses.sit(t) : Poses.stand(t);
    return over(base, { spineX: -0.2 * k, headX: -0.25 * k, armL: [0.9 + 0.6 * k, 0.35 * k, 0], armR: [0.9 + 0.6 * k, 0.35 * k, 0], bodyY: 0.03 * k });
  },
};

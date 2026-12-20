// Picture boxes: where the 3D camera image sits inside the 1080×1920 frame (black elsewhere, overlay on top).
// All numbers are in OUTPUT pixels at scale 1 (1080×1920). Edit the presets here when the analyst's numbers change.
//
// A shot picks its box with (first match wins):
//   1. `export default { id, box: 'early' | 'late' | 'full' | {x,y,w,h}, build() {...} }`   (shot module, static)
//   2. `"box": ...` on the timeline entry (same values)
//   3. DEFAULT_RULE(entry): by shot start time (reference: early box for the first 18 s, late box after)
// Test rigs rendered with captureShot() default to 'full'.
// Animated crop (e.g. the reference's early->late squeeze at 18.02–18.27 s): a shot module may also export
//   boxAt(tl, dur, t) -> spec    (same values as box; usually lerpBox(BOXES.early, BOXES.late, k))
// The 3D image is still RENDERED at the static `box` size (camera framing unchanged); boxAt only clips what is
// shown (black outside). Keep boxAt inside the static box. Numbers from ref/analysis/REFERENCE.md §2:
//   0–18.02 s: 1080x1288 at y=326 · 18.02–18.27 s squeeze (ease-out, symmetric) · 18.27–end: 1080x1080 at y=420.
//   8.83–9.52 s the picture is pure black (title card) — do that in the shot/overlay, not here.
export const BOXES = {
  early: { x: 0, y: 326, w: 1080, h: 1288 },
  late: { x: 0, y: 420, w: 1080, h: 1080 },
  full: { x: 0, y: 0, w: 1080, h: 1920 },
};
export const EARLY_UNTIL = 18.0; // seconds (shots STARTING before this get 'early')
export const SQUEEZE = { t0: 18.02, t1: 18.27 }; // reference layout change (global seconds)

/** blend two box specs (k 0..1); string presets allowed */
export function lerpBox(a, b, k) {
  const A = typeof a === 'string' ? BOXES[a] : a, B = typeof b === 'string' ? BOXES[b] : b;
  const l = (u, v) => u + (v - u) * k;
  return { x: l(A.x, B.x), y: l(A.y, B.y), w: l(A.w, B.w), h: l(A.h, B.h) };
}
/** the reference squeeze as a boxAt helper: export default { box:'early', boxAt: (tl, dur, t) => squeezeBox(t), ... } */
export function squeezeBox(t) {
  const k = Math.min(1, Math.max(0, (t - SQUEEZE.t0) / (SQUEEZE.t1 - SQUEEZE.t0)));
  return lerpBox('early', 'late', 1 - (1 - k) * (1 - k)); // ease-out
}

export function DEFAULT_RULE(entry) {
  if (entry.test) return 'full';
  return entry.start < EARLY_UNTIL ? 'early' : 'late';
}

/** -> {x,y,w,h} in actual render pixels (scaled, even sizes). */
export function resolveBox(spec, entry, W, H, scale) {
  let b = spec ?? DEFAULT_RULE(entry);
  if (typeof b === 'string') b = BOXES[b] || BOXES.full;
  const s = scale;
  const even = (v) => Math.max(2, Math.round(v * s / 2) * 2);
  const w = Math.min(W, even(b.w)), h = Math.min(H, even(b.h));
  const x = Math.round((b.x ?? (1080 - b.w) / 2) * s), y = Math.round(b.y * s);
  return { x, y, w, h };
}

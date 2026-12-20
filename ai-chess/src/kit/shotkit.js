// Shot helpers shared by the story shots (s01…s21): talking accents on word times, whip pans, camera pose blending,
// top-down board framing that matches the 2D board, and the story's board state at any time.
//
//   talk(words, t, {attack, decay})          -> 0..1 accent envelope peaking just after each word onset (absolute t)
//   wordPulse(words, t) -> {a, i, w}          accent + index of the current word
//   whip(t, t0, dur, amount)                  -> {off, vel} eased angular offset (rad) + its speed (for smear)
//   camPose(cam) / setPose(cam, pose) / lerpPose(a, b, k)   {pos, quat, fov} snapshots and blends (slerp)
//   topDown(cam, worldCenter, {spanM, spanPx, sx, sy, roll, box})  straight-down camera so that spanM metres of the
//        board measure spanPx output pixels and worldCenter lands at output pixel (sx, sy); White (world +X) at bottom
//   storyBoard(chess, t)                       pieces as they stand at absolute story time t (moves applied instantly)
//   BOARD2D                                    where the 2D board sits in the frame at the s04→s05 and s17→s18 cuts
import * as THREE from 'three';
import { clamp, ease, lerp } from './core.js';

// -------------------------------------------------------------------------------------------- talking
export function wordPulse(words = [], t, { attack = 0.06, decay = 0.22 } = {}) {
  let a = 0, i = -1;
  for (let k = 0; k < words.length; k++) {
    const w = words[k]; const u = t - w.start;
    if (u < 0) break;
    i = k;
    const env = u < attack ? ease.outCubic(u / attack) : Math.exp(-(u - attack) / decay);
    // longer / stressed words (more letters) hit a little harder
    const amp = 0.7 + 0.3 * clamp(((w.w || '').length - 2) / 6);
    a = Math.max(a, env * amp);
  }
  return { a, i, w: i >= 0 ? words[i] : null };
}
export const talk = (words, t, o) => wordPulse(words, t, o).a;

// -------------------------------------------------------------------------------------------- whip pans
/** eased whip: offset goes 0 -> amount over [t0, t0+dur] (fast in the middle). vel = d(off)/dt (rad/s). */
export function whip(t, t0, dur, amount = 1) {
  const u = clamp((t - t0) / dur);
  const k = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2; // inOutCubic
  const dk = u <= 0 || u >= 1 ? 0 : (u < 0.5 ? 12 * u * u : 3 * Math.pow(-2 * u + 2, 2)) / dur;
  return { off: k * amount, vel: dk * amount, k };
}
/** smear in output px (1080 scale) for an angular speed (rad/s) at a given vertical fov: pixels moved per frame / 2 */
export function smearPx(vel, fovDeg, fps = 30, boxH = 1288) {
  const pxPerRad = (boxH / 2) / Math.tan((fovDeg * Math.PI) / 360);
  return Math.min(260, (Math.abs(vel) * pxPerRad) / fps) * Math.sign(vel);
}

// -------------------------------------------------------------------------------------------- camera poses
export function camPose(cam) { return { pos: cam.position.clone(), quat: cam.quaternion.clone(), fov: cam.fov }; }
export function setPose(cam, p) { cam.position.copy(p.pos); cam.quaternion.copy(p.quat); cam.fov = p.fov; cam.updateProjectionMatrix(); cam.updateMatrixWorld(); return cam; }
export function lerpPose(a, b, k) { return { pos: a.pos.clone().lerp(b.pos, k), quat: a.quat.clone().slerp(b.quat, k), fov: lerp(a.fov, b.fov, k) }; }
/** pose of a temp camera after aim(cam) — lets shots build A/B poses with aimAt / topDown and blend them */
const _tmpCam = new THREE.PerspectiveCamera();
export function poseFrom(aspect, fn) { _tmpCam.aspect = aspect; _tmpCam.up.set(0, 1, 0); fn(_tmpCam); _tmpCam.updateProjectionMatrix(); return camPose(_tmpCam); }

// -------------------------------------------------------------------------------------------- top-down framing
/**
 * Where the 2D board sits (output px, 1080×1920) on the first frame of the 2D shots, so our top-down 3D endings cut
 * into them on matched framing. Numbers measured on the reference frames; the 2D lead's board should use the same
 * (or tell the 3D lead to update these). size = 8 squares (no border); roll in rad, + = counter-clockwise on screen.
 */
export const BOARD2D = {
  s05: { cx: 564, cy: 1000, size: 840, roll: 0.0 },          // whole board, White at the bottom
  s18: { sq: 'c4', cx: 510, cy: 980, sqPx: 380, roll: 0.07 }, // tight on the queen's square c4
};
/**
 * Straight-down camera. spanM metres (e.g. 8 squares) -> spanPx output px; worldCenter at output px (sx, sy).
 * box = picture box in OUTPUT px at scale 1 ({x,y,w,h}); roll + = counter-clockwise on screen. White (+X) at bottom.
 */
export function topDown(cam, center, { spanM, spanPx, sx = 540, sy = 960, roll = 0, box, fov } = {}) {
  if (fov) cam.fov = fov;
  const th = Math.tan((cam.fov * Math.PI) / 360);
  const hh = (spanM * box.h) / (2 * spanPx); // half visible height in metres at the board plane
  const d = hh / th, hw = hh * (box.w / box.h);
  // screen axes: up = world -X (White at the bottom), right = world -Z; then roll
  const up = new THREE.Vector3(-1, 0, 0), right = new THREE.Vector3(0, 0, -1);
  const c = Math.cos(roll), s = Math.sin(roll);
  const upR = up.clone().multiplyScalar(c).addScaledVector(right, -s);
  const rightR = right.clone().multiplyScalar(c).addScaledVector(up, s);
  const u = (sx - box.x) / box.w, v = (sy - box.y) / box.h;
  const pos = center.clone().add(new THREE.Vector3(0, d, 0))
    .addScaledVector(rightR, -(u - 0.5) * 2 * hw).addScaledVector(upR, (v - 0.5) * 2 * hh);
  cam.position.copy(pos); cam.up.copy(upR);
  cam.lookAt(pos.clone().add(new THREE.Vector3(0, -1, 0)));
  cam.updateProjectionMatrix(); cam.updateMatrixWorld();
  cam.userData.focus = d; // autofocus on the board plane
  return cam;
}

/**
 * Straight-down (slightly keystoned) camera whose board image matches a 2D board shot's FIRST frame, read straight
 * from the 2D lead's module (spec.cam[0], spec.clip, box) so the cut lands on matched framing even if he re-frames.
 * chess = our set; box = OUR picture box (output px) at that frame; t = film time of that first frame.
 */
export function matchBoard2D(cam, chess, mod, { box, fov = 40, t } = {}) {
  const sp = mod.spec, k0 = sp.cam[0];
  const rect = (sp.clip && sp.clip(t ?? sp.start)) || mod.box;
  const U = rect.w / k0.size;
  const a8 = chess.squareWorld('a8', new THREE.Vector3()), fv = chess.squareWorld('b8', new THREE.Vector3()).sub(a8), rv = chess.squareWorld('a7', new THREE.Vector3()).sub(a8);
  const at = (bx, by) => a8.clone().addScaledVector(fv, bx - 0.5).addScaledVector(rv, by - 0.5);
  const P = at(k0.cx, k0.cy);
  const SQm = fv.length();
  topDown(cam, P, { spanM: SQm, spanPx: U, sx: rect.x + rect.w / 2, sy: rect.y + rect.h / 2, roll: (k0.rot * Math.PI) / 180, box, fov }); // canvas rot (y down) − = ccw; topDown roll + = ccw … measured: same sign
  // keystone: the 2D board scales rows by 1/(1 - tilt*d/Rh); a camera pitched by atan(tilt*f/Rh) about P does the same
  const f = (box.h / 2) / Math.tan((cam.fov * Math.PI) / 360);
  const th = Math.atan(((k0.tilt ?? 0) * f) / rect.h);
  if (th) {
    const right = new THREE.Vector3(1, 0, 0).applyQuaternion(cam.quaternion);
    const q = new THREE.Quaternion().setFromAxisAngle(right, th);
    cam.position.sub(P).applyQuaternion(q).add(P);
    cam.quaternion.premultiply(q); cam.up.applyQuaternion(q);
    cam.updateMatrixWorld();
  }
  cam.userData.focus = cam.position.distanceTo(P);
  return { P, U, rect, at };
}

// -------------------------------------------------------------------------------------------- story board state
/** the moves of the story (absolute times = when the 2D board shows them; 3D shots after that show the result) */
export const STORY_MOVES = [
  { from: 'c4', to: 'c6', at: 19.65 }, // Qxc6+ (2D shot s18)
  { from: 'b7', to: 'c6', at: 20.6 },  // bxc6
];
/** put the chess set into the story position at absolute time t (call after chess.reset()). Returns the set. */
export function storyBoard(chess, t, { except = [] } = {}) {
  const mv = STORY_MOVES.filter((m) => t >= m.at).map((m) => ({ from: m.from, to: m.to, t0: -1e9, t1: -1e9 + 1e-3 }));
  if (mv.length) chess.applyMoves(mv, 0);
  for (const sq of except) { const p = chess.at(sq); if (p) p.visible = false; }
  return chess;
}

/** world point at screen fraction (sx, sy from top-left, 0..1) `dist` metres in front of the camera (after aiming) */
export function screenPoint(cam, sx, sy, dist) {
  cam.updateMatrixWorld();
  const v = new THREE.Vector3(sx * 2 - 1, 1 - sy * 2, 0.5).unproject(cam).sub(cam.position).normalize();
  return cam.position.clone().addScaledVector(v, dist);
}

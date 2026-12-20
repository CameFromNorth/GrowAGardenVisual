// Story stage for the library shots: the table in OUR position at the shot's moment, Dad (White, seat W, +X),
// The Man (Black, seat B, −X) with the house keys, and ChatGPT standing at Dad's side (+Z) — or an AI in Dad's seat.
//   const S = storyStage(ctx, { mood, W: 'dad', B: 'man', gpt: 'standing' | null, keys: true, look })
//   per frame: S.begin(tl) (library fx, board = story position at absolute time), pose characters, S.keys(t, …), camera
import * as THREE from 'three';
import { buildTableStage } from './stage.js';
import { makeCast } from './cast.js';
import { PUZZLE_FEN } from './chess3d.js';
import { makeKeys, holdItem, hangItem } from './props.js';
import { storyBoard } from './shotkit.js';
import { TABLE } from './env_library.js';

export const GPT_STAND = { x: 1.95, z: 1.05, yaw: -Math.PI / 2 - 0.35 }; // beside Dad's chair, turned a little to the board

export function storyStage(ctx, o = {}) {
  const st = buildTableStage(ctx, { mood: o.mood || 'warm', W: o.W === undefined ? 'dad' : o.W, B: o.B === undefined ? 'man' : o.B, fen: PUZZLE_FEN, look: o.look || 'medium', post: o.post });
  let gpt = null;
  if (o.gpt === 'standing') {
    gpt = makeCast('chatgpt'); gpt.place(GPT_STAND.x, GPT_STAND.z, GPT_STAND.yaw, 0); st.scene.add(gpt.root);
  }
  // ChatGPT's rim outline: none in the warm shots, thin (half width) in the green ones — as in the reference
  for (const ch of [st.W, st.B, gpt]) if (ch && ch.spec?.name === 'chatgpt') {
    if ((o.mood || 'warm') === 'warm') ch.setRim(0); else ch.setRimWidth((ch.spec.rim?.width ?? 1.3) * 0.5);
  }
  let keys = null;
  if (o.keys !== false && st.B && (o.B === undefined || o.B === 'man')) { keys = makeKeys(); holdItem(st.B, keys, o.keysHand || 'R', { offset: [0, -0.05, 0.03] }); }
  const shotStart = ctx.shot?.start ?? 0;
  // soft key for faces (no shadows): call S.lightFace(target, fromPos, intensity) per frame; off unless used
  const faceL = new THREE.PointLight(o.faceColor || '#fff1e6', 0, 2.6, 1.6); st.scene.add(faceL);
  return {
    ...st, gpt, keysObj: keys, shotStart, TABLE,
    words: ctx.shot?.words || [],
    /** put the soft face key between `from` (usually the camera) and the face, a little above */
    lightFace(target, from, intensity = 2.5, { up = 0.3, dist = 0.75 } = {}) {
      const d = from.clone().sub(target).normalize();
      faceL.position.copy(target).addScaledVector(d, dist); faceL.position.y += up; faceL.intensity = intensity;
    },
    /** absolute story time of local tl */
    abs(tl) { return shotStart + tl; },
    begin(tl, { except = [] } = {}) { st.update(tl); storyBoard(st.chess, shotStart + tl, { except }); },
    /** keep the keys hanging from the Man's right fist; swing in rad, worldOffset pushes them off the fist */
    keys(t, { yaw = Math.PI / 2, swing = 0.1 * Math.sin(t * 3.1), offset = [0.1, -0.06, 0] } = {}) { if (keys) hangItem(keys, yaw, swing, offset); },
  };
}
export const V3 = (x, y, z) => new THREE.Vector3(x, y, z);

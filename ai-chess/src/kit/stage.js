// Stage: one-call setup for the standard table shot (library + table + board + two seated characters + camera).
//   const st = buildTableStage(ctx, { mood:'warm', W:'playerA', B:'playerB', fen, extraCast: {...} })
//   st.scene, st.camera, st.lib, st.chess, st.W, st.B (characters), st.post (mood post merged with LOOK.medium)
//   per frame: st.update(t) (library flicker/dust + chess reset) then pose characters, move pieces, aim camera.
import * as THREE from 'three';
import { buildLibrary, TABLE, seatChar } from './env_library.js';
import { makeCast } from './cast.js';
import { makeChessSet } from './chess3d.js';
import { LOOK, look } from './camera.js';

export function buildTableStage(ctx, o = {}) {
  const scene = new THREE.Scene();
  const lib = buildLibrary(ctx, { scene, mood: o.mood || 'warm', ...(o.library || {}) });
  const chess = makeChessSet({ fen: o.fen, whiteAt: '+x', ...(o.chess || {}) });
  chess.group.position.copy(TABLE.boardCenter); scene.add(chess.group);
  const chars = {};
  for (const seat of ['W', 'B']) {
    const who = o[seat] === undefined ? (seat === 'W' ? 'chatgpt' : 'playerB') : o[seat];
    if (!who) { if (lib.chairs[seat]) lib.chairs[seat].visible = false; continue; } // empty seat: no chair (camera side)
    const ch = typeof who === 'string' ? makeCast(who) : who;
    seatChar(ch, seat); scene.add(ch.root); chars[seat] = ch;
  }
  const camera = new THREE.PerspectiveCamera(o.fov ?? 38, ctx.aspect, 0.05, 60);
  const post = look(lib.post(o.mood || 'warm'), LOOK[o.look || 'medium'], o.post || {});
  return {
    scene, camera, lib, chess, chars, W: chars.W, B: chars.B, post, TABLE,
    update(t) { lib.update(t); chess.reset(); },
  };
}

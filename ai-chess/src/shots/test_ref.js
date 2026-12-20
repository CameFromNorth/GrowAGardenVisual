// Composed frames imitating reference beats (for look comparison only). --v r1 | r8 | r12 | r15 | r18 | r27
//   npm run still -- --test test_ref --v r18 --box late --out ...
import * as THREE from 'three';
import { buildTableStage } from '../kit/stage.js';
import { Poses, over } from '../kit/poses.js';
import { aimAt, focusOn, V3 } from '../kit/core.js';
import { LOOK, look, lens, frontOf } from '../kit/camera.js';
import { makeKeys, holdItem, hangItem } from '../kit/props.js';
import { makePiece } from '../kit/chess3d.js';
import { TABLE } from '../kit/env_library.js';

const MID_FEN = 'r3k2r/pp1n1ppp/2p1pn2/q2p4/2PP4/2N1PN2/PPQ2PPP/R3KB1R w KQkq - 0 1';
const END_FEN = '6k1/1p3pp1/p1b1r2p/2p5/2P1B3/1P3NP1/P4P1P/3R2K1 w - - 0 1';
const FEN8 = '2r2rk1/pp3ppp/2n1b3/3q4/3P4/2N1BQ2/PP3PPP/R4RK1 w - - 0 1';

const SETUPS = {
  r1: { mood: 'warm', W: 'dad', B: 'man', fen: MID_FEN, look: 'wide' },
  r8: { mood: 'warm', W: 'playerA', B: 'playerB', fen: FEN8, look: 'close' },
  r4: { mood: 'warm', W: null, B: 'man', fen: MID_FEN, look: 'close' },
  r12: { mood: 'gold', W: 'claude', B: null, fen: MID_FEN, look: 'close' },
  r15: { mood: 'purple', W: 'gemini', B: null, fen: MID_FEN, look: 'close' },
  r18: { mood: 'green', W: 'chatgpt', B: null, fen: END_FEN, look: 'medium' },
  r27: { mood: 'green', W: 'chatgpt', B: null, fen: MID_FEN, look: 'close' },
};

export default {
  id: 'test_ref',
  build(ctx) {
    const v = ctx.shot.variant || 'r18';
    const S = SETUPS[v];
    const st = buildTableStage(ctx, S);
    const { scene, camera: cam, chess } = st;
    let syringe = null, knight = null, extra = [];
    if (v === 'r1' || v === 'r4') { syringe = makeKeys(); holdItem(st.B, syringe, v === 'r4' ? 'R' : 'L', { offset: [0, -0.05, 0.03] }); }
    if (v === 'r27') { knight = chess.pieces.find((p) => p.userData.type === 'n' && p.userData.white); }
    if (v === 'r18') { // captured queens standing on the table beside the board, like the reference
      for (const [t, w, x, z] of [['q', true, 0.25, -0.72], ['q', false, 0.3, 0.74]]) { const p = makePiece(t, w); p.position.set(x, TABLE.top, z); scene.add(p); extra.push(p); }
    }
    return {
      scene, camera: cam, post: st.post,
      update(t) {
        st.update(t);
        const W = st.W, B = st.B;
        if (v === 'r1') {
          W.setPose(over(Poses.sit(t, { seed: 1 }), { headY: 0.1, headX: 0.2, spineX: 0.1, armL: [1.2, 0.1, 0], armR: [1.35, -0.1, 0] }));
          B.setPose(over(Poses.sit(t, { seed: 2 }), { armL: [1.75, 0.1, 0], armR: [1.1, -0.05, 0], spineX: 0.12, headX: 0.2, headY: -0.15 }));
          cam.fov = 50; aimAt(cam, V3(0.1, 2.85, 3.15), V3(0, 0.8, 0.35), { sy: 0.5 });
          hangItem(syringe, Math.PI * 0.1, 0.12 * Math.sin(t * 3));
        } else if (v === 'r4') { // The Man grins, dangling the keys beside his face
          B.setPose(over(Poses.sit(t), { headY: 0.12, headX: -0.05, armR: [2.05, 0.22, 0] }));
          hangItem(syringe, Math.PI / 2 - 0.35, 0.15 + 0.08 * Math.sin(t * 3), [0.12, -0.08, 0]);
          cam.fov = 36; aimAt(cam, frontOf(B, 2.8, { side: 0.2, up: 0.1 }), B.headWorld().add(V3(0, -0.1, 0)), { sy: 0.42, sx: 0.66 });
          focusOn(cam, B.faceWorld());
        } else if (v === 'r8') {
          W.setPose(Poses.sit(t, { arms: 'lap' })); B.setPose(over(Poses.sit(t), { armL: [1.55, 0.25, 0] }));
          cam.fov = 42; aimAt(cam, V3(0.15, 1.85, 0.9), chess.squareWorld('e4', new THREE.Vector3(), 0.04), { sy: 0.55, sx: 0.5, roll: -0.12 });
        } else if (v === 'r12') {
          W.setPose(over(Poses.shrug(t, { p: 1 }), { headZ: 0.08, headX: -0.06, armL: [0.95, 0.85, -0.5], armR: [0.95, 0.85, -0.5] }));
          B?.setPose(Poses.sit(t));
          cam.fov = 38; aimAt(cam, frontOf(W, 2.0, { side: 0.12, up: 0.3 }), W.headWorld().add(V3(0, -0.15, 0)), { sy: 0.42 });
          if (!st.key) { st.key = new THREE.PointLight('#ffe6c0', 2.2, 2.6, 1.6); scene.add(st.key); } st.key.position.copy(frontOf(W, 0.9, { side: 0.4, up: 0.35 }));
        } else if (v === 'r15') {
          W.setPose(over(Poses.leanIn(t, { amount: 1 }), { headY: -0.35, headZ: -0.25, headX: 0.1, armL: [1.5, 0.5, 0], armR: [1.3, 0.3, 0] }));
          B?.setPose(Poses.sit(t));
          cam.fov = 38; aimAt(cam, frontOf(W, 1.55, { side: -0.35, up: 0.05 }), W.headWorld().add(V3(0, -0.15, 0)), { sy: 0.42, sx: 0.58 });
        } else if (v === 'r18') {
          W.setPose(over(Poses.leanIn(t, { amount: 0.15 }), { headX: 0.14, headY: 0.28, spineY: 0.12, armL: [1.0, 0.3, 0], armR: [0.95, 0.32, 0] }));
          cam.fov = 29; aimAt(cam, V3(-2.95, 1.9, 0.18), W.headWorld().add(V3(0, -0.45, 0)), { sy: 0.45, sx: 0.47 }); focusOn(cam, W.headWorld());
        } else if (v === 'r27') {
          W.setPose(over(Poses.holdUp(t, { hand: 'L' }), { headY: 0.25, headX: 0.02 }));
          chess.holdInHand(knight, W, 'L', { mode: 'fist', yaw: Math.PI / 2 });
          cam.fov = 26; aimAt(cam, V3(-1.55, 1.62, 0.02), W.headWorld().add(V3(-0.1, -0.12, 0.22)), { sy: 0.42, sx: 0.48 });
          focusOn(cam, W.faceWorld());
        }
      },
    };
  },
};

// 3D chess set: board (cream/black squares, brass inlay, dark wood frame) + Staunton pieces (lathe geometry,
// modelled knight head, gold collar rings), ivory vs black lacquer with a little gloss.
//
//   const cs = makeChessSet({ fen, whiteAt: '+z', square: 0.12 });  scene.add(cs.group); cs.group.position.copy(TABLE.boardCenter)
//   cs.reset()                              every frame first: all pieces back to the FEN layout (pure)
//   cs.applyMoves(moves, t)                 replay moves [{from,to,t0,t1,style:'arc'|'slide'|'slam'|'hop', capture:'pop'|'fly'|'drop'}]
//   cs.at('e4') -> piece | null             piece currently on a square (after reset/applyMoves)
//   cs.squareWorld('e4', out, y=0)          world point on the board surface at the square centre (+y metres above)
//   cs.movePiece(piece, from, to, p, opts)  low-level: put a piece along a move path at progress p (0..1)
//   cs.holdInHand(piece, ch, side, {mode:'fist'|'pinch', offset})  piece follows a character's hand this frame
//   cs.highlight(sq, colour, strength)      glowing square overlay (strength 0 hides); cs.clearHighlights()
// Local frame: board centre at origin, top surface y = cs.surfaceY; files a..h along +X; ranks 1..8 along -Z when
// whiteAt '+z' (white player sits at +Z). Piece origin = bottom centre; knights face the opponent.
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { clamp, lerp, ease, smoothstep } from './core.js';

// OUR story position (story/script.json chess.fen): White to move, Qxc6+ bxc6 Ba6# (Boden's mate)
export const PUZZLE_FEN = '2kr4/pp1n1ppp/2p5/1B4N1/2Qq1B2/3P4/PP2rPPP/6K1';
// after Qxc6+ bxc6 (from s18 on): white queen gone, black b-pawn now on c6
export const AFTER_SAC_FEN = '2kr4/p2n1ppp/2p5/1B4N1/3q1B2/3P4/PP2rPPP/6K1';
export const START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';

// ------------------------------------------------------------------ materials (shared)
let _M = null;
function mats() {
  if (_M) return _M;
  _M = {
    ivory: new THREE.MeshPhysicalMaterial({ color: '#eee3cb', roughness: 0.32, metalness: 0, clearcoat: 0.6, clearcoatRoughness: 0.18, sheen: 0 }),
    ebony: new THREE.MeshPhysicalMaterial({ color: '#141416', roughness: 0.28, metalness: 0, clearcoat: 0.8, clearcoatRoughness: 0.12 }),
    gold: new THREE.MeshStandardMaterial({ color: '#d9ac52', roughness: 0.28, metalness: 1.0 }),
    ivorySlit: new THREE.MeshStandardMaterial({ color: '#8f8574', roughness: 0.6 }),
    ebonySlit: new THREE.MeshStandardMaterial({ color: '#000000', roughness: 0.6 }),
  };
  return _M;
}

// ------------------------------------------------------------------ geometry
const SEG = 36;
function arc(cx, cy, r, a0, a1, n = 8) { const pts = []; for (let i = 0; i <= n; i++) { const a = lerp(a0, a1, i / n); pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]); } return pts; }
function lathe(pts) { return new THREE.LatheGeometry(pts.map(([r, y]) => new THREE.Vector2(Math.max(0.0005, r), y)), SEG); }
/** common Staunton foot: wide base, bead, cove */
function foot(R, h = 0.02) {
  return [[0, 0], [R, 0], [R, h * 0.45], [R * 0.96, h * 0.6], [R * 0.9, h * 0.62], [R * 0.9, h * 0.75], [R * 0.82, h * 0.9], [R * 0.7, h]];
}
const PIECE = {
  p: { H: 0.125, R: 0.040 }, r: { H: 0.145, R: 0.044 }, n: { H: 0.165, R: 0.044 },
  b: { H: 0.185, R: 0.043 }, q: { H: 0.215, R: 0.047 }, k: { H: 0.235, R: 0.048 },
};
const _geoCache = new Map();
function pieceGeos(type, k = 1) {
  const key = type + k;
  if (_geoCache.has(key)) return _geoCache.get(key);
  const { R } = PIECE[type];
  const body = [], gold = [], slit = [];
  const ring = (y, r, t = 0.0032) => { const g = new THREE.TorusGeometry(r, t, 8, SEG); g.rotateX(Math.PI / 2); g.translate(0, y, 0); gold.push(g); };
  if (type === 'p') {
    body.push(lathe([...foot(R, 0.022), [0.019, 0.034], [0.0135, 0.058], [0.012, 0.068], [0.023, 0.071], [0.023, 0.076], [0.0125, 0.079], ...arc(0, 0.097, 0.0215, -Math.PI / 2 + 0.55, Math.PI / 2, 10)]));
    ring(0.0185, R * 0.88); ring(0.0735, 0.0235);
  } else if (type === 'r') {
    body.push(lathe([...foot(R, 0.024), [0.03, 0.034], [0.024, 0.06], [0.0225, 0.1], [0.026, 0.104], [0.031, 0.112], [0.033, 0.118], [0.033, 0.142], [0.026, 0.142], [0.026, 0.134], [0.0, 0.134]]));
    for (let i = 0; i < 6; i++) { // merlons
      const g = new THREE.BoxGeometry(0.011, 0.012, 0.009); const a = (i / 6) * Math.PI * 2;
      g.translate(0, 0.148, 0.0285); g.rotateY(a); body.push(g);
    }
    ring(0.02, R * 0.88); ring(0.103, 0.026);
  } else if (type === 'b') {
    body.push(lathe([...foot(R, 0.023), [0.028, 0.033], [0.017, 0.06], [0.0125, 0.098], [0.024, 0.104], [0.024, 0.109], [0.013, 0.113], [0.016, 0.118],
      [0.021, 0.128], [0.023, 0.14], [0.02, 0.155], [0.013, 0.168], [0.004, 0.174], [0.006, 0.175], ...arc(0, 0.181, 0.0065, -Math.PI / 2, Math.PI / 2, 6)]));
    const s = new THREE.BoxGeometry(0.05, 0.004, 0.012); s.rotateZ(0.75); s.translate(0.006, 0.148, 0.0); slit.push(s);
    ring(0.0195, R * 0.88); ring(0.1065, 0.0245);
  } else if (type === 'q') {
    body.push(lathe([...foot(R, 0.025), [0.03, 0.036], [0.018, 0.07], [0.0135, 0.12], [0.026, 0.126], [0.026, 0.131], [0.015, 0.136], [0.018, 0.142],
      [0.026, 0.168], [0.03, 0.186], [0.027, 0.19], [0.016, 0.19], [0.016, 0.196], ...arc(0, 0.204, 0.0085, -Math.PI / 2, Math.PI / 2, 6)]));
    for (let i = 0; i < 8; i++) { const g = new THREE.SphereGeometry(0.0055, 10, 8); const a = (i / 8) * Math.PI * 2; g.translate(Math.sin(a) * 0.027, 0.191, Math.cos(a) * 0.027); body.push(g); }
    ring(0.021, R * 0.88); ring(0.1285, 0.0265); ring(0.187, 0.029, 0.0025);
  } else if (type === 'k') {
    body.push(lathe([...foot(R, 0.026), [0.031, 0.037], [0.019, 0.072], [0.0145, 0.128], [0.027, 0.134], [0.027, 0.139], [0.016, 0.144], [0.019, 0.15],
      [0.027, 0.178], [0.03, 0.19], [0.028, 0.196], [0.012, 0.2], [0.009, 0.205], [0.0, 0.205]]));
    const v = new THREE.BoxGeometry(0.0085, 0.032, 0.0085); v.translate(0, 0.219, 0); body.push(v);
    const h = new THREE.BoxGeometry(0.024, 0.0085, 0.0085); h.translate(0, 0.223, 0); body.push(h);
    ring(0.022, R * 0.88); ring(0.1365, 0.0275); ring(0.193, 0.0295, 0.0025);
  } else if (type === 'n') {
    body.push(lathe([...foot(R, 0.024), [0.032, 0.032], [0.028, 0.04], [0.03, 0.046], [0.0, 0.046]]));
    // modelled horse head: side profile (z forward, y up) extruded across X with a bevel, then a mane ridge
    const S = 0.122, y0 = 0.04;
    const P = [[-0.30, 0.00], [-0.33, 0.22], [-0.31, 0.42], [-0.25, 0.6], [-0.17, 0.76], [-0.12, 0.88], [-0.09, 1.0], [-0.03, 0.93], [0.02, 0.9], [0.1, 0.84], [0.2, 0.75],
      [0.31, 0.63], [0.39, 0.55], [0.43, 0.48], [0.42, 0.41], [0.36, 0.38], [0.27, 0.39], [0.2, 0.43], [0.13, 0.4], [0.08, 0.33], [0.1, 0.2], [0.17, 0.07], [0.2, 0.0]];
    const shape = new THREE.Shape(P.map(([z, y]) => new THREE.Vector2(z * S, y * S)));
    const depth = 0.022;
    const hg = new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: true, bevelThickness: 0.006, bevelSize: 0.005, bevelSegments: 3, curveSegments: 8 });
    hg.translate(0, 0, -depth / 2); hg.rotateY(-Math.PI / 2); // profile now in the YZ plane, thickness along X
    hg.translate(0, y0, 0.002); body.push(hg);
    // mane: a row of small blocks along the back of the neck
    for (let i = 0; i < 6; i++) { const u = i / 5; const z = lerp(-0.315, -0.13, u) * S, y = lerp(0.18, 0.82, u) * S + y0; const g = new THREE.BoxGeometry(0.009, 0.012, 0.012); g.rotateX(-0.5); g.translate(0, y, z - 0.004); body.push(g); }
    // eyes / nostril (dark dents read as details)
    for (const sx of [-1, 1]) { const e = new THREE.SphereGeometry(0.0042, 8, 6); e.translate(sx * 0.0165, y0 + 0.76 * S, 0.11 * S); slit.push(e); const nn = new THREE.SphereGeometry(0.003, 6, 5); nn.translate(sx * 0.012, y0 + 0.48 * S, 0.4 * S); slit.push(nn); }
    ring(0.0205, R * 0.88); ring(0.044, 0.031, 0.0035);
  }
  const g = { body: mergeGeometries(body.map((x) => x.index ? x.toNonIndexed() : x)), gold: gold.length ? mergeGeometries(gold.map((x) => x.toNonIndexed())) : null, slit: slit.length ? mergeGeometries(slit.map((x) => x.index ? x.toNonIndexed() : x)) : null };
  g.body.computeVertexNormals();
  if (type !== 'n') { /* lathe normals are fine after merge */ }
  _geoCache.set(key, g);
  return g;
}

/** build one piece: type 'pnbrqk', white bool. Returns THREE.Group with userData {type, white, H} */
export function makePiece(type, white, { scale = 1 } = {}) {
  const M = mats(), G = pieceGeos(type);
  const grp = new THREE.Group();
  const add = (geo, m) => { if (!geo) return; const me = new THREE.Mesh(geo, m); me.castShadow = true; me.receiveShadow = true; grp.add(me); };
  add(G.body, white ? M.ivory : M.ebony); add(G.gold, M.gold); add(G.slit, white ? M.ivorySlit : M.ebonySlit);
  grp.scale.setScalar(scale);
  grp.userData = { type, white, H: PIECE[type].H * scale };
  return grp;
}

// ------------------------------------------------------------------ board
function boardTexture(n = 8, light = '#e9dfc6', dark = '#161617') {
  const c = document.createElement('canvas'); c.width = c.height = 512;
  const g = c.getContext('2d'); const s = 512 / n;
  for (let r = 0; r < n; r++) for (let f = 0; f < n; f++) {
    const isLight = (r + f) % 2 === 0;
    g.fillStyle = isLight ? light : dark; g.fillRect(f * s, r * s, s, s);
    // faint grain
    g.globalAlpha = 0.05; g.fillStyle = isLight ? '#b8a882' : '#3a3a3c';
    for (let i = 0; i < 6; i++) g.fillRect(f * s, r * s + ((i * 37 + f * 13 + r * 7) % s), s, 1.5);
    g.globalAlpha = 1;
  }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t;
}

export function parseFEN(fen) {
  const rows = fen.split(' ')[0].split('/');
  const out = [];
  rows.forEach((row, i) => {
    let f = 0; const rank = 8 - i;
    for (const ch of row) {
      if (/\d/.test(ch)) { f += +ch; continue; }
      out.push({ sq: 'abcdefgh'[f] + rank, type: ch.toLowerCase(), white: ch === ch.toUpperCase() }); f++;
    }
  });
  return out;
}
const fileIdx = (sq) => sq.charCodeAt(0) - 97, rankIdx = (sq) => +sq[1] - 1;

/**
 * makeChessSet({ fen, whiteAt:'+z'|'-z'|'+x'|'-x', square (m), border, frame, pieceScale, light, dark })
 */
export function makeChessSet(opts = {}) {
  const { fen = START_FEN, whiteAt = '+z', square: SQ = 0.135, border = 0.04, pieceScale = 1.15, light = '#e9dfc6', dark = '#161617' } = opts;
  const group = new THREE.Group(); group.name = 'chessSet';
  const inner = new THREE.Group(); group.add(inner);
  inner.rotation.y = { '+z': 0, '-z': Math.PI, '+x': Math.PI / 2, '-x': -Math.PI / 2 }[whiteAt] ?? 0;
  const N = 8 * SQ, T = 0.026; // play area, board thickness
  const surfaceY = T;
  // frame (dark lacquered wood) + brass inlay + squares
  const wood = new THREE.MeshPhysicalMaterial({ color: '#3a2216', roughness: 0.45, clearcoat: 0.5, clearcoatRoughness: 0.25 });
  const frame = new THREE.Mesh(new THREE.BoxGeometry(N + 2 * border, T, N + 2 * border), wood);
  frame.position.y = T / 2 - 0.001; frame.castShadow = true; frame.receiveShadow = true; inner.add(frame);
  const brass = mats().gold;
  const lip = 0.012;
  // gold edge band around the outside of the frame (reads as the yellow board edge in the reference)
  const OB = N + 2 * border;
  for (const [w, d, x, z] of [[OB + 0.004, 0.006, 0, OB / 2], [OB + 0.004, 0.006, 0, -OB / 2], [0.006, OB, OB / 2, 0], [0.006, OB, -OB / 2, 0]]) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(w, T * 0.55, d), mats().gold); m.position.set(x, T * 0.72, z); inner.add(m);
  }
  for (const [w, d, x, z] of [[N + 2 * lip, lip, 0, N / 2 + lip / 2], [N + 2 * lip, lip, 0, -N / 2 - lip / 2], [lip, N, N / 2 + lip / 2, 0], [lip, N, -N / 2 - lip / 2, 0]]) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(w, 0.004, d), brass); m.position.set(x, T + 0.0005, z); m.receiveShadow = true; inner.add(m);
  }
  const top = new THREE.Mesh(new THREE.PlaneGeometry(N, N), new THREE.MeshPhysicalMaterial({ map: boardTexture(8, light, dark), roughness: 0.5, clearcoat: 0.35, clearcoatRoughness: 0.4 }));
  top.rotation.x = -Math.PI / 2; top.position.y = T + 0.0008; top.receiveShadow = true; inner.add(top);
  // square <-> local (inner frame): files along +X, ranks along -Z (rank 1 nearest +Z)
  const sqLocal = (sq, out = new THREE.Vector3()) => out.set((fileIdx(sq) - 3.5) * SQ, surfaceY, (3.5 - rankIdx(sq)) * SQ);

  // pieces: one object per FEN piece (identity kept through moves)
  const pieces = parseFEN(fen).map((p, i) => {
    const obj = makePiece(p.type, p.white, { scale: pieceScale });
    obj.userData.id = `${p.white ? 'w' : 'b'}${p.type}_${p.sq}`; obj.userData.home = p.sq;
    inner.add(obj);
    return obj;
  });
  const byId = Object.fromEntries(pieces.map((p) => [p.userData.id, p]));
  let board = new Map();
  const faceYaw = (obj) => (obj.userData.white ? Math.PI : 0); // knights look toward the other side

  // highlight overlays
  const hiPool = [];
  const hiGeo = new THREE.PlaneGeometry(SQ * 0.98, SQ * 0.98); hiGeo.rotateX(-Math.PI / 2);
  const _v = new THREE.Vector3(), _q = new THREE.Quaternion(), _m = new THREE.Matrix4();

  const api = {
    group, inner, pieces, byId, SQ, surfaceY, size: N + 2 * border,
    reset() {
      board = new Map();
      for (const p of pieces) {
        sqLocal(p.userData.home, p.position); p.rotation.set(0, faceYaw(p), 0); p.scale.setScalar(pieceScale); p.visible = true;
        if (p.parent !== inner) inner.add(p);
        board.set(p.userData.home, p);
      }
      return api;
    },
    at: (sq) => board.get(sq) || null,
    squareLocal: sqLocal,
    squareWorld(sq, out = new THREE.Vector3(), y = 0) { sqLocal(sq, out); out.y += y; inner.updateWorldMatrix(true, false); return out.applyMatrix4(inner.matrixWorld); },
    /** progress p along a move. styles: arc (lift + carry + set down), slide, hop (low quick arc), slam (high, fast drop with a tiny bounce) */
    movePiece(obj, from, to, p, { style = 'arc', height } = {}) {
      const a = sqLocal(from, new THREE.Vector3()), b = sqLocal(to, new THREE.Vector3());
      const dist = a.distanceTo(b);
      let k = ease.inOutCubic(clamp(p)), y = 0;
      if (style === 'slide') { y = 0; }
      else if (style === 'hop') { y = (height ?? 0.05 + dist * 0.25) * Math.sin(Math.PI * k); }
      else if (style === 'slam') {
        const h = height ?? 0.16 + dist * 0.2;
        k = ease.inOutCubic(clamp(p / 0.75));
        y = p < 0.75 ? h * Math.sin(Math.PI * 0.5 * Math.min(1, k * 1.25)) * (p < 0.6 ? 1 : 1 - ease.inQuad((p - 0.6) / 0.15)) : 0.012 * Math.max(0, Math.sin((p - 0.75) / 0.25 * Math.PI * 2)) * (1 - (p - 0.75) / 0.25);
      } else { // arc: lift, carry, put down
        const h = height ?? 0.06 + dist * 0.18;
        y = h * Math.sin(Math.PI * smoothstep(0, 1, p));
      }
      obj.position.lerpVectors(a, b, k); obj.position.y += y;
      if (obj.parent !== inner) inner.add(obj);
      return api;
    },
    /** replay a list of moves up to time t (call after reset). capture style: pop (shrink), fly (tossed off), drop (sinks) */
    applyMoves(moves, t) {
      for (const mv of moves) {
        if (t < mv.t0) break;
        const obj = board.get(mv.from); if (!obj) continue;
        const p = clamp((t - mv.t0) / Math.max(1e-3, mv.t1 - mv.t0));
        const victim = board.get(mv.to);
        if (victim && victim !== obj) {
          const cp = clamp((p - (mv.captureAt ?? 0.7)) / 0.3);
          if (cp > 0) {
            const st = mv.capture || 'pop';
            if (st === 'pop') victim.scale.setScalar(pieceScale * (1 - ease.inOutCubic(cp)) + 1e-4);
            else if (st === 'fly') { victim.position.y += 0.4 * cp - 0.2 * cp * cp; victim.position.x += 0.35 * cp; victim.rotation.z = 2.5 * cp; }
            else victim.position.y -= 0.05 * cp;
            if (cp >= 1) victim.visible = false;
          }
        }
        api.movePiece(obj, mv.from, mv.to, p, mv);
        if (p >= 1) { if (victim && victim !== obj) victim.visible = false; board.delete(mv.from); board.set(mv.to, obj); }
      }
      return api;
    },
    /** this frame, the piece follows a character's hand. mode 'fist' = standing on top of the fist (reference look), 'pinch' = hanging below the hand */
    holdInHand(obj, ch, side = 'R', { mode = 'fist', offset = [0, 0, 0], yaw } = {}) {
      const w = mode === 'fist' ? ch.fistTopWorld(side) : ch.handWorld(side).add(_v.set(0, -0.015 - obj.userData.H * 0.55, 0));
      w.x += offset[0]; w.y += offset[1]; w.z += offset[2];
      inner.updateWorldMatrix(true, false);
      _m.copy(inner.matrixWorld).invert();
      obj.position.copy(w.applyMatrix4(_m));
      const charYaw = ch.root.rotation.y + (yaw ?? 0);
      // world yaw -> inner-local yaw
      inner.getWorldQuaternion(_q);
      const innerYaw = new THREE.Euler().setFromQuaternion(_q, 'YXZ').y;
      obj.rotation.set(0, charYaw - innerYaw + Math.PI / 2 * 0, 0);
      return api;
    },
    highlight(sq, color = '#3fe0d0', strength = 1.5, slot) {
      const i = slot ?? hiPool.findIndex((h) => !h.visible || h.userData.sq === sq);
      let h = hiPool[i];
      if (!h) { h = new THREE.Mesh(hiGeo, new THREE.MeshBasicMaterial({ color: '#fff', transparent: true, opacity: 0.85, depthWrite: false, toneMapped: true })); inner.add(h); hiPool.push(h); }
      h.userData.sq = sq; sqLocal(sq, h.position); h.position.y += 0.0015;
      h.material.color.set(color).multiplyScalar(strength); h.visible = strength > 0.001;
      return api;
    },
    clearHighlights() { for (const h of hiPool) h.visible = false; return api; },
  };
  api.reset();
  return api;
}

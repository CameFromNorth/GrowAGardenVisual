// Elin's attic (flashback set for s09): tiny candle-lit loft under a steep gable roof.
//
//   const at = buildAttic(ctx, { scene });   // adds geometry + lights + fog to scene
//   per frame: at.update(t, camera)          // candle flicker, snow outside, dust in the moon shaft
//
// Layout (metres, Y up): back gable wall at z = -2.5 with a round window (at.window) showing the moon,
// a snowy neighbour roof and falling snow; roof slopes down to knee walls at x = ±2.6; ridge y ≈ 3.45.
// Straw bed along the right (+x) side, broom leaning on the back wall (left), candle in an iron holder
// on an upturned crate (at.candle), stool + crates in the corner, collar beam with carved tally marks,
// cobwebs in the corners. Built through the 7 steps: real shapes (individual floor boards with gaps,
// pegged rafters, framed window with muntins + frosted glass, wax candle with drips), PBR materials
// (materials.js), candle key + cold moon shaft, settled snow outside, dust motes in the shaft.
import * as THREE from 'three';
import { rbox, mesh, canvasTex, normalTexFromHeight, makeRng, hash, TAU, noise1, shade } from './core.js';
import { makeParticles, glowSprite } from './fx.js';
import { makeBroom } from './props.js';
import { mat as M, worldUV } from './materials.js';
import { hazeCone, dustMotes } from './weather.js';

const ROOM = { w: 5.2, d: 8.0, knee: 0.85, ridge: 3.45, back: -2.5, front: 5.5, zc: 1.5 };

// ------------------------------------------------------------------ textures
function tallyDraw(g, w, h, heightMode) {
  const r = makeRng(77);
  if (!heightMode) {
    g.fillStyle = '#5a3c26'; g.fillRect(0, 0, w, h);
    for (let k = 0; k < 40; k++) { g.strokeStyle = `rgba(${r() < 0.5 ? '30,18,10' : '200,160,120'},0.12)`; g.lineWidth = 2; g.beginPath(); const y = r() * h; g.moveTo(0, y); g.lineTo(w, y + (r() - 0.5) * 8); g.stroke(); }
  } else { g.fillStyle = '#fff'; g.fillRect(0, 0, w, h); }
  // carved groups of four + a slash: gouges (dark in height, pale raw wood in albedo)
  let x = 70; const rr = makeRng(5);
  const line = (x0, y0, x1, y1, wdt) => { g.lineWidth = wdt; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke(); };
  for (let gi = 0; gi < 13; gi++) {
    const y0 = 30 + (rr() - 0.5) * 6, y1 = 98 + (rr() - 0.5) * 6;
    for (let s = 0; s < 4; s++) {
      const xx = x + s * 14 + (rr() - 0.5) * 3, dx = (rr() - 0.5) * 4;
      if (heightMode) { g.strokeStyle = '#000'; line(xx, y0, xx + dx, y1, 6); }
      else { g.strokeStyle = 'rgba(25,14,8,0.85)'; line(xx + 1.5, y0, xx + dx + 1.5, y1, 6); g.strokeStyle = '#d9b48a'; line(xx, y0, xx + dx, y1, 3); }
    }
    if (gi < 12) {
      if (heightMode) { g.strokeStyle = '#000'; line(x - 8, y1 - 8, x + 52, y0 + 10, 6); }
      else { g.strokeStyle = 'rgba(25,14,8,0.85)'; line(x - 7, y1 - 7, x + 53, y0 + 11, 6); g.strokeStyle = '#d9b48a'; line(x - 9, y1 - 9, x + 51, y0 + 9, 3); }
    }
    x += 72;
  }
}
const tallyTex = () => canvasTex('attic:tally2', 1024, 128, (g, w, h) => tallyDraw(g, w, h, false));
const tallyNorm = () => normalTexFromHeight('attic:tallyN', 1024, 128, (g, w, h) => tallyDraw(g, w, h, true), 4);

function strawTex() {
  return canvasTex('attic:straw', 256, 256, (g, w, h) => {
    const r = makeRng(5);
    g.fillStyle = '#9c7d3a'; g.fillRect(0, 0, w, h);
    for (let i = 0; i < 900; i++) {
      g.strokeStyle = r() < 0.5 ? '#d9b65a' : r() < 0.5 ? '#7a5a22' : '#e8cf7a'; g.lineWidth = 1 + r() * 1.5;
      const x = r() * w, y = r() * h, a = (r() - 0.5) * 1.2, l = 8 + r() * 22;
      g.beginPath(); g.moveTo(x, y); g.lineTo(x + Math.cos(a) * l, y + Math.sin(a) * l); g.stroke();
    }
  });
}
// woven blanket: checked weave stripes + darned patches (albedo); the cloth micro-normal comes from mat.cloth
function blanketTex() {
  return canvasTex('attic:blanket2', 512, 512, (g, w, h) => {
    const r = makeRng(9);
    g.fillStyle = '#4e5a72'; g.fillRect(0, 0, w, h);
    for (let i = 0; i < 16; i++) { g.fillStyle = i % 4 === 0 ? 'rgba(120,70,60,0.45)' : 'rgba(20,24,40,0.18)'; g.fillRect(0, i * 32 + 4, w, i % 4 === 0 ? 10 : 4); g.fillRect(i * 32 + 4, 0, i % 4 === 0 ? 10 : 4, h); }
    for (let y = 0; y < h; y += 4) for (let x = (y / 4) % 2 * 4; x < w; x += 8) { g.fillStyle = 'rgba(255,255,255,0.035)'; g.fillRect(x, y, 4, 2); }
    for (let i = 0; i < 3; i++) {
      const pw = 90 + r() * 50, ph = 80 + r() * 50, x = 30 + r() * 330, y = 40 + r() * 330;
      g.fillStyle = ['#7a5a3a', '#6a3a3a', '#5a6a4a'][i]; g.fillRect(x, y, pw, ph);
      g.strokeStyle = '#d8c8a0'; g.setLineDash([8, 6]); g.lineWidth = 4; g.strokeRect(x + 7, y + 7, pw - 14, ph - 14); g.setLineDash([]);
    }
    g.strokeStyle = '#c9b48a'; g.lineWidth = 6; g.setLineDash([10, 8]); g.strokeRect(8, 8, w - 16, h - 16); g.setLineDash([]);
  });
}
function skyTex() {
  return canvasTex('attic:sky2', 512, 512, (g, w, h) => {
    const gr = g.createLinearGradient(0, 0, 0, h);
    gr.addColorStop(0, '#0b1838'); gr.addColorStop(0.75, '#1f3566'); gr.addColorStop(1, '#2e4578');
    g.fillStyle = gr; g.fillRect(0, 0, w, h);
    const r = makeRng(3);
    for (let i = 0; i < 160; i++) { g.fillStyle = `rgba(255,255,255,${0.3 + r() * 0.7})`; const s = r() < 0.1 ? 2.4 : 1.2; g.fillRect(r() * w, r() * h * 0.8, s, s); }
  });
}
// frost creeping in from the rim of the window glass (alpha)
function frostTex() {
  return canvasTex('attic:frost', 256, 256, (g, w, h) => {
    g.clearRect(0, 0, w, h);
    const r = makeRng(21), cx = w / 2, cy = h / 2;
    const gr = g.createRadialGradient(cx, cy, w * 0.22, cx, cy, w * 0.5);
    gr.addColorStop(0, 'rgba(230,240,255,0)'); gr.addColorStop(0.7, 'rgba(230,240,255,0.35)'); gr.addColorStop(1, 'rgba(240,246,255,0.85)');
    g.fillStyle = gr; g.fillRect(0, 0, w, h);
    g.strokeStyle = 'rgba(245,250,255,0.55)'; g.lineWidth = 1.2;
    for (let i = 0; i < 70; i++) { // fern-like frost feathers growing inward from the rim
      const a = r() * TAU, rad = w * (0.48 - r() * 0.04); let x = cx + Math.cos(a) * rad, y = cy + Math.sin(a) * rad, ang = a + Math.PI + (r() - 0.5) * 0.8;
      for (let s = 0; s < 6; s++) {
        const l = 6 + r() * 8, nx = x + Math.cos(ang) * l, ny = y + Math.sin(ang) * l;
        g.beginPath(); g.moveTo(x, y); g.lineTo(nx, ny); g.stroke();
        g.beginPath(); g.moveTo(nx, ny); g.lineTo(nx + Math.cos(ang + 0.8) * l * 0.5, ny + Math.sin(ang + 0.8) * l * 0.5); g.stroke();
        g.beginPath(); g.moveTo(nx, ny); g.lineTo(nx + Math.cos(ang - 0.8) * l * 0.5, ny + Math.sin(ang - 0.8) * l * 0.5); g.stroke();
        x = nx; y = ny; ang += (r() - 0.5) * 0.5;
      }
    }
  }, { srgb: false });
}
function webTex() {
  return canvasTex('attic:web', 256, 256, (g, w, h) => {
    g.clearRect(0, 0, w, h); g.strokeStyle = 'rgba(235,235,245,0.55)'; g.lineWidth = 1.2;
    const r = makeRng(4);
    const spokes = 9;
    for (let i = 0; i < spokes; i++) { const a = (i / (spokes - 1)) * Math.PI / 2; g.beginPath(); g.moveTo(0, 0); g.lineTo(Math.cos(a) * w, Math.sin(a) * h); g.stroke(); }
    for (let k = 1; k < 9; k++) {
      g.beginPath();
      for (let i = 0; i < spokes; i++) { const a = (i / (spokes - 1)) * Math.PI / 2, rad = k * 27 + (r() - 0.5) * 6; const x = Math.cos(a) * rad, y = Math.sin(a) * rad; if (i) g.quadraticCurveTo(x * 0.98, y * 0.98, x, y); else g.moveTo(x, y); }
      g.stroke();
    }
  }, { srgb: false });
}

/**
 * buildAttic(ctx, { scene }) -> { group, update(t, camera), window, candle, lights:{candle, moon, hemi, rim, bounce}, setCandle(v) }
 */
export function buildAttic(ctx, opts = {}) {
  const scene = opts.scene;
  const g = new THREE.Group(); g.name = 'attic'; scene.add(g);
  scene.background = new THREE.Color(0x05060c);
  scene.fog = new THREE.FogExp2(0x120c10, 0.018);
  const R = ROOM;
  const run = R.w / 2, rise = R.ridge - R.knee, slopeLen = Math.hypot(run, rise), ang = Math.atan2(rise, run);
  const zFront = R.front, zBack = R.back, depth = zFront - zBack;

  // ---------------- materials
  const wallM = M.planks({ color: '#7a5a3e', repeat: [1, 1], seed: 2 });
  const roofM = M.unique('planks', { color: '#5e4430', repeat: [1, 1], seed: 4, bump: 1.2 }); roofM.side = THREE.DoubleSide;
  const timberM = M.timber({ color: '#5a3e28', seed: 1 });
  const woodM = M.wood({ color: '#7a5636', seed: 3 });
  const darkWood = M.wood({ color: '#4a3020', seed: 6 });
  const ironM = M.iron({ color: '#3a3a40' });
  const snowM = M.snow({});

  // ---------------- floor: individual boards with gaps (slight height/tilt jitter)
  const r = makeRng(hash('attic-floor'));
  const nB = 14, bw = R.w / nB;
  for (let i = 0; i < nB; i++) {
    const segs = 2 + (i % 2); let z0 = zBack;
    for (let s = 0; s < segs; s++) {
      const len = s === segs - 1 ? zFront - z0 : depth / segs + (r() - 0.5) * 1.2;
      const geo = new THREE.BoxGeometry(bw - 0.018, 0.05, len - 0.012); worldUV(geo, 1.0, [i * 0.37, 0, s * 0.53]);
      const b = mesh(geo, M.wood({ color: shade('#6e4e34', 0.85 + r() * 0.3), seed: (i + s) % 4 }));
      b.position.set(-run + bw * (i + 0.5), -0.025 + (r() - 0.5) * 0.006, z0 + len / 2); b.rotation.z = (r() - 0.5) * 0.008;
      g.add(b); z0 += len;
    }
  }
  const sub = mesh(new THREE.PlaneGeometry(R.w, depth), new THREE.MeshStandardMaterial({ color: 0x0a0605 })); sub.rotation.x = -Math.PI / 2; sub.position.set(0, -0.045, R.zc); g.add(sub);

  // ---------------- knee walls + roof slopes (boards) + pegged rafters, purlins, ridge
  for (const s of [-1, 1]) {
    const kwGeo = new THREE.PlaneGeometry(depth, R.knee); worldUV(kwGeo, 1.0);
    const kw = mesh(kwGeo, wallM); kw.position.set(s * run, R.knee / 2, R.zc); kw.rotation.y = -s * Math.PI / 2; g.add(kw);
    const rfGeo = new THREE.PlaneGeometry(slopeLen, depth);
    const uv = rfGeo.attributes.uv; for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) * slopeLen, uv.getY(i) * depth);
    const rf = mesh(rfGeo, roofM);
    rf.rotation.set(-Math.PI / 2, 0, 0); rf.rotateOnWorldAxis(new THREE.Vector3(0, 0, 1), -s * ang);
    rf.position.set(s * run / 2, R.knee + rise / 2, R.zc); g.add(rf);
    for (let i = 0; i < 9; i++) {
      const z = zBack + 0.35 + i * 0.9;
      const raf = mesh(rbox(0.15, slopeLen + 0.15, 0.17, 0.02), timberM);
      raf.position.set(s * run / 2 - s * 0.07, R.knee + rise / 2 - 0.07, z); raf.rotation.z = s * (Math.PI / 2 - ang); g.add(raf);
      // wooden pegs where rafters meet the ridge and the wall plate
      for (const f of [0.08, 0.92]) {
        const peg = mesh(new THREE.CylinderGeometry(0.022, 0.022, 0.22, 8), darkWood);
        peg.rotation.z = Math.PI / 2; peg.position.set(s * run * (1 - f) - s * 0.07, R.knee + rise * f - 0.07, z); g.add(peg);
      }
    }
    // purlin + wall plate
    const pur = mesh(rbox(0.14, 0.14, depth, 0.02), timberM); pur.position.set(s * run * 0.5 - s * 0.16, R.knee + rise * 0.5 - 0.12, R.zc); pur.rotation.z = -s * ang; g.add(pur);
    const plate = mesh(rbox(0.16, 0.12, depth, 0.02), timberM); plate.position.set(s * (run - 0.08), R.knee + 0.06, R.zc); g.add(plate);
  }
  const ridge = mesh(rbox(0.22, 0.22, depth + 0.2, 0.03), timberM); ridge.position.set(0, R.ridge - 0.12, R.zc); g.add(ridge);
  // collar beam with carved tally marks (front face toward +z, normal-mapped gouges)
  const collarY = 2.12, collarHalf = run * (R.ridge - collarY) / rise;
  const tally = new THREE.MeshStandardMaterial({ map: tallyTex(), normalMap: tallyNorm(), normalScale: new THREE.Vector2(1.4, 1.4), roughness: 0.85 });
  const collar = mesh(rbox(collarHalf * 2 + 0.1, 0.24, 0.2, 0.02), [timberM, timberM, timberM, timberM, tally, timberM]); collar.position.set(0, collarY, -0.25); g.add(collar);
  for (const sx of [-1, 1]) { const peg = mesh(new THREE.CylinderGeometry(0.025, 0.025, 0.24, 8), darkWood); peg.rotation.x = Math.PI / 2; peg.position.set(sx * (collarHalf - 0.08), collarY, -0.25); g.add(peg); }

  // ---------------- back gable wall with a round window hole
  const win = { x: 0.32, y: 1.98, r: 0.46 };
  const sh = new THREE.Shape();
  sh.moveTo(-run, 0); sh.lineTo(run, 0); sh.lineTo(run, R.knee); sh.lineTo(0, R.ridge); sh.lineTo(-run, R.knee); sh.closePath();
  const hole = new THREE.Path(); hole.absarc(win.x, win.y, win.r + 0.06, 0, TAU, true); sh.holes.push(hole);
  const backGeo = new THREE.ExtrudeGeometry(sh, { depth: 0.12, bevelEnabled: false, curveSegments: 32 });
  worldUV(backGeo, 1.0);
  const back = mesh(backGeo, wallM); back.position.z = zBack - 0.12; g.add(back);
  // window: deep round frame (ring extrusion), cross muntins + 4 short diagonal glazing bars, sill, frosted glass
  const ring = new THREE.Shape(); ring.absarc(0, 0, win.r + 0.08, 0, TAU, false);
  const inner = new THREE.Path(); inner.absarc(0, 0, win.r - 0.02, 0, TAU, true); ring.holes.push(inner);
  const frameGeo = new THREE.ExtrudeGeometry(ring, { depth: 0.2, bevelEnabled: true, bevelSize: 0.015, bevelThickness: 0.015, bevelSegments: 2, curveSegments: 40 });
  worldUV(frameGeo, 0.5);
  const frame = mesh(frameGeo, darkWood); frame.position.set(win.x, win.y, zBack - 0.1); g.add(frame);
  const mv = mesh(rbox(0.05, win.r * 2, 0.06, 0.01), darkWood); mv.position.set(win.x, win.y, zBack + 0.02); g.add(mv);
  const mh = mesh(rbox(win.r * 2, 0.05, 0.06, 0.01), darkWood); mh.position.set(win.x, win.y, zBack + 0.02); g.add(mh);
  const sill = mesh(rbox(win.r * 2 + 0.3, 0.06, 0.24, 0.02), darkWood); sill.position.set(win.x, win.y - win.r - 0.1, zBack + 0.1); g.add(sill);
  const glass = new THREE.Mesh(new THREE.CircleGeometry(win.r, 40), M.glass({ color: '#cfe0ff', opacity: 0.12 })); glass.position.set(win.x, win.y, zBack); g.add(glass);
  const frost = new THREE.Mesh(new THREE.CircleGeometry(win.r, 40), new THREE.MeshBasicMaterial({ color: 0xbfd2f0, alphaMap: frostTex(), transparent: true, opacity: 0.5, depthWrite: false }));
  frost.position.set(win.x, win.y, zBack + 0.005); g.add(frost);
  // settled snow on the OUTER sill and frame bottom
  const outSill = mesh(rbox(win.r * 2 + 0.3, 0.06, 0.26, 0.02), darkWood); outSill.position.set(win.x, win.y - win.r - 0.1, zBack - 0.3); g.add(outSill);
  const snowSill = mesh(rbox(win.r * 2 + 0.2, 0.09, 0.22, 0.045), snowM); snowSill.position.set(win.x, win.y - win.r - 0.03, zBack - 0.3); g.add(snowSill);
  const snowLip = mesh(rbox(win.r * 1.0, 0.07, 0.1, 0.035), snowM); snowLip.position.set(win.x, win.y - win.r + 0.04, zBack - 0.17); g.add(snowLip);

  // ---------------- outside: sky, moon, a snowy neighbour roof + chimney, falling snow
  const sky = new THREE.Mesh(new THREE.PlaneGeometry(14, 10), new THREE.MeshBasicMaterial({ map: skyTex(), color: new THREE.Color(1.1, 1.1, 1.25), fog: false }));
  sky.position.set(win.x, win.y, zBack - 9); g.add(sky);
  const moon = new THREE.Mesh(new THREE.CircleGeometry(0.42, 32), new THREE.MeshBasicMaterial({ color: new THREE.Color(0.95, 1.0, 1.1), fog: false }));
  moon.position.set(win.x + 0.75, win.y + 1.75, zBack - 8.8); g.add(moon);
  const moonHalo = glowSprite(0x6a88c8, 1.8, 0.25); moonHalo.material.fog = false; moonHalo.position.copy(moon.position).add(new THREE.Vector3(0, 0, 0.05)); g.add(moonHalo);
  const nb = new THREE.Group(); nb.position.set(win.x - 0.6, win.y - 1.75, zBack - 5.2); g.add(nb);
  const roofShape = new THREE.Shape(); roofShape.moveTo(-2.4, 0); roofShape.lineTo(2.4, 0); roofShape.lineTo(0, 1.3); roofShape.closePath();
  const nbRoof = mesh(new THREE.ExtrudeGeometry(roofShape, { depth: 2.4, bevelEnabled: false }), M.roof({ color: '#3a4152' })); nbRoof.position.z = -1.2; nb.add(nbRoof);
  for (const s of [-1, 1]) { const cap = mesh(rbox(2.75, 0.12, 2.5, 0.05), snowM); cap.position.set(s * 1.18, 0.66, 0); cap.rotation.z = -s * Math.atan2(1.3, 2.4); nb.add(cap); }
  const chim = mesh(rbox(0.4, 0.9, 0.4, 0.02), M.stone({ color: '#6a6470' })); chim.position.set(0.9, 1.2, -0.3); nb.add(chim);
  const chimSnow = mesh(rbox(0.46, 0.08, 0.46, 0.03), snowM); chimSnow.position.set(0.9, 1.68, -0.3); nb.add(chimSnow);
  const winGlow = mesh(rbox(0.3, 0.3, 0.02, 0.01), M.glassWarm({ intensity: 1.2 })); winGlow.position.set(-1.0, -0.6, 1.25); nb.add(winGlow);
  const nbWall = mesh(rbox(4.6, 1.2, 2.3, 0.02), M.plaster({ color: '#8a8090' })); nbWall.position.set(0, -0.6, 0); nb.add(nbWall);
  const snowOut = makeParticles({ kind: 'snow', count: 220, seed: 41, center: [win.x, win.y - 1.6, zBack - 2.4], box: [4.4, 4.2, 4.0], colors: [0xeaf2ff, 0xc8dcff], size: 0.04, speed: 0.32, amp: 0.6, intensity: 1.4 });
  g.add(snowOut.points);

  // ---------------- straw bed with a woven, draped blanket
  const bed = new THREE.Group(); bed.position.set(1.65, 0, -1.0); bed.rotation.y = 0.04; g.add(bed);
  const bf = mesh(rbox(1.0, 0.2, 2.0, 0.03), woodM); bf.position.y = 0.1; bed.add(bf);
  for (const [x, z] of [[-0.46, -0.96], [0.46, -0.96], [-0.46, 0.96], [0.46, 0.96]]) { const leg = mesh(rbox(0.09, 0.22, 0.09, 0.015), darkWood); leg.position.set(x, 0.11, z); bed.add(leg); }
  const straw = mesh(rbox(0.94, 0.2, 1.94, 0.08), new THREE.MeshStandardMaterial({ map: strawTex(), roughness: 1 })); straw.position.y = 0.28; bed.add(straw);
  for (let i = 0; i < 9; i++) { const rr = makeRng(100 + i); const tuft = mesh(rbox(0.12, 0.04, 0.3, 0.02), new THREE.MeshStandardMaterial({ color: '#d2ad55', roughness: 1 })); tuft.position.set((rr() - 0.5) * 1.05, 0.37, (rr() - 0.5) * 2.0); tuft.rotation.set(0, rr() * 3, (rr() - 0.5) * 0.4); bed.add(tuft); }
  const blGeo = new THREE.PlaneGeometry(1.2, 1.35, 24, 24); // draped: folds + falls over the sides
  { const p = blGeo.attributes.position; for (let i = 0; i < p.count; i++) { const x = p.getX(i), y = p.getY(i); const over = Math.max(0, Math.abs(x) - 0.47); p.setZ(i, 0.03 * Math.sin(y * 9 + x * 3) + 0.02 * Math.sin(x * 14) - over * 1.6); } blGeo.computeVertexNormals(); }
  const blM = M.unique('cloth', { color: '#ffffff', rough: 0.95 }); blM.map = blanketTex(); blM.side = THREE.DoubleSide;
  const blanket = mesh(blGeo, blM); blanket.rotation.x = -Math.PI / 2; blanket.position.set(0, 0.395, 0.28); bed.add(blanket);
  const fold = mesh(new THREE.CylinderGeometry(0.06, 0.06, 1.0, 12), blM); fold.rotation.z = Math.PI / 2; fold.position.set(0, 0.43, -0.4); bed.add(fold);
  const pillow = mesh(rbox(0.6, 0.13, 0.34, 0.06), M.cloth({ color: '#cfc2a4' })); pillow.position.set(0, 0.44, -0.75); bed.add(pillow);

  // ---------------- broom, shelf, stool, crates, cobwebs
  const broom = makeBroom(); broom.position.set(-1.25, 1.12, zBack + 0.22); broom.rotation.set(-0.12, 0.3, -0.16); g.add(broom);
  const shelf = mesh(rbox(0.25, 0.04, 0.9, 0.01), woodM); shelf.position.set(-run + 0.14, 0.72, -1.2); g.add(shelf);
  const cup = mesh(new THREE.CylinderGeometry(0.05, 0.04, 0.1, 12), M.cloth({ color: '#8a7a6a' })); cup.position.set(-run + 0.15, 0.8, -1.0); g.add(cup);
  // crate with slats (candle stand)
  const crate = new THREE.Group(); crate.position.set(-0.28, 0, 1.25); crate.rotation.y = 0.3; g.add(crate);
  for (let i = 0; i < 4; i++) for (const s of [-1, 1]) {
    const sl = mesh(rbox(0.42, 0.075, 0.02, 0.006), woodM); sl.position.set(0, 0.05 + i * 0.09, s * 0.2); crate.add(sl);
    const sl2 = mesh(rbox(0.02, 0.075, 0.38, 0.006), woodM); sl2.position.set(s * 0.2, 0.05 + i * 0.09, 0); crate.add(sl2);
  }
  const ctop = mesh(rbox(0.44, 0.025, 0.44, 0.006), woodM); ctop.position.y = 0.36; crate.add(ctop);
  const crate2 = mesh(rbox(0.55, 0.45, 0.5, 0.02), woodM); crate2.position.set(-1.9, 0.225, -1.9); crate2.rotation.y = -0.2; g.add(crate2);
  const stool = new THREE.Group(); stool.position.set(-1.6, 0, -0.6); g.add(stool);
  const seat = mesh(new THREE.CylinderGeometry(0.2, 0.2, 0.05, 16), woodM); seat.position.y = 0.42; stool.add(seat);
  for (let i = 0; i < 3; i++) { const a = i * TAU / 3; const leg = mesh(new THREE.CylinderGeometry(0.022, 0.026, 0.45, 6), darkWood); leg.position.set(Math.cos(a) * 0.13, 0.2, Math.sin(a) * 0.13); leg.rotation.set(Math.sin(a) * 0.15, 0, -Math.cos(a) * 0.15); stool.add(leg); }
  const webM = new THREE.MeshBasicMaterial({ color: 0xd8dce8, alphaMap: webTex(), transparent: true, opacity: 0.5, depthWrite: false, side: THREE.DoubleSide });
  const web1 = new THREE.Mesh(new THREE.PlaneGeometry(0.7, 0.7), webM); web1.position.set(-run + 0.6, R.knee + 0.45, zBack + 0.02); web1.rotation.z = Math.PI / 2 + 0.1; g.add(web1);
  const web2 = new THREE.Mesh(new THREE.PlaneGeometry(0.55, 0.55), webM); web2.position.set(0.35, R.ridge - 0.5, zBack + 0.02); web2.rotation.z = Math.PI + 0.2; g.add(web2);

  // ---------------- candle: iron holder with ring handle, wax body, drips, puddle, flame
  const candle = new THREE.Group(); candle.position.set(-0.28, 0.375, 1.25); g.add(candle);
  const dish = mesh(new THREE.CylinderGeometry(0.1, 0.085, 0.025, 20), ironM); dish.position.y = 0.012; candle.add(dish);
  const handle = mesh(new THREE.TorusGeometry(0.035, 0.008, 6, 14), ironM); handle.position.set(0.11, 0.025, 0); handle.rotation.x = Math.PI / 2; candle.add(handle);
  const cup2 = mesh(new THREE.CylinderGeometry(0.045, 0.045, 0.03, 14), ironM); cup2.position.y = 0.035; candle.add(cup2);
  const waxM = new THREE.MeshStandardMaterial({ color: 0xefe3c8, roughness: 0.55, emissive: 0x7a4a18, emissiveIntensity: 0.45 });
  const wax = mesh(new THREE.CylinderGeometry(0.033, 0.036, 0.15, 16), waxM); wax.position.y = 0.11; candle.add(wax);
  const rim = mesh(new THREE.TorusGeometry(0.03, 0.007, 6, 14), waxM); rim.rotation.x = Math.PI / 2; rim.position.y = 0.185; candle.add(rim);
  for (let i = 0; i < 5; i++) { const a = i * 1.37, len = 0.04 + (i % 3) * 0.03; const d = mesh(new THREE.CapsuleGeometry(0.008, len, 3, 6), waxM); d.position.set(Math.cos(a) * 0.035, 0.18 - len / 2 - 0.01, Math.sin(a) * 0.035); candle.add(d); }
  const puddle = mesh(new THREE.CylinderGeometry(0.06, 0.065, 0.008, 16), waxM); puddle.position.set(0.015, 0.027, 0.01); candle.add(puddle);
  const wick = mesh(new THREE.CylinderGeometry(0.003, 0.003, 0.025, 4), new THREE.MeshBasicMaterial({ color: 0x1a1008 })); wick.position.y = 0.198; candle.add(wick);
  const flameM = new THREE.MeshBasicMaterial({ color: new THREE.Color(3.0, 1.9, 0.8) });
  const flame = new THREE.Mesh(new THREE.SphereGeometry(0.017, 10, 10), flameM); flame.scale.set(1, 2.3, 1); flame.position.y = 0.232; candle.add(flame);
  const core = new THREE.Mesh(new THREE.SphereGeometry(0.008, 8, 8), new THREE.MeshBasicMaterial({ color: new THREE.Color(1.2, 1.6, 2.6) })); core.position.y = 0.214; candle.add(core);
  const fhalo = glowSprite(0xffa850, 0.6, 0.6); fhalo.position.y = 0.235; candle.add(fhalo);

  // ---------------- lights: candle key (soft falloff, shadows), cold moon shaft, faint fill/bounce
  const hemi = new THREE.HemisphereLight(0x4a5a90, 0x3a2414, 0.42); g.add(hemi);
  const cl = new THREE.PointLight(0xffa04a, 5.5, 7, 1.4); cl.position.set(-0.28, 0.66, 1.25); cl.castShadow = true;
  cl.shadow.mapSize.set(512, 512); cl.shadow.bias = -0.004; cl.shadow.radius = 5; g.add(cl);
  const moonL = new THREE.SpotLight(0x9ab8ff, 34, 12, 0.3, 0.55, 1.4);
  moonL.position.set(win.x - 0.6, win.y + 1.1, zBack - 2.4); moonL.target.position.set(win.x + 0.55, 0, 0.6);
  moonL.castShadow = true; moonL.shadow.mapSize.set(512, 512); moonL.shadow.bias = -0.002;
  g.add(moonL, moonL.target);
  const rimL = new THREE.PointLight(0xa8bcff, 7, 5, 1.6); rimL.position.set(win.x + 0.1, win.y + 0.3, -1.5); g.add(rimL);
  const bounce = new THREE.PointLight(0xffb070, 2.2, 4, 1.6); bounce.position.set(0.2, 2.2, 0.9); g.add(bounce);
  // the moon shaft made visible: a cold haze cone from the window toward the floor + dust motes inside it
  const shaftDir = new THREE.Vector3(win.x + 0.55, 0, 0.6).sub(new THREE.Vector3(win.x, win.y, zBack)).normalize();
  const shaft = hazeCone(ctx, { color: 0x8fa8ff, length: 3.0, radius: 0.75, topRadius: 0.42, opacity: 0.28, halo: 0.01, dir: shaftDir.toArray() });
  shaft.object.position.set(win.x, win.y, zBack + 0.05); g.add(shaft.object);
  const motes = dustMotes(ctx, { center: [win.x + 0.25, 1.2, -1.3], box: [1.2, 1.9, 1.8], count: 140, colors: [0xc8d8ff, 0xffffff], size: 0.016, intensity: 1.6, opacity: 0.85 });
  g.add(motes.object);
  const warmDust = makeParticles({ kind: 'dust', count: 60, seed: 23, center: [-0.3, 0.9, 0.6], box: [1.4, 1.2, 1.2], colors: [0xffd9a0, 0xfff0d0], size: 0.014, amp: 0.3, intensity: 1.6, opacity: 0.75 });
  g.add(warmDust.points);

  g.traverse((o) => { if (o.isMesh && o.material && !o.material.transparent && !o.material.isMeshBasicMaterial) { o.castShadow = true; o.receiveShadow = true; } });
  sky.castShadow = false; moon.castShadow = false; nb.traverse((o) => { o.castShadow = false; });

  let candleK = 1;
  const api = {
    group: g, room: R,
    window: new THREE.Vector3(win.x, win.y, zBack),
    candle: candle.position.clone().add(new THREE.Vector3(0, 0.232, 0)),
    lights: { candle: cl, moon: moonL, hemi, rim: rimL, bounce },
    setCandle(v) { candleK = v; },
    update(t) {
      const f = 0.86 + 0.08 * Math.sin(t * 11.3) + 0.06 * noise1(t * 7, 5);
      cl.intensity = 5.5 * candleK * f;
      flame.scale.set(1, 2.3 * (0.9 + 0.15 * f), 1);
      flame.position.x = noise1(t * 3, 9) * 0.004;
      fhalo.material.opacity = 0.6 * f * candleK;
      snowOut.update(t); motes.update(t); warmDust.update(t); shaft.update(t);
    },
  };
  api.update(0);
  return api;
}

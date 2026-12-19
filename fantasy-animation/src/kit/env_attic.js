// Elin's attic (flashback set for s09): tiny candle-lit loft under a steep gable roof.
//
//   const at = buildAttic(ctx, { scene });   // adds geometry + lights + fog to scene
//   per frame: at.update(t)                  // candle flicker, snow, dust motes
//
// Layout (metres, Y up, room centred on the origin): back gable wall at z = -2.5 with a round window
// (centre at.window) showing the moon and falling snow; roof slopes down to knee walls at x = ±2.6;
// ridge at y ≈ 3.4. Straw bed along the right (+x) side, broom leaning on the back wall (left),
// candle on an upturned crate (at.candle), collar beam across the room with scratched tally marks.
import * as THREE from 'three';
import { rbox, mat, mesh, canvasTex, makeRng, hash, TAU, noise1, shade } from './core.js';
import { makeParticles, glowSprite } from './fx.js';
import { makeBroom } from './props.js';

const ROOM = { w: 5.2, d: 8.0, knee: 0.85, ridge: 3.45, back: -2.5, front: 5.5, zc: 1.5 };

function plankTex(key, base, rows, seed, { horizontal = true, w = 512, h = 512 } = {}) {
  return canvasTex(key, w, h, (g) => {
    const r = makeRng(seed);
    g.fillStyle = shade(base, 0.6); g.fillRect(0, 0, w, h);
    const n = rows, sz = (horizontal ? h : w) / n;
    for (let i = 0; i < n; i++) {
      const v = 0.78 + r() * 0.35;
      g.fillStyle = shade(base, v);
      if (horizontal) g.fillRect(0, i * sz + 2, w, sz - 4); else g.fillRect(i * sz + 2, 0, sz - 4, h);
      // grain
      for (let k = 0; k < 26; k++) {
        g.strokeStyle = `rgba(${r() < 0.5 ? '30,18,10' : '255,230,190'},${0.06 + r() * 0.08})`; g.lineWidth = 1 + r() * 1.5;
        g.beginPath();
        if (horizontal) { const y = i * sz + 4 + r() * (sz - 8); g.moveTo(0, y); g.bezierCurveTo(w * 0.3, y + (r() - 0.5) * 6, w * 0.6, y + (r() - 0.5) * 6, w, y + (r() - 0.5) * 4); }
        else { const x = i * sz + 4 + r() * (sz - 8); g.moveTo(x, 0); g.bezierCurveTo(x + (r() - 0.5) * 6, h * 0.3, x + (r() - 0.5) * 6, h * 0.6, x, h); }
        g.stroke();
      }
      // knots + nail heads
      if (r() < 0.6) { g.fillStyle = 'rgba(40,22,12,0.5)'; g.beginPath(); const cx = horizontal ? r() * w : i * sz + sz / 2, cy = horizontal ? i * sz + sz / 2 : r() * h; g.ellipse(cx, cy, 7, 4, horizontal ? 0 : Math.PI / 2, 0, TAU); g.fill(); }
      g.fillStyle = 'rgba(20,20,24,0.8)';
      for (let k = 0; k < 3; k++) { const a = (k + 0.5) / 3; const cx = horizontal ? a * w : i * sz + sz / 2, cy = horizontal ? i * sz + sz / 2 : a * h; g.fillRect(cx - 2, cy - 2, 4, 4); }
    }
  }, { repeat: [1, 1] });
}

function tallyTex() {
  return canvasTex('attic:tally', 1024, 128, (g, w, h) => {
    const r = makeRng(77);
    g.fillStyle = '#5a3c26'; g.fillRect(0, 0, w, h);
    for (let k = 0; k < 40; k++) { g.strokeStyle = `rgba(${r() < 0.5 ? '30,18,10' : '200,160,120'},0.12)`; g.lineWidth = 2; g.beginPath(); const y = r() * h; g.moveTo(0, y); g.lineTo(w, y + (r() - 0.5) * 8); g.stroke(); }
    // scratched tally marks: groups of four strokes + a diagonal, light gouges with dark edges
    let x = 70;
    for (let gi = 0; gi < 13; gi++) {
      const y0 = 30 + (r() - 0.5) * 6, y1 = 98 + (r() - 0.5) * 6;
      for (let s = 0; s < 4; s++) {
        const xx = x + s * 14 + (r() - 0.5) * 3;
        g.strokeStyle = 'rgba(25,14,8,0.9)'; g.lineWidth = 6; g.beginPath(); g.moveTo(xx + 1, y0); g.lineTo(xx + (r() - 0.5) * 4 + 1, y1); g.stroke();
        g.strokeStyle = '#d9b48a'; g.lineWidth = 3; g.beginPath(); g.moveTo(xx, y0); g.lineTo(xx + (r() - 0.5) * 4, y1); g.stroke();
      }
      if (gi < 12) {
        g.strokeStyle = 'rgba(25,14,8,0.9)'; g.lineWidth = 6; g.beginPath(); g.moveTo(x - 8, y1 - 8); g.lineTo(x + 52, y0 + 10); g.stroke();
        g.strokeStyle = '#d9b48a'; g.lineWidth = 3; g.beginPath(); g.moveTo(x - 9, y1 - 9); g.lineTo(x + 51, y0 + 9); g.stroke();
      }
      x += 72;
    }
  });
}

function strawTex() {
  return canvasTex('attic:straw', 256, 256, (g, w, h) => {
    const r = makeRng(5);
    g.fillStyle = '#9c7d3a'; g.fillRect(0, 0, w, h);
    for (let i = 0; i < 900; i++) {
      g.strokeStyle = r() < 0.5 ? '#d9b65a' : r() < 0.5 ? '#7a5a22' : '#e8cf7a'; g.lineWidth = 1 + r() * 1.5;
      const x = r() * w, y = r() * h, a = (r() - 0.5) * 1.2, l = 8 + r() * 22;
      g.beginPath(); g.moveTo(x, y); g.lineTo(x + Math.cos(a) * l, y + Math.sin(a) * l); g.stroke();
    }
  }, { repeat: [1, 1] });
}

function blanketTex() {
  return canvasTex('attic:blanket', 256, 256, (g, w, h) => {
    const r = makeRng(9);
    g.fillStyle = '#56627a'; g.fillRect(0, 0, w, h);
    g.strokeStyle = 'rgba(30,34,50,0.35)'; g.lineWidth = 6;
    for (let i = 0; i < 8; i++) { g.beginPath(); g.moveTo(0, i * 34 + 10); g.lineTo(w, i * 34 + 10); g.stroke(); }
    for (let i = 0; i < 2; i++) { // patches
      const pw = 60 + r() * 30, ph = 50 + r() * 30, x = 20 + r() * 150, y = 30 + r() * 150;
      g.fillStyle = i ? '#7a5a3a' : '#6a3a3a'; g.fillRect(x, y, pw, ph);
      g.strokeStyle = '#d8c8a0'; g.setLineDash([6, 5]); g.lineWidth = 3; g.strokeRect(x + 5, y + 5, pw - 10, ph - 10); g.setLineDash([]);
    }
    g.strokeStyle = '#c9b48a'; g.lineWidth = 4; g.setLineDash([8, 6]); g.strokeRect(6, 6, w - 12, h - 12); g.setLineDash([]);
  });
}

function skyTex() {
  return canvasTex('attic:sky', 512, 512, (g, w, h) => {
    const gr = g.createLinearGradient(0, 0, 0, h);
    gr.addColorStop(0, '#0c1a3c'); gr.addColorStop(0.7, '#1f3566'); gr.addColorStop(1, '#3a4f80');
    g.fillStyle = gr; g.fillRect(0, 0, w, h);
    const r = makeRng(3);
    for (let i = 0; i < 160; i++) { g.fillStyle = `rgba(255,255,255,${0.3 + r() * 0.7})`; const s = r() < 0.1 ? 2.4 : 1.2; g.fillRect(r() * w, r() * h * 0.8, s, s); }
    // distant snowy roofs silhouette at the bottom
    g.fillStyle = '#16203a';
    let x = 0; while (x < w) { const rw = 50 + r() * 70, rh = 40 + r() * 50; g.beginPath(); g.moveTo(x, h); g.lineTo(x, h - rh); g.lineTo(x + rw / 2, h - rh - 30); g.lineTo(x + rw, h - rh); g.lineTo(x + rw, h); g.fill(); g.fillStyle = '#c9d6f0'; g.fillRect(x + rw / 2 - 6, h - rh - 30, 12, 4); g.fillStyle = '#16203a'; if (r() < 0.6) { g.fillStyle = '#ffcf7a'; g.fillRect(x + rw * 0.3, h - rh * 0.6, 8, 10); g.fillStyle = '#16203a'; } x += rw + 4; }
  });
}

/**
 * buildAttic(ctx, { scene }) -> { group, update(t), window, candle, lights:{candle, moon, hemi, fill}, bed, broomPos,
 *   setCandle(v) }
 */
export function buildAttic(ctx, opts = {}) {
  const scene = opts.scene;
  const g = new THREE.Group(); g.name = 'attic'; scene.add(g);
  scene.background = new THREE.Color(0x05060c);
  scene.fog = new THREE.FogExp2(0x120c10, 0.018);
  const R = ROOM;
  const wood = mat('#ffffff', { map: plankTex('attic:floor', '#6b4a2e', 9, 3), roughness: 0.85 });
  const roofWood = mat('#ffffff', { map: plankTex('attic:roof', '#4e3524', 12, 4, { horizontal: false }), roughness: 0.9 });
  const wallWood = mat('#ffffff', { map: plankTex('attic:wall', '#5a3d28', 10, 6, { horizontal: false }), roughness: 0.9, side: THREE.DoubleSide });
  const beamM = mat('#ffffff', { map: plankTex('attic:beam', '#5c3e26', 2, 8), roughness: 0.85 });

  // floor
  const floor = mesh(new THREE.PlaneGeometry(R.w, R.d), wood); floor.rotation.x = -Math.PI / 2; floor.position.z = R.zc; g.add(floor);
  // knee walls
  for (const s of [-1, 1]) { const kw = mesh(new THREE.PlaneGeometry(R.d, R.knee), wallWood); kw.position.set(s * R.w / 2, R.knee / 2, R.zc); kw.rotation.y = -s * Math.PI / 2; g.add(kw); }
  // roof slopes
  const run = R.w / 2, rise = R.ridge - R.knee, slopeLen = Math.hypot(run, rise), ang = Math.atan2(rise, run);
  for (const s of [-1, 1]) {
    const rf = mesh(new THREE.PlaneGeometry(slopeLen, R.d), roofWood);
    rf.position.set(s * run / 2, R.knee + rise / 2, R.zc);
    rf.rotation.set(-Math.PI / 2, 0, 0); rf.rotateOnWorldAxis(new THREE.Vector3(0, 0, 1), -s * ang);
    roofWood.side = THREE.DoubleSide;
    g.add(rf);
    // rafters
    for (let i = 0; i < 9; i++) {
      const z = R.back + 0.35 + i * 0.9;
      const raf = mesh(rbox(0.16, slopeLen + 0.2, 0.18, 0.03), beamM);
      raf.position.set(s * run / 2 - s * 0.06, R.knee + rise / 2 - 0.08, z); raf.rotation.z = s * (Math.PI / 2 - ang);
      g.add(raf);
    }
  }
  // ridge beam
  const ridge = mesh(rbox(0.22, 0.22, R.d + 0.2, 0.03), beamM); ridge.position.set(0, R.ridge - 0.12, R.zc); g.add(ridge);
  // collar beam with tally marks (front face toward +z)
  const collarY = 2.12, collarHalf = run * (R.ridge - collarY) / rise;
  const tally = new THREE.MeshStandardMaterial({ map: tallyTex(), roughness: 0.85 });
  const collar = mesh(rbox(collarHalf * 2 + 0.1, 0.24, 0.2, 0.02), [beamM, beamM, beamM, beamM, tally, beamM]); collar.position.set(0, collarY, -0.25); g.add(collar);
  // back gable wall with round window hole
  const win = { x: 0.32, y: 1.98, r: 0.46 };
  const sh = new THREE.Shape();
  sh.moveTo(-R.w / 2, 0); sh.lineTo(R.w / 2, 0); sh.lineTo(R.w / 2, R.knee); sh.lineTo(0, R.ridge); sh.lineTo(-R.w / 2, R.knee); sh.closePath();
  const hole = new THREE.Path(); hole.absarc(win.x, win.y, win.r, 0, TAU, true); sh.holes.push(hole);
  const backGeo = new THREE.ShapeGeometry(sh, 24);
  // planar UVs in metres
  const uv = backGeo.attributes.uv, pos = backGeo.attributes.position;
  for (let i = 0; i < uv.count; i++) uv.setXY(i, pos.getX(i) / R.w + 0.5, pos.getY(i) / R.ridge);
  const back = mesh(backGeo, wallWood); back.position.z = R.back; g.add(back);
  // front gable (behind camera, closes the light)
  const front = mesh(new THREE.ShapeGeometry((() => { const s2 = new THREE.Shape(); s2.moveTo(-R.w / 2, 0); s2.lineTo(R.w / 2, 0); s2.lineTo(R.w / 2, R.knee); s2.lineTo(0, R.ridge); s2.lineTo(-R.w / 2, R.knee); s2.closePath(); return s2; })()), wallWood);
  front.position.z = R.front; front.rotation.y = Math.PI; g.add(front);
  // window frame: ring + cross mullions + sill
  const frameM = mat('#3a2616', { roughness: 0.8 });
  const ring = mesh(new THREE.TorusGeometry(win.r, 0.055, 8, 36), frameM); ring.position.set(win.x, win.y, R.back + 0.02); g.add(ring);
  const mv = mesh(rbox(0.05, win.r * 2, 0.05, 0.01), frameM); mv.position.set(win.x, win.y, R.back + 0.01); g.add(mv);
  const mh = mesh(rbox(win.r * 2, 0.05, 0.05, 0.01), frameM); mh.position.set(win.x, win.y, R.back + 0.01); g.add(mh);
  const sill = mesh(rbox(win.r * 2 + 0.2, 0.06, 0.18, 0.02), frameM); sill.position.set(win.x, win.y - win.r - 0.05, R.back + 0.08); g.add(sill);
  // snow heaped on the outside sill
  const snowSill = mesh(rbox(win.r * 1.4, 0.06, 0.12, 0.03), mat('#e6eeff', { roughness: 0.6, emissive: '#3a4a70', emissiveIntensity: 0.5 })); snowSill.position.set(win.x, win.y - win.r + 0.02, R.back - 0.08); g.add(snowSill);
  // outside: night sky plane + moon + snow
  const sky = new THREE.Mesh(new THREE.PlaneGeometry(9, 9), new THREE.MeshBasicMaterial({ map: skyTex(), color: new THREE.Color(1.1, 1.1, 1.25), fog: false }));
  sky.position.set(win.x, win.y - 0.5, R.back - 4.5); g.add(sky);
  const moon = new THREE.Mesh(new THREE.CircleGeometry(0.42, 32), new THREE.MeshBasicMaterial({ color: new THREE.Color(0.95, 1.0, 1.1), fog: false }));
  moon.position.set(win.x + 0.12, win.y + 0.78, R.back - 4.3); g.add(moon);
  const moonHalo = glowSprite(0x6a88c8, 1.1, 0.25); moonHalo.material.fog = false; moonHalo.position.copy(moon.position).add(new THREE.Vector3(0, 0, 0.05)); g.add(moonHalo);
  const snowOut = makeParticles({ kind: 'snow', count: 160, seed: 41, center: [win.x, win.y - 1.4, R.back - 1.4], box: [3.2, 3.4, 2.4], colors: [0xeaf2ff, 0xc8dcff], size: 0.045, speed: 0.32, amp: 0.6, intensity: 1.6 });
  g.add(snowOut.points);

  // straw bed (+x side)
  const bedFrame = mat('#4a301e', { roughness: 0.85 });
  const bed = new THREE.Group(); bed.position.set(1.65, 0, -1.0); bed.rotation.y = 0.04; g.add(bed);
  const bf = mesh(rbox(1.0, 0.2, 2.0, 0.03), bedFrame); bf.position.y = 0.1; bed.add(bf);
  const straw = mesh(rbox(0.94, 0.2, 1.94, 0.08), mat('#ffffff', { map: strawTex(), roughness: 1 })); straw.position.y = 0.28; bed.add(straw);
  for (let i = 0; i < 7; i++) { const tuft = mesh(rbox(0.12, 0.05, 0.3, 0.02), mat('#d2ad55', { roughness: 1 })); const rr = makeRng(100 + i); tuft.position.set((rr() - 0.5) * 1.0, 0.36, (rr() - 0.5) * 2.0); tuft.rotation.set(0, rr() * 3, (rr() - 0.5) * 0.4); bed.add(tuft); }
  const blanket = mesh(rbox(0.98, 0.04, 1.2, 0.02), mat('#ffffff', { map: blanketTex(), roughness: 0.95 })); blanket.position.set(0.0, 0.4, 0.3); blanket.rotation.set(0.02, 0.06, -0.03); bed.add(blanket);
  const fold = mesh(rbox(0.98, 0.07, 0.2, 0.03), mat('#ffffff', { map: blanketTex(), roughness: 0.95 })); fold.position.set(0, 0.42, -0.32); bed.add(fold);
  const pillow = mesh(rbox(0.6, 0.12, 0.34, 0.06), mat('#cfc2a4', { roughness: 0.95 })); pillow.position.set(0, 0.43, -0.75); bed.add(pillow);

  // broom leaning on the back wall (left of the window)
  const broom = makeBroom(); broom.position.set(-1.25, 1.12, R.back + 0.22); broom.rotation.set(-0.12, 0.3, -0.16); g.add(broom);
  // small shelf with a cup and a folded cloth on the left knee wall
  const shelf = mesh(rbox(0.25, 0.04, 0.9, 0.01), bedFrame); shelf.position.set(-R.w / 2 + 0.14, 0.72, -1.2); g.add(shelf);
  const cup = mesh(new THREE.CylinderGeometry(0.05, 0.04, 0.1, 10), mat('#8a7a6a')); cup.position.set(-R.w / 2 + 0.15, 0.8, -1.0); g.add(cup);
  // upturned crate + candle (key light), a second crate stack in the corner
  const crateM = mat('#ffffff', { map: plankTex('attic:crate', '#7a5a38', 4, 12), roughness: 0.9 });
  const crate = mesh(rbox(0.42, 0.36, 0.42, 0.02), crateM); crate.position.set(-0.55, 0.18, 0.45); crate.rotation.y = 0.3; g.add(crate);
  const crate2 = mesh(rbox(0.55, 0.45, 0.5, 0.02), crateM); crate2.position.set(-1.9, 0.225, -1.9); crate2.rotation.y = -0.2; g.add(crate2);
  const candle = new THREE.Group(); candle.position.set(-0.55, 0.36, 0.45); g.add(candle);
  const dish = mesh(new THREE.CylinderGeometry(0.09, 0.08, 0.02, 14), mat('#8a7a5a', { metalness: 0.5, roughness: 0.4 })); dish.position.y = 0.01; candle.add(dish);
  const wax = mesh(new THREE.CylinderGeometry(0.035, 0.04, 0.16, 10), mat('#efe3c8', { roughness: 0.6, emissive: '#5a3a10', emissiveIntensity: 0.4 })); wax.position.y = 0.1; candle.add(wax);
  const flameM = new THREE.MeshBasicMaterial({ color: new THREE.Color(3.2, 2.2, 1.0) });
  const flame = new THREE.Mesh(new THREE.SphereGeometry(0.022, 8, 8), flameM); flame.scale.set(1, 2.1, 1); flame.position.y = 0.22; candle.add(flame);
  const fhalo = glowSprite(0xffa850, 0.9, 0.8); fhalo.position.y = 0.22; candle.add(fhalo);

  // lights
  const hemi = new THREE.HemisphereLight(0x4a5a90, 0x3a2414, 0.5); g.add(hemi);
  const cl = new THREE.PointLight(0xffa04a, 5.5, 7, 1.6); cl.position.set(-0.55, 0.62, 0.45); cl.castShadow = true;
  cl.shadow.mapSize.set(512, 512); cl.shadow.bias = -0.004; cl.shadow.radius = 4; g.add(cl);
  // moonlight through the window (cold spot, casts the window cross onto the floor)
  const moonL = new THREE.SpotLight(0x9ab8ff, 28, 12, 0.32, 0.6, 1.4);
  moonL.position.set(win.x - 0.8, win.y + 1.0, R.back - 2.4); moonL.target.position.set(win.x + 0.45, 0, 0.3);
  moonL.castShadow = true; moonL.shadow.mapSize.set(512, 512); moonL.shadow.bias = -0.002;
  g.add(moonL, moonL.target);
  // faint cold rim/fill from the window side so silhouettes separate
  const rim = new THREE.PointLight(0xa8bcff, 7, 5, 1.6); rim.position.set(win.x + 0.1, win.y + 0.3, -1.5); g.add(rim);
  // warm candle bounce from the ceiling boards (keeps hair tops from going black)
  const bounce = new THREE.PointLight(0xffb070, 2.2, 4, 1.6); bounce.position.set(0.2, 2.2, 0.9); g.add(bounce);
  // dust motes drifting in the candle light / moonbeam
  const dust = makeParticles({ kind: 'dust', count: 90, seed: 23, center: [-0.2, 1.2, -0.2], box: [2.4, 1.8, 2.0], colors: [0xffd9a0, 0xfff0d0, 0xc8d8ff], size: 0.018, amp: 0.35, intensity: 2.0, opacity: 0.85 });
  g.add(dust.points);

  g.traverse((o) => { if (o.isMesh && o !== sky && o !== moon) { o.castShadow = true; o.receiveShadow = true; } });
  flame.castShadow = false; sky.castShadow = false; moon.castShadow = false;

  let candleK = 1;
  const api = {
    group: g, room: R,
    window: new THREE.Vector3(win.x, win.y, R.back),
    candle: candle.position.clone().add(new THREE.Vector3(0, 0.22, 0)),
    lights: { candle: cl, moon: moonL, hemi, rim },
    setCandle(v) { candleK = v; },
    update(t) {
      const f = 0.86 + 0.08 * Math.sin(t * 11.3) + 0.06 * noise1(t * 7, 5);
      cl.intensity = 5.5 * candleK * f;
      flame.scale.set(1, 2.1 * (0.9 + 0.15 * f), 1);
      flame.position.x = noise1(t * 3, 9) * 0.006;
      fhalo.material.opacity = 0.8 * f * candleK;
      snowOut.update(t); dust.update(t);
    },
  };
  api.update(0);
  return api;
}

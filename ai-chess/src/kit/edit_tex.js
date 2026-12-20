// Edit (outro) procedural textures — owned by the edit lead. All drawn in code (no images).
//   noise3 / fbm3            seamless value noise on 3D points (used for the planet)
//   earthTextures()          { map, clouds, bump } equirect canvases for a stylised Earth (cached)
//   checkmateWall(opts)      grey condensed "CHECKMATE" repeated in columns on navy
//   clockFace(opts)          cream clock dial with roman numerals, gold rings, track
//   spiralClock(g, ...)      nested clock dials (Droste) drawn into a 2D context, animatable zoom/rotation
//   cardTex(i)               playing card faces (simple pips)
//   cloudyBackdrop(opts)     blue mottled studio backdrop with a soft spot and faint clock arcs
//   checkerTex()             black/white checker
import * as THREE from 'three';

// ------------------------------------------------------------------ noise
function ih(x, y, z, s) {
  let h = (x * 374761393 + y * 668265263 + z * 2147483647 + s * 1013904223) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177); h ^= h >>> 16;
  return (h & 0xffffff) / 0xffffff;
}
const sm = (t) => t * t * (3 - 2 * t);
export function noise3(x, y, z, s = 0) {
  const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z);
  const xf = sm(x - xi), yf = sm(y - yi), zf = sm(z - zi);
  const l = (a, b, t) => a + (b - a) * t;
  const c = (dx, dy, dz) => ih(xi + dx, yi + dy, zi + dz, s);
  return l(l(l(c(0, 0, 0), c(1, 0, 0), xf), l(c(0, 1, 0), c(1, 1, 0), xf), yf), l(l(c(0, 0, 1), c(1, 0, 1), xf), l(c(0, 1, 1), c(1, 1, 1), xf), yf), zf);
}
export function fbm3(x, y, z, oct = 5, s = 0) {
  let a = 0.5, f = 1, v = 0, n = 0;
  for (let i = 0; i < oct; i++) { v += a * noise3(x * f, y * f, z * f, s + i * 17); n += a; a *= 0.5; f *= 2.03; }
  return v / n;
}

const cache = new Map();
/** load the heavy display font used by the text wall (await once in a shot's build) */
let _fonts = null;
export function ensureFonts() {
  if (!_fonts) _fonts = (async () => {
    try {
      const ff = new FontFace('EditHeavy', "url('/node_modules/@fontsource/montserrat/files/montserrat-latin-900-normal.woff2')", { weight: '900' });
      await ff.load(); document.fonts.add(ff);
    } catch (e) { /* fallback font */ }
  })();
  return _fonts;
}
function cached(key, make) { if (!cache.has(key)) cache.set(key, make()); return cache.get(key); }
function canvasTexture(c, { srgb = true, wrap = false } = {}) {
  const t = new THREE.CanvasTexture(c);
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  if (wrap) t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.anisotropy = 8; t.needsUpdate = true; return t;
}
function mk(w, h) { const c = document.createElement('canvas'); c.width = w; c.height = h; return [c, c.getContext('2d')]; }

// ------------------------------------------------------------------ Earth
/** stylised Earth: deep blue oceans, green/tan continents, white swirled clouds (separate alpha texture) */
export function earthTextures(W = 1024) {
  return cached('earth' + W, () => {
    const H = W / 2;
    const [cm, gm] = mk(W, H), [cc, gc] = mk(W, H);
    const im = gm.createImageData(W, H), ic = gc.createImageData(W, H);
    for (let y = 0; y < H; y++) {
      const lat = (0.5 - (y + 0.5) / H) * Math.PI, cl = Math.cos(lat), sl = Math.sin(lat);
      for (let x = 0; x < W; x++) {
        const lon = ((x + 0.5) / W) * Math.PI * 2;
        const px = cl * Math.cos(lon), py = sl, pz = cl * Math.sin(lon);
        // continents
        const wx = fbm3(px * 1.3 + 5, py * 1.3, pz * 1.3, 3, 7) - 0.5;
        const n = fbm3(px * 1.7 + wx * 1.2, py * 1.7 + 3, pz * 1.7, 6, 1);
        const land = n - 0.585 + 0.06 * Math.abs(py);
        const det = fbm3(px * 9, py * 9, pz * 9, 4, 3);
        let r, g, b;
        if (land > 0) {
          const dry = fbm3(px * 3 + 9, py * 3, pz * 3, 4, 5) + (1 - Math.abs(py)) * 0.25 - 0.45;
          const k = Math.min(1, land * 9);
          if (dry > 0.3) { r = 140 + det * 36; g = 118 + det * 28; b = 86 + det * 16; } // desert tan
          else { r = 46 + det * 40 + dry * 60; g = 74 + det * 40 + dry * 30; b = 40 + det * 16; } // green
          const sh = 0.8 + 0.25 * k; r *= sh; g *= sh; b *= sh;
          if (Math.abs(py) > 0.9) { r = g = b = 236; } // ice caps
        } else {
          const deep = Math.min(1, -land * 6);
          r = 6 + 12 * (1 - deep) + det * 6; g = 22 + 30 * (1 - deep) + det * 10; b = 58 + 42 * (1 - deep) + det * 14;
        }
        const i = (y * W + x) * 4;
        im.data[i] = r; im.data[i + 1] = g; im.data[i + 2] = b; im.data[i + 3] = 255;
        // clouds: stretched along latitude bands, swirled
        const sw = fbm3(px * 2.2, py * 2.2 + 11, pz * 2.2, 3, 9) - 0.5;
        const cn = fbm3(px * 3.2 + sw * 2.4, py * 7.5 + sw * 1.6, pz * 3.2, 6, 21);
        const band = 0.55 + 0.45 * Math.cos(py * 7.0);
        let a = (cn - 0.42 + 0.12 * band) * 2.2;
        a = Math.max(0, Math.min(1, a));
        ic.data[i] = 255; ic.data[i + 1] = 255; ic.data[i + 2] = 255; ic.data[i + 3] = a * a * (3 - 2 * a) * 215;
      }
    }
    gm.putImageData(im, 0, 0); gc.putImageData(ic, 0, 0);
    return { map: canvasTexture(cm), clouds: canvasTexture(cc) };
  });
}

/** star field (canvas, transparent) for sprite/plane backgrounds */
export function starsTex(W = 1024, { n = 420, seed = 3 } = {}) {
  return cached('stars' + W + seed, () => {
    const [c, g] = mk(W, W);
    g.fillStyle = '#000'; g.fillRect(0, 0, W, W);
    for (let i = 0; i < n; i++) {
      const x = ih(i, 1, 0, seed) * W, y = ih(i, 2, 0, seed) * W, s = ih(i, 3, 0, seed);
      const r = 0.5 + s * s * 1.6, v = 120 + 135 * ih(i, 4, 0, seed);
      g.fillStyle = `rgb(${v},${v},${Math.min(255, v + 15)})`;
      g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2); g.fill();
    }
    return canvasTexture(c);
  });
}

// ------------------------------------------------------------------ CHECKMATE wall
export function checkmateWall({ W = 1024, H = 1024, cols = 3, rows = 13, color = '#3b4255', bg = '#0b0e18' } = {}) {
  return cached(`cmw${W}${H}${cols}${rows}${color}`, () => {
    const [c, g] = mk(W, H);
    g.fillStyle = bg; g.fillRect(0, 0, W, H);
    const cw = W / cols, rh = H / rows;
    g.font = `900 ${Math.round(rh * 0.8)}px EditHeavy, Montserrat, sans-serif`;
    g.textBaseline = 'middle'; g.textAlign = 'center';
    for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
      const x = (i + 0.5) * cw, y = (j + 0.5) * rh;
      g.save(); g.translate(x, y); g.scale((cw * 0.8) / g.measureText('CHECKMATE').width, 1.25);
      g.fillStyle = color; g.fillText('CHECKMATE', 0, 0);
      g.fillStyle = 'rgba(255,255,255,0.05)'; g.fillText('CHECKMATE', 0, -rh * 0.04);
      g.restore();
    }
    // a little dust/specks
    for (let i = 0; i < 160; i++) { const v = 150 + 100 * ih(i, 9, 1, 4); g.fillStyle = `rgba(${v},${v},${v},${0.3 + 0.5 * ih(i, 7, 1, 4)})`; g.fillRect(ih(i, 5, 1, 4) * W, ih(i, 6, 1, 4) * H, 2, 2); }
    return canvasTexture(c);
  });
}

// ------------------------------------------------------------------ clocks
const ROMAN = ['XII', 'I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI'];
/**
 * draw one clock dial centred at (cx, cy) radius R into g.
 *   face '#f1ead8', ring gold, numerals black (serif), minute track, optional inner gold ring
 */
export function drawDial(g, cx, cy, R, { face = '#ece0bf', ink = '#1a120a', gold = '#b8893a', rot = 0, track = true, hole = 0, numerals = true, bezel = 0.08, ornate = true } = {}) {
  g.save(); g.translate(cx, cy); g.rotate(rot);
  // gold bezel
  const gr = g.createRadialGradient(0, 0, R * (0.96 - bezel), 0, 0, R * (1 + bezel));
  gr.addColorStop(0, '#6b4a1a'); gr.addColorStop(0.45, '#f0cf7a'); gr.addColorStop(0.7, gold); gr.addColorStop(1, '#3a2508');
  g.fillStyle = gr; g.beginPath(); g.arc(0, 0, R * (1 + bezel), 0, Math.PI * 2); g.fill();
  // face with a soft cool sheen
  const fg = g.createRadialGradient(-R * 0.3, -R * 0.3, R * 0.1, 0, 0, R);
  fg.addColorStop(0, '#f3e6c4'); fg.addColorStop(0.65, face); fg.addColorStop(1, '#b89c62');
  g.fillStyle = fg; g.beginPath(); g.arc(0, 0, R * (1 - bezel * 0.8), 0, Math.PI * 2); g.fill();
  if (ornate) { // bead ring on the bezel, guilloche bands and a gold centre boss
    g.fillStyle = '#ffe9a8';
    for (let i = 0; i < 96; i++) { const a = (i / 96) * Math.PI * 2; g.beginPath(); g.arc(Math.cos(a) * R * (1 + bezel * 0.15), Math.sin(a) * R * (1 + bezel * 0.15), R * 0.009, 0, Math.PI * 2); g.fill(); }
    g.strokeStyle = 'rgba(150,110,40,0.55)'; g.lineWidth = Math.max(1, R * 0.004);
    for (let q = 0; q < 7; q++) { g.beginPath(); g.arc(0, 0, R * (0.18 + q * 0.035), 0, Math.PI * 2); g.stroke(); }
    for (let i = 0; i < 24; i++) { const a = (i / 24) * Math.PI * 2; g.beginPath(); g.ellipse(Math.cos(a) * R * 0.32, Math.sin(a) * R * 0.32, R * 0.11, R * 0.035, a, 0, Math.PI * 2); g.stroke(); }
    const bg2 = g.createRadialGradient(-R * 0.02, -R * 0.02, 0, 0, 0, R * 0.07);
    bg2.addColorStop(0, '#fff0b8'); bg2.addColorStop(1, '#7a5418'); g.fillStyle = bg2; g.beginPath(); g.arc(0, 0, R * 0.06, 0, Math.PI * 2); g.fill();
    g.strokeStyle = gold; g.lineWidth = R * 0.012; g.beginPath(); g.arc(0, 0, R * 0.55, 0, Math.PI * 2); g.stroke();
  }
  // minute track: two thin rings + ticks
  if (track) {
    g.strokeStyle = ink; g.lineWidth = Math.max(1, R * 0.006);
    g.beginPath(); g.arc(0, 0, R * 0.9, 0, Math.PI * 2); g.stroke();
    g.beginPath(); g.arc(0, 0, R * 0.84, 0, Math.PI * 2); g.stroke();
    for (let i = 0; i < 60; i++) {
      const a = (i / 60) * Math.PI * 2; const w = i % 5 === 0 ? R * 0.016 : R * 0.006;
      g.save(); g.rotate(a); g.fillStyle = ink; g.fillRect(-w / 2, -R * 0.9, w, R * 0.06); g.restore();
    }
  }
  if (numerals) {
    g.fillStyle = ink; g.textAlign = 'center'; g.textBaseline = 'middle';
    g.font = `600 ${Math.round(R * 0.2)}px "Times New Roman", Georgia, serif`;
    for (let i = 0; i < 12; i++) {
      const a = (i / 12) * Math.PI * 2;
      g.save(); g.rotate(a); g.translate(0, -R * 0.69);
      g.scale(0.78, 1.15); g.fillText(ROMAN[i], 0, 0); g.restore();
    }
  }
  if (hole > 0) { g.fillStyle = '#000'; g.beginPath(); g.arc(0, 0, R * hole, 0, Math.PI * 2); g.fill(); }
  g.restore();
}
/** clock hand (ornate, black): drawn pointing up from the centre */
export function drawHand(g, cx, cy, len, ang, w, ink = '#0d0d0f') {
  g.save(); g.translate(cx, cy); g.rotate(ang); g.fillStyle = ink;
  g.beginPath(); g.moveTo(-w * 0.5, len * 0.12); g.lineTo(-w * 0.18, -len * 0.75); g.lineTo(0, -len); g.lineTo(w * 0.18, -len * 0.75); g.lineTo(w * 0.5, len * 0.12); g.closePath(); g.fill();
  g.strokeStyle = ink; g.lineWidth = w * 0.18;
  g.beginPath(); g.arc(0, -len * 0.55, w * 0.7, 0, Math.PI * 2); g.stroke();
  g.beginPath(); g.arc(0, 0, w * 0.75, 0, Math.PI * 2); g.fill();
  g.restore();
}
/** brass gear with teeth and spokes */
export function drawGear(g, x, y, r, a = 0, teeth = 18) {
  g.save(); g.translate(x, y); g.rotate(a);
  const gr = g.createRadialGradient(-r * 0.3, -r * 0.3, r * 0.1, 0, 0, r * 1.1);
  gr.addColorStop(0, '#e8c070'); gr.addColorStop(0.6, '#9c7330'); gr.addColorStop(1, '#4a3210');
  g.fillStyle = gr; g.beginPath();
  for (let i = 0; i < teeth * 2; i++) { const aa = (i / (teeth * 2)) * Math.PI * 2, rr = i % 2 ? r : r * 1.12; g.lineTo(Math.cos(aa - 0.04) * rr, Math.sin(aa - 0.04) * rr); g.lineTo(Math.cos(aa + 0.04 + Math.PI / teeth * 0.6) * rr, Math.sin(aa + 0.04 + Math.PI / teeth * 0.6) * rr); }
  g.closePath(); g.fill();
  g.globalCompositeOperation = 'destination-out';
  for (let i = 0; i < 5; i++) { const aa = (i / 5) * Math.PI * 2; g.beginPath(); g.moveTo(0, 0); g.arc(0, 0, r * 0.72, aa + 0.25, aa + 1.0); g.closePath(); g.fill(); }
  g.globalCompositeOperation = 'source-over';
  g.fillStyle = '#c9a050'; g.beginPath(); g.arc(0, 0, r * 0.2, 0, Math.PI * 2); g.fill();
  g.restore();
}
/**
 * Droste spiral clock: dial inside dial, each level scale k, offset toward (ox, oy) and rotated.
 * zoom (>=1 infinite zoom phase in levels, fractional ok), rot global rotation.
 */
export function drawSpiralClock(g, W, H, { cx = 0.5, cy = 0.5, R = 0.62, zoom = 0, rot = 0, k = 0.62, ox = -0.18, oy = 0.16, spin = 0.5, bg = '#050404' } = {}) {
  g.fillStyle = bg; g.fillRect(0, 0, W, H);
  const S = Math.min(W, H);
  const z0 = Math.floor(zoom), zf = zoom - z0;
  const scale0 = Math.pow(1 / k, zf); // continuous zoom inside one level
  for (let i = -1; i < 9; i++) {
    const lev = i;
    const s = scale0 * Math.pow(k, lev);
    if (s * R * S < 2) break;
    if (s * R * S > S * 6) continue;
    // centre drifts toward the vanishing point with depth (spiral)
    const depth = 1 - Math.pow(k, lev) * scale0;
    const cxx = (cx + ox * depth) * W, cyy = (cy + oy * depth) * H;
    const r = rot + spin * (lev + z0);
    drawDial(g, cxx, cyy, R * s * S, { rot: r, hole: 0.0 });
    // black gap ring between this dial and the next: draw a black disc where the next dial sits (slightly larger)
    const s2 = s * k, d2 = 1 - Math.pow(k, lev + 1) * scale0;
    const nx = (cx + ox * d2) * W, ny = (cy + oy * d2) * H;
    g.fillStyle = bg; g.beginPath(); g.arc(nx, ny, R * s2 * S * 1.18, 0, Math.PI * 2); g.fill();
    // brass gears peeking in the gap
    for (let q = 0; q < 4; q++) drawGear(g, nx + R * s2 * S * (0.95 - q * 0.55), ny - R * s2 * S * (0.8 + q * 0.18), R * s2 * S * (0.3 + 0.08 * q), r * (q % 2 ? -1.3 : 1.1) + q);
  }
}

// ------------------------------------------------------------------ cards
const SUITS = [['♦', '#d01c1c'], ['♣', '#111'], ['♥', '#d01c1c'], ['♠', '#111']];
export function cardTex(i = 0) {
  return cached('card' + i, () => {
    const [c, g] = mk(128, 180);
    g.fillStyle = '#f7f5f0'; g.fillRect(0, 0, 128, 180);
    g.strokeStyle = '#cfcac0'; g.lineWidth = 3; g.strokeRect(2, 2, 124, 176);
    const [sym, col] = SUITS[i % 4];
    g.fillStyle = col; g.textAlign = 'center'; g.textBaseline = 'middle';
    g.font = '700 26px Georgia, serif'; g.fillText('A', 18, 22); g.font = '22px sans-serif'; g.fillText(sym, 18, 46);
    g.save(); g.translate(110, 158); g.rotate(Math.PI); g.font = '700 26px Georgia, serif'; g.fillText('A', 0, 0); g.restore();
    g.font = '72px sans-serif'; g.fillText(sym, 64, 92);
    return canvasTexture(c);
  });
}

// ------------------------------------------------------------------ backdrops
export function cloudyBackdrop({ W = 1024, H = 1024, base = '#16305a', hi = '#6f9fe0', dark = '#050a14', spot = [0.68, 0.35], clock = true, seed = 2 } = {}) {
  return cached(`cloudy${W}${base}${hi}${spot}${clock}${seed}`, () => {
    const [c, g] = mk(W, H);
    const id = g.createImageData(W, H);
    const B = new THREE.Color(base), Hc = new THREE.Color(hi), D = new THREE.Color(dark);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const u = x / W, v = y / H;
      const n = fbm3(u * 3, v * 3, 0.5, 5, seed);
      const dsp = Math.hypot(u - spot[0], (v - spot[1]) * 1.1);
      let k = Math.max(0, 1 - dsp * 1.6); k = k * k;
      const m = Math.min(1, Math.max(0, 0.25 + (n - 0.5) * 1.5));
      const col = D.clone().lerp(B, Math.min(1, 0.35 + m * 0.9)).lerp(Hc, k * 0.85);
      const i = (y * W + x) * 4;
      id.data[i] = Math.min(255, col.r * 255); id.data[i + 1] = Math.min(255, col.g * 255); id.data[i + 2] = Math.min(255, col.b * 255); id.data[i + 3] = 255;
    }
    g.putImageData(id, 0, 0);
    if (clock) { // faint clock dial arcs in the haze
      g.save(); g.globalAlpha = 0.16; g.globalCompositeOperation = 'screen';
      drawDial(g, W * 0.42, H * 0.42, W * 0.5, { face: '#5b7fb8', ink: '#0d1b33', gold: '#7d9bd0' });
      g.restore();
      g.save(); g.globalAlpha = 0.22; g.globalCompositeOperation = 'multiply';
      drawDial(g, W * 0.42, H * 0.42, W * 0.5, { face: '#ffffff', ink: '#13243f', gold: '#ffffff', track: true });
      g.restore();
    }
    return canvasTexture(c);
  });
}
export function checkerTex(n = 8, { a = '#f2f2f2', b = '#0b0b0b' } = {}) {
  return cached('checker' + n + a + b, () => {
    const [c, g] = mk(512, 512); const s = 512 / n;
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { g.fillStyle = (i + j) % 2 ? b : a; g.fillRect(i * s, j * s, s, s); }
    const t = canvasTexture(c, { wrap: true }); t.magFilter = THREE.NearestFilter; return t;
  });
}
export { mk as makeCanvas, canvasTexture };

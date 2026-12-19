// Square material adapter. Uses the shared PBR library (src/kit/materials.js: mat.planks/.timber/...)
// when it exists; otherwise falls back to local procedural canvas materials with the SAME call
// signature: M.x({ color, repeat:[u,v], rough, wet, seed, emissive, emissiveIntensity }).
import * as THREE from 'three';
import { canvasTex, normalTexFromHeight, makeRng, shade, TAU } from './core.js';

let LIB = null, ENV = null;
try { const m = await import('./materials.js'); LIB = m.mat; ENV = m.applyEnv || null; } catch (e) { LIB = null; }
/** Night environment map for reflections (library applyEnv when available). */
export function applyEnvSafe(scene, opts) { try { return ENV ? ENV(scene, opts) : null; } catch (e) { return null; } }
export const usingLibrary = () => !!LIB;

const cache = new Map();
function std(key, make) { let m = cache.get(key); if (!m) { m = make(); cache.set(key, m); } return m; }
const KEY = (n, o) => n + JSON.stringify(o);

function grain(g, w, h, base, seed, streaks = 120, vertical = true) {
  g.fillStyle = base; g.fillRect(0, 0, w, h);
  const r = makeRng(seed);
  for (let i = 0; i < streaks; i++) {
    g.strokeStyle = r() < 0.5 ? `rgba(0,0,0,${0.05 + r() * 0.12})` : `rgba(255,230,200,${0.03 + r() * 0.06})`;
    g.lineWidth = 1 + r() * 2.5;
    const x = r() * w; g.beginPath();
    if (vertical) { g.moveTo(x, 0); g.bezierCurveTo(x + (r() - 0.5) * 10, h * 0.33, x + (r() - 0.5) * 10, h * 0.66, x + (r() - 0.5) * 6, h); }
    else { const y = r() * h; g.moveTo(0, y); g.bezierCurveTo(w * 0.33, y + (r() - 0.5) * 10, w * 0.66, y + (r() - 0.5) * 10, w, y + (r() - 0.5) * 6); }
    g.stroke();
  }
  for (let i = 0; i < 6; i++) { g.fillStyle = 'rgba(40,20,10,0.35)'; g.beginPath(); g.ellipse(r() * w, r() * h, 3 + r() * 4, 6 + r() * 8, 0, 0, TAU); g.fill(); }
}
// albedo is drawn neutral-ish (light) and tinted by material colour
const DRAW = {
  planks: { a: (g, w, h) => { grain(g, w, h, '#c8b49c', 3, 160); g.fillStyle = 'rgba(20,10,5,0.75)'; for (let i = 0; i <= 6; i++) g.fillRect(i * (w / 6) - 2, 0, 4, h); for (let i = 0; i < 6; i++) { g.fillStyle = `rgba(0,0,0,${(i % 3) * 0.05})`; g.fillRect(i * (w / 6) + 2, 0, w / 6 - 4, h); g.fillStyle = 'rgba(30,20,15,0.8)'; g.beginPath(); g.arc(i * (w / 6) + w / 12, h * 0.12, 2.5, 0, TAU); g.arc(i * (w / 6) + w / 12, h * 0.88, 2.5, 0, TAU); g.fill(); } },
    h: (g, w, h) => { g.fillStyle = '#b0b0b0'; g.fillRect(0, 0, w, h); g.fillStyle = '#000'; for (let i = 0; i <= 6; i++) g.fillRect(i * (w / 6) - 3, 0, 6, h); const r = makeRng(4); for (let i = 0; i < 80; i++) { g.fillStyle = `rgba(${r() < 0.5 ? 0 : 255},${r() < 0.5 ? 0 : 255},${r() < 0.5 ? 0 : 255},0.08)`; g.fillRect(r() * w, 0, 2, h); } } },
  timber: { a: (g, w, h) => grain(g, w, h, '#b89a80', 7, 90, false), h: (g, w, h) => { g.fillStyle = '#808080'; g.fillRect(0, 0, w, h); const r = makeRng(8); for (let i = 0; i < 50; i++) { g.fillStyle = r() < 0.5 ? 'rgba(0,0,0,0.25)' : 'rgba(255,255,255,0.2)'; g.fillRect(0, r() * h, w, 1 + r() * 3); } } },
  plaster: { a: (g, w, h) => { g.fillStyle = '#e8e2d6'; g.fillRect(0, 0, w, h); const r = makeRng(11); for (let i = 0; i < 900; i++) { g.fillStyle = `rgba(${r() < 0.5 ? '90,70,50' : '255,255,255'},${r() * 0.06})`; g.fillRect(r() * w, r() * h, 3 + r() * 14, 3 + r() * 14); } for (let i = 0; i < 8; i++) { g.fillStyle = 'rgba(110,90,70,0.12)'; g.beginPath(); g.ellipse(r() * w, r() * h, 20 + r() * 40, 10 + r() * 30, r() * 3, 0, TAU); g.fill(); } },
    h: (g, w, h) => { g.fillStyle = '#808080'; g.fillRect(0, 0, w, h); const r = makeRng(12); for (let i = 0; i < 1500; i++) { g.fillStyle = `rgba(${r() < 0.5 ? 0 : 255},${r() < 0.5 ? 0 : 255},${r() < 0.5 ? 0 : 255},0.1)`; g.fillRect(r() * w, r() * h, 2 + r() * 5, 2 + r() * 5); } } },
  stone: { a: (g, w, h) => blocks(g, w, h, false), h: (g, w, h) => blocks(g, w, h, true) },
  cobble: { a: (g, w, h) => { g.fillStyle = '#a8a4a4'; g.fillRect(0, 0, w, h); const r = makeRng(21); for (let i = 0; i < 400; i++) { g.fillStyle = `rgba(${r() < 0.5 ? 0 : 255},${r() < 0.5 ? 0 : 255},${r() < 0.5 ? 0 : 255},0.06)`; g.beginPath(); g.arc(r() * w, r() * h, 2 + r() * 8, 0, TAU); g.fill(); } },
    h: (g, w, h) => { g.fillStyle = '#808080'; g.fillRect(0, 0, w, h); const r = makeRng(22); for (let i = 0; i < 300; i++) { g.fillStyle = r() < 0.5 ? 'rgba(0,0,0,0.15)' : 'rgba(255,255,255,0.15)'; g.beginPath(); g.arc(r() * w, r() * h, 2 + r() * 6, 0, TAU); g.fill(); } } },
  roof: { a: (g, w, h) => shingles(g, w, h, false), h: (g, w, h) => shingles(g, w, h, true) },
  bark: { a: (g, w, h) => grain(g, w, h, '#9a8070', 31, 200), h: (g, w, h) => { g.fillStyle = '#808080'; g.fillRect(0, 0, w, h); const r = makeRng(32); for (let i = 0; i < 60; i++) { g.fillStyle = r() < 0.6 ? '#202020' : '#e0e0e0'; g.fillRect(r() * w, 0, 3 + r() * 8, h); } } },
  snow: { a: (g, w, h) => { g.fillStyle = '#f4f7ff'; g.fillRect(0, 0, w, h); const r = makeRng(41); for (let i = 0; i < 600; i++) { g.fillStyle = `rgba(150,170,210,${r() * 0.1})`; g.beginPath(); g.arc(r() * w, r() * h, 2 + r() * 10, 0, TAU); g.fill(); } },
    h: (g, w, h) => { g.fillStyle = '#808080'; g.fillRect(0, 0, w, h); const r = makeRng(42); for (let i = 0; i < 3000; i++) { g.fillStyle = r() < 0.5 ? 'rgba(0,0,0,0.2)' : 'rgba(255,255,255,0.25)'; g.fillRect(r() * w, r() * h, 1 + r() * 2, 1 + r() * 2); } for (let i = 0; i < 40; i++) { g.fillStyle = 'rgba(255,255,255,0.12)'; g.beginPath(); g.ellipse(r() * w, r() * h, 20 + r() * 30, 8 + r() * 12, r() * 3, 0, TAU); g.fill(); } } },
  cloth: { a: (g, w, h) => { g.fillStyle = '#d8d0c4'; g.fillRect(0, 0, w, h); g.strokeStyle = 'rgba(0,0,0,0.08)'; for (let i = 0; i < w; i += 4) { g.beginPath(); g.moveTo(i, 0); g.lineTo(i, h); g.stroke(); } }, h: null },
};
function blocks(g, w, h, height) {
  const r = makeRng(55), rows = 8, rh = h / rows;
  g.fillStyle = height ? '#000' : '#5a5560'; g.fillRect(0, 0, w, h);
  for (let j = 0; j < rows; j++) {
    let x = (j % 2) * -rh * 0.8;
    while (x < w) {
      const bw = rh * (1.3 + r() * 1.1);
      if (height) { const gr = g.createLinearGradient(0, j * rh, 0, (j + 1) * rh); gr.addColorStop(0, '#d0d0d0'); gr.addColorStop(0.5, '#a0a0a0'); gr.addColorStop(1, '#707070'); g.fillStyle = gr; }
      else g.fillStyle = shade('#a8a2ac', 0.78 + r() * 0.3);
      g.fillRect(x + 3, j * rh + 3, bw - 6, rh - 6);
      x += bw;
    }
  }
}
function shingles(g, w, h, height) {
  const r = makeRng(61), rows = 8, rh = h / rows, cols = 8, cw = w / cols;
  g.fillStyle = height ? '#000' : '#3a3a48'; g.fillRect(0, 0, w, h);
  for (let j = 0; j < rows; j++) for (let i = -1; i < cols; i++) {
    const x = i * cw + (j % 2) * cw / 2;
    if (height) { const gr = g.createLinearGradient(0, j * rh, 0, (j + 1) * rh); gr.addColorStop(0, '#606060'); gr.addColorStop(1, '#e0e0e0'); g.fillStyle = gr; }
    else g.fillStyle = shade('#9aa0b8', 0.75 + r() * 0.35);
    g.beginPath(); g.moveTo(x + 1, j * rh); g.lineTo(x + cw - 1, j * rh); g.lineTo(x + cw - 1, j * rh + rh * 0.8); g.quadraticCurveTo(x + cw / 2, j * rh + rh * 1.08, x + 1, j * rh + rh * 0.8); g.fill();
  }
}
function local(name, o = {}) {
  const d = DRAW[name] || DRAW.plaster;
  const rep = o.repeat || [1, 1];
  return std(KEY(name, o), () => {
    const map = canvasTex(`sq:${name}:a:${rep}`, 256, 256, d.a, { repeat: rep });
    const normalMap = d.h ? normalTexFromHeight(`sq:${name}:h:${rep}`, 256, 256, d.h, name === 'stone' || name === 'roof' ? 4 : 2.5, rep) : null;
    const rough = o.rough ?? { planks: 0.75, timber: 0.8, plaster: 0.92, stone: 0.85, cobble: o.wet ? 0.32 : 0.55, roof: 0.7, bark: 0.95, snow: 0.6, cloth: 0.95 }[name] ?? 0.8;
    const m = new THREE.MeshStandardMaterial({ map, normalMap, color: o.color ?? 0xffffff, roughness: rough, metalness: 0 });
    if (o.emissive) { m.emissive = new THREE.Color(o.emissive); m.emissiveIntensity = o.emissiveIntensity ?? 1; }
    return m;
  });
}
const simple = (name, def) => (o = {}) => std(KEY(name, o), () => new THREE.MeshStandardMaterial({ ...def, color: o.color ?? def.color, roughness: o.rough ?? def.roughness, ...(o.emissive ? { emissive: new THREE.Color(o.emissive), emissiveIntensity: o.emissiveIntensity ?? 1 } : {}) }));

const NAMES = ['planks', 'timber', 'wood', 'plaster', 'stone', 'cobble', 'roof', 'bark', 'snow', 'ice', 'iron', 'gold', 'cloth', 'paper', 'glassWarm', 'glass'];
/** M.planks(opts) etc. — library material when available, else local fallback. */
export const M = {};
for (const n of NAMES) {
  M[n] = (o = {}) => {
    if (LIB && LIB[n]) { try { return LIB[n](o); } catch (e) { /* fall through */ } }
    switch (n) {
      case 'wood': return local('timber', o);
      case 'iron': return simple('iron', { color: 0x2a2a30, metalness: 0.7, roughness: 0.45 })(o);
      case 'gold': return simple('gold', { color: 0xd8a840, metalness: 0.9, roughness: 0.3 })(o);
      case 'ice': return simple('ice', { color: 0xcfe6ff, metalness: 0, roughness: 0.12, transparent: true, opacity: 0.85 })(o);
      case 'paper': return simple('paper', { color: 0xf2ead8, roughness: 0.95 })(o);
      case 'glass': return simple('glass', { color: 0x1a2236, metalness: 0.3, roughness: 0.15 })(o);
      case 'glassWarm': return simple('glassWarm', { color: 0x302418, emissive: 0xffb060, emissiveIntensity: 1.6, roughness: 0.2 })(o);
      default: return local(n, o);
    }
  };
}

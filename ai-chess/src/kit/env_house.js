// Snowy red-brick block house exterior (the house at stake, shot s03). Our own pixel textures and layout:
// a two-storey brick house with a stepped gable, dark-timber band, warm lit cross-pane windows, a door, a snow-capped
// porch roof, a stone path through snowy ground, snowy block pines behind, blocky clouds in a blue sky, falling snow.
//   const h = buildHouse(ctx, { scene })   h.update(t, camera)   h.front = point in front of the door (camera aims)
import * as THREE from 'three';
import { makeRng } from './core.js';
import { noiseRect, shadeC } from './pixel.js';
import { snowfall } from './weather.js';

const B = 0.5; // one block = 0.5 m here (house reads ~ 9 blocks wide)
function tex(w, h, draw, { repeat, emissive } = {}) {
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  draw(c.getContext('2d'), w, h);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace; t.magFilter = THREE.NearestFilter; t.minFilter = THREE.NearestMipmapLinearFilter;
  t.wrapS = t.wrapT = THREE.RepeatWrapping; if (repeat) t.repeat.set(...repeat);
  return t;
}
const brick = (base, seed) => tex(16, 16, (g) => {
  noiseRect(g, 0, 0, 16, 16, shadeC(base, 0.55), { amt: 0.05, seed });
  const rng = makeRng(seed);
  for (let r = 0; r < 4; r++) for (let c = -1; c < 2; c++) {
    const x = c * 8 + (r % 2) * 4;
    noiseRect(g, x + 1, r * 4, 7, 3, shadeC(base, 0.85 + rng() * 0.3), { amt: 0.08, seed: seed + r * 7 + c });
  }
});
const stone = (base, seed) => tex(16, 16, (g) => {
  noiseRect(g, 0, 0, 16, 16, base, { amt: 0.12, seed });
  const rng = makeRng(seed);
  for (let i = 0; i < 7; i++) { g.fillStyle = shadeC(base, 0.7); g.fillRect(Math.floor(rng() * 16), Math.floor(rng() * 16), 2 + Math.floor(rng() * 3), 1); }
});
const snow = (seed) => tex(16, 16, (g) => {
  noiseRect(g, 0, 0, 16, 16, '#eef3fa', { amt: 0.04, seed });
  const rng = makeRng(seed); for (let i = 0; i < 10; i++) { g.fillStyle = '#d6e0ee'; g.fillRect(Math.floor(rng() * 16), Math.floor(rng() * 16), 1, 1); }
});
const planks = (base, seed) => tex(16, 16, (g) => {
  for (let b = 0; b < 4; b++) { noiseRect(g, 0, b * 4, 16, 4, shadeC(base, 0.9 + (b % 2) * 0.15), { amt: 0.07, seed: seed + b }); g.fillStyle = shadeC(base, 0.55); g.fillRect(0, b * 4 + 3, 16, 1); }
});
// lattice window (own design): dark frame, warm glowing panes behind a diamond lattice
const windowTex = (lit) => tex(16, 16, (g) => {
  g.fillStyle = '#24140c'; g.fillRect(0, 0, 16, 16);
  noiseRect(g, 1, 1, 14, 14, lit ? '#ffa630' : '#6a4a2a', { amt: 0.14, seed: 4 });
  if (lit) { const gr = g.createRadialGradient(8, 8, 1, 8, 8, 9); gr.addColorStop(0, 'rgba(255,240,170,0.9)'); gr.addColorStop(1, 'rgba(255,160,40,0)'); g.fillStyle = gr; g.fillRect(1, 1, 14, 14); }
  g.fillStyle = '#2a1608';
  for (let i = 0; i < 16; i++) { // diamond lattice: two diagonal families, period 8
    for (const o of [0, 8]) { const a = (i + o) % 16; g.fillRect(i, a, 1, 1); g.fillRect(i, (16 - a) % 16, 1, 1); }
  }
  g.fillRect(7, 1, 2, 14); g.fillRect(1, 7, 14, 2); // mullion + transom
  g.fillStyle = '#3c2414'; g.fillRect(0, 0, 16, 1); g.fillRect(0, 15, 16, 1); g.fillRect(0, 0, 1, 16); g.fillRect(15, 0, 1, 16);
});
// deep blue sky with big blocky clouds
const skyTex = () => tex(64, 128, (g, w, h) => {
  const gr = g.createLinearGradient(0, 0, 0, h); gr.addColorStop(0, '#2350b8'); gr.addColorStop(0.55, '#4f7fd8'); gr.addColorStop(1, '#a9c4ee');
  g.fillStyle = gr; g.fillRect(0, 0, w, h);
  const rng = makeRng(5);
  for (let i = 0; i < 16; i++) {
    const x = Math.floor(rng() * w), y = 4 + Math.floor(rng() * h * 0.42), cw = 5 + Math.floor(rng() * 9), ch = 2 + Math.floor(rng() * 2);
    g.fillStyle = 'rgba(255,255,255,0.95)'; g.fillRect(x, y, cw, ch); g.fillRect(x + 2, y - 1, Math.max(2, cw - 4), 1);
    g.fillStyle = 'rgba(214,226,246,0.95)'; g.fillRect(x, y + ch - 1, cw, 1);
  }
});

export function buildHouse(ctx, { scene } = {}) {
  const root = new THREE.Group(); root.name = 'house'; scene.add(root);
  const M = {
    brick: new THREE.MeshStandardMaterial({ map: brick('#6e2420', 3), roughness: 0.9 }),
    roof: new THREE.MeshStandardMaterial({ map: brick('#5a1c19', 9), roughness: 0.9 }),
    gableWood: new THREE.MeshStandardMaterial({ map: planks('#5e4630', 14), roughness: 0.85 }),
    darkWood: new THREE.MeshStandardMaterial({ map: planks('#3a2618', 15), roughness: 0.85 }),
    lantern: new THREE.MeshBasicMaterial({ color: new THREE.Color('#ffc46a').multiplyScalar(2.2) }),
    timber: new THREE.MeshStandardMaterial({ map: planks('#4a3020', 4), roughness: 0.85 }),
    stone: new THREE.MeshStandardMaterial({ map: stone('#8e8e92', 2), roughness: 0.95 }),
    snow: new THREE.MeshStandardMaterial({ map: snow(1), roughness: 0.8, color: '#ffffff' }),
    leaf: new THREE.MeshStandardMaterial({ map: tex(16, 16, (g) => noiseRect(g, 0, 0, 16, 16, '#1f5a34', { amt: 0.14, seed: 6 })), roughness: 0.9 }),
    win: new THREE.MeshStandardMaterial({ map: windowTex(true), emissiveMap: windowTex(true), emissive: new THREE.Color('#ffffff'), emissiveIntensity: 1.9, roughness: 0.6 }),
    door: new THREE.MeshStandardMaterial({ map: planks('#5a3a22', 8), roughness: 0.8 }),
  };
  const uvBox = (w, h, d) => { // UVs in block units so textures tile per block
    const g = new THREE.BoxGeometry(w, h, d); const pos = g.attributes.position, nor = g.attributes.normal, uv = g.attributes.uv;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i) + w / 2, y = pos.getY(i) + h / 2, z = pos.getZ(i) + d / 2;
      const nx = Math.abs(nor.getX(i)), ny = Math.abs(nor.getY(i));
      if (ny > 0.5) uv.setXY(i, x / B, z / B); else if (nx > 0.5) uv.setXY(i, z / B, y / B); else uv.setXY(i, x / B, y / B);
    }
    return g;
  };
  const box = (w, h, d, m, x, y, z) => { const o = new THREE.Mesh(uvBox(w, h, d), m); o.position.set(x, y + h / 2, z); o.castShadow = o.receiveShadow = true; root.add(o); return o; };
  const W = 12 * B, D = 7 * B, H1 = 4 * B;
  // ground: snow plane + stone path toward the camera (+Z)
  box(40, 0.1, 40, M.snow, 0, -0.1, 0);
  for (let i = 0; i < 16; i++) box(3 * B, 0.06, B * 0.98, M.stone, 0, -0.02, D / 2 + 0.3 + i * B + B / 2);
  // snow mounds (green-capped hedges either side of the path, like garden bushes under snow)
  for (const s of [-1, 1]) { box(3.2 * B, 0.7 * B, 1.2 * B, M.leaf, s * 3.2 * B, 0, D / 2 + 1.4); box(3.2 * B, 0.18 * B, 1.2 * B, M.snow, s * 3.2 * B, 0.7 * B, D / 2 + 1.4); }
  // lower storey: brick shell, dark timber front with posts
  box(W, H1, D, M.brick, 0, 0, 0);
  const front = D / 2 + 0.02;
  box(W - 2 * B, H1 - 0.2, 0.06, M.darkWood, 0, 0.1, D / 2 + 0.03);
  for (const x of [-4.5, -1.5, 1.5, 4.5]) box(0.5 * B, H1, 0.5 * B, M.timber, x * B, 0, D / 2 + 0.12);
  // brick ledge / eave over the lower storey with a thick snow slab
  box(W + 0.5, 0.6 * B, D + 0.5, M.roof, 0, H1, 0);
  box(W + 0.56, 0.28 * B, D + 0.56, M.snow, 0, H1 + 0.6 * B, 0);
  // stepped gable: brick steps shrinking 1 block per side, snow on each step, a wooden gable face inset in front
  const NS = 6;
  for (let k = 0; k < NS; k++) {
    const w = W - 1.2 * B - k * 2 * B, y = H1 + 0.6 * B + k * B;
    box(w, B, D - 0.6, M.roof, 0, y, 0);
    box(w + 0.04, 0.16, D - 0.56, M.snow, 0, y + B - 0.04, 0);
    if (k < NS - 1) box(Math.max(0.5, w - 2 * B), B, 0.06, M.gableWood, 0, y, (D - 0.6) / 2 + 0.03);
  }
  box(1.2 * B, 6.5 * B, 1.2 * B, M.roof, -3.4 * B, H1 + 1 * B, 0.2 * B); // tall chimney (left)
  box(1.3 * B, 0.2 * B, 1.3 * B, M.snow, -3.4 * B, H1 + 7.5 * B, 0.2 * B);
  // lattice windows: two each side of the door, one in the gable
  const win = (x, y, s = 1.5 * B, z = front + 0.04) => { const m = new THREE.Mesh(new THREE.PlaneGeometry(s, s * 1.15), M.win); m.position.set(x, y, z); root.add(m); box(s + 0.14, 0.12, 0.24, M.snow, x, y - s * 0.58 - 0.1, z - 0.04); };
  win(-3.0 * B, 1.9 * B); win(3.0 * B, 1.9 * B); win(-5.0 * B, 1.9 * B, 1.1 * B); win(5.0 * B, 1.9 * B, 1.1 * B);
  win(0, H1 + 2.4 * B, 1.3 * B, (D - 0.6) / 2 + 0.07);
  // door with steps, two small lanterns beside it
  const door = new THREE.Mesh(new THREE.PlaneGeometry(1.4 * B, 2.6 * B), M.door); door.position.set(0, 1.3 * B, front + 0.05); root.add(door);
  for (let i = 0; i < 2; i++) box((2.2 - i * 0.4) * B, 0.25 * B, (1.0 - i * 0.4) * B, M.stone, 0, i * 0.25 * B, D / 2 + 0.25 + (0.5 - i * 0.2) * B);
  for (const x of [-1.1, 1.1]) { box(0.3 * B, 0.4 * B, 0.3 * B, M.iron || M.timber, x * B, 2.4 * B, D / 2 + 0.2); const l = new THREE.Mesh(new THREE.BoxGeometry(0.22 * B, 0.3 * B, 0.22 * B), M.lantern); l.position.set(x * B, 2.6 * B, D / 2 + 0.2); root.add(l); }
  // porch roof with a snow slab over the door
  box(3.4 * B, 0.3 * B, 1.4 * B, M.roof, 0, 3.0 * B, D / 2 + 0.7 * B); box(3.5 * B, 0.28 * B, 1.5 * B, M.snow, 0, 3.3 * B, D / 2 + 0.7 * B);
  // block pines behind / around
  const rng = makeRng(17);
  for (let i = 0; i < 14; i++) {
    const s = i % 2 ? 1 : -1, x = s * (W / 2 + 1 + rng() * 6), z = -2 - rng() * 8, h = 2 + rng() * 2.5;
    box(0.35, h * 0.35, 0.35, M.timber, x, 0, z);
    for (let k = 0; k < 3; k++) { const r = (1.6 - k * 0.45); box(r, h * 0.25, r, M.leaf, x, h * 0.3 + k * h * 0.22, z); box(r * 0.9, 0.1, r * 0.9, M.snow, x, h * 0.3 + k * h * 0.22 + h * 0.25, z); }
  }
  // sky dome + lights
  const sky = new THREE.Mesh(new THREE.SphereGeometry(80, 24, 12), new THREE.MeshBasicMaterial({ map: skyTex(), side: THREE.BackSide, fog: false }));
  sky.material.map.wrapS = THREE.RepeatWrapping; sky.material.map.repeat.set(3, 1); root.add(sky);
  scene.background = new THREE.Color('#4f7fd8');
  scene.fog = new THREE.FogExp2('#9fb6dc', 0.018);
  const hemi = new THREE.HemisphereLight('#b8ccf4', '#e0e8f6', 1.3); scene.add(hemi);
  const sun = new THREE.DirectionalLight('#fff3e0', 2.0); sun.position.set(-6, 10, 8); sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024); Object.assign(sun.shadow.camera, { left: -8, right: 8, top: 8, bottom: -8, near: 1, far: 40 }); scene.add(sun);
  const porch = new THREE.PointLight('#ffb060', 3.5, 4, 1.6); porch.position.set(0, 2.4 * B, D / 2 + 0.6); scene.add(porch);
  const snowFx = snowfall(ctx, { volume: [14, 8, 16], density: 0.5, nearFlakes: 0, size: 0.03 });
  scene.add(snowFx.object);
  return {
    root, materials: M, size: { W, D, H: H1 + 7 * B },
    front: new THREE.Vector3(0, H1 * 0.6, D / 2),
    update(t, camera) { snowFx.update(t, camera); M.win.emissiveIntensity = 1.9 + 0.08 * Math.sin(t * 7.1) * Math.sin(t * 3.3); },
  };
}

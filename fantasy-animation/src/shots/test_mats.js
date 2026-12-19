// Test rig: labelled board of all materials (materials.js) on beveled boxes + spheres, warm key + cool fill.
// --tl 0 : board (night, warm key)   --tl 1 : close-up of planks/cobble/roof/stone at ~1.5 m
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { mat, applyEnv, worldUV } from '../kit/materials.js';
import { aimAt, V3, canvasTex } from '../kit/core.js';

const KINDS = [
  ['planks', {}], ['timber', {}], ['wood', {}], ['plaster', {}],
  ['stone', {}], ['cobble', {}], ['cobble', { wet: true }], ['roof', {}],
  ['bark', {}], ['snow', {}], ['ice', {}], ['iron', {}],
  ['gold', {}], ['cloth', { color: '#5a6fa0', repeat: [12, 12] }], ['paper', { pattern: 'stripes', color: '#c8323a' }], ['paper', { pattern: 'dots', color: '#2f7a4a', color2: '#f4efe2' }],
  ['glassWarm', {}], ['glass', {}],
];
function label(text) {
  const tex = canvasTex('lbl:' + text, 256, 64, (g, w, h) => { g.fillStyle = 'rgba(0,0,0,0)'; g.clearRect(0, 0, w, h); g.font = '600 34px Fredoka, sans-serif'; g.fillStyle = '#fff'; g.textAlign = 'center'; g.fillText(text, w / 2, 44); });
  const s = new THREE.Mesh(new THREE.PlaneGeometry(1.0, 0.25), new THREE.MeshBasicMaterial({ map: tex, transparent: true, toneMapped: false }));
  return s;
}
export default {
  id: 'test_mats',
  build(ctx) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#0b1022');
    applyEnv(scene, { intensity: 0.35 });
    const camera = new THREE.PerspectiveCamera(40, ctx.aspect, 0.05, 200);
    const key = new THREE.DirectionalLight(0xffc488, 2.6); key.position.set(4, 6, 7); key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024); Object.assign(key.shadow.camera, { left: -6, right: 6, top: 8, bottom: -8 });
    scene.add(key, new THREE.HemisphereLight(0x6a80c0, 0x2a1e18, 0.9));
    const rim = new THREE.DirectionalLight(0x88a8ff, 1.2); rim.position.set(-5, 3, -4); scene.add(rim);
    const cols = 4, sp = 1.35;
    KINDS.forEach(([k, o], i) => {
      const c = i % cols, r = Math.floor(i / cols);
      const x = (c - (cols - 1) / 2) * sp, y = 7.0 - r * 1.75;
      const m = mat[k](o);
      const bg = worldUV(new RoundedBoxGeometry(0.9, 0.9, 0.5, 3, 0.07), k === 'cloth' ? 0.08 : 0.9);
      const b = new THREE.Mesh(bg, m); b.position.set(x - 0.18, y, 0); b.rotation.y = 0.35; b.castShadow = b.receiveShadow = true; scene.add(b);
      const sg = new THREE.SphereGeometry(0.22, 32, 16);
      const s = new THREE.Mesh(sg, m); s.position.set(x + 0.42, y - 0.25, 0.35); s.castShadow = true; scene.add(s);
      const l = label(k + (o.wet ? ' wet' : o.pattern ? ' ' + o.pattern : '')); l.position.set(x, y - 0.68, 0.4); scene.add(l);
    });
    // close-up set
    const cu = new THREE.Group(); cu.position.set(0, 0, 30); scene.add(cu);
    const wall = new THREE.Mesh(worldUV(new THREE.BoxGeometry(3, 2.2, 0.2), 1.0), mat.planks()); wall.position.set(-0.6, 1.1, 0); cu.add(wall);
    const st = new THREE.Mesh(worldUV(new THREE.BoxGeometry(1.4, 2.2, 0.3), 1.2), mat.stone()); st.position.set(1.6, 1.1, 0.05); cu.add(st);
    const gr = new THREE.Mesh(worldUV(new THREE.BoxGeometry(6, 0.1, 4), 1.2), mat.cobble({ wet: true })); gr.position.set(0, -0.05, 1.5); gr.receiveShadow = true; cu.add(gr);
    const rf = new THREE.Mesh(worldUV(new THREE.BoxGeometry(4.2, 0.1, 1.4), 1.0), mat.roof()); rf.position.set(0, 2.5, 0.4); rf.rotation.x = 0.5; cu.add(rf);
    const bm = new THREE.Mesh(worldUV(new THREE.BoxGeometry(0.22, 2.4, 0.22), 1.0), mat.timber()); bm.position.set(0.95, 1.2, 0.2); cu.add(bm);
    const pl = new THREE.PointLight(0xffb060, 3, 6, 1.2); pl.position.set(-0.2, 1.6, 1.0); cu.add(pl);
    return { scene, camera, post: { dof: false }, update(t) {
      if (t < 0.5) aimAt(camera, V3(0, 3.6, 14.5), V3(0, 3.6, 0), { sy: 0.5 });
      else aimAt(camera, V3(0.9, 1.5, 34.6), V3(0.3, 1.0, 30), { sy: 0.5 });
    } };
  },
};

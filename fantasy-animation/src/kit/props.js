// Props: lantern (with controllable light), broom, staff, torch, street lamp, bunting.
import * as THREE from 'three';
import { rbox, mat, mesh, glowMat, canvasTex, makeRng, hash, TAU, noise1, clamp, lerp } from './core.js';
import { glowSprite } from './fx.js';
import { mat as PBR } from './materials.js';

const iron = () => PBR.iron({ color: '#2c2a2e', metal: 0.6, rough: 0.45 });

/**
 * makeLantern({ light=true, color=0xffb050, size=1, range=6, power=1, glowSize })
 * Origin = top of the handle ring (hang point). Lantern hangs along -Y. ~0.42 tall at size 1.
 * Returns { group, body, setGlow(v 0..1, t), light, glass }.
 *   setGlow(0) => dark glass (unlit), setGlow(1) => full warm light with candle flicker.
 */
export function makeLantern({ light = true, color = 0xffb050, size = 1, range = 6, power = 1, glowSize = 1.4, castShadow = false, seed = 1 } = {}) {
  const group = new THREE.Group();
  const body = new THREE.Group(); group.add(body);
  const s = size;
  const ir = iron();
  // handle ring
  const ring = mesh(new THREE.TorusGeometry(0.06 * s, 0.012 * s, 6, 16), ir); ring.position.y = -0.04 * s; body.add(ring);
  // cap (pyramid)
  const cap = mesh(new THREE.ConeGeometry(0.15 * s, 0.11 * s, 4, 1), ir); cap.rotation.y = Math.PI / 4; cap.position.y = -0.14 * s; body.add(cap);
  const capRim = mesh(rbox(0.2 * s, 0.035 * s, 0.2 * s, 0.01), ir); capRim.position.y = -0.2 * s; body.add(capRim);
  // glass
  const glassMat = new THREE.MeshStandardMaterial({ color: 0x302820, emissive: new THREE.Color(color), emissiveIntensity: 0, roughness: 0.2, metalness: 0.1, transparent: true, opacity: 0.92 });
  glassMat.emissiveMap = PBR.textures('glassWarm').map; // soft inner gradient: hot centre, dimmer frame edges
  const glass = new THREE.Mesh(rbox(0.16 * s, 0.2 * s, 0.16 * s, 0.01), glassMat); glass.position.y = -0.32 * s; body.add(glass);
  // flame core
  const flameMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(0xffe2a0) });
  const flame = new THREE.Mesh(rbox(0.04 * s, 0.07 * s, 0.04 * s, 0.015), flameMat); flame.position.y = -0.33 * s; body.add(flame);
  const candle = mesh(rbox(0.05 * s, 0.06 * s, 0.05 * s, 0.01), mat('#efe6d2')); candle.position.y = -0.39 * s; body.add(candle);
  // corner posts
  for (const [x, z] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
    const p = mesh(rbox(0.025 * s, 0.24 * s, 0.025 * s, 0.005), ir); p.position.set(x * 0.085 * s, -0.32 * s, z * 0.085 * s); body.add(p);
  }
  const base = mesh(rbox(0.21 * s, 0.045 * s, 0.21 * s, 0.012), ir); base.position.y = -0.44 * s; body.add(base);
  const halo = glowSprite(color, glowSize * s, 0.9); halo.position.y = -0.32 * s; body.add(halo);
  let pl = null;
  if (light) {
    pl = new THREE.PointLight(color, 0, range * s, 1); // decay 1: gentle near-field so the holder never clips
    pl.position.y = -0.32 * s; pl.castShadow = castShadow;
    if (castShadow) { pl.shadow.mapSize.set(256, 256); pl.shadow.bias = -0.01; }
    body.add(pl);
  }
  const api = {
    group, body, glass, light: pl, halo,
    glow: 0,
    /** v: 0 (dark) .. 1 (lit); t: time for flicker. */
    setGlow(v, t = 0) {
      v = clamp(v, 0, 3);
      const fl = 0.86 + 0.1 * Math.sin(t * 13.7 + seed) + 0.06 * noise1(t * 9, seed);
      const k = v * fl;
      glassMat.emissiveIntensity = 2.6 * k;
      glassMat.color.setScalar(v > 0.05 ? 0.6 : 0.19);
      flameMat.color.setRGB(1.0 * k * 3.0, 0.85 * k * 2.4, 0.55 * k * 1.6);
      flame.visible = v > 0.02;
      flame.scale.y = 0.8 + 0.3 * fl;
      halo.material.opacity = clamp(k * 0.55, 0, 1.2);
      halo.visible = v > 0.01;
      if (pl) pl.intensity = 0.5 * Math.min(power, 2) * Math.min(k, 1.2) * s;
      api.glow = v;
    },
  };
  api.setGlow(1, 0);
  return api;
}

/**
 * Keep `obj` (child of some animated parent, e.g. a hand grip) hanging straight down in world space,
 * with optional pendulum swing angles (rad) about world X and Z. Call every frame after posing.
 */
const _pq = new THREE.Quaternion(), _sq = new THREE.Quaternion(), _e = new THREE.Euler();
export function keepUpright(obj, swingX = 0, swingZ = 0) {
  obj.parent.updateMatrixWorld(true);
  obj.parent.getWorldQuaternion(_pq);
  _sq.setFromEuler(_e.set(swingX, 0, swingZ));
  obj.quaternion.copy(_pq.invert().multiply(_sq));
}
/** Natural pendulum swing angle for time t (pure). */
export const pendulum = (t, amp = 0.08, freq = 0.9, seed = 0) => amp * Math.sin(t * freq * TAU + seed) * (0.8 + 0.2 * Math.sin(t * 0.37 + seed));

/** Broom ~1.5 long, origin at the grip point (1/3 from top). */
export function makeBroom() {
  const g = new THREE.Group();
  const stick = mesh(rbox(0.05, 1.5, 0.05, 0.015), PBR.wood({ color: '#8a6236' })); stick.position.y = -0.25; g.add(stick);
  const bind = mesh(rbox(0.12, 0.08, 0.12, 0.02), mat('#6b3a2a')); bind.position.y = -0.98; g.add(bind);
  const bristles = mesh(new THREE.CylinderGeometry(0.07, 0.2, 0.42, 6), mat('#c9a95a', { roughness: 1 })); bristles.position.y = -1.2; g.add(bristles);
  return g;
}

/** Tall priest staff (~2.4), origin at grip. Gold headpiece with glowing gem. */
export function makeStaff({ gem = 0x9fe8ff } = {}) {
  const g = new THREE.Group();
  const gold = PBR.gold({ color: '#d9a93e', metal: 0.85, rough: 0.3 });
  const shaft = mesh(rbox(0.06, 2.3, 0.06, 0.02), PBR.wood({ color: '#f2eee2', rough: 0.5, bump: 0.5 })); shaft.position.y = -0.55; g.add(shaft);
  const head = new THREE.Group(); head.position.y = 0.68; g.add(head);
  const ring = mesh(new THREE.TorusGeometry(0.16, 0.03, 6, 20), gold); ring.position.y = 0.12; head.add(ring);
  const collar = mesh(rbox(0.12, 0.1, 0.12, 0.02), gold); head.add(collar);
  const gemM = new THREE.MeshStandardMaterial({ color: gem, emissive: gem, emissiveIntensity: 2.2 });
  const gm = mesh(new THREE.OctahedronGeometry(0.08), gemM); gm.position.y = 0.12; head.add(gm);
  const halo = glowSprite(gem, 0.7, 0.8); halo.position.y = 0.12; head.add(halo);
  g.userData.gem = gemM;
  return g;
}

/** Wall/stand torch with flame + light. Returns {group, update(t)} */
export function makeTorch({ light = true, range = 7, seed = 2 } = {}) {
  const g = new THREE.Group();
  const stick = mesh(rbox(0.08, 0.6, 0.08, 0.02), PBR.wood({ color: '#5a3a22' })); stick.position.y = 0.3; g.add(stick);
  const cup = mesh(new THREE.CylinderGeometry(0.12, 0.07, 0.14, 6), iron()); cup.position.y = 0.62; g.add(cup);
  const fm = new THREE.MeshBasicMaterial({ color: new THREE.Color(4, 2, 0.6) });
  const f1 = new THREE.Mesh(new THREE.ConeGeometry(0.1, 0.32, 5), fm); f1.position.y = 0.84; g.add(f1);
  const halo = glowSprite(0xff9a40, 1.8, 0.9); halo.position.y = 0.85; g.add(halo);
  let pl = null;
  if (light) { pl = new THREE.PointLight(0xff9a40, 4, range, 1.6); pl.position.y = 0.9; g.add(pl); }
  return { group: g, update(t) { const k = 0.85 + 0.15 * Math.sin(t * 17 + seed) * Math.sin(t * 7.3 + seed); f1.scale.set(1, k * 1.1, 1); if (pl) pl.intensity = 4 * k; halo.material.opacity = 0.8 * k; } };
}

/** Street lamp post (~3.4 tall) with emissive lamp + halo (no point light by default). */
export function makeStreetLamp({ light = false, range = 8 } = {}) {
  const g = new THREE.Group();
  const ir = iron();
  const post = mesh(rbox(0.12, 3.2, 0.12, 0.03), ir); post.position.y = 1.6; g.add(post);
  const base = mesh(rbox(0.32, 0.3, 0.32, 0.05), ir); base.position.y = 0.15; g.add(base);
  const arm = mesh(rbox(0.6, 0.06, 0.06, 0.02), ir); arm.position.set(0.25, 3.15, 0); g.add(arm);
  const lamp = makeLantern({ light, size: 1.3, range, glowSize: 2.2, seed: 5 });
  lamp.group.position.set(0.5, 3.12, 0); g.add(lamp.group);
  return { group: g, lantern: lamp, update(t) { lamp.setGlow(1, t); } };
}

/**
 * Bunting: flag strings hanging between pairs of points with catenary sag.
 * lines: [[ [x,y,z], [x,y,z] ], ...]. Flags sway gently (update(t)). One InstancedMesh for all flags.
 */
export function makeBunting(lines, { sag = 1.2, spacing = 0.55, colors = ['#e24b4b', '#f2c14e', '#4aa3df', '#5cc26b', '#f08a3c', '#b45fd6', '#f4f0e6'], flagSize = 0.42, seed = 4 } = {}) {
  const g = new THREE.Group();
  const flags = [];
  const ropeM = mat('#3a2e26');
  for (const [a, b] of lines) {
    const A = new THREE.Vector3(...a), B = new THREE.Vector3(...b);
    const len = A.distanceTo(B);
    const n = Math.max(2, Math.floor(len / spacing));
    const pts = [];
    for (let i = 0; i <= 24; i++) {
      const u = i / 24; const p = A.clone().lerp(B, u); p.y -= sag * (len / 10) * 4 * u * (1 - u); pts.push(p);
    }
    const rope = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 24, 0.015, 4), ropeM);
    g.add(rope);
    const dir = B.clone().sub(A).setY(0).normalize();
    for (let i = 1; i < n; i++) {
      const u = i / n; const p = A.clone().lerp(B, u); p.y -= sag * (len / 10) * 4 * u * (1 - u);
      flags.push({ p, yaw: Math.atan2(dir.x, dir.z) + Math.PI / 2, c: colors[(i + flags.length) % colors.length] });
    }
  }
  const tri = new THREE.BufferGeometry();
  const fs = flagSize;
  tri.setAttribute('position', new THREE.Float32BufferAttribute([-fs / 2, 0, 0, fs / 2, 0, 0, 0, -fs * 1.25, 0], 3));
  tri.setAttribute('normal', new THREE.Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
  const im = new THREE.InstancedMesh(tri, new THREE.MeshStandardMaterial({ side: THREE.DoubleSide, roughness: 0.85, emissive: 0x221a10, emissiveIntensity: 0.4 }), flags.length);
  const c = new THREE.Color();
  flags.forEach((f, i) => im.setColorAt(i, c.set(f.c)));
  im.castShadow = false; im.receiveShadow = true;
  g.add(im);
  const dummy = new THREE.Object3D();
  const api = {
    group: g,
    update(t, wind = 1) {
      flags.forEach((f, i) => {
        dummy.position.copy(f.p);
        dummy.rotation.set(0.15 + Math.sin(t * 2.2 + i * 0.7 + seed) * 0.25 * wind, f.yaw, Math.sin(t * 1.7 + i) * 0.05 * wind);
        dummy.updateMatrix(); im.setMatrixAt(i, dummy.matrix);
      });
      im.instanceMatrix.needsUpdate = true;
    },
  };
  api.update(0);
  return api;
}

/** Simple banner (vertical cloth with emblem) hanging from top-centre origin. */
export function makeBanner({ color = '#8e1b2a', emblem = '#e0b44c', w = 1.2, h = 3.2, seed = 1 } = {}) {
  const tex = canvasTex(`banner:${color}:${emblem}`, 128, 320, (g, W, H) => {
    g.fillStyle = color; g.fillRect(0, 0, W, H);
    g.fillStyle = emblem; g.fillRect(0, 0, W, 14); g.fillRect(6, 0, 6, H); g.fillRect(W - 12, 0, 6, H);
    // tree emblem
    g.fillStyle = emblem;
    g.beginPath(); g.arc(W / 2, 120, 36, 0, TAU); g.fill();
    g.fillRect(W / 2 - 7, 140, 14, 70);
    g.fillRect(W / 2 - 34, 205, 68, 10);
    // swallowtail cut
    g.globalCompositeOperation = 'destination-out';
    g.beginPath(); g.moveTo(0, H); g.lineTo(W / 2, H - 40); g.lineTo(W, H); g.fill();
  });
  const g = new THREE.Group();
  const m = new THREE.MeshStandardMaterial({ map: tex, side: THREE.DoubleSide, transparent: true, alphaTest: 0.5, roughness: 0.9 });
  const geo = new THREE.PlaneGeometry(w, h, 1, 6); geo.translate(0, -h / 2, 0);
  const cloth = new THREE.Mesh(geo, m); cloth.castShadow = true; cloth.receiveShadow = true; g.add(cloth);
  const rod = mesh(rbox(w + 0.25, 0.08, 0.08, 0.02), PBR.gold({ color: '#c9a04a', metal: 0.7, rough: 0.35 })); g.add(rod);
  return { group: g, update(t) { cloth.rotation.x = Math.sin(t * 0.9 + seed) * 0.05; } };
}

/** Re-exported for convenience: place a prop in one or both hands (see character.js). */
export { gripProp } from './character.js';

// Ice shatter + dark shaft below the lake (s17). Everything is a pure function of `s` = seconds since
// the split (negative = intact) via a slow-motion clock tau(s).
//
//   const sh = makeShatter(lk, { R: 3.4 });  scene.add(sh.group);
//   per frame: sh.update(s, t)  → shards/chips/light;  sh.fallY(s) = Elin's drop (y offset, m)
import * as THREE from 'three';
import { makeRng, hash, TAU, lerp, clamp, canvasTex, glowTex, smoothstep } from './core.js';
import { holeShape } from './env_lake.js';
import { makeParticles, makeGodRay, glowSprite } from './fx.js';

const G = 9.8;
/** slow-motion clock: a fast initial burst then ~0.5x time */
export const tau = (s) => (s <= 0 ? 0 : s * 0.5 + 0.25 * (1 - Math.exp(-s * 6)));
/** Elin's drop below the ice (negative y), starting a beat after the split */
export const fallY = (s) => { const u = Math.max(0, tau(s) - 0.08); return -0.5 * G * u * u; };

export function makeShatter(lk, { R = 3.4, seed = 5, shaftR = 6, shaftDepth = 220 } = {}) {
  const r = makeRng(hash('shatter' + seed));
  const group = new THREE.Group();
  const K = lk.K;
  lk.setHole(0);

  // ---------------- shards: polar cells inside the hole outline
  const rings = [0, 0.75, 1.55, 2.35, 1.0]; // last = outline (×holeShape)
  const counts = [5, 9, 12, 15];
  const shardTop = new THREE.MeshStandardMaterial({ color: 0x1a335e, roughness: 0.12, metalness: 0.0, emissive: 0x081a3a, emissiveIntensity: 1.0 });
  const edgeM = new THREE.MeshBasicMaterial({ color: new THREE.Color(0.07, 0.16, 0.34) });
  const shards = [];
  const rad = (ring, a) => (ring === 4 ? R * holeShape(a) : rings[ring] * R / 3.4 * (1 + 0.08 * Math.sin(a * 7 + ring)));
  for (let ri = 0; ri < 4; ri++) {
    const n = counts[ri];
    const off = r() * TAU;
    const bounds = []; for (let i = 0; i <= n; i++) bounds.push(off + (i / n) * TAU + (i < n && i > 0 ? (r() - 0.5) * (TAU / n) * 0.4 : 0));
    bounds[n] = bounds[0] + TAU;
    for (let i = 0; i < n; i++) {
      const a0 = bounds[i], a1 = bounds[i + 1];
      const pts = [];
      const inner = ri === 0 ? 0 : ri, outer = ri === 3 ? 4 : ri + 1;
      const steps = Math.max(2, Math.ceil((a1 - a0) / 0.12));
      for (let k = 0; k <= steps; k++) { const a = lerp(a0, a1, k / steps); const rr = rad(outer, a); pts.push([Math.sin(a) * rr, Math.cos(a) * rr]); }
      if (ri === 0) pts.push([0, 0]);
      else for (let k = steps; k >= 0; k--) { const a = lerp(a0, a1, k / steps); const rr = rad(inner, a); pts.push([Math.sin(a) * rr, Math.cos(a) * rr]); }
      let cx = 0, cz = 0; pts.forEach(([x, z]) => { cx += x; cz += z; }); cx /= pts.length; cz /= pts.length;
      const shape = new THREE.Shape(pts.map(([x, z]) => new THREE.Vector2(x - cx, z - cz)));
      const th = 0.32 + r() * 0.12;
      const geo = new THREE.ExtrudeGeometry(shape, { depth: th, bevelEnabled: false });
      geo.rotateX(Math.PI / 2); // shape (x, z) → slab from y=0 down to -th
      const m = new THREE.Mesh(geo, [shardTop, edgeM]);
      m.castShadow = false; m.receiveShadow = true;
      const rc = Math.hypot(cx, cz), ac = Math.atan2(cx, cz);
      const sd = {
        c: new THREE.Vector3(K.x + cx, 0, K.z + cz), rc, ac,
        vy: lerp(0.9, 2.8, (1 - rc / R) * 0.6 + r() * 0.4), vr: 1.4 + r() * 1.6 + (1 - rc / R) * 0.8,
        spin: new THREE.Vector3((r() - 0.5) * 3.2, (r() - 0.5) * 1.5, (r() - 0.5) * 3.2), delay: rc / R * 0.06, gf: 0.35 + r() * 0.3,
      };
      m.position.copy(sd.c);
      group.add(m); shards.push({ m, sd });
    }
  }
  // ---------------- glowing ice skirt around the hole edge (thickness of the sheet)
  {
    const N = 96, pos = [], idx = [];
    for (let i = 0; i <= N; i++) { const a = (i / N) * TAU, rr = R * holeShape(a); const x = K.x + Math.sin(a) * rr, z = K.z + Math.cos(a) * rr; pos.push(x, 0.0, z, x, -0.5, z); }
    for (let i = 0; i < N; i++) { const a = i * 2; idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setIndex(idx);
    var skirtM = new THREE.MeshBasicMaterial({ color: new THREE.Color(0.5, 0.8, 1.4), side: THREE.DoubleSide, transparent: true, opacity: 0.9 });
    group.add(new THREE.Mesh(g, skirtM));
  }
  // ---------------- underside of the ice sheet (seen from below), with the hole cut
  const underM = new THREE.ShaderMaterial({
    side: THREE.DoubleSide, uniforms: { uR: { value: R }, uC: { value: new THREE.Vector2(K.x, K.z) }, uB: { value: 1 } },
    vertexShader: 'varying vec3 vW; void main(){ vW = (modelMatrix*vec4(position,1.0)).xyz; gl_Position = projectionMatrix*viewMatrix*vec4(vW,1.0); }',
    fragmentShader: `uniform float uR, uB; uniform vec2 uC; varying vec3 vW;
      void main(){ vec2 q = vW.xz - uC; float a = atan(q.x, q.y); float h = 1.0 + 0.16*sin(a*5.0+1.3) + 0.09*sin(a*11.0+0.4) + 0.05*sin(a*17.0+2.1);
        float d = length(q) - uR*h; if (d < 0.0) discard;
        vec3 c = vec3(0.012,0.03,0.07) + vec3(0.25,0.5,0.9)*exp(-d/1.6)*uB + vec3(0.04,0.09,0.18)*exp(-d/9.0)*uB;
        gl_FragColor = vec4(c, 1.0); }`,
  });
  const under = new THREE.Mesh(new THREE.PlaneGeometry(120, 120), underM); under.rotation.x = Math.PI / 2; under.position.set(K.x, -0.5, K.z); group.add(under);

  // ---------------- the shaft
  const wallT = canvasTex('xshaftwall', 256, 512, (g, w, h) => {
    const rr = makeRng(77); g.fillStyle = '#0a1830'; g.fillRect(0, 0, w, h);
    for (let i = 0; i < 160; i++) { const x = rr() * w, y = rr() * h, l = 20 + rr() * 140; g.strokeStyle = `rgba(${120 + rr() * 80},${170 + rr() * 60},255,${0.06 + rr() * 0.2})`; g.lineWidth = 1 + rr() * 4; g.beginPath(); g.moveTo(x, y); g.lineTo(x + (rr() - 0.5) * 20, y + l); g.stroke(); }
    for (let i = 0; i < 300; i++) { g.fillStyle = `rgba(200,230,255,${0.2 + rr() * 0.5})`; g.fillRect(rr() * w, rr() * h, 1.5, 1.5); }
  }, { repeat: [5, 18] });
  const wallM = new THREE.MeshStandardMaterial({ map: wallT, color: 0x9fb8e0, roughness: 0.35, metalness: 0.1, side: THREE.BackSide, emissive: 0x081830, emissiveIntensity: 0.6, emissiveMap: wallT });
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(shaftR, shaftR * 0.85, shaftDepth, 28, 30, true), wallM);
  // jagged wall: displace vertices radially
  { const p = shaft.geometry.attributes.position, v = new THREE.Vector3(); for (let i = 0; i < p.count; i++) { v.fromBufferAttribute(p, i); const a = Math.atan2(v.x, v.z); const k = 1 + 0.12 * Math.sin(a * 6 + v.y * 0.3) + 0.08 * Math.sin(a * 13 - v.y * 0.7); p.setXYZ(i, v.x * k, v.y, v.z * k); } shaft.geometry.computeVertexNormals(); }
  shaft.position.set(K.x, -0.5 - shaftDepth / 2, K.z); shaft.receiveShadow = false; group.add(shaft);
  // moonlight pouring down the hole
  const spot = new THREE.SpotLight(0xbcd2ff, 0, 0, 0.55, 0.6, 2); spot.position.set(K.x, 6, K.z); spot.target.position.set(K.x, -60, K.z);
  group.add(spot, spot.target);
  const ray = makeGodRay({ from: [K.x, 1.5, K.z], to: [K.x, -40, K.z], r0: R * 0.8, r1: shaftR * 0.9, color: 0x9fc4ff, intensity: 0.0 });
  group.add(ray.mesh);
  const holeGlow = glowSprite(0xbfd8ff, R * 3.4, 0); holeGlow.position.set(K.x, 1.0, K.z); group.add(holeGlow);
  // gold flash from deep below at the moment of breaking
  const flash = new THREE.Mesh(new THREE.CircleGeometry(R * 1.4, 32), new THREE.MeshBasicMaterial({ color: new THREE.Color(1.4, 0.9, 0.35), transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
  flash.rotation.x = -Math.PI / 2; flash.position.set(K.x, -3.5, K.z); group.add(flash);
  const flashL = new THREE.PointLight(0xffc070, 0, 18, 2); flashL.position.set(K.x, -1.2, K.z); group.add(flashL);

  // ---------------- ice chips burst (CPU positions, pure function of tau)
  const NC = 260, chips = [];
  for (let i = 0; i < NC; i++) {
    const a = r() * TAU, rr = Math.sqrt(r()) * R;
    chips.push({ x: K.x + Math.sin(a) * rr, z: K.z + Math.cos(a) * rr, vx: Math.sin(a) * (0.5 + r() * 2.5), vz: Math.cos(a) * (0.5 + r() * 2.5), vy: 2 + r() * 6 });
  }
  const chipP = makeParticles({ kind: 'static', positions: chips.map((c) => [c.x, 0, c.z]), colors: [0xdfeeff, 0x9fd0ff, 0xffe0a0], size: 0.06, sizeVar: 0.6, intensity: 2.4, core: 0.8, amp: 0 });
  group.add(chipP.points);
  // drifting ice motes in the shaft (static in world → rush upward past a falling camera)
  const motes = makeParticles({ kind: 'dust', count: 900, seed: 13, center: [K.x, -60, K.z], box: [shaftR * 1.6, 120, shaftR * 1.6], colors: [0xcfe4ff, 0x8fb8ff], size: 0.05, amp: 0.3, intensity: 1.8, core: 0.7 });
  group.add(motes.points);
  // speed streaks: thin vertical glints fixed in the shaft — they rush upward past a falling camera
  const NS = 700, sp = [], sc = [];
  for (let i = 0; i < NS; i++) {
    const a = r() * TAU, rr = 0.8 + Math.sqrt(r()) * (shaftR - 1.2), y = -2 - r() * 150, L = 0.5 + r() * 1.4;
    const x = K.x + Math.sin(a) * rr, z = K.z + Math.cos(a) * rr;
    sp.push(x, y, z, x, y + L, z);
    const b = 0.35 + r() * 0.65; sc.push(0.5 * b, 0.75 * b, 1.0 * b, 0, 0, 0);
  }
  const sg = new THREE.BufferGeometry(); sg.setAttribute('position', new THREE.Float32BufferAttribute(sp, 3)); sg.setAttribute('color', new THREE.Float32BufferAttribute(sc, 3));
  const streakM = new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, opacity: 0 });
  const streaks = new THREE.LineSegments(sg, streakM); streaks.frustumCulled = false; group.add(streaks);

  const _q = new THREE.Quaternion(), _e = new THREE.Euler();
  const api = {
    group, shards, spot, ray, flash, underM, wallM, motes, R,
    /** s = seconds since split, t = shot time; light 0..1 overall shaft light (fade to dark) */
    update(s, t, { light = 1 } = {}) {
      const T = tau(s);
      lk.setHole(s >= 0 ? R : 0);
      for (const { m, sd } of shards) {
        m.visible = s >= 0;
        const u = Math.max(0, T - sd.delay);
        const dirx = Math.sin(sd.ac), dirz = Math.cos(sd.ac);
        m.position.set(sd.c.x + dirx * sd.vr * u, sd.vy * u - 0.5 * G * sd.gf * u * u, sd.c.z + dirz * sd.vr * u);
        m.rotation.set(sd.spin.x * u, sd.spin.y * u, sd.spin.z * u);
      }
      const pa = chipP.points.geometry.attributes.position;
      for (let i = 0; i < NC; i++) { const c = chips[i]; pa.setXYZ(i, c.x + c.vx * T, c.vy * T - 0.5 * G * T * T, c.z + c.vz * T); }
      pa.needsUpdate = true;
      chipP.opacity = s < 0 ? 0 : clamp(1.5 - T * 0.4, 0, 1);
      chipP.update(t); motes.update(t);
      const fl = s < 0 ? 0 : Math.exp(-s * 2.2) * smoothstep(0, 0.06, s);
      flash.material.opacity = fl * 0.8; flash.visible = fl > 0.01;
      flashL.intensity = 4 * fl;
      skirtM.color.setRGB(0.22 + 0.8 * fl, 0.4 + 0.5 * fl, 0.8 + 0.1 * fl);
      spot.intensity = 45 * light * smoothstep(0, 0.5, s);
      ray.set(0.14 * light * smoothstep(0, 0.6, s)); ray.update(t);
      holeGlow.material.opacity = 0.5 * light * smoothstep(0, 0.4, s);
      underM.uniforms.uB.value = light;
      motes.opacity = light;
      streakM.opacity = smoothstep(0.6, 1.4, s) * (0.25 + 0.75 * light);
    },
  };
  api.update(-1, 0);
  return api;
}

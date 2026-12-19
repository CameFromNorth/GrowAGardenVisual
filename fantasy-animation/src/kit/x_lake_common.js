// Shared night-landscape pieces for the street (s14) and lake (s15–s17) environments:
// procedural sky dome (gradient, milky way, animated aurora ribbon, moon glow), star field, moon,
// jagged snowy mountains, instanced blocky pines, snow-footprint trails.
// Everything is deterministic (seeded) and animated only as a pure function of t.
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { makeRng, hash, TAU, canvasTex, lerp } from './core.js';
import { makeGlowPoints, glowSprite } from './fx.js';

// ------------------------------------------------------------------ GLSL shared by sky + ice reflection
export const SKY_GLSL = /* glsl */`
uniform float uTime; uniform vec3 uMoonDir; uniform float uAurora; uniform float uMilky; uniform float uSkyBright;
float xh21(vec2 p){ p = fract(p*vec2(123.34,456.21)); p += dot(p,p+45.32); return fract(p.x*p.y); }
float xvn(vec2 p){ vec2 i=floor(p), f=fract(p); vec2 u=f*f*(3.0-2.0*f);
  return mix(mix(xh21(i),xh21(i+vec2(1.0,0.0)),u.x), mix(xh21(i+vec2(0.0,1.0)),xh21(i+vec2(1.0,1.0)),u.x), u.y); }
float xfbm(vec2 p){ float a=0.5, s=0.0; for(int i=0;i<4;i++){ s+=a*xvn(p); p=p*2.03+vec2(1.7,9.2); a*=0.5; } return s; }
// one curtain of aurora; az measured from north (-Z), el = elevation (rad)
vec3 xCurtain(float az, float el, float t, float base0, float amp, float ph, float hgt, float bright){
  float base = base0 + amp*(0.6*sin(az*2.1 + t*0.22 + ph) + 0.3*sin(az*4.7 - t*0.37 + ph*2.0) + 0.12*sin(az*10.3 + t*0.8));
  float h = el - base;
  float c = smoothstep(-0.012, 0.02, h) * exp(-max(h, 0.0)/hgt);
  float rays = 0.25 + 0.75*pow(xvn(vec2(az*34.0 + t*0.5 + ph*7.0, t*0.35 + ph)), 1.5);
  rays *= 0.75 + 0.25*sin(az*85.0 + t*1.3 + xvn(vec2(az*6.0, t*0.25))*7.0);
  float fold = 0.45 + 0.55*pow(0.5 + 0.5*sin(az*2.7 - t*0.3 + ph), 1.5);
  vec3 green = vec3(0.10, 1.0, 0.50), teal = vec3(0.1, 0.8, 0.85), violet = vec3(0.62, 0.22, 1.0);
  vec3 col = mix(green, teal, smoothstep(0.0, 0.05, h));
  col = mix(col, violet, smoothstep(0.04, 0.24, h));
  col += vec3(0.6,1.0,0.7)*smoothstep(0.02,-0.005,h)*c*0.6; // bright lower hem
  return col * c * rays * fold * bright;
}
vec3 xAurora(vec3 d){
  if (uAurora <= 0.0) return vec3(0.0);
  float az = atan(d.x, -d.z);
  float el = asin(clamp(d.y, -1.0, 1.0));
  if (el < -0.02) return vec3(0.0);
  float span = smoothstep(2.1, 1.1, abs(az - 0.15));
  float t = uTime;
  vec3 a = xCurtain(az, el, t, 0.17, 0.07, 0.0, 0.11, 1.15);
  a += xCurtain(az + 0.4, el, t*0.8, 0.33, 0.06, 2.3, 0.09, 0.32);
  return a * span * uAurora * smoothstep(-0.02, 0.06, el);
}
vec3 xSky(vec3 d){
  float y = d.y;
  vec3 top = vec3(0.006,0.012,0.045), mid = vec3(0.025,0.045,0.12), hor = vec3(0.085,0.10,0.20);
  vec3 c = mix(hor, mid, smoothstep(0.0, 0.18, y)); c = mix(c, top, smoothstep(0.18, 0.85, y));
  float m = max(0.0, dot(d, uMoonDir));
  c += vec3(0.18,0.22,0.36)*pow(m, 60.0) + vec3(0.025,0.035,0.065)*pow(m, 8.0);
  // milky way: band around a tilted great circle
  vec3 n = normalize(vec3(0.55, 0.35, 0.76));
  float b = dot(d, n);
  vec3 tang = normalize(cross(n, vec3(0.0,1.0,0.0)));
  float u = atan(dot(d, tang), dot(d, cross(n, tang)));
  float band = exp(-b*b/0.012) * (0.35 + 0.9*xfbm(vec2(u*5.0, b*30.0))) ;
  band *= smoothstep(0.0, 0.25, y);
  c += vec3(0.10,0.10,0.18) * band * uMilky;
  c += xAurora(d);
  return c * uSkyBright;
}
`;

/**
 * Sky dome + stars + moon. opts: { moonDir (Vector3, normalised), aurora (0..), milky (0..), stars, moonSize }
 * Returns { group, uniforms, update(t) }. uniforms are shared with the ice reflection (pass to makeIce).
 */
export function makeNightSky({ moonDir, aurora = 1, milky = 1, stars = 3200, moonSize = 60, skyBright = 1, seed = 1 } = {}) {
  const g = new THREE.Group();
  const uniforms = {
    uTime: { value: 0 }, uMoonDir: { value: moonDir.clone() }, uAurora: { value: aurora }, uMilky: { value: milky }, uSkyBright: { value: skyBright },
  };
  const skyM = new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false, fog: false, uniforms,
    vertexShader: 'varying vec3 vD; void main(){ vD = normalize(position); gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.0); gl_Position.z = gl_Position.w; }',
    fragmentShader: SKY_GLSL + `varying vec3 vD; void main(){ vec3 d = normalize(vD); vec3 c = xSky(d); if (d.y < 0.0) c = vec3(0.085,0.10,0.20)*0.5*uSkyBright; gl_FragColor = vec4(c, 1.0); }`,
  });
  const sky = new THREE.Mesh(new THREE.SphereGeometry(900, 48, 24), skyM); sky.renderOrder = -10; sky.frustumCulled = false; g.add(sky);
  // star field: denser near the milky way, a few bright ones
  const r = makeRng(hash('stars' + seed)), pos = [], sizes = [], cols = [];
  const n = new THREE.Vector3(0.55, 0.35, 0.76).normalize();
  const palette = [0xffffff, 0xcfe0ff, 0xfff0d0, 0xbfd4ff, 0xffe6c8];
  let i = 0;
  while (pos.length < stars && i < stars * 6) {
    i++;
    const th = r() * TAU, y = 0.03 + Math.pow(r(), 0.85) * 0.97, rr = Math.sqrt(1 - y * y);
    const d = new THREE.Vector3(Math.cos(th) * rr, y, Math.sin(th) * rr);
    const near = Math.exp(-Math.pow(d.dot(n), 2) / 0.02);
    if (r() > 0.35 + 0.65 * near) continue;
    pos.push([d.x * 800, d.y * 800, d.z * 800]);
    const big = r() < 0.04;
    sizes.push(big ? 2.2 + r() * 1.4 : 0.7 + r() * 0.9);
    cols.push(palette[Math.floor(r() * palette.length)]);
  }
  const st = makeGlowPoints(pos, { colors: palette, sizes, size: 2.3, intensity: 1.5, flicker: 2.5, seed: 7 + seed, core: 0.9 });
  st.material.fog = false;
  g.add(st.points);
  // moon
  const moonTex = canvasTex('xmoon', 256, 256, (gg, w, h) => {
    const gr = gg.createRadialGradient(w * 0.45, h * 0.42, 10, w / 2, h / 2, w / 2);
    gr.addColorStop(0, '#fffdf2'); gr.addColorStop(0.85, '#e9e6da'); gr.addColorStop(1, '#d6d2c6');
    gg.fillStyle = gr; gg.beginPath(); gg.arc(w / 2, h / 2, w / 2 - 2, 0, TAU); gg.fill();
    const rr2 = makeRng(5); for (let k = 0; k < 16; k++) { gg.fillStyle = `rgba(150,155,160,${0.12 + rr2() * 0.2})`; gg.beginPath(); gg.arc(40 + rr2() * 176, 40 + rr2() * 176, 6 + rr2() * 22, 0, TAU); gg.fill(); }
  });
  const moon = new THREE.Sprite(new THREE.SpriteMaterial({ map: moonTex, color: new THREE.Color(2.0, 2.0, 1.9), fog: false, depthWrite: false }));
  moon.position.copy(moonDir).multiplyScalar(780); moon.scale.setScalar(moonSize); moon.renderOrder = -5; g.add(moon);
  const mg = glowSprite(0x9fb4ff, moonSize * 3.0, 0.12); mg.material.fog = false; mg.position.copy(moon.position); mg.renderOrder = -6; g.add(mg);
  const mg2 = glowSprite(0xcfe0ff, moonSize * 1.6, 0.35); mg2.material.fog = false; mg2.position.copy(moon.position); mg2.renderOrder = -6; g.add(mg2);
  return {
    group: g, uniforms, stars: st, moon, sky,
    update(t) { uniforms.uTime.value = t; st.update(t); },
  };
}

// ------------------------------------------------------------------ mountains
/** Jagged snowy mountain ring. Vertex-coloured (rock / snow by height & slope). */
export function makeMountains({ center = [0, 0], count = 30, rMin = 380, rMax = 650, hMin = 70, hMax = 230, seed = 3, arc = [0, TAU], yBase = -10 } = {}) {
  const r = makeRng(hash('mtn' + seed));
  const geos = [];
  const rock = new THREE.Color('#1a2033'), rock2 = new THREE.Color('#252c44'), snow = new THREE.Color('#c4d0ec');
  for (let i = 0; i < count; i++) {
    const a = lerp(arc[0], arc[1], (i + r() * 0.8) / count);
    const d = lerp(rMin, rMax, r()), h = lerp(hMin, hMax, Math.pow(r(), 1.3)), rad = h * (0.55 + r() * 0.45);
    const geo = new THREE.ConeGeometry(rad, h, 7 + Math.floor(r() * 4), 5).toNonIndexed();
    const p = geo.attributes.position, v = new THREE.Vector3();
    // jitter per *position* so shared corners stay together
    const jit = (x, y, z, k) => (Math.sin(x * 12.9898 + y * 78.233 + z * 37.719 + k + i * 3.1) * 43758.5453) % 1;
    for (let k = 0; k < p.count; k++) {
      v.fromBufferAttribute(p, k);
      const top = v.y > h / 2 - 0.01;
      if (!top) {
        const f = 1 - (v.y + h / 2) / h;
        v.x *= 1 + jit(v.x, v.y, v.z, 1) * 0.35 * f; v.z *= 1 + jit(v.x, v.y, v.z, 2) * 0.35 * f;
        v.y += jit(v.x, v.y, v.z, 3) * h * 0.07;
      } else { v.x += (r() - 0.5) * 0; }
      p.setXYZ(k, v.x, v.y, v.z);
    }
    geo.computeVertexNormals();
    const col = new Float32Array(p.count * 3), nrm = geo.attributes.normal;
    const snowLine = 0.25 + r() * 0.25;
    for (let k = 0; k < p.count; k++) {
      const y01 = (p.getY(k) + h / 2) / h;
      const slopeUp = nrm.getY(k);
      const c = (y01 > snowLine + (1 - slopeUp) * 0.25) ? snow : (k % 3 ? rock : rock2);
      col.set([c.r, c.g, c.b], k * 3);
    }
    geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
    geo.rotateY(r() * TAU);
    geo.translate(center[0] + Math.sin(a) * d, h / 2 + yBase, center[1] - Math.cos(a) * d);
    geos.push(geo);
  }
  const m = new THREE.Mesh(mergeGeometries(geos), new THREE.MeshStandardMaterial({ vertexColors: true, flatShading: true, roughness: 1, emissive: '#0a1024', emissiveIntensity: 0.6 }));
  m.receiveShadow = false; m.castShadow = false;
  return m;
}

// ------------------------------------------------------------------ pines
function pineGeometry(tiers = 4, snowy = true) {
  const parts = [];
  const dark = new THREE.Color('#0b1a1d'), dark2 = new THREE.Color('#102528'), snowC = new THREE.Color('#aebcd8'), bark = new THREE.Color('#2a1c16');
  const trunk = new THREE.BoxGeometry(0.35, 1.4, 0.35); trunk.translate(0, 0.7, 0);
  const tc = new Float32Array(trunk.attributes.position.count * 3); for (let k = 0; k < tc.length / 3; k++) tc.set([bark.r, bark.g, bark.b], k * 3);
  trunk.setAttribute('color', new THREE.BufferAttribute(tc, 3));
  parts.push(trunk.toNonIndexed());
  let y = 0.9;
  for (let i = 0; i < tiers; i++) {
    const f = 1 - i / tiers;
    const rad = 0.6 + 1.5 * f, hh = 1.5 + 0.6 * f;
    const cone = new THREE.ConeGeometry(rad, hh, 4, 2).toNonIndexed();
    cone.rotateY(Math.PI / 4 + i * 0.35);
    cone.translate(0, y + hh / 2, 0);
    const p = cone.attributes.position, col = new Float32Array(p.count * 3);
    for (let k = 0; k < p.count; k++) {
      const yy = (p.getY(k) - y) / hh; // 0 bottom .. 1 apex
      const c = snowy && yy > 0.45 ? snowC : (i % 2 ? dark : dark2);
      col.set([c.r, c.g, c.b], k * 3);
    }
    cone.setAttribute('color', new THREE.BufferAttribute(col, 3));
    parts.push(cone);
    y += hh * 0.55;
  }
  const g = mergeGeometries(parts);
  g.computeVertexNormals();
  return g;
}
/**
 * Instanced blocky pines. items: [[x, z, scale, rotY, y?], ...]. ~5.5 m tall at scale 1.
 */
export function makePines(items, { snowy = true, castShadow = false } = {}) {
  const geo = pineGeometry(4, snowy);
  const m = new THREE.MeshStandardMaterial({ vertexColors: true, flatShading: true, roughness: 0.95, emissive: '#050b14', emissiveIntensity: 1 });
  const im = new THREE.InstancedMesh(geo, m, items.length);
  const d = new THREE.Object3D();
  items.forEach(([x, z, s, ry, y = 0], i) => { d.position.set(x, y, z); d.rotation.set(0, ry, 0); d.scale.set(s, s * (0.9 + ((i * 7919) % 13) / 40), s); d.updateMatrix(); im.setMatrixAt(i, d.matrix); });
  im.castShadow = castShadow; im.receiveShadow = false;
  im.frustumCulled = false;
  return im;
}

// ------------------------------------------------------------------ footprints
/**
 * Footprint trail. steps: [{x, z, yaw}] in the order they were made. Reveal the first n with setCount(n),
 * or use revealUntil(fn) helpers in env modules. y = ground height.
 */
export function makeFootprints(steps, { y = 0.012, color = '#6f7fa3', size = 0.13, opacity = 0.85 } = {}) {
  const geo = new THREE.CircleGeometry(1, 10); geo.rotateX(-Math.PI / 2);
  const m = new THREE.MeshStandardMaterial({ color, roughness: 1, transparent: true, opacity, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });
  const im = new THREE.InstancedMesh(geo, m, steps.length);
  const d = new THREE.Object3D();
  steps.forEach((s, i) => { d.position.set(s.x, y, s.z); d.rotation.set(0, s.yaw, 0); d.scale.set(size * 0.75, 1, size * 1.45); d.updateMatrix(); im.setMatrixAt(i, d.matrix); });
  im.receiveShadow = true; im.renderOrder = 1; im.frustumCulled = false;
  return { mesh: im, steps, setCount(n) { im.count = Math.max(0, Math.min(steps.length, Math.floor(n))); } };
}
/** Alternating left/right step positions along a path fn(u)->{x,z} sampled every `stride` metres. */
export function stepsAlong(pathFn, u0, u1, { stride = 0.75, gauge = 0.13, samples = 400 } = {}) {
  const pts = [];
  for (let i = 0; i <= samples; i++) { const p = pathFn(lerp(u0, u1, i / samples)); pts.push(p); }
  const out = []; let acc = 0, side = 1;
  for (let i = 1; i < pts.length; i++) {
    const a = pts[i - 1], b = pts[i]; const seg = Math.hypot(b.x - a.x, b.z - a.z);
    acc += seg;
    if (acc >= stride) {
      acc -= stride;
      const yaw = Math.atan2(b.x - a.x, b.z - a.z);
      const nx = Math.cos(yaw), nz = -Math.sin(yaw); // right-hand normal
      out.push({ x: b.x + nx * gauge * side, z: b.z + nz * gauge * side, yaw, u: lerp(u0, u1, i / samples) });
      side = -side;
    }
  }
  return out;
}

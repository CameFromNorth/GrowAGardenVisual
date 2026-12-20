// Stateless FX: GPU particle fields driven only by uTime, glow points/sprites,
// god-ray cones, lightning bolts, camera shake. All pure functions of time.
import * as THREE from 'three';
import { makeRng, hash, glowTex, noise1, TAU, clamp } from './core.js';
export { ease, tween, keyframes, subCut, spring, lerp, clamp, smoothstep, wobble, noise1 } from './core.js';

// Pixel scale for world-sized points. main.js sets this every frame (height * proj[1][1] / 2).
export const fxUniforms = { uPixelScale: { value: 1000 }, uRenderScale: { value: 1 } };

const KIND = { firefly: 0, snow: 1, ember: 2, dust: 3, sparkle: 4, static: 5, rise: 6 };

const VERT = /* glsl */`
uniform float uTime; uniform float uPixelScale; uniform float uSize; uniform float uKind;
uniform vec3 uBox; uniform float uSpeed; uniform float uAmp;
attribute vec4 aSeed; attribute vec3 aColor; attribute float aSize;
varying vec3 vColor; varying float vAlpha;
void main(){
  vec3 p = position; float a = 1.0; float t = uTime;
  float ph = aSeed.x * 6.2831;
  if (uKind < 0.5) { // firefly: lissajous drift + blink
    p += vec3(sin(t*(0.35+aSeed.y*0.4)+ph), sin(t*(0.5+aSeed.z*0.5)+ph*1.7)*0.6, cos(t*(0.3+aSeed.w*0.4)+ph*0.7)) * uAmp;
    a = 0.25 + 0.75*pow(0.5+0.5*sin(t*(1.2+aSeed.z*2.0)+ph*3.0), 2.0);
  } else if (uKind < 1.5) { // snow: fall + wrap in box height
    float h = uBox.y; float y = mod(-t*uSpeed*(0.7+aSeed.y*0.6) - aSeed.x*h, h);
    p.y = y - h*0.5;
    p.x += sin(t*(0.6+aSeed.z)+ph)*0.35*uAmp; p.z += cos(t*(0.5+aSeed.w)+ph)*0.35*uAmp;
    a = smoothstep(0.0, 0.08*h, y) * smoothstep(h, h*0.9, y);
  } else if (uKind < 2.5) { // ember: rise + fade
    float h = uBox.y; float life = fract(t*uSpeed*(0.6+aSeed.y*0.8)/h + aSeed.x);
    p.y += life*h; p.x += sin(t*2.0+ph)*0.25*uAmp*life + (aSeed.z-0.5)*life*uAmp; p.z += cos(t*1.7+ph)*0.25*uAmp*life;
    a = smoothstep(0.0,0.1,life)*(1.0-life)*(0.6+0.4*sin(t*14.0+ph*5.0));
  } else if (uKind < 3.5) { // dust motes: slow drift, soft
    p += vec3(sin(t*0.13*(1.0+aSeed.y)+ph), sin(t*0.09*(1.0+aSeed.z)+ph*2.0), cos(t*0.11*(1.0+aSeed.w)+ph))*uAmp;
    a = 0.5+0.5*sin(t*0.7+ph*2.0);
  } else if (uKind < 4.5) { // sparkle: twinkle in place, slight rise
    p.y += sin(t*0.5+ph)*0.1*uAmp;
    a = pow(max(0.0, sin(t*(2.0+aSeed.y*4.0)+ph*4.0)), 6.0);
  } else if (uKind < 5.5) { // static glow with slight flicker
    a = 0.92 + 0.08*sin(t*(7.0+aSeed.y*5.0)+ph) * uAmp;
  } else { // rise: magical motes drifting upward and fading (wrap)
    float h = uBox.y; float life = fract(t*uSpeed*(0.5+aSeed.y)/h + aSeed.x);
    p.y += life*h; p.x += sin(t*0.8+ph)*uAmp; p.z += cos(t*0.7+ph)*uAmp;
    a = sin(life*3.14159);
  }
  vec4 mv = modelViewMatrix * vec4(p,1.0);
  gl_Position = projectionMatrix * mv;
  gl_PointSize = clamp(uSize * aSize * uPixelScale / max(0.01, -mv.z), 0.0, 256.0);
  vColor = aColor; vAlpha = a;
}`;
const FRAG = /* glsl */`
uniform float uOpacity; uniform float uIntensity; uniform float uCore;
varying vec3 vColor; varying float vAlpha;
void main(){
  vec2 c = gl_PointCoord - 0.5; float d = length(c)*2.0;
  float glow = exp(-d*d*4.0);
  float core = smoothstep(0.35, 0.0, d) * uCore;
  float a = (glow*0.7 + core) * vAlpha * uOpacity;
  if (a < 0.003) discard;
  gl_FragColor = vec4(vColor * uIntensity * (glow*0.7+core*1.6), a);
}`;

/**
 * Stateless particle field.
 * opts: { kind:'firefly'|'snow'|'ember'|'dust'|'sparkle'|'rise'|'static', count, seed,
 *   center:[x,y,z], box:[sx,sy,sz] (spawn extents), colors:[hex...], size (world units),
 *   sizeVar, speed, amp, opacity, intensity (HDR multiplier, >1 blooms), core (0..1 hard core),
 *   positions: optional explicit Float32Array/array of [x,y,z] }
 * Returns { points, update(t) } – call update(tSeconds) each frame (pure).
 */
export function makeParticles(opts = {}) {
  const o = { kind: 'firefly', count: 200, seed: 1, center: [0, 0, 0], box: [10, 5, 10], colors: [0xffd27a], size: 0.15, sizeVar: 0.5,
    speed: 1, amp: 1, opacity: 1, intensity: 2.5, core: 0.6, ...opts };
  const r = makeRng(hash('pf' + o.seed + o.kind));
  const n = o.positions ? o.positions.length : o.count;
  const pos = new Float32Array(n * 3), seed = new Float32Array(n * 4), col = new Float32Array(n * 3), sz = new Float32Array(n);
  const c = new THREE.Color();
  for (let i = 0; i < n; i++) {
    if (o.positions) { const P = o.positions[i]; pos.set([P[0], P[1], P[2]], i * 3); }
    else {
      pos[i * 3] = o.center[0] + (r() - 0.5) * o.box[0];
      pos[i * 3 + 1] = o.center[1] + (o.kind === 'snow' ? r() * o.box[1] : (o.kind === 'ember' || o.kind === 'rise') ? 0 : (r() - 0.5) * o.box[1]);
      pos[i * 3 + 2] = o.center[2] + (r() - 0.5) * o.box[2];
    }
    seed.set([r(), r(), r(), r()], i * 4);
    c.set(o.colors[Math.floor(r() * o.colors.length)]);
    if (o.perColor) c.set(o.perColor[i]);
    col.set([c.r, c.g, c.b], i * 3);
    sz[i] = o.sizes ? o.sizes[i] : 1 + (r() - 0.5) * 2 * o.sizeVar;
  }
  if (o.kind === 'snow') for (let i = 0; i < n; i++) pos[i * 3 + 1] = 0; // y handled in shader (points.position.y = center.y)
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('aSeed', new THREE.BufferAttribute(seed, 4));
  g.setAttribute('aColor', new THREE.BufferAttribute(col, 3));
  g.setAttribute('aSize', new THREE.BufferAttribute(sz, 1));
  const m = new THREE.ShaderMaterial({
    vertexShader: VERT, fragmentShader: FRAG, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    uniforms: {
      uTime: { value: 0 }, uPixelScale: fxUniforms.uPixelScale, uSize: { value: o.size }, uKind: { value: KIND[o.kind] ?? 0 },
      uBox: { value: new THREE.Vector3(...o.box) }, uSpeed: { value: o.speed }, uAmp: { value: o.amp },
      uOpacity: { value: o.opacity }, uIntensity: { value: o.intensity }, uCore: { value: o.core },
    },
  });
  const points = new THREE.Points(g, m);
  points.frustumCulled = false;
  if (o.kind === 'snow') points.position.y = o.center[1];
  points.renderOrder = 10;
  return {
    points, material: m,
    update(t) { m.uniforms.uTime.value = t; },
    set opacity(v) { m.uniforms.uOpacity.value = v; },
    set intensity(v) { m.uniforms.uIntensity.value = v; },
  };
}

/** Static glow points (e.g. distant lamp halos). positions [[x,y,z]], colors hex or array, sizes world units. */
export function makeGlowPoints(positions, { colors = [0xffc070], sizes, size = 1, intensity = 2, flicker = 1, seed = 3, core = 0.3, opacity = 1 } = {}) {
  return makeParticles({ kind: 'static', positions, colors, sizes, size, intensity, amp: flicker, seed, core, opacity, sizeVar: 0 });
}

/** Additive glow sprite at a point (scale = world size). */
export function glowSprite(color = 0xffc070, scale = 1, opacity = 1) {
  const m = new THREE.SpriteMaterial({ map: glowTex(), color, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, opacity });
  const s = new THREE.Sprite(m); s.scale.setScalar(scale); s.renderOrder = 11;
  return s;
}

/**
 * Volumetric-looking light shaft (god ray). Cone from `from` (narrow top) to `to` (wide end).
 * Returns { mesh, set(intensity) }.
 */
export function makeGodRay({ from = [0, 10, 0], to = [0, 0, 0], r0 = 0.5, r1 = 3, color = 0xffe0a0, intensity = 0.35, seed = 1 } = {}) {
  const a = new THREE.Vector3(...from), b = new THREE.Vector3(...to);
  const len = a.distanceTo(b);
  const geo = new THREE.CylinderGeometry(r0, r1, len, 24, 1, true);
  geo.translate(0, -len / 2, 0);
  const mtl = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
    uniforms: { uColor: { value: new THREE.Color(color) }, uI: { value: intensity }, uLen: { value: len }, uTime: { value: 0 } },
    vertexShader: `varying float vY; varying vec3 vN; varying vec3 vV; varying vec2 vUv;
      void main(){ vY = position.y; vUv = uv; vec4 mv = modelViewMatrix*vec4(position,1.0); vN = normalize(normalMatrix*normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix*mv; }`,
    fragmentShader: `uniform vec3 uColor; uniform float uI; uniform float uLen; uniform float uTime; varying float vY; varying vec3 vN; varying vec3 vV; varying vec2 vUv;
      void main(){ float along = clamp(-vY/uLen,0.0,1.0); float edge = pow(abs(dot(vN,vV)),1.5);
        float stripes = 0.75+0.25*sin(vUv.x*40.0 + uTime*0.3)*sin(vUv.x*17.0 - uTime*0.2);
        float a = edge * smoothstep(0.0,0.15,along) * (1.0-along) * uI * stripes;
        gl_FragColor = vec4(uColor*a, a); }`,
  });
  const mesh = new THREE.Mesh(geo, mtl);
  mesh.position.copy(a);
  const dir = b.clone().sub(a).normalize();
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), dir);
  mesh.renderOrder = 9;
  return { mesh, set(i) { mtl.uniforms.uI.value = i; }, update(t) { mtl.uniforms.uTime.value = t; } };
}

/**
 * Lightning bolt between two points; deterministic per seed. Thin emissive boxes.
 * Returns { group, update(t, strength) } – strength 0..1; flicker built-in.
 */
export function makeLightning(from, to, { seed = 1, segments = 14, jag = 0.18, branches = 3, width = 0.06, color = 0xbfe0ff, intensity = 6 } = {}) {
  const r = makeRng(hash('bolt' + seed));
  const group = new THREE.Group();
  const m = new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(intensity), transparent: true, blending: THREE.AdditiveBlending, depthWrite: false });
  const A = new THREE.Vector3(...from), B = new THREE.Vector3(...to);
  const unit = new THREE.BoxGeometry(1, 1, 1);
  function bolt(a, b, segs, w, depth) {
    const len = a.distanceTo(b);
    let prev = a.clone();
    for (let i = 1; i <= segs; i++) {
      const p = a.clone().lerp(b, i / segs);
      if (i < segs) p.add(new THREE.Vector3((r() - 0.5), (r() - 0.5), (r() - 0.5)).multiplyScalar(len * jag));
      const seg = new THREE.Mesh(unit, m);
      const mid = prev.clone().add(p).multiplyScalar(0.5);
      seg.position.copy(mid);
      seg.scale.set(w, prev.distanceTo(p), w);
      seg.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), p.clone().sub(prev).normalize());
      group.add(seg);
      if (depth > 0 && r() < branches / segs) {
        const dir = p.clone().sub(prev).normalize().add(new THREE.Vector3(r() - 0.5, r() - 0.5, r() - 0.5).multiplyScalar(1.4)).normalize();
        bolt(p, p.clone().add(dir.multiplyScalar(len * 0.3)), Math.max(3, segs >> 1), w * 0.6, depth - 1);
      }
      prev = p;
    }
  }
  bolt(A, B, segments, width, 1);
  return {
    group,
    update(t, strength = 1) {
      const f = strength * (0.55 + 0.45 * Math.abs(Math.sin(t * 61 + seed)));
      m.opacity = clamp(f); group.visible = f > 0.02;
    },
  };
}

/** Camera shake offsets {x,y,z,roll} for time t; amp in world units. Pure. */
export function shake(t, amp = 0.05, freq = 8, seed = 1) {
  return {
    x: noise1(t * freq, seed) * amp, y: noise1(t * freq, seed + 1) * amp, z: noise1(t * freq, seed + 2) * amp * 0.5,
    roll: noise1(t * freq * 0.7, seed + 3) * amp * 0.25,
  };
}
/** Add a handheld-style drift to a camera position (small, smooth). */
export function handheld(t, amp = 0.03, seed = 7) {
  return new THREE.Vector3(noise1(t * 0.6, seed) * amp, noise1(t * 0.5, seed + 1) * amp, noise1(t * 0.4, seed + 2) * amp);
}

/** Expanding ground shockwave ring (additive). update(p 0..1). */
export function makeRing(color = 0xffc070, { radius = 3, width = 0.4, intensity = 3 } = {}) {
  const geo = new THREE.RingGeometry(0.8, 1, 64);
  geo.rotateX(-Math.PI / 2);
  const m = new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(intensity), transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide });
  const mesh = new THREE.Mesh(geo, m);
  return { mesh, update(p) { mesh.scale.setScalar(0.01 + p * radius); m.opacity = (1 - p) * (p > 0 ? 1 : 0); mesh.visible = p > 0 && p < 1; } };
}

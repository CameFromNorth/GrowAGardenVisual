// Weather / "visible air": snowfall with lens bokeh, breath vapour, lamp haze cones, ground mist, chimney smoke,
// dust motes. Stateless and deterministic: every update is a pure function of (t, camera).
// All sprites are depth-tested, never write depth, and stay ≤ ~1.0 in linear HDR so bloom can't blow them up
// (haze cones use additive blending with a hard intensity cap).
import * as THREE from 'three';
import { makeRng, hash, canvasTex, clamp } from './core.js';
import { fxUniforms, makeParticles } from './fx.js';
import { cocScale, DOF_DEFAULTS } from './post.js';

// ------------------------------------------------------------------ shared: per-sprite depth of field
// Points shaders get uFocus / uCocK / uCocMax (output px) so out-of-focus flakes become soft discs themselves
// (the screen-space DOF can't do it: sprites don't write depth).
function dofUniforms() { return { uFocus: { value: 5 }, uCocK: { value: 0 }, uCocMax: { value: 26 }, uDead: { value: 1.0 }, uBand: { value: 0.2 } }; }
function bindDof(obj, ctx, uniforms) {
  obj.onBeforeRender = (renderer, scene, camera) => {
    const d = ctx.post && ctx.post.dof;
    const focus = d ? (d.focus ?? camera.userData?.focus) : undefined;
    const H = ctx.H || 1920, sc = H / 1920;
    if (d && focus > 0 && camera.isPerspectiveCamera && d.enabled !== false) {
      uniforms.uFocus.value = focus; uniforms.uCocK.value = cocScale(camera, focus, H, { ...DOF_DEFAULTS, ...d });
      uniforms.uCocMax.value = (d.maxBlur ?? 26) * sc * 1.6; uniforms.uDead.value = (d.deadZone ?? 1) * sc; uniforms.uBand.value = d.range ?? 0.25;
    } else uniforms.uCocK.value = 0;
  };
}
const DOF_VERT = /* glsl */`
  uniform float uFocus, uCocK, uCocMax, uDead, uBand;
  // returns coc radius in px for view depth z (unsigned; near side may be large)
  float spriteCoc(float z){ float zf = clamp(z, uFocus * (1.0 - uBand), uFocus * (1.0 + uBand));
    float c = abs(uCocK * (z - zf) / max(z, 0.01)); return clamp(c - uDead, 0.0, uCocMax); }`;

// ------------------------------------------------------------------ snowfall
const SNOW_VERT = /* glsl */`
  uniform float uTime, uPixelScale, uSize, uSpeed; uniform vec3 uVol, uCenter; uniform vec2 uWind; uniform float uSway;
  attribute vec4 aSeed; varying float vAlpha; varying float vSoft;
  ${DOF_VERT}
  void main(){
    float sp = uSpeed * (0.75 + 0.5 * aSeed.y);
    vec3 p = position * uVol;                                   // position in [-0.5,0.5]^3 * volume
    p.y -= uTime * sp;
    p.xz += uWind * uTime * (0.8 + 0.4 * aSeed.z);
    float ph = aSeed.x * 6.2831;
    p.x += sin(uTime * (0.7 + aSeed.z) + ph) * uSway; p.z += cos(uTime * (0.6 + aSeed.w) + ph * 1.3) * uSway;
    // wrap into the volume around uCenter (world-stable flakes, volume follows the camera)
    vec3 rel = p - uCenter;
    rel = mod(rel + 0.5 * uVol, uVol) - 0.5 * uVol;
    vec3 w = uCenter + rel;
    vec4 mv = viewMatrix * vec4(w, 1.0);
    gl_Position = projectionMatrix * mv;
    float z = max(0.05, -mv.z);
    float base = uSize * (0.6 + 0.8 * aSeed.w) * uPixelScale / z;   // px diameter in focus
    float coc = spriteCoc(z) * 2.0;                                  // px diameter of blur disc
    float s = max(base, 1.2) + coc;
    gl_PointSize = min(s, 220.0);
    // energy-ish conservation: big blurry flakes get faint, but keep a readable floor (bokeh)
    float e = (max(base, 1.2) * max(base, 1.2)) / (s * s);
    vAlpha = clamp(pow(e, 0.7), 0.05, 1.0);
    vAlpha *= smoothstep(0.5 * uVol.y, 0.38 * uVol.y, abs(rel.y)) * smoothstep(0.5 * uVol.x, 0.4 * uVol.x, abs(rel.x)) * smoothstep(0.5 * uVol.z, 0.4 * uVol.z, abs(rel.z));
    vAlpha *= smoothstep(0.12, 0.45, z);                             // don't paint on the lens
    vSoft = clamp(coc / max(s, 1.0), 0.0, 1.0);                      // 0 = crisp flake, 1 = bokeh disc
  }`;
const SNOW_FRAG = /* glsl */`
  uniform vec3 uColor; uniform float uOpacity; varying float vAlpha; varying float vSoft;
  void main(){
    float d = length(gl_PointCoord - 0.5) * 2.0;
    float crisp = 1.0 - smoothstep(0.25, 1.0, d);                                // soft round flake
    float disc = (1.0 - smoothstep(0.82, 1.0, d)) * (0.75 + 0.25 * smoothstep(0.4, 0.95, d)); // bokeh disc, slight rim
    float a = mix(crisp, disc, vSoft) * vAlpha * uOpacity;
    if (a < 0.004) discard;
    gl_FragColor = vec4(uColor, a);
  }`;

function snowLayer(ctx, { count, seed, vol, size, speed, wind, sway, color, opacity }) {
  const r = makeRng(hash('snow' + seed));
  const pos = new Float32Array(count * 3), sd = new Float32Array(count * 4);
  for (let i = 0; i < count; i++) { pos.set([r() - 0.5, r() - 0.5, r() - 0.5], i * 3); sd.set([r(), r(), r(), r()], i * 4); }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('aSeed', new THREE.BufferAttribute(sd, 4));
  const u = {
    uTime: { value: 0 }, uPixelScale: fxUniforms.uPixelScale, uSize: { value: size }, uSpeed: { value: speed }, uVol: { value: new THREE.Vector3(...vol) },
    uCenter: { value: new THREE.Vector3() }, uWind: { value: new THREE.Vector2(...wind) }, uSway: { value: sway },
    uColor: { value: new THREE.Color(color) }, uOpacity: { value: opacity }, ...dofUniforms(),
  };
  const m = new THREE.ShaderMaterial({ uniforms: u, vertexShader: SNOW_VERT, fragmentShader: SNOW_FRAG, transparent: true, depthWrite: false, depthTest: true });
  const pts = new THREE.Points(g, m); pts.frustumCulled = false; pts.renderOrder = 12;
  bindDof(pts, ctx, u);
  return { pts, u };
}

/**
 * snowfall(ctx, { volume=[16,10,22], center, density=1, wind=[0.25,0.05], size=0.028, speed=0.75, nearFlakes=24,
 *   color='#e4ecff', opacity=0.9, seed=1, ahead })
 * → { object, update(t, camera), set opacity(v) }
 * Flakes are world-stable and wrap inside a box that follows the camera (centred `ahead` m in front of it;
 * default volume[2]*0.42). Pass `center` ([x,y,z]) to pin the box in the world instead. A second sparse layer of big
 * flakes sits 0.4–2.5 m from the lens — under DOF they become soft bokeh discs. Count ≈ 1400 × density.
 */
export function snowfall(ctx, o = {}) {
  const vol = o.volume || [16, 10, 22], density = o.density ?? 1, seed = o.seed ?? 1;
  const color = o.color || '#e4ecff', opacity = o.opacity ?? 0.9, wind = o.wind || [0.25, 0.05];
  const object = new THREE.Group(); object.name = 'snowfall';
  const main = snowLayer(ctx, { count: Math.round(1400 * density), seed, vol, size: o.size ?? 0.028, speed: o.speed ?? 0.75, wind, sway: 0.25, color, opacity });
  const fine = snowLayer(ctx, { count: Math.round(1600 * density), seed: seed + 7, vol: [vol[0] * 1.6, vol[1] * 1.2, vol[2] * 1.8], size: (o.size ?? 0.028) * 0.6, speed: (o.speed ?? 0.75) * 0.8, wind, sway: 0.2, color, opacity: opacity * 0.6 });
  const nearN = o.nearFlakes ?? 16;
  const nearVol = [2.6, 2.6, 2.1];
  const near = nearN > 0 ? snowLayer(ctx, { count: nearN, seed: seed + 13, vol: nearVol, size: (o.size ?? 0.028) * 0.9, speed: (o.speed ?? 0.75) * 0.55, wind, sway: 0.12, color, opacity: opacity * 0.85 }) : null;
  object.add(main.pts, fine.pts); if (near) object.add(near.pts);
  const fwd = new THREE.Vector3();
  const api = {
    object,
    update(t, camera) {
      for (const L of [main, fine, near]) if (L) L.u.uTime.value = t;
      if (camera) {
        camera.updateMatrixWorld(); camera.getWorldDirection(fwd);
        const c = o.center ? new THREE.Vector3(...o.center) : camera.position.clone().addScaledVector(fwd, o.ahead ?? vol[2] * 0.42);
        main.u.uCenter.value.copy(c); fine.u.uCenter.value.copy(o.center ? c : camera.position.clone().addScaledVector(fwd, vol[2] * 0.8));
        if (near) near.u.uCenter.value.copy(camera.position).addScaledVector(fwd, 1.45);
      }
    },
    set opacity(v) { main.u.uOpacity.value = v * opacity; fine.u.uOpacity.value = v * opacity * 0.6; if (near) near.u.uOpacity.value = v * opacity * 0.85; },
  };
  return api;
}

// ------------------------------------------------------------------ soft puff sprites (breath, smoke, mist)
const PUFF_VERT = /* glsl */`
  uniform float uPixelScale; attribute float aSize; attribute float aAlpha; attribute float aRot;
  varying float vAlpha; varying float vSoft; varying float vRot;
  ${DOF_VERT}
  void main(){
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    float z = max(0.05, -mv.z);
    float base = aSize * uPixelScale / z, coc = spriteCoc(z) * 2.0;
    gl_PointSize = min(base + coc, 400.0);
    vAlpha = aAlpha * clamp(base * base / ((base + coc) * (base + coc)), 0.15, 1.0) * smoothstep(0.1, 0.4, z);
    vRot = aRot;
  }`;
const PUFF_FRAG = /* glsl */`
  uniform vec3 uColor; uniform float uOpacity; uniform sampler2D tPuff; varying float vAlpha; varying float vRot;
  void main(){
    vec2 c = gl_PointCoord - 0.5; float s = sin(vRot), co = cos(vRot);
    vec2 q = vec2(co * c.x - s * c.y, s * c.x + co * c.y) + 0.5;
    float a = texture2D(tPuff, q).r * vAlpha * uOpacity;
    if (a < 0.003) discard;
    gl_FragColor = vec4(uColor, a);
  }`;
function puffTex() { // soft cloudy blob (cached)
  return canvasTex('weather:puff', 128, 128, (g, w, h) => {
    const r = makeRng(77);
    g.fillStyle = '#000'; g.fillRect(0, 0, w, h);
    g.globalCompositeOperation = 'lighter';
    for (let i = 0; i < 26; i++) {
      const a = r() * Math.PI * 2, d = r() * 26, x = w / 2 + Math.cos(a) * d, y = h / 2 + Math.sin(a) * d, rr = 18 + r() * 26;
      const gr = g.createRadialGradient(x, y, 0, x, y, rr);
      gr.addColorStop(0, 'rgba(255,255,255,0.16)'); gr.addColorStop(1, 'rgba(255,255,255,0)');
      g.fillStyle = gr; g.fillRect(0, 0, w, h);
    }
    // fade the square's edge to zero
    g.globalCompositeOperation = 'destination-in';
    const e = g.createRadialGradient(w / 2, h / 2, w * 0.25, w / 2, h / 2, w / 2);
    e.addColorStop(0, 'rgba(0,0,0,1)'); e.addColorStop(1, 'rgba(0,0,0,0)'); g.fillStyle = e; g.fillRect(0, 0, w, h);
  }, { srgb: false });
}
function puffPoints(ctx, n, { color, opacity, blending = THREE.NormalBlending }) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
  g.setAttribute('aSize', new THREE.BufferAttribute(new Float32Array(n), 1));
  g.setAttribute('aAlpha', new THREE.BufferAttribute(new Float32Array(n), 1));
  g.setAttribute('aRot', new THREE.BufferAttribute(new Float32Array(n), 1));
  const u = { uPixelScale: fxUniforms.uPixelScale, uColor: { value: new THREE.Color(color) }, uOpacity: { value: opacity }, tPuff: { value: puffTex() }, ...dofUniforms() };
  const m = new THREE.ShaderMaterial({ uniforms: u, vertexShader: PUFF_VERT, fragmentShader: PUFF_FRAG, transparent: true, depthWrite: false, blending });
  const pts = new THREE.Points(g, m); pts.frustumCulled = false; pts.renderOrder = 11;
  bindDof(pts, ctx, u);
  const A = g.attributes;
  return {
    pts, u,
    set(i, p, size, alpha, rot) { A.position.setXYZ(i, p.x, p.y, p.z); A.aSize.setX(i, size); A.aAlpha.setX(i, alpha); A.aRot.setX(i, rot); },
    commit() { A.position.needsUpdate = A.aSize.needsUpdate = A.aAlpha.needsUpdate = A.aRot.needsUpdate = true; },
  };
}

/**
 * breath(ctx, { rate=0.28 breaths/s, seed, color='#dfe8ff', opacity=0.3, size=0.07, strength=1 })
 * → { object (add to the SCENE, not the head), update(t, anchor, forward?) }
 * anchor: a character (uses faceWorld()/head) or a world Vector3 at the mouth; forward: world direction (optional,
 * defaults to the character's facing). Puffs are emitted on a fixed schedule (pure in t) and drift/expand/fade.
 */
export function breath(ctx, o = {}) {
  const rate = o.rate ?? 0.28, seed = o.seed ?? 1, PER = 7, KEEP = 3; // last 3 exhalations visible
  const P = puffPoints(ctx, PER * KEEP, { color: o.color || '#dfe8ff', opacity: o.opacity ?? 0.5 });
  const mouth = new THREE.Vector3(), fw = new THREE.Vector3(), tmp = new THREE.Vector3(), q = new THREE.Quaternion();
  const size = o.size ?? 0.09, str = o.strength ?? 1;
  return {
    object: P.pts,
    update(t, anchor, forward) {
      if (anchor && anchor.isVector3) mouth.copy(anchor);
      else if (anchor) {
        const head = anchor.head || anchor.root; anchor.root?.updateMatrixWorld(true);
        head.localToWorld(mouth.set(0, -0.13, 0.36));            // just in front of the mouth (head-local)
        head.getWorldQuaternion(q); fw.set(0, -0.25, 1).normalize().applyQuaternion(q);
      }
      if (forward) fw.copy(forward).normalize(); else if (!anchor || anchor.isVector3) fw.set(0, 0, 1);
      const period = 1 / rate, k0 = Math.floor(t / period);
      let n = 0;
      for (let b = 0; b < KEEP; b++) {
        const k = k0 - b, tb = k * period + period * 0.35 * (makeRng(hash('br' + seed + ':' + k))()); // exhale start
        const age = t - tb;
        for (let i = 0; i < PER; i++, n++) {
          const r = makeRng(hash('bp' + seed + ':' + k + ':' + i));
          const a = age - i * 0.05; // particles leave over ~0.35 s
          if (a < 0 || a > 2.2) { P.set(n, mouth, 0, 0, 0); continue; }
          const sp = (0.22 + 0.12 * r()) * str;
          const travel = sp * (1 - Math.exp(-a * 2.2)) / 2.2 * 2.2;
          tmp.copy(mouth).addScaledVector(fw, travel);
          tmp.x += (r() - 0.5) * 0.08 * a + Math.sin(a * 2 + i) * 0.01; tmp.y += a * 0.05 + (r() - 0.5) * 0.03 * a; tmp.z += (r() - 0.5) * 0.08 * a;
          const s = size * (0.6 + 1.6 * Math.min(1, a / 1.4)) * (0.8 + 0.4 * r());
          const al = Math.min(1, a / 0.12) * Math.exp(-a * 1.7) * (0.7 + 0.3 * r());
          P.set(n, tmp, s, al, r() * 6.28 + a * 0.4);
        }
      }
      P.commit();
    },
  };
}

/**
 * chimneySmoke(ctx, { origin:[x,y,z], height=5, rate=0.6 puffs/s, count=14, wind=[0.5,0.1], size=0.6, color='#5a6070',
 *   opacity=0.35, seed }) → { object, update(t) }. Soft puffs rise, grow, bend downwind, fade.
 */
export function chimneySmoke(ctx, o = {}) {
  const n = o.count ?? 14, seed = o.seed ?? 1, org = new THREE.Vector3(...(o.origin || [0, 0, 0]));
  const H = o.height ?? 5, wind = o.wind || [0.5, 0.1], size = o.size ?? 0.6;
  const P = puffPoints(ctx, n, { color: o.color || '#5a6070', opacity: o.opacity ?? 0.35 });
  const p = new THREE.Vector3();
  return {
    object: P.pts,
    update(t) {
      for (let i = 0; i < n; i++) {
        const r = makeRng(hash('sm' + seed + ':' + i));
        const life = (t * (o.rate ?? 0.6) / n * 1.0 + i / n + r() * 0.03) % 1;
        const y = H * (1 - Math.pow(1 - life, 1.6));
        p.copy(org); p.y += y;
        p.x += wind[0] * life * life * H * 0.6 + Math.sin(t * 0.5 + i) * 0.15 * life;
        p.z += wind[1] * life * life * H * 0.6 + Math.cos(t * 0.4 + i * 1.7) * 0.15 * life;
        const s = size * (0.5 + 2.2 * life);
        const al = Math.min(1, life / 0.08) * Math.pow(1 - life, 1.4);
        P.set(i, p, s, al, r() * 6.28 + life * 1.2);
      }
      P.commit();
    },
  };
}

/**
 * groundMist(ctx, { center:[x,y,z], size:[w,d]=[30,30], height=0.6, count=26, color='#8090b8', opacity=0.18,
 *   drift=[0.15,0.05], sheet=6, seed }) → { object, update(t, camera) }
 * Low drifting mist: big soft camera-facing (Y-axis) sheets hugging the ground, scrolled noise.
 */
export function groundMist(ctx, o = {}) {
  const n = o.count ?? 26, seed = o.seed ?? 1, c = o.center || [0, 0, 0], sz = o.size || [30, 30];
  const sheet = o.sheet ?? 6, hgt = o.height ?? 0.6, drift = o.drift || [0.15, 0.05];
  const tex = canvasTex('weather:mist', 256, 64, (g, w, h) => {
    const r = makeRng(31);
    g.clearRect(0, 0, w, h);
    for (let i = 0; i < 60; i++) {
      const x = r() * w, y = h * (0.45 + r() * 0.3), rr = 14 + r() * 30;
      for (const dx of [-w, 0, w]) {
        const gr = g.createRadialGradient(x + dx, y, 0, x + dx, y, rr);
        gr.addColorStop(0, 'rgba(255,255,255,0.12)'); gr.addColorStop(1, 'rgba(255,255,255,0)');
        g.fillStyle = gr; g.fillRect(0, 0, w, h);
      }
    }
    g.globalCompositeOperation = 'destination-in';
    const e = g.createLinearGradient(0, 0, 0, h); e.addColorStop(0, 'rgba(0,0,0,0)'); e.addColorStop(0.5, 'rgba(0,0,0,1)'); e.addColorStop(1, 'rgba(0,0,0,0)');
    g.fillStyle = e; g.fillRect(0, 0, w, h);
  }, { srgb: false });
  tex.wrapS = THREE.RepeatWrapping;
  const group = new THREE.Group(); group.name = 'groundMist';
  const r = makeRng(hash('mist' + seed));
  const items = [];
  for (let i = 0; i < n; i++) {
    const m = new THREE.MeshBasicMaterial({ color: o.color || '#8090b8', alphaMap: tex, transparent: true, depthWrite: false, opacity: (o.opacity ?? 0.18) * (0.6 + 0.4 * r()), fog: true });
    const w = sheet * (0.7 + 0.6 * r()), h = hgt * 2 * (0.7 + 0.6 * r());
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), m);
    const base = new THREE.Vector3(c[0] + (r() - 0.5) * sz[0], c[1] + h * 0.35, c[2] + (r() - 0.5) * sz[1]);
    mesh.position.copy(base); mesh.renderOrder = 8;
    // own copy of the alpha texture offset per sheet
    m.alphaMap = tex.clone(); m.alphaMap.repeat.set(0.5 + r() * 0.3, 1); m.alphaMap.offset.x = r();
    group.add(mesh); items.push({ mesh, base, ph: r() * 10, sp: 0.5 + r() });
  }
  return {
    object: group,
    update(t, camera) {
      for (const it of items) {
        it.mesh.position.set(it.base.x + drift[0] * t * it.sp, it.base.y + Math.sin(t * 0.3 + it.ph) * 0.05, it.base.z + drift[1] * t * it.sp);
        // wrap inside the area so mist never runs out
        const dx = it.mesh.position.x - c[0], dz = it.mesh.position.z - c[2];
        it.mesh.position.x = c[0] + (((dx + sz[0] / 2) % sz[0]) + sz[0]) % sz[0] - sz[0] / 2;
        it.mesh.position.z = c[2] + (((dz + sz[1] / 2) % sz[1]) + sz[1]) % sz[1] - sz[1] / 2;
        it.mesh.material.alphaMap.offset.x = it.ph + t * 0.012 * it.sp;
        if (camera) it.mesh.rotation.set(0, Math.atan2(camera.position.x - it.mesh.position.x, camera.position.z - it.mesh.position.z), 0);
      }
    },
  };
}

/**
 * hazeCone(ctx, { color=0xffc070, length=3, radius=1.2, topRadius=0.08, opacity=0.4, halo=0.9, dir=[0,-1,0] })
 * → { object (origin = lamp), set(v 0..1), update(t) }
 * Soft volumetric cone of lit air under/around a lamp + a soft halo sphere around the bulb. Additive but capped.
 */
export function hazeCone(ctx, o = {}) {
  const len = o.length ?? 3, R = o.radius ?? 1.2, r0 = o.topRadius ?? 0.08;
  const group = new THREE.Group(); group.name = 'hazeCone';
  const col = new THREE.Color(o.color ?? 0xffc070);
  const geo = new THREE.CylinderGeometry(r0, R, len, 32, 8, true); geo.translate(0, -len / 2, 0);
  const u = { uColor: { value: col }, uI: { value: o.opacity ?? 0.4 }, uLen: { value: len }, uTime: { value: 0 } };
  const m = new THREE.ShaderMaterial({
    uniforms: u, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
    vertexShader: `varying float vY; varying vec3 vN; varying vec3 vV; varying vec2 vUv;
      void main(){ vY = position.y; vUv = uv; vec4 mv = modelViewMatrix*vec4(position,1.0); vN = normalize(normalMatrix*normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix*mv; }`,
    fragmentShader: `uniform vec3 uColor; uniform float uI, uLen, uTime; varying float vY; varying vec3 vN; varying vec3 vV; varying vec2 vUv;
      void main(){
        float along = clamp(-vY / uLen, 0.0, 1.0);
        float edge = pow(abs(dot(normalize(vN), normalize(vV))), 2.2);           // thick through the middle, fades at silhouette
        float n = 0.8 + 0.2 * sin(vUv.x * 31.0 + uTime * 0.4) * sin(vUv.x * 13.0 - along * 6.0 + uTime * 0.25);
        float a = edge * smoothstep(0.0, 0.12, along) * pow(1.0 - along, 1.6) * uI * n;
        a = min(a, 0.35);
        gl_FragColor = vec4(uColor * a, 1.0);
      }`,
  });
  const cone = new THREE.Mesh(geo, m); cone.renderOrder = 9; group.add(cone);
  const dir = new THREE.Vector3(...(o.dir || [0, -1, 0])).normalize();
  cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), dir);
  // halo: soft additive sphere-ish sprite, capped brightness
  const hm = new THREE.SpriteMaterial({ map: haloTex(), color: col.clone().multiplyScalar(0.55), transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, opacity: 1 });
  const halo = new THREE.Sprite(hm); halo.scale.setScalar(o.halo ?? 0.9); halo.renderOrder = 10; group.add(halo);
  const base = o.opacity ?? 0.4;
  return {
    object: group, cone, halo,
    set(v) { u.uI.value = base * v; hm.opacity = clamp(v, 0, 1.5); group.visible = v > 0.002; },
    update(t) { u.uTime.value = t; },
  };
}
function haloTex() {
  return canvasTex('weather:halo', 128, 128, (g, w, h) => {
    const gr = g.createRadialGradient(w / 2, h / 2, 0, w / 2, h / 2, w / 2);
    gr.addColorStop(0, 'rgba(255,255,255,0.9)'); gr.addColorStop(0.08, 'rgba(255,255,255,0.55)'); gr.addColorStop(0.3, 'rgba(255,255,255,0.16)');
    gr.addColorStop(0.65, 'rgba(255,255,255,0.04)'); gr.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = gr; g.fillRect(0, 0, w, h);
  }, { srgb: false });
}

/** dustMotes(ctx, { center, box, count=120, color, size, intensity, seed }) → fx.js 'dust' particles with gentle defaults. */
export function dustMotes(ctx, o = {}) {
  const p = makeParticles({ kind: 'dust', count: o.count ?? 120, seed: o.seed ?? 5, center: o.center || [0, 1.5, 0], box: o.box || [6, 3, 6],
    colors: o.colors || [o.color ?? 0xffe2b0], size: o.size ?? 0.018, amp: o.amp ?? 0.35, intensity: o.intensity ?? 1.2, opacity: o.opacity ?? 0.7, core: 0.2 });
  return { object: p.points, update: (t) => p.update(t), set opacity(v) { p.opacity = v; } };
}

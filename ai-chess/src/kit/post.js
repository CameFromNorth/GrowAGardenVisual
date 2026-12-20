// Post-processing chain:
//   Scene (MSAA 4×, HDR half-float, + depth texture)
//   -> Depth of field (half-res CoC-weighted gather, near/far, bokeh, autofocus)   [kit: post.js]
//   -> Bloom (UnrealBloom with a "local-contrast" bright pass: small hot emitters glow, big lit surfaces don't)
//   -> Output (ACES + sRGB) -> Grade (vignette, split-tone, saturation, contrast, film grain).
import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';

/**
 * DOF defaults. ctx.post.dof is a fresh copy every frame (main.js), so update() may set
 * ctx.post.dof.focus = metres (rack focus) or ctx.post.dof = false.
 *   focus     metres from camera (view depth). undefined => camera.userData.focus (set by aimAt) => else DOF off.
 *   aperture  blur multiplier (1 = default ≈ f/1.6 on a 24 mm-high frame; 2 = twice the blur). fstop overrides.
 *   maxBlur   max CoC radius in output pixels at 1080×1920 (scaled with render scale).
 *   near      blur things in front of the focus plane too.
 *   range     depth band (± fraction of focus distance) kept perfectly sharp around the focus plane.
 *   deadZone  CoC (px @1080p) treated as perfectly sharp.
 *   bokeh     extra weight of bright out-of-focus points (makes them read as discs).
 */
export const DOF_DEFAULTS = { enabled: true, focus: undefined, aperture: 1, fstop: undefined, maxBlur: 26, near: true, range: 0.25, deadZone: 1.0, bokeh: 0.6 };

/** Default post settings. Shots modify ctx.post (reset to these every frame) inside update(). */
export const POST_DEFAULTS = {
  exposure: 1.0,
  toneMapping: 'neutral', // 'neutral' | 'aces' | 'agx'
  bloomStrength: 0.6, bloomRadius: 0.45, bloomThreshold: 0.9,
  bloomLocal: 1.25,   // bright pass ignores pixels not this many times brighter than their surroundings (0 = classic)
  bloomHot: 1.8,      // ... unless luminance exceeds this (hot emitters always bloom)
  bloomWarmth: 1.0,   // warm tint of the wide halo (0 = neutral)
  vignette: 0.38, saturation: 1.12, contrast: 1.06,
  shadowTint: [0.025, -0.012, 0.06], highlightTint: [0.045, 0.015, -0.03], // added in sRGB space (split tone)
  grain: 0.035, fade: 0.0, // fade: 0..1 to black
  lift: 0.0,
  dof: DOF_DEFAULTS,
};

const GradeShader = {
  uniforms: {
    tDiffuse: { value: null }, uTime: { value: 0 }, uVignette: { value: 0.4 }, uSat: { value: 1.1 }, uContrast: { value: 1.05 },
    uShadow: { value: new THREE.Vector3() }, uHigh: { value: new THREE.Vector3() }, uGrain: { value: 0.03 }, uFade: { value: 0 },
    uAspect: { value: 9 / 16 }, uLift: { value: 0 }, uSmear: { value: new THREE.Vector2() },
  },
  vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.0); }',
  fragmentShader: /* glsl */`
    uniform sampler2D tDiffuse; uniform float uTime, uVignette, uSat, uContrast, uGrain, uFade, uAspect, uLift;
    uniform vec3 uShadow, uHigh; uniform vec2 uSmear; varying vec2 vUv;
    float h(vec2 p){ return fract(sin(dot(p, vec2(12.9898,78.233)) + uTime*17.0) * 43758.5453); }
    void main(){
      vec3 c;
      if (dot(uSmear, uSmear) > 1e-8) { // directional motion smear (whip pans): 24 taps along uSmear (uv), tent weights
        vec3 acc = vec3(0.0); float ws = 0.0;
        for (int i = 0; i < 24; i++) { float u = float(i) / 23.0 - 0.5; float w = 1.0 - abs(u) * 1.2; acc += texture2D(tDiffuse, vUv + uSmear * u).rgb * w; ws += w; }
        c = acc / ws;
      } else c = texture2D(tDiffuse, vUv).rgb;
      float l = dot(c, vec3(0.299,0.587,0.114));
      c = mix(vec3(l), c, uSat);
      c = (c - 0.5) * uContrast + 0.5;
      c += uShadow * (1.0 - smoothstep(0.0, 0.5, l)) + uHigh * smoothstep(0.45, 1.0, l);
      c = c * (1.0 - uLift) + uLift;
      vec2 d = (vUv - 0.5) * vec2(uAspect, 1.0) * 1.6;
      float v = 1.0 - uVignette * smoothstep(0.35, 1.05, length(d));
      c *= v;
      c += (h(vUv * 1000.0) - 0.5) * uGrain;
      c *= (1.0 - uFade);
      gl_FragColor = vec4(clamp(c, 0.0, 1.0), 1.0);
    }`,
};

const VS = 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }';
const COC_GLSL = /* glsl */`
  uniform sampler2D tDepth; uniform float uNear, uFar, uFocus, uK, uMax, uDead, uNearOn, uBand;
  float viewDist(float d){ return (uNear * uFar) / (uFar - d * (uFar - uNear)); }
  // signed CoC in OUTPUT pixels: <0 in front of the focus plane, >0 behind
  float cocOf(float z){
    float zf = clamp(z, uFocus * (1.0 - uBand), uFocus * (1.0 + uBand)); // in-focus band ±uBand·focus
    float c = uK * (z - zf) / z;
    c = sign(c) * max(abs(c) - uDead, 0.0);
    if (uNearOn < 0.5) c = max(c, 0.0);
    return clamp(c, -uMax, uMax);
  }`;

// P1: half-res prefilter: colour (firefly-clamped) + signed CoC (half-res px) in alpha
const PrefilterShader = {
  uniforms: { tColor: { value: null }, tDepth: { value: null }, uTexel: { value: new THREE.Vector2() }, uNear: { value: 0.1 }, uFar: { value: 100 }, uFocus: { value: 5 }, uK: { value: 10 }, uMax: { value: 20 }, uDead: { value: 1 }, uNearOn: { value: 1 }, uBand: { value: 0.2 } },
  vertexShader: VS,
  fragmentShader: /* glsl */`
    uniform sampler2D tColor; uniform vec2 uTexel; varying vec2 vUv;
    ${COC_GLSL}
    void main(){
      vec3 c = texture2D(tColor, vUv).rgb; // bilinear = 2x2 box
      float z0 = viewDist(texture2D(tDepth, vUv + uTexel * vec2(-0.5, -0.5)).x);
      float z1 = viewDist(texture2D(tDepth, vUv + uTexel * vec2( 0.5, -0.5)).x);
      float z2 = viewDist(texture2D(tDepth, vUv + uTexel * vec2(-0.5,  0.5)).x);
      float z3 = viewDist(texture2D(tDepth, vUv + uTexel * vec2( 0.5,  0.5)).x);
      float zn = min(min(z0, z1), min(z2, z3));
      float cn = cocOf(zn), cf = cocOf(max(max(z0, z1), max(z2, z3)));
      float coc = cn < 0.0 ? cn : cf;
      float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
      c *= min(1.0, 24.0 / max(l, 1e-4)); // tame single-pixel HDR spikes
      gl_FragColor = vec4(c, coc * 0.5);
    }`,
};

// P2: tile max (1/8 of half res) — R: max near CoC, G: max |CoC|, B: mean luminance (for bloom local contrast)
const TileShader = {
  uniforms: { tHalf: { value: null }, uTexel: { value: new THREE.Vector2() } },
  vertexShader: VS,
  fragmentShader: /* glsl */`
    uniform sampler2D tHalf; uniform vec2 uTexel; varying vec2 vUv;
    void main(){
      float mn = 0.0, ma = 0.0, lm = 0.0;
      for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) {
        vec4 s = texture2D(tHalf, vUv + uTexel * (vec2(float(i), float(j)) * 2.0 - 3.0));
        mn = max(mn, -s.a); ma = max(ma, abs(s.a)); lm += dot(s.rgb, vec3(0.2126, 0.7152, 0.0722));
      }
      gl_FragColor = vec4(mn, ma, lm / 16.0, 1.0);
    }`,
};
// P3: dilate the tile max 3x3 (so near-field blur can spill over sharp background); blur the luminance
const DilateShader = {
  uniforms: { tTile: { value: null }, uTexel: { value: new THREE.Vector2() } },
  vertexShader: VS,
  fragmentShader: /* glsl */`
    uniform sampler2D tTile; uniform vec2 uTexel; varying vec2 vUv;
    void main(){
      float mn = 0.0, ma = 0.0, lm = 0.0;
      for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
        vec4 s = texture2D(tTile, vUv + uTexel * vec2(float(i), float(j)));
        mn = max(mn, s.r); ma = max(ma, s.g); lm += s.b;
      }
      gl_FragColor = vec4(mn, ma, lm / 9.0, 1.0);
    }`,
};

// P4: gather (half res). Vogel disc, per-pixel rotation, scatter-as-gather coverage test, background clamp.
const TAPS = 28;
const GatherShader = {
  uniforms: { tHalf: { value: null }, tTile: { value: null }, uTexel: { value: new THREE.Vector2() }, uMaxH: { value: 12 }, uBokeh: { value: 0.6 } },
  vertexShader: VS,
  fragmentShader: /* glsl */`
    uniform sampler2D tHalf, tTile; uniform vec2 uTexel; uniform float uMaxH, uBokeh; varying vec2 vUv;
    float ign(vec2 p){ return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }
    void main(){
      vec4 c0 = texture2D(tHalf, vUv);
      float cc = c0.a, ac = abs(cc);
      float R = min(max(ac, texture2D(tTile, vUv).r), uMaxH);
      if (R < 0.75) { gl_FragColor = vec4(c0.rgb, 0.0); return; }
      vec3 acc = c0.rgb; float wsum = 1.0; float nearCov = 0.0;
      float rot = ign(gl_FragCoord.xy) * 6.2831853;
      for (int i = 0; i < ${TAPS}; i++) {
        float fi = float(i) + 0.5;
        float r = sqrt(fi / float(${TAPS})) * R;
        float a = fi * 2.3999632 + rot;
        vec4 s = texture2D(tHalf, vUv + vec2(cos(a), sin(a)) * r * uTexel);
        float sc = abs(s.a);
        if (s.a > cc) sc = min(sc, ac * 1.5 + 0.5);       // sample behind us can't bleed over (sharper) us
        float m = smoothstep(r - 1.25, r + 0.25, sc);      // does its blur disc reach this pixel?
        float l = dot(s.rgb, vec3(0.2126, 0.7152, 0.0722));
        float w = 1.0 + uBokeh * m * clamp(l - 0.8, 0.0, 6.0) * smoothstep(1.0, 4.0, sc);
        acc += mix(c0.rgb, s.rgb, m) * w; wsum += w;
        nearCov += m * step(s.a, -0.75);
      }
      gl_FragColor = vec4(acc / wsum, nearCov / float(${TAPS}));
    }`,
};
// P5: post-filter (half res): 3x3 tent scaled to the tap spacing; removes the gather's sample pattern
const PostFilterShader = {
  uniforms: { tBlur: { value: null }, tHalf: { value: null }, uTexel: { value: new THREE.Vector2() } },
  vertexShader: VS,
  fragmentShader: /* glsl */`
    uniform sampler2D tBlur, tHalf; uniform vec2 uTexel; varying vec2 vUv;
    void main(){
      vec4 b0 = texture2D(tBlur, vUv);
      float ac = abs(texture2D(tHalf, vUv).a);
      float sp = clamp(max(ac, b0.a * 8.0) * 0.42, 0.0, 5.0);
      if (sp < 0.4) { gl_FragColor = b0; return; }
      vec4 acc = b0 * 4.0;
      acc += (texture2D(tBlur, vUv + uTexel * vec2( sp, 0.0)) + texture2D(tBlur, vUv + uTexel * vec2(-sp, 0.0))
            + texture2D(tBlur, vUv + uTexel * vec2(0.0,  sp)) + texture2D(tBlur, vUv + uTexel * vec2(0.0, -sp))) * 2.0;
      acc += texture2D(tBlur, vUv + uTexel * vec2( sp,  sp)) + texture2D(tBlur, vUv + uTexel * vec2(-sp,  sp))
           + texture2D(tBlur, vUv + uTexel * vec2( sp, -sp)) + texture2D(tBlur, vUv + uTexel * vec2(-sp, -sp));
      gl_FragColor = acc / 16.0;
    }`,
};
// P6: full-res composite of sharp + blurred
const CompositeShader = {
  uniforms: { tColor: { value: null }, tBlur: { value: null }, tDepth: { value: null }, uNear: { value: 0.1 }, uFar: { value: 100 }, uFocus: { value: 5 }, uK: { value: 10 }, uMax: { value: 20 }, uDead: { value: 1 }, uNearOn: { value: 1 }, uBand: { value: 0.2 } },
  vertexShader: VS,
  fragmentShader: /* glsl */`
    uniform sampler2D tColor, tBlur; varying vec2 vUv;
    ${COC_GLSL}
    void main(){
      vec4 s = texture2D(tColor, vUv);
      float coc = cocOf(viewDist(texture2D(tDepth, vUv).x));
      vec4 b = texture2D(tBlur, vUv);
      float k = smoothstep(0.6, 2.6, abs(coc));
      k = max(k, smoothstep(0.02, 0.3, b.a));
      gl_FragColor = vec4(mix(s.rgb, b.rgb, k), 1.0);
    }`,
};
const CopyShader = {
  uniforms: { tColor: { value: null } }, vertexShader: VS,
  fragmentShader: 'uniform sampler2D tColor; varying vec2 vUv; void main(){ gl_FragColor = vec4(texture2D(tColor, vUv).rgb, 1.0); }',
};
// Bloom bright pass with local contrast: threshold rises to (local mean × bloomLocal), capped at bloomHot.
const BrightShader = {
  uniforms: { tDiffuse: { value: null }, tTile: { value: null }, luminosityThreshold: { value: 0.9 }, smoothWidth: { value: 0.01 }, uLocal: { value: 1.25 }, uHot: { value: 2.6 } },
  vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.0); }',
  fragmentShader: /* glsl */`
    uniform sampler2D tDiffuse, tTile; uniform float luminosityThreshold, uLocal, uHot; varying vec2 vUv;
    void main(){
      vec3 c;
      c = texture2D(tDiffuse, vUv).rgb;
      float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
      float loc = texture2D(tTile, vUv).b;
      float thr = max(luminosityThreshold, min(loc * uLocal, uHot));
      float a = smoothstep(thr, thr * 1.6 + 0.05, l);
      gl_FragColor = vec4(c * a, 1.0);
    }`,
};

function rt(w, h, { type = THREE.HalfFloatType, filter = THREE.LinearFilter } = {}) {
  return new THREE.WebGLRenderTarget(w, h, { type, depthBuffer: false, minFilter: filter, magFilter: filter, generateMipmaps: false });
}
function quad(shader) { return new FullScreenQuad(new THREE.ShaderMaterial({ uniforms: THREE.UniformsUtils.clone(shader.uniforms), vertexShader: shader.vertexShader, fragmentShader: shader.fragmentShader, depthTest: false, depthWrite: false })); }

const SENSOR_H = 0.024; // metres: vertical "film" height for the thin-lens CoC

/** CoC (output px) of an object at infinity for a camera focused at `focus` m. */
export function cocScale(camera, focus, H, dof) {
  const f = (SENSOR_H / 2) / Math.tan((camera.fov * Math.PI) / 360);
  const N = dof.fstop ?? 1.6 / Math.max(1e-3, dof.aperture ?? 1);
  const S = Math.max(focus, f * 1.5);
  return ((f * f) / (N * (S - f))) / SENSOR_H * H;
}

export function makePost(renderer, w, h, { msaa = 4, pxScale } = {}) {
  const depthTexture = new THREE.DepthTexture(w, h, THREE.UnsignedIntType);
  depthTexture.minFilter = depthTexture.magFilter = THREE.NearestFilter;
  const sceneRT = new THREE.WebGLRenderTarget(w, h, { type: THREE.HalfFloatType, samples: msaa, depthTexture, depthBuffer: true });
  const hw = Math.ceil(w / 2), hh = Math.ceil(h / 2), tw = Math.ceil(hw / 8), th = Math.ceil(hh / 8);
  const halfRT = rt(hw, hh), blurRT = rt(hw, hh), blur2RT = rt(hw, hh), tileRT = rt(tw, th), tile2RT = rt(tw, th);
  const pre = quad(PrefilterShader), tile = quad(TileShader), dil = quad(DilateShader), gath = quad(GatherShader), pf = quad(PostFilterShader), comp = quad(CompositeShader), copy = quad(CopyShader);

  const composer = new EffectComposer(renderer, new THREE.WebGLRenderTarget(w, h, { type: THREE.HalfFloatType, depthBuffer: false }));
  composer.setPixelRatio(1);
  composer.setSize(w, h);
  const bloom = new UnrealBloomPass(new THREE.Vector2(w, h), 0.8, 0.5, 0.85);
  // swap in the local-contrast bright pass
  bloom.materialHighPassFilter = new THREE.ShaderMaterial({ uniforms: THREE.UniformsUtils.clone(BrightShader.uniforms), vertexShader: BrightShader.vertexShader, fragmentShader: BrightShader.fragmentShader });
  bloom.highPassUniforms = bloom.materialHighPassFilter.uniforms;
  bloom.highPassUniforms.tTile.value = tile2RT.texture;
  const output = new OutputPass();
  const grade = new ShaderPass(GradeShader);
  composer.addPass(bloom); composer.addPass(output); composer.addPass(grade);
  const draw = (q, target) => { renderer.setRenderTarget(target); q.render(renderer); };
  const scale = pxScale ?? h / 1920; // blur radii are specified in px at 1080×1920 output
  const stats = { focus: null, k: 0, dof: false };

  return {
    composer, bloom, grade, sceneRT, stats,
    render(scene, camera, p, frameIndex) {
      // applied by OutputPass (render targets stay linear HDR). 'neutral' keeps saturated emissive colours (screens) from going white
      renderer.toneMapping = { aces: THREE.ACESFilmicToneMapping, neutral: THREE.NeutralToneMapping, agx: THREE.AgXToneMapping }[p.toneMapping || 'neutral'];
      renderer.toneMappingExposure = p.exposure;
      renderer.setRenderTarget(sceneRT);
      renderer.clear();
      renderer.render(scene, camera);

      // ---- depth of field
      const d = p.dof === false ? null : { ...DOF_DEFAULTS, ...(p.dof || {}) };
      const focus = d && d.enabled !== false ? (d.focus ?? camera.userData?.focus) : undefined;
      const dofOn = !!(d && camera.isPerspectiveCamera && focus > 0);
      const K = dofOn ? cocScale(camera, focus, h, d) : 0;
      const maxB = (d ? d.maxBlur : 0) * scale;
      const setCoc = (u) => {
        u.tDepth.value = depthTexture; u.uNear.value = camera.near; u.uFar.value = camera.far;
        u.uFocus.value = focus || 1; u.uK.value = K; u.uMax.value = maxB; u.uDead.value = (d?.deadZone ?? 1) * scale; u.uNearOn.value = d?.near === false ? 0 : 1; u.uBand.value = d?.range ?? 0.25;
      };
      // prefilter + tiles always run (cheap): tiles also feed the bloom local-contrast bright pass
      let u = pre.material.uniforms; u.tColor.value = sceneRT.texture; u.uTexel.value.set(1 / w, 1 / h); setCoc(u);
      if (!dofOn) u.uK.value = 0;
      draw(pre, halfRT);
      u = tile.material.uniforms; u.tHalf.value = halfRT.texture; u.uTexel.value.set(1 / hw, 1 / hh); draw(tile, tileRT);
      u = dil.material.uniforms; u.tTile.value = tileRT.texture; u.uTexel.value.set(1 / tw, 1 / th); draw(dil, tile2RT);
      stats.focus = dofOn ? focus : null; stats.k = K; stats.dof = dofOn;
      if (dofOn && Math.min(K, maxB) > (d.deadZone ?? 1) * scale + 0.3) {
        u = gath.material.uniforms; u.tHalf.value = halfRT.texture; u.tTile.value = tile2RT.texture; u.uTexel.value.set(1 / hw, 1 / hh); u.uMaxH.value = maxB * 0.5; u.uBokeh.value = d.bokeh ?? 0.6;
        draw(gath, blurRT);
        u = pf.material.uniforms; u.tBlur.value = blurRT.texture; u.tHalf.value = halfRT.texture; u.uTexel.value.set(1 / hw, 1 / hh);
        draw(pf, blur2RT);
        u = comp.material.uniforms; u.tColor.value = sceneRT.texture; u.tBlur.value = blur2RT.texture; setCoc(u);
        draw(comp, composer.readBuffer);
      } else {
        copy.material.uniforms.tColor.value = sceneRT.texture;
        draw(copy, composer.readBuffer);
      }

      // ---- bloom / output / grade
      bloom.strength = p.bloomStrength; bloom.radius = p.bloomRadius; bloom.threshold = p.bloomThreshold;
      bloom.enabled = p.bloomStrength > 0.001;
      bloom.highPassUniforms.uLocal.value = p.bloomLocal ?? 1.25; bloom.highPassUniforms.uHot.value = p.bloomHot ?? 1.8;
      const wm = p.bloomWarmth ?? 1;
      bloom.bloomTintColors.forEach((c, i) => c.set(1, 1 - 0.03 * i * wm, 1 - 0.065 * i * wm));
      const g = grade.uniforms;
      g.uTime.value = (frameIndex % 997) * 0.013; g.uVignette.value = p.vignette; g.uSat.value = p.saturation; g.uContrast.value = p.contrast;
      g.uShadow.value.set(...p.shadowTint); g.uHigh.value.set(...p.highlightTint); g.uGrain.value = p.grain; g.uFade.value = p.fade;
      g.uAspect.value = w / h; g.uLift.value = p.lift;
      // smear: [dx, dy] in OUTPUT pixels at 1080-wide scale (+x = image streaks horizontally); set per frame by whip pans
      const sm = p.smear || [0, 0]; g.uSmear.value.set((sm[0] * scale) / w, -(sm[1] * scale) / h);
      composer.render();
    },
  };
}

// Post-processing chain: Render (MSAA, HDR half-float) -> UnrealBloom -> Output (ACES + sRGB) -> Grade
// (vignette, split-tone, saturation, contrast, film grain).
import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';

/** Default post settings. Shots modify ctx.post (reset to these every frame) inside update(). */
export const POST_DEFAULTS = {
  exposure: 1.0,
  bloomStrength: 0.6, bloomRadius: 0.45, bloomThreshold: 0.9,
  vignette: 0.38, saturation: 1.12, contrast: 1.06,
  shadowTint: [0.025, -0.012, 0.06], highlightTint: [0.045, 0.015, -0.03], // added in sRGB space (split tone)
  grain: 0.035, fade: 0.0, // fade: 0..1 to black
  lift: 0.0,
};

const GradeShader = {
  uniforms: {
    tDiffuse: { value: null }, uTime: { value: 0 }, uVignette: { value: 0.4 }, uSat: { value: 1.1 }, uContrast: { value: 1.05 },
    uShadow: { value: new THREE.Vector3() }, uHigh: { value: new THREE.Vector3() }, uGrain: { value: 0.03 }, uFade: { value: 0 },
    uAspect: { value: 9 / 16 }, uLift: { value: 0 },
  },
  vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.0); }',
  fragmentShader: /* glsl */`
    uniform sampler2D tDiffuse; uniform float uTime, uVignette, uSat, uContrast, uGrain, uFade, uAspect, uLift;
    uniform vec3 uShadow, uHigh; varying vec2 vUv;
    float h(vec2 p){ return fract(sin(dot(p, vec2(12.9898,78.233)) + uTime*17.0) * 43758.5453); }
    void main(){
      vec3 c = texture2D(tDiffuse, vUv).rgb;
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

export function makePost(renderer, w, h, { msaa = 4 } = {}) {
  const rt = new THREE.WebGLRenderTarget(w, h, { type: THREE.HalfFloatType, samples: msaa });
  const composer = new EffectComposer(renderer, rt);
  composer.setPixelRatio(1);
  composer.setSize(w, h);
  const renderPass = new RenderPass(new THREE.Scene(), new THREE.PerspectiveCamera());
  const bloom = new UnrealBloomPass(new THREE.Vector2(w, h), 0.8, 0.5, 0.85);
  const output = new OutputPass();
  const grade = new ShaderPass(GradeShader);
  composer.addPass(renderPass); composer.addPass(bloom); composer.addPass(output); composer.addPass(grade);
  return {
    composer, renderPass, bloom, grade,
    render(scene, camera, p, frameIndex) {
      renderPass.scene = scene; renderPass.camera = camera;
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = p.exposure;
      bloom.strength = p.bloomStrength; bloom.radius = p.bloomRadius; bloom.threshold = p.bloomThreshold;
      bloom.enabled = p.bloomStrength > 0.001;
      const u = grade.uniforms;
      u.uTime.value = (frameIndex % 997) * 0.013; u.uVignette.value = p.vignette; u.uSat.value = p.saturation; u.uContrast.value = p.contrast;
      u.uShadow.value.set(...p.shadowTint); u.uHigh.value.set(...p.highlightTint); u.uGrain.value = p.grain; u.uFade.value = p.fade;
      u.uAspect.value = w / h; u.uLift.value = p.lift;
      composer.render();
    },
  };
}

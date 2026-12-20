// Edit (outro) helper: render a small 3D vignette once into a texture (for monitor panels / framed portraits).
// The texture holds linear HDR values; show it on a MeshBasicMaterial so the main post chain tone-maps it.
import * as THREE from 'three';

export function snapshot(ctx, scene, camera, w = 512, h = 512) {
  const r = ctx.renderer;
  const rt = new THREE.WebGLRenderTarget(w, h, { type: THREE.HalfFloatType, samples: 4 });
  const prev = r.getRenderTarget(), ac = r.autoClear;
  camera.aspect = w / h; camera.updateProjectionMatrix();
  r.setRenderTarget(rt); r.autoClear = true; r.clear(); r.render(scene, camera);
  r.setRenderTarget(prev); r.autoClear = ac;
  rt.texture.colorSpace = THREE.LinearSRGBColorSpace;
  return rt.texture;
}

export function radialGlowTex(inner = '#2a5cff', outer = 'rgba(0,0,0,0)', S = 256) {
  const c = document.createElement('canvas'); c.width = c.height = S;
  const g = c.getContext('2d'), gr = g.createRadialGradient(S / 2, S / 2, 0, S / 2, S / 2, S / 2);
  gr.addColorStop(0, inner); gr.addColorStop(1, outer);
  g.fillStyle = gr; g.fillRect(0, 0, S, S);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
}

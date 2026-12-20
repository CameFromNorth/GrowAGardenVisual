// Edit (outro) 3D helpers — owned by the edit lead. Scenes/props for s23–s36 built from the shared kit.
import * as THREE from 'three';
import { buildTableStage } from './stage.js';
import { screenDef } from './pixel.js';
import { FPS } from './edit_fx.js';

/** the story position after Qxc6+ bxc6 Ba6# (script.json) */
export const MATE_FEN = '2kr4/p2n1ppp/B1p5/6N1/3q1B2/3P4/PP2rPPP/6K1';

/** ChatGPT alone at the table (camera side empty), board in the mate position */
export function gptAtTable(ctx, o = {}) {
  return buildTableStage(ctx, { mood: 'green', W: 'chatgpt', B: null, fen: MATE_FEN, look: 'close', ...o });
}

/**
 * Animated ChatGPT screen: the kit's 'gpt' knot mark drawn big (nearest), plus an optional "!!" in the hole.
 * Returns { tex, draw(bang 0..1) }. Use ch.setScreen(s.tex).
 */
export function gptBangScreen(res = 8) {
  const def = screenDef('gpt');
  const n = def.size * res;
  const c = document.createElement('canvas'); c.width = n; c.height = n;
  const g = c.getContext('2d');
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace; tex.magFilter = THREE.NearestFilter; tex.minFilter = THREE.LinearFilter; tex.generateMipmaps = false;
  let last = -1;
  function draw(bang = 0) {
    const q = Math.round(bang * 40) / 40;
    if (q === last) return; last = q;
    g.setTransform(1, 0, 0, 1, 0, 0); g.globalAlpha = 1;
    g.fillStyle = def.bg; g.fillRect(0, 0, n, n);
    g.save(); g.scale(res, res); def.draw(g, def.size, def.size); g.restore();
    if (q > 0) {
      // the hole is the 2×2 block at (5,5)-(7,7) of the 12-px mark: two bars + dots, light grey -> white
      const u = res; const x0 = 5 * u, y0 = 5 * u;
      const v = Math.round(60 + 195 * q);
      g.fillStyle = `rgb(${v},${v},${Math.min(255, v + 6)})`;
      const bw = 0.34 * u, gap = 0.36 * u, bh = 1.05 * u, dh = 0.3 * u, top = y0 + 0.2 * u;
      const xa = x0 + u - gap / 2 - bw, xb = x0 + u + gap / 2;
      g.fillRect(xa, top, bw, bh); g.fillRect(xb, top, bw, bh);
      g.fillRect(xa, top + bh + 0.14 * u, bw, dh); g.fillRect(xb, top + bh + 0.14 * u, bw, dh);
    }
    tex.needsUpdate = true;
  }
  draw(0);
  return { tex, draw, canvas: c };
}

export const frameOf = (ctx) => ctx.t * FPS;

// ------------------------------------------------------------------ Earth
import { earthTextures, starsTex } from './edit_tex.js';
/** Earth group: surface + cloud shell + atmosphere glow. radius r. Returns {group, spin(a), surface, clouds, atmo} */
export function makeEarth(r = 1, { atmoColor = '#5aa8ff', atmo = 1 } = {}) {
  const tx = earthTextures(1024);
  const group = new THREE.Group();
  const surface = new THREE.Mesh(new THREE.SphereGeometry(r, 96, 64), new THREE.MeshStandardMaterial({ map: tx.map, roughness: 0.62, metalness: 0 }));
  const clouds = new THREE.Mesh(new THREE.SphereGeometry(r * 1.012, 96, 64), new THREE.MeshStandardMaterial({ map: tx.clouds, transparent: true, roughness: 0.9, depthWrite: false }));
  const atmoMat = new THREE.ShaderMaterial({
    uniforms: { uColor: { value: new THREE.Color(atmoColor) }, uK: { value: atmo } },
    vertexShader: 'varying vec3 vN; varying vec3 vV; void main(){ vec4 mv = modelViewMatrix*vec4(position,1.0); vN = normalize(normalMatrix*normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix*mv; }',
    fragmentShader: 'uniform vec3 uColor; uniform float uK; varying vec3 vN; varying vec3 vV; void main(){ float f = clamp(1.0 - abs(dot(normalize(vN), normalize(vV))), 0.0, 1.0); float a = pow(f, 5.0) * uK; gl_FragColor = vec4(uColor * a * 1.8, a); }',
    transparent: true, blending: THREE.AdditiveBlending, depthWrite: false,
  });
  const atmos = new THREE.Mesh(new THREE.SphereGeometry(r * 1.035, 64, 48), atmoMat);
  group.add(surface, clouds, atmos);
  return {
    group, surface, clouds, atmos,
    spin(a) { surface.rotation.y = a; clouds.rotation.y = a * 1.18 + 0.4; },
  };
}
/** a big sphere of stars around the origin (inside faces) */
export function makeStarDome(R = 40, { brightness = 1 } = {}) {
  const t = starsTex(1024); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(3, 2);
  const m = new THREE.Mesh(new THREE.SphereGeometry(R, 32, 16), new THREE.MeshBasicMaterial({ map: t, side: THREE.BackSide, color: new THREE.Color(brightness, brightness, brightness), depthWrite: false }));
  return m;
}

// ------------------------------------------------------------------ glass-head ChatGPT (s29)
import { makeCast } from './cast.js';
/** ChatGPT whose monitor casing is clear green glass: the knot mark floats on it, a little board shows inside */
export function makeGlassGPT({ insideBoard = true } = {}) {
  const ch = makeCast('chatgpt');
  const glass = new THREE.MeshPhysicalMaterial({ color: '#9fdcc8', transparent: true, opacity: 0.13, roughness: 0.04, metalness: 0, clearcoat: 1, clearcoatRoughness: 0.03, envMapIntensity: 4, depthWrite: false, side: THREE.FrontSide });
  // soft fresnel sheen: brighter where the glass is seen edge-on (reads as thick clear glass, not a cage)
  const sheen = new THREE.ShaderMaterial({
    vertexShader: 'varying vec3 vN; varying vec3 vV; void main(){ vec4 mv = modelViewMatrix*vec4(position,1.0); vN = normalize(normalMatrix*normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix*mv; }',
    fragmentShader: 'varying vec3 vN; varying vec3 vV; void main(){ float f = clamp(1.0 - abs(dot(normalize(vN), normalize(vV))), 0.0, 1.0); float a = 0.05 + 0.5 * pow(f, 2.5); gl_FragColor = vec4(vec3(0.75, 1.0, 0.9) * a, a); }',
    transparent: true, blending: THREE.AdditiveBlending, depthWrite: true,
  });
  const casings = [];
  ch.head.traverse((o) => { if (o.isMesh && o !== ch.screenMesh && o.material !== ch.rimMat) casings.push(o); });
  const edgeMat = new THREE.LineBasicMaterial({ color: new THREE.Color('#e6fff4').multiplyScalar(1.3), transparent: true, opacity: 0.32 });
  for (const o of casings) {
    o.material = glass; o.castShadow = false; o.renderOrder = 2;
    for (const c of [...o.children]) if (c.material === ch.rimMat) c.visible = false, c.userData.glassHidden = true; // no solid hull through glass
    const e = new THREE.LineSegments(new THREE.EdgesGeometry(o.geometry), edgeMat); o.add(e);
    const sh = new THREE.Mesh(o.geometry, sheen); sh.renderOrder = 4; o.add(sh);
  }
  // mark on a transparent screen
  const def = screenDef('gpt'), n = def.size * 8;
  const c = document.createElement('canvas'); c.width = n; c.height = n;
  const g = c.getContext('2d'); g.save(); g.scale(8, 8); def.draw(g, def.size, def.size); g.restore();
  const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace; tex.magFilter = THREE.NearestFilter;
  ch.screenMat.map = tex; ch.screenMat.transparent = true; ch.screenMat.opacity = 0.78; ch.screenMat.depthWrite = false; ch.screenMat.color.setScalar(1.0); ch.screenMat.needsUpdate = true;
  ch.screenMesh.renderOrder = 3;
  if (insideBoard) { // a dark board with tiny pieces inside the glass, seen through the mark
    const bc = document.createElement('canvas'); bc.width = bc.height = 256; const bg = bc.getContext('2d');
    for (let j = 0; j < 8; j++) for (let i = 0; i < 8; i++) { bg.fillStyle = (i + j) % 2 ? '#1b1f1e' : '#59615e'; bg.fillRect(i * 32, j * 32, 32, 32); }
    bg.textAlign = 'center'; bg.textBaseline = 'middle'; bg.font = '26px "DejaVu Sans", sans-serif';
    const P = ['♜', '♞', '♝', '♛', '♚', '♝', '♞', '♜'];
    for (let i = 0; i < 8; i++) { bg.fillStyle = '#0a0a0a'; bg.fillText(P[i], i * 32 + 16, 16); bg.fillText('♟', i * 32 + 16, 48); bg.fillStyle = '#e8e2d2'; bg.fillText('♙', i * 32 + 16, 208); bg.fillText(P[i].replace('♜', '♖').replace('♞', '♘').replace('♝', '♗').replace('♛', '♕').replace('♚', '♔'), i * 32 + 16, 240); }
    const bt = new THREE.CanvasTexture(bc); bt.colorSpace = THREE.SRGBColorSpace;
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(0.4, 0.4), new THREE.MeshBasicMaterial({ map: bt, transparent: true, opacity: 0.9, depthWrite: false, color: new THREE.Color(1.1, 1.25, 1.15) }));
    plane.position.copy(ch.screenMesh.position); plane.position.z -= 0.2; plane.renderOrder = 1;
    ch.head.add(plane);
  }
  return ch;
}

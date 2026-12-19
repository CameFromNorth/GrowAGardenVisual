// Engine entry. Exposes (all deterministic, pure functions of absolute time t in seconds):
//   window.engineReady            Promise resolved once fonts + timeline are loaded
//   window.renderFrame(t)         renders the frame for time t into the visible canvas (async)
//   window.captureFrame(t, type='jpeg', quality=0.93) -> dataURL of the composited frame
//   window.timeline               the loaded build/timeline.json
// URL params: ?scale=0.5 (render scale), ?msaa=4, ?shotsOnly=s01,s02 (other shots render placeholders)
import * as THREE from 'three';
import { makePost, POST_DEFAULTS, DOF_DEFAULTS } from './kit/post.js';
import { fxUniforms } from './kit/fx.js';
import { setEnvRenderer } from './kit/materials.js';
import { buildCaptionTokens, drawCaptions, drawHook, drawEndCard, drawPlaceholder } from './overlay.js';

const params = new URLSearchParams(location.search);
const SCALE = parseFloat(params.get('scale') || '1');
const MSAA = parseInt(params.get('msaa') || '4', 10);

const state = { built: new Map(), lastId: null };

async function init() {
  const timeline = await (await fetch('/build/timeline.json')).json();
  window.timeline = timeline;
  const W = Math.round(timeline.width * SCALE), H = Math.round(timeline.height * SCALE);
  await Promise.all([document.fonts.load(`700 80px Fredoka`), document.fonts.load(`600 80px Fredoka`)]);

  const glCanvas = document.createElement('canvas');
  glCanvas.width = W; glCanvas.height = H;
  const renderer = new THREE.WebGLRenderer({ canvas: glCanvas, antialias: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(1);
  renderer.setSize(W, H, false);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  setEnvRenderer(renderer);
  const post = makePost(renderer, W, H, { msaa: MSAA });

  const out = document.getElementById('out');
  out.width = W; out.height = H;
  const g2 = out.getContext('2d');
  const tokens = buildCaptionTokens(timeline);

  const ctx = {
    THREE, renderer, W, H, width: W, height: H, aspect: W / H, scale: SCALE, timeline, fps: timeline.fps,
    post: { ...POST_DEFAULTS }, shot: null, frame: 0, t: 0, cache: new Map(),
  };

  async function getShot(entry) {
    if (state.built.has(entry.id)) return state.built.get(entry.id);
    let mod = null;
    try { mod = (await import(`./shots/${entry.id}.js`)).default; } catch (e) {
      if (!String(e).includes('Failed to fetch') && !String(e).includes('404')) console.error('shot import failed', entry.id, e);
      mod = null;
    }
    ctx.shot = entry;
    let inst;
    if (mod) inst = await mod.build(ctx);
    else inst = placeholderShot(ctx, entry);
    inst.placeholder = !mod;
    // keep memory bounded: drop all but the most recently used other shot
    for (const [id] of state.built) if (id !== state.lastId) state.built.delete(id);
    state.built.set(entry.id, inst);
    return inst;
  }

  function shotAt(t) {
    const shots = timeline.shots;
    for (const s of shots) if (t >= s.start && t < s.end) return s;
    return t < 0 ? shots[0] : shots[shots.length - 1];
  }

  let lastRenderedT = null;
  async function renderFrame(t, forced) {
    const entry = forced || shotAt(t);
    ctx.t = t; ctx.frame = Math.round(t * timeline.fps);
    const inst = await getShot(entry);
    state.lastId = entry.id;
    const dur = entry.end - entry.start;
    const tl = t - entry.start;
    ctx.shot = entry; ctx.t = t; ctx.frame = Math.round(t * timeline.fps);
    ctx.post = { ...POST_DEFAULTS, ...(inst.post || {}) };
    // fresh per-frame DOF object (update() may set ctx.post.dof.focus for rack focus, or ctx.post.dof = false)
    const sd = inst.post && inst.post.dof;
    ctx.post.dof = sd === false ? false : { ...DOF_DEFAULTS, ...(sd || {}) };
    if (inst.camera && inst.camera.userData) delete inst.camera.userData.focus; // aimAt() re-records it every frame
    inst.update(tl, dur, ctx);
    const cam = inst.camera;
    if (cam.isPerspectiveCamera) { cam.aspect = W / H; cam.updateProjectionMatrix(); }
    cam.updateMatrixWorld();
    fxUniforms.uPixelScale.value = (H * cam.projectionMatrix.elements[5]) / 2;
    const dbg = window.__dbg || {};
    if (dbg.noShadow) renderer.shadowMap.enabled = false;
    if (dbg.noBloom) ctx.post.bloomStrength = 0;
    if (dbg.noDof) ctx.post.dof = false;
    if (dbg.dof) ctx.post.dof = ctx.post.dof && { ...ctx.post.dof, ...dbg.dof };
    if (dbg.noLights) inst.scene.traverse((o) => { if (o.isPointLight) o.intensity = 0; });
    if (dbg.timing) { const t0 = performance.now(); post.render(inst.scene, cam, ctx.post, ctx.frame); renderer.getContext().finish(); dbg.ms = performance.now() - t0; }
    else post.render(inst.scene, cam, ctx.post, ctx.frame);
    // composite
    g2.setTransform(1, 0, 0, 1, 0, 0);
    g2.globalAlpha = 1;
    g2.drawImage(glCanvas, 0, 0);
    if (inst.overlay) inst.overlay(g2, tl, dur, ctx);
    if (inst.placeholder) drawPlaceholder(g2, W, H, entry, tl);
    if (entry.id === 's01') drawHook(g2, W, H, tl, dur);
    if (entry.id === 's25' && !inst.ownCard) drawEndCard(g2, W, H, tl, dur);
    drawCaptions(g2, W, H, t, tokens);
    lastRenderedT = t;
  }

  window.renderFrame = renderFrame;
  window.captureFrame = async (t, type = 'jpeg', quality = 0.93) => {
    await renderFrame(t);
    return out.toDataURL(type === 'png' ? 'image/png' : 'image/jpeg', quality);
  };
  /** Render an arbitrary shot module (e.g. test rigs in src/shots/test_*.js) at local time tl. */
  window.captureShot = async (id, tl, dur = 4, type = 'png', quality = 0.93) => {
    const entry = { id, env: 'test', start: -1000, end: -1000 + dur, line: '', words: [] };
    await renderFrame(-1000 + tl, entry);
    return out.toDataURL(type === 'png' ? 'image/png' : 'image/jpeg', quality);
  };
  window.postStats = () => post.stats;
  window.engineInfo = () => ({ W, H, SCALE, MSAA, renderer: renderer.info.render, memory: renderer.info.memory, programs: renderer.info.programs?.length });
}

function placeholderShot(ctx, entry) {
  const scene = new THREE.Scene();
  const envCol = { square: 0x1c2244, attic: 0x3a2410, street: 0x26303f, lake: 0x0e1c33, cavern: 0x081428, card: 0x000000 }[entry.env] ?? 0x222222;
  scene.background = new THREE.Color(envCol);
  const cam = new THREE.PerspectiveCamera(40, ctx.aspect, 0.1, 100);
  cam.position.set(0, 1.5, 6); cam.lookAt(0, 1, 0);
  const box = new THREE.Mesh(new THREE.BoxGeometry(1.2, 1.2, 1.2), new THREE.MeshStandardMaterial({ color: 0xff6a6a }));
  box.position.y = 1; scene.add(box, new THREE.HemisphereLight(0xffffff, 0x333355, 2));
  return { scene, camera: cam, update(t) { box.rotation.set(t * 0.7, t, 0); } };
}

window.engineReady = init().catch((e) => { console.error(e); window.engineError = String(e && e.stack || e); throw e; });

// Engine entry. Exposes (all deterministic, pure functions of absolute time t in seconds):
//   window.engineReady            Promise resolved once fonts + timeline are loaded
//   window.renderFrame(t)         renders the frame for time t into the visible canvas (async)
//   window.captureFrame(t, type='jpeg', quality=0.93) -> dataURL of the composited frame
//   window.captureShot(id, tl, dur, type, q)  render any shot module (e.g. src/shots/test_*.js) at local time tl
//   window.timeline               the loaded timeline (build/timeline.json, else src/stub_timeline.json)
// URL params: ?scale=0.5 (render scale), ?msaa=4
//
// Frame composition (output W×H, normally 1080×1920):
//   1. black frame
//   2. the 3D camera is rendered into the shot's PICTURE BOX (see src/boxes.js) — the GL canvas is sized to the
//      box, the camera aspect is the box aspect, post (DOF/bloom/grade) runs at box size
//   3. shot.overlay(g2d, t, dur, ctx)  (optional, shot-level 2D, may draw anywhere)
//   4. placeholder label (missing shot modules)
//   5. drawOverlay(g2d, info)  — src/overlay.js, owned by the 2D layer (sidebar, captions, 2D board cutaways)
import * as THREE from 'three';
import { makePost, POST_DEFAULTS, DOF_DEFAULTS } from './kit/post.js';
import { fxUniforms } from './kit/fx.js';
import { setEnvRenderer } from './kit/materials.js';
import { resolveBox } from './boxes.js';
import * as Overlay from './overlay.js';

const params = new URLSearchParams(location.search);
const SCALE = parseFloat(params.get('scale') || '1');
const MSAA = parseInt(params.get('msaa') || '4', 10);

const state = { built: new Map(), lastId: null };

async function loadTimeline() {
  for (const url of [...(params.get('tl') ? [params.get('tl')] : []), '/build/timeline.json', '/src/stub_timeline.json']) {
    try { const r = await fetch(url); if (r.ok) { const j = await r.json(); j.__source = url; return j; } } catch (e) { /* next */ }
  }
  throw new Error('no timeline');
}

async function init() {
  const timeline = await loadTimeline();
  timeline.width = timeline.width || 1080; timeline.height = timeline.height || 1920; timeline.fps = timeline.fps || 30;
  if (timeline.duration == null) timeline.duration = Math.max(...timeline.shots.map((s) => s.end));
  window.timeline = timeline;
  const W = Math.round(timeline.width * SCALE), H = Math.round(timeline.height * SCALE);
  try { await Promise.all([document.fonts.load(`700 80px Fredoka`), document.fonts.load(`600 80px Fredoka`)]); } catch (e) { /* optional */ }
  if (Overlay.initOverlay) await Overlay.initOverlay(timeline, { W, H, scale: SCALE });

  const glCanvas = document.createElement('canvas');
  glCanvas.width = W; glCanvas.height = H;
  const renderer = new THREE.WebGLRenderer({ canvas: glCanvas, antialias: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(1);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  setEnvRenderer(renderer);
  // one post chain per picture-box size (usually 2–3 sizes in a film)
  const posts = new Map();
  let curSize = '';
  function postFor(bw, bh) {
    const key = `${bw}x${bh}`;
    if (key !== curSize) { renderer.setSize(bw, bh, false); curSize = key; }
    let p = posts.get(key);
    if (!p) { p = makePost(renderer, bw, bh, { msaa: MSAA, pxScale: SCALE }); posts.set(key, p); }
    return p;
  }

  const out = document.getElementById('out');
  out.width = W; out.height = H;
  const g2 = out.getContext('2d');

  const ctx = {
    THREE, renderer, W, H, width: W, height: H, aspect: W / H, scale: SCALE, timeline, fps: timeline.fps,
    post: { ...POST_DEFAULTS }, shot: null, frame: 0, t: 0, cache: new Map(), box: { x: 0, y: 0, w: W, h: H },
  };

  const keyOf = (entry) => entry.id + (entry.variant != null ? '#' + entry.variant : '') + (entry.test ? '@' + JSON.stringify(entry.box ?? '') : '');
  async function getShot(entry, box) {
    const key = keyOf(entry);
    if (state.built.has(key)) return state.built.get(key);
    let mod = null;
    try { mod = (await import(`./shots/${entry.id}.js`)).default; } catch (e) {
      if (!String(e).includes('Failed to fetch') && !String(e).includes('404')) console.error('shot import failed', entry.id, e);
      mod = null;
    }
    ctx.shot = entry; ctx.box = box; ctx.aspect = box.w / box.h;
    let inst;
    if (mod) inst = await mod.build(ctx);
    else inst = placeholderShot(ctx, entry);
    inst.placeholder = !mod;
    inst.module = mod;
    for (const [id] of state.built) if (id !== state.lastId) state.built.delete(id);
    state.built.set(key, inst);
    return inst;
  }

  function shotAt(t) {
    const shots = timeline.shots;
    for (const s of shots) if (t + 1e-3 >= s.start && t + 1e-3 < s.end) return s; // 1 ms tolerance: timeline times are rounded to ms, frames sit on exact 1/30 s
    return t < 0 ? shots[0] : shots[shots.length - 1];
  }

  async function renderFrame(t, forced) {
    const entry = forced || shotAt(t);
    ctx.t = t; ctx.frame = Math.round(t * timeline.fps);
    // picture box: module.box / entry.box / default rule by time (boxes.js). Static per shot.
    const key = keyOf(entry);
    let mod = state.built.get(key)?.module;
    if (!state.built.has(key)) { try { mod = (await import(`./shots/${entry.id}.js`)).default; } catch (e) { mod = null; } }
    const box = resolveBox(entry.test && entry.box ? entry.box : (mod?.box ?? entry.box), entry, W, H, SCALE);
    const inst = await getShot(entry, box);
    state.lastId = key;
    const dur = entry.end - entry.start;
    const tl = t - entry.start;
    ctx.shot = entry; ctx.t = t; ctx.frame = Math.round(t * timeline.fps); ctx.box = box; ctx.aspect = box.w / box.h;
    ctx.post = { ...POST_DEFAULTS, ...(inst.post || {}) };
    const sd = inst.post && inst.post.dof;
    ctx.post.dof = sd === false ? false : { ...DOF_DEFAULTS, ...(sd || {}) };
    if (inst.camera && inst.camera.userData) delete inst.camera.userData.focus; // aimAt() re-records it every frame
    const cam = inst.camera;
    if (cam.isPerspectiveCamera) { cam.aspect = box.w / box.h; cam.updateProjectionMatrix(); }
    inst.update(tl, dur, ctx);
    if (cam.isPerspectiveCamera) { cam.aspect = box.w / box.h; cam.updateProjectionMatrix(); }
    cam.updateMatrixWorld();
    fxUniforms.uPixelScale.value = (box.h * cam.projectionMatrix.elements[5]) / 2;
    fxUniforms.uRenderScale.value = SCALE;
    const dbg = window.__dbg || {};
    if (dbg.noShadow) renderer.shadowMap.enabled = false;
    if (dbg.noBloom) ctx.post.bloomStrength = 0;
    if (dbg.noDof) ctx.post.dof = false;
    if (dbg.noLights) inst.scene.traverse((o) => { if (o.isPointLight) o.intensity = 0; });
    const post = postFor(box.w, box.h);
    if (dbg.timing) { const t0 = performance.now(); post.render(inst.scene, cam, ctx.post, ctx.frame); renderer.getContext().finish(); dbg.ms = performance.now() - t0; }
    else post.render(inst.scene, cam, ctx.post, ctx.frame);
    // composite
    g2.setTransform(1, 0, 0, 1, 0, 0);
    g2.globalAlpha = 1;
    g2.fillStyle = '#000'; g2.fillRect(0, 0, W, H);
    const clip = mod?.boxAt ? resolveBox(mod.boxAt(tl, dur, t), entry, W, H, SCALE) : null;
    if (clip) { // animated crop: show only the part of the rendered box inside clip
      const x0 = Math.max(box.x, clip.x), y0 = Math.max(box.y, clip.y), x1 = Math.min(box.x + box.w, clip.x + clip.w), y1 = Math.min(box.y + box.h, clip.y + clip.h);
      if (x1 > x0 && y1 > y0) g2.drawImage(glCanvas, x0 - box.x, y0 - box.y, x1 - x0, y1 - y0, x0, y0, x1 - x0, y1 - y0);
    } else g2.drawImage(glCanvas, 0, 0, box.w, box.h, box.x, box.y, box.w, box.h);
    ctx.clip = clip || box;
    if (inst.overlay) inst.overlay(g2, tl, dur, ctx);
    if (inst.placeholder && Overlay.drawPlaceholder) Overlay.drawPlaceholder(g2, W, H, entry, tl, box);
    // ---- 2D layer hook (src/overlay.js): sidebar, captions, 2D cutaways. Always drawn last.
    if (Overlay.drawOverlay) Overlay.drawOverlay(g2, { W, H, scale: SCALE, t, tl, dur, shot: entry, box: ctx.clip, renderBox: box, timeline, frame: ctx.frame, placeholder: inst.placeholder });
  }

  window.renderFrame = renderFrame;
  window.captureFrame = async (t, type = 'jpeg', quality = 0.93) => {
    await renderFrame(t);
    return out.toDataURL(type === 'png' ? 'image/png' : 'image/jpeg', quality);
  };
  /** Render an arbitrary shot module (test rigs in src/shots/test_*.js) at local time tl. box: 'full' default for tests. */
  window.captureShot = async (id, tl, dur = 4, type = 'png', quality = 0.93, extra = {}) => {
    const entry = { id, env: 'test', start: -1000, end: -1000 + dur, line: '', words: [], test: true, ...extra };
    await renderFrame(-1000 + tl, entry);
    return out.toDataURL(type === 'png' ? 'image/png' : 'image/jpeg', quality);
  };
  window.engineInfo = () => ({ W, H, SCALE, MSAA, renderer: renderer.info.render, memory: renderer.info.memory, programs: renderer.info.programs?.length });
}

function placeholderShot(ctx, entry) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x2a1a10);
  const cam = new THREE.PerspectiveCamera(40, ctx.aspect, 0.1, 100);
  cam.position.set(0, 1.5, 6); cam.lookAt(0, 1, 0);
  const box = new THREE.Mesh(new THREE.BoxGeometry(1.2, 1.2, 1.2), new THREE.MeshStandardMaterial({ color: 0xff6a6a }));
  box.position.y = 1; scene.add(box, new THREE.HemisphereLight(0xffffff, 0x333355, 2));
  return { scene, camera: cam, post: { dof: false }, update(t) { box.rotation.set(t * 0.7, t, 0); } };
}

window.engineReady = init().catch((e) => { console.error(e); window.engineError = String(e && e.stack || e); throw e; });

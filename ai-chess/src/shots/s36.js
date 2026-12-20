// s36 (47.467–51.467, frames 1424–1543): the final picture. A dark room with a warm orange glow on the back wall and
// a gold-framed black-and-white portrait of Grok (gloved fist at his mouth). Fades up 1424–27 with the portrait
// filling the middle; 1458–70 the camera pulls back and tilts down so the portrait shrinks to the top; 1470–95
// ChatGPT rises into frame in front (right of centre), one arm thrown out to screen right; ~1505–11 the lights catch
// a black-and-white checker floor. Holds to the end.
import * as THREE from 'three';
import { makeCast } from '../kit/cast.js';
import { Poses, over } from '../kit/poses.js';
import { aimAt, focusOn } from '../kit/camera.js';
import { noise1 } from '../kit/core.js';
import { kf, F } from '../kit/edit_fx.js';
import { checkerTex } from '../kit/edit_tex.js';
import { snapshot, radialGlowTex } from '../kit/edit_snap.js';
import { applyEnv } from '../kit/materials.js';

function grokPortrait(ctx) {
  const s = new THREE.Scene(); s.background = new THREE.Color('#0a0a0b');
  applyEnv(s, { intensity: 0.35 });
  const g = makeCast('grok'); g.place(0, 0, -0.25); s.add(g.root);
  g.setPose(over(Poses.stand(0.4), { armL: [2.25, -0.8, 0.3], armR: [0.25, 0.1, 0], headX: 0.12, headY: -0.15, headZ: 0.1, spineX: 0.12, spineY: -0.1 }));
  const k = new THREE.DirectionalLight('#ffffff', 3.2); k.position.set(-1.5, 2.5, 3); s.add(k);
  const r = new THREE.DirectionalLight('#ffffff', 1.6); r.position.set(2, 1.5, -2); s.add(r);
  s.add(new THREE.HemisphereLight('#ffffff', '#111111', 0.5));
  const hw = g.headWorld();
  const cam = new THREE.PerspectiveCamera(30, 0.75, 0.05, 30);
  cam.fov = 21; cam.position.set(hw.x + 0.1, hw.y - 0.05, hw.z + 3.2); cam.lookAt(hw.x, hw.y - 0.34, hw.z);
  return snapshot(ctx, s, cam, 384, 512);
}

export default {
  id: 's36',
  build(ctx) {
    const scene = new THREE.Scene(); scene.background = new THREE.Color('#000');
    applyEnv(scene, { intensity: 0.25 });
    const PY = 2.15, PW = 0.95, PH = 1.27;
    // back wall + warm glow
    const wall = new THREE.Mesh(new THREE.PlaneGeometry(20, 12), new THREE.MeshStandardMaterial({ color: '#040303', roughness: 0.95 }));
    wall.position.set(0, 4, 0); scene.add(wall);
    const glow = new THREE.Mesh(new THREE.PlaneGeometry(3.6, 3.6), new THREE.MeshBasicMaterial({ map: radialGlowTex('#6b3a0a'), transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, color: new THREE.Color(0.6, 0.6, 0.6) }));
    glow.position.set(0, PY - 0.1, 0.01); scene.add(glow);
    // portrait + gold frame
    const pic = new THREE.Mesh(new THREE.PlaneGeometry(PW, PH), new THREE.MeshBasicMaterial({ map: grokPortrait(ctx), color: new THREE.Color(0.72, 0.72, 0.72) }));
    pic.position.set(0, PY, 0.04); scene.add(pic);
    const gold = new THREE.MeshStandardMaterial({ color: '#c08a3a', metalness: 0.85, roughness: 0.35, emissive: '#3a2208', emissiveIntensity: 0.6 });
    const bw = 0.028;
    for (const [w, h, x, y] of [[PW + 2 * bw, bw, 0, PH / 2 + bw / 2], [PW + 2 * bw, bw, 0, -PH / 2 - bw / 2], [bw, PH, -PW / 2 - bw / 2, 0], [bw, PH, PW / 2 + bw / 2, 0]]) {
      const b = new THREE.Mesh(new THREE.BoxGeometry(w, h, 0.04), gold); b.position.set(x, PY + y, 0.04); scene.add(b);
    }
    // checker floor
    const ft = checkerTex(8); ft.wrapS = ft.wrapT = THREE.RepeatWrapping; ft.repeat.set(4, 4); ft.anisotropy = 8;
    const floorMat = new THREE.MeshStandardMaterial({ map: ft, roughness: 0.5, color: new THREE.Color(0, 0, 0) });
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(12, 12), floorMat); floor.rotation.x = -Math.PI / 2; floor.position.set(0, 0, 4); floor.receiveShadow = true; scene.add(floor);
    // ChatGPT
    const gpt = makeCast('chatgpt', { scale: 0.72 }); scene.add(gpt.root);
    gpt.root.traverse((o) => { if (o.isMesh) o.castShadow = true; });
    // lights
    const key = new THREE.SpotLight('#fff6ea', 0, 14, 0.6, 0.5, 1.2); key.position.set(2.6, 4.2, 6.2); key.target.position.set(0.4, 0.6, 2.4);
    key.castShadow = true; key.shadow.mapSize.set(1024, 1024); scene.add(key, key.target);
    const fill = new THREE.DirectionalLight('#cfe0ff', 0.6); fill.position.set(-2, 2, 4); scene.add(fill);
    const rim = new THREE.DirectionalLight('#bfe0ff', 1.2); rim.position.set(-1.5, 2.5, -1); scene.add(rim);
    const gptGlow = new THREE.PointLight('#5cffb0', 0, 0.9, 2); scene.add(gptGlow);
    const camera = new THREE.PerspectiveCamera(35, ctx.aspect, 0.05, 60);
    const pos = new THREE.Vector3(), tgt = new THREE.Vector3(0, PY, 0);
    const P0 = new THREE.Vector3(0.0, PY, 3.6), P1 = new THREE.Vector3(-0.1, 1.75, 6.0);
    return {
      scene, camera,
      post: { shadowTint: [0.0, 0.006, 0.003], bloomStrength: 0.45, bloomThreshold: 0.85, exposure: 1.2, vignette: 0.6, saturation: 1.0, contrast: 1.1, grain: 0.03, dof: { aperture: 0.15, maxBlur: 4, range: 1.2 } },
      update(tl, dur, ctx) {
        const f = F(ctx), t = f / 30;
        const pull = kf([[1424, 0], [1457, 0.03], [1471, 1, 'inOutCubic']], f);
        pos.lerpVectors(P0, P1, pull);
        pos.x += 0.006 * noise1(t * 0.5, 1); pos.y += 0.006 * noise1(t * 0.5, 2);
        aimAt(camera, pos, tgt, { sx: 0.5, sy: kf([[1424, 0.5], [1458, 0.5], [1471, 0.22, 'inOutCubic']], f) });
        // ChatGPT rises into frame
        const rise = kf([[1466, 0], [1495, 1, 'outCubic']], f);
        gpt.place(0.25, 2.9, -0.32, 0.08 - 2.3 * (1 - rise));
        const arm = kf([[1478, 0], [1492, 1, 'outBack']], f);
        gpt.setPose(over(Poses.stand(t, { seed: 6 }), { armL: [2.35 * arm + 0.05, 0.95 * arm + 0.07, 0], armR: [0.1, 0.06, 0], headX: -0.06, headY: 0.1, headZ: -0.05 }));
        gpt.root.visible = f >= 1466;
        const hw = gpt.headWorld(); gptGlow.position.set(hw.x, hw.y, hw.z + 0.35); gptGlow.intensity = 1.2 * rise;
        key.intensity = 30 * kf([[1470, 0.35], [1495, 0.6], [1505, 0.6], [1511, 1, 'outQuad']], f);
        floorMat.color.setScalar(kf([[1504, 0], [1511, 1, 'outQuad']], f));
        focusOn(camera, f < 1470 ? tgt : hw);
        ctx.post.fade = kf([[1424, 1], [1427, 0, 'outQuad']], f);
      },
    };
  },
};

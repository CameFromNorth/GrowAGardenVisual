// Test rig (kit round 2). captureShot tl selects the page:
//  0: cloak side view  cape 0 / 1 / 2.5 / capeUp(fall) / run flutter      1: same from the back
//  2: bothHigh + lantern aloft (front)    3: bothHigh 3/4 view + broom two-hand grip + staff one hand
//  4: high priest + king faces (sneer / speak)
import * as THREE from 'three';
import { makeCharacter, Poses, gripProp } from '../kit/character.js';
import { makeLantern, makeBroom, makeStaff } from '../kit/props.js';
import { aimAt, V3 } from '../kit/core.js';

export default {
  id: 'test_kit2',
  build(ctx) {
    const page = Math.round(ctx.t + 1000);
    const scene = new THREE.Scene(); scene.background = new THREE.Color(0x2c3258);
    scene.add(new THREE.HemisphereLight(0xccd8ff, 0x554433, 1.5));
    const d = new THREE.DirectionalLight(0xffffff, 2.2); d.position.set(3, 5, 6); scene.add(d);
    const d2 = new THREE.DirectionalLight(0xffd0a0, 1.2); d2.position.set(-4, 3, -6); scene.add(d2);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(40, 40), new THREE.MeshStandardMaterial({ color: 0x40445a })); floor.rotation.x = -Math.PI / 2; scene.add(floor);
    const cam = new THREE.PerspectiveCamera(30, ctx.aspect, 0.1, 100);
    const items = [];
    let camSet;
    if (page <= 1) {
      const P = [(t) => ({}), (t) => ({ cape: 1 }), (t) => ({ cape: 2.5 }), (t) => Poses.fall(t), (t) => Poses.run(t)];
      P.forEach((f, i) => { const c = makeCharacter('elin'); c.place((i - 2) * 1.35, 0, page === 0 ? -Math.PI / 2 : Math.PI); if (i === 3) c.root.position.y = 0.5; scene.add(c.root); items.push({ c, f }); });
      camSet = () => { cam.fov = 40; aimAt(cam, V3(0, 1.6, 19), V3(0, 1.0, 0), { sy: 0.5 }); };
    } else if (page === 2 || page === 3) {
      const e = makeCharacter('elin'); e.place(page === 2 ? 0 : -0.9, 0, page === 2 ? 0 : 0.6); scene.add(e.root);
      const lan = makeLantern({ light: false, size: 1.3 }); scene.add(lan.group);
      items.push({ c: e, f: (t) => Poses.over(Poses.idle(t), Poses.holdLantern(t, { height: 'bothHigh' })), after: () => { gripProp(e, lan.group, { hands: 'both', mode: 'aloft', lift: 0.62 }); lan.setGlow(1, 0); } });
      if (page === 3) {
        const b = makeCharacter('bakerSon'); b.place(0.9, 0.3, -0.4); scene.add(b.root);
        const broom = makeBroom(); scene.add(broom);
        items.push({ c: b, f: (t) => Poses.over(Poses.idle(t), { armL: [0.9, -0.1, -1.2, 1.2], armR: [0.55, -0.2, -1.2, 1.5], grip: 1 }), after: () => gripProp(b, broom, { hands: 'both', mode: 'shaft' }) });
      }
      camSet = () => { cam.fov = 34; aimAt(cam, page === 2 ? V3(0, 1.6, 5.2) : V3(2.8, 1.6, 4.4), V3(0, 1.45, 0), { sy: 0.45 }); };
    } else {
      const pr = makeCharacter('highPriest'); pr.place(-0.75, 0, 0.15); scene.add(pr.root);
      const k = makeCharacter('king'); k.place(0.75, 0, -0.15); scene.add(k.root);
      const st = makeStaff(); scene.add(st);
      items.push({ c: pr, f: (t) => Poses.over(Poses.idle(t), { armR: [0.25, 0.2, 0, 0.5], grip: 1 }), ex: 'smirk', after: () => gripProp(pr, st, { hands: 'R', mode: 'shaft', dir: [0, 1, 0], slide: 0.2 }) });
      items.push({ c: k, f: (t) => Poses.idle(t), ex: 'pale' });
      camSet = () => { cam.fov = 30; aimAt(cam, V3(0, 2.3, 7.5), V3(0, 2.1, 0), { sy: 0.42 }); };
    }
    return { scene, camera: cam, post: { bloomStrength: 0.25, vignette: 0.1 },
      update(t) {
        items.forEach(({ c, f, after, ex }) => { c.setPose(Poses.over(Poses.idle(0.3), f(0.3))); c.setExpression(ex || 'neutral', 0.3, { blink: false }); if (after) after(); });
        camSet();
      } };
  },
};

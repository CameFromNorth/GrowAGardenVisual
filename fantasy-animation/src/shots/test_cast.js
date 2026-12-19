// Test rig: all presets + beasts in a lineup. Not part of the film.
import * as THREE from 'three';
import { makeCharacter, Poses, randomTownsperson } from '../kit/character.js';
import { makeLantern, keepUpright, makeStaff } from '../kit/props.js';
import { makeFireFox, makeStormHawk, makeStoneBear } from '../kit/beasts.js';

export default {
  id: 'test_cast',
  build(ctx) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x1c2240);
    const cam = new THREE.PerspectiveCamera(40, ctx.aspect, 0.1, 100);
    const names = ['elin', 'bakerSon', 'dukeDaughter', 'smallBoy', 'highPriest', 'king'];
    const chars = names.map((n, i) => { const c = makeCharacter(n); c.place(-2.5 + i * 1.0, 2.2, 0); scene.add(c.root); return c; });
    const towns = [0, 1, 2, 3, 4, 5].map((i) => { const c = randomTownsperson(i, { child: i % 2 === 0, rich: i % 3 === 0 }); c.place(-2.5 + i * 1.0, -0.6, 0); scene.add(c.root); return c; });
    const fox = makeFireFox(); fox.group.position.set(-2, -3.4, 0.5); scene.add(fox.group);
    const hawk = makeStormHawk(); hawk.group.position.set(0, -3.4, 0.5); scene.add(hawk.group);
    const bear = makeStoneBear({ scale: 0.6 }); bear.group.position.set(2, -3.4, 0); scene.add(bear.group);
    const lan = makeLantern(); chars[0].hand('R').add(lan.group);
    const staff = makeStaff(); chars[4].hand('R').add(staff); staff.rotation.x = Math.PI / 2;
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(30, 30), new THREE.MeshStandardMaterial({ color: 0x555566 })); floor.rotation.x = -Math.PI / 2; floor.position.y = -3.4; scene.add(floor);
    const key = new THREE.DirectionalLight(0xfff0e0, 2.0); key.position.set(2, 5, 6); scene.add(key);
    scene.add(new THREE.HemisphereLight(0x99aaff, 0x443322, 1.0));
    return { scene, camera: cam,
      update(t) {
        chars.forEach((c, i) => { c.setPose(i === 0 ? Poses.over(Poses.idle(t), Poses.holdLantern(t, { height: 'chest' })) : i === 4 ? Poses.over(Poses.idle(t), { armR: [0.5, 0.1, 0, 1.2] }) : Poses.idle(t, { seed: i })); c.setExpression(['sad', 'happy', 'smirk', 'awe', 'cold', 'stern'][i], t); });
        towns.forEach((c, i) => { c.setPose(Poses.idle(t, { seed: i })); c.setExpression('neutral', t); });
        keepUpright(lan.group); lan.setGlow(1, t);
        fox.update(t); hawk.update(t, { fly: 0.0 }); bear.update(t);
        cam.position.set(0, 0.0, 17); cam.lookAt(0, -0.4, 0);
      } };
  },
};

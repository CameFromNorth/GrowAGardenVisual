// s09 (8.833–9.517) title card: pure black picture; the four words (SO / WHAT'S / YOUR / MOVE) are drawn by overlay.js
// at the timeline's word starts (centred, ~128 px Montserrat ExtraBold), so they stay in sync with the voice.
export default {
  id: 's09',
  build(ctx) {
    const scene = new ctx.THREE.Scene();
    scene.background = new ctx.THREE.Color(0x000000);
    const camera = new ctx.THREE.PerspectiveCamera(40, ctx.aspect, 0.1, 10);
    return { scene, camera, post: { dof: false, bloomStrength: 0, vignette: 0, grain: 0 }, update() {},
      overlay(g, tl, dur, c) { g.save(); g.setTransform(1, 0, 0, 1, 0, 0); g.fillStyle = '#000'; g.fillRect(c.box.x, c.box.y, c.box.w, c.box.h); g.restore(); } };
  },
};

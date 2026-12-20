// s26 (36.767–36.900, frames 1103–1106): white flash. The Earth's swirl burnt to white: grey radial/rotational
// streak arcs on white, fading out frame by frame.
import { kf, F, flash, zoomBlur, speedLines } from '../kit/edit_fx.js';
import { buildEarthShot, earthAt } from './s25.js';

export default {
  id: 's26',
  build(ctx) {
    const e = buildEarthShot(ctx);
    return {
      scene: e.scene, camera: e.camera, post: { ...e.post, vignette: 0 },
      update(tl, dur, ctx) {
        const f = F(ctx);
        earthAt(e, f, ctx);
        e.sun.intensity = 3.4;
        ctx.post.exposure = 1.2;
        ctx.post.saturation = 0; ctx.post.lift = kf([[1103, 0.8], [1106, 0.97]], f); ctx.post.contrast = 1.6;
      },
      overlay(g, tl, dur, ctx) {
        const f = F(ctx), box = ctx.clip;
        zoomBlur(g, box, { amount: 0.35, rot: 0.9, cx: 0.32, cy: 0.6, n: 14 });
        flash(g, box, kf([[1103, 0.25], [1106, 0.75]], f), '#f5f8f9');
        speedLines(g, box, { seed: Math.round(f), col: '#8a8f94', n: 40, inner: 0.25, jitter: 0.4, width: 2.5, cx: 0.3, cy: 0.62, a: kf([[1103, 0.35], [1106, 0.08]], f), len: 0.25, scale: box.w / 1080, blur: 1.5 });
      },
    };
  },
};

// s31 (40.200–40.467, frames 1206–1213): glitch flashes between the clock and the fall.
// 1206–07 hard black/white negative of the clock shot (white edges on black), jumping · 1208 white · 1209 pale grey
// with a faint burst · 1210–11 black with white speed-line burst · 1212–13 white with black burst.
import { F, flash, speedLines, threshold, kf } from '../kit/edit_fx.js';
import { buildClockScene } from './s30.js';

export default {
  id: 's31',
  build(ctx) {
    const s = buildClockScene(ctx);
    return {
      scene: s.scene, camera: s.camera, post: { ...s.post, dof: false },
      update(tl, dur, ctx) {
        const f = Math.round(F(ctx));
        s.update(f === 1206 ? 1203 : 1199);
        if (f === 1207) { s.camera.rotateZ(0.5); s.camera.fov *= 0.75; s.camera.updateProjectionMatrix(); }
      },
      overlay(g, tl, dur, ctx) {
        const f = Math.round(F(ctx)), box = ctx.clip, sc = box.w / 1080;
        if (f <= 1207) {
          threshold(g, box, { level: 0.55 });
          g.save(); g.globalCompositeOperation = 'difference'; flash(g, box, 1, '#ffffff'); g.restore();
          if (f === 1207) { g.save(); g.globalCompositeOperation = 'multiply'; flash(g, box, 1, '#d8d8d8'); g.restore(); }
        } else if (f === 1208) flash(g, box, 1, '#f1f3f4');
        else if (f === 1209) {
          flash(g, box, 1, '#e6e8e9');
          speedLines(g, box, { seed: f, col: '#ffffff', n: 50, inner: 0.15, jitter: 0.3, width: 6, scale: sc, cx: 0.75, cy: 0.25, a: 0.7, blur: 4 });
          speedLines(g, box, { seed: f + 9, col: '#cfd2d4', n: 30, inner: 0.05, jitter: 0.1, width: 14, scale: sc, cx: 0.45, cy: 0.35, a: 0.6, len: 0.3, blur: 10 });
        } else if (f <= 1211) {
          flash(g, box, 1, '#060606');
          speedLines(g, box, { seed: f, col: '#ffffff', n: 110, inner: 0.25, jitter: 0.35, width: 4, scale: sc, cx: 0.4, cy: 0.42, a: f === 1210 ? 0.9 : 0.6 });
          speedLines(g, box, { seed: f + 3, col: '#9a9a9a', n: 12, inner: 0.02, jitter: 0.05, width: 22, scale: sc, cx: 0.42, cy: 0.42, len: 0.18, blur: 12 });
        } else {
          flash(g, box, 1, '#eceeef');
          speedLines(g, box, { seed: f, col: '#111', n: 120, inner: 0.3, jitter: 0.35, width: 4, scale: sc, cx: 0.5, cy: 0.38, a: f === 1212 ? 0.85 : 0.95 });
          if (f === 1213) speedLines(g, box, { seed: f + 1, col: '#444', n: 10, inner: 0.02, jitter: 0.06, width: 30, scale: sc, cx: 0.5, cy: 0.42, len: 0.2, blur: 14 });
        }
      },
    };
  },
};

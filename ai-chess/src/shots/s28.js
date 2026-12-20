// s28 (38.000–38.200, frames 1140–1145): speed-line flash.
// 1140–41: black frame, white radial speed lines, the hug image as a white line-art ghost · 1142–43: white frame,
// black speed lines · 1144–45: grey radial zoom-smear on white, clearing toward the next shot.
import { F, flash, speedLines, threshold, zoomBlur, kf } from '../kit/edit_fx.js';
import { buildHugScene } from './s27.js';

export default {
  id: 's28',
  async build(ctx) {
    const s = await buildHugScene(ctx);
    return {
      scene: s.scene, camera: s.camera, post: { ...s.post, dof: false },
      update(tl, dur, ctx) { const f = F(ctx); s.pose(1139 + (f - 1139) * 0.5); s.frame(1139); s.camera.fov *= kf([[1140, 0.92], [1145, 0.7]], f); },
      overlay(g, tl, dur, ctx) {
        const f = F(ctx), box = ctx.clip, sc = box.w / 1080, fi = Math.round(f);
        if (fi <= 1141) {
          // ghost: edges of the hug image (bright parts) as white on black
          threshold(g, box, { level: 0.42 });
          g.save(); g.globalCompositeOperation = 'difference'; flash(g, box, 1, '#ffffff'); g.restore(); // invert
          threshold(g, box, { level: 0.5, invert: true });
          g.save(); g.globalCompositeOperation = 'multiply'; flash(g, box, fi === 1140 ? 1 : 0.55, '#ffffff'); g.restore();
          if (fi === 1141) { g.save(); g.globalAlpha = 0.45; g.fillStyle = '#000'; g.fillRect(box.x, box.y, box.w, box.h); g.restore(); }
          speedLines(g, box, { seed: fi, col: '#ffffff', n: 70, inner: 0.12, jitter: 0.35, width: 5, scale: sc, cy: 0.52 });
        } else if (fi <= 1143) {
          flash(g, box, 1, '#f4f6f7');
          speedLines(g, box, { seed: fi + 7, col: '#000', n: 80, inner: 0.18, jitter: 0.35, width: 5, scale: sc, cx: 0.48, cy: 0.5 });
        } else {
          flash(g, box, 1, '#f2f4f5');
          speedLines(g, box, { seed: fi + 3, col: '#333', n: 70, inner: 0.06, jitter: 0.3, width: 7, scale: sc, cx: 0.5, cy: 0.42, a: fi === 1144 ? 0.7 : 0.45, blur: 6 });
          zoomBlur(g, box, { amount: 0.25, cy: 0.42, n: 8 });
        }
      },
    };
  },
};

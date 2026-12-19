// 2D overlay: one-word-at-a-time captions, s01 hook headline, s25 end card, placeholder labels.
// Everything is a pure function of absolute time t.
import { clamp, lerp, ease, invLerp } from './kit/core.js';

export const FONT = "'Fredoka', 'Arial Rounded MT Bold', sans-serif";
const TINY = new Set(['a', 'an', 'the', 'of', 'in', 'to', 'on', 'at', 'by', 'its', 'as']);
const MIN_SHOW = 0.18;

/** Build caption display tokens from timeline (merging tiny/short words into a neighbour). */
export function buildCaptionTokens(timeline) {
  const tokens = [];
  for (const shot of timeline.shots) {
    const ws = shot.words || [];
    let groups = ws.map((w) => ({ text: w.w, start: w.start, end: w.end, n: 1 }));
    // forward-attach tiny words, else very short ones
    let changed = true;
    while (changed) {
      changed = false;
      for (let i = 0; i < groups.length; i++) {
        const gr = groups[i];
        const tiny = gr.n === 1 && TINY.has(gr.text.toLowerCase());
        const short = gr.end - gr.start < MIN_SHOW;
        if ((tiny || short) && groups.length > 1) {
          if (i < groups.length - 1 && groups[i + 1].start - gr.end < 0.25) {
            const nx = groups[i + 1];
            groups.splice(i, 2, { text: gr.text + ' ' + nx.text, start: gr.start, end: nx.end, n: gr.n + nx.n });
          } else if (i > 0) {
            const pv = groups[i - 1];
            groups.splice(i - 1, 2, { text: pv.text + ' ' + gr.text, start: pv.start, end: gr.end, n: gr.n + pv.n });
          } else continue;
          changed = true; break;
        }
      }
    }
    // display interval: from start until next token starts (if close), else end + 0.25 hold; never past shot end
    groups.forEach((g, i) => {
      const next = groups[i + 1];
      let showEnd = next && next.start - g.end < 0.45 ? next.start : g.end + 0.3;
      showEnd = Math.min(showEnd, shot.end - 0.02);
      tokens.push({ text: g.text, start: g.start - 0.03, end: showEnd, shot: shot.id });
    });
  }
  return tokens;
}

function outlinedText(g, text, x, y, size, { fill = '#ffffff', stroke = '#000000', strokeW = 0.16, shadow = true, align = 'center' } = {}) {
  g.font = `700 ${size}px ${FONT}`;
  g.textAlign = align; g.textBaseline = 'middle';
  g.lineJoin = 'round'; g.miterLimit = 2;
  if (shadow) {
    g.save(); g.shadowColor = 'rgba(0,0,0,0.55)'; g.shadowBlur = size * 0.22; g.shadowOffsetY = size * 0.08;
    g.strokeStyle = stroke; g.lineWidth = size * strokeW; g.strokeText(text, x, y); g.restore();
  }
  g.strokeStyle = stroke; g.lineWidth = size * strokeW; g.strokeText(text, x, y);
  g.fillStyle = fill; g.fillText(text, x, y);
}

function popScale(dt) {
  if (dt < 0) return 0;
  if (dt < 0.05) return lerp(0.78, 1.15, ease.outQuad(dt / 0.05));
  if (dt < 0.13) return lerp(1.15, 1.0, ease.inOutQuad((dt - 0.05) / 0.08));
  return 1;
}

export function drawCaptions(g, W, H, t, tokens) {
  const tok = tokens.find((k) => t >= k.start && t < k.end);
  if (!tok) return;
  const k = W / 1080;
  let size = 84 * k;
  const text = tok.text.replace(/[^A-Za-z0-9'’"\- ]/g, '');
  g.font = `700 ${size}px ${FONT}`;
  const maxW = W * 0.86;
  const tw = g.measureText(text).width;
  if (tw > maxW) size *= maxW / tw;
  const s = popScale(t - tok.start);
  g.save();
  g.translate(W / 2, H * 0.62);
  g.scale(s, s);
  outlinedText(g, text, 0, 0, size, { strokeW: 0.2 });
  g.restore();
}

export function drawHook(g, W, H, tLocal, dur) {
  const k = W / 1080;
  const inP = ease.outBack(clamp(tLocal / 0.3));
  const outP = 1 - ease.inCubic(clamp((tLocal - (dur - 0.28)) / 0.28));
  const a = clamp(tLocal / 0.15) * outP;
  if (a <= 0) return;
  let size = 86 * k;
  g.font = `700 ${size}px ${FONT}`;
  const widest = g.measureText('SPIRIT BEAST NEVER COME?').width;
  if (widest > W * 0.84) size *= (W * 0.84) / widest;
  const y0 = H * 0.135, lh = size * 1.14;
  g.save();
  g.globalAlpha = a;
  g.translate(W / 2, y0 + lh / 2);
  const sc = lerp(0.6, 1, inP) * lerp(0.92, 1, outP);
  g.scale(sc, sc);
  g.translate(0, -lh / 2);
  // soft dark pill behind
  const pw = W * 0.92, ph = lh * 2 + size * 0.55;
  g.save();
  g.shadowColor = 'rgba(0,0,0,0.6)'; g.shadowBlur = 40 * k;
  g.fillStyle = 'rgba(8,6,20,0.48)';
  roundRect(g, -pw / 2, -size * 0.78, pw, ph, ph * 0.3); g.fill();
  g.restore();
  outlinedText(g, 'WHY DID HER', 0, 0, size, { strokeW: 0.17 });
  // second line: gold key phrase + white rest
  g.font = `700 ${size}px ${FONT}`;
  const p1 = 'SPIRIT BEAST ', p2 = 'NEVER COME?';
  const w1 = g.measureText(p1).width, w2 = g.measureText(p2).width;
  const x0 = -(w1 + w2) / 2;
  outlinedText(g, p1.trim(), x0, lh, size, { fill: '#ffcf3a', align: 'left', strokeW: 0.17 });
  outlinedText(g, p2, x0 + w1, lh, size, { align: 'left', strokeW: 0.17 });
  g.restore();
}

export function drawEndCard(g, W, H, tLocal, dur) {
  const k = W / 1080;
  const items = [
    { text: 'TO BE CONTINUED', size: 74, y: 0.43, fill: '#ffffff', t0: 0.15 },
    { text: 'PART 2', size: 150, y: 0.52, fill: '#ffcf3a', t0: 0.45 },
    { text: 'THE CHAINED ONE', size: 84, y: 0.605, fill: '#ffcf3a', t0: 0.75 },
  ];
  for (const it of items) {
    const dt = tLocal - it.t0;
    if (dt < 0) continue;
    const s = popScale(dt);
    const a = clamp(dt / 0.1) * (1 - clamp((tLocal - (dur - 0.2)) / 0.2) * 0);
    g.save(); g.globalAlpha = a; g.translate(W / 2, H * it.y); g.scale(s, s);
    outlinedText(g, it.text, 0, 0, it.size * k, { fill: it.fill, strokeW: 0.16 });
    g.restore();
  }
}

export function drawPlaceholder(g, W, H, shot, tLocal) {
  const k = W / 1080;
  g.save();
  g.fillStyle = 'rgba(0,0,0,0.35)'; g.fillRect(0, H * 0.07, W, 150 * k);
  outlinedText(g, `PLACEHOLDER ${shot.id}`, W / 2, H * 0.07 + 50 * k, 60 * k, { fill: '#ff6a6a' });
  outlinedText(g, `env: ${shot.env}  ${tLocal.toFixed(2)}s`, W / 2, H * 0.07 + 110 * k, 36 * k, { fill: '#ffffff' });
  g.restore();
}

function roundRect(g, x, y, w, h, r) {
  g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r); g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath();
}

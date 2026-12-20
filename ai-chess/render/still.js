// npm run still -- --t 12.3 --out build/stills/x.png    |   --shot s04 --p 0.5   [--scale 0.5] [--jpg]
import fs from 'node:fs';
import path from 'node:path';
import { openEngine, parseArgs, loadTimeline, resolveTime, ROOT } from './lib.js';

const a = parseArgs();
const tl = loadTimeline();
if (a.test) { // --test test_faces --tl 1.0 : render a non-timeline test module
  const eng = await openEngine({ scale: parseFloat(a.scale || 1), msaa: parseInt(a.msaa || 4) });
  const out = path.resolve(ROOT, a.out || `build/stills/${a.test}.png`);
  fs.mkdirSync(path.dirname(out), { recursive: true });
  const t0 = Date.now();
  const extra = {};
  if (a.box) extra.box = String(a.box).includes(',') ? Object.fromEntries(['x', 'y', 'w', 'h'].map((k, i) => [k, +String(a.box).split(',')[i]])) : a.box;
  if (a.v) extra.variant = String(a.v);
  const tls = String(a.tl ?? 0).split(',').map(Number);
  for (const [i, tl0] of tls.entries()) {
    const o = tls.length > 1 ? out.replace(/(\.\w+)$/, `_${i}$1`) : out;
    const t1 = Date.now();
    fs.writeFileSync(o, await eng.captureShot(a.test, tl0, parseFloat(a.dur || 4), o.endsWith('.jpg') ? 'jpeg' : 'png', 0.93, extra));
    console.log('->', o, Date.now() - t1, 'ms');
  }
  await eng.close(); process.exit(0);
}
const times = String(a.t ?? '').includes(',') ? String(a.t).split(',').map(Number) : [resolveTime(tl, a)];
const eng = await openEngine({ scale: parseFloat(a.scale || 1), msaa: parseInt(a.msaa || 4) });
for (const [i, t] of times.entries()) {
  let out = a.out || `build/stills/still_${t.toFixed(2)}.png`;
  if (times.length > 1) out = out.replace(/(\.\w+)$/, `_${i}$1`);
  const outAbs = path.isAbsolute(out) ? out : path.join(ROOT, out);
  fs.mkdirSync(path.dirname(outAbs), { recursive: true });
  const t0 = Date.now();
  const buf = await eng.capture(t, outAbs.endsWith('.jpg') ? 'jpeg' : 'png', 0.95);
  fs.writeFileSync(outAbs, buf);
  console.log(`t=${t.toFixed(3)} -> ${outAbs} (${Date.now() - t0} ms)`);
}
await eng.close();

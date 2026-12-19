// npm run render [-- --from 0 --to 99 --scale 1 --workers 4 --out build/film.mp4 --frames <dir> --keep]
// Parallel headless workers render disjoint frame ranges to JPEG frames, then ffmpeg encodes H.264 + mixed audio.
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { spawnSync } from 'node:child_process';
import { openEngine, parseArgs, loadTimeline, ROOT, SCRATCH } from './lib.js';
import { startServer } from './server.js';
import { audioGraph } from './mux.js';

const a = parseArgs();
const tl = loadTimeline();
const fps = tl.fps;
const from = parseFloat(a.from ?? 0), to = Math.min(parseFloat(a.to ?? tl.duration), tl.duration);
const scale = parseFloat(a.scale ?? 1);
const workers = parseInt(a.workers ?? Math.max(1, Math.min(4, os.cpus().length)));
const out = path.resolve(ROOT, a.out ?? 'build/film.mp4');
const framesDir = path.resolve(a.frames ?? path.join(SCRATCH, 'frames', path.basename(out, '.mp4')));
const f0 = Math.round(from * fps), f1 = Math.round(to * fps); // [f0, f1)
const N = f1 - f0;
fs.mkdirSync(framesDir, { recursive: true });
for (const f of fs.readdirSync(framesDir)) if (f.endsWith('.jpg')) fs.unlinkSync(path.join(framesDir, f));
console.log(`render ${N} frames [${from}s, ${to}s) scale ${scale} with ${workers} workers -> ${framesDir}`);

const server = await startServer(0);
const t0 = Date.now();
let done = 0;
// contiguous chunks per worker (keeps shot builds per worker minimal)
const chunk = Math.ceil(N / workers);
await Promise.all(Array.from({ length: workers }, async (_, w) => {
  const s = f0 + w * chunk, e = Math.min(f1, s + chunk);
  if (s >= e) return;
  const eng = await openEngine({ scale, server });
  for (let f = s; f < e; f++) {
    const buf = await eng.capture(f / fps, 'jpeg', 0.94);
    fs.writeFileSync(path.join(framesDir, `f${String(f - f0).padStart(5, '0')}.jpg`), buf);
    done++;
    if (done % 30 === 0 || done === N) {
      const el = (Date.now() - t0) / 1000;
      process.stdout.write(`\r${done}/${N} frames, ${(el * 1000 / done).toFixed(0)} ms/frame wall, ETA ${((N - done) * el / done / 60).toFixed(1)} min   `);
    }
  }
  await eng.close();
}));
server.close();
const wall = (Date.now() - t0) / 1000;
console.log(`\nframes done in ${(wall / 60).toFixed(1)} min (${(wall * 1000 / N).toFixed(0)} ms/frame wall)`);

const g = audioGraph(from, to);
const args = ['-y', '-loglevel', 'error', '-framerate', String(fps), '-i', path.join(framesDir, 'f%05d.jpg'),
  ...(g ? g.inputs : []),
  ...(g ? ['-filter_complex', g.filter, '-map', '0:v', '-map', g.label, '-c:a', 'aac', '-b:a', '192k'] : []),
  '-c:v', 'libx264', '-crf', '17', '-preset', a.preset ?? 'slow', '-pix_fmt', 'yuv420p', '-r', String(fps),
  '-t', String(N / fps), '-movflags', '+faststart', out];
console.log('audio sources:', g ? g.sources.join(', ') : 'none');
const r = spawnSync('ffmpeg', args, { stdio: ['ignore', 'ignore', 'inherit'] });
if (r.status !== 0) { console.error('ffmpeg failed'); process.exit(1); }
if (!a.keep) fs.rmSync(framesDir, { recursive: true, force: true });
console.log('wrote', out);

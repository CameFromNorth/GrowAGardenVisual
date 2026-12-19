// Mix narration (+ music.wav, sfx.wav if present) and mux with a frame sequence or video.
// Used by render.js; can be run directly: node render/mux.js --video in.mp4 --out out.mp4 [--from 0 --to 99]
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { ROOT, parseArgs } from './lib.js';

/** Build the ffmpeg audio inputs + filter for [from,to). Returns { inputs:[], filter, label } or null. */
export function audioGraph(from, to, firstInputIndex = 1) {
  const b = (f) => path.join(ROOT, 'build', f);
  const srcs = [];
  if (fs.existsSync(b('narration.wav'))) srcs.push({ f: b('narration.wav'), gain: 0, kind: 'nar' });
  if (fs.existsSync(b('music.wav'))) srcs.push({ f: b('music.wav'), gain: -16, kind: 'mus' });
  if (fs.existsSync(b('sfx.wav'))) srcs.push({ f: b('sfx.wav'), gain: -8, kind: 'sfx' });
  if (!srcs.length) return null;
  const inputs = [];
  const parts = [];
  srcs.forEach((s, i) => {
    inputs.push('-i', s.f);
    const idx = firstInputIndex + i;
    parts.push(`[${idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,atrim=start=${from}:end=${to},asetpts=PTS-STARTPTS,volume=${s.gain}dB[${s.kind}]`);
  });
  const has = (k) => srcs.some((s) => s.kind === k);
  let mixIn = [];
  if (has('mus') && has('nar')) {
    // duck music further under the voice (sidechain) on top of the static -16 dB
    parts.push(`[nar]asplit=2[nar1][narsc]`);
    parts.push(`[mus][narsc]sidechaincompress=threshold=0.04:ratio=4:attack=30:release=400[musd]`);
    mixIn = ['[nar1]', '[musd]'];
  } else {
    if (has('nar')) mixIn.push('[nar]');
    if (has('mus')) mixIn.push('[mus]');
  }
  if (has('sfx')) mixIn.push('[sfx]');
  parts.push(`${mixIn.join('')}amix=inputs=${mixIn.length}:normalize=0:duration=longest,loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[aout]`);
  return { inputs, filter: parts.join(';'), label: '[aout]', sources: srcs.map((s) => path.basename(s.f)) };
}

if (process.argv[1] && process.argv[1].endsWith('mux.js')) {
  const a = parseArgs();
  const from = parseFloat(a.from || 0), to = parseFloat(a.to || 1e9);
  const g = audioGraph(from, to);
  const args = ['-y', '-i', a.video, ...(g ? g.inputs : []), ...(g ? ['-filter_complex', g.filter, '-map', '0:v', '-map', g.label, '-c:a', 'aac', '-b:a', '192k'] : []), '-c:v', 'copy', '-shortest', '-movflags', '+faststart', a.out];
  const r = spawnSync('ffmpeg', args, { stdio: 'inherit' });
  process.exit(r.status);
}

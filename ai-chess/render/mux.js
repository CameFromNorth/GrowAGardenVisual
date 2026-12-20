// Mux audio with a frame sequence or video. Default: the audio lead's finished build/mix.wav, muxed directly
// (-map 0:v -map 1:a -c:a aac -b:a 256k -shortest; offset with -ss for partial ranges). Only if mix.wav is missing,
// or with --stems, narration (+ music.wav, sfx.wav) are re-mixed here (legacy path).
// Used by render.js; can be run directly: node render/mux.js --video in.mp4 --out out.mp4 [--from 0 --to 99] [--stems]
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { ROOT, parseArgs } from './lib.js';

/** Build the ffmpeg audio inputs + filter for [from,to). Returns { inputs:[], filter, label } or null. */
export function audioGraph(from, to, firstInputIndex = 1) {
  const b = (f) => path.join(ROOT, 'build', f);
  const srcs = [];
  if (fs.existsSync(b('narration.wav'))) srcs.push({ f: b('narration.wav'), gain: 0, kind: 'nar' });
  if (fs.existsSync(b('music.wav'))) srcs.push({ f: b('music.wav'), gain: -8, kind: 'mus' });
  if (fs.existsSync(b('sfx.wav'))) srcs.push({ f: b('sfx.wav'), gain: -4, kind: 'sfx' });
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
    // duck music further under the voice (sidechain) on top of the static -8 dB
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

/** ffmpeg args for the audio of [from,to): { inputs, map, sources } or null. Video must be input 0. */
export function audioArgs(from, to, { stems = false } = {}) {
  const mix = path.join(ROOT, 'build', 'mix.wav');
  if (!stems && fs.existsSync(mix)) {
    return {
      inputs: [...(from > 0 ? ['-ss', String(from)] : []), '-i', mix],
      map: ['-map', '0:v', '-map', '1:a', '-c:a', 'aac', '-b:a', '256k', '-shortest'],
      sources: ['mix.wav'],
    };
  }
  const g = audioGraph(from, to);
  if (!g) return null;
  return { inputs: g.inputs, map: ['-filter_complex', g.filter, '-map', '0:v', '-map', g.label, '-c:a', 'aac', '-b:a', '256k', '-shortest'], sources: g.sources };
}

if (process.argv[1] && process.argv[1].endsWith('mux.js')) {
  const a = parseArgs();
  const from = parseFloat(a.from || 0), to = parseFloat(a.to || 1e9);
  const g = audioArgs(from, to, { stems: !!a.stems });
  const args = ['-y', '-i', a.video, ...(g ? g.inputs : []), ...(g ? g.map : []), '-c:v', 'copy', '-movflags', '+faststart', a.out];
  const r = spawnSync('ffmpeg', args, { stdio: 'inherit' });
  process.exit(r.status);
}

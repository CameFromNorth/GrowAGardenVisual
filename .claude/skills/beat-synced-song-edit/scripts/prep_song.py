#!/usr/bin/env python3
"""Prepare a song the user supplied for a short-form edit.

Finds the tempo, the beats and the main hit (the "drop"), picks the part of the
song worth using, cuts it, levels it and writes a beat grid the edit can follow.

    python3 prep_song.py music_in/song.mp3 --length 20

Writes into --out (default: next to the song, in prep/):
    <name>_cut.mp3    the chosen part, levelled, with short fades
    <name>_cut.wav    the same, uncompressed, for renderers
    <name>_grid.json  bpm, beats, downbeats, drop, strongest hits (clip time and song time)

Needs only ffmpeg and numpy. The input is always a local file: this script
never fetches audio from anywhere.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

SR = 22050
HOP = 256
NFFT = 1024
FPS = SR / HOP
# The flux of a windowed frame peaks while an attack is still entering the window, i.e. slightly
# before the frame centre reaches it. Measured on drum hits with known positions: 9.5 ms early.
ATTACK_LAG = 0.0095


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, **kw)


def decode(path: Path) -> np.ndarray:
    """Mono float32 samples at SR, decoded by ffmpeg (so any audio or video container works)."""
    try:
        raw = run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR),
                   "-f", "f32le", "-"]).stdout
    except subprocess.CalledProcessError as e:
        sys.exit(f"ffmpeg could not read {path}: {e.stderr.decode(errors='replace').strip()}")
    y = np.frombuffer(raw, dtype=np.float32)
    if len(y) < SR * 3:
        sys.exit(f"{path}: less than 3 seconds of audio, nothing to analyse")
    return y


def stft_mag(y: np.ndarray) -> np.ndarray:
    win = np.hanning(NFFT).astype(np.float32)
    n = 1 + (len(y) - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    out = np.empty((n, NFFT // 2 + 1), dtype=np.float32)
    for a in range(0, n, 4096):                       # chunked: keeps memory flat on long songs
        out[a:a + 4096] = np.abs(np.fft.rfft(y[idx[a:a + 4096]] * win, axis=1))
    return out


def frame_time(i):
    return (np.asarray(i) * HOP + NFFT / 2) / SR


def onset_envelopes(mag: np.ndarray):
    """Spectral flux over the whole band and over the bass alone (kicks and 808s carry the beat)."""
    logm = np.log1p(40.0 * mag)
    flux = np.maximum(0.0, np.diff(logm, axis=0, prepend=logm[:1]))
    freqs = np.fft.rfftfreq(NFFT, 1 / SR)
    full = flux.sum(axis=1)
    low = flux[:, freqs < 200].sum(axis=1)

    def norm(e):
        e = e - np.convolve(e, np.ones(int(FPS)) / int(FPS), mode="same")   # remove the slow trend
        e = np.maximum(0.0, e)
        return e / (e.std() + 1e-9)

    return norm(full), norm(low)


def estimate_tempo(env: np.ndarray, lo=70.0, hi=190.0) -> float:
    """Autocorrelation of the onset envelope, weighted towards ~125 bpm to settle octave errors."""
    n = len(env)
    f = np.fft.rfft(env, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac /= ac[0] + 1e-9
    lag_lo, lag_hi = int(FPS * 60 / hi), int(FPS * 60 / lo)
    lags = np.arange(lag_lo, lag_hi + 1)
    bpm = 60.0 * FPS / lags
    prior = np.exp(-0.5 * (np.log2(bpm / 125.0) / 0.9) ** 2)
    # a real tempo also correlates at twice its lag; reward that so half-bar patterns do not win
    score = (ac[lags] + 0.5 * ac[np.minimum(2 * lags, n - 1)]) * prior
    k = int(np.argmax(score))
    lag = float(lags[k])
    if 0 < k < len(lags) - 1:                           # parabolic refinement between integer lags
        a, b, c = score[k - 1], score[k], score[k + 1]
        d = a - 2 * b + c
        if d != 0:
            lag += 0.5 * (a - c) / d
    return 60.0 * FPS / lag


def track_beats(env: np.ndarray, bpm: float, tightness=100.0) -> np.ndarray:
    """Dynamic-programming beat tracker (Ellis 2007): beats sit on onsets and keep an even spacing."""
    period = FPS * 60.0 / bpm
    n = len(env)
    score = env.copy()
    back = np.full(n, -1, dtype=np.int64)
    lo, hi = int(round(period * 0.5)), int(round(period * 2.0))
    offs = np.arange(-hi, -lo + 1)
    penalty = -tightness * np.log(-offs / period) ** 2
    for i in range(hi, n):
        cand = score[i + offs] + penalty
        j = int(np.argmax(cand))
        if cand[j] > 0:
            score[i] = env[i] + cand[j]
            back[i] = i + offs[j]
    tail = score[int(n - period * 2):]
    i = int(n - period * 2) + int(np.argmax(tail))
    beats = [i]
    while back[beats[-1]] >= 0:
        beats.append(int(back[beats[-1]]))
    beats = np.array(beats[::-1])
    # drop the weak lead-in beats the tracker invents before the music really starts
    strong = env[beats] > 0.1 * np.median(env[beats])
    first = int(np.argmax(strong)) if strong.any() else 0
    return beats[first:]


def refine_beats(beat_frames: np.ndarray, env_low: np.ndarray, env_full: np.ndarray) -> np.ndarray:
    """Snap each beat to the onset peak next to it, then smooth so one odd onset cannot bend the grid."""
    env = env_low + 0.5 * env_full
    w = 3
    t = np.empty(len(beat_frames))
    for k, b in enumerate(beat_frames):
        a, e = max(1, b - w), min(len(env) - 1, b + w + 1)
        j = a + int(np.argmax(env[a:e]))
        y0, y1, y2 = env[j - 1], env[j], env[min(j + 1, len(env) - 1)]
        d = y0 - 2 * y1 + y2
        frac = 0.5 * (y0 - y2) / d if d != 0 else 0.0
        t[k] = frame_time(j + float(np.clip(frac, -0.5, 0.5)))
    t += ATTACK_LAG
    sm = t.copy()
    for k in range(len(t)):
        a, e = max(0, k - 6), min(len(t), k + 7)
        if e - a >= 4:
            p = np.polyfit(np.arange(a, e), t[a:e], 1)
            sm[k] = np.polyval(p, k)
    return sm


def fix_octave(bpm, beat_frames, env_low, loud, lo=70.0, hi=190.0):
    """Half/double check on the bass onsets of the loud part of the song.

    Bass hits halfway between the tracked beats mean the real tempo is double; bass on only every
    second tracked beat means it is half. Returns the corrected tempo (or the same one)."""
    b = beat_frames[loud[np.clip(beat_frames, 0, len(loud) - 1)]]
    if len(b) < 16:
        b = beat_frames
    if len(b) < 8:
        return bpm

    def level(frames):
        frames = np.clip(np.round(frames).astype(int), 2, len(env_low) - 3)
        return float(np.mean([env_low[f - 2:f + 3].max() for f in frames]))

    on = level(b)
    mid = level((b[:-1] + b[1:]) / 2)
    if mid > 0.6 * on and bpm * 2 <= hi + 10:
        return bpm * 2
    even, odd = level(b[0::2]), level(b[1::2])
    if min(even, odd) < 0.3 * max(even, odd) and bpm / 2 >= lo - 10:
        return bpm / 2
    return bpm


def band_energy(mag: np.ndarray):
    freqs = np.fft.rfftfreq(NFFT, 1 / SR)
    total = (mag ** 2).sum(axis=1)
    bass = (mag[:, freqs < 150] ** 2).sum(axis=1)
    return total, bass


def find_drop(beats: np.ndarray, total: np.ndarray, bass: np.ndarray, duration: float):
    """The beat where the song jumps from a quieter stretch into a sustained loud one.

    Scored as (loudness of the 8 beats after) x (how much louder that is than the 8 beats before),
    with the bass counted twice. Returns the beat index and every beat's score (for the report)."""
    ft = frame_time(np.arange(len(total)))

    def mean_between(e, t0, t1):
        a, b = np.searchsorted(ft, [t0, t1])
        return float(e[a:b].mean()) if b > a else 0.0

    period = float(np.median(np.diff(beats)))
    span = 8 * period
    lev = np.array([mean_between(total, b, b + span) for b in beats])
    ref = np.percentile(lev, 90) + 1e-12
    scores = np.zeros(len(beats))
    for k, b in enumerate(beats):
        if b - span < 0 or b + span > duration:
            continue
        after = mean_between(total, b, b + span) + 2 * mean_between(bass, b, b + span)
        before = mean_between(total, b - span, b) + 2 * mean_between(bass, b - span, b)
        rise = after / (before + 0.02 * (ref * 3))
        scores[k] = (rise - 1.0) * min(1.0, lev[k] / ref)
    k = int(np.argmax(scores))
    return (k if scores[k] > 0.15 else None), scores


def loudest_window(beats, total, length):
    """Fallback when the song has no clear drop: the loudest stretch of the asked length."""
    ft = frame_time(np.arange(len(total)))
    best, best_k = -1.0, 0
    for k, b in enumerate(beats):
        a, e = np.searchsorted(ft, [b, b + length])
        if e > a and ft[min(e, len(ft) - 1)] >= b + length - 0.5:
            m = float(total[a:e].mean())
            if m > best:
                best, best_k = m, k
    return best_k


def strongest_hits(env_full, t0, t1, count, min_gap=0.35):
    """The biggest onsets inside the clip: good places for flashes, zoom punches and hard cuts."""
    a, e = int((t0 * SR - NFFT / 2) / HOP), int((t1 * SR - NFFT / 2) / HOP)
    a, e = max(1, a), min(len(env_full) - 1, e)
    seg = env_full[a:e]
    peaks = [i for i in range(1, len(seg) - 1) if seg[i] > seg[i - 1] and seg[i] >= seg[i + 1]]
    peaks.sort(key=lambda i: -seg[i])
    chosen = []
    for i in peaks:
        t = float(frame_time(a + i)) + ATTACK_LAG
        if all(abs(t - c[0]) >= min_gap for c in chosen):
            chosen.append((t, float(seg[i])))
        if len(chosen) >= count:
            break
    top = chosen[0][1] if chosen else 1.0
    return sorted([(t, s / top) for t, s in chosen])


def cut_audio(src: Path, start: float, length: float, out_mp3: Path, out_wav: Path,
              normalize: bool, target_lufs=-14.0):
    fade_out = min(0.6, length / 8)
    chain = [f"afade=t=in:st=0:d=0.02", f"afade=t=out:st={length - fade_out:.3f}:d={fade_out:.3f}"]
    base = ["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.4f}", "-t", f"{length:.4f}", "-i", str(src), "-vn"]
    gain_db = 0.0
    if normalize:
        # two passes: measure, then one fixed gain. A fixed gain keeps the song's own dynamics,
        # so the drop still hits harder than the build (loudnorm's one-pass mode would flatten it).
        # loudnorm reports its measurement at log level "info", so this pass cannot run at "error"
        measure = ["ffmpeg", "-hide_banner", "-nostats", "-v", "info"] + base[3:]
        m = subprocess.run(measure + ["-af", ",".join(chain + [f"loudnorm=I={target_lufs}:TP=-1.0:print_format=json"]),
                                      "-f", "null", "-"], capture_output=True, text=True)
        txt = m.stderr[m.stderr.rfind("{"):m.stderr.rfind("}") + 1]
        try:
            st = json.loads(txt)
            gain_db = target_lufs - float(st["input_i"])
            headroom = -1.0 - float(st["input_tp"])
        except (ValueError, KeyError):
            sys.exit("could not measure the loudness of the cut (ffmpeg loudnorm gave no report); "
                     "re-run with --no-normalize to keep the song's own level")
        if gain_db <= headroom:
            chain.append(f"volume={gain_db:.2f}dB")
        else:
            # a quiet, peaky recording: the peaks would clip before the level is reached, so let a
            # limiter shave at most 6 dB off them and stop there rather than squash the track
            gain_db = min(gain_db, headroom + 6.0)
            chain += [f"volume={gain_db:.2f}dB",
                      "alimiter=limit=0.84:attack=3:release=60:level=disabled"]
    af = ",".join(chain)
    run(base + ["-af", af, "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(out_wav)])
    run(["ffmpeg", "-v", "error", "-y", "-i", str(out_wav), "-c:a", "libmp3lame", "-b:a", "256k", str(out_mp3)])
    return gain_db


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song", type=Path, help="local audio or video file the user supplied")
    ap.add_argument("--length", type=float, default=20.0, help="length of the cut in seconds (default 20)")
    ap.add_argument("--drop-at", type=float, default=0.7,
                    help="where in the cut the main hit lands, 0-1 (default 0.7: calm build-up, then the hit)")
    ap.add_argument("--start", type=float, help="force the cut to start at this song time (seconds)")
    ap.add_argument("--drop", type=float, help="force the main hit to this song time (seconds)")
    ap.add_argument("--bpm", type=float, help="force the tempo if the detected one is half or double")
    ap.add_argument("--hits", type=int, default=8, help="how many strongest hits to list (default 8)")
    ap.add_argument("--no-normalize", action="store_true", help="keep the song's own level (as mastered)")
    ap.add_argument("--out", type=Path, help="output directory (default: <song dir>/prep)")
    ap.add_argument("--analyse-only", action="store_true", help="write the grid, do not cut audio")
    a = ap.parse_args()

    if not a.song.is_file():
        sys.exit(f"{a.song}: no such file. The song has to be a file the user put there.")
    out = a.out or a.song.parent / "prep"
    out.mkdir(parents=True, exist_ok=True)
    stem = a.song.stem

    y = decode(a.song)
    duration = len(y) / SR
    mag = stft_mag(y)
    env_full, env_low = onset_envelopes(mag)
    env = env_full + env_low
    total, bass = band_energy(mag)
    bpm = a.bpm or estimate_tempo(env)
    frames = track_beats(env, bpm)
    if not a.bpm:
        sm = np.convolve(total, np.ones(int(FPS * 2)) / int(FPS * 2), mode="same")
        fixed = fix_octave(bpm, frames, env_low, sm >= np.median(sm))
        if fixed != bpm:
            bpm = fixed
            frames = track_beats(env, bpm)
    beats = refine_beats(frames, env_low, env_full)
    period = float(np.median(np.diff(beats)))
    bpm_out = 60.0 / period

    notes = []
    length = min(a.length, duration)
    if length < a.length:
        notes.append(f"song is only {duration:.1f}s long, cut shortened to that")

    # --- the main hit -------------------------------------------------------------------------
    if a.drop is not None:
        dk = int(np.argmin(np.abs(beats - a.drop)))
        drop_src = "forced"
    else:
        dk, _ = find_drop(beats, total, bass, duration)
        drop_src = "detected"
        if dk is None:
            lk = loudest_window(beats, total, length)
            dk = min(len(beats) - 1, lk + int(round(a.drop_at * length / period)))
            drop_src = "none-found"
            notes.append("no clear drop: used the loudest stretch instead, check the cut by ear")
    drop_t = float(beats[dk])

    # --- the cut --------------------------------------------------------------------------------
    if a.start is not None:
        start = max(0.0, a.start)
    else:
        # start on a bar line: a whole number of 4-beat bars before the drop
        bars_before = max(0, int(round(a.drop_at * length / period / 4)))
        sk = dk - 4 * bars_before
        while sk < 0:
            sk += 4
        start = float(beats[sk])
    if start + length > duration:
        start = max(0.0, duration - length)
        notes.append("cut moved earlier so it fits inside the song")
    end = start + length

    in_clip = (beats >= start - 1e-6) & (beats < end - 0.05)
    clip_beats = beats[in_clip] - start
    idx = np.flatnonzero(in_clip)
    # bar phase: the drop is beat 1 of a bar
    downbeats = [float(beats[i] - start) for i in idx if (i - dk) % 4 == 0]
    hits = strongest_hits(env_full, start, end, a.hits)

    grid = {
        "source": a.song.name,
        "duration": round(duration, 3),
        "bpm": round(bpm_out, 2),
        "beat_period": round(period, 4),
        "clip": {"start": round(start, 3), "end": round(end, 3), "length": round(length, 3)},
        "drop": {"song_time": round(drop_t, 3), "clip_time": round(drop_t - start, 3),
                 "in_clip": bool(start <= drop_t < end), "how": drop_src},
        "beats": [round(float(b), 3) for b in clip_beats],
        "downbeats": [round(b, 3) for b in downbeats],
        "hits": [{"clip_time": round(t - start, 3), "strength": round(s, 2)} for t, s in hits],
        "song_beats": [round(float(b), 3) for b in beats],
        "notes": notes,
    }

    if not a.analyse_only:
        gain = cut_audio(a.song, start, length, out / f"{stem}_cut.mp3", out / f"{stem}_cut.wav",
                         normalize=not a.no_normalize)
        grid["audio"] = {"mp3": f"{stem}_cut.mp3", "wav": f"{stem}_cut.wav",
                         "gain_db": round(gain, 2), "normalized": not a.no_normalize}
    (out / f"{stem}_grid.json").write_text(json.dumps(grid, indent=1))

    print(f"song      {a.song.name}  ({duration:.1f}s)")
    print(f"tempo     {bpm_out:.1f} bpm  (half {bpm_out / 2:.1f}, double {bpm_out * 2:.1f})")
    print(f"cut       {start:.2f}s -> {end:.2f}s  ({length:.1f}s)")
    print(f"main hit  {drop_t:.2f}s in the song = {drop_t - start:.2f}s in the cut  [{drop_src}]")
    print(f"beats     {len(clip_beats)} in the cut, {len(downbeats)} bar starts")
    for n in notes:
        print(f"note      {n}")
    print(f"written   {out}/{stem}_grid.json" + ("" if a.analyse_only else f", {stem}_cut.mp3, {stem}_cut.wav"))


if __name__ == "__main__":
    main()

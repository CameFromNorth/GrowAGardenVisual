#!/usr/bin/env python3
"""Final mix: dialogue + music (sidechain-ducked under the voice) + SFX -> mastered build/mix.wav
(48 kHz stereo 24-bit, -14 LUFS integrated, <= -1 dBTP) and build/mix.m4a (AAC 256k).

    python3 tools/mix.py [--bed-below-voice 3] [--duck 4] [--sfx-db -9] [--no-whisper]

Lay it on a video (video stream copied, our mix as the only audio):
    ffmpeg -y -i video.mp4 -i build/mix.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 256k -ar 48000 -shortest -movflags +faststart out.mp4
"""
import argparse
import os
import subprocess
import sys

import numpy as np
from scipy import signal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BUILD, SR, load_json, lufs, read, save_json, true_peak_db, write  # noqa: E402

REF = {"integrated": -14.1, "true_peak": -5.9, "dialogue_section": -15.0, "music_section": -12.9,
       "voice_stem_dialogue": -18.0, "music_stem_dialogue": -18.5, "music_stem_outro": -14.4}


def env_follow(x, att=0.012, rel=0.25):
    p = np.abs(x).max(axis=0) if x.ndim == 2 else np.abs(x)
    nb = -(-len(p) // 48)
    blk = np.pad(p, (0, nb * 48 - len(p))).reshape(nb, 48).max(1)
    ca, cr = np.exp(-48 / (att * SR)), np.exp(-48 / (rel * SR))
    e, out = 0.0, np.empty(nb)
    for i, v in enumerate(blk):
        c = ca if v > e else cr
        e = c * e + (1 - c) * v
        out[i] = e
    return np.repeat(out, 48)[: len(p)]


def limiter(x, ceil_db, look=0.003, rel=0.08):
    ceil = 10 ** (ceil_db / 20)
    pk = np.abs(x).max(axis=0)
    need = np.minimum(1.0, ceil / np.maximum(pk, 1e-12))
    W = int(look * SR)
    from scipy.ndimage import minimum_filter1d
    g = minimum_filter1d(need, 2 * W + 1)
    # release smoothing (attack instant via the min-filter look-ahead)
    a = np.exp(-1 / (rel * SR))
    g2 = signal.lfilter([1 - a], [1, -a], g, zi=[g[0] * a])[0]
    g = np.minimum(g, g2)
    ker = np.hanning(W * 2 + 1)
    ker /= ker.sum()
    g = np.convolve(np.pad(g, W, mode="edge"), ker, mode="valid")
    return x * g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bed-below-voice", type=float, default=0.5, help="LU the music bed sits under the voice")
    ap.add_argument("--duck", type=float, default=3.0, help="max dB of sidechain ducking under the voice")
    ap.add_argument("--sfx-db", type=float, default=-9.0, help="SFX bus gain (dB)")
    ap.add_argument("--target", type=float, default=-14.0)
    ap.add_argument("--tp", type=float, default=-1.0)
    ap.add_argument("--no-whisper", action="store_true")
    a = ap.parse_args()
    tl = load_json(os.path.join(BUILD, "timeline.json"))
    dur = tl["duration"]
    n = int(round(dur * SR))
    fit = lambda x: np.pad(x, ((0, 0), (0, max(0, n - x.shape[1]))))[:, :n]
    voc = fit(read(os.path.join(BUILD, "narration.wav")))
    mus = fit(read(os.path.join(BUILD, "music.wav"))) if os.path.exists(os.path.join(BUILD, "music.wav")) else np.zeros((2, n))
    sfx = fit(read(os.path.join(BUILD, "sfx.wav"))) if os.path.exists(os.path.join(BUILD, "sfx.wav")) else np.zeros((2, n))
    drop = float(tl["grid"]["outro_start"])
    dlg_end = max([w["end"] for w in tl["words"]] + [1.0])
    d0, d1 = 0, int(min(drop, dlg_end + 0.1) * SR)

    Lv = lufs(voc[:, d0:d1])
    Lb = lufs(mus[:, d0:d1])
    gm = 10 ** (((Lv - a.bed_below_voice) - Lb) / 20)
    mus = mus * gm
    # sidechain: voice envelope -> music gain (smooth, up to --duck dB)
    e = env_follow(voc)
    thr = 10 ** (-38 / 20) * np.abs(voc).max()
    amt = np.clip((20 * np.log10(e + 1e-9) - 20 * np.log10(thr)) / 12, 0, 1)
    duck = 10 ** (-a.duck * amt / 20)
    mus_d = mus * duck
    gs = 10 ** (a.sfx_db / 20)
    mix = voc + mus_d + sfx * gs
    mix = signal.sosfilt(signal.butter(2, 25, "high", fs=SR, output="sos"), mix, axis=-1)
    # loudness + true-peak loop
    for it in range(6):
        L = lufs(mix)
        mix = mix * 10 ** ((a.target - L) / 20)
        mix = limiter(mix, a.tp - 0.4 - 0.2 * it)
        tp = true_peak_db(mix)
        L2 = lufs(mix)
        if abs(L2 - a.target) < 0.15 and tp <= a.tp:
            break
    f = int(0.004 * SR)
    mix[:, :f] *= np.linspace(0, 1, f)
    mix[:, -int(0.05 * SR):] *= np.linspace(1, 0, int(0.05 * SR))
    write(os.path.join(BUILD, "mix.wav"), mix)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(BUILD, "mix.wav"), "-c:a", "aac", "-b:a", "256k",
                    "-ar", "48000", os.path.join(BUILD, "mix.m4a")], check=True)
    g_total = 10 ** ((lufs(mix) - lufs(voc + mus_d + sfx * gs)) / 20)
    rep = {"integrated_lufs": round(lufs(mix), 2), "true_peak_dbtp": round(true_peak_db(mix), 2),
           "dialogue_section_lufs": round(lufs(mix[:, :int(drop * SR)]), 2),
           "music_section_lufs": round(lufs(mix[:, int(drop * SR):]), 2),
           "voice_stem_in_mix_dialogue": round(lufs(voc[:, d0:d1] * g_total), 2),
           "music_stem_in_mix_dialogue": round(lufs(mus_d[:, d0:d1] * g_total), 2),
           "music_stem_in_mix_outro": round(lufs(mus_d[:, int(drop * SR):] * g_total), 2),
           "sfx_stem_in_mix": round(lufs(sfx * gs * g_total), 2),
           "settings": {"bed_below_voice": a.bed_below_voice, "duck_db": a.duck, "sfx_db": a.sfx_db},
           "reference": REF}
    if not a.no_whisper:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from measure import wer, whisper
        hyp = whisper(mix.mean(0)[: int(drop * SR)], model="medium.en")
        ref = " ".join(s["line"] for s in tl["shots"] if s.get("line"))
        rep["whisper_mix"] = hyp
        rep["whisper_mix_wer"] = round(wer(ref, hyp), 3)
    save_json(os.path.join(BUILD, "mix_report.json"), rep)
    for k, v in rep.items():
        if k != "reference":
            print(f"  {k}: {v}")
    print("  reference:", REF)


if __name__ == "__main__":
    main()

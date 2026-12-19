#!/usr/bin/env python3
"""Objective QA for build/music.wav + build/sfx.wav against the timeline.

    python3 audio/analyze.py [--timeline build/timeline.json] [--dir build] [--png-dir DIR]
"""
import argparse
import json
import os

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def db(x):
    return 20 * np.log10(max(x, 1e-10))


def centroid(seg, sr):
    m = seg.mean(axis=1)
    if len(m) < 4096:
        return 0.0
    n = 8192
    hop = 4096
    acc = np.zeros(n // 2 + 1)
    w = np.hanning(n)
    for i in range(0, len(m) - n, hop):
        acc += np.abs(np.fft.rfft(m[i:i + n] * w)) ** 2
    f = np.fft.rfftfreq(n, 1 / sr)
    mag = np.sqrt(acc)
    return float((f * mag).sum() / (mag.sum() + 1e-12))


def band_share(seg, sr, lo=2000):
    m = seg.mean(axis=1)
    X = np.abs(np.fft.rfft(m)) ** 2
    f = np.fft.rfftfreq(len(m), 1 / sr)
    return float(X[f >= lo].sum() / (X.sum() + 1e-20))


PCS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def chroma_top(seg, sr, k=4):
    """Strongest pitch classes (60 Hz - 2 kHz) -- sanity check that the harmony is what was written."""
    m = seg.mean(axis=1)
    if len(m) < 8192:
        return ""
    X = np.abs(np.fft.rfft(m * np.hanning(len(m)))) ** 2
    f = np.fft.rfftfreq(len(m), 1 / sr)
    sel = (f > 60) & (f < 2000)
    pc = np.round(12 * np.log2(f[sel] / 440.0)).astype(int) % 12
    pc = (pc + 9) % 12
    ch = np.bincount(pc, weights=X[sel], minlength=12)
    ch /= ch.max()
    top = np.argsort(ch)[::-1][:k]
    return " ".join(f"{PCS[i]}" for i in top if ch[i] > 0.15)


def clicks(x, sr):
    d = np.abs(np.diff(x, axis=0)).max(axis=1)
    # local robust level of the derivative (50 ms windows)
    w = int(0.05 * sr)
    k = len(d) // w
    blocks = d[:k * w].reshape(k, w)
    med = np.median(blocks, axis=1) + 1e-6
    mx = blocks.max(axis=1)
    ratio = mx / med
    worst = np.argsort(ratio)[-5:][::-1]
    return d.max(), np.percentile(d, 99.99), [(round(i * w / sr, 2), round(float(ratio[i]), 1),
                                                round(float(mx[i]), 4)) for i in worst]


def spectrogram_png(x, sr, shots, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = x.mean(axis=1)
    fig, ax = plt.subplots(2, 1, figsize=(22, 9), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    Pxx, freqs, bins, im = ax[0].specgram(m, NFFT=4096, Fs=sr, noverlap=3072, cmap="magma", vmin=-150, vmax=-40,
                                          scale="dB")
    ax[0].set_yscale("symlog", linthresh=200)
    ax[0].set_ylim(20, 16000)
    ax[0].set_ylabel("Hz")
    ax[0].set_title(title)
    hop = int(0.05 * sr)
    env = [db(np.sqrt(np.mean(m[i:i + hop] ** 2))) for i in range(0, len(m) - hop, hop)]
    ax[1].plot(np.arange(len(env)) * 0.05, env, lw=0.7)
    ax[1].set_ylim(-80, 0)
    ax[1].set_ylabel("RMS dB")
    for s in shots:
        for a in ax:
            a.axvline(s["start"], color="cyan", lw=0.5, alpha=0.6)
        ax[0].text(s["start"] + 0.1, 14000, s["id"], color="cyan", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=80)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeline", default=os.path.join(ROOT, "build", "timeline.json"))
    ap.add_argument("--dir", default=os.path.join(ROOT, "build"))
    ap.add_argument("--png-dir", default=None)
    ap.add_argument("--narration", default=os.path.join(ROOT, "build", "narration.wav"))
    args = ap.parse_args()
    tl = json.load(open(args.timeline))
    shots = tl["shots"]
    files = {}
    for name in ("music", "sfx"):
        x, sr = sf.read(os.path.join(args.dir, f"{name}.wav"), always_2d=True)
        files[name] = x
        dur = len(x) / sr
        print(f"== {name}.wav: sr={sr} ch={x.shape[1]} dur={dur:.4f}s (timeline {tl['duration']}) "
              f"peak={db(np.abs(x).max()):.2f} dBFS  rms={db(np.sqrt(np.mean(x ** 2))):.1f} dB  "
              f"nan={not np.isfinite(x).all()}  dc=({x[:, 0].mean():.2e},{x[:, 1].mean():.2e})  "
              f"first={np.abs(x[:5]).max():.1e} last={np.abs(x[-5:]).max():.1e}")
        mx, p, worst = clicks(x, sr)
        print(f"   max sample jump {mx:.4f}, 99.99%ile {p:.4f}; top jump/median-ratio windows (t, ratio, max): {worst}")
        if args.png_dir:
            os.makedirs(args.png_dir, exist_ok=True)
            spectrogram_png(x, sr, shots, os.path.join(args.png_dir, f"{name}_spectrogram.png"), f"{name}.wav")
    nar = None
    if os.path.exists(args.narration):
        nar, _ = sf.read(args.narration, always_2d=True)
    print(f"\n{'shot':5} {'start':>6} {'music dB':>9} {'mus peak':>8} {'centroid':>8} {'>2k %':>6} {'sfx dB':>7}"
          f" {'sfx peak':>8} {'mus@speech':>10} {'narr dB':>7}  chroma(music)")
    for s in shots:
        a, b = int(s["start"] * sr), int(s["end"] * sr)
        mseg, xseg = files["music"][a:b], files["sfx"][a:b]
        if s.get("audioStart") is not None:
            sa, sb = int(s["audioStart"] * sr), int(s["audioEnd"] * sr)
            ms = db(np.sqrt(np.mean(files["music"][sa:sb] ** 2)))
            nd = db(np.sqrt(np.mean(nar[sa:sb] ** 2))) if nar is not None else float("nan")
        else:
            ms, nd = float("nan"), float("nan")
        print(f"{s['id']:5} {s['start']:6.2f} {db(np.sqrt(np.mean(mseg ** 2))):9.1f} {db(np.abs(mseg).max()):8.1f}"
              f" {centroid(mseg, sr):8.0f} {100 * band_share(mseg, sr):6.1f} {db(np.sqrt(np.mean(xseg ** 2))):7.1f}"
              f" {db(np.abs(xseg).max()):8.1f} {ms:10.1f} {nd:7.1f}  {chroma_top(mseg, sr)}")
    m = files["music"]
    for lab, a, b in [("s11 after cut", 41.7, 43.98), ("s19 tail beat", 74.9, 75.45), ("s17 body", 63.7, 67.9)]:
        if b <= len(m) / sr:
            print(f"   {lab:14} [{a:.2f}-{b:.2f}] music rms {db(np.sqrt(np.mean(m[int(a * sr):int(b * sr)] ** 2))):.1f} dB")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Render the SFX cue sheet to build/sfx.wav (48 kHz stereo, 24-bit).

    python3 tools/sfx.py                      # cues = timeline.json "sfx" (from the script)
    python3 tools/sfx.py --cues my_cues.json  # explicit cue sheet: [{"t":11.25,"name":"error","gain":-6,"pan":0}, ...]
    python3 tools/sfx.py --demo               # every sound once -> build/sfx_demo/<name>.wav + sheet.png

Cue fields: t (s; for riser/reverse_swell = when it LANDS), name (audio/sfxlib.py), gain (dB, 0 = peak 0 dBFS
before the mix's SFX bus gain), pan (-1..1), any generator params (e.g. "dur": 0.5).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BUILD, SR, load_json, write  # noqa: E402
from sfxlib import SFX, render_sfx  # noqa: E402
from synth import rng  # noqa: E402


def demo():
    d = os.path.join(BUILD, "sfx_demo")
    os.makedirs(d, exist_ok=True)
    reel = []
    for name, fn in SFX.items():
        y = fn(rng("demo-" + name))
        write(os.path.join(d, name + ".wav"), 0.7 * y)
        reel += [0.7 * y, np.zeros((2, int(0.4 * SR)))]
    allx = np.concatenate(reel, axis=1)
    write(os.path.join(d, "all.wav"), allx)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import librosa
        import librosa.display
        names = list(SFX)
        fig, ax = plt.subplots(len(names), 1, figsize=(10, 2 * len(names)))
        for a, name in zip(ax, names):
            y = SFX[name](rng("demo-" + name)).mean(0)
            S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=2048, hop_length=256)), ref=np.max)
            librosa.display.specshow(S, sr=SR, hop_length=256, x_axis="time", y_axis="log", ax=a, vmin=-70)
            a.set_title(name, fontsize=9)
        plt.tight_layout()
        plt.savefig(os.path.join(d, "sheet.png"), dpi=50)
    except Exception as e:  # plotting is optional
        print("no sheet:", e)
    print("wrote", d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cues")
    ap.add_argument("--timeline", default=os.path.join(BUILD, "timeline.json"))
    ap.add_argument("--out", default=os.path.join(BUILD, "sfx.wav"))
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        return demo()
    tl = load_json(a.timeline)
    cues = load_json(a.cues) if a.cues else tl.get("sfx", [])
    y = render_sfx(cues, tl["duration"])
    pk = np.abs(y).max()
    if pk > 0.99:
        y *= 0.99 / pk
    write(a.out, y)
    print(f"[sfx] {len(cues)} cues -> {a.out} (peak {20*np.log10(pk+1e-9):.1f} dBFS)")


if __name__ == "__main__":
    main()

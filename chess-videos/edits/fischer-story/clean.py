"""Takes room noise out of a voice recording before clone.py learns it (the engine copies the sound of the room with the voice).

clean.py IN.wav OUT.wav [dB]        dB = at most this much is taken away (24); the little that stays is even, so nothing warbles

DeepFilterNet 0.5.6, one program file that runs here on the CPU and sends nothing anywhere:
  mkdir -p build/clean && curl -L -o build/clean/deep-filter https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-x86_64-unknown-linux-musl && chmod +x build/clean/deep-filter"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

TOOL = Path(__file__).resolve().parents[2] / "build/clean/deep-filter"
LIMIT = 24


def clean(x, sr, limit=LIMIT):
    """mono array in, the same length out"""
    from math import gcd
    g = gcd(sr, 48000)
    y = x if sr == 48000 else signal.resample_poly(x, 48000 // g, sr // g)
    with tempfile.TemporaryDirectory() as d:
        a = Path(d) / "a.wav"
        sf.write(str(a), np.concatenate([np.zeros(4800), y, np.zeros(9600)]).astype(np.float32), 48000, subtype="PCM_16")
        subprocess.run([str(TOOL), "-D", "-a", str(limit), "-o", d + "/out", str(a)], check=True, capture_output=True)
        z = sf.read(d + "/out/a.wav")[0][4800:4800 + len(y)]
    if sr != 48000:
        z = signal.resample_poly(z, sr // g, 48000 // g)
    return np.pad(z, (0, max(0, len(x) - len(z))))[:len(x)]


if __name__ == "__main__":
    x, sr = sf.read(sys.argv[1])
    x = signal.sosfiltfilt(signal.butter(2, 55, "hp", fs=sr, output="sos"), x if x.ndim == 1 else x.mean(1))
    sf.write(sys.argv[2], clean(x, sr, *map(float, sys.argv[3:4])).astype(np.float32), sr, subtype="PCM_24")

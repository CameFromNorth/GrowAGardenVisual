#!/usr/bin/env python3
"""Numeric audio QA of a rendered Stil 2 video (nobody can listen here):
loudness, peaks, clipping, spectrum balance, and onset sync against the timeline's hit points.
  audio_check2.py out2/demo-philidor_1080x1080.mp4 scripts2/demo-philidor.json"""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np, soundfile as sf, pyloudnorm as pyln  # noqa: E401,E402
from scipy import signal  # noqa: E402
from engine2 import timeline as T  # noqa: E402

video, script = sys.argv[1], sys.argv[2]
wav = ROOT / "build" / "style2" / "audio_check.wav"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vn", "-ac", "2", "-ar", "48000", str(wav)], check=True)
x, sr = sf.read(str(wav))
lufs = pyln.Meter(sr).integrated_loudness(x)
tp = 20 * np.log10(np.abs(signal.resample_poly(x, 4, 1, axis=0)).max())
print(f"integrated {lufs:.2f} LUFS | sample peak {20*np.log10(np.abs(x).max()):.2f} dBFS | true peak {tp:.2f} dBTP"
      f" | samples >= -0.1 dBFS: {(np.abs(x) >= 0.989).sum()} | duration {len(x)/sr:.2f}s")
m = x.mean(1)
f, P = signal.welch(m, sr, nperseg=8192)
bands = [(20, 80), (80, 250), (250, 2000), (2000, 8000), (8000, 20000)]
tot = P.sum()
print("spectrum share: " + "  ".join(f"{a}-{b}Hz {100*P[(f>=a)&(f<b)].sum()/tot:.0f}%" for a, b in bands))
# short-term loudness profile (3 s windows)
st = [pyln.Meter(sr, block_size=0.4).integrated_loudness(x[i:i + 3 * sr]) for i in range(0, len(x) - 3 * sr, 3 * sr)]
print("3 s loudness: " + " ".join(f"{v:.0f}" for v in st))
# onsets (spectral flux) vs timeline hit points
hop, n = 512, 2048
fr = np.lib.stride_tricks.sliding_window_view(m, n)[::hop] * np.hanning(n)
S = np.log(np.abs(np.fft.rfft(fr, axis=1)) + 1e-6)
flux = np.maximum(0, np.diff(S, axis=0)).sum(1)
ts = (np.arange(len(flux)) + 1) * hop / sr
th = np.median(flux) + 2 * flux.std()
on = [ts[i] for i in range(1, len(flux) - 1) if flux[i] > th and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1]]
tl = T.compile_script(T.load(script))
hits = sorted(set([round(t, 3) for t, k, p in tl.sfx if k in ("move", "capture", "flash", "mate", "shatter")]
                  + [round(t, 3) for t, s in tl.kicks]))
offs = [min(on, key=lambda o: abs(o - h)) - h for h in hits]
print(f"{len(on)} onsets; timeline hit points {len(hits)}; |offset| median {1000*np.median(np.abs(offs)):.0f} ms, "
      f"max {1000*np.max(np.abs(offs)):.0f} ms")
for h, o in zip(hits, offs):
    print(f"  hit {h:6.2f}s  nearest onset {1000*o:+5.0f} ms")

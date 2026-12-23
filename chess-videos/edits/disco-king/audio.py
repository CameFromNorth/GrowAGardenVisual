"""Sound: one unbroken stretch of the owner's song at one constant gain, move sounds at least 14 LU behind it."""
from __future__ import annotations

import subprocess
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

import timeline as TLN
from engine2 import audio as A
from engine4.audio4 import SFX_GAIN, SFX_MARGIN_LU, k_power, short_term

ROOT = Path(__file__).resolve().parents[2]
FADE_IN, FADE_OUT = .015, .30


def _events(rng):
    ev = []
    for t, kind, p in TLN.SFX:
        if kind == "move":
            ev.append((t, .9 * A.s_tock(rng, heavy=p["check"])))
        else:
            ev += [(t, .6 * A.s_impact(rng, 1.0)), (t, .8 * A.s_tock(rng, True))]
    return ev


def _track(ev, g, n):
    x = np.zeros(n)
    for (t, s), gg in zip(ev, g):
        A._place(x, s, t, 10 ** (gg / 20))
    return SFX_GAIN * x


def build(out: Path):
    SR = A.SR
    n = int(round(TLN.DUR * SR))
    y, _ = librosa.load(str(TLN.SONG), sr=SR, mono=False, offset=TLN.SONG_START, duration=TLN.DUR + .5)
    y = (np.stack([y, y]) if y.ndim == 1 else y).T[:n].astype(np.float64)
    gain = A.CEIL_DBTP - 1.3 - A._true_peak_db(y)              # one number for the whole song
    mus = y * 10 ** (gain / 20)
    a, f = int(FADE_IN * SR), int(FADE_OUT * SR)
    mus[:a] *= np.linspace(0, 1, a)[:, None]
    mus[-f:] *= (np.cos(np.linspace(0, np.pi, f)) * .5 + .5)[:, None]
    ev = _events(np.random.default_rng(5))
    g, hop = np.zeros(len(ev)), .1
    song = short_term(k_power(mus, SR, hop))
    allow = np.minimum(0, song - SFX_MARGIN_LU - 1 - short_term(k_power(_track(ev, g, n), SR, hop)))
    for i, (t, _) in enumerate(ev):
        k = int(t / hop)
        g[i] = allow[k:k + 30].min()
    sfx = _track(ev, g, n)
    k = 1.0
    while A._true_peak_db(mus + k * sfx[:, None]) > A.CEIL_DBTP and k > .05:
        k *= .85
    mix = mus + k * sfx[:, None]
    sf.write(str(out / "mix.wav"), mix.astype(np.float32), SR, subtype="PCM_24")
    alone = _track(ev, np.zeros(len(ev)), n)
    alone *= 10 ** ((-3 - A._true_peak_db(np.stack([alone, alone], 1))) / 20)
    sf.write(str(out / "sfx.wav"), np.stack([alone, alone], 1).astype(np.float32), SR, subtype="PCM_24")
    import pyloudnorm as pyln
    m = song - short_term(k_power(k * sfx, SR, hop))
    return {"lufs": round(pyln.Meter(SR).integrated_loudness(mix), 2), "true_peak": round(float(A._true_peak_db(mix)), 2), "song_gain_db": round(float(gain), 2),
            "sfx_scale": round(k, 2), "song_minus_sfx_lu_min": round(float(m[9:].min()), 1)}


def mux(v, wav, out, start=0.0):
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(v), "-ss", f"{start:.4f}", "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                    "-b:a", "256k", "-shortest", "-movflags", "+faststart", str(out)], check=True)


def finals(v, build_dir):
    mux(v, build_dir / "mix.wav", ROOT / "edits/private/disco-king.mp4")
    mux(v, build_dir / "sfx.wav", ROOT / "edits/out/disco-king_sfx.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(v), "-c", "copy", "-an", "-movflags", "+faststart", str(ROOT / "edits/out/disco-king_silent.mp4")], check=True)

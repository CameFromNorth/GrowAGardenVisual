"""Stil 5 sound: the owner's song from its first sample at one constant gain, sparse move sounds far behind it."""
from __future__ import annotations

import numpy as np

from engine2 import audio as A
from engine4.audio4 import SFX_GAIN, SFX_MARGIN_LU, k_power, short_term


def build_song(tl, path, music_path, gain_db, seed=5, end_fade=0.03):
    import librosa
    import pyloudnorm as pyln
    import soundfile as sf
    SR = A.SR
    rng = np.random.default_rng(seed)
    n = int(round(tl.duration * SR))
    y, _ = librosa.load(str(music_path), sr=SR, mono=False)
    y = (np.stack([y, y]) if y.ndim == 1 else y).T[:n]
    mus = np.zeros((n, 2))
    mus[:len(y)] = y
    room = A.CEIL_DBTP - 0.15 - A._true_peak_db(mus)
    gain = min(float(gain_db), room)
    mus *= 10 ** (gain / 20)
    ev = []
    for (t, kind, p) in sorted(tl.sfx, key=lambda e: e[0]):
        if kind == "move":
            ev.append((t, 0.9 * A.s_tock(rng, heavy=p.get("check", False))))
        elif kind == "capture":
            ev += [(t, 0.6 * A.s_impact(rng, 1.0)), (t, 0.8 * A.s_tock(rng, True))]
    hop, g = 0.1, np.zeros(len(ev))

    def track():
        b = np.zeros(n)
        for (t, x), gg in zip(ev, g):
            A._place(b, x, t, 10 ** (gg / 20))
        return SFX_GAIN * b
    s_song = short_term(k_power(mus, SR, hop))
    allow = np.minimum(0.0, s_song - SFX_MARGIN_LU - 1.0 - short_term(k_power(track(), SR, hop)))
    for i, (t, x) in enumerate(ev):
        a = int(max(0.0, t) / hop)
        g[i] = allow[a:a + 30].min() if a < len(allow) else 0.0
    sfx = track()
    k = 1.0
    while A._true_peak_db(mus + k * sfx[:, None]) > A.CEIL_DBTP and k > 0.05:
        k *= 0.85
    st = mus + k * sfx[:, None]
    f = int(end_fade * SR)
    st[-f:] *= np.linspace(1, 0, f)[:, None]
    sf.write(str(path), st.astype(np.float32), SR, subtype="PCM_24")
    m = s_song - short_term(k_power(k * sfx, SR, hop))
    return {"lufs": round(float(pyln.Meter(SR).integrated_loudness(st)), 2), "true_peak_dbtp": round(float(A._true_peak_db(st)), 2),
            "song_gain_db": round(gain, 2), "sfx_scale": round(k, 2), "song_minus_sfx_lu_min": round(float(m[9:].min()), 1),
            "short_term_lufs": [round(float(s_song[9:].min()), 1), round(float(s_song[9:].max()), 1)]}

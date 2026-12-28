"""Song cuts of Stil 4: the owner's song, the same music from t_start to the last frame.

Same sparse move sounds as engine2.audio.build_music(sparse=True, normalize=False) (the mix of the edit the owner loved),
but the song is never ducked under them: one constant gain for the whole cut (0 dB, or slightly less when the sum would
push the true peak over -1 dBTP). No tempo or pitch change, no cuts, no compressor, limiter or EQ.
Opt-in per script (build_game.py writes them for every new --song cut):
  "music_fit": {"constant_gain": true}      the mix above
  "music_fit": {"build_lift_db": [6, 4.3]}  a song whose intro is quiet (< -17 LUFS before the drop): the song that many dB
                                            up (max 6; one number, or the values on the first frame and at the drop with
                                            an even slope between them), back to 0 dB in the 40 ms that end on the drop.
                                            Volume only; the drop keeps its level and still jumps by >= 5 LU.
The added move sounds always stay behind the song: >= SFX_MARGIN_LU short-term (3 s) from 1 s on. (In the loved Ernst mix
they are 20-40 LU behind; a quiet intro needs less song to cover them, so they go down with it.)
"""
from __future__ import annotations

import numpy as np

from engine2 import audio as A

SFX_GAIN = 0.30            # as in the sparse mix of engine2
SFX_MARGIN_LU = 14.0       # the song's short-term loudness minus that of the added sounds (never less than 4)
RAMP_S = 0.040             # length of the ramp back to 0 dB before the drop
MIN_JUMP_LU = 5.0          # short-term jump into the drop that a lifted intro must leave


def k_power(x, SR, hop=0.1):
    """K-weighted mean power (sum over the channels) in blocks of hop seconds."""
    import pyloudnorm as pyln
    y = np.array(x, dtype=np.float64)
    if y.ndim == 1:
        y = np.stack([y, y], 1)
    for f in pyln.Meter(SR)._filters.values():
        for c in range(y.shape[1]):
            y[:, c] = f.apply_filter(y[:, c])
    h = int(round(hop * SR))
    m = len(y) // h
    return (y[:m * h] ** 2).sum(1).reshape(m, h).mean(1)


def short_term(p, w=30):
    """short-term loudness (LUFS) of the 3 s that end with each block (fewer blocks at the very start)."""
    c = np.concatenate([[0.0], np.cumsum(p)])
    i = np.arange(1, len(p) + 1)
    a = np.maximum(0, i - w)
    return -0.691 + 10 * np.log10((c[i] - c[a]) / (i - a) + 1e-12)


def build_song(tl, path, music_path, t_start, seed=5, lift_db=0.0, t_drop=None):
    """t_drop: song time (s) of the drop; needed for lift_db."""
    import librosa
    import pyloudnorm as pyln
    import soundfile as sf
    SR = A.SR
    rng = np.random.default_rng(seed)
    n = int(round(tl.duration * SR))
    y, _ = librosa.load(str(music_path), sr=SR, mono=False)
    y = np.stack([y, y]) if y.ndim == 1 else y
    y = y.T
    i0 = max(0, int(round(t_start * SR)))
    mus = np.zeros((n, 2))
    seg = y[i0:i0 + n]
    mus[:len(seg)] = seg
    if i0 > 0:                                   # the cut starts inside the file: 15 ms fade-in, no click
        f = int(0.015 * SR)
        mus[:f] *= np.linspace(0, 1, f)[:, None]
    i_d = int(round((t_drop - t_start) * SR)) if t_drop is not None else None
    lift = [float(v) for v in lift_db] if isinstance(lift_db, (list, tuple)) else [float(lift_db or 0.0)] * 2
    if any(lift):
        if not all(0 < v <= 6 for v in lift) or i_d is None:
            raise SystemExit("build_lift_db: 0 < dB <= 6, with a drop time")
        env = np.zeros(n)
        r_ = int(RAMP_S * SR)
        env[:i_d] = np.linspace(lift[0], lift[1], i_d)
        env[i_d - r_:i_d] = np.linspace(env[i_d - r_], 0.0, r_)
        mus *= 10 ** (env / 20)[:, None]

    # ---- the added sounds, one track per event so that each can get its own level
    ev = []

    def put(x, t, g=1.0):
        ev.append((t, np.asarray(x, dtype=np.float64) * g))
    for (t, kind, p) in sorted(tl.sfx, key=lambda e: e[0]):
        if kind == "move":
            put(A.s_tock(rng, heavy=p.get("check", False)), t, 0.9)
            if p.get("check"):
                put(A.s_impact(rng, 0.35), t)
        elif kind == "capture":
            put(A.s_impact(rng, 1.0), t, 0.9)
            put(A.s_tock(rng, True), t, 0.8)
        elif kind == "mate":
            put(A.s_mate(rng), t, 0.8)
    for (t, s_) in tl.kicks:
        if s_ >= 1.0:                            # only the big hits
            put(A.s_impact(rng, 0.45 * s_), t, 0.8)

    def track(gdb):
        b = np.zeros(n)
        for (t, x), g in zip(ev, gdb):
            A._place(b, x, t, 10 ** (g / 20))
        return SFX_GAIN * b
    gdb = np.zeros(len(ev))
    k, gain = 1.0, 0.0
    sfx = track(gdb)
    while A._true_peak_db(mus + k * sfx[:, None]) > A.CEIL_DBTP and k > 0.35:   # room for the peak: the added sounds go
        k *= 0.85                                                                # down first, then everything
    hop = 0.1
    st_song = short_term(k_power(mus, SR, hop))
    st_sfx = short_term(k_power(k * sfx, SR, hop))
    room = np.minimum(0.0, st_song - SFX_MARGIN_LU - st_sfx)      # dB each 3 s window allows its sounds
    room[:int(1.0 / hop) - 1] = 0.0                               # the rule starts after the first second
    for k_, (t, x) in enumerate(ev):
        a = int(max(0.0, t) / hop)
        gdb[k_] = room[a:a + 30].min() if a < len(room) else 0.0  # every window that contains the sound's start
    sfx = track(gdb)
    st = mus + k * sfx[:, None]
    tp = A._true_peak_db(st)
    if tp > A.CEIL_DBTP:
        gain = A.CEIL_DBTP - 0.1 - tp
        st = st * 10 ** (gain / 20)
    sf.write(str(path), st.astype(np.float32), SR, subtype="PCM_24")

    st_sfx = short_term(k_power(k * sfx, SR, hop))
    g_ = 10 ** (gain / 20)
    st_all = short_term(k_power(st, SR, hop))
    info = {"lufs": round(float(pyln.Meter(SR).integrated_loudness(st)), 2),
            "true_peak_dbtp": round(float(A._true_peak_db(st)), 2), "mode": "song, constant gain, sparse sfx",
            "song_gain_db": round(float(gain), 2), "sfx_scale": round(k, 2),
            "sfx_event_db": [round(float(gdb.min()), 1), round(float(gdb.max()), 1)] if len(gdb) else [],
            "song_minus_sfx_lu_min": round(float((st_song - st_sfx)[int(1.0 / hop) - 1:].min()), 1),
            "song_start": round(float(t_start), 3)}
    if i_d is not None and 3 < i_d / SR < n / SR - 4:
        b0 = int(i_d / SR / hop)
        before, after = float(st_all[b0 - 1]), float(st_all[min(len(st_all) - 1, b0 + 34)])
        info.update(build_lift_db=lift, before_drop_lufs=round(before, 1), after_drop_lufs=round(after, 1),
                    build_lufs=[round(float(v), 1) for v in st_all[19:b0:20]])
        if any(lift):
            raw = short_term(k_power(mus * g_, SR, hop))[29:b0].max() - lift[1]
            if raw > -17.0:
                print(f"note: the song's intro is not quiet ({raw:.1f} LUFS without the lift): build_lift_db is not meant for it")
            if after - before < MIN_JUMP_LU:
                raise SystemExit(f"build_lift_db {lift}: the drop jumps by only {after - before:.1f} LU (< {MIN_JUMP_LU})")
    return info

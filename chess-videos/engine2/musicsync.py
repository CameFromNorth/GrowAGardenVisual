"""Music sync: analyse any song file, pick the segment, and map the script's beat grid onto the
song's real (detected) beats so cuts / flashes / landings hit the music.

  an = analyse("song.mp3")            # tempo, beats (refined + smoothed), downbeat phase, drop, energy
  bm = beat_map(an, script)           # BeatMap: script beat -> video seconds; an offset into the song
  tl = timeline.compile_script(script, fps, beat_time=bm)

Cue markers in the script: "sync": "drop" (exactly on the detected drop), "downbeat" (beat 1 of a bar),
"beat" (any beat). The segment is chosen so the script's "drop" cue lands on the song's drop and
the rest of the grid follows the song's own beats (tempo drift included).
"""
from __future__ import annotations

import math

import numpy as np

from . import timeline as T

SR_AN = 22050
HOP = 256


def analyse(path, sr=SR_AN):
    import librosa
    y, sr = librosa.load(str(path), sr=sr, mono=True)
    dur = len(y) / sr
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP, aggregate=np.median)
    tempo, bfr = librosa.beat.beat_track(onset_envelope=oenv, sr=sr, hop_length=HOP, tightness=120)
    bt = librosa.frames_to_time(bfr, sr=sr, hop_length=HOP)
    # refine every beat to the strongest nearby onset (fine hop), then smooth with a local linear fit
    # time-domain attack detector (1.5 ms resolution, no STFT window lag): steepest rise of the
    # short-time log energy near each tracked beat
    fh = 32
    from scipy import signal as _sg
    ylow = _sg.sosfilt(_sg.butter(2, 180, fs=sr, output="sos"), y)     # kick / 808 attacks carry the beat
    e = librosa.feature.rms(y=ylow, frame_length=128, hop_length=fh, center=False)[0]
    le = 10 * np.log10(e ** 2 + 1e-10)
    rise = np.maximum(0, np.diff(le, prepend=le[0]))
    rise = np.convolve(rise, np.ones(3) / 3, mode="same")
    ft = (np.arange(len(le)) * fh + 64) / sr
    # comb fit: for every tracked beat, slide a local 17-beat grid (with a small tempo search) over the
    # attack envelope and keep the offset where most attacks coincide with grid points. Off-beat notes
    # (808 slides, hats) don't line up across the window, kicks/claps do -> robust, ~ms accurate.
    from scipy.ndimage import gaussian_filter1d
    env = gaussian_filter1d(rise, 2.0)
    env = env / (env.max() + 1e-9)

    def env_at(t):
        i = np.clip(((np.asarray(t) * sr - 64) / fh).astype(int), 0, len(env) - 1)
        return env[i]

    deltas = np.arange(-0.06, 0.0605, 0.001)
    scales = np.linspace(-0.012, 0.012, 13)
    raw = np.array(bt, float)
    fit = raw.copy()
    conf = np.zeros(len(raw))
    for i in range(len(raw)):
        a, e = max(0, i - 8), min(len(raw), i + 9)
        rel = raw[a:e] - raw[i]
        best = (-1, 0.0)
        allsc = []
        for sc_ in scales:
            pts = raw[i] + rel * (1 + sc_)
            sc_d = np.array([env_at(pts + d).sum() for d in deltas])
            allsc.append(sc_d)
            j = int(np.argmax(sc_d))
            if sc_d[j] > best[0]:
                best = (sc_d[j], deltas[j])
        allsc = np.concatenate(allsc)
        fit[i] = raw[i] + best[1]
        conf[i] = max(1e-3, best[0] - np.median(allsc))
    # confidence-weighted local linear fit (keeps slow drift, removes jitter; weak beats follow strong)
    sm = fit.copy()
    for i in range(len(fit)):
        a, e = max(0, i - 8), min(len(fit), i + 9)
        idx = np.arange(a, e)
        if len(idx) >= 4:
            p = np.polyfit(idx, fit[a:e], 1, w=conf[a:e])
            sm[i] = np.polyval(p, i)
    beats = sm
    # extend the grid over the whole file (intros/outros the tracker skipped)
    ibi = float(np.median(np.diff(beats)))
    pre = []
    t0 = beats[0] - ibi
    while t0 > -1e-6:
        pre.insert(0, t0)
        t0 -= ibi
    post = []
    t1 = beats[-1] + ibi
    while t1 < dur - 0.05:
        post.append(t1)
        t1 += ibi
    beats = np.concatenate([pre, beats, post])
    # energy per beat (full and low band) -> the drop = biggest sustained jump
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP))
    f = librosa.fft_frequencies(sr=sr, n_fft=2048)
    tt = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=HOP)
    full = 10 * np.log10((S ** 2).sum(0) + 1e-9)
    low = 10 * np.log10((S[f < 200] ** 2).sum(0) + 1e-9)
    ef, el = [], []
    for i in range(len(beats)):
        e = beats[i + 1] if i + 1 < len(beats) else beats[i] + ibi
        m = (tt >= beats[i]) & (tt < e)
        ef.append(full[m].mean() if m.any() else -90)
        el.append(low[m].mean() if m.any() else -90)
    ef, el = np.array(ef), np.array(el)
    on_b = np.array([oenv[min(len(oenv) - 1, int(b * sr / HOP))] for b in beats])
    W = 8
    scores = np.full(len(beats), -1e9)
    for i in range(W, len(beats) - W):
        jump = (ef[i:i + W].mean() - ef[i - W:i].mean()) + 0.7 * (el[i:i + W].mean() - el[i - W:i].mean())
        scores[i] = jump + 0.15 * on_b[i] / (on_b.max() + 1e-9) * 10
    drop = None
    if scores.max() > -1e8:
        # the FIRST entry into full energy: next 8 beats within 1.2 dB of the track's loud level and a
        # real jump (>= 1.5 dB) from the 8 before; later drops after a break are bigger jumps but an edit
        # wants the first one. Fallback: the biggest jump.
        top = np.percentile(ef, 90)
        cand = [i for i in range(W, len(beats) - W)
                if ef[i:i + W].mean() >= top - 1.5 and ef[i:i + W].mean() - ef[i - W:i].mean() >= 1.5]
        if not cand:
            cand = [int(np.argmax(scores))]
        i0 = cand[0]
        # pin the exact beat: the sharpest one-bar step (4 beats after vs 4 before) + onset spike, +-3 beats
        def step(i):
            return (ef[i:i + 4].mean() - ef[i - 4:i].mean()) + 0.7 * (el[i:i + 4].mean() - el[i - 4:i].mean()) \
                + 3.0 * on_b[i] / (on_b.max() + 1e-9)
        rng_ = range(max(4, i0 - 3), min(len(beats) - 4, i0 + 4))
        drop = int(max(rng_, key=step))
    phase = drop % 4 if drop is not None else 0
    return {"path": str(path), "duration": dur, "tempo": 60.0 / ibi, "tempo_librosa": float(np.atleast_1d(tempo)[0]),
            "beats": beats, "n_tracked": int(len(bt)), "drop": drop, "drop_time": float(beats[drop]) if drop is not None else None,
            "downbeat_phase": int(phase), "energy": ef, "low": el}


class BeatMap:
    """script beat b -> video seconds, following the song's detected beats from index `start`."""

    def __init__(self, beats, start):
        self.beats = np.asarray(beats, float)
        self.start = int(start)
        self.ibi = float(np.median(np.diff(self.beats)))
        self.t_start = self.track_time(self.start)          # song time at video t = 0
        self.audio_shift = 0.0     # sound plays this much later than the beat grid (frame alignment)

    def align_to_frame(self, script_beat, fps):
        """Delay the music by < 1 frame so this beat's sound starts exactly on the frame that first shows it."""
        import math as _m
        t = self(script_beat)
        self.audio_shift = _m.ceil(t * fps - 1e-6) / fps - t
        return self.audio_shift

    @property
    def song_offset(self):
        """song time that plays at video t = 0 (after frame alignment)."""
        return self.t_start - self.audio_shift

    def track_time(self, k):
        n = len(self.beats)
        if k < 0:
            return self.beats[0] + k * self.ibi
        if k > n - 1:
            return self.beats[-1] + (k - (n - 1)) * self.ibi
        i = int(math.floor(k))
        if i >= n - 1:
            return self.beats[-1]
        u = k - i
        return self.beats[i] * (1 - u) + self.beats[i + 1] * u

    def __call__(self, b):
        return self.track_time(self.start + b) - self.t_start

    def video_beats(self, until):
        """(video time, track beat index) of every beat inside [0, until]."""
        out = []
        for k in range(len(self.beats) + 400):
            kk = k - 50
            t = self.track_time(kk) - self.t_start
            if t < -1e-6:
                continue
            if t > until + 1e-6:
                break
            out.append((t, kk))
        return out


def beat_map(an, script, start_sec=None, fps=30, drop_sec=None):
    """Choose the song segment. Default: the script's "drop" cue lands on the song's drop.
    start_sec (manual): the song time that plays at video t = 0 (snapped to the nearest beat)."""
    pts = T.script_sync_points(script)
    if drop_sec is not None:                 # manual drop: snap to the nearest detected beat
        an["drop"] = int(np.argmin(np.abs(an["beats"] - float(drop_sec))))
        an["drop_time"] = float(an["beats"][an["drop"]])
        an["downbeat_phase"] = an["drop"] % 4
    drops = [b for b, k, _ in pts if k == "drop"]
    if start_sec is not None:
        # manual: song time start_sec plays at video t=0 exactly (no frame nudge: the audio can be
        # dropped in at 0 in any editor); script beat 0 = the first song beat at/after start_sec
        k = int(np.searchsorted(an["beats"], float(start_sec) - 1e-6))
        bm = BeatMap(an["beats"], k)
        bm.t_start = float(start_sec)
        return bm, {"mode": f"manual: song {start_sec:.3f}s at video 0, script beat 0 = song beat {k}",
                    "start_beat": k}
    if not drops or an["drop"] is None:
        return BeatMap(an["beats"], 0), {"mode": "from start (no drop cue / no drop found)", "start_beat": 0}
    sd = drops[0]
    if abs(sd - round(sd)) > 1e-6:
        raise ValueError("the script's drop cue must sit on a whole beat")
    if abs(sd - round(sd)) > 1e-6:
        raise ValueError("the script's drop cue must sit on a whole beat")
    start = an["drop"] - int(round(sd))
    info = {"mode": "auto: script drop -> song drop", "start_beat": start, "script_drop_beat": sd,
            "song_drop_beat": an["drop"], "song_drop_time": an["drop_time"]}
    # mate / other downbeat cues: report whether they land on a bar start
    phase = an["downbeat_phase"]
    info["downbeat_checks"] = [(b, kind, ((start + int(round(b))) - phase) % 4 == 0)
                               for b, kind, _ in pts if kind == "downbeat"]
    bm = BeatMap(an["beats"], start)
    info["audio_shift_ms"] = round(bm.align_to_frame(sd, fps) * 1000, 2)
    return bm, info


def sync_report(tl, bm, fps, an):
    """Every picture event vs the nearest song beat, frame-quantised (an event drawn at time t first
    shows on frame ceil(t*fps)). Returns (rows, failures)."""
    vb = bm.video_beats(tl.duration + 1)
    btimes = np.array([t for t, _ in vb]) + bm.audio_shift
    bidx = [k for _, k in vb]
    phase = an["downbeat_phase"]

    def nearest(t):
        i = int(np.argmin(np.abs(btimes - t)))
        return btimes[i], bidx[i]

    rows, fails = [], []
    for (t, kind, desc) in tl.sync_events:
        tf = math.ceil(t * fps - 1e-6) / fps
        bt_, k = nearest(t)
        off = (tf - bt_) * 1000
        ok = abs(tf - bt_) <= 1.0 / fps + 1e-6
        if kind == "drop" and k != an["drop"]:
            ok = False
        if kind == "downbeat" and (k - phase) % 4 != 0:
            ok = False
        rows.append((t, kind, desc, off, k, ok))
        if not ok:
            fails.append((t, kind, desc, off, k))
    return rows, fails


def all_event_offsets(tl, bm, fps):
    """Offsets of every cut / flash / landing to the nearest beat or half-beat (info)."""
    vb = np.array([t for t, _ in bm.video_beats(tl.duration + 1)]) + bm.audio_shift
    halves = np.sort(np.concatenate([vb, (vb[:-1] + vb[1:]) / 2]))
    ev = [(s.t0, "cut") for s in tl.shots[1:]] + [(f[0], "flash") for f in tl.flashes] + \
         [(t, k) for t, k, p in tl.sfx if k in ("move", "capture")]
    out = []
    for t, k in sorted(ev):
        tf = math.ceil(t * fps - 1e-6) / fps
        out.append((t, k, (tf - halves[np.argmin(np.abs(halves - tf))]) * 1000))
    return out

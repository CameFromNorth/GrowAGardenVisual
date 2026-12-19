#!/usr/bin/env python3
"""Procedural soundtrack + SFX for "The Chained One — Part 1" (99 s vertical fantasy short).

    python3 audio/score.py [--timeline build/timeline.json] [--out-dir build]

Writes <out-dir>/music.wav and <out-dir>/sfx.wav (48 kHz, stereo, 16-bit PCM, exactly
timeline.duration long, peaks <= -3 dBFS). Everything is synthesized (numpy/scipy only),
deterministic (seeded), and every cue time is read from the timeline at run time.

Musical plan
  Key D minor (storybook i-VI-III-VII colour), tempo grid 75 BPM (beat 0.8 s, eighth 0.4 s).
  Motif "Elin's theme" (2 bars):  A4 D5 E5. F5-- | E5 D5. C5. D5--  (beats)
  Answer phrase:                  A4 D5 E5. F5. G5 A5----
  After the golden eye opens the theme returns transformed into D MAJOR (F->F#, C->C#)
  over D - Bm | G - A, the strongest moment of the piece.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth import (SR, rng, nm, mtof, tvec, cos_ramp, lp, hp, bp, peak_bp, make_ir, convolve_bus,  # noqa: E402
                   rms)
import instruments as I  # noqa: E402

BPM = 75.0
BEAT = 60.0 / BPM
EIGHTH = BEAT / 2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCRATCH_TL = "/tmp/claude-0/s/851137849843/scratchpad/music/timeline_provisional.json"


# ============================================================== timeline
def make_provisional(path):
    """~4 s per shot, 99 s total, with estimated word timings (used only if no real timeline)."""
    script = json.load(open(os.path.join(ROOT, "story", "script.json")))
    shots = script["shots"]
    lens = []
    for s in shots:
        L = len(s.get("line", ""))
        lens.append(0.9 + L / 14.5 + (0.8 if s["id"] == "s20" else 0) + (0.8 if s["id"] == "s11" else 0))
    lens[-1] = 2.8
    k = (99.0 - lens[-1]) / sum(lens[:-1])
    lens = [x * k for x in lens[:-1]] + [lens[-1]]
    t = 0.0
    out = []
    for s, L in zip(shots, lens):
        line = s.get("line", "")
        a0 = t + (1.2 if s["id"] == "s20" else 0.25)
        a1 = a0 + len(line) / 14.5 if line else None
        words = []
        if line:
            toks = line.split()
            tot = sum(len(w) + 1 for w in toks)
            c = 0
            for w in toks:
                ws = a0 + (a1 - a0) * c / tot
                c += len(w) + 1
                words.append({"w": w.strip(".,!?"), "start": round(ws, 3), "end": round(a0 + (a1 - a0) * c / tot, 3)})
        out.append({"id": s["id"], "env": s["env"], "start": round(t, 3), "end": round(t + L, 3), "line": line,
                    "audioStart": round(a0, 3) if line else None, "audioEnd": round(a1, 3) if line else None,
                    "words": words})
        t += L
    out[-1]["end"] = 99.0
    tl = {"fps": 30, "width": 1080, "height": 1920, "duration": 99.0, "shots": out, "provisional": True}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(tl, open(path, "w"), indent=1)
    return path


class Timeline:
    def __init__(self, path):
        d = json.load(open(path))
        self.path = path
        self.duration = float(d["duration"])
        self.shots = {s["id"]: s for s in d["shots"]}
        self.order = [s["id"] for s in d["shots"]]
        for s in d["shots"]:
            s["start"] = float(s["start"])
            s["end"] = float(s["end"])
            if s.get("audioStart") is None:
                s["audioStart"] = s["start"] + 0.25
            if s.get("audioEnd") is None:
                s["audioEnd"] = max(s["audioStart"], s["end"] - 0.3)

    def st(self, i):
        return self.shots[i]["start"]

    def en(self, i):
        return self.shots[i]["end"]

    def dur(self, i):
        return self.en(i) - self.st(i)

    def a0(self, i):
        return float(self.shots[i]["audioStart"])

    def a1(self, i):
        return float(self.shots[i]["audioEnd"])

    def word(self, i, w, which="start"):
        """Time of word `w` in shot i (from words[] if present, else estimated from the line)."""
        s = self.shots[i]
        for item in s.get("words") or []:
            if isinstance(item, dict):
                txt = str(item.get("w") or item.get("word") or item.get("text") or "")
                if w.lower() in txt.lower():
                    ts = item.get(which, item.get("start"))
                    if ts is not None:
                        ts = float(ts)
                        if ts < s["start"] - 0.5:  # relative timing
                            ts += s["start"]
                        return ts
        line = s.get("line") or ""
        idx = line.lower().find(w.lower())
        frac = idx / max(len(line), 1) if idx >= 0 else 0.5
        return self.a0(i) + frac * (self.a1(i) - self.a0(i))


def q(t, grid=EIGHTH):
    return round(t / grid) * grid


# ============================================================== mixing infrastructure
class Mix:
    def __init__(self, duration):
        self.n = int(round(duration * SR))
        self.buses = {}

    def bus(self, name):
        if name not in self.buses:
            self.buses[name] = np.zeros((2, self.n))
        return self.buses[name]

    def add(self, name, t0, sig, gain_db=0.0, pan=0.0):
        b = self.bus(name)
        g = 10 ** (gain_db / 20.0)
        if sig.ndim == 1:
            th = (pan + 1) * np.pi / 4
            sig = np.stack([sig * np.cos(th), sig * np.sin(th)])
        i0 = int(round(t0 * SR))
        j0 = max(0, -i0)
        i0 = max(0, i0)
        L = min(sig.shape[1] - j0, self.n - i0)
        if L > 0:
            b[:, i0:i0 + L] += g * sig[:, j0:j0 + L]


def automation(points, n, db=True, floor_db=-90.0, smooth=0.04):
    """Piecewise-linear automation (dB or linear), then one-pole smoothed (no zipper steps)."""
    from scipy import signal as ss
    pts = sorted(points)
    ts = np.array([p[0] for p in pts]) * SR
    vs = np.array([p[1] for p in pts], dtype=np.float64)
    y = np.interp(np.arange(n), ts, vs)
    if db:
        y = np.where(y <= floor_db, 0.0, 10 ** (y / 20.0))
    if smooth:
        a = np.exp(-1.0 / (smooth * SR))
        y = ss.lfilter([1 - a], [1, -a], y, zi=[y[0] * a])[0]
    return y


def compress(x, thr_db=-16.0, ratio=2.0, win=0.08, rel=0.25):
    from scipy import signal as ss
    p = (x ** 2).mean(axis=0)
    a = np.exp(-1.0 / (win * SR))
    p = ss.lfilter([1 - a], [1, -a], p)
    lev = 10 * np.log10(p + 1e-12)
    gdb = np.where(lev > thr_db, (thr_db - lev) * (1 - 1 / ratio), 0.0)
    a2 = np.exp(-1.0 / (rel * SR))
    gdb = ss.lfilter([1 - a2], [1, -a2], gdb)
    return x * 10 ** (gdb / 20.0)


def soft_clip(x, ceil):
    k = 0.7 * ceil
    ax = np.abs(x)
    over = ax > k
    y = x.copy()
    y[over] = np.sign(x[over]) * (k + (ceil - k) * np.tanh((ax[over] - k) / (ceil - k)))
    return y


def limiter(x, ceil, look=0.004):
    from scipy.ndimage import minimum_filter1d
    W = int(look * SR) | 1
    peak = np.abs(x).max(axis=0)
    g = np.minimum(1.0, ceil / np.maximum(peak, 1e-12))
    g = minimum_filter1d(g, 2 * W + 1, mode="nearest")
    ker = np.hanning(W + 2)[1:-1]
    ker /= ker.sum()
    g = np.convolve(g, ker, mode="same")
    return np.clip(x * g, -ceil, ceil)


def finalize(x, ceil_db=-3.2, fade_in=0.01, fade_out=0.05):
    from scipy import signal as ss
    sos = ss.butter(2, 25.0, btype="high", fs=SR, output="sos")
    x = ss.sosfilt(sos, x, axis=-1)
    x = x - x.mean(axis=1, keepdims=True)
    ceil = 10 ** (ceil_db / 20.0)
    pk = np.abs(x).max(axis=0)
    print(f"[score]   pre-limiter peak {20 * np.log10(pk.max() + 1e-12):+.1f} dBFS, "
          f"{100 * np.mean(pk > 0.7 * ceil):.3f}% of samples above soft-clip knee")
    x = soft_clip(x, ceil * 1.02)
    x = limiter(x, ceil)
    a = int(fade_in * SR)
    x[:, :a] *= cos_ramp(a)
    b = int(fade_out * SR)
    x[:, -b:] *= cos_ramp(b)[::-1]
    return x


def write_wav(path, x):
    x = np.clip(x, -1.0, 1.0)
    rg = rng("dither-" + os.path.basename(path))
    d = (rg.random(x.shape) - rg.random(x.shape)) / 32768.0  # TPDF dither
    pcm = np.clip(np.round((x + d) * 32767.0), -32768, 32767).astype("<i2").T.copy()
    try:
        import soundfile as sf
        sf.write(path, pcm, SR, subtype="PCM_16")
    except ImportError:
        import wave
        with wave.open(path, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(pcm.tobytes())


# ============================================================== harmony
N = nm
CH = {
    "Dsus2": [N("D3"), N("A3"), N("D4"), N("E4")],
    "Dm": [N("D3"), N("A3"), N("D4"), N("F4")],
    "Bb": [N("D3"), N("Bb3"), N("D4"), N("F4")],
    "F": [N("C3"), N("A3"), N("C4"), N("F4")],
    "Gm": [N("D3"), N("Bb3"), N("D4"), N("G4")],
    "A": [N("C#3"), N("A3"), N("C#4"), N("E4")],
    "C": [N("C3"), N("G3"), N("C4"), N("E4")],
    "Csus4": [N("C3"), N("G3"), N("C4"), N("F4")],
    "Dm_cold": [N("D3"), N("A3"), N("F4")],
    "Gm/D": [N("D3"), N("G3"), N("Bb3")],
    "Dm_low": [N("D3"), N("A3"), N("F4")],
    "Bb_low": [N("D3"), N("Bb3"), N("F4")],
    "Dsus2_open": [N("D3"), N("A3"), N("E4")],
    "Bb/D": [N("D3"), N("Bb3"), N("F4")],
    "Bb#11/D": [N("D3"), N("Bb3"), N("E4")],
    "D": [N("D3"), N("A3"), N("D4"), N("F#4"), N("A4")],
    "Bm": [N("D3"), N("B3"), N("D4"), N("F#4"), N("B4")],
    "G": [N("D3"), N("B3"), N("D4"), N("G4"), N("B4")],
    "Amaj": [N("C#3"), N("A3"), N("C#4"), N("E4"), N("A4")],
    "Dsus4": [N("D3"), N("A3"), N("D4"), N("G4")],
    "Ddim": [N("D3"), N("F3"), N("Ab3"), N("D4")],
    "Eb/D": [N("Eb3"), N("G3"), N("Bb3"), N("Eb4")],
    "D5": [N("D3"), N("A3")],
}
BASS = {"Dsus2": "D2", "Dm": "D2", "Bb": "Bb1", "F": "F2", "Gm": "G2", "A": "A1", "C": "C2", "Csus4": "C2",
        "Dm_cold": "D2", "Gm/D": "D2", "Dm_low": "D2", "Bb_low": "Bb1", "Dsus2_open": "D2", "Bb/D": "D2",
        "Bb#11/D": "D2", "D": "D2", "Bm": "B1", "G": "G1", "Amaj": "A1", "Dsus4": "D2", "Ddim": "D2",
        "Eb/D": "D2", "D5": "D2"}

MOTIF_A = [(0, "A4", 1), (1, "D5", 1), (2, "E5", 0.5), (2.5, "F5", 1.5), (4, "E5", 1), (5, "D5", 0.5),
           (5.5, "C5", 0.5), (6, "D5", 2)]
MOTIF_B = [(0, "A4", 1), (1, "D5", 1), (2, "E5", 0.5), (2.5, "F5", 0.5), (3, "G5", 1), (4, "A5", 3)]


def to_major(name):
    return name.replace("F5", "F#5").replace("C5", "C#5").replace("F4", "F#4").replace("C4", "C#4")


# ============================================================== composition
def compose(tl):
    M = Mix(tl.duration)   # music
    X = Mix(tl.duration)   # sfx
    st, en, dur, a0, a1 = tl.st, tl.en, tl.dur, tl.a0, tl.a1
    D = tl.duration
    R = rng

    cut11 = tl.word("s11", "went") + 0.05          # "…and went dark"
    hit20 = st("s20") + 0.06                         # golden eye opens
    t21 = q(st("s21"))
    stab25 = st("s25")
    boom25 = st("s25") + min(1.1, 0.35 * dur("s25"))
    cues = {}

    # ------------------------------------------------ chord timeline (pads + bass)
    chords = [
        (0.0, "Dsus2", 3.5, 1.5),
        (q(st("s02")), "Dm", 1.6, 1.8),
        (q(st("s03")), "Bb", 1.4, 1.8),
        (q(st("s04")), "F", 1.0, 1.5),
        (q(st("s05")), "Gm", 1.0, 1.5),
        (q(st("s06")), "A", 1.0, 1.5),
        (q(st("s07")), "Dm", 1.5, 2.0),
        (q(st("s08")), "Bb", 1.5, 2.0),
        (q(st("s09")), "Gm", 1.8, 2.0),
        (q(st("s10")), "Bb", 1.2, 1.6),
        (q(st("s10") + 0.5 * dur("s10")), "Csus4", 1.0, 1.4),
        (q(st("s11")), "C", 0.8, 1.2),
        (cut11, None, 0.0, 0.14),
        (st("s12") + 0.3, "Dm_cold", 2.5, 1.0),
        (q(st("s13")), "Gm/D", 2.0, 2.2),
        (q(st("s14")), "Dm_low", 1.0, 1.4),
        (q(st("s14") + 0.5 * dur("s14")), "Bb_low", 0.8, 1.2),
        (q(st("s15")), "Dsus2_open", 2.0, 2.0),
        (q(st("s16")), "Bb/D", 1.5, 1.6),
        (q(st("s16") + 0.5 * dur("s16")), "Bb#11/D", 1.0, 1.2),
        (st("s17") - 0.03, None, 0.0, 0.08),
        (hit20, "D", 1.6, 1.0),
    ]
    # theme progression D - Bm | G - A (2 beats each) from s21 to s23
    prog = ["D", "Bm", "G", "Amaj"]
    t = t21
    k = 0
    while t < st("s23") - 0.5 * BEAT:
        chords.append((t, prog[k % 4], 0.6, 1.0))
        t += 2 * BEAT
        k += 1
    chords += [
        (st("s23"), "Dsus4", 0.8, 1.4),
        (q(st("s24")), "Ddim", 1.5, 1.2),
        (stab25 - 0.01, "Eb/D", 0.05, 0.25),
        (stab25 + 0.9, None, 0.0, 1.4),
        (boom25, "D5", 0.03, 1.0),
        (D - 0.05, None, 0.0, 0.05),
    ]
    chords.sort(key=lambda c: c[0])
    cues["chords"] = [(round(c[0], 2), c[1]) for c in chords]

    def render_voicing(chord_list, bus, voicing, inst, gain_db=0.0, transpose=0):
        active = {}
        for t0, name, atk, xrel in chord_list:
            notes = set()
            if name is not None:
                notes = set(m + transpose for m in voicing(name))
            for p in list(active):
                if p not in notes:
                    s0, at = active.pop(p)
                    off = max(t0 - s0, 0.05)
                    sig = inst(p, off, R(f"{bus}-{p}-{s0:.2f}"), at, xrel)
                    M.add(bus, s0, sig, gain_db)
            for p in notes:
                if p not in active:
                    active[p] = (t0, atk)
        for p, (s0, at) in active.items():
            sig = inst(p, max(D - s0, 0.1), R(f"{bus}-{p}-{s0:.2f}"), at, 0.05)
            M.add(bus, s0, sig, gain_db)

    render_voicing(chords, "str", lambda n: CH[n],
                   lambda p, off, rg, at, rel: I.string_note(p, off, rg, at, rel, sub=0.12))
    render_voicing(chords, "bass", lambda n: [N(BASS[n])],
                   lambda p, off, rg, at, rel: I.string_note(p, off, rg, at, rel, voices=3, spread=6.0, sub=0.8))

    # choir: only from the golden eye to the end of s22 (+ s20 bloom), upper voicing
    ch_choir = [(hit20 + 0.3, "D", 2.2, 1.5)]
    t = t21
    k = 0
    while t < st("s23") - 0.5 * BEAT:
        ch_choir.append((t, prog[k % 4], 0.5, 0.9))
        t += 2 * BEAT
        k += 1
    ch_choir += [(st("s23"), "Dsus4", 0.8, 1.5), (st("s23") + 0.6 * dur("s23"), None, 0, 2.0)]
    render_voicing(ch_choir, "choir", lambda n: [m for m in CH[n] if m >= N("A3")],
                   lambda p, off, rg, at, rel: I.choir_note(p, off, rg, at, rel), transpose=12)

    # ------------------------------------------------ celesta / motif
    def play_motif(t0, motif, bus="cel", vel=0.6, major=False, octave=0, until=None, inst="cel", gain_db=0.0,
                   stretch=1.0):
        for b, name, length in motif:
            nmn = to_major(name) if major else name
            tt = t0 + b * BEAT * stretch
            if until is not None and tt > until:
                break
            m = N(nmn) + 12 * octave
            accent = 1.0 if b % 2 == 0 else 0.85
            if inst == "cel":
                M.add(bus, tt, I.celesta(m, vel * accent, R(f"cel-{tt:.2f}-{m}")), gain_db, pan=0.1)
            elif inst == "harp":
                M.add(bus, tt, I.harp(m, vel * accent, R(f"hm-{tt:.2f}-{m}")), gain_db, pan=-0.15)
            elif inst == "lead":
                off = length * BEAT * stretch * 0.95
                if until is not None:
                    off = min(off, until - tt)
                sig = I.string_note(m, max(off, 0.15), R(f"lead-{tt:.2f}"), 0.12, 0.6, voices=4, spread=8.0,
                                    sub=0.0)
                M.add(bus, tt, sig, gain_db)

    # s01: one soft bell note — the question
    M.add("cel", st("s01") + 0.35, I.celesta(N("E5"), 0.9, R("s01bell"), decay=1.6), 0.0, pan=0.15)
    M.add("cel", st("s01") + 0.35, I.celesta(N("E6"), 0.12, R("s01bell8"), decay=1.2), 0.0, pan=-0.2)
    # s02-s03: storybook theme
    tA = q(st("s02") + 0.6)
    play_motif(tA, MOTIF_A, vel=0.55)
    play_motif(tA, MOTIF_A, bus="harp", inst="harp", vel=0.35, octave=-1)
    cues["theme_s02"] = tA
    # s07-s08: Elin's theme, fragile solo
    tE = q(st("s07") + 0.3)
    play_motif(tE, MOTIF_A, vel=0.42, until=en("s08") - 0.3)
    # s09: fragment, slower (memory)
    play_motif(q(st("s09") + 0.5), MOTIF_A[:4], vel=0.32, stretch=1.25)
    # s10: hopeful answer phrase rising (cut by the lantern dying)
    play_motif(q(st("s10") + 0.2), MOTIF_B, vel=0.5, until=cut11 - 0.2)
    play_motif(q(st("s10") + 0.2), MOTIF_B, bus="harp", inst="harp", vel=0.3, octave=-1, until=cut11 - 0.2)
    # s15: Elin's theme very quietly, slow, cold
    play_motif(q(st("s15") + 0.5), MOTIF_A, vel=0.26, stretch=1.3, until=en("s15") - 0.2)
    # s21-s22: main theme in D major, full: strings lead + celesta 8va + harp
    play_motif(t21, MOTIF_A, bus="lead", inst="lead", major=True, until=st("s23") - 0.1)
    play_motif(t21, MOTIF_A, vel=0.45, major=True, octave=1, until=st("s23"))
    tB = t21 + 8 * BEAT
    if tB < st("s23") - 2 * BEAT:
        play_motif(tB, MOTIF_B, bus="lead", inst="lead", major=True, until=st("s23") - 0.1)
        play_motif(tB, MOTIF_B, vel=0.4, major=True, octave=1, until=st("s23"))
    cues["theme_major"] = t21

    # summon flourishes (celesta arpeggio sparkles)
    for sid, notes, delay in [("s04", ["F5", "A5", "C6", "F6"], 0.35), ("s05", ["G5", "Bb5", "D6", "G6"], 0.25),
                              ("s06", ["A4", "C#5", "E5", "A5"], 0.5)]:
        t0 = st(sid) + delay
        for i, nn in enumerate(notes):
            M.add("cel", t0 + i * EIGHTH / 2, I.celesta(N(nn), 0.35 - 0.04 * i, R(f"fl-{sid}-{i}")), 0.0,
                  pan=-0.4 + 0.27 * i)

    # ------------------------------------------------ harp arpeggios / ostinato
    def chord_at(t):
        cur = None
        for c in chords:
            if c[0] <= t + 1e-6:
                cur = c[1]
        return cur

    def arp(t0, t1, lo, hi, vel0, vel1, step=EIGHTH, mode="updown", bus="harp", damp=1.0, gain_db=0.0):
        t = q(t0)
        i = 0
        while t < t1:
            name = chord_at(t)
            if name is None:
                t += step
                continue
            pcs = sorted(set(m % 12 for m in CH[name]))
            pool = [m for m in range(lo, hi + 1) if m % 12 in pcs]
            if mode == "up":
                seq = pool
            else:
                seq = pool + pool[-2:0:-1]
            m = seq[i % len(seq)]
            x = (t - t0) / max(t1 - t0, 1e-3)
            v = vel0 + (vel1 - vel0) * x
            M.add(bus, t, I.harp(m, v, R(f"arp-{t:.2f}-{m}"), damp=damp), gain_db, pan=-0.5 + (m - lo) / (hi - lo))
            t += step
            i += 1

    arp(st("s02") + 0.4, en("s03") - 0.2, N("D3"), N("F4"), 0.18, 0.24, step=BEAT)
    arp(st("s04"), en("s06") - 0.1, N("C3"), N("A5"), 0.2, 0.42, mode="updown")
    arp(st("s09") + 0.2, en("s09"), N("D3"), N("D4"), 0.16, 0.16, step=BEAT)
    arp(st("s10"), cut11 - 0.25, N("Bb2"), N("G5"), 0.16, 0.42, mode="up")
    arp(t21, st("s23") - 0.2, N("D3"), N("A5"), 0.32, 0.4, mode="updown")

    # s14: sad running pulse — muted low ostinato in eighths
    t = q(st("s14"))
    i = 0
    while t < en("s14") - 0.1:
        name = chord_at(t)
        root = N(BASS[name]) if name else N("D2")
        if root < N("C2"):
            root += 12
        pat = [root, root + 12, root + 7, root + 12]
        m = pat[i % 4]
        v = 0.5 if i % 4 == 0 else 0.32
        M.add("ost", t, I.harp(m, v, R(f"ost-{t:.2f}"), damp=0.12, bright=0.7), 0.0, pan=0.0)
        t += EIGHTH
        i += 1

    # ------------------------------------------------ drones
    M.add("drone", st("s12"), I.drone([N("D2"), N("A2")], en("s13") - st("s12"), R("dr12"), atk=1.5, rel=2.0,
                                      cutoff=300), 0.0)
    M.add("drone", st("s15"), I.drone([N("D2"), N("A2")], en("s16") - st("s15") - 0.1, R("dr15"), atk=2.0, rel=0.1,
                                      cutoff=260), -3.0)
    M.add("drone", st("s18"), I.drone([N("D2"), N("A2"), N("D3")], en("s19") - st("s18") - 1.6, R("dr18"), atk=2.5,
                                      rel=1.3, cutoff=220, beat=0.12), 1.0)
    t19 = st("s19") + 0.35 * dur("s19")
    M.add("drone", t19, I.drone([N("Bb2")], en("s19") - t19 - 1.4, R("dr19"), atk=1.2, rel=1.0, cutoff=260), -4.0)

    # ------------------------------------------------ shimmer layers
    M.add("shim", st("s15"), I.shimmer([N("A5"), N("D6"), N("E6"), N("A6")], dur("s15") - 0.5, R("sh15"), atk=1.5,
                                       rel=1.5), 0.0)
    M.add("shim", hit20 + 0.15, I.shimmer([N("D6"), N("F#6"), N("A6"), N("D7"), N("A5")],
                                          st("s23") - hit20 - 0.6, R("sh20"), atk=1.2, rel=1.8), 2.0)
    M.add("shim", boom25 + 0.05, I.shimmer([N("D6"), N("A6")], D - boom25 - 1.5, R("sh25"), atk=0.3, rel=1.4), -4.0)
    # bloom cascade
    casc = ["D5", "F#5", "A5", "D6", "F#6", "A6", "D7"]
    for i, nn in enumerate(casc):
        M.add("cel", hit20 + 0.35 + i * 0.09, I.celesta(N(nn), 0.32 * (1 - i * 0.08), R(f"casc{i}")), 0.0,
              pan=-0.6 + 0.2 * i)

    # ------------------------------------------------ brass
    def brass_swell(t0, notes, length, rel, shape, bus="brass", gain_db=0.0):
        n_ = int((length + rel) * SR)
        tt = tvec(n_)
        env = shape(tt)
        buf = np.zeros((2, n_))
        for m in notes:
            s = I.brass_note(N(m), length, R(f"br-{t0:.2f}-{m}"), 0.05, rel)
            buf += s[:, :n_]
        dark = lp(buf, 260, 2)
        bright = lp(buf, 1400, 2)
        b = np.clip(env / (env.max() + 1e-9), 0, 1) ** 1.3
        y = (dark * (1 - b) + bright * b) * env
        M.add(bus, t0, y, gain_db)

    def eye_shape(tt):
        return 0.55 * np.exp(-tt / 0.35) * np.clip(tt / 0.03, 0, 1) + 0.8 * np.clip(tt / 3.2, 0, 1) ** 1.6

    brass_swell(hit20, ["D2", "A2", "D3", "F#3", "A3"], t21 - hit20 + 0.2, 1.2, eye_shape, gain_db=0.0)
    brass_swell(t21, ["D2", "A2"], st("s23") - t21, 1.6,
                lambda tt: 0.75 * np.clip(tt / 0.5, 0, 1), gain_db=-2.0)
    brass_swell(q(st("s24")), ["D2", "D3"], stab25 - q(st("s24")) - 0.02, 0.15,
                lambda tt: np.clip(tt / (stab25 - q(st("s24"))), 0, 1) ** 2.2, gain_db=-1.0)
    brass_swell(stab25, ["D2", "Eb3", "G3", "Bb3"], 0.7, 1.2, lambda tt: np.exp(-tt / 0.5), gain_db=0.0)

    # ------------------------------------------------ low pulses (sub)
    t = q(st("s16") + 0.2)
    while t < st("s17") - 0.25:
        x = (t - st("s16")) / dur("s16")
        g = -16 + 12 * x
        M.add("pulse", t, I.low_pulse(73.42, R(f"p16-{t:.2f}"), 1.0, 0.35), g)
        M.add("pulse", t + 0.26, I.low_pulse(73.42, R(f"p16b-{t:.2f}"), 0.6, 0.3), g)
        t += BEAT
    t = q(st("s24"))
    while t < stab25 - 0.15:
        x = (t - st("s24")) / dur("s24")
        step = BEAT if x < 0.5 else EIGHTH
        M.add("pulse", t, I.low_pulse(73.42, R(f"p24-{t:.2f}"), 1.0, 0.3), -14 + 11 * x)
        t += step
    # s23 tremolo strings (tense suspension)
    for m in ["A4", "D5", "G5"]:
        M.add("str", st("s23") + 0.1, I.string_note(N(m), dur("s23") - 0.3, R(f"trem-{m}"), 0.6, 0.6, voices=3,
                                                     spread=8.0, sub=0.0, trem=0.55), -6.0)

    # ------------------------------------------------ the dying tone (bypasses the cut)
    M.add("solo", cut11 - 0.02, I.glass_tone(N("E5"), 3.2, R("dying")), 0.0, pan=0.05)
    # final ringing tail
    M.add("cel", boom25, I.celesta(N("D5"), 0.55, R("endD5"), decay=2.0), 0.0, pan=-0.1)
    M.add("cel", boom25 + 0.02, I.celesta(N("A5"), 0.3, R("endA5"), decay=1.8), 0.0, pan=0.2)
    M.add("harp", boom25, I.harp(N("D3"), 0.5, R("endD3"), damp=1.4), 0.0)
    cues.update(cut11=cut11, hit20=hit20, stab25=stab25, boom25=boom25, t21=t21)

    # ================================================ SFX
    def sfx(bus, t0, sig, gain_db, pan=0.0):
        X.add(bus, t0, sig, gain_db, pan)

    # s04 fire fox: warm shimmer + fire whoosh + embers
    t0 = st("s04") + 0.3
    sfx("sfx", t0, I.whoosh(R("fire-wh"), 1.5, 0.55, 250, 2200, 700, 1.0, -0.4, 0.5), -15)
    sfx("sfx", t0 + 0.4, I.crackle(R("embers"), 1.8, 45), -24)
    sfx("sfxw", t0 + 0.2, I.shimmer([N("F6"), N("A6"), N("C7"), N("F7")], 1.3, R("fx-sh04"), 0.6, 1.2, 0.8), -21)
    # s05 storm hawk: airy swell + distant thunder roll
    t0 = st("s05") + 0.15
    sfx("sfxw", t0, I.air_swell(R("air05"), 2.4), -22)
    sfx("sfxw", t0 + 0.8, I.thunder(R("thunder05"), 3.4, 0.7), -10)
    # s06 stone bear: deep rumble + low drum hit
    t0 = st("s06") + 0.2
    sfx("sfx", t0, I.rumble(R("stone06"), 2.6, 130, 0, 0.35), -13)
    sfx("sfxw", st("s06") + 0.55 * dur("s06"), I.drum_hit(R("drum06"), decay=0.45), -9)
    # s10 lantern begins to glow (soft rising shimmer)
    sfx("sfxw", tl.word("s10", "whispered"), I.shimmer([N("C6"), N("G6"), N("E7")], 1.6, R("fx-sh10"), 1.2, 0.8, 0.6),
        -27)
    # s11 flicker... and out
    sfx("sfx", tl.word("s11", "flickered"), I.flame_puff(R("flick"), 0.35, 900), -26)
    sfx("sfx", cut11 - 0.05, I.flame_puff(R("out"), 0.5, 500), -22)
    # night air in the square (very faint bed so the sfx stem breathes from the first frame)
    sfx("sfxw", 0.0, I.wind(R("night"), en("s06") + 1.0, center=380), -38)
    # wind beds
    sfx("sfxw", st("s12"), I.wind(R("wind12"), en("s13") - st("s12") + 1.0, center=420), -30)
    sfx("sfxw", st("s14") - 0.3, I.wind(R("wind14"), dur("s14") + 1.2, center=650), -20)
    sfx("sfxw", st("s15") - 0.4, I.wind(R("wind15"), en("s16") - st("s15") + 0.4, center=900, cold=True), -26)
    # s16 ice cracks + glow hum
    sfx("sfx", st("s16") + 0.3, I.glow_hum(R("hum16"), st("s17") - st("s16") - 0.25, atk=1.5), -20)
    crack_t = [st("s16") + 0.12, tl.word("s16", "beneath") - 0.05, tl.word("s16", "ice") + 0.12,
               a1("s16") + 0.1, a1("s16") + 0.45, a1("s16") + 0.62, en("s16") - 0.12]
    crack_g = [-14, -24, -24, -11, -15, -13, -10]
    for i, (tc, gc) in enumerate(zip(crack_t, crack_g)):
        if tc < st("s17") - 0.08:
            sfx("sfxc", tc, I.ice_crack(R(f"crack{i}"), 0.6 + 0.2 * (i % 3)), gc, pan=[-0.5, 0.4, -0.2, 0.6, -0.6,
                                                                                       0.2, 0.0][i % 7])
    # s17 big ice shatter, falling whoosh into silence, deep tail
    sfx("sfxc", st("s17") + 0.01, I.shatter(R("shatter")), -4)
    fw0 = st("s17") + 0.35
    fwd = max(1.2, min(tl.word("s17", "sound") + 0.15 - fw0, 3.2))
    sfx("sfxc", fw0, I.falling_whoosh(R("fall17"), fwd), -12)
    # transition whooshes on major scene changes
    for a, b in [("s08", "s09"), ("s13", "s14"), ("s14", "s15"), ("s17", "s18"), ("s22", "s23")]:
        tb = st(b)
        sfx("sfx", tb - 0.85, I.whoosh(R(f"tr-{b}"), 1.25, 0.68, 300, 1500, 450, 0.9), -19)
    # s18-s19 cavern: drips, air, chain groans
    rg = R("drips")
    t = st("s18") + 0.6
    while t < en("s19") - 0.7:
        sfx("sfxc", t, I.drip(rg), -26 + rg.uniform(-4, 2), pan=rg.uniform(-0.8, 0.8))
        t += rg.uniform(1.0, 2.2)
    sfx("sfxc", st("s18"), I.wind(R("cave-air"), en("s19") - st("s18"), center=180), -30)
    sfx("sfxc", st("s18") + 1.0, I.chain_groan(R("chain1"), 2.8, 58), -15, pan=-0.4)
    sfx("sfxc", st("s19") + 0.1, I.chain_groan(R("chain2"), 2.4, 66), -14, pan=0.45)
    sfx("sfxc", st("s19") + 0.5 * dur("s19"), I.chain_groan(R("chain3"), 1.6, 52), -16, pan=-0.1)
    # s20: the eye opens — sub boom + rising sparkle sweep
    sfx("sfxc", hit20, I.boom(R("boom20"), 64, 30, 0.4, 1.1, 2.4), -3)
    sfx("sfxw", hit20 + 0.2, I.shimmer([N("D7"), N("A7"), N("F#7")], 2.0, R("fx-sh20"), 1.6, 1.5, 0.8), -24)
    # s23 tremor rumble
    sfx("sfx", st("s23") + 0.15, I.rumble(R("tremor23"), dur("s23") - 0.3, 110, 0.6, 0.45), -13)
    # s24 -> s25 unresolved hit, s25 final deep boom
    sfx("sfxw", stab25 - 1.3, I.reverse_swell(R("rev24"), 1.3), -20)
    sfx("sfxc", stab25, I.boom(R("boom25a"), 80, 38, 0.25, 0.6, 2.0), -7)
    sfx("sfxc", boom25, I.boom(R("boom25b"), 58, 28, 0.5, 1.6, 2.6), -4)

    return M, X, cues


# ============================================================== bus processing & master
# target RMS (dBFS, pre-limiter) of the music per shot: the dynamic arc of the piece
ARC = {"s01": -30, "s02": -25, "s03": -24, "s04": -23, "s05": -22, "s06": -21, "s07": -26, "s08": -27,
       "s09": -28, "s10": -24, "s11": -25, "s12": -32, "s13": -31, "s14": -27, "s15": -30, "s16": -26,
       "s17": None, "s18": -31, "s19": -30, "s20": -16, "s21": -17, "s22": -17, "s23": -21, "s24": -22,
       "s25": -19}


def process_music(M, tl, cues):
    n = M.n
    st, en = tl.st, tl.en
    D = tl.duration
    cut11, hit20, t21, stab25, boom25 = (cues[k] for k in ("cut11", "hit20", "t21", "stab25", "boom25"))

    # pad brightness (0 = dark 650 Hz, 1 = open 2.2 kHz)
    bright = automation([(0, 0.05), (st("s02"), 0.35), (st("s04"), 0.4), (en("s06"), 0.75), (st("s07"), 0.3),
                         (en("s09"), 0.25), (st("s10"), 0.3), (cut11, 0.75), (st("s12"), 0.0), (en("s13"), 0.05),
                         (st("s14"), 0.15), (st("s15"), 0.3), (st("s16"), 0.2), (st("s17"), 0.65),
                         (hit20, 0.35), (hit20 + 3.0, 1.0), (st("s23"), 0.9), (st("s24"), 0.25),
                         (stab25, 0.8), (D, 0.4)], n, db=False)
    pad_db = automation([(0, -9), (st("s02"), -4), (st("s04"), -4), (en("s06"), 0), (st("s07"), -6),
                         (en("s09"), -7), (st("s10"), -6), (cut11, -1), (st("s12"), -8), (en("s13"), -8),
                         (st("s14"), -6), (st("s15"), -10), (st("s16"), -9), (st("s17"), -3),
                         (hit20, -2), (t21, 1), (st("s23"), -1), (st("s24"), -5), (stab25, 0), (D, -3)], n)

    def pad_proc(x, b):
        dark = lp(x, 650, 2)
        br = lp(x, 2200, 2)
        y = dark * (1 - b) + br * b
        return hp(y, 120, 2)

    out = {}
    out["str"] = pad_proc(M.bus("str"), bright) * pad_db * 10 ** (-17 / 20)
    out["bass"] = hp(lp(M.bus("bass"), 300, 2), 38, 2) * pad_db * 10 ** (-25 / 20)
    ch = M.bus("choir")
    form = 1.0 * peak_bp(ch, 730, 4) + 0.6 * peak_bp(ch, 1090, 5) + 0.25 * peak_bp(ch, 2440, 6)
    out["choir"] = hp(lp(form, 3000, 2), 150, 2) * 10 ** (-20 / 20)
    out["lead"] = hp(lp(M.bus("lead"), 2600, 2), 180, 2) * 10 ** (-20 / 20)
    out["brass"] = hp(M.bus("brass"), 45, 2) * 10 ** (-17 / 20)
    out["cel"] = hp(lp(M.bus("cel"), 6500, 2), 180, 2) * 10 ** (-14 / 20)
    out["harp"] = hp(lp(M.bus("harp"), 5000, 2), 90, 2) * 10 ** (-13 / 20)
    out["ost"] = lp(M.bus("ost"), 900, 2) * 10 ** (-12 / 20)
    out["shim"] = hp(lp(M.bus("shim"), 8000, 2), 900, 2) * 10 ** (-27 / 20)
    out["drone"] = hp(M.bus("drone"), 45, 2) * 10 ** (-22 / 20)
    out["pulse"] = M.bus("pulse") * 10 ** (-14 / 20)
    solo = hp(M.bus("solo"), 200, 2) * 10 ** (-27 / 20)

    sends = {"str": 0.55, "bass": 0.15, "choir": 0.8, "lead": 0.45, "brass": 0.35, "cel": 0.9, "harp": 0.6,
             "ost": 0.25, "shim": 1.1, "drone": 0.4, "pulse": 0.1}
    cave = automation([(0, 0), (st("s18") - 0.5, 0), (st("s18"), 1), (st("s23") - 0.3, 1), (st("s23"), 0), (D, 0)],
                      n, db=False)
    dry = sum(out.values())
    send = sum(out[k] * sends[k] for k in out)
    hall = make_ir(3.2, 4.2, "hall", predelay=0.025)
    cave_ir = make_ir(6.0, 7.5, "cave", predelay=0.045, width=1.0)
    wet = convolve_bus(send * (1 - cave), hall) * 0.55 + convolve_bus(send * cave, cave_ir) * 0.6
    mix = dry + wet

    # --- level ride: bring every shot to its place in the dynamic arc (constant gain per shot,
    #     changes ramped in the 0.4 s before each cut so hits land at their final level)
    windows = {sid: (st(sid), en(sid)) for sid in tl.order}
    windows["s11"] = (st("s11"), cut11)
    knots = []
    gains = {}
    for sid in tl.order:
        tgt = ARC.get(sid)
        if tgt is None:
            continue
        a, b = (int(v * SR) for v in windows[sid])
        meas = 20 * np.log10(rms(mix[:, a:b]) + 1e-9)
        gains[sid] = float(np.clip(tgt - meas, -14.0, 10.0))
    last = None
    for sid in tl.order:
        g_ = gains.get(sid, last if last is not None else 0.0)
        if last is None:
            knots.append((0.0, g_))
        else:
            knots += [(st(sid) - 0.4, last), (st(sid) + 0.02, g_)]
        last = g_
    knots.append((D, last))
    cues["ride_db"] = {k: round(v, 1) for k, v in gains.items()}
    mix *= automation(knots, n, smooth=0.02)

    # global music automation: the two hard cuts + final fade-out
    g = automation([(0, 0), (cut11 - 0.01, 0), (cut11 + 0.16, -90), (st("s12") - 0.05, -90), (st("s12"), 0),
                    (st("s17") - 0.02, 0), (st("s17") + 0.12, -90), (st("s18") - 0.05, -90), (st("s18"), 0),
                    (boom25 + 0.4, 0), (D, -60)], n)
    mix *= g
    solo_mix = solo + convolve_bus(solo * 0.9, hall) * 0.6
    mix += solo_mix
    mix = compress(mix, -14.0, 1.8) * 10 ** (-1.0 / 20)
    return finalize(mix, -3.2, 0.01, 0.6)


def process_sfx(X, tl):
    room = make_ir(1.8, 2.5, "sfx-room", predelay=0.015)
    cave = make_ir(6.5, 8.0, "sfx-cave", predelay=0.05)
    dry = X.bus("sfx") + X.bus("sfxw") + X.bus("sfxc")
    wet = (convolve_bus(X.bus("sfx") * 0.25 + X.bus("sfxw") * 0.6, room) * 0.5
           + convolve_bus(X.bus("sfxc") * 0.8, cave) * 0.5)
    mix = dry + wet
    mix = compress(mix, -12.0, 1.6, 0.03, 0.2) * 10 ** (-4.0 / 20)
    return finalize(mix, -3.2, 0.01, 0.4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timeline", default=os.path.join(ROOT, "build", "timeline.json"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "build"))
    ap.add_argument("--cues", action="store_true", help="print the resolved cue list")
    args = ap.parse_args()
    t_start = time.time()
    tl_path = args.timeline
    if not os.path.exists(tl_path):
        print(f"[score] timeline {tl_path} not found -> using provisional {SCRATCH_TL}")
        tl_path = make_provisional(SCRATCH_TL) if not os.path.exists(SCRATCH_TL) else SCRATCH_TL
    tl = Timeline(tl_path)
    print(f"[score] timeline: {tl_path}  duration={tl.duration:.3f}s  shots={len(tl.order)}")
    M, X, cues = compose(tl)
    print(f"[score] composed in {time.time() - t_start:.1f}s")
    music = process_music(M, tl, cues)
    sfx = process_sfx(X, tl)
    os.makedirs(args.out_dir, exist_ok=True)
    n = int(round(tl.duration * SR))
    assert music.shape == (2, n) and sfx.shape == (2, n)
    assert np.isfinite(music).all() and np.isfinite(sfx).all()
    write_wav(os.path.join(args.out_dir, "music.wav"), music)
    write_wav(os.path.join(args.out_dir, "sfx.wav"), sfx)
    if args.cues:
        for k, v in cues.items():
            print(f"  cue {k}: {v}")
    print(f"[score] wrote music.wav / sfx.wav to {args.out_dir} ({n} samples) in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()

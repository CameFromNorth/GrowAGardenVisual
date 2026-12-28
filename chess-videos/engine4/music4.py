"""Stil 4 music presets: original, fully synthesized edit tracks (numpy/scipy only, no samples, no borrowed melody).

Genres (edit research: content/edit_research.md -- drift phonk dominates edits, phonk 130-160 bpm, Brazilian
"montagem" funk around 130, "slowed" templates, slow-mo + low-pass/reverb 1-2 bars before the drop):

  drift    drift phonk: pitched cowbell riff, swung 16th hats, distorted gliding 808, dark pad (130-160 bpm)
  funk     Brazilian phonk / funk: tamborzao-like syncopated tambor pattern over an on-beat kick, cowbell melody,
           formant "vocal-chop-like" synth stabs (no voice), punchy 808 (130-170 bpm)
  trap     dark trap / hard 808: half-time clap, hat rolls (16th/32nd/triplets), long sliding 808s, FM bell (138-145)
  slowed   slowed + reverb intro and build (half-time, low-passed, drenched, vinyl hiss) into a hard dry drop
           (drift or funk drop; any bpm)

Every riff is generated from the seed (random walk on a minor/phrygian/harmonic-minor scale with a rhythm template),
so each seed is a different melody. Arrangement for a Stil 4 mix edit (all sections on the bar grid):

  intro  pre_bars-3 bars (the edit's hook + run-up sits in its second half; the video starts mid-intro)
  build  3 bars: impact on its downbeat (the blunder), riser, snare roll, low-pass + reverb "slow-mo" dip in the last bar
  drop   drop_bars bars of full energy (brilliant move on beat 1, mating sequence, CHECKMATE on a later downbeat)
  end    1 bar: final hit (kick + boom + crash), then a tail

    from engine4 import music4
    info = music4.generate("assets4/music/x.wav", "drift", bpm=145, seed=3)

`info` (also written to <wav>.json) holds bpm, drop_time, the section times and the master numbers.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from engine2 import music as M
from engine2.audio import _limit, _true_peak_db

SR = M.SR
SCALES = {"phrygian": [0, 1, 3, 5, 7, 8, 10], "minor": [0, 2, 3, 5, 7, 8, 10], "harm": [0, 2, 3, 5, 7, 8, 11],
          "dorian_b2": [0, 1, 3, 5, 7, 9, 10]}
PROGS = [[0, -4, -2, 0], [0, 1, 0, -2], [0, -4, -5, -2], [0, 3, 1, 0], [0, -2, -4, 1]]


# ------------------------------------------------------------------ extra instruments
def snare(rng, tone=190.0, length=0.28):
    n = int(length * SR)
    t = np.arange(n) / SR
    body = np.sin(2 * np.pi * (tone + 60 * np.exp(-t / 0.01)) * t) * np.exp(-t / 0.05)
    nz = M._bp(rng.standard_normal(n), 1500, 9000) * np.exp(-t / 0.09)
    return np.tanh(1.4 * (0.6 * body + 0.8 * nz)) * 0.8


def tambor(rng, f0=230.0, length=0.22):
    """tuned mid drum for the tamborzao-like pattern (kept above ~150 Hz so the low band stays on the beat)."""
    n = int(length * SR)
    t = np.arange(n) / SR
    f = f0 * (1 + 0.8 * np.exp(-t / 0.012))
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.07)
    x += 0.06 * M._bp(rng.standard_normal(n), 800, 2500) * np.exp(-t / 0.006)
    return M._lp(M._hp(np.tanh(1.8 * x), 150), 2500) * 0.7


def shaker(rng, length=0.06):
    n = int(length * SR)
    t = np.arange(n) / SR
    return M._hp(rng.standard_normal(n), 5000) * np.exp(-t / 0.015) * 0.25


FORMANTS = {"a": (800, 1250, 2600), "o": (480, 880, 2500), "e": (420, 2000, 2700), "i": (300, 2300, 3000),
            "u": (330, 800, 2300)}


def chop(freq, vowel="a", length=0.16, slide=0.0):
    """vocal-chop-LIKE synth stab: a buzzy pulse through three formant band-passes (no voice, no sample)."""
    n = int(length * SR)
    t = np.arange(n) / SR
    f = freq * 2 ** (slide * np.clip(t / length, 0, 1) / 12)
    ph = 2 * np.pi * np.cumsum(f) / SR
    src = signal.sawtooth(ph) + 0.5 * signal.square(ph, 0.3)
    out = np.zeros(n)
    for k, fc in enumerate(FORMANTS[vowel]):
        out += M._bp(src, fc * 0.88, fc * 1.12) * (1.0, 0.6, 0.3)[k]
    env = np.minimum(1, t / 0.006) * np.exp(-t / (length * 0.45))
    return np.tanh(2.0 * out * env) * 0.45


def bell(freq, length=0.9, index=3.0):
    """dark FM bell."""
    n = int(length * SR)
    t = np.arange(n) / SR
    mod = index * np.exp(-t / 0.25) * np.sin(2 * np.pi * freq * 3.5 * t)
    x = np.sin(2 * np.pi * freq * t + mod) * np.exp(-t / 0.45)
    x += 0.3 * np.sin(2 * np.pi * freq * 2 * t) * np.exp(-t / 0.2)
    return x * 0.35


def pluck(freq, length=0.35):
    n = int(length * SR)
    t = np.arange(n) / SR
    x = signal.sawtooth(2 * np.pi * freq * t) + 0.5 * signal.sawtooth(2 * np.pi * freq * 1.005 * t)
    x = M.sweep_lowpass(x * np.exp(-t / 0.12), 5000, 600)
    return x * 0.35


def tick(rng, length=0.05):
    """short broadband rim/tick on every beat: makes every quarter note equally 'wide' in the spectrum so beat
    trackers (librosa, median onset strength) lock to the real tempo instead of half of it."""
    n = int(length * SR)
    t = np.arange(n) / SR
    return M._bp(rng.standard_normal(n), 1200, 9000) * np.exp(-t / 0.010) * 0.5


def vinyl(rng, n):
    hiss = M._bp(rng.standard_normal(n), 2000, 9000) * 0.012
    cr = (rng.random(n) < 30 / SR) * rng.uniform(-1, 1, n)
    cr = M._hp(cr, 1500) * 0.25
    return hiss + cr


# ------------------------------------------------------------------ generated riffs (seeded, original)
RHYTHMS = {
    # 16th steps over 2 bars (32 steps)
    "drift": [[0, 3, 6, 8, 10, 11, 14, 16, 19, 22, 24, 26, 28, 30], [0, 2, 3, 6, 8, 10, 12, 14, 16, 18, 19, 22, 24, 27, 30],
              [0, 3, 6, 9, 12, 14, 16, 19, 22, 25, 28, 30]],
    "funk": [[0, 2, 4, 7, 8, 10, 12, 15, 16, 18, 20, 23, 24, 26, 28, 31], [0, 3, 4, 6, 8, 11, 12, 14, 16, 19, 20, 22, 24, 27, 28, 30],
             [0, 2, 3, 6, 8, 10, 11, 14, 16, 18, 19, 22, 24, 26, 27, 30]],
    "trap": [[0, 6, 12, 16, 22, 28], [0, 4, 6, 12, 16, 20, 22, 28], [0, 3, 6, 10, 16, 19, 22, 26]],
}


def make_riff(rng, scale, rhythm, span=9, start_deg=7):
    """random walk on scale degrees; bar starts lean to root/fifth/octave. -> [(step, semitones)]"""
    sc = SCALES[scale]
    deg = start_deg
    out = []
    for st in rhythm:
        if st % 16 == 0:
            deg = rng.choice([7, 4, 7, 9]) if st == 0 else rng.choice([4, 7, 6])
        else:
            deg += int(rng.choice([-2, -1, -1, 1, 1, 2, 0, -3]))
            deg = int(np.clip(deg, 1, span + 3))
        o, d = divmod(deg, 7)
        out.append((st, sc[d] + 12 * o - 12))
    return out


def vary(rng, riff, scale):
    """B variation: second bar answered a step higher / some notes moved."""
    sc = SCALES[scale]
    out = []
    for st, semi in riff:
        if st >= 16 and rng.random() < 0.55:
            semi += int(rng.choice([1, 2, -1, 3]))
            # snap to scale
            o, r = divmod(semi + 12, 12)
            r = min(sc, key=lambda x: abs(x - r))
            semi = r + 12 * o - 12
        out.append((st, semi))
    return out


# ------------------------------------------------------------------ presets
PRESETS = {
    "drift": {"bpm": (130, 160), "root": (28, 33), "swing": (0.08, 0.16), "drive": (2.3, 3.0),
              "scale": ["phrygian", "minor", "harm"], "lead": "cowbell", "drums": "drift", "bass": "glide"},
    "funk": {"bpm": (128, 170), "root": (29, 34), "swing": (0.0, 0.06), "drive": (2.6, 3.2),
             "scale": ["minor", "phrygian", "dorian_b2"], "lead": "cowbell+chop", "drums": "funk", "bass": "punch"},
    "trap": {"bpm": (136, 146), "root": (26, 31), "swing": (0.0, 0.04), "drive": (2.8, 3.6),
             "scale": ["harm", "minor", "phrygian"], "lead": "bell", "drums": "trap", "bass": "long"},
    "slowed": {"bpm": (130, 160), "root": (28, 32), "swing": (0.06, 0.12), "drive": (2.4, 3.0),
               "scale": ["minor", "harm", "phrygian"], "lead": "cowbell", "drums": "drift", "bass": "glide",
               "slowed": True},
}


def generate(path, preset="drift", bpm=None, seed=1, pre_bars=None, build_bars=3, drop_bars=6, tail=2.5,
             target_lufs=-14.0, drop_style=None, name=None):
    P = dict(PRESETS[preset])
    rng = np.random.default_rng(seed)
    lo, hi = P["bpm"]
    bpm = float(bpm if bpm is not None else round(rng.uniform(lo, hi)))
    root = int(rng.integers(P["root"][0], P["root"][1] + 1))
    swing = float(rng.uniform(*P["swing"]))
    drive = float(rng.uniform(*P["drive"]))
    scale = str(rng.choice(P["scale"]))
    slowed = bool(P.get("slowed"))
    drop_style = drop_style or ("funk" if (slowed and seed % 2) else P["drums"])
    lead_kind = P["lead"] if not slowed else ("cowbell+chop" if drop_style == "funk" else "cowbell")
    beat = 60.0 / bpm
    bar_s = 4 * beat
    s16 = beat / 4
    if pre_bars is None:                       # the drop sits >= 23 s in, so any edit's run-up fits before it
        pre_bars = int(math.ceil(23.0 / bar_s))
        pre_bars += pre_bars % 2
    intro_bars = pre_bars - build_bars
    structure = [("intro", intro_bars), ("build", build_bars), ("drop", drop_bars), ("end", 1)]
    total = (pre_bars + drop_bars + 1) * bar_s + tail
    n = int(total * SR)
    T = lambda bar, step=0.0: (bar * 16 + step) * s16  # noqa: E731
    sw = lambda st: swing * s16 if st % 2 else 0.0      # noqa: E731

    trk = {k: np.zeros(n) for k in ("kick", "snare", "hat", "perc", "lead", "chop", "fx")}
    pad_st = np.zeros((n, 2))
    kick_t, bass_notes = [], []
    prog = PROGS[int(rng.integers(len(PROGS)))]
    rhy_key = "funk" if lead_kind.startswith("cowbell+") else ("trap" if P["lead"] == "bell" else "drift")
    rA = RHYTHMS[rhy_key][int(rng.integers(len(RHYTHMS[rhy_key])))]
    riffA = make_riff(rng, scale, rA)
    riffB = vary(rng, riffA, scale)
    riffI = [(st, s) for st, s in riffA if st % 4 == 0] or riffA[:4]
    lead_root = root + 36 if P["lead"] != "bell" else root + 24
    chop_pat = sorted(set(int(x) for x in rng.choice([2, 6, 10, 14, 18, 22, 26, 30, 3, 11, 19, 27], 5, replace=False)))
    vowels = list(rng.choice(list(FORMANTS), 4))
    sections, prev_f = [], None

    def put(k, x, t, g=1.0):
        M._place(trk[k], x, t, g)

    def kick_at(t, g=1.0, p=1.0):
        put("kick", M.kick(rng, p), t, g)
        kick_t.append(t)

    def hats(bb, dens, vel=1.0):
        # quarter notes clearly accented: the beat tracker must hear every beat (not only the 2-beat clap cycle)
        for st in range(0, 16, dens):
            v = (1.0 if st % 4 == 0 else 0.42 if st % 2 == 0 else 0.3) * rng.uniform(0.85, 1.0) * vel
            put("hat", M.hat(rng, False), T(bb, st) + sw(st) + rng.normal(0, 0.0015), v)

    def lead_notes(bb, riff, gain=1.0, octave=0, filt_only=False):
        for st, semi in riff:
            b2 = bb + st // 16
            f = M.mtof(lead_root + semi + 12 * octave)
            v = rng.uniform(0.82, 1.0) * (1.0 if st % 4 == 0 else 0.85) * gain
            t0 = T(bb, st) + sw(st)
            if P["lead"] == "bell":
                put("lead", bell(f), t0, v * 0.9)
            else:
                put("lead", M.cowbell(f), t0, v)
            del b2

    def bass_line(bb, kind):
        nonlocal prev_f
        for half in range(2):
            ch = prog[(bb * 2 + half) // 2 % len(prog)] if kind != "long" else prog[bb % len(prog)]
            t0 = T(bb, half * 8)
            if kind == "glide":
                pat = [(0, 0, 6, False), (6, 3, 2, True)] if half == 0 else [(0, -2, 4, False), (4, 0, 4, True)]
            elif kind == "punch":
                pat = [(0, 0, 3, False), (3, 0, 2, False), (6, 7 if half else 3, 2, True)]
            else:                                  # long 808s with a slide at the end of the bar
                if half == 1:
                    continue
                pat = [(0, 0, 12, False), (12, rng.choice([-2, 3, 5, 7]), 4, True)]
            for st, semi, ln, gl in pat:
                fr = M.mtof(root + 12 + ch + semi)
                tt = t0 + st * s16
                bass_notes.append((tt, tt + ln * s16, fr, prev_f if gl and prev_f else None))
                prev_f = fr

    bar = 0
    for sec, nb in structure:
        sections.append({"name": sec, "bar": bar, "t": round(T(bar), 4), "bars": nb})
        for b in range(nb):
            bb = bar + b
            last = b == nb - 1
            if sec != "end":
                for st in (0, 4, 8, 12):
                    put("perc", tick(rng), T(bb, st), (0.55 if sec == "drop" else 0.42) * (1.4 if P["drums"] == "funk" else 1.0)
                        * rng.uniform(0.9, 1.0))
            if sec == "intro":
                late = b >= nb - 4                 # last 4 intro bars: a bit more drive under the run-up
                if slowed:                         # half-time feel, but a clear quarter-note pulse for the beat grid
                    kick_at(T(bb, 0), 0.55, 0.65)
                    if b % 2 == 1:
                        kick_at(T(bb, 10), 0.4, 0.55)
                    put("snare", snare(rng, 170), T(bb, 8), 0.35)
                    for st in range(0, 16, 2):
                        put("hat", M.hat(rng), T(bb, st), 0.5 if st % 4 == 0 else 0.25)
                    if b % 2 == 0:
                        lead_notes(bb, riffI, 0.8, octave=-1)
                else:
                    kick_at(T(bb, 0), 0.55, 0.65)
                    kick_at(T(bb, 8), 0.45 if not late else 0.55, 0.6)
                    if b >= 1:
                        for st in (4, 12):
                            put("snare", M.clap(rng), T(bb, st), 0.30 if not late else 0.42)
                    hats(bb, 2, 0.8 if late else 0.65)
                    if b % 2 == 0:
                        lead_notes(bb, riffI if not late else riffA, 0.7 if late else 0.6)
                    if P["drums"] == "funk" and late:
                        for st in (0, 3, 6, 10):
                            put("perc", tambor(rng, 210), T(bb, st), 0.45)
            elif sec == "build":
                if b == 0:                           # the blunder hit on the build's downbeat
                    kick_at(T(bb, 0), 0.95, 1.1)
                    M._place(trk["fx"], M.crash(rng, 1.6), T(bb, 0), 0.55)
                    M._place(trk["fx"], M.boom(1.2), T(bb, 0), 0.5)
                if not last:
                    kick_at(T(bb, 8), 0.6, 0.7) if b > 0 else None
                    hats(bb, 2, 0.7)
                    if b % 2 == 0 or nb < 3:
                        lead_notes(bb, riffA, 0.75, octave=-1 if slowed else 0)
                    roll = list(range(0, 16, 4)) if b == nb - 2 else []
                    for i, st in enumerate(roll):
                        put("snare", snare(rng), T(bb, st), 0.25 + 0.05 * i)
                else:                                # slow-mo bar: half-time, roll accelerating into a gap
                    kick_at(T(bb, 0), 0.6, 0.8)
                    for i, st in enumerate(list(range(0, 8, 2)) + list(range(8, 14))):
                        put("snare", snare(rng), T(bb, st), 0.30 + 0.035 * i)
                    lead_notes(bb, [(0, riffA[0][1]), (8, riffA[0][1] - 2)], 0.7, octave=-1)
                if b % 2 == 0 or nb == 1:
                    pass
            elif sec == "drop":
                ds = drop_style
                if ds == "drift":
                    kp = [0, 8, 11] if b % 2 == 0 else [0, 8, 14]
                    for st in kp:
                        kick_at(T(bb, st), 1.0 if st in (0, 8) else 0.7, 1.0 if st in (0, 8) else 0.8)
                    for st in (4, 12):
                        put("snare", M.clap(rng), T(bb, st), rng.uniform(0.85, 1.0))
                    hats(bb, 1, 1.0)
                    if b % 4 == 3:
                        for k in range(6):
                            put("hat", M.hat(rng), T(bb, 13) + k * s16 / 2, 0.35 + 0.08 * k)
                    for st in (6, 14):
                        put("hat", M.hat(rng, True), T(bb, st) + sw(st), 0.5)
                elif ds == "funk":
                    for st in (0, 8):
                        kick_at(T(bb, st), 1.0, 1.0)
                    for st in (0, 3, 6, 10, 12) if b % 2 == 0 else (0, 3, 6, 10, 13, 14):
                        put("perc", tambor(rng, 230 if st in (0, 6, 12) else 300), T(bb, st), 0.75)
                    for st in (4, 12):
                        put("snare", M.clap(rng), T(bb, st), 0.9)
                    for st in range(0, 16, 2):
                        put("hat", shaker(rng), T(bb, st), 0.9 if st % 4 == 0 else 0.6)
                        put("hat", M.hat(rng), T(bb, st), 0.35)
                else:  # trap
                    kp = [0, 10] if b % 2 == 0 else [0, 7, 10]
                    for st in kp:
                        kick_at(T(bb, st), 1.0 if st == 0 else 0.75, 1.0)
                    put("snare", snare(rng, 200), T(bb, 8), 1.0)
                    put("snare", M.clap(rng), T(bb, 8), 0.6)
                    # hats: 8ths with 16th / 32nd / triplet rolls
                    for st in range(0, 16, 2):
                        put("hat", M.hat(rng), T(bb, st), 1.0 if st % 4 == 0 else 0.4)
                    kind = b % 3
                    if kind == 0:
                        for k in range(8):
                            put("hat", M.hat(rng), T(bb, 12) + k * s16 / 2, 0.3 + 0.05 * k)
                    elif kind == 1:
                        for k in range(6):
                            put("hat", M.hat(rng), T(bb, 4) + k * (beat / 6), 0.45)
                    else:
                        for st in (13, 14, 15):
                            put("hat", M.hat(rng), T(bb, st), 0.45)
                if b % 2 == 0:
                    lead_notes(bb, riffA if (b // 2) % 2 == 0 else riffB, 1.0)
                if "chop" in lead_kind:
                    for st in chop_pat:
                        semi = int(rng.choice([0, 3, 7, 10, 12]))
                        put("chop", chop(M.mtof(root + 48 + semi), str(vowels[(st // 4) % 4]),
                                         0.14 if st % 4 else 0.2, slide=float(rng.choice([0, 0, -2, 2]))),
                            T(bb, st), rng.uniform(0.7, 1.0))
                if b % 2 == 0:                      # accent crash every 2 bars (strong downbeats for the mate)
                    M._place(trk["fx"], M.crash(rng, 1.4), T(bb, 0), 0.55 if b else 1.0)
            elif sec == "end":
                kick_at(T(bb, 0), 1.0, 1.2)
                M._place(trk["fx"], M.boom(2.2), T(bb, 0), 0.9)
                M._place(trk["fx"], M.crash(rng, 2.6), T(bb, 0), 1.0)
                bass_notes.append((T(bb, 0), T(bb, 0) + 1.6, M.mtof(root + 12), M.mtof(root + 24)))
            # 808
            if sec == "drop":
                bass_line(bb, P["bass"] if drop_style == P["drums"] else ("punch" if drop_style == "funk" else "glide"))
            elif sec == "build" and not last:
                bass_notes.append((T(bb, 0), T(bb, 0) + 12 * s16, M.mtof(root + 12 + prog[0]), None))
            elif sec == "intro" and not slowed and b >= nb - 2:
                bass_notes.append((T(bb, 0), T(bb, 0) + 6 * s16, M.mtof(root + 12), None))
        # section fx + pads
        seg = int(nb * 4 * beat * SR)
        i0 = int(T(bar) * SR)
        if sec == "build":
            M._place(trk["fx"], M.riser(rng, nb * 4 * beat), T(bar), 0.8)
        if sec == "drop":
            M._place(trk["fx"], M.boom(), T(bar), 0.85)
            chord = [root + 24, root + 27, root + 31, root + 36]
            pad_st[i0:i0 + seg] += M.pad(chord, seg, rng, cutoff=1500)[: n - i0] * 2.0
        if sec in ("intro", "build"):
            chord = [root + 24, root + 27, root + 31]
            p = M.pad(chord, seg, rng, cutoff=600 if sec == "intro" else 900) * (1.6 if slowed else 1.0)
            fade = np.minimum(1, np.arange(seg) / (0.8 * SR))[:, None]
            pad_st[i0:i0 + seg] += (p * fade)[: n - i0]
        bar += nb

    bass = M.bass_808(bass_notes, n, drive)
    t_build = next(s["t"] for s in sections if s["name"] == "build")
    t_drop = next(s["t"] for s in sections if s["name"] == "drop")
    ib, idp = int(t_build * SR), int(t_drop * SR)
    # filter: intro low-passed, opens through the build; the build's last bar dips (slow-mo) before the drop
    last_bar = int((t_drop - bar_s) * SR)
    for k in ("lead", "chop"):
        trk[k][:ib] = M.sweep_lowpass(trk[k][:ib], 900 if slowed else 1400, 2600 if slowed else 4500)
    for k in ("lead", "hat", "chop"):
        trk[k][ib:last_bar] = M.sweep_lowpass(trk[k][ib:last_bar], 2600, 9000)
        trk[k][last_bar:idp] = M.sweep_lowpass(trk[k][last_bar:idp], 2200, 700)
    pad_st[:idp] = M.sweep_lowpass(pad_st[:idp], 400, 2500)
    # the very last beat before the drop: short gap (kick/bass out) so the drop slams
    gap = int(beat * 0.9 * SR)
    for k in ("kick", "perc"):
        trk[k][idp - gap:idp] *= 0.15
    bass[idp - gap:idp] *= 0.1
    gate = np.ones(n)                       # everything but the reverb tail drops away in that last beat
    gate[idp - gap:idp] = np.linspace(1.0, 0.25, gap) ** 2
    sc_strong = M._sidechain(n, kick_t, 6.0)
    sc_soft = M._sidechain(n, kick_t, 2.5)
    low = trk["kick"] * 0.8 + bass * sc_soft * 0.42
    top = np.zeros((n, 2))
    top += M._width(trk["hat"] * sc_soft, 9, 0.6) * 1.7
    top += M._width(trk["lead"] * sc_strong, 13, 0.45) * 1.55
    top += M._width(trk["chop"] * sc_strong, 21, 0.5) * 1.2
    top += M._width(trk["perc"], 5, 0.25) * 1.1
    top += pad_st * sc_strong[:, None] * 3.0
    top += M._width(trk["snare"], 7, 0.3) * 1.1
    fx = M._width(trk["fx"], 17, 0.4) * 0.8
    top *= gate[:, None]
    fx *= gate[:, None]
    rev = M._reverb(top * 0.5 + fx * 0.3, rng, secs=3.2 if slowed else 1.8, decay=1.0 if slowed else 0.45)
    wet = np.full(n, 0.35)
    if slowed:                                    # drenched before the drop, dry and hard after it
        wet[:idp] = 1.1
        wet[idp:idp + int(0.3 * SR)] = np.linspace(1.1, 0.25, min(int(0.3 * SR), n - idp))
        wet[idp + int(0.3 * SR):] = 0.25
        top[:idp] *= 0.75
        low[:idp] = M._lp(low[:idp], 220)
        vin = vinyl(rng, idp)
        top[:idp] += np.stack([vin, vin], 1)
    else:
        wet[last_bar:idp] = 0.8                   # reverb swell in the slow-mo bar
    mix = low[:, None] + top + fx + rev * wet[:, None]
    mix = np.tanh(1.15 * mix) / 1.15
    mix[-int(0.05 * SR):] *= np.linspace(1, 0, int(0.05 * SR))[:, None]
    import pyloudnorm as pyln
    meter = pyln.Meter(SR)
    for _ in range(6):
        lufs = meter.integrated_loudness(mix)
        mix = mix * 10 ** ((target_lufs - lufs) / 20)
        mix = _limit(mix, -1.5)
        if abs(meter.integrated_loudness(mix) - target_lufs) < 0.15:
            break
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), mix.astype(np.float32), SR, subtype="PCM_24")
    info = {"file": path.name, "name": name or path.stem, "preset": preset, "drop_style": drop_style,
            "bpm": bpm, "seed": seed, "root_midi": root, "scale": scale, "swing": round(swing, 3),
            "drive": round(drive, 3), "structure": structure, "sections": sections,
            "drop_time": round(t_drop, 4), "drop_beat": pre_bars * 4, "build_time": round(t_build, 4),
            "end_hit_time": round(T(pre_bars + drop_bars), 4), "duration": round(total, 3),
            "lufs": round(float(meter.integrated_loudness(mix)), 2),
            "peak_dbfs": round(float(20 * np.log10(np.abs(mix).max())), 2),
            "true_peak_dbtp": round(float(_true_peak_db(mix)), 2),
            "note": "Original synthesized track (engine4/music4.py). Ground-truth grid for QA only; the sync "
                    "pipeline analyses the audio itself."}
    path.with_suffix(".json").write_text(json.dumps(info, indent=1))
    return info

"""Our own music, made here: felt piano, strings, a low pulse, 100 beats a minute (0.6 s a beat, the moves of the film fall on the same eighths).
One theme (THEME) in D minor comes back in every chapter: plain, lonely, dark, driven, opened up in F major for game 6, and alone at the end.

sections(tl) says what plays when; render(tl, n) -> stereo array.  Everything is computed, no samples and no foreign melody."""
import functools

import numpy as np
from scipy import signal

SR = 48000
BEAT, BAR = .6, 2.4
rng = np.random.default_rng(1972)

# chords: (bass, tones from low to high)
C = dict(
    Dm=(38, (50, 57, 62, 65)), Bb=(34, (50, 58, 62, 65)), Gm=(31, (50, 55, 62, 70)), A=(33, (49, 57, 61, 64)), As=(33, (50, 57, 62, 64)),
    F=(29, (53, 57, 60, 65)), CE=(28, (52, 55, 60, 67)), Cc=(36, (52, 55, 60, 64)), Dm9=(38, (53, 57, 64, 69)), Eb=(39, (51, 58, 63, 67)), Gm6=(31, (50, 58, 64, 67)),
    FA=(33, (53, 60, 65, 69)), Bbt=(34, (53, 58, 62, 69)), D5=(38, (50, 57, 62, 69)), Csus=(36, (53, 55, 60, 67)), Fend=(29, (53, 60, 67, 69)))
PLAIN = "Dm Bb F Cc Dm Gm Bb As".split()
LONELY = "Dm Bbt F Cc Gm Gm6 Bb A".split()
DARK = "Dm Dm Eb Eb Gm Gm6 A A".split()
DRIVE = "Dm Bb Gm As Dm F Eb A".split()
OPEN = "F CE Dm Bbt FA Gm Bb Csus".split()
BREATH = "D5 D5 Bbt Bbt Gm Gm As As".split()
# the theme: eight bars, (beat inside the eight bars, midi, beats long); a fifth up, a step, and back by the long way
THEME = [(0, 69, 1.5), (1.5, 74, .5), (2, 76, 2), (4, 77, 1.5), (5.5, 76, .5), (6, 74, 2), (8, 72, 1.5), (9.5, 69, .5), (10, 77, 2), (12, 76, 3),
         (16, 74, 1.5), (17.5, 77, .5), (18, 81, 2), (20, 79, 1.5), (21.5, 77, .5), (22, 74, 2), (24, 77, 1), (25, 74, 1), (26, 70, 2), (28, 69, 3.5)]
OPENED = [(0, 72, 1.5), (1.5, 77, .5), (2, 79, 2), (4, 79, 1.5), (5.5, 77, .5), (6, 76, 2), (8, 77, 1.5), (9.5, 74, .5), (10, 81, 2), (12, 77, 3),
          (16, 81, 1.5), (17.5, 84, .5), (18, 81, 2), (20, 79, 1.5), (21.5, 77, .5), (22, 74, 2), (24, 77, 1), (25, 79, 1), (26, 82, 2), (28, 79, 3.5)]
hz = lambda m: 440 * 2 ** ((m - 69) / 12)


@functools.lru_cache(None)
def piano(m, vel, dur):
    """felt piano: soft hammer, few partials, two strings a hair apart, damper at the end"""
    f, n = hz(m), int((min(dur, 7) + .5) * SR)
    t, x = np.arange(n) / SR, np.zeros(n)
    bright = .55 + .9 * vel
    for k in range(1, 13):
        fk = f * k * np.sqrt(1 + .00035 * k * k)
        if fk > 9000:
            break
        a = np.exp(-(k - 1) * (.66 / bright) * (m / 62)) * (1 if k != 7 else .4)
        tau = 3.6 * 2 ** (-(m - 50) / 17) / (1 + .28 * (k - 1))
        for d in (-.22, .19):
            x += a * np.sin(2 * np.pi * (fk + d * k ** .5) * t + k * d * 9) * (.72 * np.exp(-t / tau) + .28 * np.exp(-t / (tau * 2.6)))
    r = np.random.default_rng(m)
    thump = signal.sosfilt(signal.butter(2, [90, 700], "bp", fs=SR, output="sos"), r.normal(0, 1, n)) * np.exp(-t / .018)
    x = x * (1 - np.exp(-t / .0035)) + .5 * thump
    e = np.clip((dur + .32 - t) / .32, 0, 1) ** 1.5
    return x * e * vel ** 1.25 * .16


@functools.lru_cache(None)
def strings(m, dur, bright=1.0, soft=.7):
    """five players a few cents apart, slow bow"""
    n = int((dur + 1.1) * SR)
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    r = np.random.default_rng(m * 7 + int(dur * 10))
    for v in range(5):
        cents, ph, vr = r.normal(0, 6), r.uniform(0, 6.28), r.uniform(4.6, 5.8)
        f = hz(m) * 2 ** (cents / 1200)
        phase = 2 * np.pi * f * t + 5.5e-4 * f * np.sin(2 * np.pi * vr * t + ph) * np.clip(t / 1.2, 0, 1) + ph
        x = sum(np.sin(k * phase) / k ** 1.12 * np.exp(-(f * k / (2700 * bright)) ** 1.3) for k in range(1, 16) if f * k < 9000)
        p = .5 + .42 * np.sin(v * 2.4 + m)
        out += x[:, None] * np.array([np.cos(p * np.pi / 2), np.sin(p * np.pi / 2)])
    e = np.clip(t / soft, 0, 1) ** 1.3 * np.clip((dur + 1.05 - t) / 1.0, 0, 1) ** 1.2
    return out * e[:, None] * .034


@functools.lru_cache(None)
def pluck(m, vel):
    """short bow, for the driven parts"""
    n = int(.42 * SR)
    t = np.arange(n) / SR
    x = sum(np.sin(2 * np.pi * hz(m) * k * c * t) / k * np.exp(-t * (6 + 3.2 * k)) for k in range(1, 9) for c in (.9985, 1.0017))
    return x * (1 - np.exp(-t / .006)) * vel * .085


@functools.lru_cache(None)
def bass(m, dur):
    n = int((dur + .25) * SR)
    t = np.arange(n) / SR
    x = np.sin(2 * np.pi * hz(m) * t) + .34 * np.sin(4 * np.pi * hz(m) * t) + .12 * np.sin(6 * np.pi * hz(m) * t)
    return x * np.clip(t / .05, 0, 1) * np.clip((dur + .22 - t) / .3, 0, 1) * .095


@functools.lru_cache(None)
def pulse(vel):
    """a heart behind a wall"""
    t = np.arange(int(.5 * SR)) / SR
    return np.sin(2 * np.pi * (47 * t + 2.1 * (1 - np.exp(-t / .03)))) * np.exp(-t / .13) * (1 - np.exp(-t / .002)) * vel * .36


@functools.lru_cache(None)
def tick(k):
    t = np.arange(int(.06 * SR)) / SR
    x = np.random.default_rng(k).normal(0, 1, len(t))
    return signal.sosfilt(signal.butter(2, [2600, 6500], "bp", fs=SR, output="sos"), x) * np.exp(-t / .008) * .11


@functools.lru_cache(None)
def boom(vel):
    t = np.arange(int(2.4 * SR)) / SR
    x = np.sin(2 * np.pi * (38 * t + 4.5 * (1 - np.exp(-t / .05)))) * np.exp(-t / .55)
    n = signal.sosfilt(signal.butter(2, 220, fs=SR, output="sos"), np.random.default_rng(3).normal(0, 1, len(t))) * np.exp(-t / .16)
    return (x * .62 + n * .8) * (1 - np.exp(-t / .003)) * vel


def sections(tl):
    """(from, to, chords, what plays how strongly); where a chapter turns, it turns on a move or a line"""
    ch = {c["id"]: c for c in tl["chapters"]}
    be = tl["beats"]
    at = lambda line, k=0: [b for b in be if b["name"] == (line, k)][0]["t0"]
    mv = lambda game, ply: next(m["t"] for b in be if b["board"] and b["board"]["game"] == game for m in b["board"]["moves"] if m["ply"] == ply)
    c = lambda i: ch[f"ch{i}"]["t0"]
    end = tl["duration"]
    cuts = [
        (0, PLAIN, dict(piano=.7, theme=.75, str=.75, bass=.9, pulse=.9, tick=.4)),
        (at("how did he beat them?"), LONELY, dict(piano=.6, theme=0, str=1.0, bass=.9, pulse=.9, tick=.6)),
        (at("his chair stayed empty.") - .3, BREATH, dict(piano=.35, str=.6, bass=.5)),
        (c(1), OPEN, dict(piano=.75, theme=.7, str=.45, bass=.5)),
        (at("then he was thirteen."), PLAIN, dict(piano=.8, theme=.55, str=.55, bass=.7, pulse=.5, tick=.4)),
        (mv("byrne-fischer-1956", 22), DARK, dict(piano=.5, str=.8, bass=.8, pulse=.7, tick=.6, ost=.35)),
        (at("his queen was in danger."), LONELY, dict(str=.9, bass=.7, pulse=.8, tick=.8)),
        (mv("byrne-fischer-1956", 34), BREATH, dict(str=.55)),
        (mv("byrne-fischer-1956", 35), DRIVE, dict(piano=.6, str=.8, bass=1, pulse=1, tick=.7, ost=.75)),
        (at("the king ran."), DRIVE, dict(piano=.7, theme=.5, str=1, bass=1, pulse=1, tick=.8, ost=1)),
        (mv("byrne-fischer-1956", 82), OPEN, dict(piano=.6, theme=.6, str=.7, bass=.7)),
        (c(2), LONELY, dict(piano=.6, theme=.9, str=.35, bass=.4)),
        (at("he was seventeen."), PLAIN, dict(piano=.7, theme=.4, str=.6, bass=.7, pulse=.5, tick=.3)),
        (mv("letelier-fischer-1960", 27), DRIVE, dict(piano=.5, str=.85, bass=1, pulse=1, tick=.8, ost=.9)),
        (mv("letelier-fischer-1960", 42), DARK, dict(piano=.4, str=1, bass=1, pulse=.9, tick=.4, ost=.5)),
        (mv("letelier-fischer-1960", 46), OPEN, dict(piano=.6, theme=.7, str=.7, bass=.7)),
        (c(3), DARK, dict(piano=.45, theme=0, str=.75, bass=.9, pulse=.8, tick=1.0)),
        (at("quick draws."), DARK, dict(piano=.5, str=.8, bass=.9, pulse=.8, tick=1.0, ost=.4)),
        (at("eleven games."), DRIVE, dict(piano=.6, str=.7, bass=.9, pulse=.9, tick=.7, ost=.6)),
        (at("in the next room"), DARK, dict(piano=.45, str=.85, bass=.8, pulse=.7, tick=1)),
        (at("they had not seen this."), DRIVE, dict(piano=.7, theme=.5, str=1, bass=1, pulse=1, tick=.7, ost=.9)),
        (c(4), DRIVE, dict(piano=.5, str=.6, bass=1, pulse=1, tick=1, ost=.8)),
        (at("a champion of the world."), DRIVE, dict(piano=.65, theme=.55, str=.9, bass=1, pulse=1, tick=1, ost=1)),
        (at("a strange trade."), DARK, dict(piano=.3, str=.8, bass=.8, pulse=.8, tick=1, ost=.35)),
        (mv("fischer-petrosian-1971-g7", 47), DRIVE, dict(piano=.7, theme=.75, str=1, bass=1, pulse=1, tick=1, ost=1)),
        (at("petrosian resigned."), PLAIN, dict(piano=.5, str=.8, bass=.7, pulse=.5)),
        (c(5), BREATH, dict(piano=.4, str=.75, bass=.7, pulse=.7)),
        (at("a small room at the back."), LONELY, dict(piano=.5, theme=.55, str=.5, bass=.5, tick=.5)),
        (at("it worked."), OPEN, dict(piano=.6, theme=.5, str=.7, bass=.7, pulse=.5)),
        (at("almost always, this pawn."), BREATH, dict(piano=.4, str=.65, bass=.5, pulse=.5)),
        (at("a defence spassky knew."), OPEN, dict(piano=.75, theme=0, str=.6, bass=.7, pulse=.6, tick=.4)),
        (mv("fischer-spassky-1972-g6", 21), OPEN, dict(piano=.95, theme=1, str=1, bass=1, pulse=.8, tick=.5, ost=.35)),
        (mv("fischer-spassky-1972-g6", 39), OPEN, dict(piano=1, theme=1, str=1.15, bass=1, pulse=1, tick=.7, ost=.6, cello=1)),
        (at("nothing could stop it."), OPEN, dict(piano=.9, theme=.9, str=1.1, bass=.9, cello=.7)),
        (at("the last game."), PLAIN, dict(piano=.7, theme=.5, str=.7, bass=.8, pulse=.7, tick=.4, ost=.3)),
        (at("spassky stayed away."), OPEN, dict(piano=.7, theme=.8, str=.9, bass=.8, cello=.5)),
        (c(6), LONELY, dict(piano=.55, theme=.6, str=.3, bass=.35)),
        (at("one year. two years. three."), BREATH, dict(str=.8, bass=.65, tick=1.1)),
        (at("he came back once."), PLAIN, dict(piano=.7, theme=.6, str=.6, bass=.6, pulse=.4)),
        (at("he never went home again."), LONELY, dict(piano=.5, str=.5, bass=.4)),
        (at("this was the same boy."), LONELY, dict(piano=.6, theme=.85, str=.4, bass=.4)),
        (at("how did he beat them?", 1), OPEN, dict(piano=.65, theme=.7, str=.65, bass=.6, cello=.4)),
        (at("why did he walk away?", 1), BREATH, dict(piano=.4, str=.75, bass=.6)),
        (at("he was sixty-four."), ["Bbt", "Gm", "Fend", "Fend"], dict(piano=.6, str=.7, bass=.6)),
    ]
    out = []
    for (a, p, l), nx in zip(cuts, cuts[1:] + [(end, None, None)]):
        out.append((round(a / BEAT * 2) * BEAT / 2, round(nx[0] / BEAT * 2) * BEAT / 2, p, l))
    assert all(a < b for a, b, _, _ in out), [(a, b) for a, b, _, _ in out if a >= b]
    return out


def render(tl, n):
    dry, wet = np.zeros((n + SR * 8, 2)), np.zeros((n + SR * 8, 2))

    def put(x, t, g=1.0, pan=0.0, send=.3):
        i = int(round(t * SR))
        if i < 0 or i >= n:
            return
        if x.ndim == 1:
            p = (pan + 1) * np.pi / 4
            x = x[:, None] * np.array([np.cos(p), np.sin(p)]) * 1.41
        k = min(len(x), len(dry) - i)
        dry[i:i + k] += g * x[:k]
        wet[i:i + k] += g * send * x[:k]

    secs = sections(tl)
    end = tl["duration"]
    side = lambda m: np.clip((m - 64) / 40, -.5, .5)
    for a, b, prog, L in secs:
        L = {k: L.get(k, 0) for k in ("piano", "theme", "str", "bass", "pulse", "tick", "ost", "cello")}
        tune = OPENED if prog is OPEN else THEME
        for q in range(int(np.ceil((b - a) / BAR - 1e-6))):
            t = a + q * BAR
            left = min(BAR, b - t)                      # a section can end inside a bar
            root, tones = C[prog[q % len(prog)]]
            if L["str"]:
                for m in tones:
                    put(strings(m, round(left, 2), 1.0 if L["str"] < .9 else 1.35), t, L["str"], send=.45)
            if L["cello"]:
                put(strings(tones[1], round(left, 2), 1.6, .35), t, L["cello"] * 1.5, send=.4)
            if L["bass"]:
                put(bass(root + (12 if root < 33 else 0), round(left, 2)), t, L["bass"], send=.05)
            for e in range(int(round(left / .3))):      # eighths
                u, j = t + e * .3, e % 8
                hum = rng.normal(0, .004)
                if L["piano"]:
                    pat = [root + 12, tones[1], tones[2], tones[3], tones[2], tones[3], tones[1], tones[2]]
                    if L["piano"] > .55 or j in (0, 2, 3, 6):
                        put(piano(pat[j], round((.62 if j == 0 else .40 + .05 * (j % 3)) * (.75 + .35 * L["piano"]), 2), 1.5 if j else 2.4), max(0, u + hum), L["piano"] * .8, side(pat[j]), .35)
                if L["ost"]:
                    m = [tones[0], tones[0], tones[1], tones[0], tones[2], tones[0], tones[1], tones[0]][j]
                    put(pluck(m, 1.0 if j in (0, 3, 6) else .62), u, L["ost"], -.35 if j % 2 else .3, .25)
                if L["pulse"] and j in ((0, 4) if L["pulse"] >= .9 else (0,)):
                    put(pulse(1.0 if j == 0 else .75), u, L["pulse"], send=.04)
                    if L["pulse"] < .9:
                        put(pulse(.55), u + .3, L["pulse"], send=.04)
                if L["tick"] and j % 2 == (1 if L["ost"] else 0):
                    put(tick(j), u, L["tick"], .25 if j % 4 else -.25, .3)
        if L["theme"]:
            for r in range(int((b - a) / (8 * BAR)) + 1):
                for q, m, d in tune:
                    u = a + r * 8 * BAR + q * BEAT
                    if u < b - .25:
                        put(piano(m, round(.50 + .22 * L["theme"], 2), round(min(d * BEAT + .5, 3), 2)), u + abs(rng.normal(0, .004)), L["theme"] * 1.15, .12, .5)
                        if L["theme"] >= .95:
                            put(piano(m - 12, .45, round(min(d * BEAT + .5, 3), 2)), u, L["theme"] * .6, -.1, .5)
    put(boom(.9), 0, .8, send=.2)                       # present from the first second
    put(piano(38, .95, 5.0), 0, 1.5, -.1, .5)
    put(piano(26, .9, 5.0), 0, 1.5, .1, .4)
    checks = 0
    for bt in tl["beats"]:
        for m in (bt["board"] or {}).get("moves", []):
            t, e = m["t"], m["emph"]
            sec = next((s for s in secs if s[0] <= t + .01 < s[1]), secs[-1])
            root, tones = C[sec[2][int((t + .01 - sec[0]) / BAR) % len(sec[2])]]
            if e in ("key", "sac", "mate"):
                g = dict(key=.45, sac=.85, mate=1.1)[e]
                put(boom(.9), t, g * .8, send=.25)
                for x in (root, root + 12, tones[1], tones[3]):
                    put(piano(x, .85, 4.0), t, g, side(x), .5)
            elif e == "check":
                x = tones[checks % 4] + 12
                checks += 1
                put(boom(.6), t, .45, send=.2)
                put(piano(x, .85, 2.0), t, .9, .15, .5)
                put(piano(x - 12, .8, 2.0), t, .8, -.15, .5)
    # last chord, let ring
    for x in (29, 41, 53, 60, 67, 72):
        put(piano(x, .55, 5.0), secs[-1][0] + 2 * BAR, .8, side(x), .6)
    # the room
    k = int(3.2 * SR)
    tt = np.arange(k) / SR
    r = np.random.default_rng(8)
    ir = np.stack([signal.sosfilt(signal.butter(2, [180, 5200], "bp", fs=SR, output="sos"), r.normal(0, 1, k)) * np.exp(-tt / .62) * np.clip(tt / .012, 0, 1) for _ in "lr"], 1)
    ir /= np.sqrt((ir ** 2).sum(0))
    rev = np.stack([signal.fftconvolve(wet[:, c], ir[:, c])[:len(wet)] for c in (0, 1)], 1)
    x = (dry + .75 * rev)[:n]
    x = signal.sosfilt(signal.butter(2, 36, "hp", fs=SR, output="sos"), x, axis=0)
    return x + .55 * signal.sosfilt(signal.butter(1, 1400, "hp", fs=SR, output="sos"), x, axis=0)       # a little air, for small speakers

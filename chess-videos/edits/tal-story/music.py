"""The score of this film, made here: felt piano, strings and a slow heartbeat, in three-four time (0.6 s a beat, so the moves of the film still fall on its eighths).
The instruments are those of edits/fischer-story/music.py; the music is new: a lament in E minor whose theme (THEME) only sighs downwards,
and which twice finds its way to G major (HOPE): when he gives something away and it works, and at the very end.

sections(tl) says what plays when; render(tl, n) -> stereo array.  Everything is computed, no samples and no foreign melody."""
import functools

import numpy as np
from scipy import signal

SR = 48000
BEAT, BAR = .6, 1.8
rng = np.random.default_rng(1936)

# chords: (bass, tones from low to high); every chord stands for two bars
C = dict(
    Em=(40, (52, 59, 64, 67)), DFs=(42, (50, 57, 62, 69)), G=(43, (50, 59, 62, 67)), C=(36, (52, 55, 60, 67)), Am=(33, (52, 57, 60, 64)), EmG=(43, (52, 55, 59, 64)), Fsd=(42, (52, 57, 60, 64)),
    Bs=(35, (52, 54, 59, 64)), B7=(35, (51, 57, 59, 66)), Cm7=(36, (52, 59, 64, 67)), Am6=(33, (54, 57, 60, 64)), E5=(40, (52, 59, 64, 71)), D=(38, (50, 57, 62, 66)), GB=(35, (55, 59, 62, 67)), Gadd=(31, (50, 57, 59, 67)))
LAMENT = "Em DFs G C Am EmG Fsd B7".split()
LOW = "Em Em Cm7 Cm7 Am Am6 Bs B7".split()
STILL = "E5 E5 Cm7 Cm7 Am Am Bs Bs".split()
HOPE = "G DFs Em C GB Am D Gadd".split()
# (beat inside the sixteen bars, midi, beats long): a sigh over every chord, one leap, and a long way back down
THEME = [(0, 71, 2), (2, 72, 1), (3, 71, 3), (6, 69, 2), (8, 67, 1), (9, 66, 3), (12, 67, 2), (14, 71, 1), (15, 74, 3), (18, 72, 2), (20, 71, 1), (21, 67, 3),
         (24, 69, 2), (26, 72, 1), (27, 76, 3), (30, 74, 1.5), (31.5, 72, .5), (32, 71, 1), (33, 67, 3), (36, 69, 2), (38, 66, 1), (39, 64, 3), (42, 66, 3), (45, 63, 3)]
BRIGHT = [(0, 74, 2), (2, 71, 1), (3, 67, 3), (6, 69, 2), (8, 66, 1), (9, 62, 3), (12, 71, 2), (14, 74, 1), (15, 79, 3), (18, 76, 2), (20, 74, 1), (21, 72, 3),
          (24, 74, 2), (26, 71, 1), (27, 67, 3), (30, 72, 2), (32, 71, 1), (33, 69, 3), (36, 69, 1.5), (37.5, 71, .5), (38, 72, 1), (39, 66, 3), (42, 67, 5.5)]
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
def boom(vel):
    t = np.arange(int(2.4 * SR)) / SR
    x = np.sin(2 * np.pi * (38 * t + 4.5 * (1 - np.exp(-t / .05)))) * np.exp(-t / .55)
    n = signal.sosfilt(signal.butter(2, 220, fs=SR, output="sos"), np.random.default_rng(3).normal(0, 1, len(t))) * np.exp(-t / .16)
    return (x * .62 + n * .8) * (1 - np.exp(-t / .003)) * vel


def sections(tl):
    """(from, to, chords, what plays how strongly); where the story turns, the music turns on a move or a line"""
    ch = {c["id"]: c for c in tl["chapters"]}
    be = tl["beats"]
    at = lambda line, k=0: [b for b in be if b["name"] == (line, k)][0]["t0"]
    mv = lambda game, ply, k=0: [m["t"] for b in be if b["board"] and b["board"]["game"] == game and not b["board"]["not_played"] for m in b["board"]["moves"] if m["ply"] == ply][k]
    c = lambda i: ch[f"ch{i}"]["t0"]
    end = tl["duration"]
    P = lambda piano=.6, theme=0., str=.5, bass=.5, heart=0., cello=0.: dict(piano=piano, theme=theme, str=str, bass=bass, heart=heart, cello=cello)
    cuts = [
        (0, LAMENT, P(.65, .85, .55, .6, .6)),
        (mv("tal-kasparov-1992", 29), LOW, P(.5, 0, .85, .8, .9, .5)),
        (at("who was he?"), STILL, P(.35, 0, .75, .6, .7)),
        (c(1), HOPE, P(.7, .75, .35, .45)),
        (at("1959: vasily smyslov,"), LAMENT, P(.7, .5, .5, .6, .5)),
        (at("a pawn attacked his bishop."), LOW, P(.5, 0, .75, .7, .8)),
        (mv("tal-smyslov-1959", 28), LOW, P(.65, 0, .9, .9, 1, .5)),
        (mv("tal-smyslov-1959", 37), STILL, P(.4, 0, .8, .6, .8)),
        (at("black took her one move later."), HOPE, P(.75, .8, .7, .7, .5, .5)),
        (at("somebody asked him:"), LAMENT, P(.55, .7, .4, .4)),
        (c(2), LOW, P(.55, 0, .65, .7, .6)),
        (mv("botvinnik-tal-1960-g6", 42), LOW, P(.6, 0, .9, .9, 1, .5)),
        (at("the sacrifice was wrong."), STILL, P(.4, 0, .7, .6, .8)),
        (mv("botvinnik-tal-1960-g6", 49), LAMENT, P(.7, .6, .85, .8, .9, .6)),
        (at("it was quiet in there."), STILL, P(.35, 0, .6, .5, .6)),
        (at("the champion resigned."), HOPE, P(.75, .9, .75, .7, 0, .6)),
        (c(3), LAMENT, P(.6, .8, .4, .5, .5)),
        (at("he lost the title."), LAMENT, P(.6, .7, .7, .6, 0, .5)),
        (at("1962: he fell ill again,"), STILL, P(.4, 0, .65, .5, .6)),
        (at("another player came to visit."), HOPE, P(.6, .8, .4, .4)),
        (c(4), HOPE, P(.75, .6, .35, .5)),
        (at("there was too much to count."), LOW, P(.55, 0, .6, .6, .6)),
        (at("how do you pull a hippo"), HOPE, P(.7, .7, .3, .4)),
        (mv("tal-vasiukov-1964", 37), LOW, P(.6, 0, .8, .8, .8, .4)),
        (at("he won the game."), HOPE, P(.75, .8, .6, .6, 0, .4)),
        (c(5), LAMENT, P(.55, .75, .4, .5, .6)),
        (at("he lived."), HOPE, P(.7, .6, .45, .5)),
        (at("and he was attacking again."), LOW, P(.6, 0, .75, .8, .9, .3)),
        (mv("tal-suetin-1969", 39), LOW, P(.5, 0, .95, .9, 1, .6)),
        (at("somebody in the crowd said:"), HOPE, P(.7, .85, .6, .6)),
        (c(6), HOPE, P(.7, .7, .5, .6, .4)),
        (mv("polugaevsky-tal-1979", 40), LAMENT, P(.7, .6, .8, .8, .8, .4)),
        (at("card:1988"), LOW, P(.6, 0, .65, .7, .8)),
        (at("the winner was fifty-one years old."), HOPE, P(.75, .85, .7, .7, 0, .5)),
        (c(7), LAMENT, P(.5, .8, .35, .4)),
        (at("card:moscow"), STILL, P(.3, 0, .6, .5, .7)),
        (at("some say a doctor let him go."), LAMENT, P(.65, .6, .55, .6, .8)),
        (at("then he gave him a knight."), LOW, P(.6, 0, .8, .8, 1, .4)),
        (mv("tal-kasparov-1992", 29, 1), LOW, P(.5, 0, .95, .9, 1, .6)),
        (at("he looked, and his time ran out."), STILL, P(.3, 0, .8, .6, 1)),
        (at("the only game kasparov lost there."), HOPE, P(.65, .7, .6, .6, 0, .4)),
        (at("one month later,"), STILL, P(.35, 0, .4, .35)),
        (at("why did he leave the hospital?"), LAMENT, P(.55, .8, .45, .45)),
        (at("at the board, he was mikhail tal."), HOPE, P(.65, .85, .65, .6, 0, .5)),
        (at("this one was his."), ["D", "Gadd", "Gadd"], P(.6, 0, .7, .6, 0, .4)),
    ]
    q = lambda t: round(t / .3) * .3
    out = [(q(a), q(z[0]), p, l) for (a, p, l), z in zip(cuts, cuts[1:] + [(end, None, None)])]
    assert all(a < b for a, b, _, _ in out), [(a, b) for a, b, _, _ in out if a >= b]
    return out


def render(tl, n):
    dry, wet = np.zeros((n + SR * 8, 2)), np.zeros((n + SR * 8, 2))

    def put(x, t, g=1.0, pan=0.0, send=.35):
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
    side = lambda m: np.clip((m - 64) / 40, -.5, .5)
    for a, b, prog, L in secs:
        tune = BRIGHT if prog is HOPE else THEME
        for q in range(int(np.ceil((b - a) / BAR - 1e-6))):
            t = a + q * BAR
            left = min(BAR, b - t)                      # a section can end inside a bar
            root, tones = C[prog[q // 2 % len(prog)]]
            if q % 2 == 0:                              # strings and bass hold a chord over its two bars
                hold = round(min(2 * BAR, b - t), 2)
                for m in tones:
                    put(strings(m, hold, .85 if L["str"] < .8 else 1.2, .9), t, L["str"], send=.5)
                if L["cello"]:
                    put(strings(tones[1] - 12, hold, 1.5, .6), t, L["cello"] * 1.6, -.2, .45)
                put(bass(root, hold), t, L["bass"], send=.05)
            pat = [(0, root + 12, 1.7), (1, tones[1], 1.1), (2, tones[2], 1.1), (3, tones[3], 1.4), (4, tones[2], 1.1), (5, tones[1], .9)] if q % 2 == 0 else [(0, tones[0], 1.4), (2, tones[2], 1.2), (3, tones[3], 1.3), (4, tones[1], 1.1)]
            for e, m, d in pat:                         # a rocking left hand
                if e * .3 < left - .05 and (L["piano"] > .45 or e in (0, 2)):
                    put(piano(m, round((.56 if e == 0 else .36 + .03 * (e % 3)) * (.75 + .35 * L["piano"]), 2), d), max(0, t + e * .3 + rng.normal(0, .005)), L["piano"] * .8, side(m), .4)
            if L["heart"]:
                for u, v in ((0, .9), (.3, .5)):        # lub - dub, once a bar
                    if u < left - .05:
                        put(pulse(v), t + u, L["heart"], send=.05)
        if L["theme"]:
            for r in range(int((b - a) / (16 * BAR)) + 1):
                for q, m, d in tune:
                    u = a + r * 16 * BAR + q * BEAT
                    if u < b - .25:
                        put(piano(m, round(.46 + .22 * L["theme"], 2), round(min(d * BEAT + .7, 3.4), 2)), u + abs(rng.normal(0, .006)), L["theme"] * 1.2, .12, .6)
    put(boom(.8), 0, .7, send=.25)                      # present from the first second
    for m, g in ((28, 1.2), (40, 1.2), (52, .7), (59, .7)):
        put(piano(m, .85, 5.0), 0, g, side(m), .5)
    checks = 0
    for bt in tl["beats"]:
        for m in (bt["board"] or {}).get("moves", []):
            t, e = m["t"], m["emph"]
            sec = next((s for s in secs if s[0] <= t + .01 < s[1]), secs[-1])
            root, tones = C[sec[2][int((t + .01 - sec[0]) / BAR) // 2 % len(sec[2])]]
            if e in ("key", "sac", "mate"):
                g = dict(key=.4, sac=.8, mate=1.0)[e]
                put(boom(.9), t, g * .75, send=.3)
                for x in (root, root + 12, tones[1], tones[3]):
                    put(piano(x, .8, 4.0), t, g, side(x), .55)
            elif e == "check":
                x = tones[checks % 4] + 12
                checks += 1
                put(piano(x, .8, 2.0), t, .8, .15, .5)
    for k, x in enumerate((31, 43, 50, 59, 67, 71, 74)):  # the last chord, rolled, and left to ring
        put(piano(x, .5, 5.0), secs[-1][0] + 2 * BAR * (1 if tl["duration"] - secs[-1][0] > 5.5 else .5) + .045 * k, .85, side(x), .65)
    # the room
    k = int(3.6 * SR)
    tt = np.arange(k) / SR
    r = np.random.default_rng(8)
    ir = np.stack([signal.sosfilt(signal.butter(2, [160, 4600], "bp", fs=SR, output="sos"), r.normal(0, 1, k)) * np.exp(-tt / .78) * np.clip(tt / .014, 0, 1) for _ in "lr"], 1)
    ir /= np.sqrt((ir ** 2).sum(0))
    rev = np.stack([signal.fftconvolve(wet[:, c], ir[:, c])[:len(wet)] for c in (0, 1)], 1)
    x = (dry + .85 * rev)[:n]
    x = signal.sosfilt(signal.butter(2, 34, "hp", fs=SR, output="sos"), x, axis=0)
    return x + .45 * signal.sosfilt(signal.butter(1, 1400, "hp", fs=SR, output="sos"), x, axis=0)       # a little air, for small speakers

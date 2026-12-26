"""Voice track, music, piece sounds, mix, subtitles and, last of all, timeline.json.

sound.py            everything (about 6 minutes the first time, the voice is cached)
sound.py --lines    only the words on screen have changed: new timeline.json and story.json, the sound stays as it is (checked: no beat, move or mark may differ)
sound.py --voice clone            the film with the narrator in the owner's voice (clone.py): everything goes to build/edits/fischer-story/clone/, nothing of the silent film is touched
sound.py --voice clone --part 30  only its opening, to the end of the story beat after second 30; later sentences may be missing, their length is estimated
sound.py --keep-music   takes the music.wav of the last run (only when no time in the story has changed)"""
import argparse
import json
import os
import re
import sys

import numpy as np
import soundfile as sf
from scipy import signal

import story as S
import voice as V
from screen import SILENT

sys.path.insert(0, str(S.ROOT))
import timing                                           # noqa: E402
from engine2 import audio as A                          # noqa: E402

NARRATOR = False                                        # the film runs without the narrator (the owner's choice after the preview); True brings him back
MUSIC, PIECES = -24.0, -6.0                             # without him: loudness of the music alone (LUFS), and the piece sounds against it (LU)
PEAK = -6.5                                             # dB, true peak of the film without him
SR = 48000
BUILD = V.BUILD
SRT = S.ROOT / "edits/private/fischer-story.srt"
LUFS, CEIL = -14.0, -1.3
DUCK = 9.0                                              # dB the music steps back while he speaks
UNDER = 13.0                                            # LU between the voice and the music under it, on average
OWN = dict(lufs=-16.0, ceil=-2.8, duck=4.0, under=15.0, pieces=-9.0)     # the mix with the owner's voice: the music stays low between the sentences too
OUT = BUILD                                             # where the files go
db = lambda x: 10 ** (x / 20)
db_of = lambda x: 20 * np.log10(x)


def loud(x):
    import pyloudnorm as pyln
    return pyln.Meter(SR).integrated_loudness(x if x.ndim == 2 else np.stack([x, x], 1))


def smooth(x, hz):
    return signal.sosfiltfilt(signal.butter(1, hz, "lp", fs=100, output="sos"), x)


def voice_track(clips, n):
    v, on = np.zeros(n), np.zeros(n // 480 + 2)
    for c in clips:
        x = V.say(c["text"])
        i = int(round(c["t"] * SR))
        assert i + len(x) <= n, c
        v[i:i + len(x)] += x
        on[max(0, i // 480 - 14):(i + len(x)) // 480 + 12] = 1          # the music is down just before the word and stays a moment
    v = V.polish(v)
    return v * db(-17 - loud(v)), on


def whoosh(r, d=.62, peak=.55):
    """air of a dive, from edits/fischer-byrne-1963"""
    n = int(d * SR)
    u = np.arange(n) / n
    e = np.where(u < peak, (u / peak) ** 2.6, ((1 - u) / (1 - peak)) ** 1.8)
    x = r.normal(0, 1, n)
    return (A._bp(x, 140, 900) * .8 + A._bp(x, 900, 3800) * .28 * e) * e * .5


def pieces(tl, n):
    """wood on wood: every move, heavier for captures and checks, heaviest for the emphasised ones"""
    import chess
    r = np.random.default_rng(5)
    x = np.zeros((n + 3 * SR, 2))

    def put(s, t, g, pan=0.0):
        i = max(0, int(t * SR))
        p = (pan + 1) * np.pi / 4
        x[i:i + len(s)] += g * s[:len(x) - i, None] * np.array([np.cos(p), np.sin(p)]) * 1.41

    for b in tl["beats"]:
        q = b["board"]
        if q:
            bd = chess.Board()
            for m in timing.moves_of(q["game"])[:q["start_ply"]]:
                bd.push(m)
            for m in q["moves"]:
                mv = bd.parse_san(m["san"]) if m.get("san") else timing.moves_of(q["game"])[m["ply"] - 1]
                cap, f = bd.is_capture(mv), chess.square_file(mv.to_square)
                bd.push(mv)
                pan = ((7 - f if q["flip"] else f) - 3.5) / 9 + .15
                e, t = m["emph"], m["t"]
                heavy = e in ("sac", "mate", "key") or cap or bd.is_check()
                put(A.s_tock(r, heavy), t, 1.0 if heavy else .82, pan)
                if cap:
                    put(A.s_tock(r), t + .035, .4, pan)
                if heavy:
                    put(A.s_impact(r, 1.0), t, dict(mate=1.0, sac=.85, key=.6).get(e, .38), pan * .5)
            for k in q["marks"]:
                if not (b["name"] and b["name"][0] in SILENT):
                    put(A.s_tock(r), k["t0"] + .05, .22, .3)
                elif k["t0"] > b["t0"] + .01:
                    put(A.s_tock(r), k["t0"], .5, 0)
    for a, b in zip(tl["beats"], tl["beats"][1:]):
        if "shot" in (a["picture"], b["picture"]) and a["picture"] != b["picture"]:
            put(whoosh(r), b["t0"] - .34, .8)
        elif b["picture"] == "card" and a["picture"] != "card":
            put(A.s_impact(r, 1.0), b["t0"], .5)
    return x[:n]


def even(m, on):
    """quiet and full parts of the music come closer together (slowly, so that nobody hears it move)"""
    p = np.array([(m[i:i + 480] ** 2).mean() for i in range(0, len(m), 480)])
    e = 10 * np.log10(np.maximum(smooth(p, .12), 1e-9))
    mid = np.percentile(e, 60)
    return np.clip((mid - e) * .5, -5, 7)


def gain(track, g_db):
    n = len(track)
    return track * db(np.interp(np.arange(n) / 480, np.arange(len(g_db)) + .5, g_db))[:, None]


def limit(x, ceil):
    """look-ahead limiter on 4x peaks"""
    pk = np.zeros(len(x))
    for c in (0, 1):
        u = np.abs(signal.resample_poly(x[:, c], 4, 1))[:4 * len(x)].reshape(-1, 4).max(1)
        pk = np.maximum(pk, u)
    want = np.minimum(1, db(ceil) / np.maximum(pk, 1e-9))
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    w = int(.004 * SR)
    g = uniform_filter1d(minimum_filter1d(want, 2 * w + 1), w)
    slow = signal.lfilter([1 - np.exp(-1 / (.08 * SR))], [1, -np.exp(-1 / (.08 * SR))], 1 - g)
    return x * np.minimum(g, 1 - slow)[:, None]


SPOKEN = {"nineteen seventy-two": "1972", "nineteen forty-eight": "1948", "nineteen sixty-two": "1962", "nineteen seventy-five": "1975", "nineteen seventy": "1970",
          "nineteen ninety-two": "1992", "two thousand and eight": "2008", "Six and a half, to two and a half": "6½ to 2½"}


def stamp(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def subtitles(clips):
    cues = []
    for c in clips:
        s = c["text"]
        for a, b in SPOKEN.items():
            s = s.replace(a, b)
        parts = [s]
        if len(s) > 84:
            k = min((abs(m.start() - len(s) / 2), m.start()) for m in re.finditer(" ", s))[1]
            cm = [m.end() for m in re.finditer(", ", s) if .3 < m.end() / len(s) < .7]
            k = min(cm, key=lambda q: abs(q - len(s) / 2)) if cm else k
            parts = [s[:k].strip(), s[k:].strip()]
        t = c["t"]
        for p in parts:
            d = c["d"] * len(p) / sum(map(len, parts))
            if len(p) > 42:
                k = min((abs(m.start() - len(p) / 2), m.start()) for m in re.finditer(" ", p))[1]
                p = p[:k] + "\n" + p[k + 1:]
            cues.append([t, t + d, p])
            t += d
    for a, b in zip(cues, cues[1:] + [[1e9] * 3]):
        a[1] = min(max(a[1] + .25, a[0] + .9), b[0] - .02)
    SRT.write_text("\n".join(f"{i}\n{stamp(a)} --> {stamp(b)}\n{p}\n" for i, (a, b, p) in enumerate(cues, 1)), encoding="utf-8")


def write(v, mus, f, mix, clips):
    for name, x in (("voice", np.stack([v, v], 1)), ("music", mus), ("sfx", f), ("mix", mix)):
        sf.write(str(OUT / f"{name}.wav"), x.astype(np.float32), SR, subtype="PCM_24" if np.abs(x).max() < 1 else "FLOAT")
    subtitles(clips)
    S.dump()
    json.dump(clips, open(OUT / "clips.json", "w"), indent=0)


def finish(tl):
    for b in tl["beats"]:
        b.pop("name", None)
    tmp = OUT / "timeline.tmp.json"
    tmp.write_text(json.dumps(tl, indent=1, ensure_ascii=False))
    import check_story
    if check_story.check(tmp):
        sys.exit("timeline.json not written")
    os.replace(tmp, OUT / "timeline.json")
    print("timeline.json written")


def own(part):
    """the film, or its opening, with the narrator in the owner's voice"""
    global OUT, SRT
    V.use_clone()
    OUT = BUILD / ("clone_part" if part else "clone")
    OUT.mkdir(exist_ok=True)
    SRT = OUT / "clone.srt"
    done = {q: len(V.say(q)) / SR for q in timing.PACE if V.path(q).exists()}
    slow = sum(done.values()) / sum(timing.PACE[q] for q in done)
    missing = [q for q in timing.PACE if q not in done]
    assert part or not missing, f"{len(missing)} sentences are missing: run clone.py"
    beats, clips, chapters = timing.build(lambda q: done[q] if q in done else timing.PACE[q] * slow, pace=True)
    D = beats[-1]["t1"]
    n = int(round(D * SR))
    E = min(b["t1"] for b in beats if b["t1"] >= part and next((c["name"] for c in beats if c["t0"] == b["t1"]), True)) if part else D
    tl = dict(fps=30, size=[1920, 1080], duration=D, audio=dict(mix=str((OUT / "mix.wav").relative_to(S.ROOT)), narrator=True, voice="clone", **(dict(part=E) if part else {})), chapters=chapters, beats=beats)
    import music
    m = music.render(tl, n).astype(np.float32)
    fx = pieces(tl, n)
    n = int(round(E * SR))
    m, fx, clips = m[:n], fx[:n], [c for c in clips if c["t"] < E - .01]
    assert all(c["text"] in done for c in clips), "a sentence of the opening is missing: run clone.py --first"
    assert clips[-1]["t"] + clips[-1]["d"] <= E
    v, on = voice_track(clips, n)
    out = .7 if part else 1.1
    fade = np.interp(np.arange(n) / SR, [0, .01, E - out, E - .02], [0, 1, 1, 0])[:, None]
    talk = smooth(on[:n // 480 + 1], 1.6).clip(0, 1)
    said = np.repeat(on, 480)[:n] > .5
    vv = loud(v[said])
    mus = gain(gain(m, even(m, on)), -OWN["duck"] * talk)
    mus = mus * db(vv - OWN["under"] - loud(mus[said])) * fade
    f = gain(fx * db(vv + OWN["pieces"] - loud(fx[~said] if (~said).sum() > 3 * SR else fx)), -3.5 * talk) * fade
    voice = np.stack([v, v], 1)
    f = limit(f, db_of(np.abs(v).max()) - 5)             # the heaviest blows must not push the voice down
    g = 1.0
    for _ in range(4):                                  # one gain for all three; the limiter only takes the tips
        mix = limit((voice + mus + f) * g, OWN["ceil"])
        g *= db(OWN["lufs"] - loud(mix))
    mix = limit((voice + mus + f) * g, OWN["ceil"])
    voice, mus, f = voice * g, mus * g, f * g
    write(voice[:, 0], mus, f, mix, clips)
    r = lambda x: round(float(x), 1)
    pk = lambda x: r(A._true_peak_db(x))
    win = [loud(voice[a:a + SR // 2][:, 0]) - loud(mus[a:a + SR // 2]) for a in range(0, n - SR // 2, SR // 4) if said[a:a + SR // 2].all()]
    print(dict(film=D, part=E, slower_than_kokoro=round(slow, 3), sentences=len(clips), missing=len(missing)))
    print(dict(mix=r(loud(mix)), mix_peak=pk(mix), before_limiter=pk(voice + mus + f), voice=r(loud(voice[said])), voice_peak=pk(voice), music_under_voice=r(loud(mus[said])),
               music_between=r(loud(mus[~said])) if (~said).sum() > SR else None, music_all=r(loud(mus)), pieces=r(loud(f)), pieces_peak=pk(f), first_second_music=r(loud(mus[:SR])),
               voice_minus_music_half_seconds=[r(q) for q in np.percentile([w for w in win if np.isfinite(w)], [0, 5, 50])]))
    finish(tl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", action="store_true")
    ap.add_argument("--keep-music", action="store_true")
    ap.add_argument("--voice", choices=["clone"])
    ap.add_argument("--part", type=float, default=0)
    a = ap.parse_args()
    if a.voice:
        return own(a.part)
    beats, clips, chapters = timing.build()
    D = beats[-1]["t1"]
    n = int(round(D * SR))
    tl = dict(fps=30, size=[1920, 1080], duration=D, audio=dict(mix="build/edits/fischer-story/mix.wav", narrator=NARRATOR), chapters=chapters, beats=beats)
    if "--lines" in sys.argv:
        old, was = json.load(open(BUILD / "timeline.json")), json.load(open(BUILD / "clips.json"))
        what = lambda q: ([(b["board"]["game"], m) for b in q["beats"] if b["board"] for m in b["board"]["moves"]], [m for b in q["beats"] if b["board"] for m in b["board"]["marks"]], q["chapters"], q["duration"], q["audio"])
        assert what(json.loads(json.dumps(tl))) == what(old) and [(c["t"], c["d"], c["text"]) for c in clips] == [(c["t"], c["d"], c["text"]) for c in was], "more than words has changed: run sound.py"
        json.dump(clips, open(BUILD / "clips.json", "w"), indent=0)
        S.dump()
        return finish(tl)
    v, on = voice_track(clips, n)
    if "--keep-music" in sys.argv:
        m = np.load(BUILD / "music_dry.npy")
        assert len(m) == n
    else:
        import music
        m = music.render(tl, n).astype(np.float32)
        np.save(BUILD / "music_dry.npy", m)
    fade = np.interp(np.arange(n) / SR, [0, .01, D - 1.1, D - .02], [0, 1, 1, 0])[:, None]
    fx = pieces(tl, n)
    if not NARRATOR:                                    # one constant gain for the music, one for the pieces, no levelling of the whole
        mus = m * fade
        mus = mus * db(MUSIC - loud(mus))
        p = np.array([(mus[i:i + 480] ** 2).mean() for i in range(0, n, 480)])
        near = 10 * np.log10(np.maximum(smooth(p, .3), 1e-9))
        f = gain(fx * db(MUSIC + PIECES - loud(fx)), np.clip(near - np.median(near) + 2, 0, 10))      # where the music is full the wood is louder too, so that every move is heard
        f = limit(f, PEAK - 2.5)          # only the heaviest blows touch this; the music is not pressed down by them
        mix = limit(mus + f, PEAK)
        write(v, mus, f, mix, clips)
        st = np.array([loud(mus[a:a + 3 * SR]) for a in range(0, n - 3 * SR, SR)])
        k = np.argsort(st)
        pk = lambda x: round(float(A._true_peak_db(x)), 2)
        print(dict(duration=D, narrator=False, mix_lufs=round(float(loud(mix)), 2), mix_peak=pk(mix), before_limiter=pk(mus + f), music_lufs=round(float(loud(mus)), 2), music_peak=pk(mus),
                   pieces_lufs=round(float(loud(f)), 2), pieces_peak=pk(f)))
        print("music, 3 s windows: 5/50/95 %", np.percentile(st, [5, 50, 95]).round(1), "quietest at", [(int(i), round(float(st[i]), 1)) for i in k[:8]], "first second", round(float(loud(mus[:SR])), 1))
        return finish(tl)
    talk = smooth(on[:n // 480 + 1], 1.6).clip(0, 1)
    m = gain(m, even(m, on))
    g = -DUCK * talk
    ducked = gain(m, g)
    said = np.repeat(on, 480)[:n] > .5
    vv, mm = loud(v[said]), loud(ducked[said])
    k = vv - UNDER - mm
    mus = ducked * db(k) * fade
    f = db(vv - 7.5 - loud(fx[~said])) * fx
    f = gain(f, -3.5 * talk)
    mix = np.stack([v, v], 1) + mus + f
    for _ in range(3):
        mix2 = limit(mix * db(LUFS - loud(mix)), CEIL)
        mix = mix2
    write(v, mus, f, mix, clips)
    st = lambda x, a, b: round(float(loud(x[int(a * SR):int(b * SR)])), 1)
    print(dict(duration=D, lufs=round(loud(mix), 2), true_peak=round(float(A._true_peak_db(mix)), 2), voice_over_music=round(vv - loud(mus[said]), 1),
               music_alone=round(loud(mus[~said]), 1), voice=round(vv, 1), sfx=round(loud(f), 1), first_2s=st(mix, 0, 2), words=S.words()))
    print("loudness every 20 s:", [st(mix, a, min(D, a + 20)) for a in range(0, int(D) - 5, 20)])
    finish(tl)


if __name__ == "__main__":
    main()

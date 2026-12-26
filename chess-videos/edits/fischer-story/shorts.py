"""Four Shorts cut out of the narrated film: timeline and mix of each.  The picture is drawn again for 9:16 (vertical.py), no voice and no music is made here.

shorts.py [name ..]           build/edits/fischer-story/shorts/<name>/timeline.json, mix.wav
shorts.py --render [name ..]  .. and the pictures: edits/private/fischer-shorts/<name>.mp4 and <name>.jpg (contact sheet)
shorts.py --sound [name ..]   a new mix into the finished files, the picture stays as it is
shorts.py --check [name ..]   the plan (words in the safe area, landings in view, reading time) and the finished files (length, loudness, what Whisper hears)

parts: stretches of the film in seconds (build/edits/fischer-story/clone/), one after the other.  end: last line, accent, the stretch of the film heard under it,
and the second after which the narrator is silent.  The music is one unbroken stretch of the film that ends with the last picture, so a skipped part is not heard in it.
"""
import argparse
import copy
import json
import subprocess
import sys

import numpy as np
import soundfile as sf

import layout as L
import sound as SN

SRC, OUT, PRIV = L.BUILD / "clone", L.BUILD / "shorts", L.PRIVATE / "fischer-shorts"
SR, FPS = 48000, 30
LUFS, CEIL, MUSIC = -14.0, -3.0, 2.0                    # MUSIC: dB above its level in the film (phones)
F = lambda t: round(t * FPS) / FPS                      # on a frame

SHORTS = dict(
    queen=dict(hook="he was thirteen. he left his queen hanging.", accent=["queen"], parts=[(58.80, 67.80), (82.60, 122.40)],
               end=("they called it the game of the century.", ["century"], 122.40, 125.30, 124.75)),
    **{"not-seen": dict(hook="two grandmasters said bobby fischer was losing.", accent=["losing"], parts=[(230.80, 269.10)],
                        end=("eleven games. eleven wins.", ["wins"], 269.10, 272.40, 272.0))},
    clapped=dict(hook="why did the world champion clap for bobby fischer?", accent=["clap"], parts=[(385.3667, 406.6333), (416.40, 421.80), (427.20, 452.2667)],
                 end=("and spassky clapped too.", ["spassky"], 452.2667, 454.50, 453.9)),
    gone=dict(hook="bobby fischer was world champion. then he was gone.", accent=["gone"], parts=[(478.40, 511.0333), (529.20, 534.6667)], lead=[1],
              end=("i hate chess.", ["hate"], 534.6667, 537.0667, 534.6667)))


def rooms():
    """black or white room of every beat, as in the film"""
    import tl as TL
    keep, L.W0, L.H0 = (L.W0, L.H0), 1920, 1080
    T = TL.Timeline(SRC / "timeline.json")
    L.W0, L.H0 = keep
    return {b["id"]: r.dark for r in T.runs for b in r.beats}


def timeline(name, q):
    src, dark = json.load(open(SRC / "timeline.json")), rooms()
    beats, at = [], 0.0
    for a, b in ((F(a), F(b)) for a, b in q["parts"]):
        for o in src["beats"]:
            t0, t1 = max(a, o["t0"]), min(b, o["t1"])
            if a == F(478.40) and o["id"] in ("b134", "b135"):          # the card opens this Short, a little earlier than in the film
                if o["id"] == "b134":
                    continue
                t0 = a
            if t1 - t0 < .05:
                continue
            n = copy.deepcopy(o)
            move = lambda t: round(t - a + at, 4)
            n.update(t0=move(t0), t1=move(t1), chapter="short", room="dark" if dark[o["id"]] else "light")
            g = n.get("board")
            if g:
                while g["moves"] and g["moves"][0]["t"] < a:
                    g["start_ply"] = g["moves"].pop(0)["ply"]
                g["moves"] = [dict(m, t=move(m["t"])) for m in g["moves"] if m["t"] < b]
                g["marks"] = [dict(m, t0=move(max(a, m["t0"])), t1=move(min(b, m["t1"]))) for m in g["marks"] if m["t0"] < b - .3 and m["t1"] > a]
            beats.append(n)
        at = round(at + b - a, 4)
    beats[0].update(line=q["hook"], accent=q["accent"])
    line, accent, a, b, _ = q["end"]
    D = round(at + F(b) - F(a), 4)
    beats.append(dict(id="end", chapter="short", t0=at, t1=D, say="", line=line, accent=accent, picture="card", card=None, shot=None, board=None))
    beats[0]["t0"] = 0.0
    for x, y in zip(beats, beats[1:]):
        x["t1"] = y["t0"]
    mix = OUT / name / "mix.wav"
    return dict(fps=FPS, size=[1080, 1920], duration=D, audio=dict(mix=str(mix.relative_to(L.ROOT)), narrator=True, voice="clone"), film=[*q["parts"], list(q["end"][2:4])],
                chapters=[dict(id="short", title="", kicker="", t0=0.0, t1=D)], beats=beats)


def talking(clips, n):
    """how far the music steps back for the narrator, 100 values a second: the curve of sound.py"""
    on = np.zeros(n // 480 + 2)
    for t, d in clips:
        i = int(round(t * SR))
        on[max(0, i // 480 - 14):(i + int(round(d * SR))) // 480 + 12] = 1
    return SN.smooth(on[:n // 480 + 1], 1.6).clip(0, 1)


def mix(name, q, tl):
    clips = json.load(open(SRC / "clips.json"))
    tr = {k: sf.read(str(SRC / f"{k}.wav"), dtype="float64")[0] for k in ("voice", "music", "sfx")}
    n = int(round(tl["duration"] * SR))
    I = lambda t: int(round(t * SR))
    ramp = lambda k, up, dn: np.minimum(np.clip(np.arange(k) / max(1, I(up)), 0, 1), np.clip((k - 1 - np.arange(k)) / max(1, I(dn)), 0, 1))[:, None]
    v, f, said, at = np.zeros((n, 2)), np.zeros((n, 2)), [], 0
    _, _, e0, e1, quiet = q["end"]
    for j, (a, b) in enumerate([(F(a), F(b)) for a, b in q["parts"]] + [(F(e0), F(e1))]):
        k = min(I(b) - I(a), n - at)
        last = j == len(q["parts"])
        ka = I(quiet) - I(a) if last else k
        same = j and abs(F(q["parts"][j - 1][1]) - a) < 1e-3 if last else False        # the film goes straight on: no fades
        if ka > 0:
            v[at:at + ka] += tr["voice"][I(a):I(a) + ka] * (ramp(ka, 0 if same or not j else .01, .01) if not same else 1)
        f[at:at + k] += tr["sfx"][I(a):I(a) + k] * ramp(k, .002 if same else .02, .002 if not last and j == len(q["parts"]) - 1 else .12 if not last else .5)
        if j in q.get("lead", []):                      # the air before a dive belongs to the picture before it
            w = I(.34)
            f[at - w:at] += tr["sfx"][I(a) - w:I(a)] * ramp(w, .05, .001)
        for c in clips:
            t0, t1 = max(a, c["t"]), min(quiet if last else b, c["t"] + c["d"])
            if t1 - t0 > .05:
                said.append((t0 - a + at / SR, t1 - t0))
        at += k
    # the music: without the steps the film made for its own words, with new ones for these
    E = I(F(e1))
    talk = talking([(c["t"], c["d"]) for c in clips], len(tr["music"]))
    m = SN.gain(tr["music"], SN.OWN["duck"] * talk)[E - n:E]
    m = SN.gain(m, MUSIC - SN.OWN["duck"] * talking(said, n))
    t = np.arange(n) / SR
    m = m * (np.interp(t, [0, .12], [.35, 1]) * np.interp(t, [0, tl["duration"] - .9, tl["duration"] - .01], [1, 1, 0]) ** 1.5)[:, None]
    g = 1.0
    for _ in range(6):                                  # one gain for all; the limiter only takes the tips
        x = SN.limit((v + m + f) * g, CEIL)
        g *= SN.db(LUFS - SN.loud(x))
    x = SN.limit((v + m + f) * g, CEIL)
    sf.write(str(OUT / name / "mix.wav"), x.astype(np.float32), SR, subtype="PCM_24")
    json.dump(dict(said=said), open(OUT / name / "said.json", "w"))
    r = lambda y: round(float(y), 1)
    on = np.zeros(n, bool)
    for a, d in said:
        on[I(a):I(a + d)] = True
    print(name, dict(seconds=tl["duration"], lufs=r(SN.loud(x)), peak=r(SN.A._true_peak_db(x)), before_limiter=r(SN.A._true_peak_db((v + m + f) * g)), voice_over_music=r(SN.loud(v[on]) - SN.loud(m[on])),
                     first_half_second=r(SN.db_of(np.sqrt((x[:SR // 2] ** 2).mean()))), last_tenth=r(SN.db_of(np.sqrt((x[-SR // 10:] ** 2).mean()) + 1e-9))))


def build(name):
    (OUT / name).mkdir(parents=True, exist_ok=True)
    tl = timeline(name, SHORTS[name])
    json.dump(tl, open(OUT / name / "timeline.json", "w"), indent=1)
    mix(name, SHORTS[name], tl)


def render(name):
    PRIV.mkdir(parents=True, exist_ok=True)
    dst = PRIV / f"{name}.mp4"
    subprocess.run([sys.executable, str(L.ROOT / "edits/fischer-story/render.py"), "--vertical", "--timeline", str(OUT / name / "timeline.json"), "--workers", "4", "--dst", str(dst)], check=True)
    sheet(name)


def sound(name):
    f = PRIV / f"{name}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(f), "-i", str(OUT / name / "mix.wav"), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-movflags", "+faststart", str(f) + ".part.mp4"], check=True)
    (PRIV / f"{name}.mp4.part.mp4").replace(f)


def sheet(name):
    """one picture every two seconds, and the very first and last"""
    d = json.load(open(OUT / name / "timeline.json"))["duration"]
    n = int((d * FPS - 1) // 60) + 1
    cols = 7
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(PRIV / f"{name}.mp4"), "-vf", f"select=not(mod(n\\,60)),scale=360:-1,tile={cols}x{-(-n // cols)}:padding=8:color=0x808080", "-frames:v", "1", "-q:v", "3", str(PRIV / f"{name}.jpg")], check=True)


# ---- checks ---------------------------------------------------------------------------------------------------------------------------------
def check(name):
    import board as BD
    import draw as DR
    import render as R0
    import tl as TL
    import vertical as VT
    import voice as V
    bad = []
    s = VT.Show.__new__(VT.Show)
    s.tl = T = TL.Timeline(OUT / name / "timeline.json")
    s.giants, s.b = {}, BD.Board.__new__(BD.Board)
    s.R = s.G = s.U = s.V = np.zeros((2, 2), np.float32)
    box, seen = [9e9, 9e9, -9e9, -9e9], set()
    for i in range(0, T.nf, 3):
        t = (i + .5) / FPS
        r = T.run_at(t)
        if any(0 <= t - g < .2 for x in r.spans for g in (x[4] or ())):      # a new word is larger for a few frames while it lands
            continue
        DR.LOG = []
        s.column(None, None, r, t) if r.kind == "board" else getattr(s, r.kind)(r, t)
        if r.kind == "board" and r.not_played:
            s.tag(None, None, t, r)
        for w, x0, y0, x1, y1, a, v in DR.LOG:
            if v > .6 or a < .5 or x1 < 60:             # flying in or out
                continue
            box = [min(box[0], x0), min(box[1], y0), max(box[2], x1), max(box[3], y1)]
            if x0 < 44 or y0 < 200 or x1 > 950 or y1 > (1540 if r.kind == "card" else L.EDGE):
                if (r.beats[0]["id"], w) not in seen:
                    seen.add((r.beats[0]["id"], w))
                    bad.append(("outside", r.beats[0]["id"], w, round(t, 2), [round(q) for q in (x0, y0, x1, y1)]))
    DR.LOG = None
    gaps = []
    for r in T.runs:
        for line, _, t0, t1, grow in r.spans:
            if t1 - t0 < .7 + .20 * len(line.split()) and not grow:
                bad.append(("short to read", line, round(t1 - t0, 2)))
        if r.kind != "board":
            continue
        s.b.use(r)
        for p, q in zip(r.moves, r.moves[1:]):
            gaps.append(q["t"] - p["t"])
        for m in r.moves:
            if m["emph"] == "mate" and not m["mate"]:
                bad.append(("not mate", m["san"]))
            for d in (.03, .12, .25):
                if m["t"] + d > r.t1 - max(.02, T.dive(r)) or m["t"] < r.t0 + T.rise(r):
                    continue
                c, edge = s.cam(r, m["t"] + d)
                for sq in [m["b"]] + ([m["king"]] if m["mate"] else []):
                    x, y = BD.sq_xy(sq, r.flip)
                    v = [c.pt(x + e * .38 * L.SQ, y + h * L.SQ) for e in (-1, 1) for h in (.10, -.90)]
                    out = max(max(-p[0], p[0] - L.W0, edge - p[1], p[1] - 1760) for p in v)
                    if out > 6:
                        bad.append(("cut off", m["san"], round(m["t"] + d, 2), round(out)))
    print(f"{name}: words between x {box[0]:.0f}..{box[2]:.0f}, y {box[1]:.0f}..{box[3]:.0f}; {sum(len(r.moves) for r in T.runs if r.kind == 'board')} moves, fastest {min(gaps, default=0):.2f} s")
    f = PRIV / f"{name}.mp4"
    if f.exists():
        p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-show_streams", "-of", "json", str(f)], capture_output=True, text=True).stdout)["streams"]
        print("  ", f"{f.stat().st_size / 1e6:.1f} MB", *[" ".join(str(q.get(k, "")) for k in ("codec_name", "pix_fmt", "width", "height", "r_frame_rate", "nb_read_packets", "duration")) + " |" for q in p])
        if int(p[0]["nb_read_packets"]) != T.nf or abs(float(p[0]["duration"]) - float(p[1]["duration"])) > .03 or not 28 <= float(p[0]["duration"]) <= 58:
            bad.append(("length", p[0]["duration"], p[1]["duration"]))
        e = subprocess.run(["ffmpeg", "-nostats", "-i", str(f), "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
        e = e[e.rindex("Summary:"):]
        num = lambda k: float(e[e.index(k) + len(k):].split()[0])
        print("   integrated", num("I:"), "LUFS, true peak", num("Peak:"), "dB")
        if abs(num("I:") + 14) > .5 or num("Peak:") > -1.5:
            bad.append(("loudness", num("I:"), num("Peak:")))
        x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-ac", "1", "-ar", "48000", "-f", "f32le", "-"], capture_output=True).stdout, np.float32).astype(np.float64)
        said, groups = json.load(open(OUT / name / "said.json"))["said"], []
        for a, d in said:                               # Whisper hears at most 30 s at once: cut in the pauses
            if groups and a + d - groups[-1][0] < 24:
                groups[-1][1] = a + d
            else:
                groups.append([a, a + d])
        for a, b in groups:
            print(f"   heard {a:5.1f}-{b:5.1f}:", V.hear(x[max(0, int((a - .3) * SR)):int((b + .35) * SR)]))
    print("  ", "FAILED" if bad else "ok", *bad, sep="\n     " if bad else " ")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--sound", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--vertical", action="store_true")
    a = ap.parse_args()
    if a.check and not L.VERTICAL:                      # layout.py reads it from the command line
        sys.exit(subprocess.run([sys.executable, *sys.argv, "--vertical"]).returncode)
    for q in a.names or SHORTS:
        if a.check:
            check(q)
        else:
            build(q)
            if a.render:
                render(q)
            elif a.sound:
                sound(q)

"""Checks on the plan, the words, the claims and the FINAL files."""
import json
import re
import subprocess

import chess
import chess.pgn
import numpy as np

import plan as P
import words as W

E = P.ROOT / "edits"
B = P.ROOT / "build/edits/blindfold"
pcs, L, fin = P.load()
g = chess.pgn.read_game(open(P.PGN))
assert g.end().board().fen() == fin.fen() and fin.is_checkmate()
print("game: 35 plies legal and in order, final position = PGN, checkmate:", fin.fen())
f = json.load(open(P.HERE / "facts.json"))
top = f["plies"][28]["top3"]
print("15.Nf7:", top, "| 16.Qxe6+:", f["plies"][30]["top3"], "| 17.g4:", f["plies"][32]["top3"])
assert top[0][0] == "Nf7" and f["plies"][32]["top3"][0][0] == "g4"
assert f["kxe6_ng5_is_mate"] and all(v for v in f["g4_replies"].values())
print("16...Kxe6 17.Ng5 is mate; after 17.g4 all", len(f["g4_replies"]), "replies allow mate in one (no way out)")
b = chess.Board(L[29]["fen"])
assert L[28]["san"] == "Nf7" and L[29]["cap"].pt == 2 and L[30]["pc"].pt == 5
for a, z, t, m, when in P.SUBS:
    s = re.sub(r"[{}]", "", t)
    n = len(s.replace("|", " ").split())
    ta, tb = max(0, P.T(a)), min(P.T(z), P.DUR)
    letters = ta if a < 0 else (P.T(when[-1]) if when else ta) + .0042 * len(s) + .15
    print(f"  {ta:6.2f}-{tb:6.2f}  plain letters for {tb - .11 - letters:4.2f} s, {(tb - .11 - letters) / n:4.2f} s/word  {s}{'   (' + m + ')' if m else ''}")
    assert tb - .11 - letters >= .8
    for ch in s.replace("|", "").replace(" ", ""):
        assert ch in W.DOTS, ch
for (a, z, *_), (c, *_) in zip(P.SUBS[:-1], P.SUBS[1:]):
    assert z <= c
# braille: spot checks against the standard cells
assert W.DOTS["w"] == {2, 4, 5, 6} and W.DOTS["t"] == {2, 3, 4, 5} and W.DOTS["g"] == {1, 2, 4, 5} and W.DOTS["1"] == {1} and W.DOTS["9"] == {2, 4} and W.DOTS["6"] == {1, 2, 4}
t = np.array([r["t"] for r in L])
d = np.diff(t)
print("gaps between landings, s:", {round(float(k), 3): int(v) for k, v in zip(*np.unique(d.round(3), return_counts=True))})
z = np.load(B / "song.npz")
env, tt = z["full"], z["t"]
err = np.array([(tt[m][np.argmax(env[m])] - x) * 1000 for x in t for m in [np.abs(tt - x) < .06]])
print("strongest onset within 60 ms minus landing, ms: median %.1f, 90%% within %.1f" % (np.median(err), np.percentile(abs(err), 90)))
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(P.SONG), "-map", "0:a:0", "-f", "f32le", "-ac", "2", "-ar", "48000", "-"], capture_output=True).stdout
y = np.frombuffer(raw, np.float32).reshape(-1, 2).astype(float)
for p in (E / "private/blindfold.mp4", E / "out/blindfold_sfx.mp4", E / "out/blindfold_silent.mp4"):
    if not p.exists():
        print("missing", p)
        continue
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_read_frames,pix_fmt,duration:format=size", "-of", "json", str(p)], capture_output=True).stdout)
    e = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-f", "null", "-"], capture_output=True, text=True).stderr
    print(p.name, [tuple(s.get(k) for k in ("codec_name", "width", "height", "pix_fmt", "r_frame_rate", "nb_read_frames", "duration")) for s in j["streams"]], "%.1f MB" % (int(j["format"]["size"]) / 1e6), "decode errors:", repr(e))
    if len(j["streams"]) > 1:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(p), "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
        r = r[r.rindex("Summary"):].split()
        print("   I", r[r.index("I:") + 1], "LUFS, true peak", r[r.index("Peak:") + 1], "dBTP")
p = E / "private/blindfold.mp4"
if p.exists():
    import cv2
    from scipy.signal import correlate
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-map", "0:a:0", "-f", "f32le", "-ac", "2", "-ar", "48000", "-"], capture_output=True).stdout
    v = np.frombuffer(raw, np.float32).reshape(-1, 2).astype(float)
    m, w = v.mean(1), y.mean(1)
    for x in (.5, 8, 18, 26, 34):
        s = m[int(x * 48000):int((x + 3) * 48000)]
        a = int((x - .2) * 48000)
        q = w[a:a + int(3.4 * 48000)]
        c = correlate(q, s, "valid", method="fft")
        i = int(np.argmax(c))
        q = q[i:i + len(s)]
        print("song at %4.1f s: offset %.2f ms, gain %.2f dB, corr %.4f" % (x, (i / 48000 - .2) * 1000, 20 * np.log10((s * q).sum() / (q * q).sum()), (s * q).sum() / np.sqrt((s * s).sum() * (q * q).sum())))
    c = cv2.VideoCapture(str(p))
    pic, prev, ch = [], None, []
    while True:
        ok, x = c.read()
        if not ok:
            break
        if not pic:
            pic.append(x)
        last = x
        k = cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (270, 480), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev is not None:
            ch.append(np.abs(k - prev).mean())
        prev = k
    s = lambda q: cv2.GaussianBlur(q, (0, 0), 3).astype(float)
    print("last frame against first: mean difference %.2f of 255" % np.abs(s(pic[0]) - s(last)).mean())
    ch = np.array(ch)
    bt = ((np.arange(len(ch)) + 1) / 30 - P.PHASE) / P.BEAT
    print("picture change per frame, median over the video %.1f; by 4 beats:" % np.median(ch), " ".join(f"{a}: {ch[(bt >= a) & (bt < a + 4)].mean():.1f}" for a in range(0, 64, 4)))
    calm = ch < 1.2
    run = best = 0
    for k in calm:
        run = run + 1 if k else 0
        best = max(best, run)
    print("longest calm stretch (change < 1.2): %.2f s" % (best / 30))

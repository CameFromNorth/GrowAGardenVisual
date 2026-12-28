"""Checks on the plan, the claims and the FINAL files."""
import json
import re
import subprocess

import chess
import chess.pgn
import numpy as np

import plan as P

E = P.ROOT / "edits"
pcs, L, fin = P.load()
g = chess.pgn.read_game(open(P.PGN))
assert g.end().board().fen() == fin.fen()
print("game: 66 plies legal and in order, pieces at the end = PGN final position", fin.fen())
assert fin.legal_moves.count() == 1 and fin.san(next(iter(fin.legal_moves))) == "Ka6"
# ---- claims
ev = json.load(open(P.HERE / "evals.json"))
e47, e49 = ev[47], ev[49]
print("24...Rxf4: engine top 3 (White's view, cp):", e47["top3"], "depth", e47["depth"])
assert e47["top3"][0][0] == "Rxf4" and e47["top3"][0][1] < -200 and e47["top3"][1][1] > 300, "every other move loses"
assert e49["top3"][0][0] == "Rf3+" and e49["top3"][1][1] > 300
V = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}
b = chess.Board(L[51]["fen"])
cnt = lambda c: {k: len(b.pieces(k, c)) for k in V}
print("after 26...Bg7: White", cnt(True), "Black", cnt(False))
assert cnt(True)[5] == 1 and cnt(False)[5] == 0 and cnt(True)[1] == cnt(False)[1] - 1 and cnt(True)[4] == cnt(False)[4] and cnt(True)[2] + cnt(True)[3] == cnt(False)[2] + cnt(False)[3]
assert not L[51]["check"] and not L[51]["cap"], "a quiet move"
assert L[40]["san"] == "Kf2" and L[42]["san"] == "Ke3"
print("tags:", {L[i]["san"]: L[i]["legal"] for i in P.TAGS})
walk = [chess.square_name(L[21]["wk"])] + [chess.square_name(L[i]["wk"]) for i in range(22, 66) if L[i]["wk"] != L[i - 1]["wk"]]
print("king walk from move 12 on:", walk)
assert tuple(walk[-7:]) == P.WALK
for a, z, t in P.SUBS:
    n = len(re.sub(r"[{}|]", " ", t).split())
    d = (min(P.T(z), P.DUR) - max(0, P.T(a)))
    print(f"  {max(0, P.T(a)):6.2f}-{P.T(z):6.2f}  {d:4.2f} s  {d / n:4.2f} s/word  {re.sub('[{}]', '', t)}")
for (a, z, _), (c, _, _) in zip(P.SUBS[:-1], P.SUBS[1:]):
    assert z <= c, "two subtitles at once"
# ---- beats
t = np.array([r["t"] for r in L])
d = np.diff(t)
print("gaps between landings, s:", {round(float(k), 3): int(v) for k, v in zip(*np.unique(d.round(3), return_counts=True))}, "median of the game after move 8:", round(float(np.median(d[15:])), 3))
z = np.load(P.ROOT / "build/edits/puppet-king/song.npz")
env, tt = z["full"], z["t"]
err = np.array([(tt[m][np.argmax(env[m])] - x) * 1000 for x in t for m in [np.abs(tt - x) < .06]])
print("strongest onset within 60 ms minus landing, ms: median %.1f, 90%% within %.1f" % (np.median(err), np.percentile(abs(err), 90)))
fr = np.ceil(t * 30 - 1e-6) / 30 - t
print("first frame after a landing comes at most %.1f ms late" % (fr.max() * 1000))
# ---- files
import soundfile as sf                                  # noqa: E402

raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(P.SONG), "-map", "0:a:0", "-f", "f32le", "-ac", "2", "-ar", "48000", "-"], capture_output=True).stdout
y = np.frombuffer(raw, np.float32).reshape(-1, 2).astype(float)
for f in (E / "private/puppet-king.mp4", E / "out/puppet-king_sfx.mp4", E / "out/puppet-king_silent.mp4"):
    if not f.exists():
        print("missing", f)
        continue
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_read_frames,pix_fmt,duration:format=size", "-of", "json", str(f)], capture_output=True).stdout)
    e = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-"], capture_output=True, text=True).stderr
    print(f.name, [tuple(s.get(k) for k in ("codec_name", "width", "height", "pix_fmt", "r_frame_rate", "nb_read_frames", "duration")) for s in j["streams"]], "%.1f MB" % (int(j["format"]["size"]) / 1e6), "decode errors:", repr(e))
    if len(j["streams"]) > 1:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(f), "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
        r = r[r.rindex("Summary"):].split()
        print("   I", r[r.index("I:") + 1], "LUFS, true peak", r[r.index("Peak:") + 1], "dBTP")
f = E / "private/puppet-king.mp4"
if f.exists():
    from scipy.signal import correlate
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-map", "0:a:0", "-f", "f32le", "-ac", "2", "-ar", "48000", "-"], capture_output=True).stdout
    v = np.frombuffer(raw, np.float32).reshape(-1, 2).astype(float)
    m, w = v.mean(1), y.mean(1)
    for x in (1.5, 10, 20, 30, 40):
        s = m[int(x * 48000):int((x + 3) * 48000)]
        a = int((x - .2) * 48000)
        q = w[a:a + int(3.4 * 48000)]
        c = correlate(q, s, "valid", method="fft")
        i = int(np.argmax(c))
        q = q[i:i + len(s)]
        print("song at %4.1f s: offset %.2f ms, gain %.2f dB, corr %.4f" % (x, (i / 48000 - .2) * 1000, 20 * np.log10((s * q).sum() / (q * q).sum()), (s * q).sum() / np.sqrt((s * s).sum() * (q * q).sum())))

"""Checks on the plan and on the FINAL files."""
import json
import subprocess

import chess
import chess.pgn
import librosa
import numpy as np
from scipy.signal import correlate

import game as G

P, L, S, bd = G.load()
g = chess.pgn.read_game(open(G.PGN))
fin = g.end().board()
assert fin.fen() == bd.fen()
occ = {p.path[-1][1]: p.sym for p in P if not p.dead}
assert occ == {s: x.symbol() for s, x in fin.piece_map().items()}
print("plies", len(L), "legal, in order; pieces on screen at the end = PGN final position:", bd.fen())
t = np.array([r["t"] for r in L]); d = np.diff(t)
print("gaps s: min %.3f median %.3f max %.3f;" % (d.min(), np.median(d), d.max()), {round(float(k), 3): int(v) for k, v in zip(*np.unique(d.round(3), return_counts=True))})
z = np.load(G.ROOT / "build/edits/pawn-race/song.npz")
env, tt = z["full"], z["t"]
err = []
for x in t:
    s = x + G.SONG_START; m = np.abs(tt - s) < .06
    err.append((tt[m][np.argmax(env[m])] - s) * 1000)
err = np.array(err)
print("strongest song onset within 60 ms minus landing, ms: median %.1f, 90%% within %.1f, worst %.1f" % (np.median(err), np.percentile(abs(err), 90), err[np.argmax(abs(err))]))
fr = np.ceil(t * 30 - 1e-6) / 30 - t
print("first frame after a landing is late by at most %.1f ms" % (fr.max() * 1000))
E_ = G.ROOT / "edits"
y, _ = librosa.load(str(G.SONG), sr=48000, mono=True)
for f in (E_ / "private/pawn-race.mp4", E_ / "out/pawn-race_sfx.mp4", E_ / "out/pawn-race_silent.mp4"):
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_read_frames,pix_fmt,duration:format=size", "-of", "json", str(f)], capture_output=True).stdout)
    e = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-"], capture_output=True, text=True).stderr
    print(f.name, [tuple(s.get(k) for k in ("codec_name", "width", "height", "pix_fmt", "r_frame_rate", "nb_read_frames", "duration")) for s in j["streams"]], "%.1f MB" % (int(j["format"]["size"]) / 1e6), "decode errors:", repr(e))
    if len(j["streams"]) > 1:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(f), "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
        r = r[r.rindex("Summary"):].split()
        print("   I", r[r.index("I:") + 1], "LUFS, true peak", r[r.index("Peak:") + 1], "dBTP")
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(E_ / "private/pawn-race.mp4"), "-map", "0:a:0", "-f", "f32le", "-ac", "1", "-ar", "48000", "-"], capture_output=True).stdout
v = np.frombuffer(raw, np.float32)
for x in (.5, 15, 30, 45, 55):
    s = v[int(x * 48000):int((x + 3) * 48000)]; a = int((G.SONG_START + x - .2) * 48000); w = y[a:a + int(3.4 * 48000)]
    c = correlate(w, s, "valid", method="fft"); i = int(np.argmax(c)); q = w[i:i + len(s)]
    print("song at %4.1f s: offset %.2f ms, gain %.2f dB, corr %.4f" % (x, (i / 48000 - .2) * 1000, 20 * np.log10((s * q).sum() / (q * q).sum()), (s * q).sum() / np.sqrt((s * s).sum() * (q * q).sum())))

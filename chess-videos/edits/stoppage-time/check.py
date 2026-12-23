"""Checks on the plan, the words, the claims and the FINAL files."""
import json
import re
import subprocess

import chess
import chess.pgn
import numpy as np

import plan as P

E = P.ROOT / "edits"
B = P.ROOT / "build/edits/stoppage-time"
pcs, L, fin = P.load()
g = chess.pgn.read_game(open(P.PGN))
assert len(list(g.mainline_moves())) == 73 and g.headers["Result"] == "1-0" and L[72]["san"] == "Qf8+" and L[72]["fen"] == g.end().board().fen()
print("game: 73 plies legal and in order, final position = PGN:", L[72]["fen"])
assert [L[i]["san"] for i in (61, 63, 65, 66, 68, 70, 72, 73, 74)] == ["Bxg2+", "Rc2+", "Qf4", "Re8+", "Rxf8+", "Nf5+", "Qf8+", "Kxf8", "Rd8#"] and fin.is_checkmate()
rk = L[48]["pc"]
assert L[48]["san"] == "Rdd1" and [i for _, _, i in rk.path] == [-1, 22, 32, 48, 74], [i for _, _, i in rk.path]
print("the scorer: a1, moves", [L[i]["san"] for _, _, i in rk.path if i >= 0], "- on d1 from move 25 to the last move")
f = json.load(open(P.HERE / "facts.json"))
print("engine:", json.dumps({k: v for k, v in f.items() if k != "plies"})[:1500])
b = chess.Board(L[65]["fen"])
b.push(chess.Move.null())
assert any((b.push(m), b.is_checkmate(), b.pop())[1] for m in list(b.legal_moves)), "mate is next"
print("after 33...Qf4 Black threatens mate in one:", [b.san(m) for m in b.legal_moves if (b.push(m), b.is_checkmate(), b.pop())[1]])
k = fin.king(chess.BLACK)
free = fin.copy()
free.remove_piece_at(k)
for _, q, fr in __import__("scene").Stage.NET_:
    assert chess.parse_square(fr) in free.attackers(chess.WHITE, chess.parse_square(q)), (q, fr)
print("mate picture: e8, g8 by the rook, e7, g7 by the knight, f7 own pawn")
for a, z, t, on in P.SUBS + [(P.TAG[0], P.TAG[1], P.TAG[2], (P.TAG[0],))]:
    s = re.sub(r"[{}]", "", t)
    n = len(s.replace("|", " ").split())
    ta, tb = max(0, P.T(a)), min(P.T(z), P.DUR)
    last = max(0, P.T(on[-1])) + (.12 if P.T(on[-1]) > 0 else 0)
    print(f"  {ta:6.2f}-{tb:6.2f}  whole and still for {tb - .15 - last:4.2f} s, {(tb - .15 - ta) / n:4.2f} s/word  {s}")
    assert tb - .15 - last >= (.70 if n > 1 else .55)
for (a, z, *_), (c, *_) in zip(P.SUBS[:-1], P.SUBS[1:]):
    assert z <= c
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(P.SONG), "-map", "0:a:0", "-f", "f32le", "-ac", "2", "-ar", "48000", "-"], capture_output=True).stdout
y = np.frombuffer(raw, np.float32).reshape(-1, 2).astype(float)
for p in (E / "private/stoppage-time.mp4", E / "out/stoppage-time_sfx.mp4", E / "out/stoppage-time_silent.mp4"):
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
p = E / "private/stoppage-time.mp4"
if p.exists():
    import cv2
    from scipy.signal import correlate
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-map", "0:a:0", "-f", "f32le", "-ac", "2", "-ar", "48000", "-"], capture_output=True).stdout
    v = np.frombuffer(raw, np.float32).reshape(-1, 2).astype(float)
    m, w = v.mean(1), y.mean(1)
    for x in (.5, 12, 24, 36, 43, 51):
        s = m[int(x * 48000):int((x + 3) * 48000)]
        a = int((P.S_IN + x - .2) * 48000)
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
    bt = P.B_IN + (np.arange(len(ch)) + 1) / 30 / P.BEAT
    print("picture change per frame, median over the video %.1f; by 4 beats:" % np.median(ch), " ".join(f"{a}: {ch[(bt >= a) & (bt < a + 4)].mean():.1f}" for a in range(76, 162, 4)))
    calm = ch < 1.2
    run = best = 0
    for k in calm:
        run = run + 1 if k else 0
        best = max(best, run)
    print("longest calm stretch (change < 1.2): %.2f s" % (best / 30))

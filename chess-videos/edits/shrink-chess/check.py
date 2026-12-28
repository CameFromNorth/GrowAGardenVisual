"""Checks of the rules, the game, every line on screen, and (check.py final) the finished files."""
import json
import subprocess
import sys

import chess
import numpy as np

import plan as P

ok = True


def say(name, good, note=""):
    global ok
    ok &= bool(good)
    print(("ok    " if good else "WRONG ") + name + ("  " + str(note) if note != "" else ""))


G, END = P.GAME, P.END
# ---- the referee against python-chess: every position until the first ring, same legal moves (castling aside), same SAN
b = chess.Board()
g = P.sim.Game()
same = True
for m in P.MOVES.split()[:10]:
    a = {P.sim.name(x) + P.sim.name(y) for x, y in g.legal()}
    c = {x.uci()[:4] for x in b.legal_moves if not b.is_castling(x)}
    mv = chess.Move.from_uci(m)
    same &= a == c and b.san(mv) == g.play(m)["san"]
    b.push(mv)
say("moves 1-5 are legal in normal chess, referee and python-chess agree on every legal move", same)
# after the first ring: python-chess on the full board with the dead squares filtered out
g, same = P.sim.Game(), True
for m in P.MOVES.split():
    if g.level:
        c = chess.Board(None)
        for s, p in g.b.items():
            c.set_piece_at(chess.square(*s), chess.Piece.from_symbol(p))
        c.turn = g.white
        dead = lambda q: not g.alive((chess.square_file(q), chess.square_rank(q)))
        want = {x.uci()[:4] for x in c.legal_moves if not dead(x.to_square) and not (c.piece_type_at(x.from_square) == chess.PAWN and abs(x.to_square - x.from_square) == 16 and dead(x.to_square))}
        same &= want == {P.sim.name(x) + P.sim.name(y) for x, y in g.legal()}
    g.play(m)
say("moves 6-15: same legal moves as python-chess with the burnt squares taken away", same)
say("30 single moves, white wins by the third ring", len(G) == 30 and END.over == "white" and "#" not in "".join(m["san"] for m in G))
say("rings after moves 5, 10 and 15", [m["ply"] for m in G if m["burnt"] is not None] == [10, 20, 30])
# ---- the search program knows the same rules
exe = P.BUILD / "search"
if exe.exists():
    ev = lambda d, n: dict((x.split()[0], int(x.split()[1])) for x in subprocess.run([str(exe), "eval", str(d), *P.MOVES.split()[:n]], capture_output=True, text=True).stdout.splitlines())
    v = [ev(30 - n, n) for n in range(20, 30)]
    g, same = P.sim.Game(), True
    for n, m in enumerate(P.MOVES.split()):
        if n >= 20:
            same &= set(v[n - 20]) == {P.sim.name(x) + P.sim.name(y) for x, y in g.legal()}
        g.play(m)
    say("search.cpp and the referee agree on the legal moves of moves 11-15", same)
    say("solved to the end: with 10 moves played white wins by force, and every white move keeps the win", all(v[k][P.MOVES.split()[20 + k]] > 19000 for k in range(0, 10, 2)))
    say("13.Kd4, leaving the queen, wins by force", v[4]["e3d4"] > 19000, v[4])
    say("solved to the end: 13...Qxc6 is not what loses, every black move loses there", max(v[5].values()) < -19000, v[5])
# ---- the words
val = dict(p=1, n=3, b=3, r=5, q=9, k=0)
say("'the bongcloud': 2.Ke2, answered by 2...Ke7", [G[2]["san"], G[3]["san"]] == ["Ke2", "Ke7"])
say("'14 pieces gone.'", len(G[9]["burnt"]) == 14, "".join(sorted(G[9]["burnt"].values())))
at = lambda beat: sum(l <= beat for l in P.LAND)
say("'7 pawns on the edge.' true as long as it is on screen", all([p for s, p in G[n - 1]["after"].items() if P.sim.ring(s) == 1 and p in "Pp"].__len__() == 7 for n in range(at(373.6), at(380.9) + 1)))
say("...and all 7 burn, nothing else", sorted(G[19]["burnt"].values()) == list("PPPpppp"))
say("'16 squares left.'", sum(P.sim.ring((x, y)) >= 2 for x in range(8) for y in range(8)) == 16)
say("'white leaves the queen. black takes her.'", G[24]["san"] == "Kd4" and G[24]["after"][P.sim.sq("c6")] == "Q" and G[25]["san"] == "Qxc6" and G[25]["taken"] == "Q")
left = G[29]["after"]
say("'black took everything.': White has only the king", [p for p in left.values() if p.isupper()] == ["K"])
say("'black's king is on the edge.'", P.sim.ring(P.sim.sq("f6")) == 2 and left[P.sim.sq("f6")] == "k")
say("'black was up a queen.'", sorted(left.values()) == ["K", "k", "q"])
say("what is left: Ke4 and the black queen on e5; the black king is gone", END.b == {P.sim.sq("e4"): "K", P.sim.sq("e5"): "q"})
say("countdown: 5 moves by each side before each ring", all(P.LAND[10 * k + 9] < h and (k == 2 or P.LAND[10 * k + 10] > h) for k, h in enumerate(P.BURN)))
gap = np.diff(P.LAND) * P.BEAT
say("time per move", gap.min() >= .55, "%.3f s" % gap.min())
from render import word                                 # noqa: E402
for a, z, ls in P.WORDS:
    n = sum(len(x[0].split()) for x in ls)
    d = (min(z, P.B1) - max(a, P.B0)) * P.BEAT
    say("reads: " + " ".join(x[0] for x in ls), d >= .25 * n + .3 and all(x[1] + word(x[0], x[3])[4] < 1044 for x in ls), "%.2f-%.2f s, right edge %d" % (P.t_of(max(a, P.B0)) - .03, P.t_of(z), max(x[1] + word(x[0], x[3])[4] for x in ls)))

if "final" in sys.argv:
    import librosa
    sys.path.insert(0, str(P.ROOT))
    from engine2 import audio as A
    for f, sound in ((P.ROOT / f"edits/private/{P.SLUG}.mp4", 1), (P.ROOT / f"edits/out/{P.SLUG}_sfx.mp4", 1), (P.ROOT / f"edits/out/{P.SLUG}_silent.mp4", 0)):
        i = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", str(f)], capture_output=True, text=True).stdout)
        v = next(s for s in i["streams"] if s["codec_type"] == "video")
        au = [s for s in i["streams"] if s["codec_type"] == "audio"]
        err = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-"], capture_output=True, text=True).stderr
        say(f.name, (v["width"], v["height"], v["codec_name"], v["pix_fmt"], v["r_frame_rate"], int(v["nb_read_frames"])) == (1080, 1920, "h264", "yuv420p", "30/1", P.NF) and not err and len(au) == sound
            and all(s["codec_name"] == "aac" and s["sample_rate"] == "48000" for s in au) and int(i["format"]["size"]) < 60e6, "%s frames, %.2f s, %.1f MB, decode errors: %s" % (v["nb_read_frames"], float(i["format"]["duration"]), int(i["format"]["size"]) / 1e6, len(err.splitlines())))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(P.ROOT / f"edits/private/{P.SLUG}.mp4"), "-f", "f32le", "-ac", "2", "-ar", "48000", "-"], capture_output=True).stdout
    y = np.frombuffer(raw, np.float32).reshape(-1, 2).T.astype(np.float64)
    s, _ = librosa.load(str(P.SONG), sr=48000, mono=False, offset=P.SONG_IN, duration=P.DUR)
    n = min(y.shape[1], s.shape[1])
    y, s = y[:, :n], s[:, :n]
    say("true peak at most -1 dBTP", A._true_peak_db(y.T) <= -1, "%.2f" % A._true_peak_db(y.T))
    gains, lags = [], []
    for k in range(int(n / 48000)):
        p, q = y[0, k * 48000:(k + 1) * 48000], s[0, k * 48000:(k + 1) * 48000]
        F = np.fft.irfft(np.fft.rfft(p, 1 << 17) * np.conj(np.fft.rfft(q, 1 << 17)))
        L = int(np.argmax(F))
        L = L - (1 << 17) if L > 1 << 16 else L
        q2 = s[0, max(0, k * 48000 - L):(k + 1) * 48000 - L]
        p2 = p[-len(q2):]
        lags.append(L)
        gains.append(20 * np.log10((p2 * q2).sum() / (q2 * q2).sum()))
    say("one uncut stretch of the song (same offset in every second)", max(lags) - min(lags) <= 2, "offsets %d..%d samples" % (min(lags), max(lags)))
    say("one constant gain", max(gains) - min(gains) < .35, "%.2f..%.2f dB" % (min(gains), max(gains)))
    r = [20 * np.log10(np.sqrt((y[:, k * 48000:(k + 1) * 48000] ** 2).mean())) for k in range(int(n / 48000))]
    say("loud from the first second", r[0] > np.median(r) - 1.5, "dB per second: " + " ".join("%.1f" % x for x in r))
print("ALL OK" if ok else "SOMETHING IS WRONG")
sys.exit(not ok)

"""check.py          moves = PGN, claims of the words, landings on the kicks, everything that matters in the picture
check.py final    also the finished files of all versions: size, frame count, decoding, the song in one piece at one gain"""
import json
import subprocess
import sys

import chess
import chess.pgn
import numpy as np

import plan as P
import state as S


def game():
    g, b = P.game()
    pgn = chess.pgn.read_game(open(P.PGN))
    san, q = [], pgn.board()
    for m in pgn.mainline_moves():
        san.append(q.san(m))
        q.push(m)
    assert [m["san"] for m in g] == san and q.is_checkmate() and pgn.headers["Result"] == "1-0"
    t = [m["t"] for m in g]
    d = np.diff(t)
    assert d.min() >= .528 and abs(t[20] - P.SAC) < 1e-9 and abs(t[34] - P.MATE) < 1e-9
    print(f"moves: 35 plies = PGN, mate; shortest step {d.min():.2f} s, after 11.Qxh7+ {d[20:].min():.2f} s")
    # "he was safe at the surface": castled, on rank 8, not in check. "every check pulled him deeper": his rank after each of his moves
    assert g[15]["san"] == "O-O" and t[15] <= next(w[0] for w in P.WORDS if "safe" in w[2][0]) + .25
    r = [chess.square_rank(m["b"]) + 1 for m in g[21::2]]
    c = [m["san"] for m in g[20::2]]
    assert all("+" in x or "#" in x for x in c) and all(y <= x for x, y in zip([8] + r, r)) and r[-1] == 1, (c, r)
    print("checks", c, "- his ranks", [8] + r)
    n = []                                              # "no way up": from h7 on, how many replies did he have, and could he ever go back up?
    b2 = pgn.board()
    for i, m in enumerate(pgn.mainline_moves()):
        if i >= 21 and i % 2:
            n.append([b2.san(x) for x in b2.legal_moves])
        b2.push(m)
    print("his legal replies:", n)
    assert g[20]["cap"] and g[21]["cap"] and g[20]["piece"] == "Q"       # she is given and taken
    k = b.king(False)
    at = {chess.square_name(s) for s in chess.SquareSet(b.checkers())}
    assert at == {"a1"} and g[34]["piece"] == "K", at       # the king steps aside, the rook gives mate
    print("mate by the rook on", at, "; flight squares:", {chess.square_name(s): "white " + b.piece_at(s).symbol() if b.piece_at(s) else "covered" for s in b.attacks(k)})
    for s in b.attacks(k):
        assert b.is_attacked_by(True, s)
    print("degrees a rank:", dict(zip(range(1, 9), P.DEGREES)))


def picture():
    """the flat board: positions after every move, squares of the moves inside the picture, words"""
    import flat
    for m in S.G:
        nxt = S.G[m["i"] + 1]["t"] - flat.glide(m["i"] + 1) if m["i"] < 34 else 99
        t = min(m["t"] + .10, nxt - .002)
        pos = {}
        for p, x, y, *_ in flat.pieces(max(t, m["t"])):
            pos[chess.square(int((x - flat.BX) // flat.SQ), int(7 - round((y - flat.BY) / flat.SQ - flat.FOOT)))] = p
        assert pos == m["after"], m["san"]
        assert not any(a <= m["t"] < b for a, b in (P.HOOK3, P.FALL3, P.MELT3)), m["san"]
    print("flat board: the position after each of the 35 moves equals the game; no move falls into a 3D picture")
    bad = []
    for m in S.G:
        for t in (m["t"] - .08, m["t"]):
            c = flat.camera(t)
            for q in (m["a"], m["b"]):
                x, y = c.pt(*flat.sq_xy(chess.square_file(q), chess.square_rank(q)))
                if not (30 < x < 1050 and 480 < y < 1840):
                    bad.append((m["san"], chess.square_name(q), round(x), round(y)))
    print("squares from and to inside the picture:", bad or "always")
    for v, (a0, a1, words, _) in P.VERSIONS.items():
        assert all(b - a > .050 * sum(len(l) for l in ls) for a, b, ls in words if ls[0] != "mate."), v
        assert all(q[0] >= p[1] - 1e-6 for p, q in zip(words, words[1:])), v
    print("words: one at a time, at least 1 s for 20 letters")


def ff(*a):
    return subprocess.run(a, capture_output=True, text=True)


def sound(f):
    x = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-vn", "-f", "f32le", "-ac", "2", "-ar", "48000", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(x, np.float32).reshape(-1, 2).T.astype(np.float64)


def final():
    sys.path.insert(0, str(P.ROOT))
    from engine2 import audio as A
    import sound as SO
    ref = sound(P.SONG)
    for v, (a0, a1, _, _) in P.VERSIONS.items():
        n = SO.NAME[v]
        for f, au in ((P.ROOT / f"edits/private/{n}.mp4", "song"), (P.ROOT / f"edits/out/{n}_sfx.mp4", "sfx"), (P.ROOT / f"edits/out/{n}_silent.mp4", None)):
            j = json.loads(ff("ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(f)).stdout)["streams"]
            q = next(s for s in j if s["codec_type"] == "video")
            a = [s for s in j if s["codec_type"] == "audio"]
            err = ff("ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-").stderr
            assert (q["width"], q["height"], q["pix_fmt"], q["r_frame_rate"], q["codec_name"]) == (1080, 1920, "yuv420p", "30/1", "h264"), q
            assert int(q["nb_read_frames"]) == a1 - a0 and not err, (q["nb_read_frames"], err)
            assert bool(a) == bool(au) and all(s["codec_name"] == "aac" for s in a)
            s = f"{f.name}: 1080x1920 30 fps h264 yuv420p, {q['nb_read_frames']} frames, no decode errors"
            if au:
                y = sound(f)
                tp = A._true_peak_db(y.T)
                assert tp <= -1.0, tp
                s += ", true peak %.2f dB" % tp
                if au == "song":
                    o = int(round(a0 / P.FPS * 48000))
                    r, z = ref[:, o:].mean(0), y.mean(0)
                    m = min(len(r), len(z))
                    r, z = r[:m], z[:m]
                    k = np.fft.irfft(np.fft.rfft(z, 2 * m) * np.conj(np.fft.rfft(r, 2 * m)))
                    lag = int(np.argmax(k))
                    lag = lag - 2 * m if lag > m else lag
                    fx = sound(P.BUILD / f"fx_{v}.wav").mean(0)
                    fx = np.pad(fx, (0, max(0, m - len(fx))))[:m]
                    fx = np.roll(fx, lag)
                    r, z, fx = (r[:m - lag], z[lag:], fx[lag:]) if lag >= 0 else (r[-lag:], z[:m + lag], fx[:m + lag])
                    g, d = [], []
                    for i in range(12000, len(r) - 48000 - 40000, 48000):      # the last .6 s fade with the picture
                        p, w, e = r[i:i + 48000], z[i:i + 48000], fx[i:i + 48000]
                        g.append(20 * np.log10((p @ (w - e)) / (p @ p)))
                        d.append((p @ (w - e)) / np.sqrt((p @ p) * ((w - e) @ (w - e))))
                    s += ", song from %.3f s: lag %d samples, without the added sounds correlation of the lowest second %.4f, gain %.2f dB, spread %.2f dB" % (a0 / P.FPS, lag, min(d), np.median(g), max(g) - min(g))
                    assert abs(lag) < 1500 and min(d) > .99 and max(g) - min(g) < .2, s
            print(s)


if __name__ == "__main__":
    game()
    picture()
    if "final" in sys.argv:
        final()

"""check.py          moves = PGN, claims of the words, landings on the beat, squares that glow, queens and kings in the picture
check.py final    also the finished files: size, frame count, decoding, the song in one piece at one gain"""
import json
import math
import subprocess
import sys

import chess
import chess.pgn
import numpy as np

import plan as P


def mate_in(b, n):
    """White to move mates in n, whatever Black does"""
    for m in list(b.legal_moves):
        b.push(m)
        ok = b.is_checkmate()
        if not ok and n > 1 and not b.is_game_over():
            ok = True
            for r in list(b.legal_moves):
                b.push(r)
                ok = mate_in(b, n - 1)
                b.pop()
                if not ok:
                    break
        b.pop()
        if ok:
            return True
    return False


def game():
    g, b = P.game()
    pgn = chess.pgn.read_game(open(P.PGN))
    san, q = [], pgn.board()
    for i, m in enumerate(pgn.mainline_moves()):
        san.append(q.san(m))
        q.push(m)
        if i in (34, 36, 38, 44):                       # 18.Qg4 19.Qc4 20.Qc7 23.Qxb7
            w = q.pieces(chess.QUEEN, True).pop()
            k = q.pieces(chess.QUEEN, False).pop()
            t = [r for r in q.legal_moves if r.to_square == w]
            assert t and k in q.attacks(w)
            for r in t:
                q.push(r)
                assert mate_in(q, 2)
                q.pop()
            print(san[-1], "she can be taken by", [q.san(r) for r in t], "- every time mate in two; she attacks the black queen")
    assert [m["san"] for m in g[:45]] == san and pgn.headers["Result"] == "1-0" and not q.is_checkmate()
    assert [m["san"] for m in g[45:]] == P.LINE and b.is_checkmate() and not any(m["played"] for m in g[45:])
    assert len({m["land"] for m in g}) == 49 and all(y["t"] - x["t"] > .62 for x, y in zip(g, g[1:]))
    assert (g[34]["land"], P.FALL, g[48]["land"]) == (64, 96, 112)
    k = b.king(False)
    free = {chess.square_name(s) for s in b.attacks(k) if not b.piece_at(s)}
    assert free == {"f8", "h8"} and all(b.attackers(True, chess.parse_square(s)) or s == "h8" for s in free)
    b2 = b.copy()
    b2.remove_piece_at(k)
    assert b2.attackers(True, chess.H8)                  # the rook looks through the king
    assert all(b.piece_at(chess.parse_square(s)).symbol() == "p" for s in ("f7", "g7", "h7"))
    print("moves: 45 plies = PGN, 1-0 by resignation; 4 plies marked 'not played', mate; shortest step %.2f s" % min(y["t"] - x["t"] for x, y in zip(g, g[1:])))
    import film as F
    s = type("S", (), dict(g=g, t=[m["t"] for m in g], glide=staticmethod(F.Board.glide)))()
    w = 0
    for m in g:
        f = next(f for f in range(P.NF) if F.Board.state(s, f / P.FPS)[0] == m["after"])
        w = max(w, abs(f / P.FPS - m["t"]))
    assert w <= 1 / P.FPS + 1e-6
    print("renderer: every position stands within %.0f ms of its beat" % (w * 1000))
    bad = []
    for m in g:
        t = m["t"]
        if any(a <= m["land"] < z for a, z, _ in F.CUT3D):
            continue
        M = F.camera(t)
        for n, q in [("from", m["a"]), ("to", m["b"])] + [("piece " + p, q) for q, p in m["after"].items() if p in "QqKk"]:
            x, y = F.at(M, *F.cen(q))
            if not (30 < x < 1050 and 430 < y < 1560) or (y > 900 and x > 1000 and p in "Qq"):
                bad.append((m["san"], n, chess.square_name(q), round(x), round(y)))
    print("queens, kings and both squares of the move inside the picture:", bad or "always")
    bad = [(q[0][0][0], q[2]) for q in F.TEXT if q[2] + q[3] * (len(q[5]) - 1) > 560]
    print("words above the board:", bad or "always")


def ff(*a):
    return subprocess.run(a, capture_output=True, text=True)


def sound(f):
    x = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-vn", "-f", "f32le", "-ac", "2", "-ar", "48000", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(x, np.float32).reshape(-1, 2).T.astype(np.float64)


def final():
    sys.path.insert(0, str(P.ROOT))
    from engine2 import audio as A
    a0 = int(round(P.SONG_T0 * 48000))
    ref = sound(P.SONG)
    for f, au in ((P.ROOT / "edits/private/two-queens.mp4", "song"), (P.ROOT / "edits/out/two-queens_sfx.mp4", "sfx"), (P.ROOT / "edits/out/two-queens_silent.mp4", None)):
        j = json.loads(ff("ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(f)).stdout)["streams"]
        v = next(s for s in j if s["codec_type"] == "video")
        a = [s for s in j if s["codec_type"] == "audio"]
        err = ff("ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-").stderr
        assert (v["width"], v["height"], v["pix_fmt"], v["r_frame_rate"], v["codec_name"]) == (1080, 1920, "yuv420p", "30/1", "h264"), v
        assert int(v["nb_read_frames"]) == P.NF and not err, (v["nb_read_frames"], err)
        assert bool(a) == bool(au) and all(s["codec_name"] == "aac" for s in a)
        s = f"{f.name}: 1080x1920 30 fps h264 yuv420p, {v['nb_read_frames']} frames, no decode errors"
        if au:
            y = sound(f)
            tp = A._true_peak_db(y.T)
            assert tp <= -1.0, tp
            s += ", true peak %.2f dB" % tp
            if au == "song":
                n = y.shape[1]
                r, z = ref[:, a0:a0 + n].mean(0), y.mean(0)
                n = min(len(r), len(z))
                r, z = r[:n], z[:n]
                k = np.fft.irfft(np.fft.rfft(z, 2 * n) * np.conj(np.fft.rfft(r, 2 * n)))
                lag = int(np.argmax(k))
                lag = lag - 2 * n if lag > n else lag
                r, z = (r[:n - lag], z[lag:]) if lag >= 0 else (r[-lag:], z[:n + lag])
                fx = sound(P.BUILD / "sfx_in_mix.wav").mean(0)
                fx = np.pad(fx, (0, max(0, len(z) + max(0, lag) - len(fx))))[max(0, lag):][:len(z)]
                g, d = [], []
                for i in range(48000 // 4, len(r) - 96000, 48000):          # the last second fades with the picture
                    p, q, e = r[i:i + 48000], z[i:i + 48000], fx[i:i + 48000]
                    g.append(20 * np.log10((p @ (q - e)) / (p @ p)))
                    d.append((p @ (q - e)) / np.sqrt((p @ p) * ((q - e) @ (q - e))))
                s += ", song: lag %d samples, without the added sounds correlation of the lowest second %.4f, gain %.2f dB, spread %.2f dB" % (lag, min(d), np.median(g), max(g) - min(g))
                assert abs(lag) < 1500 and min(d) > .99 and max(g) - min(g) < .2, s
        print(s)


if __name__ == "__main__":
    game()
    if "final" in sys.argv:
        final()

"""check.py          moves = PGN, mate, landings on the beat, crosses true, king and checking piece in the picture
check.py final    also the finished files: size, frame count, decoding, the song in one piece at one gain"""
import json
import subprocess
import sys

import chess
import chess.pgn
import numpy as np

import plan as P


def ff(*a):
    return subprocess.run(a, capture_output=True, text=True)


def sound(f):
    x = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-vn", "-f", "f32le", "-ac", "2", "-ar", "48000", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(x, np.float32).reshape(-1, 2).T.astype(np.float64)


def game():
    g, b = P.game()
    pgn = chess.pgn.read_game(open(P.PGN))
    san, q = [], pgn.board()
    for m in pgn.mainline_moves():
        san.append(q.san(m))
        q.push(m)
    assert [m["san"] for m in g] == san and len(g) == 34 and q.is_checkmate() and q.fen() == b.fen()
    assert g[-1]["piece"] == "p" and pgn.headers["Result"] == "0-1"
    want = {**{i: i for i in range(1, 17)}, 17: 21, **{i: i + 4 for i in range(18, 34)}, 34: 40}
    assert all(P.LAND[i - 1] == w for i, w in want.items())
    k = b.king(chess.WHITE)
    free = {chess.square_name(s) for s in b.attacks(k) if not (b.piece_at(s) and b.piece_at(s).color == chess.WHITE)}
    assert free == set(P.CROSS) | {"c5"} and all(b.attackers(chess.BLACK, chess.parse_square(s)) for s in free)
    kings = [m for m in g if m["piece"] == "K" and m["i"] > 16]
    assert [m["land"] for m in kings] == [q[0] for q in P.KPATH[1:]]
    assert all(int(x) == 7 - chess.square_file(m["b"]) and int(y) == chess.square_rank(m["b"]) for m, (_, x, y) in zip(kings, P.KPATH[1:]))
    print("moves: 34 plies = PGN, mate by the pawn; plies on beats", P.LAND)
    # what the renderer really shows: the position changes in the frame of the beat
    import render as R
    R.K = type("K", (), dict(moves=g, t=[m["t"] for m in g]))
    worst = 0
    for m in g:
        f = next(f for f in range(P.NF) if R.state(f / P.FPS)[0] == m["after"])
        worst = max(worst, abs(f / P.FPS - P.t_of(m["land"])))
    assert worst <= 1 / P.FPS + 1e-6
    print("renderer: every position appears within %.0f ms of its beat" % (worst * 1000))
    bad = []
    for m in g:
        for d in (0, .2):
            c = R.Cam(m["t"] + d)
            n = [("to", m["b"])] + ([("king", m["king"])] + [("checker", s) for s in m["checkers"]] if m["king"] is not None else [])
            for w, s in n:
                x, y, q = c.pt(R.cell(s)[0] + .5, R.cell(s)[1] + .5)
                if not (.25 * q < x < P.W - .25 * q and .3 * q < y < P.H - .3 * q):
                    bad.append((m["san"], w, chess.square_name(s), round(x), round(y)))
                if w != "checker" and y > 900 and x > 960:
                    bad.append((m["san"], "under the buttons", chess.square_name(s), round(x), round(y)))
    print("king, checking piece and target square in the picture:", bad or "always")


def final():
    from engine2 import audio as A
    ref = sound(P.SONG)
    for f, au in ((P.ROOT / "edits/private/merry-chessmas.mp4", "song"), (P.ROOT / "edits/out/merry-chessmas_sfx.mp4", "sfx"), (P.ROOT / "edits/out/merry-chessmas_silent.mp4", None)):
        j = json.loads(ff("ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(f)).stdout)["streams"]
        v = next(s for s in j if s["codec_type"] == "video")
        a = [s for s in j if s["codec_type"] == "audio"]
        err = ff("ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-").stderr
        assert (v["width"], v["height"], v["pix_fmt"], v["r_frame_rate"], v["codec_name"]) == (1080, 1920, "yuv420p", "30/1", "h264"), v
        assert int(v["nb_read_frames"]) == P.NF == int(np.ceil(P.SONG_S * P.FPS)) and not err, (v["nb_read_frames"], err)
        assert bool(a) == bool(au) and all(s["codec_name"] == "aac" for s in a)
        s = f"{f.name}: 1080x1920 30 fps h264 yuv420p, {v['nb_read_frames']} frames, no decode errors"
        if au:
            y = sound(f)
            s += ", true peak %.2f dB" % A._true_peak_db(y.T)
            if au == "song":
                n = min(ref.shape[1], y.shape[1])
                r, z = ref[:, :n].mean(0), y[:, :n].mean(0)
                k = np.fft.irfft(np.fft.rfft(z, 2 * n) * np.conj(np.fft.rfft(r, 2 * n)))
                lag = int(np.argmax(k))
                lag = lag - 2 * n if lag > n else lag
                r, z = (r[:n - lag], z[lag:]) if lag >= 0 else (r[-lag:], z[:n + lag])
                fx = sound(P.BUILD / "sfx_in_mix.wav").mean(0)
                fx = np.pad(fx, (0, max(0, len(z) + max(0, lag) - len(fx))))[max(0, lag):][:len(z)]
                g, c, d = [], [], []
                for i in range(0, len(r) - 47999, 48000):
                    p, q, e = r[i:i + 48000], z[i:i + 48000], fx[i:i + 48000]
                    g.append(20 * np.log10((p @ (q - e)) / (p @ p)))
                    c.append((p @ q) / np.sqrt((p @ p) * (q @ q)))
                    d.append((p @ (q - e)) / np.sqrt((p @ p) * ((q - e) @ (q - e))))
                s += ", song: lag %d samples, correlation %.4f (lowest second %.4f at %d s), without the added sounds lowest second %.4f, gain %.2f dB, spread %.2f dB" % (
                    lag, (r @ z) / np.sqrt((r @ r) * (z @ z)), min(c), int(np.argmin(c)), min(d), np.median(g), max(g) - min(g))
                assert abs(lag) < 1500 and min(d) > .995 and max(g) - min(g) < .2, s
        print(s)


if __name__ == "__main__":
    sys.path.insert(0, str(P.ROOT))
    game()
    if "final" in sys.argv:
        final()
